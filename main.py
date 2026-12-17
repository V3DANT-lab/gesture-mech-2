#!/usr/bin/env python3
"""
Gesture Mech 2.0 - AI-powered hand gesture robot control system.

Pipeline:
    WEBCAM -> OPENCV -> MEDIAPIPE -> LANDMARKS -> GESTURE ENGINE ->
    ROBOT CONTROLLER -> ROBOT ANIMATION -> HUD FEEDBACK

Usage:
    python main.py --demo          # synthetic hand, no webcam required
    python main.py --camera 0      # live webcam hand tracking
    python main.py --help          # all options
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Allow running as `python main.py` from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_config  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="gesture-mech-2",
        description="Hand-gesture-controlled robot simulation (Gesture Mech 2.0)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true",
                      help="run with synthetic hand landmarks (no webcam needed)")
    mode.add_argument("--camera", dest="camera_index", type=int, metavar="N",
                      help="webcam device index (default 0)")
    p.add_argument("--list-cameras", action="store_true",
                   help="probe available camera indices and exit")
    p.add_argument("--width", type=int, help="camera capture width (default 1280)")
    p.add_argument("--height", type=int, help="camera capture height (default 720)")
    p.add_argument("--window-w", type=int, help="HUD window width (default 1440)")
    p.add_argument("--window-h", type=int, help="HUD window height (default 860)")
    p.add_argument("--sensitivity", type=float,
                   help="gesture sensitivity multiplier (higher = easier trigger)")
    p.add_argument("--speed", type=float, help="robot animation speed multiplier")
    p.add_argument("--process-width", type=int, metavar="PX",
                   help="camera frame width fed to MediaPipe (default 960; "
                        "higher = more accurate, slower)")
    p.add_argument("--fast-tracking", action="store_true",
                   help="use the lite MediaPipe model + smaller frames for "
                        "weak CPUs (less accurate, faster)")
    p.add_argument("--frame-skip", type=int, help="process every N+1-th camera frame")
    p.add_argument("--no-hud", action="store_true", help="hide the HUD panels")
    p.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    p.add_argument("--headless", action="store_true",
                   help="render to a dummy display (CI / screenshot testing)")
    p.add_argument("--duration", type=float, metavar="SEC",
                   help="auto-exit after SEC seconds (smoke testing)")
    p.add_argument("--screenshot-dir", metavar="DIR",
                   help="directory for the S-key screenshots "
                        "(default: assets/screenshots)")
    return p.parse_args(argv)


# ----------------------------------------------------------------------
class GestureMechApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.config = load_config()
        self.config.apply_cli(args)
        self.demo_mode = bool(args.demo)
        self.args_camera = args.camera_index is not None
        if args.screenshot_dir:
            self.screenshot_dir = args.screenshot_dir
        else:
            self.screenshot_dir = os.path.join(self.config.project_root,
                                               "assets", "screenshots")
        os.makedirs(self.screenshot_dir, exist_ok=True)

        self.tracking_enabled = True
        self.paused = False
        self.running = True
        self._duration_deadline = time.monotonic() + args.duration if args.duration else None
        self._confirm_until = 0.0

        self._init_pygame()
        self._init_modules()

    # ------------------------------------------------------------------
    def _init_pygame(self) -> None:
        if self.args.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame  # local import so --help does not need SDL

        self.pygame = pygame
        pygame.init()
        flags = pygame.RESIZABLE
        if getattr(self.config.perf, "fullscreen_requested", False):
            flags |= pygame.FULLSCREEN
        self.screen = pygame.display.set_mode(
            (self.config.hud.window_width, self.config.hud.window_height), flags)
        pygame.display.set_caption("GESTURE MECH 2.0 - Hand Gesture Robot Control")
        self.clock = pygame.time.Clock()

    # ------------------------------------------------------------------
    def _init_modules(self) -> None:
        cfg = self.config

        # vision pipeline
        from core.gesture_classifier import GestureClassifier
        from core.gesture_smoother import GestureSmoother
        from core.landmark_features import LandmarkFeatureExtractor
        from core.robot_controller import RobotCommand, RobotController

        self.extractor = LandmarkFeatureExtractor(cfg)
        self.classifier = GestureClassifier(cfg)
        self.smoother = GestureSmoother(cfg)
        self.controller = RobotController(cfg)

        # robot
        from robot.robot_animation import AnimationMixer
        from robot.robot_model import RobotSkeleton
        from robot.robot_renderer import RobotRenderer
        from robot.robot_states import RobotState

        self.skeleton = RobotSkeleton()
        self.mixer = AnimationMixer(cfg)
        self.renderer = RobotRenderer(cfg)

        # HUD
        from interface.hud import AppStatus, HUD
        from interface.effects import ParticleSystem

        self.hud = HUD(cfg)
        self.hud.build_fonts()
        self.status = AppStatus()
        self._particles = ParticleSystem()

        self.RobotState = RobotState
        self.RobotCommand = RobotCommand

        # input source
        self.camera = None
        self.tracker = None
        self.sequencer = None
        if self.demo_mode:
            from core.synthetic_landmarks import SyntheticGestureSequencer

            self.sequencer = SyntheticGestureSequencer()
            self.hud.log("SYSTEM", "Demo mode active - synthetic hand landmarks")
        else:
            from core.camera import CameraError, CameraSource
            from core.hand_tracker import HandTracker

            self.tracker = HandTracker(cfg)
            if not self.tracker.available:
                self.hud.log("ERROR", self.tracker.last_error or "MediaPipe unavailable")
                print(f"[ERROR] {self.tracker.last_error}", file=sys.stderr)
            try:
                self.camera = CameraSource(cfg.camera)
                self.camera.start()
                self.hud.log("CAMERA", f"Connected device {cfg.camera.device_index} "
                                        f"({cfg.camera.width}x{cfg.camera.height})")
            except CameraError as exc:
                self.hud.log("ERROR", str(exc))
                print(f"[ERROR] {exc}", file=sys.stderr)
                self.camera = None
        self.controller.set_arena_size(cfg.hud.window_width, cfg.hud.window_height)

        # fps monitors
        self._fps_history: list[float] = []
        self._vision_frames = 0
        self._vision_window_start = time.monotonic()
        self._vision_fps = 0.0
        self._frame_counter = 0
        self._last_hand_seen = None
        self._last_logged_gesture = None
        self._last_logged_command = None

        # arena camera backdrop cache (scaled preview surface + dest rect)
        self._cam_src = None
        self._cam_arena_surf = None
        self._cam_arena_dest = None

    # ------------------------------------------------------------------
    def run(self) -> int:
        try:
            while self.running:
                self._handle_events()
                if not self.running:
                    break
                if self._duration_deadline and time.monotonic() >= self._duration_deadline:
                    self.hud.log("SYSTEM", "Duration limit reached - shutting down")
                    break
                dt = self.clock.tick(self.config.perf.target_fps) / 1000.0
                if not self.paused:
                    self._vision_step(dt)
                    self.controller.step(dt)
                    self._update_robot_state()
                pose = self.mixer.update(0.0 if self.paused else dt)
                self._render(pose)
        finally:
            self._shutdown()
        return 0

    # ------------------------------------------------------------------
    def _vision_step(self, dt: float) -> None:
        """Acquire one frame, run the gesture pipeline, feed the controller."""
        cfg = self.config
        self._frame_counter += 1
        skip = cfg.perf.frame_skip > 0 and (self._frame_counter % (cfg.perf.frame_skip + 1) != 0)

        landmarks = handed = score = None
        camera_frame = None

        if self.demo_mode:
            lm, handed, score = self.sequencer.update(dt)
            if lm is not None:
                landmarks = lm
        else:
            if self.camera is not None:
                camera_frame = self.camera.read()
            if camera_frame is not None and self.tracker is not None and self.tracker.available and not skip:
                hands = self.tracker.process(camera_frame.image)
                if hands:
                    landmarks = hands[0].landmarks
                    handed = hands[0].handedness
                    score = hands[0].score

        hand_visible = landmarks is not None
        features = None
        if hand_visible:
            features = self.extractor.extract(landmarks, handed or "Right", score or 0.0)

        reading = self.smoother.update(features, self.classifier, hand_visible)

        # --- terminal events on real transitions
        now = time.monotonic()
        if hand_visible and self._last_hand_seen is None:
            self.hud.log("VISION", "Hand detected")
            self.hud.log("TRACKING", "21 landmarks acquired")
        elif not hand_visible and self._last_hand_seen is not None:
            self.hud.log("VISION", "Hand lost")
        self._last_hand_seen = hand_visible

        if reading.gesture != self._last_logged_gesture and reading.gesture is not None:
            if reading.gesture.value != "NONE":
                self.hud.log("GESTURE", f"{reading.gesture.value} "
                                        f"({reading.confidence * 100:.0f}%)")
            self._last_logged_gesture = reading.gesture

        event = None
        if reading.gesture.value != "NONE" and not self.controller.manual_mode:
            event = self.controller.apply_gesture(reading.gesture, self.smoother,
                                                  reading.confidence)
        if event is not None:
            self.hud.log("CONTROL", f"{event.command.value} <- {event.source}")

        cmd_value = self.controller.command.value
        if cmd_value != self._last_logged_command:
            self.hud.log("ROBOT", f"Animation updated -> {cmd_value}")
            self._last_logged_command = cmd_value

        # --- fps accounting
        self._vision_frames += 1
        elapsed = now - self._vision_window_start
        if elapsed >= self.config.perf.measure_fps_window:
            self._vision_fps = self._vision_frames / elapsed
            self._vision_frames = 0
            self._vision_window_start = now

        # --- status fill
        st = self.status
        st.landmarks = features.landmarks if features else None
        st.landmarks_count = 21 if features else 0
        st.hand_score = features.tracking_confidence if features else 0.0
        st.handedness = (features.handedness if features else "-")
        st.finger_extended = tuple(features.finger_extended) if features else (False,) * 5
        st.pinch_distance = features.pinch_distance if features else 0.0
        st.hand_center = (features.hand_center[0], features.hand_center[1]) if features else (0.5, 0.5)
        st.confirmed_gesture = reading.gesture
        st.confirmed_confidence = reading.confidence
        st.previous_gesture = self.smoother.previous.gesture
        st.tracking_state = (
            "OFF" if not self.tracking_enabled else
            "TRACKING" if hand_visible else
            "LOST" if not self.smoother.hand_lost else "SEARCHING"
        )
        # keep the last preview surface when no new camera frame arrived,
        # so the arena backdrop does not flicker between reads
        if camera_frame is not None:
            st.camera_preview = self._camera_surface(camera_frame)
        st.mirror_hand = (not self.demo_mode) and bool(self.config.camera.mirror)
        st.confirm_flash = self.controller.confirm_pending
        if st.confirm_flash:
            self.hud.log("CONTROL", "Target confirmed")
        self.hud.update_finger_activity(st.finger_extended, dt)

    # ------------------------------------------------------------------
    def _update_robot_state(self) -> None:
        """Map controller command -> animation state, with CONFIRM timing."""
        RobotState = self.RobotState
        cmd = self.controller.command

        if cmd == self.RobotCommand.CONFIRM:
            self.mixer.set_state(RobotState.CONFIRM)
            self._confirm_until = time.monotonic() + 0.9
            self.controller.command = self.RobotCommand.IDLE
        elif (self.mixer.state == RobotState.CONFIRM
              and time.monotonic() < self._confirm_until):
            pass  # let the flourish finish
        else:
            state_map = {
                self.RobotCommand.IDLE: RobotState.IDLE,
                self.RobotCommand.RUNNING: RobotState.RUNNING,
                self.RobotCommand.PUSHUPS: RobotState.PUSHUPS,
                self.RobotCommand.SCANNING: RobotState.SCANNING,
                self.RobotCommand.DEPLOYING: RobotState.DEPLOYING,
                self.RobotCommand.COMPILING: RobotState.COMPILING,
                self.RobotCommand.AUTONOMOUS: RobotState.AUTONOMOUS,
                self.RobotCommand.MOVE_LEFT: RobotState.MOVE_LEFT,
                self.RobotCommand.MOVE_RIGHT: RobotState.MOVE_RIGHT,
                self.RobotCommand.MOVE_UP: RobotState.MOVE_UP,
                self.RobotCommand.MOVE_DOWN: RobotState.MOVE_DOWN,
                self.RobotCommand.EMERGENCY_STOP: RobotState.EMERGENCY_STOP,
            }
            self.mixer.set_state(state_map.get(cmd, RobotState.IDLE))
        self.mixer.speed = self.config.robot.animation_speed

    # ------------------------------------------------------------------
    def _camera_surface(self, camera_frame):
        """Convert a BGR numpy frame to a pygame RGB surface (mirrored)."""
        import numpy as np

        frame = camera_frame.image
        if self.config.camera.mirror:
            frame = frame[:, ::-1, :]
        rgb = frame[:, :, ::-1]
        h, w = rgb.shape[:2]
        try:
            surf = self.pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
        except Exception:
            return None
        return surf

    # ------------------------------------------------------------------
    def _render(self, pose) -> None:
        pg = self.pygame
        from interface import effects

        w, h = self.screen.get_size()
        effects.draw_background(self.screen, self._t())
        # update hud-internal clock
        self.hud._t += 0.016

        # robot arena = the camera viewport; the robot hovers above the feed
        arena = self._arena_rect(w, h)
        self._draw_arena_backdrop(arena)

        root_x = arena.centerx + (self.controller.position[0] - 0.5) * arena.width * 0.45
        root_y = (arena.y + arena.height * 0.60
                  + (self.controller.position[1] - 0.5) * arena.height * 0.30)
        unit_px = self.renderer.unit_for(h) * self.config.robot.robot_scale

        joint_pos = self.renderer.render(self.screen, self.skeleton, pose,
                                         (root_x, root_y), unit_px, self._t())

        # marionette strings + red/yellow landmarks tying hand to robot
        from interface import puppet

        puppet.draw_puppet_overlay(
            self.screen, arena, self.status.landmarks, joint_pos,
            mirror_x=self.status.mirror_hand, t=self._t(),
            score=self.status.hand_score,
        )
        self._particles.update(0.016 if self.paused else self.clock.get_time() / 1000.0)
        self._particles.draw(self.screen)

        if pose.fx.get("confirm_flash", 0) > 0.5:
            pass  # flash handled by renderer fx
        effects.draw_scanlines(self.screen)
        effects.draw_corner_vignette(self.screen)

        st = self.status
        st.fps = self.clock.get_fps()
        st.vision_fps = self._vision_fps
        st.camera_connected = self.camera is not None
        st.camera_label = "demo" if self.demo_mode else str(self.config.camera.device_index)
        st.command = self.controller.command.value
        st.robot_state = self.mixer.state
        st.robot_position = (self.controller.position[0], self.controller.position[1])
        st.moving_direction = {
            "MOVE_LEFT": "LEFT", "MOVE_RIGHT": "RIGHT", "MOVE_UP": "UP",
            "MOVE_DOWN": "DOWN"}.get(self.controller.command.value, "-")
        st.animation_blending = self.mixer.blending
        st.control_mode = "MANUAL" if self.controller.manual_mode else "GESTURE"
        st.tracking_enabled = self.tracking_enabled
        st.paused = self.paused
        st.emergency = self.controller.emergency
        st.autonomous = self.controller.autonomous_requested and self.controller.command == self.RobotCommand.AUTONOMOUS
        st.sensitivity = self.config.gesture.sensitivity
        st.anim_speed = self.config.robot.animation_speed
        self.hud.draw(self.screen, st)

        pg.display.flip()

    # ------------------------------------------------------------------
    def _t(self) -> float:
        if not hasattr(self, "_app_time"):
            self._app_time = 0.0
        self._app_time += 0.016
        return self._app_time

    def _arena_rect(self, w, h):
        # mirrors HUD.draw(): side_w=330, top_h=46, bottom_h=28
        return self.pygame.Rect(338, 52, max(200, w - 676), max(200, h - 86))

    # ------------------------------------------------------------------
    def _draw_arena_backdrop(self, arena) -> None:
        """Fill the arena with the live camera feed (letterboxed to fit)."""
        pg = self.pygame
        pg.draw.rect(self.screen, (5, 10, 16), arena)
        cam = self.status.camera_preview
        if cam is None:
            self._cam_arena_surf = None
            return
        if cam is not self._cam_src or self._cam_arena_surf is None:
            self._cam_src = cam
            self._cam_arena_surf, self._cam_arena_dest = self._fit_arena(cam, arena)
        self.screen.blit(self._cam_arena_surf, self._cam_arena_dest)
        # dim the feed slightly so the robot, strings and HUD stay readable
        veil = pg.Surface(arena.size, pg.SRCALPHA)
        veil.fill((4, 8, 14, 80))
        self.screen.blit(veil, arena.topleft)

    def _fit_arena(self, surf, arena):
        """Aspect-preserving scale of the camera surface into the arena."""
        pw, ph = surf.get_size()
        scale = min(arena.width / pw, arena.height / ph)
        nw, nh = max(1, int(pw * scale)), max(1, int(ph * scale))
        scaled = self.pygame.transform.smoothscale(surf, (nw, nh))
        return scaled, scaled.get_rect(center=arena.center)

    # ------------------------------------------------------------------
    def _handle_events(self) -> None:
        pg = self.pygame
        from core.robot_controller import RobotCommand

        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.running = False
                return
            if event.type != pg.KEYDOWN:
                continue
            key = event.key
            if key in (pg.K_q, pg.K_ESCAPE):
                self.hud.log("SYSTEM", "Exit requested")
                self.running = False
            elif key == pg.K_SPACE:
                self.paused = not self.paused
                self.hud.log("SYSTEM", "Paused" if self.paused else "Resumed")
            elif key == pg.K_h:
                self.config.hud.show_landmarks = not self.config.hud.show_landmarks
                self.hud.log("INPUT", f"Landmark overlay "
                                      f"{'ON' if self.config.hud.show_landmarks else 'OFF'}")
            elif key == pg.K_a:
                if self.controller.autonomous_requested:
                    self.controller.autonomous_requested = False
                    self.controller.keyboard(self.RobotCommand.IDLE)
                    self.hud.log("CONTROL", "Autonomous mode OFF")
                else:
                    self.controller.keyboard(self.RobotCommand.AUTONOMOUS)
                    self.hud.log("CONTROL", "Autonomous mode ON")
            elif key == pg.K_s:
                self._save_screenshot()
            elif key == pg.K_f:
                pg.display.toggle_fullscreen()
                self.hud.log("INPUT", "Fullscreen toggled")
            elif key == pg.K_r:
                self.controller.reset()
                self.mixer.reset()
                self.smoother.reset()
                self._particles.clear()
                self.hud.log("ROBOT", "Robot reset to idle")
            elif key == pg.K_m:
                self.controller.manual_mode = not self.controller.manual_mode
                self.hud.log("INPUT", f"Manual mode "
                                      f"{'ON (W/A/S/D move, 1-6 actions)' if self.controller.manual_mode else 'OFF'}")
            elif key == pg.K_t:
                self.tracking_enabled = not self.tracking_enabled
                if not self.tracking_enabled:
                    self.controller.clear_movement()
                self.hud.log("INPUT", f"Tracking {'started' if self.tracking_enabled else 'stopped'}")
            elif key == pg.K_x:
                self.controller.keyboard(RobotCommand.EMERGENCY_STOP)
                self.hud.log("ERROR", "EMERGENCY STOP")
            elif key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
                self.config.gesture.sensitivity = min(3.0, self.config.gesture.sensitivity + 0.1)
                self.hud.log("INPUT", f"Sensitivity {self.config.gesture.sensitivity:.2f}x")
            elif key in (pg.K_MINUS, pg.K_KP_MINUS):
                self.config.gesture.sensitivity = max(0.2, self.config.gesture.sensitivity - 0.1)
                self.hud.log("INPUT", f"Sensitivity {self.config.gesture.sensitivity:.2f}x")
            elif key == pg.K_LEFTBRACKET:
                self.config.robot.animation_speed = max(0.2, self.config.robot.animation_speed - 0.1)
                self.hud.log("INPUT", f"Animation speed {self.config.robot.animation_speed:.2f}x")
            elif key == pg.K_RIGHTBRACKET:
                self.config.robot.animation_speed = min(3.0, self.config.robot.animation_speed + 0.1)
                self.hud.log("INPUT", f"Animation speed {self.config.robot.animation_speed:.2f}x")
            elif self.controller.manual_mode:
                self._manual_key(key)

    # ------------------------------------------------------------------
    def _manual_key(self, key) -> None:
        pg = self.pygame
        mapping = {
            pg.K_1: self.RobotCommand.RUNNING, pg.K_2: self.RobotCommand.PUSHUPS,
            pg.K_3: self.RobotCommand.SCANNING, pg.K_4: self.RobotCommand.DEPLOYING,
            pg.K_5: self.RobotCommand.COMPILING, pg.K_6: self.RobotCommand.AUTONOMOUS,
            pg.K_7: self.RobotCommand.CONFIRM,
            pg.K_w: self.RobotCommand.MOVE_UP, pg.K_s: self.RobotCommand.MOVE_DOWN,
            pg.K_a: self.RobotCommand.MOVE_LEFT, pg.K_d: self.RobotCommand.MOVE_RIGHT,
        }
        cmd = mapping.get(key)
        if cmd is not None:
            self.controller.keyboard(cmd)

    # ------------------------------------------------------------------
    def _save_screenshot(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.screenshot_dir, f"gesture_mech_{stamp}.png")
        try:
            self.pygame.image.save(self.screen, path)
            self.hud.log("INPUT", f"Screenshot saved {os.path.basename(path)}")
        except Exception as exc:
            self.hud.log("ERROR", f"Screenshot failed: {exc}")

    # ------------------------------------------------------------------
    def _shutdown(self) -> None:
        self.hud.log("SYSTEM", "Shutting down")
        if self.camera is not None:
            self.camera.stop()
            self.hud.log("CAMERA", "Released")
        if self.tracker is not None:
            self.tracker.close()
        self.pygame.quit()


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        from core.camera import list_cameras

        try:
            cams = list_cameras()
        except Exception as exc:
            print(f"Camera probing failed: {exc}")
            return 1
        print("Available camera indices:", cams if cams else "none found")
        return 0

    app = GestureMechApp(args)
    if not app.demo_mode and app.camera is None:
        print("Camera could not be opened. Try --demo for the webcam-free mode.",
              file=sys.stderr)
        return 1
    try:
        return app.run()
    except KeyboardInterrupt:
        print("\nInterrupted - goodbye.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
