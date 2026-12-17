"""
Articulated robot skeleton + forward kinematics.

The skeleton is a tree of joints. Each joint has:
    parent      : joint name or None (root)
    offset      : rest offset from the parent joint (skeleton units, y down)
    angle_key   : pose parameter that rotates this joint's whole subtree
                  (does NOT move the joint itself - it pivots here)

World position of joint j = parent_pos + R(cum_rot(parent)) * offset,
where cum_rot accumulates every angle_key from the root down to j's parent.

Units: pelvis sits at (0, 0). Head top is around y = -1.9, feet around
y = +1.35. The renderer maps units to pixels.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from robot.robot_states import RobotPose


@dataclass(frozen=True)
class JointDef:
    name: str
    parent: Optional[str]
    offset: Tuple[float, float]
    angle_key: str


@dataclass(frozen=True)
class BoneDef:
    start: str
    end: str
    width: float          # capsule width in skeleton units
    style: str            # "limb" | "thigh" | "foot" | "spine"


JOINTS: "OrderedDict[str, JointDef]" = OrderedDict([
    ("pelvis",     JointDef("pelvis", None, (0.0, 0.0), "root")),
    ("chest",      JointDef("chest", "pelvis", (0.0, -0.85), "spine")),
    ("neck",       JointDef("neck", "chest", (0.0, -0.30), "chest")),
    ("head",       JointDef("head", "neck", (0.0, -0.30), "neck")),
    ("shoulder_L", JointDef("shoulder_L", "chest", (-0.52, -0.30), "shoulder_L")),
    ("shoulder_R", JointDef("shoulder_R", "chest", (0.52, -0.30), "shoulder_R")),
    ("elbow_L",    JointDef("elbow_L", "shoulder_L", (0.0, 0.58), "elbow_L")),
    ("elbow_R",    JointDef("elbow_R", "shoulder_R", (0.0, 0.58), "elbow_R")),
    ("hand_L",     JointDef("hand_L", "elbow_L", (0.0, 0.50), "hand_L")),
    ("hand_R",     JointDef("hand_R", "elbow_R", (0.0, 0.50), "hand_R")),
    ("hip_L",      JointDef("hip_L", "pelvis", (-0.26, 0.05), "hip_L")),
    ("hip_R",      JointDef("hip_R", "pelvis", (0.26, 0.05), "hip_R")),
    ("knee_L",     JointDef("knee_L", "hip_L", (0.0, 0.62), "knee_L")),
    ("knee_R",     JointDef("knee_R", "hip_R", (0.0, 0.62), "knee_R")),
    ("ankle_L",    JointDef("ankle_L", "knee_L", (0.0, 0.68), "ankle_L")),
    ("ankle_R",    JointDef("ankle_R", "knee_R", (0.0, 0.68), "ankle_R")),
    ("toe_L",      JointDef("toe_L", "ankle_L", (0.16, 0.06), "toe_L")),
    ("toe_R",      JointDef("toe_R", "ankle_R", (0.16, 0.06), "toe_R")),
])

BONES: List[BoneDef] = [
    BoneDef("chest", "pelvis", 0.42, "spine"),          # torso drawn separately too
    BoneDef("shoulder_L", "elbow_L", 0.20, "limb"),
    BoneDef("elbow_L", "hand_L", 0.17, "limb"),
    BoneDef("shoulder_R", "elbow_R", 0.20, "limb"),
    BoneDef("elbow_R", "hand_R", 0.17, "limb"),
    BoneDef("hip_L", "knee_L", 0.24, "thigh"),
    BoneDef("knee_L", "ankle_L", 0.19, "thigh"),
    BoneDef("hip_R", "knee_R", 0.24, "thigh"),
    BoneDef("knee_R", "ankle_R", 0.19, "thigh"),
    BoneDef("ankle_L", "toe_L", 0.13, "foot"),
    BoneDef("ankle_R", "toe_R", 0.13, "foot"),
]

ANGLE_KEYS: Tuple[str, ...] = tuple(
    [jd.angle_key for jd in JOINTS.values() if jd.angle_key != "root"]
) + ("root",)


def _rot(v: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([v[0] * c - v[1] * s, v[1] * c + v[0] * s], dtype=np.float64)


class RobotSkeleton:
    """Forward-kinematics solver for the humanoid skeleton."""

    def __init__(self) -> None:
        self._order = list(JOINTS.keys())
        self._parents = {name: jd.parent for name, jd in JOINTS.items()}

    # ------------------------------------------------------------------
    def solve(self, pose: RobotPose, root_pixel: Tuple[float, float],
              unit_px: float) -> Dict[str, Tuple[float, float]]:
        """Solve joint positions and map them to pixel coordinates.

        root_pixel : screen position of the pelvis (already includes the
                     robot's arena position and the pose's root_offset).
        unit_px    : pixels per skeleton unit.
        """
        angles = pose.angles
        out: Dict[str, Tuple[float, float]] = {}
        cum: Dict[str, float] = {}
        for name in self._order:
            jd = JOINTS[name]
            if jd.parent is None:
                base = np.array(root_pixel, dtype=np.float64)
                c = pose.root_rot
            else:
                base = np.array(out[jd.parent], dtype=np.float64)
                c = cum[jd.parent]
            off = np.array(jd.offset, dtype=np.float64)
            p = base + _rot(off, c) * unit_px
            out[name] = (float(p[0]), float(p[1]))
            cum[name] = c + float(angles.get(jd.angle_key, 0.0))
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def default_pose() -> RobotPose:
        return RobotPose(angles={k: 0.0 for k in ANGLE_KEYS})

    # ------------------------------------------------------------------
    @staticmethod
    def clamp_angles(pose: RobotPose, limit: float = 165.0) -> RobotPose:
        for k in pose.angles:
            pose.angles[k] = float(np.clip(pose.angles[k], -limit, limit))
        return pose
