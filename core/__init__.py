"""Gesture Mech 2.0 - core vision pipeline package.

Modules:
    camera               - threaded webcam capture
    hand_tracker         - MediaPipe hand landmarker wrapper
    landmark_features    - geometric feature extraction from 21 landmarks
    gesture_classifier   - rule-based gesture recognition
    gesture_smoother     - temporal confirmation, cooldown, debouncing
    robot_controller     - gesture -> robot command mapping with priorities
    synthetic_landmarks  - procedural hand landmarks (demo mode + tests)
"""
