"""Webcam frame decoding and MediaPipe hand / mouth tracking."""

import base64

import cv2
import numpy as np

HAND_POINTS = 21

# Frames a lost hand keeps its last pose before it is reset to "no hand" (~250 ms at 20 fps).
HOLD_FRAMES = 5


def decode_frame(data_url: str) -> np.ndarray | None:
    """Base64 JPEG (optionally a data URL) -> BGR image, or None if it cannot be decoded."""
    if "," in data_url[:64]:
        data_url = data_url.split(",", 1)[1]
    try:
        buffer = np.frombuffer(base64.b64decode(data_url), np.uint8)
    except ValueError:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


class PoseHold:
    """Fills frames where a hand was not detected.

    Zero-filling a missed detection puts all 21 points at the origin, and that
    "ghost pose" aligns cheaply with any prototype. Instead the last seen pose
    is held for HOLD_FRAMES frames, then reset to zeros.
    """

    def __init__(self, hold_frames: int = HOLD_FRAMES):
        self.hold_frames = hold_frames
        self.reset()

    def reset(self) -> None:
        self.last = [np.zeros((HAND_POINTS, 3)), np.zeros((HAND_POINTS, 3))]
        self.missing = [0, 0]

    def update(
        self, left: np.ndarray | None, right: np.ndarray | None
    ) -> tuple[np.ndarray, tuple[bool, bool]]:
        frame = np.zeros((2 * HAND_POINTS, 3))
        detected = []
        for side, hand in enumerate((left, right)):
            if hand is not None:
                self.last[side] = hand
                self.missing[side] = 0
            else:
                self.missing[side] += 1
                if self.missing[side] > self.hold_frames:
                    self.last[side] = np.zeros((HAND_POINTS, 3))
            frame[side * HAND_POINTS : (side + 1) * HAND_POINTS] = self.last[side]
            detected.append(hand is not None)
        return frame, (detected[0], detected[1])


class HandTracker:
    def __init__(self):
        import mediapipe as mp

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5
        )
        self._face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, min_detection_confidence=0.5)
        self.hold = PoseHold()

    def reset(self) -> None:
        self.hold.reset()

    def track(self, image: np.ndarray | None) -> tuple[np.ndarray, tuple[bool, bool]]:
        """Image -> ((42, 3) landmarks, (left detected, right detected))."""
        hands: dict[str, np.ndarray] = {}
        if image is not None:
            result = self._hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            for landmarks, handedness in zip(
                result.multi_hand_landmarks or [], result.multi_handedness or [], strict=False
            ):
                label = handedness.classification[0].label
                hands[label] = np.array([[p.x, p.y, p.z] for p in landmarks.landmark])
        return self.hold.update(hands.get("Left"), hands.get("Right"))

    def mouth_open(self, image: np.ndarray | None, gap: float = 0.03) -> bool:
        """True when the lip gap exceeds ``gap`` (normalized image height)."""
        if image is None:
            return False
        result = self._face.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not result.multi_face_landmarks:
            return False
        lm = result.multi_face_landmarks[0].landmark
        upper = (lm[13].y + lm[14].y) / 2
        lower = (lm[17].y + lm[18].y) / 2
        return lower - upper > gap
