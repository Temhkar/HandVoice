"""
Landmark extraction: webcam frame -> fixed-length feature vector.

Phase 1 uses `HandsFeatureExtractor` (MediaPipe Hands, up to 2 hands,
126 features). Phase 2 can add a `HolisticFeatureExtractor` with the same
`process()` / `draw()` interface and the rest of the pipeline stays unchanged.
"""

from dataclasses import dataclass, field
from typing import Any, List

import cv2
import mediapipe as mp
import numpy as np

from core import config

_mp_hands = mp.solutions.hands
_mp_drawing = mp.solutions.drawing_utils
_mp_styles = mp.solutions.drawing_styles


@dataclass
class FrameFeatures:
    """Everything the scripts need from one processed frame."""

    vector: np.ndarray            # shape (FEATURE_DIM,), float32
    num_hands: int                # how many hands were detected (0..MAX_HANDS)
    handedness: List[str] = field(default_factory=list)  # e.g. ["Left", "Right"]
    raw: Any = None               # raw MediaPipe results, used for drawing


def normalize_hand(landmarks: np.ndarray) -> np.ndarray:
    """
    Make one hand's (21, 3) landmarks independent of position and size.

    1. Translate so the wrist (landmark 0) is the origin.
    2. Scale so the largest absolute coordinate is 1, which removes the effect
       of how far the hand is from the camera.
    Returns a flat (63,) vector.
    """
    rel = landmarks - landmarks[0]
    scale = np.max(np.abs(rel))
    if scale > 1e-6:
        rel = rel / scale
    return rel.flatten()


class HandsFeatureExtractor:
    """
    Wraps MediaPipe Hands and produces the 126-element feature vector:
    [hand slot 0 (63) | hand slot 1 (63)], zero-padded when a hand is missing.

    Slot order is deterministic: hands are sorted by wrist x-position on screen
    (leftmost first). A one-handed sign therefore always lands in slot 0 and
    slot 1 stays all zeros.
    """

    def __init__(self, max_num_hands: int = config.MAX_HANDS,
                 static_image_mode: bool = False):
        self._hands = _mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

    def process(self, frame_bgr: np.ndarray) -> FrameFeatures:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False  # small speed-up inside MediaPipe
        results = self._hands.process(frame_rgb)

        vector = np.zeros(config.FEATURE_DIM, dtype=np.float32)
        if not results.multi_hand_landmarks:
            return FrameFeatures(vector=vector, num_hands=0, raw=results)

        hands = []
        for idx, hand_lms in enumerate(results.multi_hand_landmarks):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
                              dtype=np.float32)
            label = "?"
            if results.multi_handedness and idx < len(results.multi_handedness):
                label = results.multi_handedness[idx].classification[0].label
            hands.append((coords, label))

        hands.sort(key=lambda h: h[0][0, 0])  # sort by wrist x
        hands = hands[: config.MAX_HANDS]

        for slot, (coords, _) in enumerate(hands):
            start = slot * config.FEATURES_PER_HAND
            vector[start:start + config.FEATURES_PER_HAND] = normalize_hand(coords)

        return FrameFeatures(
            vector=vector,
            num_hands=len(hands),
            handedness=[label for _, label in hands],
            raw=results,
        )

    @staticmethod
    def draw(frame_bgr: np.ndarray, features: FrameFeatures) -> None:
        """Draw hand skeletons in place on the frame."""
        results = features.raw
        if results is None or not results.multi_hand_landmarks:
            return
        for hand_lms in results.multi_hand_landmarks:
            _mp_drawing.draw_landmarks(
                frame_bgr,
                hand_lms,
                _mp_hands.HAND_CONNECTIONS,
                _mp_styles.get_default_hand_landmarks_style(),
                _mp_styles.get_default_hand_connections_style(),
            )

    def close(self) -> None:
        self._hands.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
