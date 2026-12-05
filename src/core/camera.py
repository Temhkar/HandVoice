"""Small webcam helper shared by the collector and the inference script."""

import sys

import cv2

from core import config


def open_camera(index: int = config.CAMERA_INDEX) -> cv2.VideoCapture:
    """Open the webcam (DirectShow on Windows starts much faster) or exit."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # fall back to the default backend
    if not cap.isOpened():
        sys.exit(f"[ERROR] Could not open camera {index}. "
                 "Check that no other app is using it, or change CAMERA_INDEX "
                 "in src/core/config.py.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    return cap


def read_frame(cap: cv2.VideoCapture):
    """Read one frame, mirrored if configured. Returns None on failure."""
    ok, frame = cap.read()
    if not ok:
        return None
    if config.MIRROR_VIEW:
        frame = cv2.flip(frame, 1)
    return frame
