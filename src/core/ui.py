"""
OpenCV drawing helpers for the HUD, progress bar and sentence banner.

Colours are BGR (OpenCV convention).
"""

from typing import List, Tuple

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (170, 170, 170)
GREEN = (80, 200, 80)
RED = (60, 60, 230)
YELLOW = (0, 215, 255)
CYAN = (230, 200, 40)
DARK = (25, 25, 25)

Color = Tuple[int, int, int]


def translucent_rect(img: np.ndarray, pt1, pt2, color: Color = DARK,
                     alpha: float = 0.6) -> None:
    """Draw a filled rectangle blended into the image (in place)."""
    x1, y1 = max(pt1[0], 0), max(pt1[1], 0)
    x2, y2 = min(pt2[0], img.shape[1]), min(pt2[1], img.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def put_text(img: np.ndarray, text: str, org, scale: float = 0.7,
             color: Color = WHITE, thickness: int = 2, font=FONT) -> None:
    """Text with a thin dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, font, scale, BLACK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, color, thickness, cv2.LINE_AA)


def text_width(text: str, scale: float, thickness: int = 2, font=FONT) -> int:
    return cv2.getTextSize(text, font, scale, thickness)[0][0]


def progress_bar(img: np.ndarray, x: int, y: int, w: int, h: int,
                 fraction: float, color: Color = GREEN) -> None:
    """Horizontal progress bar, `fraction` in [0, 1]."""
    fraction = float(np.clip(fraction, 0.0, 1.0))
    translucent_rect(img, (x, y), (x + w, y + h), DARK, 0.7)
    if fraction > 0:
        cv2.rectangle(img, (x, y), (x + int(w * fraction), y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), GREY, 1)


def wrap_text(text: str, max_width: int, scale: float, thickness: int = 2,
              font=FONT) -> List[str]:
    """Greedy word-wrap so long sentences fit inside the banner."""
    words = text.split(" ")
    lines, current = [], ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_width(candidate, scale, thickness, font) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def flash_border(img: np.ndarray, strength: float, color: Color = GREEN,
                 thickness: int = 14) -> None:
    """Fading coloured frame border; `strength` in [0, 1]."""
    if strength <= 0:
        return
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w - 1, h - 1), color, thickness)
    cv2.addWeighted(overlay, strength, img, 1 - strength, 0, dst=img)
