"""
HandVoice - Step 1: collect static gesture data.

Shows the webcam with hand skeletons and a HUD. Pick a class, press SPACE,
hold the sign (moving it slightly for variety) and frames are written to
data/gestures.csv as  label, f0 ... f125.

Controls
    A / D  or  Left / Right arrows   previous / next class
    N                                jump to the next class below the target
    SPACE                           start recording (after a short countdown)
                                     / stop recording early
    X                                delete ALL samples of the current class
    Q  or  ESC                       quit

A frame is only saved when the number of detected hands matches the class
(1 hand for letters/SPACE/DEL, 2 hands for END), which keeps the data clean.

Run from the project root:  python src/1_collect_data.py
"""

import csv
import time
from collections import Counter

import cv2

from core import config, ui
from core.camera import open_camera, read_frame
from core.features import HandsFeatureExtractor

WINDOW = "HandVoice - Data Collection"

# cv2.waitKeyEx codes for arrow keys (Windows / Linux GTK).
KEYS_PREV = {ord("a"), ord("A"), 2424832, 65361}
KEYS_NEXT = {ord("d"), ord("D"), 2555904, 65363}
KEYS_QUIT = {ord("q"), ord("Q"), 27}
KEYS_JUMP = {ord("n"), ord("N")}

# Short reminders shown on screen for the classes that need one.
CLASS_HINTS = {
    "J": "static end-pose: pinky hooked inward",
    "Z": "static end-pose: index angled diagonally",
    config.CMD_SPACE: "open palm / high-five",
    config.CMD_DEL: "thumbs down",
    config.CMD_END: "double thumbs up (both hands)",
}


class GestureDataset:
    """Holds the CSV rows in memory and keeps data/gestures.csv in sync."""

    def __init__(self, path=config.STATIC_DATA_CSV):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []
        if self.path.exists():
            with open(self.path, newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                expected = [config.LABEL_COLUMN] + config.FEATURE_COLUMNS
                if header is not None and header != expected:
                    raise SystemExit(
                        f"[ERROR] {self.path} has an unexpected header "
                        f"({len(header)} columns). Move it away and recollect.")
                self.rows = [row for row in reader if row]
        self.counts = Counter(row[0] for row in self.rows)
        self._file = None
        self._writer = None
        self._open_for_append()

    def _open_for_append(self):
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._file = open(self.path, "a", newline="")
        self._writer = csv.writer(self._file)
        if new_file:
            self._writer.writerow([config.LABEL_COLUMN] + config.FEATURE_COLUMNS)

    def add(self, label, vector):
        row = [label] + [f"{v:.6f}" for v in vector]
        self.rows.append(row)
        self._writer.writerow(row)
        self.counts[label] += 1

    def flush(self):
        self._file.flush()

    def clear_class(self, label):
        """Remove every sample of `label` and rewrite the CSV."""
        self._file.close()
        self.rows = [row for row in self.rows if row[0] != label]
        with open(self.path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([config.LABEL_COLUMN] + config.FEATURE_COLUMNS)
            writer.writerows(self.rows)
        self.counts[label] = 0
        self._open_for_append()

    def close(self):
        if self._file:
            self._file.close()


def next_incomplete_class(class_idx, dataset):
    """Index of the next class (wrapping) with fewer samples than the target,
    or None when every class is complete."""
    n = len(config.STATIC_CLASSES)
    for step in range(1, n + 1):
        idx = (class_idx + step) % n
        if dataset.counts[config.STATIC_CLASSES[idx]] < config.TARGET_SAMPLES_PER_CLASS:
            return idx
    return None


def draw_class_overview(frame, class_idx, dataset):
    """Right-side list of every class with its sample count.
    Green = target reached, white = some samples, red = none yet.
    Splits into several columns when the frame is too short for one."""
    h, w = frame.shape[:2]
    target = config.TARGET_SAMPLES_PER_CLASS
    classes = config.STATIC_CLASSES
    row_h, col_w, top = 22, 125, 15
    rows_per_col = max(1, (h - top - 100) // row_h)
    n_cols = -(-len(classes) // rows_per_col)  # ceil division
    rows_per_col = -(-len(classes) // n_cols)  # balance the columns
    x0 = w - 10 - n_cols * col_w

    done = sum(dataset.counts[c] >= target for c in classes)
    ui.translucent_rect(frame, (x0 - 5, top - 5),
                        (w - 10, top + 30 + rows_per_col * row_h))
    ui.put_text(frame, f"{done}/{len(classes)} classes done", (x0 + 5, top + 15),
                0.5, ui.GREEN if done == len(classes) else ui.GREY, 1)

    for i, name in enumerate(classes):
        col, row = divmod(i, rows_per_col)
        x = x0 + col * col_w + 18
        y = top + 40 + row * row_h
        n = dataset.counts[name]
        color = ui.GREEN if n >= target else (ui.WHITE if n else ui.RED)
        if i == class_idx:
            color = ui.YELLOW
            ui.put_text(frame, ">", (x - 15, y), 0.5, color, 2)
        ui.put_text(frame, f"{name:<6}{n:>4}", (x, y), 0.5, color, 1)


def draw_hud(frame,class_idx, dataset, state, countdown_left, session_count,
             num_hands, hand_warning):
    """Top-left status panel, right-side class overview, bottom key help."""
    h, w = frame.shape[:2]
    label = config.STATIC_CLASSES[class_idx]
    count = dataset.counts[label]
    target = config.TARGET_SAMPLES_PER_CLASS

    # ---- Status panel ----------------------------------------------------- #
    ui.translucent_rect(frame, (10, 10), (560, 175))
    ui.put_text(frame, f"Class {class_idx + 1}/{len(config.STATIC_CLASSES)}",
                (25, 40), 0.6, ui.GREY, 1)
    ui.put_text(frame, label, (25, 95), 1.8, ui.YELLOW, 3, ui.FONT_BOLD)
    hint = CLASS_HINTS.get(label, f"ASL letter '{label}'")
    ui.put_text(frame, hint, (25 + ui.text_width(label, 1.8, 3, ui.FONT_BOLD) + 20, 92),
                0.55, ui.GREY, 1)

    ui.put_text(frame, f"Samples: {count}/{target}", (25, 130), 0.7,
                ui.GREEN if count >= target else ui.WHITE, 2)
    ui.progress_bar(frame, 25, 145, 430, 12, count / target,
                    ui.GREEN if count >= target else ui.CYAN)

    # Recording status, top-right of the panel.
    if state == "countdown":
        ui.put_text(frame, f"GET READY {countdown_left:0.1f}", (270, 40), 0.65, ui.YELLOW, 2)
    elif state == "recording":
        if int(time.time() * 2) % 2 == 0:  # blinking dot
            cv2.circle(frame, (285, 33), 9, ui.RED, -1)
        ui.put_text(frame, f"REC  +{session_count}", (302, 40), 0.65, ui.RED, 2)
    else:
        ui.put_text(frame, "IDLE", (390, 40), 0.65, ui.GREY, 2)

    ui.put_text(frame, f"Hands: {num_hands}", (270, 130), 0.6, ui.WHITE, 1)
    if hand_warning:
        ui.translucent_rect(frame, (10, 180), (470, 215), ui.RED, 0.55)
        ui.put_text(frame, hand_warning, (25, 205), 0.6, ui.WHITE, 2)

    draw_class_overview(frame, class_idx, dataset)

    # ---- Key help ---------------------------------------------------------- #
    help_text = ("A/D: class   N: next missing   SPACE: record/stop   "
                 "X: clear class   Q: quit")
    ui.translucent_rect(frame, (0, h - 36), (w, h))
    ui.put_text(frame, help_text, (15, h - 12), 0.6, ui.WHITE, 1)


def main():
    dataset = GestureDataset()
    cap = open_camera()
    extractor = HandsFeatureExtractor()

    # Start on the first class that still needs samples.
    first_missing = next_incomplete_class(-1, dataset)
    class_idx = first_missing if first_missing is not None else 0
    state = "idle"           # idle | countdown | recording
    countdown_end = 0.0
    session_count = 0         # frames saved in the current recording session

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print(f"[INFO] Saving to {dataset.path}")
    print(f"[INFO] Loaded {len(dataset.rows)} existing samples.")
    missing = [c for c in config.STATIC_CLASSES
               if dataset.counts[c] < config.TARGET_SAMPLES_PER_CLASS]
    print(f"[INFO] Classes below {config.TARGET_SAMPLES_PER_CLASS} samples: "
          + (", ".join(f"{c}({dataset.counts[c]})" for c in missing) or "none"))
    unknown = sorted(set(dataset.counts) - set(config.STATIC_CLASSES))
    if unknown:
        print(f"[WARN] CSV contains labels not in the class list: {unknown}")
    print(__doc__.split("Controls")[1].split("Run from")[0])

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("[WARN] Failed to read from camera.")
                break

            feats = extractor.process(frame)
            extractor.draw(frame, feats)

            label = config.STATIC_CLASSES[class_idx]
            required = config.HANDS_REQUIRED[label]
            hand_warning = ""

            # ---- State machine ------------------------------------------- #
            now = time.time()
            if state == "countdown" and now >= countdown_end:
                state = "recording"
                session_count = 0

            if state == "recording":
                if feats.num_hands == required:
                    dataset.add(label, feats.vector)
                    session_count += 1
                    if session_count >= config.TARGET_SAMPLES_PER_CLASS:
                        state = "idle"
                        dataset.flush()
                        print(f"[INFO] {label}: +{session_count} "
                              f"(total {dataset.counts[label]})")
                else:
                    hand_warning = (f"Need {required} hand{'s' if required > 1 else ''} "
                                    f"- frame skipped")

            draw_hud(frame, class_idx, dataset, state,
                     max(0.0, countdown_end - now), session_count,
                     feats.num_hands, hand_warning)
            cv2.imshow(WINDOW, frame)

            # ---- Keyboard -------------------------------------------------- #
            key = cv2.waitKeyEx(1)
            if key == -1:
                pass
            elif key in KEYS_QUIT:
                break
            elif key == ord(" "):
                if state == "idle":
                    state = "countdown"
                    countdown_end = time.time() + config.RECORD_COUNTDOWN_SEC
                else:  # stop early
                    if state == "recording":
                        print(f"[INFO] {label}: +{session_count} "
                              f"(total {dataset.counts[label]})")
                    state = "idle"
                    dataset.flush()
            elif state == "idle" and key in KEYS_PREV:
                class_idx = (class_idx - 1) % len(config.STATIC_CLASSES)
            elif state == "idle" and key in KEYS_NEXT:
                class_idx = (class_idx + 1) % len(config.STATIC_CLASSES)
            elif state == "idle" and key in KEYS_JUMP:
                nxt = next_incomplete_class(class_idx, dataset)
                if nxt is None:
                    print("[INFO] Every class has reached the target.")
                else:
                    class_idx = nxt
            elif state == "idle" and key in (ord("x"), ord("X")):
                dataset.clear_class(label)
                print(f"[INFO] Cleared all samples of {label}")

            # Closing the window with the mouse also quits.
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        dataset.close()
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()

    print("\n[INFO] Samples per class:")
    for name in config.STATIC_CLASSES:
        print(f"  {name:<6} {dataset.counts[name]}")


if __name__ == "__main__":
    main()
