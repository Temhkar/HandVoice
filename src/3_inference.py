"""
HandVoice - Step 3: real-time fingerspelling.

Predicts the current static sign every frame. A sign must be held for
HOLD_SECONDS (progress bar) before it is added to the sentence, so letters
are not duplicated while you move between signs.

    letters  -> appended to the sentence
    SPACE    -> open palm / high-five: adds a space
    DEL      -> thumbs down: deletes the last character
    END      -> double thumbs up (both hands): punctuates the sentence
                (capitals, commas, "." or "?"), turns it green and speaks it
                with a natural neural voice (offline voice if no internet). When speech finishes the
                sentence is cleared so you can sign the next one.

Speech runs on a background thread (core/tts.py), so the video never freezes.
To repeat a letter (e.g. "LL"), drop your hand out of view, then sign again.

Keyboard: S = speak the current sentence, C = clear, BACKSPACE = delete last
char, Q / ESC = quit.

Run from the project root:  python src/3_inference.py
"""

import math
import time

import cv2

from core import config, ui
from core.camera import open_camera, read_frame
from core.features import HandsFeatureExtractor
from core.predictor import StaticPredictor
from core.punctuation import punctuate
from core.sentence import HoldTimer, SentenceBuilder
from core.tts import SpeechService

WINDOW = "HandVoice - Live"

KEYS_QUIT = {ord("q"), ord("Q"), 27}
KEYS_CLEAR = {ord("c"), ord("C")}
KEYS_SPEAK = {ord("s"), ord("S")}
KEY_BACKSPACE = 8

# How commands are shown in the HUD.
DISPLAY_NAMES = {
    config.CMD_SPACE: "SPACE",
    config.CMD_DEL: "DEL",
    config.CMD_END: "END",
}


def draw_prediction_panel(frame, label, confidence, hold, num_hands):
    """Top-left panel: current guess, confidence and the hold progress bar."""
    ui.translucent_rect(frame, (10, 10), (360, 165))

    if num_hands == 0:
        ui.put_text(frame, "Show your hand", (25, 75), 0.9, ui.GREY, 2)
        return

    confident = confidence >= config.MIN_CONFIDENCE
    name = DISPLAY_NAMES.get(label, label) if label else "?"
    color = ui.YELLOW if confident else ui.GREY
    ui.put_text(frame, name, (25, 85), 2.0, color, 3, ui.FONT_BOLD)

    # Confidence readout + thin bar.
    ui.put_text(frame, f"{confidence * 100:4.0f}%", (250, 50), 0.7,
                ui.WHITE if confident else ui.GREY, 2)
    ui.progress_bar(frame, 250, 62, 95, 8, confidence,
                    ui.GREEN if confident else ui.GREY)

    # Hold progress bar.
    if hold.locked:
        status, bar_color, fraction = "added - change sign", ui.GREEN, 1.0
    elif not confident:
        status, bar_color, fraction = "unsure - hold steady", ui.GREY, 0.0
    else:
        status, bar_color, fraction = "hold...", ui.CYAN, hold.progress
    ui.progress_bar(frame, 25, 110, 320, 16, fraction, bar_color)
    ui.put_text(frame, status, (25, 150), 0.55, ui.GREY, 1)


def draw_sentence_banner(frame, sentence: SentenceBuilder, now, tts=None):
    """Bottom banner with the accumulated sentence (green once completed)."""
    h, w = frame.shape[:2]
    scale, thick, margin = 1.1, 2, 25
    max_text_w = w - 2 * margin

    text = sentence.text
    show_cursor = not sentence.completed and int(now * 2) % 2 == 0
    lines = ui.wrap_text(text + ("_" if show_cursor else " "), max_text_w,
                         scale, thick) if text or show_cursor else [""]
    lines = lines[-2:]  # keep the banner compact: last two lines only

    line_h = 45
    banner_h = 30 + line_h * max(1, len(lines)) + 10
    top = h - banner_h

    if sentence.completed:
        ui.translucent_rect(frame, (0, top), (w, h), (40, 110, 40), 0.75)
        text_color = (200, 255, 200)
    else:
        ui.translucent_rect(frame, (0, top), (w, h), ui.DARK, 0.75)
        text_color = ui.WHITE

    caption = "SENTENCE COMPLETE" if sentence.completed else "SENTENCE"
    ui.put_text(frame, caption, (margin, top + 22), 0.5,
                ui.GREEN if sentence.completed else ui.GREY, 1)
    if tts is not None and tts.is_speaking:
        draw_speaking_badge(frame, w - margin, top, now, tts)
    if not text:
        ui.put_text(frame, "Start fingerspelling...", (margin, top + 30 + line_h - 10),
                    scale, ui.GREY, thick)
        return
    for i, line in enumerate(lines):
        ui.put_text(frame, line, (margin, top + 30 + line_h * (i + 1) - 10),
                    scale, text_color, thick)


def draw_speaking_badge(frame, right_x, banner_top, now, tts):
    """Pill above the banner's right edge: pulsing dot + animated status.
    Shows "Preparing voice" while the neural voice is being synthesized and
    marks the offline fallback voice."""
    word = "Preparing voice" if tts.phase in (None, "preparing") else "Speaking"
    if not tts.current_online and tts.phase == "speaking":
        word += " (offline)"
    dots = "." * (int(now * 3) % 3 + 1)
    text = word + dots
    tw = ui.text_width(word + "...", 0.7, 2)
    x2, y2 = right_x, banner_top - 8
    x1, y1 = x2 - tw - 55, y2 - 38
    ui.translucent_rect(frame, (x1, y1), (x2, y2), (30, 90, 30), 0.85)
    pulse = 6 + int(3 * (1 + math.sin(now * 8)))
    cv2.circle(frame, (x1 + 22, (y1 + y2) // 2), pulse, ui.GREEN, -1, cv2.LINE_AA)
    ui.put_text(frame, text, (x1 + 42, y2 - 12), 0.7, ui.WHITE, 2)


def draw_commit_cue(frame, committed_label, commit_time, now):
    """Fading border + the committed symbol floating near the top-right."""
    age = now - commit_time
    if committed_label is None or age > config.COMMIT_FLASH_SEC:
        return
    strength = 1.0 - age / config.COMMIT_FLASH_SEC
    color = ui.GREEN if committed_label != config.CMD_DEL else ui.RED
    ui.flash_border(frame, 0.8 * strength, color)
    text = "+" + DISPLAY_NAMES.get(committed_label, committed_label)
    w = frame.shape[1]
    y = int(110 - 30 * (1 - strength))  # drift upward as it fades
    ui.put_text(frame, text, (w - 40 - ui.text_width(text, 1.6, 3, ui.FONT_BOLD), y),
                1.6, color, 3, ui.FONT_BOLD)


def main():
    try:
        predictor = StaticPredictor()
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(f"[ERROR] {err}")
    print(f"[INFO] Loaded model: {predictor.metadata}")
    print(__doc__.split("Run from")[0])

    tts = SpeechService()
    print("[INFO] TTS voices, in order: " + " -> ".join(tts.available or ["console"]))
    for err in tts.errors:
        print(f"[WARN] {err}")

    cap = open_camera()
    extractor = HandsFeatureExtractor()
    hold_timer = HoldTimer()
    sentence = SentenceBuilder(end_formatter=punctuate if config.AUTO_PUNCTUATE else None)

    last_commit_label, last_commit_time = None, 0.0
    # Text spoken because of END; cleared from the screen once speech ends.
    clear_after_speech = None
    fps, fps_t0, fps_frames = 0.0, time.time(), 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("[WARN] Failed to read from camera.")
                break
            now = time.time()

            # 1) Landmarks -> features.
            feats = extractor.process(frame)
            extractor.draw(frame, feats)

            # 2) Features -> (label, confidence).
            label, confidence = predictor.predict(feats.vector, feats.num_hands)
            confident = confidence >= config.MIN_CONFIDENCE

            # 3) Debounce with the hold timer, 4) update the sentence.
            hold = hold_timer.update(label, now, confident)
            if hold.committed:
                if sentence.apply(hold.committed):
                    last_commit_label, last_commit_time = hold.committed, now
                    print(f"[COMMIT] {hold.committed:<6} -> \"{sentence.text}\"")
                    if hold.committed == config.CMD_END and sentence.completed:
                        # Non-blocking: queued to the TTS worker thread.
                        if tts.speak(sentence.text):
                            clear_after_speech = sentence.text
                            print(f"[SPEAK]  \"{sentence.text}\"")

            # Auto-clear once the END speech has finished, unless the user has
            # already started (or edited) another sentence in the meantime.
            if clear_after_speech is not None and not tts.is_speaking:
                if (config.AUTO_CLEAR_AFTER_SPEECH and sentence.completed
                        and sentence.text == clear_after_speech):
                    sentence.clear()
                clear_after_speech = None

            # 5) Draw.
            draw_prediction_panel(frame, label, confidence, hold, feats.num_hands)
            draw_commit_cue(frame, last_commit_label, last_commit_time, now)
            draw_sentence_banner(frame, sentence, now, tts)

            fps_frames += 1
            if now - fps_t0 >= 1.0:
                fps, fps_t0, fps_frames = fps_frames / (now - fps_t0), now, 0
            ui.put_text(frame, f"{fps:4.1f} FPS", (frame.shape[1] - 120, 30),
                        0.6, ui.GREY, 1)
            ui.put_text(frame, "S: speak  C: clear  Q: quit",
                        (frame.shape[1] - 260, 55), 0.5, ui.GREY, 1)

            cv2.imshow(WINDOW, frame)

            # Keyboard shortcuts.
            key = cv2.waitKeyEx(1)
            if key in KEYS_QUIT:
                break
            if key in KEYS_SPEAK:
                if tts.is_speaking:
                    print("[INFO] Already speaking.")
                elif not tts.speak(sentence.text if sentence.completed
                                   or not config.AUTO_PUNCTUATE
                                   else punctuate(sentence.text)):
                    print("[INFO] Nothing to speak yet.")
            elif key in KEYS_CLEAR:
                sentence.clear()
                hold_timer.reset()
                clear_after_speech = None
            elif key == KEY_BACKSPACE:
                sentence.apply(config.CMD_DEL)

            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        tts.close()
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()

    if sentence.text:
        print(f"\n[INFO] Final sentence: {sentence.text}")


if __name__ == "__main__":
    main()
