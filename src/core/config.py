"""
Central configuration for HandVoice.

Every script imports its paths, class list and tuning knobs from here, so
Phase 2 (Holistic + LSTM/GRU + TTS) only has to add new constants instead of
hunting through three scripts.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

STATIC_DATA_CSV = DATA_DIR / "gestures.csv"
STATIC_MODEL_PATH = MODELS_DIR / "static_model.pkl"

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
# All 26 letters. J and Z are motion signs in ASL; here they are recorded as
# static END-POSES (J: pinky hooked inward, Z: index finger angled diagonally).
LETTER_CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
CMD_SPACE = "SPACE"  # open palm / high-five
CMD_DEL = "DEL"      # thumbs down
CMD_END = "END"      # double thumbs up (two hands)
COMMAND_CLASSES = [CMD_SPACE, CMD_DEL, CMD_END]

STATIC_CLASSES = LETTER_CLASSES + COMMAND_CLASSES  # 29 classes: A-Z, SPACE, DEL, END

# How many hands each class needs. Used by the collector to reject frames
# with the wrong hand count, which keeps the dataset clean.
HANDS_REQUIRED = {c: 1 for c in STATIC_CLASSES}
HANDS_REQUIRED[CMD_END] = 2

# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
MAX_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3                                       # x, y, z
FEATURES_PER_HAND = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
FEATURE_DIM = FEATURES_PER_HAND * MAX_HANDS                   # 126

FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_DIM)]
LABEL_COLUMN = "label"

# --------------------------------------------------------------------------- #
# MediaPipe
# --------------------------------------------------------------------------- #
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIRROR_VIEW = True  # flip horizontally so the preview behaves like a mirror

# --------------------------------------------------------------------------- #
# Data collection
# --------------------------------------------------------------------------- #
TARGET_SAMPLES_PER_CLASS = 100
RECORD_COUNTDOWN_SEC = 2.0  # time to get into position after pressing record

# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
HOLD_SECONDS = 1.2          # how long a sign must be held to be accepted
MIN_CONFIDENCE = 0.60       # below this the prediction is treated as "unsure"
SMOOTHING_WINDOW = 5        # frames of probability averaging (reduces flicker)
COMMIT_FLASH_SEC = 0.35     # duration of the visual cue after a commit

# --------------------------------------------------------------------------- #
# Text-to-speech
# --------------------------------------------------------------------------- #
# Primary voice: Microsoft neural voices through edge-tts. Natural and
# expressive, but ONLINE: the sentence text is sent to Microsoft's service.
# Other good male voices: "en-US-GuyNeural", "en-US-BrianNeural",
# "en-US-ChristopherNeural". List all: .venv\Scripts\edge-tts --list-voices
TTS_USE_NEURAL = True
TTS_NEURAL_VOICE = "en-US-AndrewNeural"
TTS_NEURAL_RATE = "+0%"        # e.g. "-10%" slower, "+10%" faster
TTS_NEURAL_PITCH = "+0Hz"      # e.g. "-5Hz" deeper
TTS_NEURAL_TIMEOUT_SEC = 8.0   # give up and use the offline voice after this
TTS_NEURAL_RETRY_SEC = 30.0    # after a failure, stay offline this long

# Offline fallback: the installed Windows voice whose name contains this.
TTS_OFFLINE_VOICE_HINT = "David"   # male en-US voice that ships with Windows
TTS_OFFLINE_RATE = 0               # SAPI rate: -10 (slow) .. 10 (fast)

AUTO_PUNCTUATE = True           # add commas / ? / capitals before speaking
AUTO_CLEAR_AFTER_SPEECH = True  # clear the sentence once END speech finishes
