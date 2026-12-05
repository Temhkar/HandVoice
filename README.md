# HandVoice: static ASL fingerspelling + text-to-speech

Webcam → MediaPipe Hands (up to 2 hands) → 126-feature vector → RandomForest → on-screen sentence → auto-punctuation → natural voice.

There are 29 classes: A–Z (one hand), SPACE (open palm), DEL (thumbs down) and END (double thumbs up).
J and Z are motion signs in ASL, so here they are recorded as static end-poses: J is the pinky hooked inward, Z is the index finger angled diagonally.

## Setup (Windows, Python 3.9–3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Workflow (run from the project root)

1. `python src/1_collect_data.py` collects samples into `data/gestures.csv`.
   Use A/D or the arrow keys to pick a class, then press SPACE. After a 2-second countdown it records 100 frames.
   Move your hand a little while recording (distance, angle, slight rotation) so the model generalizes.
   Existing samples are loaded at startup. Classes still missing samples are shown in red. Press N to jump to the next class below 100 samples.
2. `python src/2_train_model.py` trains the model, prints accuracy and a report, and saves `models/static_model.pkl`.
3. `python src/3_inference.py` runs live fingerspelling. Hold a sign for 1.2 s to add it.
   SPACE = open palm, DEL = thumbs down, END = double thumbs up.
   END punctuates the sentence (capitals, commas, "." or "?"), turns the banner green and speaks it on a background thread. When speech ends, the sentence is cleared.
   DEL right after END undoes it and brings back the raw text.
   Keys: S speaks the current text, C clears, Backspace deletes, Q quits.
   To repeat a letter, drop your hand out of view and sign it again.

## Layout

```
data/                 gestures.csv (created by step 1)
models/               static_model.pkl (created by step 2)
src/
  1_collect_data.py
  2_train_model.py
  3_inference.py
  core/
    config.py         paths, classes, feature sizes, timings: all tuning lives here
    features.py       MediaPipe Hands -> 126-d wrist-normalized vector (+ drawing)
    predictor.py      model bundle save/load, smoothed (label, confidence)
    sentence.py       HoldTimer (debounce) + SentenceBuilder (letters/SPACE/DEL/END)
    punctuation.py    rule-based auto-punctuation: "HOW ARE YOU" -> "How are you?"
    tts.py            SpeechService: background-thread TTS (neural voice, offline fallback)
    camera.py, ui.py  webcam + OpenCV HUD helpers
```

## Feature vector

For each hand, the 21 landmarks (x, y, z) are made relative to the wrist and scaled so the largest coordinate is 1.
Hands are ordered by wrist x-position on screen, leftmost first.
A one-handed sign fills slot 0 (features 0–62), and slot 1 (63–125) stays all zeros.

## Phase 2 hook points

- `core/features.py`: add a `HolisticFeatureExtractor` with the same `process()` / `draw()` interface.
- `core/predictor.py`: add a `SequencePredictor` (LSTM/GRU over a sliding window) with the same `predict()` / `reset()`.

## Text-to-speech

Speech runs in one background worker thread, so the video loop never waits. Voices are tried in this order:

1. **Neural voice: `en-US-AndrewNeural` via edge-tts.** It needs internet, and the sentence text is sent to Microsoft's online TTS service. There is about a 1–2.5 s delay before audio starts; the screen shows "Preparing voice..." during it.
2. **Offline: Windows "Microsoft David" via SAPI.** Used automatically when the neural voice fails or takes longer than 8 s. The neural voice is then skipped for 30 s, and the badge reads "Speaking (offline)".
3. **pyttsx3**, then printing to the console, as last resorts.

Set the voice, rate, pitch and timeouts in `config.py` (`TTS_NEURAL_*`, `TTS_OFFLINE_*`).
Other male neural voices: `en-US-GuyNeural`, `en-US-BrianNeural`, `en-US-ChristopherNeural`.
Set `TTS_USE_NEURAL = False` to stay fully offline.

## Auto-punctuation

`core/punctuation.py` formats the raw fingerspelled text before it is shown and spoken:

- capitalizes the sentence start and "I"
- restores contractions ("DONT" becomes "don't"; "LETS" at the start becomes "Let's")
- adds commas before contrast words ("lives, not war", "tired, but happy"), after greetings ("Hello, ...") and before a closing "please"
- ends with "?" when the sentence opens with a question word or auxiliary verb (how, what, can, is, do, ...), otherwise "."

It is rule-based, so it is offline and instant, but it does not understand grammar.
It also cannot know most names; the exception is the word after "my name is" / "called".
Turn it off with `AUTO_PUNCTUATE = False`.
