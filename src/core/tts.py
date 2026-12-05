"""
Non-blocking text-to-speech.

`SpeechService` owns ONE background worker thread. `speak()` only puts text on
a queue and returns at once, so the OpenCV loop never freezes.

Voices, tried in order for every sentence:
  1. Neural voice via edge-tts (default en-US-AndrewNeural). Natural and
     expressive; needs internet. Audio is synthesized to memory and played
     with pygame. If it fails or times out, the next voice is used and the
     neural voice is skipped for TTS_NEURAL_RETRY_SEC.
  2. Windows SAPI via pywin32 (offline, male "David" voice by default).
  3. pyttsx3 (offline, cross-platform; fresh engine per sentence to avoid its
     known hang on repeated runAndWait() calls).
  4. Console: prints the text if nothing else works.
"""

import asyncio
import io
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from typing import Optional

from core import config
from core.punctuation import punctuate

_STOP = object()  # sentinel that shuts the worker down


def speakable(text: str) -> str:
    """Normalize whitespace. Raw ALL-CAPS fingerspelling (which engines read
    as acronyms, "USE" -> "U-S-E") is punctuated and sentence-cased first."""
    text = " ".join(text.split())
    if text and not any(c.islower() for c in text):
        text = punctuate(text)
    return text


# --------------------------------------------------------------------------- #
# Backends. Each is created inside the worker thread and exposes:
#   name, voice_name, online (bool), say(text, cancel_event), close()
# say() raises on failure so the service can fall back to the next backend.
# --------------------------------------------------------------------------- #
class _EdgeNeuralBackend:
    online = True

    def __init__(self):
        import edge_tts  # noqa: F401  (fail early if missing)
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        self._pygame = pygame
        pygame.mixer.init()
        self.voice_name = config.TTS_NEURAL_VOICE
        self.name = "edge-tts neural"
        self._cache: "OrderedDict[str, bytes]" = OrderedDict()  # text -> mp3

    def _synthesize(self, text: str) -> bytes:
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]

        import edge_tts

        async def run() -> bytes:
            communicate = edge_tts.Communicate(
                text, config.TTS_NEURAL_VOICE,
                rate=config.TTS_NEURAL_RATE, pitch=config.TTS_NEURAL_PITCH)
            audio = bytearray()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
            return bytes(audio)

        audio = asyncio.run(asyncio.wait_for(run(), config.TTS_NEURAL_TIMEOUT_SEC))
        if not audio:
            raise RuntimeError("edge-tts returned no audio")
        self._cache[text] = audio
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        return audio

    def say(self, text: str, cancel: threading.Event, on_audio_start=None) -> None:
        audio = self._synthesize(text)
        if cancel.is_set():
            return
        music = self._pygame.mixer.music
        music.load(io.BytesIO(audio), "mp3")
        music.play()
        if on_audio_start:
            on_audio_start()
        while music.get_busy():
            if cancel.is_set():
                music.stop()
                break
            time.sleep(0.03)
        music.unload()

    def close(self) -> None:
        try:
            self._pygame.mixer.quit()
        except Exception:
            pass


class _SapiBackend:
    """Windows SAPI 5 voice (offline). Must be created inside the worker."""

    online = False
    name = "Windows SAPI (offline)"
    _ASYNC, _PURGE = 1, 2  # SpeechVoiceSpeakFlags

    def __init__(self):
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        self._voice = win32com.client.Dispatch("SAPI.SpVoice")
        self._voice.Rate = config.TTS_OFFLINE_RATE
        voices = self._voice.GetVoices()
        descriptions = [voices.Item(i).GetDescription() for i in range(voices.Count)]
        # Preferred voice by hint, otherwise any English voice.
        for hint in (config.TTS_OFFLINE_VOICE_HINT, "English"):
            match = next((i for i, d in enumerate(descriptions)
                          if hint.lower() in d.lower()), None)
            if match is not None:
                self._voice.Voice = voices.Item(match)
                break
        self.voice_name = self._voice.Voice.GetDescription()

    def say(self, text: str, cancel: threading.Event, on_audio_start=None) -> None:
        self._voice.Speak(text, self._ASYNC)
        if on_audio_start:
            on_audio_start()
        while not self._voice.WaitUntilDone(50):  # poll so we can interrupt
            if cancel.is_set():
                self._voice.Speak("", self._ASYNC | self._PURGE)
                break

    def close(self) -> None:
        import pythoncom
        self._voice = None
        pythoncom.CoUninitialize()


class _Pyttsx3Backend:
    online = False
    name = "pyttsx3 (offline)"

    def __init__(self):
        import pyttsx3  # noqa: F401
        self.voice_name = "default"

    def say(self, text: str, cancel: threading.Event, on_audio_start=None) -> None:
        import pyttsx3
        engine = pyttsx3.init()
        for v in engine.getProperty("voices"):
            if config.TTS_OFFLINE_VOICE_HINT.lower() in (v.name or "").lower():
                engine.setProperty("voice", v.id)
                self.voice_name = v.name
                break
        if on_audio_start:
            on_audio_start()
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def close(self) -> None:
        pass


class _ConsoleBackend:
    online = False
    name = "console (no TTS engine)"
    voice_name = "-"

    def say(self, text: str, cancel: threading.Event, on_audio_start=None) -> None:
        print(f"[TTS] {text}")

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #
class SpeechService:
    def __init__(self, use_neural: bool = config.TTS_USE_NEURAL):
        self._queue: "queue.Queue" = queue.Queue()
        self._cancel = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._pending = 0              # queued + in progress
        self._use_neural = use_neural

        # Read by the UI (plain attribute reads are thread-safe enough here).
        self.phase: Optional[str] = None      # None | "preparing" | "speaking"
        self.current_voice: str = ""          # voice used for the latest text
        self.current_online: bool = False
        self.available: list = []             # "name: voice" per backend
        self.errors: list = []                # init / runtime problems

        self._thread = threading.Thread(target=self._run, name="HandVoice-TTS",
                                        daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10.0)

    # ---- public API (main thread) ---------------------------------------- #
    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._pending > 0

    def speak(self, text: str) -> bool:
        """Queue text to be spoken. Returns False if there is nothing to say."""
        text = speakable(text)
        if not text.strip(" .,?!"):
            return False
        with self._lock:
            self._pending += 1
        self._queue.put(text)
        return True

    def close(self, timeout: float = 1.0) -> None:
        """Stop any speech in progress and shut the worker down."""
        self._cancel.set()
        self._queue.put(_STOP)
        self._thread.join(timeout)

    # ---- worker thread --------------------------------------------------- #
    def _create_backends(self) -> list:
        classes = []
        if self._use_neural:
            classes.append(_EdgeNeuralBackend)
        if sys.platform.startswith("win"):
            classes.append(_SapiBackend)
        classes.append(_Pyttsx3Backend)

        backends = []
        for cls in classes:
            try:
                backend = cls()
                backends.append(backend)
                self.available.append(f"{backend.name}: {backend.voice_name}")
            except Exception as err:
                self.errors.append(f"{cls.__name__} unavailable: {err}")
            if len([b for b in backends if not b.online]) >= 1:
                break  # one working offline fallback is enough
        backends.append(_ConsoleBackend())
        return backends

    def _speak_one(self, text: str, backends: list, offline_until: dict) -> None:
        for backend in backends:
            if time.monotonic() < offline_until.get(backend.name, 0):
                continue
            if self._cancel.is_set():
                return
            self.phase = "preparing"
            self.current_voice = backend.voice_name
            self.current_online = backend.online

            def started():
                self.phase = "speaking"

            try:
                backend.say(text, self._cancel, started)
                return
            except Exception as err:
                reason = f"{type(err).__name__}: {err}" if str(err) else type(err).__name__
                msg = f"{backend.name} failed ({reason}); using fallback voice"
                print(f"[TTS] {msg}")
                self.errors.append(msg)
                if backend.online:
                    offline_until[backend.name] = (time.monotonic()
                                                   + config.TTS_NEURAL_RETRY_SEC)

    def _run(self) -> None:
        backends = self._create_backends()
        offline_until: dict = {}
        self._ready.set()
        try:
            while True:
                text = self._queue.get()
                if text is _STOP:
                    break
                try:
                    self._speak_one(text, backends, offline_until)
                finally:
                    self.phase = None
                    with self._lock:
                        self._pending -= 1
        finally:
            for backend in backends:
                try:
                    backend.close()
                except Exception:
                    pass
