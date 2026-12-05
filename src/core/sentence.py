"""
Pure (camera-free) logic that turns a stream of predictions into text.

- `HoldTimer` debounces predictions: a sign has to be held steadily for
  HOLD_SECONDS before it is "committed", so transitions between signs do not
  produce stray or duplicated letters.
- `SentenceBuilder` applies committed labels (letters, SPACE, DEL, END) to the
  sentence buffer.

3_inference.py speaks the sentence (core/tts.py) when `apply()` commits END
and `completed` becomes True.
"""

from dataclasses import dataclass
from typing import Callable, Optional

from core import config


@dataclass
class HoldState:
    candidate: Optional[str]  # label currently being held (None = nothing)
    progress: float           # 0..1 fill of the hold timer
    locked: bool              # True after a commit until the sign changes
    committed: Optional[str]  # label committed on THIS update, else None


class HoldTimer:
    """
    Commits a label once it has been predicted continuously for `hold_seconds`.

    After a commit the timer locks: the same label will not fire again until
    another sign is confidently recognised or the hand leaves the frame. To
    type a double letter, briefly drop your hand out of view and sign it again.
    """

    def __init__(self, hold_seconds: float = config.HOLD_SECONDS):
        self.hold_seconds = hold_seconds
        self.reset()

    def reset(self) -> None:
        self._candidate: Optional[str] = None
        self._start: float = 0.0
        self._locked: bool = False

    def update(self, label: Optional[str], now: float,
               confident: bool = True) -> HoldState:
        """
        label:     predicted label, or None when no hand is visible.
        confident: False when the model is unsure about `label`.
        """
        # No hand in view: full reset, which also unlocks repeated letters.
        if label is None:
            self.reset()
            return HoldState(None, 0.0, False, None)

        # Unsure frame: restart the hold, but keep the lock so a wobble while
        # still holding a just-committed sign does not type it twice.
        if not confident:
            self._start = now
            return HoldState(None, 0.0, self._locked, None)

        # A new sign appeared: restart the timer.
        if label != self._candidate:
            self._candidate = label
            self._start = now
            self._locked = False

        if self._locked:
            return HoldState(label, 1.0, True, None)

        progress = (now - self._start) / self.hold_seconds
        if progress >= 1.0:
            self._locked = True
            return HoldState(label, 1.0, True, label)
        return HoldState(label, progress, False, None)


class SentenceBuilder:
    """
    Accumulates committed labels into a sentence.

    `end_formatter` turns the raw buffer into the finished sentence on END
    (e.g. core.punctuation.punctuate: "HOW ARE YOU" -> "How are you?").
    Without one, END just appends a period.
    """

    def __init__(self, end_formatter: Optional[Callable[[str], str]] = None):
        self.end_formatter = end_formatter
        self.text: str = ""
        self.completed: bool = False
        self.last_event: Optional[str] = None  # last label that changed the text
        self._raw_before_end: str = ""         # restored when DEL undoes END

    def clear(self) -> None:
        self.text = ""
        self.completed = False
        self.last_event = None
        self._raw_before_end = ""

    def apply(self, label: str) -> bool:
        """Apply one committed label. Returns True if the sentence changed."""
        before = (self.text, self.completed)

        if label == config.CMD_SPACE:
            # No leading / double spaces, and nothing after a finished sentence.
            if not self.completed and self.text and not self.text.endswith(" "):
                self.text += " "

        elif label == config.CMD_DEL:
            if self.completed:
                # Undo END: back to the raw text as it was, keep editing.
                self.completed = False
                self.text = self._raw_before_end
            else:
                self.text = self.text[:-1]

        elif label == config.CMD_END:
            if not self.completed and self.text.strip():
                self._raw_before_end = self.text.rstrip()
                if self.end_formatter:
                    self.text = self.end_formatter(self._raw_before_end)
                else:
                    self.text = self._raw_before_end + "."
                self.completed = True

        else:  # a letter
            if self.completed:
                # First letter after a finished sentence starts a new one.
                self.text = ""
                self.completed = False
            self.text += label

        changed = (self.text, self.completed) != before
        if changed:
            self.last_event = label
        return changed
