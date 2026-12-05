"""
Model wrappers used at inference time.

`StaticPredictor` loads the scikit-learn bundle saved by 2_train_model.py and
returns a (label, confidence) pair per frame, with short probability smoothing.
Phase 2 can add a `SequencePredictor` (LSTM/GRU over a sliding window of
frames) exposing the same `predict()` / `reset()` methods.
"""

from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np

from core import config


def save_model_bundle(path: Path, model, classes, metadata: dict) -> None:
    """Save model + everything needed to use it safely later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "classes": list(classes),
            "feature_dim": config.FEATURE_DIM,
            "metadata": metadata,
        },
        path,
    )


class StaticPredictor:
    def __init__(self, model_path: Path = config.STATIC_MODEL_PATH,
                 smoothing_window: int = config.SMOOTHING_WINDOW):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run src/2_train_model.py first.")
        bundle = joblib.load(model_path)
        if bundle.get("feature_dim") != config.FEATURE_DIM:
            raise ValueError(
                f"Model expects {bundle.get('feature_dim')} features, "
                f"config says {config.FEATURE_DIM}. Retrain the model.")
        self.model = bundle["model"]
        self.classes = list(self.model.classes_)
        self.metadata = bundle.get("metadata", {})
        self._history = deque(maxlen=max(1, smoothing_window))

    def reset(self) -> None:
        self._history.clear()

    def predict(self, vector: np.ndarray, num_hands: int
                ) -> Tuple[Optional[str], float]:
        """
        Returns (label, confidence). label is None when no hand is visible.
        Probabilities are averaged over the last few frames to reduce flicker.
        """
        if num_hands == 0:
            self.reset()
            return None, 0.0

        probs = self.model.predict_proba(vector.reshape(1, -1))[0]
        self._history.append(probs)
        avg = np.mean(self._history, axis=0)

        # Sanity gate: END is a two-handed sign, so it needs two hands in view.
        if num_hands < config.HANDS_REQUIRED.get(config.CMD_END, 2) \
                and config.CMD_END in self.classes:
            avg = avg.copy()
            avg[self.classes.index(config.CMD_END)] = 0.0
            total = avg.sum()
            if total > 0:
                avg /= total

        best = int(np.argmax(avg))
        return self.classes[best], float(avg[best])
