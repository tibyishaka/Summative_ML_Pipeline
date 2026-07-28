"""Single-clip inference: load the saved model and classify one audio file."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.model import load_label_encoder, load_model
from src.preprocessing import (
    CLASS_NAMES,
    SAMPLE_RATE,
    extract_features_from_bytes,
    extract_features_from_file,
    extract_mfcc,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "urban_sound_cnn.h5"
DEFAULT_ENCODER_PATH = Path(__file__).resolve().parent.parent / "models" / "label_encoder.pkl"


class SoundClassifier:
    """Thin wrapper that loads the model once and serves predictions.

    Kept as a class (rather than module-level globals) so the API can hold a
    single instance and swap it out cleanly after a retrain.
    """

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, encoder_path: str | Path = DEFAULT_ENCODER_PATH):
        self.model_path = Path(model_path)
        self.encoder_path = Path(encoder_path)
        self.model = load_model(self.model_path)
        self.class_names = (
            load_label_encoder(self.encoder_path) if self.encoder_path.exists() else CLASS_NAMES
        )
        self._warm_up()

    def reload(self) -> None:
        """Re-read the model + label encoder from disk (called after a retrain)."""
        self.model = load_model(self.model_path)
        self.class_names = (
            load_label_encoder(self.encoder_path) if self.encoder_path.exists() else CLASS_NAMES
        )
        self._warm_up()

    def _warm_up(self) -> None:
        """Run one dummy request through the full pipeline (MFCC extraction +
        model inference) so first-call costs happen at load time, not on a
        live request.

        Two separate things get JIT-compiled/traced on their first real call:
        librosa's MFCC extraction (backed by numba, which compiles on first
        use) and Keras's prediction graph. On CPU-constrained hosts (e.g. a
        free-tier cloud instance) either of those first-call costs alone can
        be large enough to blow a request timeout or memory budget if it
        happens mid-request instead of during startup.
        """
        dummy_audio = np.zeros(SAMPLE_RATE * 4, dtype=np.float32)
        mfcc = extract_mfcc(dummy_audio, SAMPLE_RATE)
        self._predict_from_features(mfcc)

    def _predict_from_features(self, mfcc: np.ndarray) -> dict:
        batch = mfcc[np.newaxis, ..., np.newaxis]
        proba = self.model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(proba))
        return {
            "predicted_class": self.class_names[pred_idx],
            "confidence": float(proba[pred_idx]),
            "probabilities": {name: float(p) for name, p in zip(self.class_names, proba)},
        }

    def predict_file(self, file_path: str | Path) -> dict:
        mfcc = extract_features_from_file(file_path)
        return self._predict_from_features(mfcc)

    def predict_bytes(self, file_bytes: bytes, suffix: str = ".wav") -> dict:
        mfcc = extract_features_from_bytes(file_bytes, suffix=suffix)
        return self._predict_from_features(mfcc)
