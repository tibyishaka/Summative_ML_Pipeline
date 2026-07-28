"""Audio loading and feature extraction for the UrbanSound8K pipeline.

Every clip is converted into a fixed-size MFCC "image" (n_mfcc x time_steps)
so it can be fed to a 2D CNN, and so a single uploaded clip at inference time
goes through exactly the same transform as the training data.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

SAMPLE_RATE = 22050
N_MFCC = 40
MAX_PAD_LEN = 174  # ~4s of audio at the default hop_length=512, sr=22050
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3")

# UrbanSound8K classID -> class name, fixed by the dataset's own metadata.
CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Load the UrbanSound8K metadata CSV (slice_file_name, fold, classID, class, ...)."""
    return pd.read_csv(csv_path)


def _pad_or_truncate(mfcc: np.ndarray, max_pad_len: int = MAX_PAD_LEN) -> np.ndarray:
    n_frames = mfcc.shape[1]
    if n_frames < max_pad_len:
        pad_width = max_pad_len - n_frames
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_pad_len]
    return mfcc


def extract_mfcc(
    audio: np.ndarray,
    sr: int,
    n_mfcc: int = N_MFCC,
    max_pad_len: int = MAX_PAD_LEN,
) -> np.ndarray:
    """Extract a fixed-size (n_mfcc, max_pad_len) MFCC array from raw audio samples."""
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=n_mfcc)
    return _pad_or_truncate(mfcc, max_pad_len)


def extract_features_from_file(file_path: str | Path) -> np.ndarray:
    """Load a wav file from disk and extract its MFCC feature array."""
    audio, sr = librosa.load(file_path, sr=None, mono=True)
    return extract_mfcc(audio, sr)


def extract_features_from_bytes(file_bytes: bytes, suffix: str = ".wav") -> np.ndarray:
    """Load an audio file (.wav or .mp3) from an in-memory buffer (e.g. an API
    upload) and extract MFCCs.

    Written to a temp file first rather than read straight from memory: wav
    decodes fine from an in-memory buffer, but librosa's mp3 path shells out
    to ffmpeg, which needs a real filesystem path.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return extract_features_from_file(tmp_path)
    finally:
        os.unlink(tmp_path)


def get_audio_duration(file_path: str | Path) -> float:
    """Return a clip's duration in seconds, used for EDA."""
    return librosa.get_duration(path=str(file_path))


def build_dataset(
    metadata_df: pd.DataFrame,
    audio_dir: str | Path,
    folds: list[int] | None = None,
    cache_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) arrays from the metadata CSV + fold audio directories.

    X has shape (n_samples, N_MFCC, MAX_PAD_LEN, 1); y holds integer classIDs.
    Results are cached to `cache_path` (a .npz file) since MFCC extraction over
    the full dataset is the slow part and both training and retraining reuse it.
    """
    if cache_path is not None and Path(cache_path).exists():
        cached = np.load(cache_path)
        return cached["X"], cached["y"]

    audio_dir = Path(audio_dir)
    df = metadata_df if folds is None else metadata_df[metadata_df["fold"].isin(folds)]

    features, labels = [], []
    for _, row in df.iterrows():
        file_path = audio_dir / f"fold{row['fold']}" / row["slice_file_name"]
        if not file_path.exists():
            continue
        try:
            mfcc = extract_features_from_file(file_path)
        except Exception:
            continue
        features.append(mfcc)
        labels.append(row["classID"])

    X = np.array(features)[..., np.newaxis]
    y = np.array(labels)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y)

    return X, y


def build_dataset_from_directory(class_dir_root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) from a folder-of-folders layout: <root>/<class_name>/*.wav.

    Used for uploaded retraining data, which arrives as class-labeled folders
    rather than the UrbanSound8K fold+CSV layout.
    """
    class_dir_root = Path(class_dir_root)
    features, labels = [], []
    for class_name, class_id in CLASS_TO_ID.items():
        class_dir = class_dir_root / class_name
        if not class_dir.exists():
            continue
        audio_files = [
            f for ext in SUPPORTED_AUDIO_EXTENSIONS for f in class_dir.glob(f"*{ext}")
        ]
        for file_path in audio_files:
            try:
                mfcc = extract_features_from_file(file_path)
            except Exception:
                continue
            features.append(mfcc)
            labels.append(class_id)

    if not features:
        return np.empty((0, N_MFCC, MAX_PAD_LEN, 1)), np.empty((0,), dtype=int)

    X = np.array(features)[..., np.newaxis]
    y = np.array(labels)
    return X, y
