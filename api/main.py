"""FastAPI service: predict, bulk upload, retrain, health, and viz-data endpoints."""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import model as model_lib  # noqa: E402
from src.preprocessing import (  # noqa: E402
    CLASS_NAMES,
    SUPPORTED_AUDIO_EXTENSIONS,
    build_dataset,
    build_dataset_from_directory,
    load_metadata,
)
from src.prediction import SoundClassifier  # noqa: E402

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
UPLOADS_DIR = DATA_DIR / "uploads"
STATE_PATH = MODELS_DIR / "pipeline_state.json"
TRAIN_CACHE = DATA_DIR / "train" / "mfcc_train.npz"
TEST_CACHE = DATA_DIR / "test" / "mfcc_test.npz"
METADATA_CSV = DATA_DIR / "raw" / "UrbanSound8K.csv"
AUDIO_DIR = DATA_DIR / "raw"
MODEL_PATH = MODELS_DIR / "urban_sound_cnn.h5"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
AUTO_RETRAIN_THRESHOLD = 20

app = FastAPI(title="Urban Sound Classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
classifier: SoundClassifier | None = None
retrain_jobs: dict[str, dict] = {}


def _load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {"total_uploads": 0, "last_auto_retrain_at_uploads": 0}


def _save_state(state: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state))


@app.on_event("startup")
def _startup() -> None:
    global classifier
    if MODEL_PATH.exists():
        classifier = SoundClassifier(MODEL_PATH, ENCODER_PATH)


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - START_TIME, 1),
        "model_loaded": classifier is not None,
    }


@app.get("/model/info")
def model_info():
    if not MODEL_PATH.exists():
        raise HTTPException(404, "No trained model yet")
    state = _load_state()
    return {
        "model_path": str(MODEL_PATH.relative_to(ROOT_DIR)),
        "last_modified": MODEL_PATH.stat().st_mtime,
        "class_names": classifier.class_names if classifier else CLASS_NAMES,
        "pending_uploads": state["total_uploads"] - state["last_auto_retrain_at_uploads"],
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if classifier is None:
        raise HTTPException(503, "Model not loaded yet")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(400, f"Only {', '.join(SUPPORTED_AUDIO_EXTENSIONS)} files are supported")
    file_bytes = await file.read()
    try:
        result = classifier.predict_bytes(file_bytes, suffix=suffix)
    except Exception as exc:
        raise HTTPException(400, f"Could not process audio: {exc}")
    return result


@app.post("/upload-data")
async def upload_data(class_name: str, files: list[UploadFile] = File(...)):
    if class_name not in CLASS_NAMES:
        raise HTTPException(400, f"class_name must be one of {CLASS_NAMES}")

    target_dir = UPLOADS_DIR / class_name
    target_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in files:
        if Path(f.filename).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        dest = target_dir / f"{uuid.uuid4().hex}_{f.filename}"
        dest.write_bytes(await f.read())
        saved.append(dest.name)

    state = _load_state()
    state["total_uploads"] += len(saved)
    auto_triggered = False
    if state["total_uploads"] - state["last_auto_retrain_at_uploads"] >= AUTO_RETRAIN_THRESHOLD:
        state["last_auto_retrain_at_uploads"] = state["total_uploads"]
        auto_triggered = True
    _save_state(state)

    job_id = None
    if auto_triggered:
        job_id = _start_retrain_job()

    return {
        "class_name": class_name,
        "files_saved": len(saved),
        "auto_retrain_triggered": auto_triggered,
        "job_id": job_id,
    }


def _run_retrain(job_id: str) -> None:
    global classifier
    job = retrain_jobs[job_id]
    try:
        job["status"] = "running"

        X_train, y_train = build_dataset(
            load_metadata(METADATA_CSV), AUDIO_DIR, folds=list(range(1, 10)), cache_path=TRAIN_CACHE
        )
        X_test, y_test = build_dataset(
            load_metadata(METADATA_CSV), AUDIO_DIR, folds=[10], cache_path=TEST_CACHE
        )

        if UPLOADS_DIR.exists():
            X_up, y_up = build_dataset_from_directory(UPLOADS_DIR)
            if len(X_up):
                import numpy as np

                X_train = np.concatenate([X_train, X_up])
                y_train = np.concatenate([y_train, y_up])

        before_metrics = None
        if classifier is not None:
            before = model_lib.evaluate_model(classifier.model, X_test, y_test)
            before_metrics = {"accuracy": before["accuracy"], "f1_macro": before["f1_macro"]}

        new_model = model_lib.build_model()
        model_lib.train_model(new_model, X_train, y_train, X_test, y_test, epochs=30)
        after = model_lib.evaluate_model(new_model, X_test, y_test)

        model_lib.save_model(new_model, MODEL_PATH)
        model_lib.save_label_encoder(CLASS_NAMES, ENCODER_PATH)

        if classifier is None:
            classifier = SoundClassifier(MODEL_PATH, ENCODER_PATH)
        else:
            classifier.reload()

        job["status"] = "done"
        job["before_metrics"] = before_metrics
        job["after_metrics"] = {"accuracy": after["accuracy"], "f1_macro": after["f1_macro"]}
        job["finished_at"] = time.time()
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)
        job["finished_at"] = time.time()


def _start_retrain_job() -> str:
    job_id = uuid.uuid4().hex
    retrain_jobs[job_id] = {"status": "queued", "started_at": time.time()}
    return job_id


@app.post("/retrain")
def retrain(background_tasks: BackgroundTasks):
    job_id = _start_retrain_job()
    background_tasks.add_task(_run_retrain, job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/retrain/status/{job_id}")
def retrain_status(job_id: str):
    job = retrain_jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job id")
    return job


@app.get("/viz-data")
def viz_data():
    if not METADATA_CSV.exists():
        raise HTTPException(404, "Metadata not available")
    df = load_metadata(METADATA_CSV)
    class_counts = df["class"].value_counts().to_dict()
    duration = (df["end"] - df["start"])
    duration_by_class = duration.groupby(df["class"]).mean().to_dict()
    salience_by_class = df.groupby("class")["salience"].mean().to_dict()
    return {
        "class_counts": class_counts,
        "avg_duration_by_class": duration_by_class,
        "avg_salience_by_class": salience_by_class,
    }
