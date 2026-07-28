"""Locust load test: floods /predict (and checks /health) against the API.

Run against the nginx load balancer in front of the scaled `api` service, e.g.:
    locust -f locust/locustfile.py --host http://localhost:8088
"""
import os
import random
from pathlib import Path

from locust import HttpUser, between, task

SAMPLE_DIR = Path(os.environ.get("LOCUST_SAMPLE_DIR", "data/train/sample"))
SAMPLE_FILES = list(SAMPLE_DIR.rglob("*.wav")) if SAMPLE_DIR.exists() else []


class SoundClassifierUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(5)
    def predict(self):
        if not SAMPLE_FILES:
            return
        file_path = random.choice(SAMPLE_FILES)
        with open(file_path, "rb") as f:
            self.client.post(
                "/predict",
                files={"file": (file_path.name, f, "audio/wav")},
                name="/predict",
            )

    @task(1)
    def health(self):
        self.client.get("/health")
