# Urban Sound Classification: ML Pipeline

An end-to-end machine learning pipeline that classifies short urban audio clips (e.g. car horn, siren, dog bark, drilling) into 10 categories using the [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k) dataset. The pipeline covers data acquisition, preprocessing, model training/evaluation, a retrainable model served behind a FastAPI backend, a Streamlit dashboard for predictions/visualizations/retraining, containerized deployment, and load testing.

## Video Demo

[Youtube Link](https://youtu.be/pEOoi4IHVeM)

## Live URLs

- API: [urban-sound-api-qad7.onrender.com](https://urban-sound-api-qad7.onrender.com) ([interactive docs](https://urban-sound-api-qad7.onrender.com/docs))
- UI: [urban-sound-ui.onrender.com](https://urban-sound-ui.onrender.com)

## Project Description

Urban environments produce a huge variety of ambient noise (car horns, sirens, drilling, dogs barking) that's useful to recognize automatically for things like noise-complaint triage, smart city monitoring, or accessibility tools. This project builds a full machine learning pipeline around that problem, not just a model:

- **Data acquisition**: [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k), 8732 labeled clips across 10 classes, fetched programmatically via the Kaggle API.
- **Preprocessing**: every clip is converted to a fixed-size MFCC array (`src/preprocessing.py`) so a 2D CNN can treat it like an image.
- **Model**: a small Keras CNN (`src/model.py`), evaluated on accuracy, precision, recall, F1, ROC-AUC, and a full confusion matrix, all documented in `notebook/urban_sound_classification.ipynb`.
- **Serving**: a FastAPI backend (`api/main.py`) exposing prediction, bulk upload, retraining, health, and visualization-data endpoints.
- **UI**: a Streamlit dashboard (`ui/app.py`) for predicting a single clip, browsing dataset visualizations, uploading bulk data, triggering retraining, and monitoring API uptime/model status.
- **Retraining**: uploading enough new clips automatically queues a retrain; there's also a manual "Retrain Model Now" button. Either way, the API reloads the newly trained model in place without a restart.
- **Ops**: the API and UI are each containerized, `docker-compose` can scale the API to multiple replicas behind an nginx load balancer, and Locust is used to flood the API and compare latency/throughput at different replica counts. Both services deploy to Render.

## Model Performance

Evaluated on fold 10 (837 clips), held out from training entirely:

| Metric | Score |
|---|---|
| Accuracy | 0.762 |
| Precision (macro) | 0.782 |
| Recall (macro) | 0.782 |
| F1 (macro) | 0.774 |
| ROC-AUC (macro, one-vs-rest) | 0.966 |

`gun_shot` (F1 0.95) and `jackhammer` (F1 0.91) are the easiest classes to separate; `siren` (F1 0.62) and `drilling` (F1 0.67) are the hardest, consistent with the salience/duration patterns explored in the notebook's EDA section. Full classification report and confusion matrix are in `notebook/urban_sound_classification.ipynb`.

## Repository Structure

```text
Summative_ML_Pipeline/
├── README.md
├── notebook/                  # EDA, training, evaluation notebook
├── src/
│   ├── preprocessing.py       # audio loading, MFCC feature extraction, dataset building
│   ├── model.py                # model architecture, training, evaluation
│   └── prediction.py           # single-file inference
├── data/
│   ├── train/
│   └── test/
├── models/                     # saved .h5 model + label encoder
├── api/                        # FastAPI service
├── ui/                         # Streamlit dashboard
├── nginx/                      # load balancer config (for Docker scaling demo)
├── locust/                     # load test script
├── docker-compose.yml
├── render.yaml
└── requirements.txt
```

## Setup

### 1. Clone and install dependencies

```bash
git clone <this-repo-url>
cd Summative_ML_Pipeline
python -m venv .venv
```

On Windows, create the venv **outside** any deeply-nested or cloud-synced folder (e.g. `C:\venvs\summative_ml_pipeline`) instead of inside the repo. TensorFlow ships very deeply nested header paths, and combined with a long repo path this can exceed Windows' 260-character path limit and abort the install. macOS/Linux users can ignore this and use a normal in-repo `.venv`.

```bash
# Windows example
python -m venv C:\venvs\summative_ml_pipeline
C:\venvs\summative_ml_pipeline\Scripts\pip install -r requirements.txt

# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the dataset

Requires a free [Kaggle](https://www.kaggle.com) account:

1. Kaggle account settings → API → Create New Token. This gives you either a `kaggle.json` file, or an API token string depending on your Kaggle account's current auth method.
2. Place credentials where the `kaggle` CLI expects them: `kaggle.json` in `~/.kaggle/kaggle.json`, or a bare token in `~/.kaggle/access_token`.
3. Visit the [UrbanSound8K dataset page](https://www.kaggle.com/datasets/chrisfilo/urbansound8k) on Kaggle once and accept its terms.
4. Download it:

```bash
kaggle datasets download -d chrisfilo/urbansound8k -p data/raw --unzip
```

This extracts `data/raw/UrbanSound8K.csv` and `data/raw/fold1` through `data/raw/fold10` (~5.6GB total, not committed to git).

### 3. Train the model

Run `notebook/urban_sound_classification.ipynb` top to bottom (or `jupyter nbconvert --to notebook --execute --inplace notebook/urban_sound_classification.ipynb`). It builds the MFCC feature cache, trains the CNN, evaluates it on the held-out fold, and saves `models/urban_sound_cnn.h5` + `models/label_encoder.pkl`.

### 4. Run the API and UI locally

Make sure the venv you created in step 1 is active in your shell first (if you have other Python projects' venvs on your machine, double-check `which uvicorn` / `Get-Command uvicorn` actually points at *this* project's venv, not a leftover one from another project on your PATH):

```powershell
# Windows PowerShell, if you used the C:\venvs\... layout from step 1
C:\venvs\summative_ml_pipeline\Scripts\Activate.ps1
```

```bash
# macOS/Linux, or Windows with an in-repo .venv
source .venv/bin/activate
```

Then, in two terminals (with the venv active in both):

```bash
uvicorn api.main:app --reload --port 8000
streamlit run ui/app.py    # in a second terminal; defaults to talking to localhost:8000
```

### 5. Run everything in Docker

```bash
docker-compose up --build
```

This starts the API behind an nginx load balancer (`localhost:8088`) and the Streamlit UI (`localhost:8501`). Scale the API to see it handle more replicas:

```bash
docker-compose up --build --scale api=4
```

### 6. Flood test with Locust

```bash
pip install locust   # already in requirements.txt
locust -f locust/locustfile.py --host http://localhost:8088
```

Open `http://localhost:8089`, set the number of users/spawn rate, and start the test against whatever replica count is currently running (`docker-compose up --scale api=N`).

## Flood Request Simulation Results

Locust (`locust/locustfile.py`) was run headless against the nginx load balancer for 40s at a time, ramping to 30 concurrent users (spawn rate 10/s), sending real `.wav` clips to `/predict` (plus `/health` checks), at API replica counts of 1, 2, and 4 (`docker-compose up --scale api=N`). All runs on a single local machine (4 physical/8 logical cores) with 0% request failures throughout.

| API replicas | Requests (`/predict`) | Median | Average | p95 | p99 | Max | Throughput |
|---|---|---|---|---|---|---|---|
| 1 | 106 | 7.1s | 7.3s | 11.0s | 15.0s | 15.8s | 2.76 req/s |
| 2 | 117 | 2.5s | 8.1s | 26.0s | 30.0s | 30.3s | 2.96 req/s |
| 4 | 23 | 1.1s | 1.1s | 2.5s | 2.7s | 2.7s | 3.69 req/s |

**Reading the results:** median `/predict` latency dropped consistently as replicas increased (7.1s → 2.5s → 1.1s), confirming that spreading requests across more containers does help under a request flood. The 2-replica run's *tail* latency (p95/p99 near 30s) and lower request count at 4 replicas are both explained by the same cause: each freshly-started container pays a one-time TensorFlow/Keras "cold start" cost (importing TF and tracing the model graph on its first inference) before settling into fast, consistent response times, and that warm-up window ate into the fixed 40s test duration for containers that had just been scaled up. Once warmed, every replica count served predictions consistently, and 4 replicas produced the cleanest, most consistent latency distribution of the three.

This also means these absolute numbers are specific to one shared laptop running Docker Desktop, nginx, nginx-proxied API containers, and the Streamlit UI simultaneously; on dedicated cloud infrastructure with real headroom per container (e.g. separate cores per replica), the improvement from horizontal scaling would be expected to be larger and more linear than what a single constrained machine can show. Raw CSVs for each run are in `locust_results/` (not committed; regenerate with the commands in Setup step 6).
