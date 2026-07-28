"""Streamlit dashboard: predict, visualize, bulk upload + retrain, monitoring."""
import os
import time

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Urban Sound Classifier", page_icon="🔊", layout="wide")

CLASS_NAMES = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
]

page = st.sidebar.radio("Navigate", ["Predict", "Visualizations", "Upload & Retrain", "Monitoring"])
st.sidebar.caption(f"API: {API_URL}")


def api_get(path: str, **kwargs):
    return requests.get(f"{API_URL}{path}", timeout=30, **kwargs)


def api_post(path: str, **kwargs):
    return requests.post(f"{API_URL}{path}", timeout=120, **kwargs)


def _mime_for(filename: str) -> str:
    return "audio/mpeg" if filename.lower().endswith(".mp3") else "audio/wav"


if page == "Predict":
    st.title("Predict a Sound")
    st.write("Upload a single `.wav` or `.mp3` clip and the model will classify it into one of 10 urban sound categories.")
    uploaded = st.file_uploader("Choose a .wav or .mp3 file", type=["wav", "mp3"])
    if uploaded is not None:
        st.audio(uploaded)
        if st.button("Classify"):
            with st.spinner("Running prediction..."):
                try:
                    resp = api_post("/predict", files={"file": (uploaded.name, uploaded.getvalue(), _mime_for(uploaded.name))})
                    resp.raise_for_status()
                    result = resp.json()
                    st.success(f"Predicted class: **{result['predicted_class']}** ({result['confidence']:.1%} confidence)")
                    proba_df = pd.DataFrame(
                        sorted(result["probabilities"].items(), key=lambda x: -x[1]),
                        columns=["class", "probability"],
                    )
                    st.bar_chart(proba_df.set_index("class"))
                except requests.RequestException as exc:
                    st.error(f"Prediction failed: {exc}")

elif page == "Visualizations":
    st.title("Dataset Visualizations")
    try:
        resp = api_get("/viz-data")
        resp.raise_for_status()
        viz = resp.json()

        st.subheader("1. Class distribution: is the dataset balanced?")
        counts_df = pd.DataFrame(viz["class_counts"].items(), columns=["class", "count"]).sort_values("count", ascending=False)
        st.bar_chart(counts_df.set_index("class"))
        st.caption(
            "Most classes sit near ~1000 clips, but `car_horn` and `gun_shot` are noticeably smaller. "
            "That imbalance is why bulk-uploading more examples of the rarer classes is one of the most "
            "useful things a user can do before triggering a retrain."
        )

        st.subheader("2. Average clip duration by class: why some sounds are shorter")
        dur_df = pd.DataFrame(viz["avg_duration_by_class"].items(), columns=["class", "avg_duration_sec"]).sort_values("avg_duration_sec")
        st.bar_chart(dur_df.set_index("class"))
        st.caption(
            "Impulsive sounds like `gun_shot` and `car_horn` are captured in much shorter clips than continuous "
            "sounds like `engine_idling` or `air_conditioner`, a real acoustic property of the sound, not a labeling artifact, "
            "and part of why fixed-length MFCC padding is necessary for the model."
        )

        st.subheader("3. Average salience by class: how prominent is the sound in its recording")
        sal_df = pd.DataFrame(viz["avg_salience_by_class"].items(), columns=["class", "avg_salience"]).sort_values("avg_salience")
        st.bar_chart(sal_df.set_index("class"))
        st.caption(
            "Salience (1=foreground, 2=background) reflects how much a sound stands out in its original recording. "
            "Classes with salience closer to 2 are harder for the model to learn cleanly, since the labeled sound "
            "competes with background noise in the same clip."
        )
    except requests.RequestException as exc:
        st.error(f"Could not load visualization data: {exc}")

elif page == "Upload & Retrain":
    st.title("Upload Bulk Data & Retrain")

    st.subheader("Bulk upload")
    class_name = st.selectbox("Class label for these files", CLASS_NAMES)
    bulk_files = st.file_uploader("Choose multiple .wav or .mp3 files", type=["wav", "mp3"], accept_multiple_files=True)
    if bulk_files and st.button("Upload"):
        with st.spinner(f"Uploading {len(bulk_files)} files..."):
            files_payload = [("files", (f.name, f.getvalue(), _mime_for(f.name))) for f in bulk_files]
            resp = api_post(f"/upload-data?class_name={class_name}", files=files_payload)
            if resp.ok:
                data = resp.json()
                st.success(f"Saved {data['files_saved']} files to class '{class_name}'.")
                if data["auto_retrain_triggered"]:
                    st.info(f"Upload threshold reached, a retrain was auto-triggered (job {data['job_id']}).")
                    st.session_state["job_id"] = data["job_id"]
            else:
                st.error(f"Upload failed: {resp.text}")

    st.divider()
    st.subheader("Manual retrain")
    st.write("Retrains the model on the full training set plus any uploaded data, and reloads it into the API when done.")
    if st.button("Retrain Model Now"):
        resp = api_post("/retrain")
        if resp.ok:
            st.session_state["job_id"] = resp.json()["job_id"]
            st.info(f"Retrain job {st.session_state['job_id']} queued.")
        else:
            st.error(f"Could not start retrain: {resp.text}")

    if "job_id" in st.session_state:
        if st.button("Check retrain status"):
            resp = api_get(f"/retrain/status/{st.session_state['job_id']}")
            if resp.ok:
                job = resp.json()
                st.json(job)
                if job["status"] == "done":
                    before = job.get("before_metrics")
                    after = job.get("after_metrics")
                    if before and after:
                        col1, col2 = st.columns(2)
                        col1.metric("Accuracy (before → after)", f"{after['accuracy']:.3f}", f"{after['accuracy'] - before['accuracy']:+.3f}")
                        col2.metric("F1 macro (before → after)", f"{after['f1_macro']:.3f}", f"{after['f1_macro'] - before['f1_macro']:+.3f}")
            else:
                st.error(f"Could not fetch status: {resp.text}")

elif page == "Monitoring":
    st.title("Model & Service Monitoring")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("API Health")
        try:
            resp = api_get("/health")
            resp.raise_for_status()
            health = resp.json()
            st.metric("Status", health["status"])
            uptime = health["uptime_seconds"]
            st.metric("Uptime", f"{uptime/3600:.2f} hours" if uptime > 3600 else f"{uptime:.0f} sec")
            st.metric("Model loaded", "Yes" if health["model_loaded"] else "No")
        except requests.RequestException as exc:
            st.error(f"API unreachable: {exc}")

    with col2:
        st.subheader("Model Info")
        try:
            resp = api_get("/model/info")
            if resp.ok:
                info = resp.json()
                st.write(f"**Model file:** `{info['model_path']}`")
                st.write(f"**Last updated:** {time.ctime(info['last_modified'])}")
                st.write(f"**Pending uploads (not yet retrained on):** {info['pending_uploads']}")
                st.write(f"**Classes:** {', '.join(info['class_names'])}")
            else:
                st.warning("No trained model yet.")
        except requests.RequestException as exc:
            st.error(f"API unreachable: {exc}")

    if st.button("Refresh"):
        st.rerun()
