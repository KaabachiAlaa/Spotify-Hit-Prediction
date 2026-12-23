"""Streamlit app: estimate whether a track has hit potential."""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Spotify Hit Predictor", page_icon="🎵", layout="wide")
st.title("🎵 Spotify Hit Predictor")

path = ROOT / "models" / "hit_model.joblib"
if not path.exists():
    st.error("No trained model found. Run all cells in notebooks/spotify_crisp_dm.ipynb first.")
    st.stop()


@st.cache_resource
def load(mtime: float):
    return joblib.load(path)


b = load(path.stat().st_mtime)
d = b["defaults"]

left, mid, right = st.columns(3)
with left:
    st.subheader("Feel")
    danceability = st.slider("Danceability", 0.0, 1.0, float(d["danceability"]))
    energy = st.slider("Energy", 0.0, 1.0, float(d["energy"]))
    valence = st.slider("Valence (positivity)", 0.0, 1.0, float(d["valence"]))
    tempo = st.slider("Tempo (BPM)", 40.0, 250.0, min(max(float(d["tempo"]), 40.0), 250.0))
with mid:
    st.subheader("Sound")
    loudness = st.slider("Loudness (dB)", -50.0, 5.0, min(max(float(d["loudness"]), -50.0), 5.0))
    acousticness = st.slider("Acousticness", 0.0, 1.0, float(d["acousticness"]))
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, float(d["instrumentalness"]))
    speechiness = st.slider("Speechiness", 0.0, 1.0, float(d["speechiness"]))
    liveness = st.slider("Liveness", 0.0, 1.0, float(d["liveness"]))
with right:
    st.subheader("Track info")
    genres = st.multiselect("Genre(s)", b["genres"], default=b["genres"][:1])
    duration = st.slider("Duration (minutes)", 0.5, 20.0, min(max(float(d["duration_min"]), 0.5), 20.0))
    keys = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    key = st.selectbox("Key", range(12), format_func=lambda i: keys[i])
    mode = st.radio("Mode", [1, 0], format_func=lambda m: "Major" if m else "Minor", horizontal=True)
    ts = st.selectbox("Time signature", [1, 3, 4, 5], index=2)
    explicit = st.checkbox("Explicit lyrics")

if not genres:
    st.info("Pick at least one genre.")
    st.stop()

X = pd.DataFrame([{
    "danceability": danceability, "energy": energy, "loudness": loudness,
    "speechiness": speechiness, "acousticness": acousticness,
    "instrumentalness": instrumentalness, "liveness": liveness, "valence": valence,
    "tempo": tempo, "duration_min": duration, "explicit": int(explicit),
    "key": key, "mode": mode, "time_signature": ts, "genres": "|".join(sorted(genres)),
}])
p = float(b["model"].predict_proba(X)[0, 1])

st.divider()
a, c = st.columns(2)
a.metric("Estimated hit probability", f"{p:.1%}")
a.progress(p)
if p >= b["threshold"]:
    c.success(f"**Hit potential.** Above the decision threshold ({b['threshold']:.0%}). Shortlist for review.")
else:
    c.warning(f"**Lower priority.** Below the decision threshold ({b['threshold']:.0%}).")

with st.expander("Model details"):
    m = b["metrics"]
    st.write(f"Model: **{m['model']}**, evaluated on artists it never saw in training.")
    x, y, z = st.columns(3)
    x.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    y.metric("PR-AUC", f"{m['pr_auc']:.3f}", help=f"No-skill baseline: {m['no_skill_pr_auc']:.3f}")
    z.metric("Lift in top 10%", f"{m['lift_top_10pct']:.2f}x")
