"""Cleaning and feature engineering, shared by the notebook and the app."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
BASE_NUM = AUDIO + ["duration_min", "explicit"]
ENGINEERED = ["energy_dance", "mood", "acoustic_energy_gap", "is_instrumental"]
CATEGORICAL = ["key", "mode", "time_signature"]
GENRE = "genres"
INPUT_COLUMNS = BASE_NUM + CATEGORICAL + [GENRE]
HIT_THRESHOLD = 50


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    df = df.dropna(subset=["artists", "track_name", "track_genre"]).drop_duplicates()
    df = df[(df["duration_ms"] > 30_000) & (df["duration_ms"] < 20 * 60_000)
            & (df["tempo"] > 0) & (df["time_signature"] > 0)]
    # One song appears once per genre it belongs to: collapse to one row per track.
    genres = df.groupby("track_id")["track_genre"].agg(lambda s: "|".join(sorted(set(s))))
    pop = df.groupby("track_id")["popularity"].max()
    df = df.drop_duplicates("track_id").set_index("track_id")
    df["popularity"] = pop
    df[GENRE] = genres
    df = df.drop(columns="track_genre").reset_index()
    df["duration_min"] = df["duration_ms"] / 60_000
    df["explicit"] = df["explicit"].astype(int)
    df["primary_artist"] = df["artists"].str.split(";").str[0].str.strip()
    df["is_hit"] = (df["popularity"] >= HIT_THRESHOLD).astype(int)
    return df.reset_index(drop=True)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["energy_dance"] = X["energy"] * X["danceability"]
    X["mood"] = X["valence"] * X["energy"]
    X["acoustic_energy_gap"] = X["acousticness"] - X["energy"]
    X["is_instrumental"] = (X["instrumentalness"] > 0.5).astype(int)
    return X


def split_genres(s: str):
    return s.split("|")


def make_preprocessor() -> Pipeline:
    columns = ColumnTransformer([
        ("num", StandardScaler(), BASE_NUM + ENGINEERED),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("genre", CountVectorizer(analyzer=split_genres, binary=True, dtype=np.float64), GENRE),
    ], sparse_threshold=0)
    return Pipeline([("engineer", FunctionTransformer(add_features)), ("columns", columns)])
