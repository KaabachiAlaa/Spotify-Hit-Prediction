"""Load the Spotify Tracks dataset, downloading it on first use."""
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "dataset.csv"
KAGGLE_ID = "maharshipandya/-spotify-tracks-dataset"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_ID}"
HF_URL = ("https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset"
          "/resolve/main/dataset.csv")


def _from_kaggle(dest: Path) -> None:
    import kagglehub
    folder = Path(kagglehub.dataset_download(KAGGLE_ID))
    shutil.copy(next(folder.rglob("*.csv")), dest)


def _from_huggingface(dest: Path) -> None:
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(HF_URL, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def load_raw() -> pd.DataFrame:
    if not CSV.exists():
        CSV.parent.mkdir(exist_ok=True)
        for name, fn in [("Kaggle", _from_kaggle),
                         ("Hugging Face (author's mirror)", _from_huggingface)]:
            try:
                print(f"Downloading dataset from {name} ...")
                fn(CSV)
                break
            except Exception as e:
                print(f"  failed: {type(e).__name__}: {e}")
        else:
            raise FileNotFoundError(
                "Could not download the dataset automatically.\n"
                f"Download it from {KAGGLE_URL}\n"
                f"unzip it, and save the file as: {CSV}"
            )
    return pd.read_csv(CSV)
