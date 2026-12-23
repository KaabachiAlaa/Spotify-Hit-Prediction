# 🎵 Spotify Hit Prediction (CRISP-DM)

Predicts whether a track will be a hit (Spotify popularity >= 50) from its audio features and genre.

Dataset: [Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (~114k rows, 114 genres).

## Run it in VS Code (about 5 minutes)

You need Python 3.10+ and the VS Code extensions **Python** and **Jupyter** (both by Microsoft).

1. Unzip, then in VS Code: **File > Open Folder** > `spotify-crisp-dm`
2. Open a terminal (**Terminal > New Terminal**) and run:

   **Windows**
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   **Mac / Linux**
   ```
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
3. Open `notebooks/spotify_crisp_dm.ipynb`, click **Select Kernel > Python Environments > .venv**, then **Run All**.
   The dataset downloads by itself. Training takes a few minutes.
4. Start the app:
   - Windows: `.venv\Scripts\python -m streamlit run app/app.py`
   - Mac / Linux: `.venv/bin/python -m streamlit run app/app.py`

**If the download fails:** get the CSV from the Kaggle link above and save it as `data/dataset.csv`, then Run All again.

## Where each CRISP-DM phase is

| Phase | What is done | Where |
|---|---|---|
| 1. Business Understanding | problem, goals, success criteria, risks | notebook, section 1 |
| 2. Data Understanding | quality audit, EDA, correlations, genre analysis | notebook, section 2 |
| 3. Data Preparation | cleaning, deduplication, feature engineering, artist-grouped split | section 3, `src/features.py` |
| 4. Modeling | 4 models, cross-validation, tuning, threshold selection | section 4 |
| 5. Evaluation | ROC, PR, confusion matrix, lift, feature importance | section 5, `reports/` |
| 6. Deployment | saved pipeline, web app, monitoring plan | section 6, `app/app.py` |

## Structure
```
spotify-crisp-dm/
├── notebooks/spotify_crisp_dm.ipynb   main project
├── src/data.py                        download + load
├── src/features.py                    cleaning + feature engineering
├── app/app.py                         Streamlit app
├── data/                              dataset goes here (automatic)
├── models/                            trained model is saved here
├── reports/figures/                   charts are saved here
└── requirements.txt
```

## If you have to present it: 3 points worth knowing
1. **No data leakage.** The same song appears under several genres, so tracks are deduplicated, and the train/test split is by artist. The model is tested on artists it has never seen.
2. **PR-AUC instead of accuracy.** Hits are the minority, so a model that always says "not a hit" would get good accuracy and be useless.
3. **The test set is used once.** Model choice, tuning and the decision threshold are all decided with cross-validation on the training set.
