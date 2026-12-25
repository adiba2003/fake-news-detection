# VeriLens — Fake News Detection

An end-to-end, explainable Fake News Detection machine learning system with a clean Flask web dashboard, rigorous model benchmarking, word-level contribution analysis, batch CSV classification, and automated tests.

## Features

- **Zero-Leakage ML Pipeline (`src/train.py`)**
  - Strict deduplication and schema validation before splitting.
  - Stratified 80/20 train/test split **before** fitting TF-IDF vectorizers.
  - 5-fold Stratified Cross-Validation comparing a naive baseline against 4 classifiers:
    - `DummyClassifier` (majority-class baseline)
    - `MultinomialNB`
    - `LogisticRegression`
    - `LinearSVC` (wrapped in `CalibratedClassifierCV` for calibrated probabilities)
    - `SGDClassifier` (modified Huber loss)
  - Reports Accuracy, Precision, Recall, F1-Score with **95% bootstrap confidence intervals**, ROC-AUC, PR-AUC, **slice-based error analysis by article length**, inference latency, and model size.
  - Generates diagnostic charts saved to `reports/`.
- **Word-Level Explainability (`src/predict.py`)**
  - Displays the exact top unigrams/bigrams pushing each prediction toward `REAL` or `FAKE` (local `TF-IDF × linear weight` contributions).
  - Extracts stylistic cues (sensationalism index, ALL-CAPS words, exclamation marks, clickbait cues) as informational context.
- **Interactive Web Dashboard (`app.py`)**
  - **Analyze Article**: Live headline/body checker with animated probability gauge, explainability bars, stylistic signals, held-out demo samples, and local check history.
  - **Batch Check**: Classify multiple pasted lines or upload a CSV file (`title`, `text` columns) and export predictions to CSV.
  - **Model & Reports**: Live benchmark table, slice analysis, dataset audit, and zoomable diagnostic plots.
  - Light / Dark theme toggle.

## Benchmark Results (Held-Out Test Set)

Dataset: `fake_or_real_news.csv` — `6,335` raw articles → **`6,303` unique clean articles** (`3,154 REAL`, `3,149 FAKE`, `29` exact duplicates removed, `0` missing values).

| Model | 5-Fold CV F1 | Test Accuracy | Test F1 (95% CI) | ROC-AUC | PR-AUC | Size |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline | 0.0000 ± 0.0000 | 50.04% | 0.0000 | 0.5000 | 0.4996 | 1.14 MB |
| Multinomial NB | 0.9114 ± 0.0086 | 90.88% | 0.9095 [0.893–0.925] | 0.9683 | 0.9686 | 2.06 MB |
| Logistic Regression | 0.9382 ± 0.0045 | 92.94% | 0.9308 [0.916–0.945] | 0.9836 | 0.9853 | 1.37 MB |
| Linear SVM (Calibrated) | 0.9447 ± 0.0047 | 94.13% | 0.9416 [0.927–0.954] | 0.9863 | 0.9875 | 2.29 MB |
| **SGD (Modified Huber) ★** | **0.9439 ± 0.0066** | **94.53%** | **0.9457 [0.932–0.958]** | **0.9861** | **0.9859** | **1.37 MB** |

### Diagnostic Plots

| Model Comparison | Confusion Matrices |
| :---: | :---: |
| ![Model comparison](reports/model_comparison.png) | ![Confusion matrices](reports/confusion_matrices.png) |

| ROC & Precision-Recall Curves | Calibration Curve |
| :---: | :---: |
| ![ROC and PR curves](reports/roc_pr_curves.png) | ![Calibration curve](reports/calibration_curve.png) |

![Top influential n-grams](reports/top_features.png)

## Project Structure

```text
fake-news-detection/
├── app.py                  # Flask server and REST API
├── requirements.txt        # Pinned Python dependencies
├── data/                   # Auto-downloaded dataset (or drop Kaggle Fake.csv/True.csv)
├── models/                 # Trained pipeline (.joblib) & metadata
├── reports/                # metrics.json, sample_articles.json, diagnostic PNG charts
├── src/
│   ├── data_loader.py      # Dataset download, Kaggle auto-detect, schema audit & dedup
│   ├── preprocess.py       # Offline text cleaning & stylistic feature extraction
│   ├── train.py            # Benchmark training, evaluation, and plotting pipeline
│   └── predict.py          # Explainable inference engine & CLI
├── static/                 # Dashboard CSS & vanilla JS
├── templates/index.html    # Web UI template
└── tests/test_pipeline.py  # Unit & Flask API integration tests
```

## Quick Start (Windows PowerShell)

```powershell
cd fake-news-detection

# 1. Create and activate virtual environment (already created if set up for you)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install full dev/training dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 3. Download dataset, train models & generate reports
.\.venv\Scripts\python.exe -m src.train

# 4. Run the web app
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Deploy to Vercel (Recommended — Free & Fast)

To stay well under Vercel's 250 MB serverless bundle limit, inference runs via a **zero-dependency pure-Python engine** (`src/lite_predictor.py` + `models/lite_model.json`, **0.95 MB**) that reproduces the exact scikit-learn TF-IDF + SGD Modified Huber probabilities — so Vercel only needs **`Flask==3.1.3`** (`requirements.txt`):

1. Go to [vercel.com/new](https://vercel.com/new) and sign in with GitHub.
2. Import **`adiba2003/fake-news-detection`**.
3. Leave the defaults as-is (auto-configured via `vercel.json` and `api/index.py`).
4. Click **Deploy** — your live URL will be ready in seconds!

## Deploy to Render (Free Alternative)

This repo includes `render.yaml`, `Procfile`, `runtime.txt`, a lean `requirements-prod.txt`, and the pre-trained `models/fake_news_pipeline.joblib` (`1.37 MB`) so it deploys directly without retraining on the server:

1. Go to [render.com](https://render.com) and sign in with GitHub.
2. Click **New + → Web Service** (or **Blueprint** to auto-read `render.yaml`).
3. Select this repository (`adiba2003/fake-news-detection`).
4. Settings (auto-filled by `render.yaml`):
   - **Build Command:** `pip install -r requirements-prod.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
   - **Instance Type:** Free
5. Click **Create Web Service** — your live public URL will be ready in ~1–2 minutes!

## CLI Prediction

```powershell
.\.venv\Scripts\python.exe -m src.predict `
  --title "Federal Reserve Holds Interest Rates Steady" `
  --text "The central bank announced Wednesday that it will keep rates unchanged..."
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Using Your Own Dataset (Optional)

Drop Kaggle's `Fake.csv` and `True.csv` into `data/` and re-run `python -m src.train` — `src/data_loader.py` automatically detects and merges them.

## Limitations

This project identifies statistical writing and lexical patterns learned from the training dataset (`fake_or_real_news.csv`). It is **not** a live fact-checker and cannot verify real-time claims or external facts. Always corroborate important news with trusted primary sources.
