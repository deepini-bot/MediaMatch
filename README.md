# MediaMatch: Personalized Content Recommendation & Audience Engagement Prediction

End-to-end data science project on MovieLens data. It recommends titles to users, predicts whether a user will engage with (like) a title, and measures and reduces popularity bias. Everything uses free tools.

> Replace the numbers in the "Results" section with your own after running on the real Kaggle data.
> `artifacts/results_summary.md` is generated automatically with the exact figures.

## What it does

| Step | What | Tools |
|---|---|---|
| Data prep | Clean ratings, drop sparse users/items, per-user **time-based** train / validation / test split | pandas, SQL (Spark SQL) |
| EDA | Rating distribution, long-tail popularity, user activity, ratings per year | Spark SQL, matplotlib |
| Recommenders | Popularity baseline, genre content model, **Spark ALS** matrix factorization, hybrid blend | PySpark MLlib, NumPy |
| Evaluation | Precision@10, Recall@10, NDCG@10, hit rate, catalog coverage, Gini, avg popularity | NumPy |
| Bias reduction | Popularity-penalty re-ranking, chosen on validation with a cap on accuracy loss | NumPy |
| Engagement prediction | LightGBM classifier: P(rating >= 4), compared with simple baselines | LightGBM, scikit-learn |
| Production | FastAPI service, Docker image, pytest tests, GitHub Actions CI | FastAPI, Docker |

### Design choices that matter
- **Time-based split per user.** The newest 20% of each user's ratings are the test set, the 10% before that are
  validation. A random split would leak the future into training.
- **No leakage in the engagement model.** Features (user/item stats, ALS and content scores) come from the train
  period only. The classifier is fitted on the validation period and evaluated on the test period.
- **Tuning only on validation.** The hybrid weight and the debiasing strength are chosen on validation; test is
  used once for reporting.
- **"Engagement" is a proxy.** MovieLens has explicit ratings, not viewing logs, so engagement means `rating >= 4`.

## Project structure

```
mediamatch/
  src/mediamatch/
    config.py        settings (K, thresholds, split sizes)
    data.py          loading, cleaning, temporal split, indexing, synthetic data
    models.py        popularity, content, factor (ALS) and hybrid models
    spark_utils.py   Spark session, ALS training, Spark SQL EDA
    evaluation.py    ranking + beyond-accuracy metrics
    bias.py          popularity debiasing re-ranker
    engagement.py    features + LightGBM engagement model
    pipeline.py      runs everything, writes artifacts/
    api.py           FastAPI service
  tests/             pytest unit tests
  notebooks/         01_eda_and_results.ipynb
  artifacts/         generated results (metrics, plots, recommendations)
  .github/workflows/ci.yml
  Dockerfile
```

## Setup 

Requirements: Python 3.10+ and Java 11/17 (Spark needs Java).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Get the data (Kaggle, free)

1. Create a free Kaggle account and search for **MovieLens** datasets. Good options: *MovieLens 20M* or
   *MovieLens 25M* (larger = better for showing Spark), or *MovieLens Latest Small* for a quick first run.
2. Download and unzip so that `ratings.csv` (or `rating.csv`) and `movies.csv` (or `movie.csv`) are inside `data/raw/`.
   With the Kaggle CLI: `kaggle datasets download -d <owner/dataset-slug> -p data/raw --unzip`
   (copy the slug from the dataset page URL).

## Run

```bash
# quick check with generated data, no download needed (numbers are NOT for the resume)
python -m mediamatch.pipeline --synthetic --quick

# real run. Start with a sample, then run on everything
python -m mediamatch.pipeline --max-users 20000
python -m mediamatch.pipeline --spark-memory 8g      # full dataset

# tests
pytest -q

# API
uvicorn mediamatch.api:app --reload      # open http://127.0.0.1:8000/docs
# e.g. http://127.0.0.1:8000/recommend/<a user id from artifacts/recommendations.json>?k=10

# Docker (after running the pipeline once)
docker build -t mediamatch . && docker run -p 8000:8000 mediamatch
```

Open `notebooks/01_eda_and_results.ipynb` in VS Code (Jupyter extension) to see the EDA and results with charts.

## Outputs (`artifacts/`)
`metrics.csv`, `debias_sweep.csv`, `engagement_metrics.json`, `feature_importance.csv`, `run_summary.json`,
`results_summary.md` (resume-ready numbers), plots (`ndcg_by_model.png`, `debias_tradeoff.png`,
`feature_importance.png`), `recommendations.json` (served by the API), `eda/*.csv` (load these into Tableau Public).

