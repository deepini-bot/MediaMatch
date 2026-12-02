"""End-to-end pipeline: data -> models -> evaluation -> bias reduction -> engagement -> artifacts.

Run:  python -m mediamatch.pipeline --data-dir data/raw
      python -m mediamatch.pipeline --synthetic --quick      (no download needed)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .bias import DebiasedModel, choose_lambda
from .data import (
    Index, add_indices, filter_sparse, generate_synthetic, item_features, load_raw,
    temporal_split, to_csr,
)
from .engagement import build_context, fit_and_evaluate
from .evaluation import ranking_metrics
from .models import ContentModel, FactorModel, HybridModel, PopularityModel, recommend, top_k
from .spark_utils import get_spark, run_sql_eda, train_als

LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CONTENT_WEIGHTS = [0.0, 0.1, 0.25, 0.5]


def _eval_users(rel, cap: int, seed: int) -> np.ndarray:
    users = np.flatnonzero(np.diff(rel.indptr) > 0)
    if len(users) > cap:
        users = np.sort(np.random.default_rng(seed).choice(users, size=cap, replace=False))
    return users


def _evaluate(model, users, seen, rel, log_pop, k):
    top = recommend(model, users, seen, k)
    return ranking_metrics(top, users, rel, log_pop, k)


def run(
    raw_dir=config.RAW_DIR, synthetic=False, max_users=None, k=config.K, als_rank=64,
    als_iters=10, als_reg=0.05, als_alpha=40.0, out_dir=config.ART_DIR, serve_users=2000,
    seed=config.SEED, spark_memory="4g", skip_sql_eda=False,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = config.POSITIVE_THRESHOLD
    timings, t0 = {}, time.time()

    def lap(name):
        timings[name] = round(time.time() - t0 - sum(timings.values()), 2)
        print(f"[{timings[name]:7.1f}s] {name}")

    # 1) data ---------------------------------------------------------------
    ratings, movies = generate_synthetic(seed=seed) if synthetic else load_raw(raw_dir)
    n_raw = len(ratings)
    ratings = filter_sparse(ratings, max_users=max_users, seed=seed)
    train, val, test = temporal_split(ratings)
    index = Index.from_ratings(train)
    train_i, val_i = add_indices(train, index), add_indices(val, index)
    lap("load + clean + split")

    train_csr, val_csr = to_csr(train, index), to_csr(val, index)
    seen_val = train_csr                              # what the user already had at validation
    seen_test = (train_csr + val_csr).tocsr()         # ...and at test time
    rel_val = to_csr(val[val["rating"] >= thr], index, None)
    rel_test = to_csr(test[test["rating"] >= thr], index, None)
    users_val = _eval_users(rel_val, config.EVAL_USER_CAP, seed)
    users_test = _eval_users(rel_test, config.EVAL_USER_CAP, seed)

    pos_train = np.asarray((train_csr >= thr).sum(axis=0)).ravel()
    log_pop = np.log1p(pos_train).astype(np.float32)

    summary = {
        "n_ratings_raw": int(n_raw), "n_ratings_used": int(len(ratings)),
        "n_users": int(index.n_users), "n_items": int(index.n_items),
        "sparsity": float(1 - len(train) / (index.n_users * index.n_items)),
        "n_train": int(len(train)), "n_val": int(len(val)), "n_test": int(len(test)),
        "synthetic": bool(synthetic),
    }
    print(summary)

    # 2) Spark SQL EDA tables -------------------------------------------------
    spark = get_spark(spark_memory)
    if not skip_sql_eda:
        run_sql_eda(spark, ratings, movies, out_dir / "eda")
        lap("spark sql eda")

    # 3) models ---------------------------------------------------------------
    _, G, _ = item_features(movies, index.item_ids)
    popularity = PopularityModel(train_csr, thr)
    content = ContentModel(train_csr, G)
    U, V, als_seconds = train_als(
        spark, train_i[train_i["rating"] >= thr], index.n_users, index.n_items,
        out_dir / "_tmp", rank=als_rank, reg=als_reg, iters=als_iters, alpha=als_alpha, seed=seed,
    )
    spark.stop()
    als = FactorModel(U, V)
    summary["als_train_seconds"] = round(als_seconds, 2)
    summary["als_positive_interactions"] = int((train["rating"] >= thr).sum())
    lap("fit popularity / content / ALS")

    # 4) tune on VALIDATION only ------------------------------------------------
    w_scores = {}
    for w in CONTENT_WEIGHTS:
        m = HybridModel([(als, 1.0), (content, w)])
        w_scores[w] = _evaluate(m, users_val, seen_val, rel_val, log_pop, k)[f"ndcg@{k}"]
    best_w = max(w_scores, key=w_scores.get)
    hybrid = HybridModel([(als, 1.0), (content, best_w)])

    val_sweep = []
    for lam in LAMBDAS:
        r = _evaluate(DebiasedModel(hybrid, log_pop, lam), users_val, seen_val, rel_val, log_pop, k)
        val_sweep.append({"lambda": lam, **r})
    best_lam = choose_lambda(val_sweep, max_ndcg_drop=0.05, key=f"ndcg@{k}")
    final = DebiasedModel(hybrid, log_pop, best_lam)
    summary.update({"content_weight": best_w, "debias_lambda": best_lam})
    lap("tune hybrid weight + debias lambda (validation)")

    # 5) final evaluation on TEST ---------------------------------------------
    models = {
        "Popularity": popularity,
        "Content (genres)": content,
        "ALS (Spark)": als,
        f"Hybrid (ALS + {best_w:g} content)": hybrid,
        f"Hybrid + debias (lambda={best_lam:g})": final,
    }
    rows = []
    for name, m in models.items():
        rows.append({"model": name, **_evaluate(m, users_test, seen_test, rel_test, log_pop, k)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)

    test_sweep = pd.DataFrame(
        [
            {"lambda": lam, **_evaluate(DebiasedModel(hybrid, log_pop, lam), users_test,
                                          seen_test, rel_test, log_pop, k)}
            for lam in LAMBDAS
        ]
    )
    test_sweep.to_csv(out_dir / "debias_sweep.csv", index=False)
    lap("test evaluation")

    # 6) engagement prediction -----------------------------------------------
    ctx = build_context(train, movies, index, als, content, thr)
    clf, eng, importance = fit_and_evaluate(val, test, ctx, thr, seed)
    (out_dir / "engagement_metrics.json").write_text(json.dumps(eng, indent=2))
    importance.to_csv(out_dir / "feature_importance.csv", index=False)
    clf.booster_.save_model(str(out_dir / "engagement_model.txt"))
    lap("engagement model")

    # 7) serving artifacts ----------------------------------------------------
    serve = users_test[:serve_users]
    titles = movies.drop_duplicates("movieId").set_index("movieId")["title"]
    recs = {}
    for start in range(0, len(serve), 500):
        u = serve[start : start + 500]
        s = final.score(u)
        top = top_k(s, seen_test, u, 20)
        sc = np.take_along_axis(s, top, axis=1)
        for row, uu in enumerate(u):
            recs[str(int(index.user_ids[uu]))] = [
                {"movie_id": int(index.item_ids[j]),
                 "title": str(titles.get(index.item_ids[j], "")),
                 "score": round(float(sc[row, c]), 4)}
                for c, j in enumerate(top[row])
            ]
    (out_dir / "recommendations.json").write_text(json.dumps(recs))

    _plots(metrics, test_sweep, importance, out_dir, k)
    summary["timings_seconds"] = timings
    summary["total_seconds"] = round(time.time() - t0, 1)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    _write_summary_md(summary, metrics, test_sweep, eng, importance, out_dir, k)
    tmp = out_dir / "_tmp"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return {"summary": summary, "metrics": metrics, "engagement": eng, "sweep": test_sweep}


# --------------------------------------------------------------------------- #
def _plots(metrics, sweep, importance, out_dir: Path, k: int):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(metrics["model"], metrics[f"ndcg@{k}"], color="#4C72B0")
    ax.set_xlabel(f"NDCG@{k} (test)")
    ax.invert_yaxis()
    ax.set_title("Ranking quality by model")
    fig.tight_layout()
    fig.savefig(out_dir / "ndcg_by_model.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(sweep["coverage"], sweep[f"ndcg@{k}"], marker="o", color="#C44E52")
    for _, r in sweep.iterrows():
        ax.annotate(f"λ={r['lambda']:g}", (r["coverage"], r[f"ndcg@{k}"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Catalog coverage")
    ax.set_ylabel(f"NDCG@{k}")
    ax.set_title("Accuracy vs. diversity trade-off (popularity debiasing)")
    fig.tight_layout()
    fig.savefig(out_dir / "debias_tradeoff.png", dpi=150)
    plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top["feature"], top["gain"], color="#55A868")
    ax.set_title("Engagement model: top features (gain)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def _write_summary_md(summary, metrics, sweep, eng, importance, out_dir: Path, k: int):
    m = metrics.set_index("model")
    pop, als_row = m.iloc[0], m.iloc[2]
    hyb, deb = m.iloc[3], m.iloc[4]
    nd = f"ndcg@{k}"
    lift = (hyb[nd] / pop[nd] - 1) * 100
    cov_gain = (deb["coverage"] / hyb["coverage"] - 1) * 100
    nd_cost = (deb[nd] / hyb[nd] - 1) * 100
    pop_drop = (1 - deb["avg_log_popularity"] / hyb["avg_log_popularity"]) * 100
    auc_gain = (eng["auc"] - eng["baseline_auc_item_pos_rate"]) * 100

    millions = summary["n_ratings_used"] / 1e6
    if lift > 0:
        b1 = (f"- Built an end-to-end recommendation and engagement-prediction pipeline on {millions:.1f}M MovieLens "
              f"ratings using PySpark ALS, a genre content model and LightGBM; the hybrid improved NDCG@{k} by "
              f"{lift:.0f}% over a popularity baseline and the engagement model reached AUC {eng['auc']:.2f} "
              f"on a time-based holdout.")
    else:
        b1 = (f"- NOTE: the hybrid did NOT beat the popularity baseline ({lift:+.1f}% NDCG@{k}). Tune ALS "
              f"(--als-rank, --als-alpha, --als-reg) before claiming a ranking improvement. "
              f"Engagement model AUC on the time-based holdout: {eng['auc']:.2f}.")
    if cov_gain > 0:
        b2 = (f"- Reduced popularity bias with a re-ranking step, raising catalog coverage by {cov_gain:.0f}% for a "
              f"{abs(nd_cost):.1f}% NDCG@{k} change; served recommendations through a FastAPI service with Docker, "
              f"pytest and GitHub Actions CI.")
    else:
        b2 = "- NOTE: debiasing did not raise coverage within the allowed NDCG drop; check debias_sweep.csv."
    bullets = b1 + "\n" + b2
    synth = "SYNTHETIC DATA - do not quote these numbers." if summary["synthetic"] else ""

    text = f"""# Results summary (auto-generated)

Data: {summary['n_ratings_used']:,} ratings, {summary['n_users']:,} users, {summary['n_items']:,} items,
sparsity {summary['sparsity']:.2%}. {synth}

## Ranking (test period, K={k})
```
{metrics.round(4).to_string(index=False)}
```

- Hybrid vs popularity baseline: **{lift:+.1f}% NDCG@{k}**
- Debiasing (lambda={summary['debias_lambda']:g}): **{cov_gain:+.1f}% catalog coverage**, {nd_cost:+.1f}% NDCG@{k},
  {pop_drop:.1f}% lower average recommended-item popularity
- Spark ALS trained on {summary['als_positive_interactions']:,} interactions in {summary['als_train_seconds']} s

## Engagement prediction (test period)
- AUC **{eng['auc']:.3f}** vs {eng['baseline_auc_item_pos_rate']:.3f} for the item-like-rate baseline ({auc_gain:+.1f} pts)
- F1 {eng['f1']:.3f}, accuracy {eng['accuracy']:.3f}, log-loss {eng['logloss']:.3f}
- Top features: {', '.join(importance['feature'].head(5))}

## Resume bullets (check every number before using it)
{bullets}
"""
    (out_dir / "results_summary.md").write_text(text)


def main():
    p = argparse.ArgumentParser(description="MediaMatch pipeline")
    p.add_argument("--data-dir", default=str(config.RAW_DIR))
    p.add_argument("--out-dir", default=str(config.ART_DIR))
    p.add_argument("--synthetic", action="store_true", help="use generated data (no download)")
    p.add_argument("--max-users", type=int, default=None, help="sample this many users (speed)")
    p.add_argument("--als-rank", type=int, default=64)
    p.add_argument("--als-iters", type=int, default=10)
    p.add_argument("--als-alpha", type=float, default=40.0)
    p.add_argument("--als-reg", type=float, default=0.05)
    p.add_argument("--spark-memory", default="4g")
    p.add_argument("--serve-users", type=int, default=2000)
    p.add_argument("--quick", action="store_true", help="small ALS + skip SQL EDA")
    a = p.parse_args()
    run(
        raw_dir=a.data_dir, synthetic=a.synthetic, max_users=a.max_users, out_dir=a.out_dir,
        als_rank=16 if a.quick else a.als_rank, als_iters=5 if a.quick else a.als_iters,
        als_alpha=a.als_alpha, als_reg=a.als_reg,
        spark_memory=a.spark_memory, serve_users=a.serve_users, skip_sql_eda=a.quick,
    )


if __name__ == "__main__":
    main()
