"""Engagement prediction: will this user like this title (rating >= threshold)?

No leakage by design:
  * every feature is computed from the TRAIN period only
  * the classifier is fitted on the VALIDATION period (which comes after train in time)
  * it is evaluated on the TEST period (which comes after validation)
This is why the ALS / content scores can be used as features without peeking at labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from . import config
from .data import Index, item_features

SMOOTHING = 10  # pseudo-counts that pull small-sample item stats toward the global mean


def build_context(train, movies, index: Index, als, content, threshold: float) -> dict:
    """Pre-compute lookup tables from the train period."""
    pos = (train["rating"] >= threshold).astype(float)
    g = train.assign(pos=pos)
    user = g.groupby("userId").agg(
        u_mean=("rating", "mean"), u_cnt=("rating", "size"), u_pos=("pos", "mean"),
        u_last_ts=("timestamp", "max"),
    )
    item = g.groupby("movieId").agg(
        i_sum=("rating", "sum"), i_cnt=("rating", "size"), i_pos_sum=("pos", "sum")
    )
    global_mean, global_pos = train["rating"].mean(), pos.mean()
    item["i_mean"] = (item["i_sum"] + SMOOTHING * global_mean) / (item["i_cnt"] + SMOOTHING)
    item["i_pos"] = (item["i_pos_sum"] + SMOOTHING * global_pos) / (item["i_cnt"] + SMOOTHING)

    all_ids = movies["movieId"].drop_duplicates().to_numpy()
    names, G, year = item_features(movies, all_ids)
    genres = pd.DataFrame(G, index=all_ids, columns=[f"g_{n}" for n in names])
    return {
        "user": user, "item": item[["i_cnt", "i_mean", "i_pos"]], "genres": genres,
        "year": pd.Series(year, index=all_ids), "index": index, "als": als,
        "content": content, "global_pos": global_pos,
    }


def build_features(df: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for col in ["u_mean", "u_cnt", "u_pos"]:
        f[col] = df["userId"].map(ctx["user"][col])
    for col in ["i_cnt", "i_mean", "i_pos"]:
        f[col] = df["movieId"].map(ctx["item"][col])

    f["days_since_last_train"] = (df["timestamp"] - df["userId"].map(ctx["user"]["u_last_ts"])) / 86400
    release = df["movieId"].map(ctx["year"])
    f["release_year"] = release
    f["year_gap"] = 1970 + df["timestamp"] / 31_556_952 - release

    # model scores, available only for users / items that exist in the train index
    idx = ctx["index"]
    u, i = idx.users(df["userId"]), idx.items(df["movieId"])
    ok = (u >= 0) & (i >= 0)
    als_s = np.full(len(df), np.nan)
    con_s = np.full(len(df), np.nan)
    if ok.any():
        als_s[ok] = ctx["als"].pair_score(u[ok], i[ok])
        con_s[ok] = ctx["content"].pair_score(u[ok], i[ok])
    f["als_score"], f["content_score"] = als_s, con_s

    g = ctx["genres"].reindex(df["movieId"].to_numpy())
    g.index = df.index
    return pd.concat([f, g], axis=1)


def _best_threshold(y, p) -> float:
    grid = np.arange(0.2, 0.81, 0.02)
    return float(grid[int(np.argmax([f1_score(y, p >= t) for t in grid]))])


def fit_and_evaluate(val, test, ctx: dict, threshold: float, seed: int = config.SEED):
    Xv, yv = build_features(val, ctx), (val["rating"] >= threshold).astype(int)
    Xt, yt = build_features(test, ctx), (test["rating"] >= threshold).astype(int)

    X_fit, X_es, y_fit, y_es = train_test_split(
        Xv, yv, test_size=0.15, random_state=seed, stratify=yv
    )
    clf = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1,
        n_jobs=1, force_col_wise=True,
    )
    clf.fit(X_fit, y_fit)

    cut = _best_threshold(y_es, clf.predict_proba(X_es)[:, 1])
    p = clf.predict_proba(Xt)[:, 1]
    prior = ctx["global_pos"]
    base_item = Xt["i_pos"].fillna(prior).to_numpy()
    base_mix = (Xt["i_pos"].fillna(prior) + Xt["u_pos"].fillna(prior)).to_numpy() / 2

    metrics = {
        "n_train_rows": int(len(Xv)), "n_test_rows": int(len(Xt)),
        "positive_rate_test": float(yt.mean()),
        "auc": float(roc_auc_score(yt, p)),
        "f1": float(f1_score(yt, p >= cut)),
        "accuracy": float(accuracy_score(yt, p >= cut)),
        "logloss": float(log_loss(yt, p)),
        "decision_threshold": cut,
        "baseline_auc_item_pos_rate": float(roc_auc_score(yt, base_item)),
        "baseline_auc_user_plus_item_rate": float(roc_auc_score(yt, base_mix)),
        "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
    }
    importance = (
        pd.DataFrame({"feature": Xv.columns, "gain": clf.booster_.feature_importance("gain")})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    return clf, metrics, importance
