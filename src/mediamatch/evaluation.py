"""Ranking metrics (accuracy + beyond-accuracy) for top-K recommendations."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def gini(counts: np.ndarray) -> float:
    """Gini index of exposure. 0 = every item recommended equally, 1 = one item gets everything."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def ranking_metrics(
    top: np.ndarray,
    user_idxs: np.ndarray,
    relevant: sparse.csr_matrix,
    item_log_pop: np.ndarray,
    k: int,
) -> dict:
    """top: (n_users, k) item positions. relevant: users x items binary matrix."""
    n_users, k = top.shape
    rel_counts = np.diff(relevant.indptr)[user_idxs]
    valid = rel_counts > 0
    top, user_idxs, rel_counts = top[valid], user_idxs[valid], rel_counts[valid]

    hits = np.asarray(relevant[np.repeat(user_idxs, k), top.ravel()]).ravel().reshape(top.shape)
    discounts = 1.0 / np.log2(np.arange(k) + 2)
    dcg = (hits * discounts).sum(axis=1)
    ideal = np.array([discounts[: min(k, n)].sum() for n in rel_counts])

    n_items = relevant.shape[1]
    exposure = np.bincount(top.ravel(), minlength=n_items)
    return {
        f"precision@{k}": float(hits.sum(axis=1).mean() / k),
        f"recall@{k}": float((hits.sum(axis=1) / rel_counts).mean()),
        f"ndcg@{k}": float((dcg / ideal).mean()),
        f"hit_rate@{k}": float((hits.sum(axis=1) > 0).mean()),
        "coverage": float((exposure > 0).sum() / n_items),
        "avg_log_popularity": float(item_log_pop[top].mean()),
        "gini": gini(exposure),
        "n_eval_users": int(len(user_idxs)),
    }
