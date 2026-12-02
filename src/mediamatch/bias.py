"""Popularity-bias reduction by re-ranking.

Recommenders trained on ratings over-recommend blockbusters. We subtract a penalty
proportional to item popularity (log scale, standardised) from each user's standardised
scores. lambda = 0 means no correction; larger values push exposure to the long tail.
"""
from __future__ import annotations

import numpy as np

from .models import zscore_rows


class DebiasedModel:
    def __init__(self, base, item_log_pop: np.ndarray, lam: float):
        self.base = base
        self.lam = lam
        self.z_pop = ((item_log_pop - item_log_pop.mean()) / (item_log_pop.std() + 1e-9)).astype(
            np.float32
        )

    def score(self, user_idxs: np.ndarray) -> np.ndarray:
        return zscore_rows(self.base.score(user_idxs)) - self.lam * self.z_pop[None, :]


def choose_lambda(sweep: list[dict], max_ndcg_drop: float = 0.05, key: str = "ndcg@10") -> float:
    """Pick the lambda with the best coverage whose NDCG is within max_ndcg_drop of lambda=0.

    sweep: list of {"lambda": float, <metrics>} measured on the VALIDATION set.
    """
    base = next(r for r in sweep if r["lambda"] == 0)[key]
    ok = [r for r in sweep if r[key] >= base * (1 - max_ndcg_drop)]
    return max(ok, key=lambda r: (r["coverage"], r[key]))["lambda"]
