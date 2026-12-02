"""Recommenders. All models expose score(user_idxs) -> (n_users, n_items) float32."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def zscore_rows(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)


class PopularityModel:
    """Baseline: recommend what most users liked (rating >= threshold) in train."""

    def __init__(self, train_csr: sparse.csr_matrix, threshold: float):
        pos = train_csr.copy()
        pos.data = (pos.data >= threshold).astype(np.float32)
        pos.eliminate_zeros()
        self.pop = np.asarray(pos.sum(axis=0)).ravel().astype(np.float32)

    def score(self, user_idxs: np.ndarray) -> np.ndarray:
        return np.tile(self.pop, (len(user_idxs), 1))


class ContentModel:
    """Content-based: user genre profile (from mean-centred ratings) vs TF-IDF item genres."""

    def __init__(self, train_csr: sparse.csr_matrix, genre_matrix: np.ndarray):
        n = genre_matrix.shape[0]
        idf = np.log((n + 1) / (genre_matrix.sum(axis=0) + 1)) + 1
        X = genre_matrix * idf
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        self.X = X.astype(np.float32)

        counts = np.maximum(np.diff(train_csr.indptr), 1)
        user_mean = np.asarray(train_csr.sum(axis=1)).ravel() / counts
        coo = train_csr.tocoo()
        centred = sparse.csr_matrix(
            (coo.data - user_mean[coo.row], (coo.row, coo.col)), shape=train_csr.shape
        )
        P = np.asarray(centred @ self.X)
        self.P = (P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)).astype(np.float32)

    def score(self, user_idxs: np.ndarray) -> np.ndarray:
        return self.P[user_idxs] @ self.X.T

    def pair_score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return (self.P[u] * self.X[i]).sum(axis=1)


class FactorModel:
    """Matrix-factorization scores from latent factors (trained with Spark ALS)."""

    def __init__(self, user_factors: np.ndarray, item_factors: np.ndarray):
        self.U = user_factors.astype(np.float32)
        self.V = item_factors.astype(np.float32)

    def score(self, user_idxs: np.ndarray) -> np.ndarray:
        return self.U[user_idxs] @ self.V.T

    def pair_score(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        return (self.U[u] * self.V[i]).sum(axis=1)


class HybridModel:
    """Weighted blend of row-standardised scores from several models."""

    def __init__(self, parts: list[tuple[object, float]]):
        self.parts = parts

    def score(self, user_idxs: np.ndarray) -> np.ndarray:
        total = None
        for model, w in self.parts:
            if w == 0:
                continue
            s = w * zscore_rows(model.score(user_idxs))
            total = s if total is None else total + s
        return total


def top_k(scores: np.ndarray, seen: sparse.csr_matrix, user_idxs: np.ndarray, k: int) -> np.ndarray:
    """Top-k item positions per row, never recommending items the user already has."""
    scores = np.array(scores, dtype=np.float32, copy=True)
    rows, cols = seen[user_idxs].nonzero()
    scores[rows, cols] = -np.inf
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def recommend(
    model, user_idxs: np.ndarray, seen: sparse.csr_matrix, k: int, chunk: int = 1000
) -> np.ndarray:
    out = []
    for start in range(0, len(user_idxs), chunk):
        u = user_idxs[start : start + chunk]
        out.append(top_k(model.score(u), seen, u, k))
    return np.vstack(out)
