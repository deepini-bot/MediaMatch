import numpy as np
from scipy import sparse

from mediamatch.bias import DebiasedModel, choose_lambda
from mediamatch.models import FactorModel, top_k


def test_top_k_never_returns_seen_items():
    scores = np.array([[0.9, 0.8, 0.7, 0.1]], dtype=np.float32)
    seen = sparse.csr_matrix(np.array([[1, 0, 0, 0]], dtype=np.float32))
    top = top_k(scores, seen, np.array([0]), 2)
    assert 0 not in top[0]
    assert list(top[0]) == [1, 2]


def test_debias_lowers_average_popularity():
    rng = np.random.default_rng(0)
    U, V = rng.normal(size=(30, 4)), rng.normal(size=(60, 4))
    log_pop = np.log1p(rng.pareto(1.0, size=60) * 50).astype(np.float32)
    base = FactorModel(U, V)
    users = np.arange(30)
    seen = sparse.csr_matrix((30, 60), dtype=np.float32)

    def avg_pop(lam):
        top = top_k(DebiasedModel(base, log_pop, lam).score(users), seen, users, 5)
        return log_pop[top].mean()

    assert avg_pop(1.0) < avg_pop(0.0)


def test_choose_lambda_respects_ndcg_budget():
    sweep = [
        {"lambda": 0.0, "ndcg@10": 0.10, "coverage": 0.3},
        {"lambda": 0.5, "ndcg@10": 0.098, "coverage": 0.6},   # within 5% -> allowed
        {"lambda": 1.0, "ndcg@10": 0.06, "coverage": 0.9},    # too costly
    ]
    assert choose_lambda(sweep, max_ndcg_drop=0.05) == 0.5
