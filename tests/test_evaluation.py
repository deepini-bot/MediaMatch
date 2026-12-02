import numpy as np
from scipy import sparse

from mediamatch.evaluation import gini, ranking_metrics


def test_ranking_metrics_hand_computed():
    # 1 user, 5 items, relevant = items 0 and 2. Recommend [2, 1, 0] (k=3)
    rel = sparse.csr_matrix(np.array([[1, 0, 1, 0, 0]], dtype=np.float32))
    top = np.array([[2, 1, 0]])
    m = ranking_metrics(top, np.array([0]), rel, np.zeros(5, dtype=np.float32), k=3)
    assert np.isclose(m["precision@3"], 2 / 3)
    assert np.isclose(m["recall@3"], 1.0)
    dcg = 1 / np.log2(2) + 1 / np.log2(4)      # hits at ranks 1 and 3
    ideal = 1 / np.log2(2) + 1 / np.log2(3)    # both relevant items at ranks 1 and 2
    assert np.isclose(m["ndcg@3"], dcg / ideal)
    assert m["hit_rate@3"] == 1.0


def test_users_without_relevant_items_are_skipped():
    rel = sparse.csr_matrix(np.array([[1, 0, 0], [0, 0, 0]], dtype=np.float32))
    top = np.array([[0, 1], [0, 1]])
    m = ranking_metrics(top, np.array([0, 1]), rel, np.zeros(3, dtype=np.float32), k=2)
    assert m["n_eval_users"] == 1


def test_gini_bounds():
    assert gini(np.array([5, 5, 5, 5])) == 0.0
    assert gini(np.array([0, 0, 0, 10])) > 0.7
