from mediamatch.data import Index, filter_sparse, generate_synthetic, temporal_split, to_csr


def _small():
    ratings, movies = generate_synthetic(n_users=200, n_items=150, seed=1)
    return filter_sparse(ratings), movies


def test_temporal_split_has_no_time_leakage():
    ratings, _ = _small()
    train, val, test = temporal_split(ratings)
    assert len(train) + len(val) + len(test) == len(ratings)
    for u, t in train.groupby("userId"):
        v = val[val["userId"] == u]
        s = test[test["userId"] == u]
        if len(v):
            assert t["timestamp"].max() <= v["timestamp"].min()
        if len(s):
            assert t["timestamp"].max() <= s["timestamp"].min()


def test_filter_sparse_enforces_minimums():
    ratings, _ = _small()
    assert ratings.groupby("userId").size().min() >= 20
    assert ratings.groupby("movieId").size().min() >= 20


def test_index_and_csr_shapes():
    ratings, _ = _small()
    train, _, _ = temporal_split(ratings)
    index = Index.from_ratings(train)
    m = to_csr(train, index)
    assert m.shape == (index.n_users, index.n_items)
    assert m.nnz == len(train)
