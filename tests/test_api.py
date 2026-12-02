import json

from fastapi.testclient import TestClient


def _client(tmp_path, monkeypatch):
    recs = {"7": [{"movie_id": i, "title": f"Movie {i}", "score": 1.0 - i / 100} for i in range(20)]}
    (tmp_path / "recommendations.json").write_text(json.dumps(recs))
    (tmp_path / "run_summary.json").write_text(json.dumps({"n_users": 1}))
    monkeypatch.setenv("MEDIAMATCH_ARTIFACTS", str(tmp_path))
    from mediamatch import api

    api._load.cache_clear()
    return TestClient(api.app)


def test_recommend_returns_k_items(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    r = c.get("/recommend/7?k=5")
    assert r.status_code == 200
    assert len(r.json()["recommendations"]) == 5


def test_unknown_user_is_404(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.get("/recommend/999").status_code == 404


def test_k_out_of_range_is_422(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.get("/recommend/7?k=500").status_code == 422
