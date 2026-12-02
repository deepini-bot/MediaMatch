"""Data loading, cleaning, time-based splitting and indexing."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import config

RATING_FILES = ("ratings.csv", "rating.csv")
MOVIE_FILES = ("movies.csv", "movie.csv")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _find(raw_dir: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        p = Path(raw_dir) / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"None of {names} found in {raw_dir}. Download a MovieLens dataset from Kaggle "
        "and unzip it into data/raw/ (see README), or run with --synthetic."
    )


def _resolve_dir(raw_dir: Path) -> Path:
    """Find the folder that really holds the files (handles an extra ml-100k / ml-25m subfolder)."""
    raw_dir = Path(raw_dir)
    for d in [raw_dir] + sorted(p for p in raw_dir.glob("*") if p.is_dir()):
        if (d / "u.data").exists() or any((d / n).exists() for n in RATING_FILES):
            return d
    return raw_dir


def _load_ml100k(d: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MovieLens 100K uses its own layout: u.data (tab) and u.item (pipe, latin-1)."""
    ratings = pd.read_csv(
        d / "u.data", sep="\t", names=["userId", "movieId", "rating", "timestamp"]
    ).astype({"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    genre_names = pd.read_csv(d / "u.genre", sep="|", names=["name", "id"], encoding="latin-1")["name"]
    cols = ["movieId", "title", "release", "video_release", "url"] + list(genre_names)
    items = pd.read_csv(d / "u.item", sep="|", names=cols, encoding="latin-1")
    flags = items[list(genre_names)].to_numpy()
    items["genres"] = [
        "|".join(g for g, f in zip(genre_names, row) if f and g != "unknown") for row in flags
    ]
    movies = items[["movieId", "title", "genres"]].astype({"movieId": "int32"})
    return ratings, movies


def load_raw(raw_dir: Path | str = config.RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load MovieLens ratings and movies (100K, latest-small, 20M and 25M layouts)."""
    d = _resolve_dir(Path(raw_dir))
    if (d / "u.data").exists():
        return _load_ml100k(d)
    ratings = pd.read_csv(
        _find(d, RATING_FILES), usecols=["userId", "movieId", "rating", "timestamp"]
    )
    if not pd.api.types.is_numeric_dtype(ratings["timestamp"]):
        # the Kaggle 20M version stores timestamps as text like "2005-04-02 23:53:47"
        ts = pd.to_datetime(ratings["timestamp"])
        ratings["timestamp"] = (ts - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    ratings = ratings.astype(
        {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
    )
    movies = pd.read_csv(_find(d, MOVIE_FILES), usecols=["movieId", "title", "genres"])
    movies["movieId"] = movies["movieId"].astype("int32")
    return ratings, movies


# --------------------------------------------------------------------------- #
# Synthetic data (for tests, CI and a quick demo; NOT for resume numbers)
# --------------------------------------------------------------------------- #
GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War",
]


def generate_synthetic(
    n_users: int = 1500, n_items: int = 800, min_ratings: int = 30, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small MovieLens-like dataset with long-tail popularity, genre taste and latent taste."""
    rng = np.random.default_rng(seed)
    n_g, n_f = len(GENRES), 6

    # items: genres (1-3 each), release year, quality, popularity (long tail)
    item_g = np.zeros((n_items, n_g))
    for i in range(n_items):
        item_g[i, rng.choice(n_g, size=rng.integers(1, 4), replace=False)] = 1
    year = rng.integers(1970, 2019, size=n_items)
    quality = rng.normal(0, 0.5, size=n_items)
    pop = rng.pareto(1.2, size=n_items) + 1
    pop = pop / pop.sum()
    item_f = rng.normal(0, 1, size=(n_items, n_f))

    # users: genre taste, latent taste, generosity
    user_g = rng.normal(0, 1, size=(n_users, n_g))
    user_f = rng.normal(0, 1, size=(n_users, n_f))
    generosity = rng.normal(0, 0.4, size=n_users)

    rows = []
    t_start, t_end = 1_100_000_000, 1_600_000_000
    for u in range(n_users):
        affinity = item_g @ user_g[u] * 0.5 + item_f @ user_f[u] * 0.4
        logits = np.log(pop) + 0.8 * affinity
        p = np.exp(logits - logits.max())
        p /= p.sum()
        n_u = int(min_ratings + rng.lognormal(3.3, 0.7))
        n_u = min(n_u, n_items - 1)
        items = rng.choice(n_items, size=n_u, replace=False, p=p)
        times = np.sort(rng.integers(t_start, t_end, size=n_u))
        score = (
            3.4 + generosity[u] + quality[items] + 0.45 * affinity[items]
            + rng.normal(0, 0.5, size=n_u)
        )
        rating = np.clip(np.round(score * 2) / 2, 0.5, 5.0)
        rows.append(
            pd.DataFrame(
                {"userId": u + 1, "movieId": items + 1, "rating": rating, "timestamp": times}
            )
        )
    ratings = pd.concat(rows, ignore_index=True).astype(
        {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
    )
    genre_str = ["|".join(g for g, flag in zip(GENRES, row) if flag) for row in item_g]
    movies = pd.DataFrame(
        {
            "movieId": np.arange(1, n_items + 1, dtype="int32"),
            "title": [f"Movie {i + 1} ({y})" for i, y in enumerate(year)],
            "genres": genre_str,
        }
    )
    return ratings, movies


# --------------------------------------------------------------------------- #
# Cleaning and splitting
# --------------------------------------------------------------------------- #
def filter_sparse(
    ratings: pd.DataFrame,
    min_user: int = config.MIN_USER_RATINGS,
    min_item: int = config.MIN_ITEM_RATINGS,
    max_users: int | None = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Optionally sample users, then drop very sparse users and items."""
    if max_users is not None:
        users = ratings["userId"].unique()
        if len(users) > max_users:
            keep = np.random.default_rng(seed).choice(users, size=max_users, replace=False)
            ratings = ratings[ratings["userId"].isin(keep)]
    for _ in range(2):
        ratings = ratings[ratings.groupby("movieId")["userId"].transform("size") >= min_item]
        ratings = ratings[ratings.groupby("userId")["movieId"].transform("size") >= min_user]
    return ratings.drop_duplicates(["userId", "movieId"]).reset_index(drop=True)


def temporal_split(
    ratings: pd.DataFrame,
    val_frac: float = config.VAL_FRAC,
    test_frac: float = config.TEST_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user time-based split: oldest ratings -> train, newest -> test.

    This mimics real use (predict what a user will watch next) and avoids the leakage
    a random split would have.
    """
    r = ratings.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(drop=True)
    g = r.groupby("userId")["movieId"]
    frac = g.cumcount().to_numpy() / g.transform("size").to_numpy()
    train = r[frac < 1 - val_frac - test_frac]
    val = r[(frac >= 1 - val_frac - test_frac) & (frac < 1 - test_frac)]
    test = r[frac >= 1 - test_frac]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Indexing and sparse matrices
# --------------------------------------------------------------------------- #
@dataclass
class Index:
    """Maps raw user / movie ids to contiguous row / column positions (built on train only)."""

    user_ids: np.ndarray
    item_ids: np.ndarray

    @classmethod
    def from_ratings(cls, train: pd.DataFrame) -> "Index":
        return cls(np.sort(train["userId"].unique()), np.sort(train["movieId"].unique()))

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def users(self, ids) -> np.ndarray:
        return pd.Index(self.user_ids).get_indexer(ids)  # -1 if unknown

    def items(self, ids) -> np.ndarray:
        return pd.Index(self.item_ids).get_indexer(ids)


def add_indices(df: pd.DataFrame, index: Index) -> pd.DataFrame:
    """Add u / i columns and drop rows whose user or item is not in the index."""
    out = df.copy()
    out["u"] = index.users(out["userId"])
    out["i"] = index.items(out["movieId"])
    return out[(out["u"] >= 0) & (out["i"] >= 0)].reset_index(drop=True)


def to_csr(df: pd.DataFrame, index: Index, value: str | None = "rating") -> sparse.csr_matrix:
    """users x items sparse matrix. value=None gives a binary matrix."""
    d = add_indices(df, index)
    vals = np.ones(len(d), dtype=np.float32) if value is None else d[value].to_numpy(np.float32)
    return sparse.csr_matrix((vals, (d["u"], d["i"])), shape=(index.n_users, index.n_items))


def item_features(movies: pd.DataFrame, item_ids: np.ndarray):
    """Multi-hot genre matrix and release year for the given movie ids."""
    m = movies.drop_duplicates("movieId").set_index("movieId").reindex(item_ids)
    genre_lists = m["genres"].fillna("").astype(str).str.split("|")
    names = sorted(
        {g for gs in genre_lists for g in gs if g and g != "(no genres listed)"}
    )
    gi = {g: j for j, g in enumerate(names)}
    G = np.zeros((len(item_ids), len(names)), dtype=np.float32)
    for r, gs in enumerate(genre_lists):
        for g in gs:
            if g in gi:
                G[r, gi[g]] = 1.0
    year = pd.to_numeric(
        m["title"].fillna("").astype(str).str.extract(r"\((\d{4})\)\s*$")[0], errors="coerce"
    ).to_numpy(dtype=float)
    return names, G, year
