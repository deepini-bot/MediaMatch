"""Spark helpers: local session, ALS training and SQL-based EDA."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def get_spark(memory: str = "4g", partitions: int = 8):
    # make sure workers use the same Python as the driver
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[*]")
        .appName("MediaMatch")
        .config("spark.driver.memory", memory)
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def train_als(
    spark,
    positives: pd.DataFrame,
    n_users: int,
    n_items: int,
    work_dir: Path,
    rank: int = 64,
    reg: float = 0.05,
    iters: int = 10,
    alpha: float = 40.0,
    seed: int = config.SEED,
):
    """Train implicit-feedback ALS on liked interactions (u, i columns) with Spark MLlib.

    Returns (user_factors, item_factors, train_seconds). The data goes through parquet so the
    same code scales from 100k to 25M ratings without pushing rows through the driver.
    """
    from pyspark.ml.recommendation import ALS

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "als_positives.parquet"
    positives[["u", "i"]].assign(r=np.float32(1.0)).to_parquet(path, index=False)

    sdf = spark.read.parquet(str(path)).repartition(spark.sparkContext.defaultParallelism)
    als = ALS(
        userCol="u", itemCol="i", ratingCol="r", implicitPrefs=True,
        rank=rank, regParam=reg, maxIter=iters, alpha=alpha, seed=seed,
        coldStartStrategy="drop",
    )
    t0 = time.time()
    model = als.fit(sdf)
    # force the factors to materialise so the timing is honest
    uf = model.userFactors.toPandas()
    vf = model.itemFactors.toPandas()
    seconds = time.time() - t0

    U = np.zeros((n_users, rank), dtype=np.float32)
    V = np.zeros((n_items, rank), dtype=np.float32)
    U[uf["id"].to_numpy()] = np.vstack(uf["features"].to_numpy())
    V[vf["id"].to_numpy()] = np.vstack(vf["features"].to_numpy())
    return U, V, seconds


def run_sql_eda(spark, ratings: pd.DataFrame, movies: pd.DataFrame, out_dir: Path) -> dict:
    """A few Spark SQL queries on the cleaned ratings; saved as CSVs for the notebook / Tableau."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # go through parquet (not createDataFrame) so this also works for tens of millions of rows
    tmp = out_dir / "ratings_clean.parquet"
    ratings.assign(rating=ratings["rating"].astype("float64")).to_parquet(tmp, index=False)
    spark.read.parquet(str(tmp)).createOrReplaceTempView("ratings")
    spark.createDataFrame(movies[["movieId", "title"]].astype({"movieId": "int64"})).createOrReplaceTempView("movies")

    queries = {
        "rating_distribution": """
            SELECT rating, COUNT(*) AS n FROM ratings GROUP BY rating ORDER BY rating""",
        "ratings_per_year": """
            SELECT year(timestamp(timestamp)) AS year, COUNT(*) AS n_ratings,
                   COUNT(DISTINCT userId) AS n_users
            FROM ratings GROUP BY 1 ORDER BY 1""",
        "top_movies": """
            SELECT m.title, COUNT(*) AS n_ratings, ROUND(AVG(r.rating), 2) AS avg_rating
            FROM ratings r JOIN movies m USING (movieId)
            GROUP BY m.title ORDER BY n_ratings DESC LIMIT 20""",
        "user_activity": """
            SELECT percentile_approx(n, array(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)) AS pct
            FROM (SELECT userId, COUNT(*) AS n FROM ratings GROUP BY userId)""",
    }
    results = {}
    for name, sql in queries.items():
        df = spark.sql(sql).toPandas()
        df.to_csv(out_dir / f"{name}.csv", index=False)
        results[name] = df
    tmp.unlink(missing_ok=True)
    return results
