"""Tests for the PySpark ETL's cleaning and user-stratified split.

These build a plain local SparkSession rather than going through
`build_spark`, so they exercise the transformation logic without resolving
the Iceberg/MongoDB jars or needing either service running.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "jobs"))

pyspark = pytest.importorskip("pyspark", reason="PySpark not installed")

from moviepulse.spark.session import _resolve_java_home  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    java_home = _resolve_java_home()
    if java_home:
        os.environ["JAVA_HOME"] = java_home
        os.environ["PATH"] = f"{java_home}/bin:{os.environ.get('PATH', '')}"
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("moviepulse-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def _ratings(spark, rows):
    return spark.createDataFrame(rows, ["userId", "movieId", "rating", "timestamp"])


def test_clean_drops_out_of_range_ratings(spark):
    from etl_to_iceberg import clean_ratings

    df = _ratings(spark, [(1, 10, 5.0, 100), (1, 11, 0.0, 101), (1, 12, 6.0, 102), (1, 13, 3.0, 103)])
    kept = {r.movieId for r in clean_ratings(df).collect()}
    assert kept == {10, 13}


def test_clean_drops_nulls(spark):
    from etl_to_iceberg import clean_ratings

    df = _ratings(spark, [(1, 10, 5.0, 100), (None, 11, 4.0, 101), (1, None, 4.0, 102)])
    assert clean_ratings(df).count() == 1


def test_clean_deduplicates_user_movie_pairs(spark):
    from etl_to_iceberg import clean_ratings

    df = _ratings(spark, [(1, 10, 5.0, 100), (1, 10, 4.0, 200), (1, 11, 3.0, 300)])
    assert clean_ratings(df).count() == 2


def test_split_keeps_every_user_in_train(spark):
    """The property the stratification exists to guarantee."""
    from etl_to_iceberg import stratified_split

    rows = [(u, m, 4.0, 100 + m) for u in range(1, 21) for m in range(10)]
    train, test = stratified_split(_ratings(spark, rows), test_fraction=0.2)

    train_users = {r.userId for r in train.select("userId").distinct().collect()}
    assert train_users == set(range(1, 21))


def test_split_is_disjoint_and_complete(spark):
    from etl_to_iceberg import stratified_split

    rows = [(u, m, 4.0, 100 + m) for u in range(1, 6) for m in range(10)]
    df = _ratings(spark, rows)
    train, test = stratified_split(df, test_fraction=0.2)

    train_pairs = {(r.userId, r.movieId) for r in train.collect()}
    test_pairs = {(r.userId, r.movieId) for r in test.collect()}

    assert not (train_pairs & test_pairs)
    assert len(train_pairs) + len(test_pairs) == df.count()


def test_split_holds_out_the_most_recent_ratings(spark):
    """Test rows must postdate train rows, or evaluation leaks the future."""
    from etl_to_iceberg import stratified_split

    rows = [(1, m, 4.0, 1000 + m) for m in range(10)]
    train, test = stratified_split(_ratings(spark, rows), test_fraction=0.3)

    latest_train = max(r.timestamp for r in train.collect())
    earliest_test = min(r.timestamp for r in test.collect())
    assert latest_train < earliest_test


def test_single_rating_user_goes_entirely_to_train(spark):
    """Holding out a lone rating would create a user ALS cannot factorize."""
    from etl_to_iceberg import stratified_split

    train, test = stratified_split(_ratings(spark, [(1, 10, 5.0, 100)]), test_fraction=0.2)
    assert train.count() == 1
    assert test.count() == 0
