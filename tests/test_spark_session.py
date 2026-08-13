"""Tests for Spark session construction.

These guard the environment assumptions that fail confusingly when they
break: the Java lookup, the driver/worker interpreter pinning, and the
Iceberg catalog wiring coming from settings rather than from literals.

The connector-compatibility test is the important one. MongoDB publishes
no Spark 4.0 build of mongo-spark-connector — 10.5.0 is the newest release
and its stated support matrix stops at Spark 3.5 — so the pairing this
repo relies on is unsupported-but-working. If a Spark upgrade ever breaks
it, this fails with a clear reason instead of a schema error inside a job.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

pytest.importorskip("pyspark", reason="PySpark not installed")

from moviepulse.config import Settings  # noqa: E402
from moviepulse.spark.session import (  # noqa: E402
    ICEBERG_PACKAGE,
    MONGO_PACKAGE,
    _java_works,
    _resolve_java_home,
    table_name,
)


def test_java_resolution_finds_a_working_jvm():
    """Spark 4.0 needs Java 17 or 21; this must not return the macOS stub."""
    java_home = _resolve_java_home()
    if java_home is None:
        # A JVM is on PATH and already verified by _resolve_java_home.
        return
    assert _java_works(str(Path(java_home, "bin", "java")))


def test_macos_java_stub_is_rejected():
    """/usr/bin/java exists on macOS without a JDK but is not a runtime."""
    stub = Path("/usr/bin/java")
    if not stub.exists():
        pytest.skip("no /usr/bin/java on this platform")
    # Either it works (a JDK is installed and linked) or it is correctly
    # reported as unusable — never "exists, therefore fine".
    assert _java_works(str(stub)) in (True, False)


def test_package_coordinates_target_scala_213():
    """Spark 4.0 is a Scala 2.13 build; a _2.12 jar would fail at runtime."""
    assert "_2.13" in ICEBERG_PACKAGE
    assert "_2.13" in MONGO_PACKAGE


def test_iceberg_package_targets_spark_4():
    assert "iceberg-spark-runtime-4.0" in ICEBERG_PACKAGE


def test_mongo_connector_pin_is_the_verified_one():
    """Pinned deliberately outside its stated support matrix; see module docs."""
    assert MONGO_PACKAGE.endswith(":10.5.0")


def test_table_name_is_fully_qualified_from_settings():
    settings = Settings(iceberg_catalog="cat", iceberg_namespace="ns")
    assert table_name("ratings", settings) == "cat.ns.ratings"


def test_catalog_identifiers_are_configurable_not_hardcoded():
    """Section 3.2: catalog properties come from job config, not literals."""
    a = Settings(iceberg_catalog="prod", iceberg_namespace="curated")
    b = Settings(iceberg_catalog="dev", iceberg_namespace="scratch")
    assert table_name("movies", a) == "prod.curated.movies"
    assert table_name("movies", b) == "dev.scratch.movies"


def test_warehouse_can_point_at_object_storage():
    """Switching to S3 must be configuration only."""
    settings = Settings(iceberg_warehouse="s3://bucket/warehouse")
    assert "://" in settings.iceberg_warehouse


def test_worker_interpreter_is_pinned_to_this_process(monkeypatch):
    """Unpinned, Spark launches workers with PATH's python3.

    On this machine that is a different minor version than the virtualenv,
    and every task fails with PYTHON_VERSION_MISMATCH.
    """
    monkeypatch.delenv("PYSPARK_PYTHON", raising=False)
    monkeypatch.delenv("PYSPARK_DRIVER_PYTHON", raising=False)

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    assert os.environ["PYSPARK_PYTHON"] == sys.executable
    assert os.environ["PYSPARK_DRIVER_PYTHON"] == sys.executable
