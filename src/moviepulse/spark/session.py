"""Construction of the SparkSession used by every job in `jobs/`.

Everything environment-specific is resolved here so the jobs themselves
contain no connection strings, jar coordinates, or filesystem paths.

Iceberg catalog properties come from `Settings` (and therefore from the
environment), not from literals in the job code: switching the warehouse
from the local development directory to object storage is
`ICEBERG_WAREHOUSE=s3://bucket/warehouse` plus credentials, with no code
change.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from moviepulse.config import Settings, get_settings

# Spark 4.0 is a Scala 2.13 build, so every jar must be the _2.13 artifact.
ICEBERG_PACKAGE = "org.apache.iceberg:iceberg-spark-runtime-4.0_2.13:1.11.0"

# MongoDB publishes no Spark 4.0 build: 10.5.0 is the newest release and its
# stated support matrix stops at Spark 3.5. It is pinned here anyway because
# it does work against Spark 4.0 — the connector is a DataSource V2
# implementation and the V2 API it uses is unchanged in 4.0. This is verified
# by tests/test_spark_session.py, which fails loudly if a Spark upgrade ever
# breaks the pairing.
MONGO_PACKAGE = "org.mongodb.spark:mongo-spark-connector_2.13:10.5.0"


JAVA_CANDIDATES = (
    "/opt/homebrew/opt/openjdk@21",
    "/opt/homebrew/opt/openjdk@17",
    "/opt/homebrew/opt/openjdk",
    "/usr/local/opt/openjdk@21",
    "/usr/local/opt/openjdk@17",
)


def _java_works(java_bin: str) -> bool:
    """Check that a `java` binary is a real JVM and not the macOS stub.

    macOS ships /usr/bin/java as a shim that exists, is executable, and is
    found by shutil.which — but exits non-zero with "Unable to locate a Java
    Runtime" unless a JDK is actually installed. Presence on PATH therefore
    proves nothing; it has to be run.
    """
    try:
        return subprocess.run([java_bin, "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _resolve_java_home() -> str | None:
    """Find a JVM for Spark if the environment hasn't named one.

    Spark 4.0 requires Java 17 or 21. macOS ships no JDK by default, and a
    Homebrew `openjdk` is installed keg-only (unlinked), so a working JVM
    commonly exists at a known prefix while `java` on PATH is the stub.
    """
    if os.environ.get("JAVA_HOME"):
        return os.environ["JAVA_HOME"]

    for candidate in JAVA_CANDIDATES:
        if _java_works(str(Path(candidate, "bin", "java"))):
            return candidate

    on_path = shutil.which("java")
    if on_path and _java_works(on_path):
        return None  # a usable JVM is already on PATH; let Spark find it

    raise RuntimeError(
        "No usable Java runtime found. Spark 4.0 needs Java 17 or 21.\n"
        "  macOS:  brew install openjdk@21\n"
        "  then:   export JAVA_HOME=/opt/homebrew/opt/openjdk@21\n"
        f"  (searched: {', '.join(JAVA_CANDIDATES)})"
    )


def build_spark(
    app_name: str,
    settings: Settings | None = None,
    extra_conf: dict[str, str] | None = None,
    with_mongo: bool = True,
) -> SparkSession:
    settings = settings or get_settings()

    java_home = _resolve_java_home()
    if java_home:
        os.environ["JAVA_HOME"] = java_home
        os.environ["PATH"] = f"{java_home}/bin:{os.environ.get('PATH', '')}"

    # Pin both driver and workers to the interpreter running this process.
    # Without this Spark launches workers with whatever `python3` resolves to
    # on PATH, which on this machine is a different minor version than the
    # virtualenv and fails every task with PYTHON_VERSION_MISMATCH.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    packages = [ICEBERG_PACKAGE] + ([MONGO_PACKAGE] if with_mongo else [])
    catalog = settings.iceberg_catalog

    # A relative warehouse path must become absolute before Spark resolves it
    # against its own working directory.
    warehouse = settings.iceberg_warehouse
    if "://" not in warehouse:
        warehouse = str(settings.resolve_path(warehouse))

    builder = (
        SparkSession.builder.master(settings.spark_master)
        .appName(app_name)
        .config("spark.jars.packages", ",".join(packages))
        .config("spark.driver.memory", settings.spark_driver_memory)
        .config("spark.sql.extensions", "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config(f"spark.sql.catalog.{catalog}", "org.apache.iceberg.spark.SparkCatalog")
        .config(f"spark.sql.catalog.{catalog}.type", "hadoop")
        .config(f"spark.sql.catalog.{catalog}.warehouse", warehouse)
        # Quieten the shuffle partition default (200) — this dataset is small
        # enough that 200 partitions is pure scheduling overhead.
        .config("spark.sql.shuffle.partitions", "16")
    )

    for key, value in (extra_conf or {}).items():
        builder = builder.config(key, value)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def read_mongo(spark: SparkSession, collection: str, settings: Settings | None = None):
    """Read a MongoDB collection through the mongo-spark-connector."""
    settings = settings or get_settings()
    return (
        spark.read.format("mongodb")
        .option("connection.uri", settings.mongodb_uri)
        .option("database", settings.mongodb_db)
        .option("collection", collection)
        .load()
    )


def table_name(table: str, settings: Settings | None = None) -> str:
    """Fully-qualified Iceberg table identifier: catalog.namespace.table."""
    settings = settings or get_settings()
    return f"{settings.iceberg_catalog}.{settings.iceberg_namespace}.{table}"
