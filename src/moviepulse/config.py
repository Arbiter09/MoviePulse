"""Centralized application configuration.

All settings are sourced from environment variables (optionally loaded
from a local `.env` file) so the same code runs unmodified across local
development, tests, and any deployment target.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017/?directConnection=true"
    mongodb_db: str = "moviepulse"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_url: str | None = None
    redis_ttl_seconds: int = 86400

    # Iceberg / Spark. The warehouse defaults to a local directory for
    # development; point it at s3://... (and set the catalog IO impl) to run
    # against object storage without touching the job code.
    iceberg_catalog: str = "moviepulse"
    iceberg_warehouse: str = "warehouse"
    iceberg_namespace: str = "curated"
    spark_master: str = "local[*]"
    spark_driver_memory: str = "4g"

    # Model artifacts
    model_artifact_dir: str = "artifacts"
    als_model_path: str = "artifacts/als_factors.npz"
    # Retained while the NumPy hybrid still backs the serving path; the Spark
    # ALS factor artifact above replaces it.
    hybrid_model_path: str = "artifacts/hybrid_model.npz"

    # TMDB enrichment (optional; scripts/enrich_tmdb.py is a no-op without it)
    tmdb_api_key: str | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # Cold start: a movie with fewer than this many ratings has unreliable
    # ALS factors and is a candidate for content-based retrieval instead.
    cold_start_min_ratings: int = 20

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    top_n_default: int = 10

    @property
    def redis_connection_url(self) -> str:
        if self.redis_url:
            return self.redis_url
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    def resolve_path(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else REPO_ROOT / path


@lru_cache
def get_settings() -> Settings:
    return Settings()
