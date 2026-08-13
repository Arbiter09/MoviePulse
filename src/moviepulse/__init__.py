"""MoviePulse: a movie recommendation engine.

ALS matrix factorization (collaborative filtering) trained with Spark
MLlib over Apache Iceberg tables, sourced from MongoDB, and served through
FastAPI with a Redis cache filled by a nightly batch job.
"""

__version__ = "0.1.0"
