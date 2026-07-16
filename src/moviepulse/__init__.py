"""MoviePulse: a hybrid movie recommendation engine.

Combines ALS matrix factorization (collaborative filtering) with a
content-based genre/tag similarity model, served through FastAPI with
Redis caching and PostgreSQL persistence.
"""

__version__ = "0.1.0"
