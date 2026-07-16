"""K-fold cross-validation and hyperparameter search for the ALS model.

Ratings are split row-wise into folds (each user in the training data
already has enough history — see preprocessing.py — that a random
row-level k-fold split leaves every user with training ratings in every
fold's training partition). For each (n_factors, reg) combination we fit
one ALS model per fold and record its held-out RMSE, so the final
reported score for a combination is a genuine 5-fold average rather
than a single lucky split.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

from moviepulse.evaluation.metrics import rmse
from moviepulse.models.als import ALSRecommender


@dataclass
class TrialResult:
    n_factors: int
    reg: float
    bias_reg: float
    fold: int
    rmse: float
    fit_seconds: float


@dataclass
class ParamGrid:
    n_factors: list[int]
    reg: list[float]
    bias_reg: list[float] = field(default_factory=lambda: [5.0])

    def combinations(self) -> list[dict]:
        return [
            {"n_factors": nf, "reg": r, "bias_reg": br}
            for nf, r, br in product(self.n_factors, self.reg, self.bias_reg)
        ]


def make_folds(n_rows: int, n_folds: int = 5, random_state: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    return list(kf.split(np.arange(n_rows)))


def _fit_and_score_fold(
    train_df: pd.DataFrame,
    n_users: int,
    n_movies: int,
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    params: dict,
    n_iterations: int,
) -> TrialResult:
    fold_train = train_df.iloc[train_idx]
    fold_val = train_df.iloc[val_idx]

    t0 = time.time()
    model = ALSRecommender(n_iterations=n_iterations, **params)
    model.fit(fold_train, n_users, n_movies)
    fit_seconds = time.time() - t0

    pred = model.predict(fold_val["user_idx"].to_numpy(), fold_val["movie_idx"].to_numpy())
    fold_rmse = rmse(fold_val["rating"].to_numpy(), pred)

    return TrialResult(
        n_factors=params["n_factors"],
        reg=params["reg"],
        bias_reg=params["bias_reg"],
        fold=fold_idx,
        rmse=fold_rmse,
        fit_seconds=fit_seconds,
    )


def run_hyperparameter_search(
    train_df: pd.DataFrame,
    n_users: int,
    n_movies: int,
    param_grid: ParamGrid,
    n_folds: int = 5,
    n_iterations: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run k-fold CV over every combination in `param_grid`.

    Returns a long-format DataFrame with one row per (combination, fold),
    which the caller can aggregate (see scripts/tune_hyperparameters.py)
    and also persist directly as a reproducibility log.
    """
    combos = param_grid.combinations()
    folds = make_folds(len(train_df), n_folds=n_folds, random_state=random_state)

    tasks = [
        delayed(_fit_and_score_fold)(train_df, n_users, n_movies, fold_idx, train_idx, val_idx, params, n_iterations)
        for params in combos
        for fold_idx, (train_idx, val_idx) in enumerate(folds)
    ]

    if verbose:
        print(f"Running {len(combos)} hyperparameter combinations x {n_folds} folds = {len(tasks)} fits...")

    t0 = time.time()
    results: list[TrialResult] = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(tasks)
    elapsed = time.time() - t0

    if verbose:
        print(f"Hyperparameter search finished in {elapsed:.1f}s ({elapsed / len(tasks):.2f}s/fit average).")

    return pd.DataFrame([r.__dict__ for r in results])
