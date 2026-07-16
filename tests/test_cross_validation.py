import numpy as np
import pandas as pd

from moviepulse.evaluation.cross_validation import ParamGrid, make_folds, run_hyperparameter_search


def test_param_grid_combinations_count():
    grid = ParamGrid(n_factors=[10, 20, 30], reg=[0.1, 0.2])
    combos = grid.combinations()
    assert len(combos) == 6
    assert all({"n_factors", "reg", "bias_reg"} == set(c.keys()) for c in combos)


def test_make_folds_partitions_all_rows_disjointly():
    folds = make_folds(n_rows=20, n_folds=4, random_state=0)
    assert len(folds) == 4

    all_val_indices: list[int] = []
    for train_idx, val_idx in folds:
        assert len(train_idx) + len(val_idx) == 20
        assert set(train_idx).isdisjoint(set(val_idx))
        all_val_indices.extend(val_idx.tolist())

    # every row appears in exactly one fold's validation split
    assert sorted(all_val_indices) == list(range(20))


def test_run_hyperparameter_search_returns_one_row_per_combo_fold():
    rng = np.random.default_rng(0)
    n_users, n_movies = 15, 10
    rows = [
        (u, int(m), float(rng.integers(1, 6)))
        for u in range(n_users)
        for m in rng.choice(n_movies, size=5, replace=False)
    ]
    train_df = pd.DataFrame(rows, columns=["user_idx", "movie_idx", "rating"])

    grid = ParamGrid(n_factors=[4, 8], reg=[0.1])
    result = run_hyperparameter_search(
        train_df, n_users, n_movies, grid, n_folds=3, n_iterations=3, n_jobs=1, verbose=False
    )

    assert len(result) == 2 * 3  # 2 combos x 3 folds
    assert set(result["n_factors"].unique()) == {4, 8}
    assert (result["rmse"] > 0).all()
    assert (result["fit_seconds"] >= 0).all()
