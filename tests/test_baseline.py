import numpy as np
import pandas as pd
import pytest

from moviepulse.evaluation.metrics import improvement_pct, mae, rmse
from moviepulse.models.baseline import GlobalMeanBaseline, UserMeanBaseline


@pytest.fixture
def toy_train_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1, 2],
            "movie_idx": [0, 1, 0, 2, 1],
            "rating": [5.0, 3.0, 4.0, 2.0, 1.0],
        }
    )


def test_global_mean_baseline_predicts_constant(toy_train_df):
    model = GlobalMeanBaseline().fit(toy_train_df, n_users=3, n_movies=3)
    assert model.global_mean_ == pytest.approx(3.0)

    preds = model.predict(np.array([0, 1, 2]), np.array([0, 1, 2]))
    assert np.allclose(preds, 3.0)


def test_user_mean_baseline_uses_per_user_average(toy_train_df):
    model = UserMeanBaseline().fit(toy_train_df, n_users=3, n_movies=3)
    # user 0 rated {5, 3} -> mean 4; user 1 rated {4, 2} -> mean 3; user 2 rated {1} -> mean 1
    preds = model.predict(np.array([0, 1, 2]), np.array([0, 0, 0]))
    assert preds[0] == pytest.approx(4.0)
    assert preds[1] == pytest.approx(3.0)
    assert preds[2] == pytest.approx(1.0)


def test_user_mean_baseline_falls_back_to_global_mean_for_unseen_user(toy_train_df):
    model = UserMeanBaseline().fit(toy_train_df, n_users=4, n_movies=3)
    preds = model.predict(np.array([3]), np.array([0]))
    assert preds[0] == pytest.approx(model.global_mean_)


def test_rmse_and_mae_basic():
    y_true = np.array([3.0, 4.0, 5.0])
    y_pred = np.array([3.0, 4.0, 5.0])
    assert rmse(y_true, y_pred) == 0.0
    assert mae(y_true, y_pred) == 0.0

    y_pred2 = np.array([1.0, 4.0, 5.0])
    assert rmse(y_true, y_pred2) == pytest.approx(np.sqrt(4 / 3))
    assert mae(y_true, y_pred2) == pytest.approx(2 / 3)


def test_improvement_pct():
    assert improvement_pct(1.0, 0.85) == pytest.approx(15.0)
    assert improvement_pct(1.0, 1.0) == pytest.approx(0.0)
    assert improvement_pct(0.0, 0.5) == 0.0
