"""Save/load a trained HybridRecommender to/from a single .npz artifact.

Keeping this outside of HybridRecommender itself so the model classes
stay focused on fitting/predicting, and serialization concerns (what
shape of file, what metadata) live in one place the API and training
scripts both depend on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from moviepulse.models.hybrid import HybridRecommender


def save_hybrid_model(model: HybridRecommender, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        path,
        P=model.als.P_,
        Q=model.als.Q_,
        b_u=model.als.b_u_,
        b_i=model.als.b_i_,
        mu=np.array([model.als.mu_]),
        content_item_features=model.content.item_features_,
        content_similarity=model.content.similarity_,
        content_by_user_data=model.content._by_user.data,
        content_by_user_indices=model.content._by_user.indices,
        content_by_user_indptr=model.content._by_user.indptr,
        content_global_mean=np.array([model.content.global_mean_]),
        content_user_means=model.content.user_means_,
        item_counts=model.item_counts_,
        n_users=np.array([model.n_users]),
        n_movies=np.array([model.n_movies]),
        alpha_max=np.array([model.alpha_max]),
        tau=np.array([model.tau]),
        content_top_k=np.array([model.content.top_k]),
    )

    meta_path = path.with_suffix(".meta.json")
    with open(meta_path, "w") as fh:
        json.dump(
            {
                "n_users": model.n_users,
                "n_movies": model.n_movies,
                "als_n_factors": model.als.n_factors,
                "als_reg": model.als.reg,
                "als_bias_reg": model.als.bias_reg,
                "content_top_k": model.content.top_k,
                "alpha_max": model.alpha_max,
                "tau": model.tau,
            },
            fh,
            indent=2,
        )


def load_hybrid_model(path: str | Path) -> HybridRecommender:
    import scipy.sparse as sp

    path = Path(path)
    data = np.load(path, allow_pickle=False)

    n_users = int(data["n_users"][0])
    n_movies = int(data["n_movies"][0])

    model = HybridRecommender(
        n_factors=data["P"].shape[1],
        content_top_k=int(data["content_top_k"][0]),
        alpha_max=float(data["alpha_max"][0]),
        tau=float(data["tau"][0]),
    )
    model.n_users = n_users
    model.n_movies = n_movies
    model.item_counts_ = data["item_counts"]

    model.als.n_users = n_users
    model.als.n_movies = n_movies
    model.als.P_ = data["P"]
    model.als.Q_ = data["Q"]
    model.als.b_u_ = data["b_u"]
    model.als.b_i_ = data["b_i"]
    model.als.mu_ = float(data["mu"][0])

    model.content.n_users = n_users
    model.content.n_movies = n_movies
    model.content.item_features_ = data["content_item_features"]
    model.content.similarity_ = data["content_similarity"]
    model.content.global_mean_ = float(data["content_global_mean"][0])
    model.content.user_means_ = data["content_user_means"]
    model.content._by_user = sp.csr_matrix(
        (data["content_by_user_data"], data["content_by_user_indices"], data["content_by_user_indptr"]),
        shape=(n_users, n_movies),
    )

    return model
