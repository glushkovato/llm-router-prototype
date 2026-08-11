"""Routing decision rule: for each candidate model, compute
utility = predicted_quality - lambda * normalized_cost, and pick the argmax.

Cost is min-max normalized PER QUERY, across the M candidate models (not
globally across the dataset). Raw per-query cost varies ~1000x with
prompt/response length, so a global min-max would be dominated by a few long
outliers and squash normal-length queries into a sliver near 0 - lambda would
have no stable meaning. Per-query normalization keeps lambda's effect
consistent across queries of any length: at lambda=0 this is "always pick
highest predicted quality"; as lambda grows it converges to "always pick the
cheapest of the 4 candidates for this query".

Two quality sources plug into the same decision rule:
  - learned:        predict_quality() - the trained per-query linear head.
  - category-mean:  category_mean_quality() - mean TRAIN quality per
                     (category, model), no query-level signal at all. This is
                     the ablation: same decision rule, same cost handling,
                     only the quality signal's granularity changes.
"""
import numpy as np
import torch
import torch.nn as nn

from data_prep import CANDIDATE_MODELS

WEIGHTS_PATH = "data/predictor_linear.pt"
EMBED_DIM = 384


def normalize_cost(cost):
    """cost: (N, M). Per-row min-max normalize across the M models."""
    lo = cost.min(axis=1, keepdims=True)
    hi = cost.max(axis=1, keepdims=True)
    span = np.clip(hi - lo, 1e-12, None)
    return (cost - lo) / span


def choose(quality, cost, lam):
    """quality, cost: (N, M) arrays in the same model order. Returns (N,)
    array of chosen model indices."""
    utility = quality - lam * normalize_cost(cost)
    return np.argmax(utility, axis=1)


def utility_margin(quality, cost, lam):
    """quality, cost: (N, M). Returns (margin, argmax_idx): margin = top
    utility minus runner-up utility per row (small margin = router is nearly
    indifferent between its top two choices = low confidence), and the
    argmax index (the choice before any escalation)."""
    utility = quality - lam * normalize_cost(cost)
    sorted_u = np.sort(utility, axis=1)
    margin = sorted_u[:, -1] - sorted_u[:, -2]
    return margin, np.argmax(utility, axis=1)


def choose_with_escalation(quality, cost, lam, tau, frontier_idx):
    """Same decision rule as choose(), plus a second knob tau: if the margin
    between the top and runner-up utility is below tau, escalate to
    frontier_idx regardless of the argmax. tau=0 recovers choose() exactly -
    margin is always >= 0 by construction, so "margin < 0" never fires."""
    margin, argmax_idx = utility_margin(quality, cost, lam)
    choice = np.where(margin < tau, frontier_idx, argmax_idx)
    return choice, margin


def load_predictor(weights_path=WEIGHTS_PATH, embed_dim=EMBED_DIM, n_models=None):
    n_models = n_models or len(CANDIDATE_MODELS)
    model = nn.Linear(embed_dim, n_models)
    model.load_state_dict(torch.load(weights_path))
    model.eval()
    return model


def predict_quality(model, emb):
    """emb: (N, embed_dim) -> (N, M) predicted quality in [0,1]."""
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(emb.astype(np.float32)))).numpy()


def category_means(df_train, models=CANDIDATE_MODELS):
    """Per curated_category, mean true quality per model - computed on TRAIN
    rows only. Returns a DataFrame indexed by category."""
    return df_train.groupby("curated_category")[models].mean()


def category_mean_quality(categories, means_table, models=CANDIDATE_MODELS):
    """Broadcast the per-category mean-quality table to a (N, M) array for a
    sequence of N category labels."""
    return means_table.loc[categories, models].to_numpy()


def cheapest_model_index(df_train, models=CANDIDATE_MODELS):
    """Index into `models` of the model with lowest mean cost on TRAIN rows."""
    cost_cols = [f"{m}|total_cost" for m in models]
    return int(np.argmin(df_train[cost_cols].mean().to_numpy()))
