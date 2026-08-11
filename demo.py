"""Thin CLI demo: takes a query, predicts per-model quality with the trained
linear head, applies the router's decision rule, and prints the pick and why.

No API calls, no LLM inference - the only model that runs here is the frozen
MiniLM encoder plus the trained linear head. RouterBench is precomputed;
this demo predicts, it doesn't generate.

Usage: ./.venv/bin/python demo.py "your query text here" [lambda]
"""
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import router
from data_prep import CANDIDATE_MODELS

CURATED = "data/curated.pkl"
MODEL_DIR = "models/all-MiniLM-L6-v2"
LAMBDA_DEFAULT = 1.0


def embed_query(text, tok, encoder):
    enc = tok([text], padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        out = encoder(**enc)
    mask = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return normed.numpy().astype(np.float32)


def mean_cost_per_model(models=CANDIDATE_MODELS):
    """Historical mean $/query per model, from the curated TRAIN split - used
    as the cost estimate for a brand-new query, since we can't know a
    hypothetical response's actual token count in advance."""
    df = pd.read_pickle(CURATED)
    df_train = df[df["split"] == "train"]
    cost_cols = [f"{m}|total_cost" for m in models]
    return df_train[cost_cols].mean().to_numpy()


def main():
    if len(sys.argv) < 2:
        print('Usage: ./.venv/bin/python demo.py "your query" [lambda]')
        sys.exit(1)
    query = sys.argv[1]
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else LAMBDA_DEFAULT

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    encoder = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True)
    encoder.eval()
    emb = embed_query(query, tok, encoder)

    predictor = router.load_predictor()
    quality = router.predict_quality(predictor, emb)  # (1, M)
    cost = mean_cost_per_model()[None, :]  # (1, M)

    ncost = router.normalize_cost(cost)
    utility = quality - lam * ncost
    order = np.argsort(-utility[0])
    choice_idx, runner_up_idx = int(order[0]), int(order[1])
    margin = float(utility[0, choice_idx] - utility[0, runner_up_idx])

    print(f"\nquery: {query!r}")
    print(f"lambda: {lam}\n")
    print("predicted quality per model (est. cost = historical train mean):")
    for i, m in enumerate(CANDIDATE_MODELS):
        marker = "  <-- chosen" if i == choice_idx else ""
        print(f"  {m:32s} quality={quality[0, i]:.3f}  est.cost=${cost[0, i]:.6f}{marker}")

    chosen, runner_up = CANDIDATE_MODELS[choice_idx], CANDIDATE_MODELS[runner_up_idx]
    print(f"\nchosen model: {chosen}")
    print(f"reason: utility margin over runner-up ({runner_up}) is {margin:+.4f} "
          f"[quality {quality[0, choice_idx]:.3f} vs {quality[0, runner_up_idx]:.3f}, "
          f"normalized cost {ncost[0, choice_idx]:.3f} vs {ncost[0, runner_up_idx]:.3f}, lambda={lam}]")


if __name__ == "__main__":
    main()
