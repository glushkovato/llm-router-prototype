"""Curate a RouterBench subset for coding / information-lookup / policy-triage /
math-reasoning, restricted to the 4 candidate models, with a stratified
train/test split.

Run: ./.venv/bin/python data_prep.py
"""
import numpy as np
import pandas as pd

SRC = "data/routerbench_0shot.pkl"
OUT = "data/curated.pkl"
SEED = 42
TEST_FRAC = 0.2

CANDIDATE_MODELS = [
    "mistralai/mistral-7b-chat",    # weak-and-cheap
    "mistralai/mixtral-8x7b-chat",  # mid-tier
    "zero-one-ai/Yi-34B-Chat",      # cheap-strong
    "gpt-4-1106-preview",           # frontier
]

POLICY_SUBJECTS = [
    "mmlu-jurisprudence", "mmlu-professional-law", "mmlu-international-law",
    "mmlu-us-foreign-policy", "mmlu-security-studies", "mmlu-moral-scenarios",
]


def curate_category(eval_name):
    if eval_name == "mbpp":
        return "coding"
    if eval_name == "grade-school-math":
        return "math_reasoning"
    if eval_name in POLICY_SUBJECTS:
        return "policy_triage"
    if eval_name.startswith("mmlu-") or eval_name == "arc-challenge":
        return "information_lookup"
    return None  # dropped: hellaswag, winogrande, chinese tasks, mtbench, misc


def stratified_split(categories, test_frac, seed):
    """Per-category shuffle + cut, so every category hits ~test_frac in test."""
    rng = np.random.RandomState(seed)
    split = pd.Series("train", index=categories.index)
    for cat, idx in categories.groupby(categories).groups.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_frac))
        split.loc[idx[:n_test]] = "test"
    return split


def main():
    df = pd.read_pickle(SRC)
    df["curated_category"] = df["eval_name"].map(curate_category)

    keep_cols = ["sample_id", "prompt", "eval_name", "curated_category"]
    for m in CANDIDATE_MODELS:
        keep_cols += [m, f"{m}|total_cost"]

    curated = df.loc[df["curated_category"].notna(), keep_cols].reset_index(drop=True)

    for m in CANDIDATE_MODELS:
        curated[m] = pd.to_numeric(curated[m], errors="coerce")

    quality_cost_cols = CANDIDATE_MODELS + [f"{m}|total_cost" for m in CANDIDATE_MODELS]
    n_missing = curated[quality_cost_cols].isna().sum().sum()
    assert n_missing == 0, f"{n_missing} missing quality/cost values among candidate models"

    curated["split"] = stratified_split(curated["curated_category"], TEST_FRAC, SEED)

    curated.to_pickle(OUT)

    print(f"Curated {len(curated)} / {len(df)} rows ({len(df) - len(curated)} dropped)\n")
    print("=== rows per category x split ===")
    tbl = curated.groupby(["curated_category", "split"]).size().unstack(fill_value=0)
    tbl["total"] = tbl["train"] + tbl["test"]
    tbl["test_frac"] = (tbl["test"] / tbl["total"]).round(3)
    print(tbl.to_string())
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
