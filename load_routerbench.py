"""Minimal RouterBench loader + recon.

Env note: the only interpreter on this box with a working SSL module is
Python 3.6 (too old to unpickle these protocol-5 files). We built a
Python 3.8 venv and sideloaded pandas 2.0.3 wheels into it offline.
Run this with:  ./.venv/bin/python load_routerbench.py
"""
import pandas as pd

PATH = "data/routerbench_0shot.pkl"

# The 11 models in the pool. Each model contributes 3 columns:
#   "<model>"                -> performance score in [0, 1]
#   "<model>|model_response" -> the generated answer (str)
#   "<model>|total_cost"     -> estimated $ cost for that response (float)
MODELS = [
    "gpt-4-1106-preview", "gpt-3.5-turbo-1106",
    "claude-v1", "claude-v2", "claude-instant-v1",
    "mistralai/mistral-7b-chat", "mistralai/mixtral-8x7b-chat",
    "meta/llama-2-70b-chat", "meta/code-llama-instruct-34b-chat",
    "WizardLM/WizardLM-13B-V1.2", "zero-one-ai/Yi-34B-Chat",
]
META = ["sample_id", "prompt", "eval_name", "oracle_model_to_route_to"]


def load(path=PATH):
    return pd.read_pickle(path)


def quality(df, model):   # accuracy / score column for a model
    return pd.to_numeric(df[model], errors="coerce")


def cost(df, model):      # per-query dollar cost for a model
    return df[f"{model}|total_cost"]


if __name__ == "__main__":
    df = load()
    print(df.shape)                       # (36497, 37)
    print(df["eval_name"].value_counts())
    for m in MODELS:
        print(f"{m:38s} acc={quality(df,m).mean():.3f}  ${cost(df,m).mean():.6f}")
