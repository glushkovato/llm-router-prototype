"""Embed curated RouterBench prompts with a frozen MiniLM encoder, cached to
disk so it is computed exactly once.

Model: sentence-transformers/all-MiniLM-L6-v2 weights, loaded directly via
`transformers` (AutoTokenizer + AutoModel) with the model's documented
mean-pooling + L2-normalize recipe. 

Run: ./.venv/bin/python embed.py
"""
import ast
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

torch.set_num_threads(os.cpu_count() or 4)

CURATED = "data/curated.pkl"
MODEL_DIR = "models/all-MiniLM-L6-v2"
OUT = "data/embeddings.npy"
BATCH_SIZE = 64
MAX_LENGTH = 256
SEED = 42


def prompt_to_text(raw):
    """curated['prompt'] cells are string reprs of a python list of parts
    (e.g. ['task instructions', 'question']); join in order for embedding."""
    parts = ast.literal_eval(raw)
    return "\n\n".join(parts)


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def main():
    torch.manual_seed(SEED)

    model_dir = sys.argv[1] if len(sys.argv) > 1 else MODEL_DIR
    out_path = sys.argv[2] if len(sys.argv) > 2 else OUT
    print(f"model_dir={model_dir}  out={out_path}")

    df = pd.read_pickle(CURATED)
    texts = [prompt_to_text(p) for p in df["prompt"]]

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True)
    model.eval()

    print(f"torch threads: {torch.get_num_threads()}", flush=True)
    embeddings = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            enc = tok(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            out = model(**enc)
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embeddings[start:start + len(batch)] = normed.numpy()
            if (start // BATCH_SIZE) % 10 == 0:
                elapsed = time.time() - t0
                rate = (start + len(batch)) / max(elapsed, 1e-9)
                print(f"  {start + len(batch)}/{len(texts)}  ({rate:.1f} rows/s)", flush=True)

    np.save(out_path, embeddings)
    print(f"\nSaved embeddings {embeddings.shape} -> {out_path}")
    assert embeddings.shape[0] == len(df), "row-alignment mismatch with curated.pkl"


if __name__ == "__main__":
    main()
