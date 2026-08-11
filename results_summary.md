# Results Summary — every number this project produced

All numbers below are from the curated RouterBench subset (n=23,389 of 36,497 rows;
see `data_info.md` §curation and `data_prep.py`), test split n=4,678 unless noted.
Seed = 42 throughout. Source scripts: `data_prep.py`, `predictor.py`, `eval.py`.

## 1. Curated categories (stratified 80/20 split)

| category | train | test | total |
|---|---:|---:|---:|
| coding (MBPP) | 342 | 85 | 427 |
| information_lookup (MMLU non-policy + ARC-Challenge) | 10,007 | 2,502 | 12,509 |
| math_reasoning (GSM8K) | 5,960 | 1,490 | 7,450 |
| policy_triage (6 law/policy MMLU subjects) | 2,402 | 601 | 3,003 |

Flagged: coding's test n=85 is small — CIs on that row are wide throughout.

## 2. Model pool (4 candidates)

`mistralai/mistral-7b-chat` (weak/cheap) · `mistralai/mixtral-8x7b-chat` (mid) ·
`zero-one-ai/Yi-34B-Chat` (cheap-strong) · `gpt-4-1106-preview` (frontier)

## 3. Predictor correlations — Pearson / Spearman, per model, test set (n=4,678)

| model | MiniLM linear (P/S) | MiniLM kNN (P/S) | mpnet linear (P/S) | mpnet kNN (P/S) |
|---|---|---|---|---|
| mistral-7b-chat | 0.2064 / 0.3439 | 0.1887 / 0.3069 | 0.1989 / 0.3382 | 0.1962 / 0.3253 |
| mixtral-8x7b-chat | 0.3777 / 0.4085 | 0.3792 / 0.4087 | 0.4022 / 0.4304 | 0.3869 / 0.4123 |
| Yi-34B-Chat | 0.3266 / 0.3769 | 0.3150 / 0.3660 | 0.3356 / 0.3762 | 0.3312 / 0.3684 |
| gpt-4-1106-preview | 0.3216 / 0.5052 | 0.3393 / 0.4891 | 0.3424 / 0.5224 | 0.3412 / 0.4859 |

## 4. Top-1 diagnostic (tie-free subset, n=950/4,678) — NOT a routing result, see caveats in §5 of the write-up

| | MiniLM | mpnet |
|---|---:|---:|
| random choice (1/M) | 0.2500 | 0.2500 |
| majority-model rule (always gpt-4 = always-frontier) | 0.6011 | 0.6011 |
| linear head top-1 accuracy | 0.5979 | 0.6000 |
| kNN top-1 accuracy | 0.5653 | 0.5621 |

Per-model unique-best share (true labels, encoder-independent): mistral-7b 0.1053,
mixtral 0.1263, Yi-34B 0.1674, **gpt-4 0.6011**.

## 5. Cheap-sufficiency AUC — the diagnostic that matches the routing objective (full test set, n=4,678, ties included)

Target: cheapest model (mistral-7b-chat) matches the best true quality on this query.

| | MiniLM | mpnet |
|---|---:|---:|
| base rate | 0.3531 | 0.3531 |
| linear head AUC | 0.5009 | 0.5008 |
| kNN AUC | 0.5030 | 0.5059 |
| linear head margin std | 0.1711 | 0.1745 |
| kNN margin std | 0.1970 | 0.2048 |
| category-mean predictor AUC (no per-query signal) | 0.4730 | 0.4730 |
| category-mean predictor margin std | 0.1469 | 0.1469 |

**Success-only subset** (excludes trivial all-fail ties, n=4,374/4,678):

| | MiniLM | mpnet |
|---|---:|---:|
| linear head AUC | 0.5252 | 0.5224 |
| kNN AUC | 0.5181 | 0.5222 |

## 6. Cheap-sufficiency base rate per category, split real vs trivial (encoder-independent — true labels only)

| category | case (a) real tie | case (b) trivial all-fail | base rate total |
|---|---:|---:|---:|
| coding | 0.4353 | 0.2353 | 0.6706 |
| information_lookup | 0.2934 | 0.0779 | 0.3713 |
| math_reasoning | 0.3094 | 0.0000 | 0.3094 |
| policy_triage | 0.1930 | 0.1481 | 0.3411 |

## 7. Eval headline (test n=4,678, lambda=1.0 for the two routers)

| strategy | mean quality | total cost | mean cost |
|---|---:|---:|---:|
| always_cheapest | 0.3193 | $0.2255 | $0.00005 |
| always_frontier | 0.7663 | $17.7090 | $0.0038 |
| random | 0.5731 | $4.9330 | $0.0011 |
| **oracle** | **0.8451** | $3.7047 | $0.0008 |
| category_mean_router (λ=1) | 0.6255 | $0.9014 | $0.0002 |
| **learned_router (λ=1)** | **0.6212** | **$0.8166** | $0.0002 |

**Oracle headroom captured** (floor = always_cheapest, ceiling = oracle):
category_mean_router **58.24%**, learned_router **57.41%**.

**Router vs. random at matched cost**: interpolating the learned-router lambda sweep to
random's cost ($4.9330) gives quality 0.6873 vs random's 0.5731 — **gap +0.1142**. At the
same total spend, the router clearly beats random.

## 8. Per-category breakdown (all 6 strategies × 4 categories)

| category | strategy | mean quality [95% CI] | total cost | n |
|---|---|---|---:|---:|
| coding | always_cheapest | 0.4353 [0.3294, 0.5412] | $0.0040 | 85 |
| coding | always_frontier | 0.6706 [0.5647, 0.7647] | $0.7801 | 85 |
| coding | random | 0.5647 [0.4588, 0.6706] | $0.1931 | 85 |
| coding | oracle | 0.7647 [0.6706, 0.8588] | $0.1837 | 85 |
| coding | category_mean_router | 0.5294 [0.4235, 0.6353] | $0.0149 | 85 |
| coding | learned_router | 0.5294 [0.4235, 0.6353] | $0.0149 | 85 |
| information_lookup | always_cheapest | 0.2934 [0.2750, 0.3118] | $0.0573 | 2502 |
| information_lookup | always_frontier | 0.8453 [0.8305, 0.8585] | $2.9058 | 2502 |
| information_lookup | random | 0.6187 [0.5999, 0.6371] | $0.8361 | 2502 |
| information_lookup | oracle | 0.9221 [0.9113, 0.9321] | $0.3271 | 2502 |
| information_lookup | category_mean_router | 0.6994 [0.6811, 0.7162] | $0.2273 | 2502 |
| information_lookup | learned_router | 0.6962 [0.6783, 0.7134] | $0.1943 | 2502 |
| math_reasoning | always_cheapest | 0.4070 [0.3960, 0.4180] | $0.1375 | 1490 |
| math_reasoning | always_frontier | 0.6562 [0.6485, 0.6638] | $12.6732 | 1490 |
| math_reasoning | random | 0.5275 [0.5149, 0.5399] | $3.4677 | 1490 |
| math_reasoning | oracle | 0.7176 [0.7117, 0.7230] | $2.9733 | 1490 |
| math_reasoning | category_mean_router | 0.5383 [0.5263, 0.5495] | $0.5524 | 1490 |
| math_reasoning | learned_router | 0.5253 [0.5141, 0.5366] | $0.5166 | 1490 |
| policy_triage | always_cheapest | 0.1930 [0.1614, 0.2230] | $0.0268 | 601 |
| policy_triage | always_frontier | 0.7238 [0.6872, 0.7587] | $1.3500 | 601 |
| policy_triage | random | 0.4975 [0.4592, 0.5358] | $0.4361 | 601 |
| policy_triage | oracle | 0.8519 [0.8220, 0.8802] | $0.2206 | 601 |
| policy_triage | category_mean_router | 0.5474 [0.5075, 0.5857] | $0.1069 | 601 |
| policy_triage | learned_router | 0.5591 [0.5191, 0.5990] | $0.0907 | 601 |

## 9. Margin-escalation router (tau sweep, fixed lambda=1.0)

| tau | mean quality | total cost | escalated fraction |
|---:|---:|---:|---:|
| 0.0000 | 0.6212 | $0.8166 | 0.0% |
| 0.0043 | 0.6308 | $2.5900 | 7.8% |
| 0.0127 | 0.6524 | $5.8767 | 23.5% |
| 0.0264 | 0.6830 | $10.4929 | 45.5% |
| 0.0546 | 0.7234 | $15.2075 | 74.5% |
| 0.1129 | 0.7535 | $17.0086 | 93.4% |
| ≥0.2336 | 0.7663 | $17.7090 | 100.0% |

(Full 21-point sweep in `data/eval_results.json` → `tau_sweep`.)

- **Tau sweep vs. lambda sweep at matched cost**: mean gap −0.0247 (n=16 comparable
  points) — **tau-escalation is WORSE than simply lowering lambda**, not better.
- **Margin ↔ correctness correlation** (at λ=1.0): **0.0464** — essentially
  uncorrelated. Router's raw accuracy at λ=1.0 (ties count as correct): 0.6841.
