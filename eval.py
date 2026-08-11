"""Evaluate routing strategies on the RouterBench curated test set.

Strategies: always-cheapest, always-frontier, random, oracle (cheapest model
achieving the best per-query quality among the 4 candidates), the
category-mean-quality router (ablation: same decision rule, but quality
comes from a per-(category, model) TRAIN mean instead of a per-query
prediction - isolates whether the learned predictor has genuine per-query
discrimination or is mostly recovering category-level difficulty), and the
learned router (per-query predicted quality from predictor.py's linear head).

Headline metrics at a default lambda, oracle-headroom-captured, a full
per-category breakdown with bootstrap CIs and n, and a lambda sweep saved to
disk for plot.py.

Run: ./.venv/bin/python eval.py
"""
import json

import numpy as np
import pandas as pd

import router
from data_prep import CANDIDATE_MODELS

CURATED = "data/curated.pkl"
EMBEDDINGS = "data/embeddings.npy"
SWEEP_OUT = "data/eval_results.json"
SEED = 42
LAMBDA_DEFAULT = 1.0
LAMBDA_GRID = sorted(set([0.0] + list(np.round(np.geomspace(0.01, 10, 24), 4))))
N_BOOT = 2000


def load_test():
    df = pd.read_pickle(CURATED)
    emb = np.load(EMBEDDINGS).astype(np.float32)
    Q = df[CANDIDATE_MODELS].to_numpy(dtype=np.float64)
    C = df[[f"{m}|total_cost" for m in CANDIDATE_MODELS]].to_numpy(dtype=np.float64)
    test_mask = (df["split"] == "test").to_numpy()
    return {
        "df": df, "emb": emb, "Q": Q, "C": C,
        "test_idx": np.where(test_mask)[0],
        "train_idx": np.where(~test_mask)[0],
    }


def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return (np.nan, np.nan)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def realize(Q, C, choice_idx):
    rows = np.arange(len(choice_idx))
    return Q[rows, choice_idx], C[rows, choice_idx]


def summarize(quality, cost, label, n_boot=N_BOOT):
    lo, hi = bootstrap_ci(quality, n_boot=n_boot)
    return {
        "strategy": label,
        "mean_quality": float(quality.mean()),
        "quality_ci_lo": lo,
        "quality_ci_hi": hi,
        "total_cost": float(cost.sum()),
        "mean_cost": float(cost.mean()),
        "n": len(quality),
    }


def strategy_choices(data, cat_means, model, lam):
    Q, C = data["Q"], data["C"]
    test_idx = data["test_idx"]
    Qt, Ct = Q[test_idx], C[test_idx]
    n_test = len(test_idx)
    M = len(CANDIDATE_MODELS)

    cheapest_model = int(np.argmin(C[data["train_idx"]].mean(axis=0)))
    frontier_model = CANDIDATE_MODELS.index("gpt-4-1106-preview")

    rng = np.random.RandomState(SEED)
    random_idx = rng.randint(0, M, size=n_test)

    best_q = Qt.max(axis=1)
    is_best = Qt == best_q[:, None]
    cost_masked = np.where(is_best, Ct, np.inf)
    oracle_idx = np.argmin(cost_masked, axis=1)

    categories_test = data["df"].loc[test_idx, "curated_category"].to_numpy()
    catmean_quality = router.category_mean_quality(categories_test, cat_means)
    catmean_idx = router.choose(catmean_quality, Ct, lam)

    emb_test = data["emb"][test_idx]
    learned_quality = router.predict_quality(model, emb_test)
    learned_idx = router.choose(learned_quality, Ct, lam)

    return {
        "always_cheapest": np.full(n_test, cheapest_model),
        "always_frontier": np.full(n_test, frontier_model),
        "random": random_idx,
        "oracle": oracle_idx,
        "category_mean_router": catmean_idx,
        "learned_router": learned_idx,
    }


def headline_table(data, cat_means, model, lam=LAMBDA_DEFAULT):
    Q, C = data["Q"], data["C"]
    test_idx = data["test_idx"]
    Qt, Ct = Q[test_idx], C[test_idx]
    choices = strategy_choices(data, cat_means, model, lam)
    rows = []
    for name, idx in choices.items():
        q, c = realize(Qt, Ct, idx)
        label = f"{name} (lambda={lam})" if name in ("category_mean_router", "learned_router") else name
        rows.append(summarize(q, c, label))
    return pd.DataFrame(rows), choices


def oracle_headroom(headline_df):
    def get(prefix):
        return headline_df[headline_df["strategy"].str.startswith(prefix)].iloc[0]["mean_quality"]

    floor, ceiling = get("always_cheapest"), get("oracle")
    rows = []
    for name in ["category_mean_router", "learned_router"]:
        q = get(name)
        frac = (q - floor) / (ceiling - floor) if ceiling > floor else float("nan")
        rows.append({"strategy": name, "mean_quality": q, "oracle_headroom_captured": round(frac, 4)})
    return pd.DataFrame(rows)


def per_category_table(data, choices):
    test_idx = data["test_idx"]
    Q, C = data["Q"], data["C"]
    Qt, Ct = Q[test_idx], C[test_idx]
    cats = data["df"].loc[test_idx, "curated_category"].to_numpy()
    rows = []
    for strat, idx in choices.items():
        q_all, c_all = realize(Qt, Ct, idx)
        for cat in sorted(set(cats)):
            mask = cats == cat
            s = summarize(q_all[mask], c_all[mask], strat)
            s["category"] = cat
            rows.append(s)
    return pd.DataFrame(rows)


def lambda_sweep(data, cat_means, model, lam_grid=LAMBDA_GRID):
    Q, C = data["Q"], data["C"]
    test_idx = data["test_idx"]
    Qt, Ct = Q[test_idx], C[test_idx]
    out = {"category_mean_router": [], "learned_router": []}
    for lam in lam_grid:
        choices = strategy_choices(data, cat_means, model, lam)
        for strat in out:
            q, c = realize(Qt, Ct, choices[strat])
            out[strat].append({"lambda": lam, "mean_quality": float(q.mean()), "total_cost": float(c.sum())})
    return out


TAU_GRID = sorted(set([0.0] + list(np.round(np.geomspace(0.001, 1.0, 20), 5))))


def tau_sweep(data, model, lam, frontier_idx, tau_grid=TAU_GRID):
    """Fixed lambda, sweep the escalation threshold tau: margin < tau ->
    escalate to the frontier model regardless of argmax. tau=0 recovers the
    plain learned router exactly."""
    Q, C = data["Q"], data["C"]
    test_idx = data["test_idx"]
    Qt, Ct = Q[test_idx], C[test_idx]
    emb_test = data["emb"][test_idx]
    learned_quality = router.predict_quality(model, emb_test)
    out = []
    for tau in tau_grid:
        choice, _ = router.choose_with_escalation(learned_quality, Ct, lam, tau, frontier_idx)
        q, c = realize(Qt, Ct, choice)
        out.append({
            "tau": tau, "mean_quality": float(q.mean()), "total_cost": float(c.sum()),
            "escalated_frac": float((choice == frontier_idx).mean()),
        })
    return out


def margin_correctness_correlation(data, model, lam):
    """Pearson (point-biserial) correlation between the router's confidence
    margin at lambda and whether its (pre-escalation) choice was correct -
    i.e. achieved the best true quality among the 4 candidates for that
    query (ties count as correct)."""
    Q, C = data["Q"], data["C"]
    test_idx = data["test_idx"]
    Qt, Ct = Q[test_idx], C[test_idx]
    emb_test = data["emb"][test_idx]
    learned_quality = router.predict_quality(model, emb_test)
    margin, argmax_idx = router.utility_margin(learned_quality, Ct, lam)
    chosen_quality = Qt[np.arange(len(argmax_idx)), argmax_idx]
    best_quality = Qt.max(axis=1)
    is_correct = np.abs(chosen_quality - best_quality) < 1e-9
    corr = float(np.corrcoef(margin, is_correct.astype(np.float64))[0, 1])
    return corr, float(is_correct.mean())


def compare_frontiers(lam_pts, tau_pts):
    """At each tau-sweep cost, linearly interpolate the lambda-sweep's
    quality at that same cost and report the mean signed gap
    (tau_quality - interpolated_lambda_quality). Positive => tau sweep beats
    lowering lambda at matched cost."""
    lam_sorted = sorted(lam_pts, key=lambda r: r["total_cost"])
    lam_costs = np.array([r["total_cost"] for r in lam_sorted])
    lam_quals = np.array([r["mean_quality"] for r in lam_sorted])
    gaps = []
    for r in tau_pts:
        c = r["total_cost"]
        if c < lam_costs.min() or c > lam_costs.max():
            continue  # outside the lambda sweep's cost range, can't compare fairly
        interp_q = np.interp(c, lam_costs, lam_quals)
        gaps.append(r["mean_quality"] - interp_q)
    return float(np.mean(gaps)) if gaps else float("nan"), len(gaps)


def main():
    data = load_test()
    cat_means = router.category_means(data["df"][data["df"]["split"] == "train"])
    model = router.load_predictor()

    print(f"test n={len(data['test_idx'])}\n")
    print("=== category means (train split, true quality) ===")
    print(cat_means.to_string())

    headline, choices = headline_table(data, cat_means, model, LAMBDA_DEFAULT)
    print(f"\n=== headline: mean quality & total cost on test set (n={len(data['test_idx'])}) ===")
    print(headline.round(4).to_string(index=False))

    print("\n=== oracle headroom captured (floor=always_cheapest, ceiling=oracle) ===")
    headroom = oracle_headroom(headline)
    print(headroom.to_string(index=False))

    print("\n=== per-category breakdown ===")
    cat_table = per_category_table(data, choices)
    cols = ["category", "strategy", "mean_quality", "quality_ci_lo", "quality_ci_hi", "total_cost", "n"]
    print(cat_table[cols].round(4).to_string(index=False))

    print("\nrunning lambda sweep for plot...")
    sweep = lambda_sweep(data, cat_means, model)

    print("\n=== margin-escalation router (tau sweep, fixed lambda=%.1f) ===" % LAMBDA_DEFAULT)
    frontier_idx = CANDIDATE_MODELS.index("gpt-4-1106-preview")
    tau_pts = tau_sweep(data, model, LAMBDA_DEFAULT, frontier_idx)
    tau_df = pd.DataFrame(tau_pts)
    print(tau_df.round(4).to_string(index=False))

    mean_gap, n_compared = compare_frontiers(sweep["learned_router"], tau_pts)
    print(f"\nmean (tau_quality - interpolated_lambda_quality) at matched cost, n={n_compared} comparable points: {mean_gap:+.4f}")
    if mean_gap > 0.005:
        print("  -> tau sweep traces a BETTER frontier than lambda sweep at matched cost: "
              "escalating on low confidence beats simply lowering lambda.")
    elif mean_gap < -0.005:
        print("  -> tau sweep traces a WORSE frontier than lambda sweep at matched cost: "
              "escalating on low confidence does NOT beat simply lowering lambda.")
    else:
        print("  -> tau sweep and lambda sweep trace essentially the same frontier at matched cost: "
              "escalating on low confidence is not distinguishable from simply lowering lambda here.")

    corr, acc_at_lam = margin_correctness_correlation(data, model, LAMBDA_DEFAULT)
    print(f"\ncorrelation(margin, router choice correct) at lambda={LAMBDA_DEFAULT}: {corr:.4f}  "
          f"(router's raw accuracy at this lambda: {acc_at_lam:.4f})")

    payload = {
        "headline": headline.to_dict(orient="records"),
        "headroom": headroom.to_dict(orient="records"),
        "per_category": cat_table[cols].to_dict(orient="records"),
        "sweep": sweep,
        "tau_sweep": tau_pts,
        "tau_vs_lambda_gap": mean_gap,
        "margin_correctness_corr": corr,
    }
    with open(SWEEP_OUT, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved eval results -> {SWEEP_OUT}")


if __name__ == "__main__":
    main()
