"""Cost-vs-quality curve: all baselines, the oracle, and the two
lambda-swept routers (learned vs the category-mean ablation) on the same
axes. This is the main eval artifact.

Run: ./.venv/bin/python plot.py
"""
import json

import matplotlib.pyplot as plt

RESULTS = "data/eval_results.json"
OUT = "cost_quality_curve.png"
LAMBDA_DEFAULT = 1.0


def main():
    with open(RESULTS) as f:
        d = json.load(f)

    headline = {r["strategy"]: r for r in d["headline"]}
    sweep = d["sweep"]

    fig, ax = plt.subplots(figsize=(9, 6.5))

    static_points = [
        ("always_cheapest", "always cheapest", "s", "tab:gray"),
        ("always_frontier", "always frontier", "^", "tab:red"),
        ("random", "random", "x", "tab:orange"),
        ("oracle", "oracle (upper bound)", "*", "tab:green"),
    ]
    for key, label, marker, color in static_points:
        row = headline[key]
        ax.scatter(row["total_cost"], row["mean_quality"], marker=marker, s=140,
                   color=color, label=label, zorder=5, edgecolors="black", linewidths=0.5)
        ax.annotate(label, (row["total_cost"], row["mean_quality"]),
                    textcoords="offset points", xytext=(7, 5), fontsize=8)

    swept = [
        ("category_mean_router", "--o", "tab:purple", "category-mean router (ablation, no per-query signal)"),
        ("learned_router", "-o", "tab:blue", "learned router (per-query predictor)"),
    ]
    for strat, style, color, label in swept:
        pts = sweep[strat]
        costs = [p["total_cost"] for p in pts]
        quals = [p["mean_quality"] for p in pts]
        ax.plot(costs, quals, style, color=color, label=label, markersize=4, linewidth=1.5, alpha=0.85)

        row = headline[f"{strat} (lambda={LAMBDA_DEFAULT})"]
        ax.scatter(row["total_cost"], row["mean_quality"], marker="D", s=90, color=color,
                   zorder=6, edgecolors="black", linewidths=0.8)

    if "tau_sweep" in d:
        pts = d["tau_sweep"]
        costs = [p["total_cost"] for p in pts]
        quals = [p["mean_quality"] for p in pts]
        ax.plot(costs, quals, ":s", color="tab:brown", label="margin-escalation router (tau sweep, lambda=1.0)",
                 markersize=4, linewidth=1.5, alpha=0.9)

    ax.set_xscale("log")
    ax.set_xlabel("total cost on test set ($, log scale)")
    ax.set_ylabel("mean quality")
    ax.set_title("Cost vs. quality: routing strategies on curated RouterBench test set\n"
                  "(diamonds mark each router's default operating point, lambda=1.0)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
