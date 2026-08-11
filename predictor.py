"""Reference-free quality estimation: predict each candidate model's quality
on a query from its frozen embedding alone - no answer generation, and no
separate labeling pass since labels come straight from RouterBench's
per-model quality columns.

Two predictors:
  - linear: nn.Linear(embed_dim, M), trained with BCEWithLogitsLoss using the
    raw quality score as a soft target in [0,1]. This is how the graded
    labels are handled: RouterBench is ~79% binary 0/1 but GSM8K carries
    graded fractions (0.25/0.5/0.75). BCE against a soft target is just
    cross-entropy against a Bernoulli probability, so a 0.5 label trains the
    model toward "50% confident this model gets it right" rather than being
    thresholded into a hard right/wrong bucket - no information is thrown
    away, and no special-casing is needed by category.
  - knn: k nearest neighbours in embedding space (cosine similarity, i.e. dot
    product on L2-normalized embeddings) from the train set; predicted
    quality = mean of neighbours' quality. Literature baseline (RouterBench
    paper uses kNN and MLP routers). Implemented directly on numpy rather
    than pulling in scikit-learn for one function.

Evaluated separately from the router: Pearson and Spearman between predicted
and true quality, per model, on the held-out test set. Two additional
diagnostics, neither of which is itself a routing result:
  - top-1 routing accuracy on the tie-free subset: argmax(pred) vs
    argmax(true), only where true has a unique best model. Has no cost term,
    so a constant "always predict gpt-4" rule can win it by being the most
    expensive policy in the pool - and it only covers the ~20% of rows with
    no tie, discarding the majority where routing gains actually come from
    (see cheap-sufficiency below). Read as: how much per-query discrimination
    does the predictor have, at all - not as a stand-in for routing quality.
  - cheap-sufficiency ROC-AUC on the FULL test set (ties included): the
    question routing actually asks per query isn't "which model is best" but
    "is the cheapest model good enough here". Target = 1 if the cheapest
    model's true quality equals the best true quality among the 4 candidates.
    Score = predicted_quality[cheapest] - max(predicted_quality[others]) - the
    predictor's own implied margin for "cheap keeps up". AUC measures whether
    that margin ranks cheap-sufficient queries above cheap-insufficient ones.

Run: ./.venv/bin/python predictor.py
"""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import router
from data_prep import CANDIDATE_MODELS

CURATED = "data/curated.pkl"
EMBEDDINGS = "data/embeddings.npy"
WEIGHTS_OUT = "data/predictor_linear.pt"
SEED = 42
KNN_K = 20
VAL_FRAC = 0.1  # carved out of train only, for early stopping; test set is untouched
EPOCHS = 200
PATIENCE = 15
BATCH_SIZE = 256
LR = 1e-3


def load(embeddings_path=EMBEDDINGS):
    df = pd.read_pickle(CURATED)
    emb = np.load(embeddings_path).astype(np.float32)
    assert len(df) == len(emb), f"{embeddings_path} is not row-aligned with curated.pkl"
    Y = df[CANDIDATE_MODELS].to_numpy(dtype=np.float32)  # soft labels in [0,1]
    return df, emb, Y


def train_val_split(df, seed, val_frac):
    """Carve an internal validation set out of the 'train' split, stratified
    by category, for early stopping only. 'test' rows are never touched."""
    rng = np.random.RandomState(seed)
    is_train = (df["split"] == "train").to_numpy()
    train_idx = np.where(is_train)[0]
    cats = df.loc[train_idx, "curated_category"].to_numpy()
    val_mask = np.zeros(len(train_idx), dtype=bool)
    for cat in np.unique(cats):
        idx = np.where(cats == cat)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        val_mask[idx[:n_val]] = True
    fit_idx = train_idx[~val_mask]
    val_idx = train_idx[val_mask]
    test_idx = np.where(~is_train)[0]
    return fit_idx, val_idx, test_idx


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return pearson(rx, ry)


def train_linear(emb, Y, fit_idx, val_idx, seed):
    torch.manual_seed(seed)
    Xf = torch.from_numpy(emb[fit_idx])
    Yf = torch.from_numpy(Y[fit_idx])
    Xv = torch.from_numpy(emb[val_idx])
    Yv = torch.from_numpy(Y[val_idx])

    model = nn.Linear(emb.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val, best_state, bad_epochs = float("inf"), None, 0
    n = Xf.shape[0]
    g = torch.Generator().manual_seed(seed)

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xf[idx]), Yf[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv), Yv).item()
        if val_loss < best_val - 1e-5:
            best_val, best_state, bad_epochs = val_loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"  early stop at epoch {epoch}, best val BCE={best_val:.4f}")
                break
    else:
        print(f"  ran all {EPOCHS} epochs, best val BCE={best_val:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val


def predict_linear(model, emb, idx):
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(emb[idx]))).numpy()


def predict_knn(emb, Y, train_idx, query_idx, k):
    train_emb = emb[train_idx]      # (N_train, d), L2-normalized
    query_emb = emb[query_idx]      # (N_query, d)
    sims = query_emb @ train_emb.T  # cosine sim via dot product, (N_query, N_train)
    nn_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    neighbor_quality = Y[train_idx][nn_idx]  # (N_query, k, M)
    return neighbor_quality.mean(axis=1)


def correlation_table(pred, true, models):
    rows = [{
        "model": m,
        "pearson": round(pearson(pred[:, i], true[:, i]), 4),
        "spearman": round(spearman(pred[:, i], true[:, i]), 4),
        "n": len(true),
    } for i, m in enumerate(models)]
    return pd.DataFrame(rows)


def unique_argmax_mask(true):
    true_max = true.max(axis=1)
    return (true == true_max[:, None]).sum(axis=1) == 1


def top1_accuracy(pred, true):
    """Per-query routing accuracy: does argmax(predicted quality) match
    argmax(true quality), restricted to rows where the true argmax is unique
    (no tie for best model). Closer to what routing actually needs than
    per-model correlation."""
    is_unique = unique_argmax_mask(true)
    pred_argmax = np.argmax(pred[is_unique], axis=1)
    true_argmax = np.argmax(true[is_unique], axis=1)
    return float((pred_argmax == true_argmax).mean()), int(is_unique.sum())


def reference_rates(true, models):
    """On the same tie-free (unique true argmax) subset used for top-1
    accuracy: the random-choice rate (1/M), and the rate any constant
    "always pick model X" rule would get purely by naming the model that's
    most often uniquely best (which, with no cost term at all, is the most
    expensive policy available - always-frontier)."""
    is_unique = unique_argmax_mask(true)
    true_argmax = np.argmax(true[is_unique], axis=1)
    M = true.shape[1]
    counts = np.bincount(true_argmax, minlength=M)
    shares = counts / counts.sum()
    best_i = int(np.argmax(shares))
    per_model = {m: round(float(s), 4) for m, s in zip(models, shares)}
    return 1.0 / M, float(shares[best_i]), models[best_i], per_model


def cheap_sufficiency_target(true, cheapest_idx):
    """1 if the cheapest model's true quality equals the best true quality
    among all M candidates on that query - i.e. going cheap loses nothing."""
    best_quality = true.max(axis=1)
    cheap_quality = true[:, cheapest_idx]
    return np.abs(cheap_quality - best_quality) < 1e-9


def cheap_sufficiency_breakdown(true, cheapest_idx):
    """Split the target into: (a) cheap ties a REAL, nonzero best (a genuine
    sufficiency case), vs (b) every model scored 0, so cheap "matches"
    trivially with no information in it. a | b == the full target, a & b == 0."""
    best_quality = true.max(axis=1)
    cheap_quality = true[:, cheapest_idx]
    is_sufficient = np.abs(cheap_quality - best_quality) < 1e-9
    any_success = best_quality > 1e-9
    case_a = is_sufficient & any_success
    case_b = is_sufficient & ~any_success
    return is_sufficient, case_a, case_b, any_success


def cheap_sufficiency_score(pred, cheapest_idx):
    """The predictor's own implied margin for "cheap keeps up": predicted
    quality of the cheapest model minus the best predicted quality among the
    other M-1 models. Higher (less negative) = predictor thinks cheap is
    closer to as good as the best alternative."""
    other_idx = [i for i in range(pred.shape[1]) if i != cheapest_idx]
    return pred[:, cheapest_idx] - pred[:, other_idx].max(axis=1)


def roc_auc(scores, labels):
    """AUC via the rank-sum (Mann-Whitney U) identity - avoids adding
    scikit-learn as a dependency for one function."""
    labels = np.asarray(labels, dtype=bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank().to_numpy()  # average rank on ties
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main():
    embeddings_path = sys.argv[1] if len(sys.argv) > 1 else EMBEDDINGS
    weights_out = sys.argv[2] if len(sys.argv) > 2 else WEIGHTS_OUT
    print(f"embeddings={embeddings_path}  weights_out={weights_out}")

    df, emb, Y = load(embeddings_path)
    fit_idx, val_idx, test_idx = train_val_split(df, SEED, VAL_FRAC)
    print(f"fit={len(fit_idx)}  val={len(val_idx)}  test={len(test_idx)}")

    print(f"\n=== training linear predictor: nn.Linear({emb.shape[1]}, {Y.shape[1]}), BCE, soft labels ===")
    model, best_val = train_linear(emb, Y, fit_idx, val_idx, SEED)
    torch.save(model.state_dict(), weights_out)

    pred_lin_test = predict_linear(model, emb, test_idx)
    pred_knn_test = predict_knn(emb, Y, np.concatenate([fit_idx, val_idx]), test_idx, KNN_K)
    true_test = Y[test_idx]

    random_rate, majority_rate, majority_model, per_model = reference_rates(true_test, CANDIDATE_MODELS)
    n_unique = int(unique_argmax_mask(true_test).sum())

    print(f"\n=== predictor evaluation on held-out TEST set (n={len(test_idx)}) ===")

    print(f"\n-- top-1 diagnostic (tie-free subset, n={n_unique}/{len(test_idx)}) --")
    print("Not a routing result: has no cost term, so the reference point below is the")
    print("most expensive policy in the pool, and this subset excludes the ~80% of rows")
    print("with a tie - which is where cheap-sufficiency, not best-model-picking, is what")
    print("actually drives routing gains. Read this purely as a per-query-discrimination check.")
    print(f"  random choice (1/M):                       {random_rate:.4f}")
    print(f"  always-{majority_model} (= always-frontier): {majority_rate:.4f}")
    print(f"  per-model unique-best share: {per_model}")

    print("\n-- linear head --")
    print(correlation_table(pred_lin_test, true_test, CANDIDATE_MODELS).to_string(index=False))
    acc, _ = top1_accuracy(pred_lin_test, true_test)
    gap = acc - majority_rate
    print(f"  top-1 accuracy: {acc:.4f}  ({gap:+.4f} vs always-frontier) -> "
          f"per-query discrimination is {'present but thin' if abs(gap) < 0.05 else ('real' if gap > 0 else 'thin')}")

    print(f"\n-- kNN (k={KNN_K}), literature baseline --")
    print(correlation_table(pred_knn_test, true_test, CANDIDATE_MODELS).to_string(index=False))
    acc_knn, _ = top1_accuracy(pred_knn_test, true_test)
    gap_knn = acc_knn - majority_rate
    print(f"  top-1 accuracy: {acc_knn:.4f}  ({gap_knn:+.4f} vs always-frontier)")

    print(f"\n-- cheap-sufficiency diagnostic (FULL test set, n={len(test_idx)}, ties included) --")
    print('Target: does the cheapest model in the pool match the best true quality on this query?')
    df_train = df[df["split"] == "train"]
    cheapest_idx = router.cheapest_model_index(df_train, CANDIDATE_MODELS)
    y = cheap_sufficiency_target(true_test, cheapest_idx)
    print(f"  cheapest model: {CANDIDATE_MODELS[cheapest_idx]}")
    print(f"  base rate (cheap already sufficient): {y.mean():.4f}")

    score_lin = cheap_sufficiency_score(pred_lin_test, cheapest_idx)
    auc_lin = roc_auc(score_lin, y)
    print(f"  linear head AUC: {auc_lin:.4f}")

    score_knn = cheap_sufficiency_score(pred_knn_test, cheapest_idx)
    auc_knn = roc_auc(score_knn, y)
    print(f"  kNN AUC:         {auc_knn:.4f}")

    print("\n  margin std (near 0 => AUC~0.5 is mechanical: nothing to rank on):")
    print(f"    linear head margin std: {score_lin.std():.4f}")
    print(f"    kNN margin std:         {score_knn.std():.4f}")

    cat_means_train = router.category_means(df_train, CANDIDATE_MODELS)
    categories_test = df.loc[test_idx, "curated_category"].to_numpy()
    catmean_pred_test = router.category_mean_quality(categories_test, cat_means_train, CANDIDATE_MODELS)
    score_catmean = cheap_sufficiency_score(catmean_pred_test, cheapest_idx)
    auc_catmean = roc_auc(score_catmean, y)
    print(f"\n  category-mean predictor (no per-query signal at all):")
    print(f"    margin std: {score_catmean.std():.4f}")
    print(f"    AUC:        {auc_catmean:.4f}")
    if auc_catmean > max(auc_lin, auc_knn) + 0.03:
        print("    -> category-mean scores meaningfully higher than the learned head: "
              "something is wrong in the learned path.")
    else:
        print("    -> category-mean also lands near chance: cheap-sufficiency genuinely "
              "doesn't vary much by category, so the learned head's ~0.50 is a real result, "
              "not a bug.")

    print("\n  cheap-sufficiency base rate per category:")
    base_rate_by_cat = pd.Series(y, index=categories_test).groupby(level=0).mean()
    print(base_rate_by_cat.round(4).to_string())

    print("\n-- cheap-sufficiency definition check: real success vs trivial all-fail tie --")
    is_suff, case_a, case_b, any_success = cheap_sufficiency_breakdown(true_test, cheapest_idx)
    breakdown = pd.DataFrame({
        "case_a_real_tie": case_a, "case_b_trivial_allfail": case_b,
    }, index=categories_test).groupby(level=0).mean()
    breakdown["base_rate_total"] = breakdown["case_a_real_tie"] + breakdown["case_b_trivial_allfail"]
    print(breakdown.round(4).to_string())

    print(f"\n  n with at least one model succeeding: {any_success.sum()}/{len(any_success)}")
    y_sub = is_suff[any_success]
    score_lin_sub = score_lin[any_success]
    score_knn_sub = score_knn[any_success]
    auc_lin_sub = roc_auc(score_lin_sub, y_sub)
    auc_knn_sub = roc_auc(score_knn_sub, y_sub)
    print(f"  AUC on that subset only (excludes trivial all-fail ties):")
    print(f"    linear head: {auc_lin_sub:.4f}  (full-set was {auc_lin:.4f})")
    print(f"    kNN:         {auc_knn_sub:.4f}  (full-set was {auc_knn:.4f})")

    print(f"\nSaved linear predictor weights -> {weights_out}")


if __name__ == "__main__":
    main()
