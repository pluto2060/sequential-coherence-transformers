"""T1.6 (Exp1): does a linear Time Direction exist in the residual stream,
and does it depend on training-corpus ordering (A forward vs B reversed vs
C permuted)?

Uses probe_utils.py (T0.4) directly -- no reimplementation, per the
"canonical methodology" requirement.

Falsifiability criterion (Sheet 2 Hypothesis Matrix, Exp1 row): if C's probe
accuracy is statistically indistinguishable from chance (binomial 95% CI),
that is evidence FOR H0 (ordering matters). If C's probe accuracy stays high
and comparable to A, that is evidence FOR H1 (ordering-independent).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from probe_utils import pca_time_direction, linear_probe_accuracy


def load_future_past(dataset_id, act_dir="activations"):
    data = np.load(Path(act_dir) / f"dataset_{dataset_id}_future_past.npz", allow_pickle=True)
    return data["hidden_states"], data["labels"]


def binomial_ci95(k, n):
    """Wilson score interval for a proportion, k successes out of n trials."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    z = 1.959963985
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (center - margin, center + margin)


def separation_ratio(h, labels):
    """Mean-difference-norm / average-within-class-std -- a continuous measure
    of class separation that doesn't saturate at 1.0 like probe accuracy does
    (probe accuracy is uninformative here since layer 0 -- raw embeddings,
    before any transformer computation -- is ALREADY perfectly separable by
    construction: any unique tense-marker token like 'begun'/'finished'
    trivially shifts the mean-pooled embedding. This is expected and doesn't
    reflect learned structure. The separation ratio's *growth through depth*
    is the actual signal: it measures whether the model amplifies or
    compresses the initial lexical distinction as it processes deeper).
    """
    mu0 = h[labels == 0].mean(axis=0)
    mu1 = h[labels == 1].mean(axis=0)
    sep = np.linalg.norm(mu1 - mu0)
    within_std = np.sqrt((h[labels == 0].var(axis=0).mean() + h[labels == 1].var(axis=0).mean()) / 2)
    return float(sep), float(within_std), float(sep / within_std) if within_std > 0 else float("nan")


def run_layer_analysis(dataset_id, act_dir="activations", n_layers=9):
    hidden_states, labels = load_future_past(dataset_id, act_dir)
    results = []
    for layer in range(n_layers):
        h = hidden_states[:, layer, :]  # (n_samples, d_model)
        pca, explained_var = pca_time_direction(h, n_components=5)
        probe = linear_probe_accuracy(h, labels, cv=5)
        sep, within_std, ratio = separation_ratio(h, labels)
        results.append({
            "dataset_id": dataset_id,
            "layer_idx": layer,
            "pc1_explained_variance": float(explained_var[0]),
            "probe_accuracy": probe["mean_accuracy"],
            "probe_accuracy_std": probe["std"],
            "chance_level": probe["chance_level"],
            "separation_norm": sep,
            "within_class_std": within_std,
            "separation_ratio": ratio,
        })
    return results


def chance_level_test(accuracy, n_samples, chance=0.5, alpha=0.05):
    """Binomial test: is `accuracy` significantly different from chance?"""
    k = int(round(accuracy * n_samples))
    result = stats.binomtest(k, n_samples, chance, alternative="two-sided")
    return {
        "p_value": float(result.pvalue),
        "significant": bool(result.pvalue < alpha),
        "ci95": tuple(float(x) for x in binomial_ci95(k, n_samples)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act_dir", default="activations")
    ap.add_argument("--out", default="exp1_results.json")
    ap.add_argument("--domain_label", default="primary")
    args = ap.parse_args()

    all_results = {}
    for dataset_id in ("A", "B", "C"):
        all_results[dataset_id] = run_layer_analysis(dataset_id, act_dir=args.act_dir)

    from probe_sentences import build_future_past_probes
    n_samples = len(build_future_past_probes())

    print("NOTE: probe_accuracy saturates at 1.000 from layer 0 onward for A/B/C alike --")
    print("layer 0 is the raw embedding lookup (no transformer computation), and any unique")
    print("tense-marker token ('begun' vs 'finished') trivially makes classes linearly")
    print("separable by construction. This is expected, not a finding. The informative signal")
    print("is separation_ratio's growth THROUGH DEPTH -- whether the model amplifies or")
    print("compresses the initial lexical distinction as it processes deeper.\n")

    print(f"{'Layer':>6} | {'A ratio':>9} | {'B ratio':>9} | {'C ratio':>9} | {'B/A':>6} | {'C/A':>6}")
    print("-" * 60)
    summary_rows = []
    for layer in range(9):
        r_a = all_results["A"][layer]["separation_ratio"]
        r_b = all_results["B"][layer]["separation_ratio"]
        r_c = all_results["C"][layer]["separation_ratio"]
        print(f"{layer:>6} | {r_a:>9.2f} | {r_b:>9.2f} | {r_c:>9.2f} | {r_b/r_a:>6.3f} | {r_c/r_a:>6.3f}")
        summary_rows.append({
            "layer": layer,
            "ratio_A": r_a, "ratio_B": r_b, "ratio_C": r_c,
            "ratio_B_over_A": r_b / r_a, "ratio_C_over_A": r_c / r_a,
            "probe_acc_A": all_results["A"][layer]["probe_accuracy"],
            "probe_acc_B": all_results["B"][layer]["probe_accuracy"],
            "probe_acc_C": all_results["C"][layer]["probe_accuracy"],
        })

    out = {"n_samples": n_samples, "chance_level": 0.5, "per_layer": summary_rows,
           "raw_results": all_results, "domain": args.domain_label,
           "caveat": "probe_accuracy is saturated at 1.0 from layer 0 due to lexical leakage "
                     "in the tense-marker tokens themselves (unavoidable for any lexically-anchored "
                     "probe under mean pooling) -- separation_ratio is the informative metric"}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")

    # Falsifiability verdict, using separation_ratio growth (last layer / layer 0) as the
    # actual signal since probe_accuracy is uninformative (saturated by design)
    growth_a = all_results["A"][8]["separation_ratio"] / all_results["A"][0]["separation_ratio"]
    growth_b = all_results["B"][8]["separation_ratio"] / all_results["B"][0]["separation_ratio"]
    growth_c = all_results["C"][8]["separation_ratio"] / all_results["C"][0]["separation_ratio"]
    print(f"\nSeparation-ratio growth (layer 8 / layer 0): A={growth_a:.3f} B={growth_b:.3f} C={growth_c:.3f}")
    print("Interpretation: this is a DESCRIPTIVE signal, not yet a statistical test -- a single")
    print("640-sample run on one 25M-param seed is NOT sufficient to draw a causal verdict.")
    print("This result motivates Exp3 (Year Regression, R5-leakage-guarded) and the")
    print("Temporal-Entropy metric (Phase 3) as the actual falsifiability tests for H0/H1.")


if __name__ == "__main__":
    main()
