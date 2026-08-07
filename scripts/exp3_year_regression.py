"""T2.3/T2.4 (Exp3): Hidden -> Year regression, per layer, per dataset (A/B/C).

Falsifiability criterion (Sheet 2 Hypothesis Matrix, Exp3 row): if C's R^2
is not significantly lower than A's, that undermines H0 (ordering not
necessary for year-prediction to work) -- described in the roadmap as
"an enormous result" if it held up.

Group-aware CV: samples are 3 paraphrases x 10 years. A naive random
train/test split could put paraphrases of the SAME year in both train and
test, inflating R^2 via near-duplicate leakage rather than genuine
generalization to held-out years. Uses leave-one-year-out CV instead.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut


def load_year_anchored(dataset_id, act_dir="activations"):
    data = np.load(Path(act_dir) / f"dataset_{dataset_id}_year_anchored.npz", allow_pickle=True)
    return data["hidden_states"], data["years"]


def leave_one_year_out_r2(h, years, alpha=10.0):
    """Leave-one-year-out CV: train on 9 years' worth of samples, predict the
    held-out year's samples. Returns held-out predictions and true years for
    computing an honest out-of-group R^2 (not just per-fold average, since
    fold sizes are equal here it's equivalent, but this is more auditable).
    """
    logo = LeaveOneGroupOut()
    preds = np.zeros_like(years, dtype=float)
    for train_idx, test_idx in logo.split(h, years, groups=years):
        model = Ridge(alpha=alpha)
        model.fit(h[train_idx], years[train_idx])
        preds[test_idx] = model.predict(h[test_idx])

    ss_res = np.sum((years - preds) ** 2)
    ss_tot = np.sum((years - years.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    mae = float(np.mean(np.abs(preds - years)))
    return {"r2": float(r2), "mae": mae, "predictions": preds.tolist()}


def main():
    all_results = {}
    for dataset_id in ("A", "B", "C"):
        h_all, years = load_year_anchored(dataset_id)
        layer_results = []
        for layer in range(h_all.shape[1]):
            h = h_all[:, layer, :]
            result = leave_one_year_out_r2(h, years)
            layer_results.append({"layer": layer, **result})
        all_results[dataset_id] = layer_results

    print(f"{'Layer':>6} | {'A R2':>8} | {'B R2':>8} | {'C R2':>8} | {'A MAE':>8} | {'C MAE':>8}")
    print("-" * 60)
    summary = []
    for layer in range(9):
        r2_a = all_results["A"][layer]["r2"]
        r2_b = all_results["B"][layer]["r2"]
        r2_c = all_results["C"][layer]["r2"]
        mae_a = all_results["A"][layer]["mae"]
        mae_c = all_results["C"][layer]["mae"]
        print(f"{layer:>6} | {r2_a:>8.3f} | {r2_b:>8.3f} | {r2_c:>8.3f} | {mae_a:>8.1f} | {mae_c:>8.1f}")
        summary.append({"layer": layer, "r2_A": r2_a, "r2_B": r2_b, "r2_C": r2_c,
                         "mae_A": mae_a, "mae_B": all_results["B"][layer]["mae"], "mae_C": mae_c})

    out = {
        "method": "leave_one_year_out Ridge regression, alpha=10.0",
        "n_samples": 30, "n_groups": 10,
        "per_layer": summary,
        "raw_results": all_results,
        "caveat": "n=30 (3 paraphrases x 10 years) is small; leave-one-year-out CV avoids "
                  "paraphrase-leakage inflation but per-fold variance is high with this few groups. "
                  "Treat R2 as a descriptive signal pending a larger year-anchored probe set.",
    }
    with open("exp3_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> exp3_results.json")

    # Falsifiability check (Sheet 2): compare best-layer R2 for A vs C
    best_a_layer = max(range(9), key=lambda l: all_results["A"][l]["r2"])
    r2_a_best = all_results["A"][best_a_layer]["r2"]
    r2_c_best = all_results["C"][best_a_layer]["r2"]
    print(f"\nAt A's best layer ({best_a_layer}): R2_A={r2_a_best:.3f}, R2_C={r2_c_best:.3f}")
    delta = r2_a_best - r2_c_best
    print(f"Delta (A - C): {delta:.3f}")
    if delta > 0.15:
        print("Direction consistent with H0 (C's year-prediction is meaningfully weaker than A's) "
              "-- but n=30/10-groups is too small to call this statistically confirmed.")
    elif delta < -0.05:
        print("Direction INCONSISTENT with H0 (C predicts as well or better than A) "
              "-- would be a striking anti-H0 signal if it replicates at larger n.")
    else:
        print("No clear directional signal at this sample size.")


if __name__ == "__main__":
    main()
