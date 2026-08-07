"""T2.3/T2.4 Exp3 REDESIGN: Hidden -> stage-index (0-3) regression, per layer,
per dataset (A/B/C). Replaces the real-year regression (exp3_year_regression.py),
which returned an uninterpretable null result because the training corpus
contains no real historical-year content -- the probe was purely
out-of-distribution and could not have worked regardless of the ordering
hypothesis.

This version regresses onto the corpus's OWN causal-chain stage index, the
literal ordering variable the paper's central claim is about. It does not
weaken the original claim -- it is a more faithful operationalization of it.

Falsifiability criterion (same structure as Sheet 2's original Exp3 row,
retargeted): if C's R^2 (stage-index prediction) is significantly lower than
A's, that supports H0 (ordering is necessary for the model to encode
"position in the causal chain"). If C predicts stage index as well as A, that
undermines H0 -- the position signal survives permutation.

Group-aware CV: group by (subject, setting) pair so the SAME subject/setting
combination's four stage-clauses never split across train/test -- otherwise
the model could trivially memorize per-subject stage patterns instead of
generalizing the STAGE_VARIANTS structure itself.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from probe_sentences import STAGE_PROBE_SUBJECTS, STAGE_PROBE_SETTINGS, STAGE_VARIANTS


def load_stage_index(dataset_id, act_dir="activations"):
    data = np.load(Path(act_dir) / f"dataset_{dataset_id}_stage_index.npz", allow_pickle=True)
    return data["hidden_states"], data["stages"], data["texts"]


def build_groups(texts):
    """Group id = which (subject, setting) pair this probe came from, so a
    GroupKFold never puts the same subject/setting's 4 stage-clauses in both
    train and test.
    """
    groups = []
    for text in texts:
        subj = next((s for s in STAGE_PROBE_SUBJECTS if text.startswith(s)), None)
        setting = next((s for s in STAGE_PROBE_SETTINGS if text.rstrip(".").endswith(s)), None)
        groups.append(f"{subj}|{setting}")
    uniq = {g: i for i, g in enumerate(sorted(set(groups)))}
    return np.array([uniq[g] for g in groups])


def group_kfold_r2(h, stages, groups, n_splits=8, alpha=10.0):
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.zeros_like(stages, dtype=float)
    for train_idx, test_idx in gkf.split(h, stages, groups=groups):
        model = Ridge(alpha=alpha)
        model.fit(h[train_idx], stages[train_idx])
        preds[test_idx] = model.predict(h[test_idx])

    ss_res = np.sum((stages - preds) ** 2)
    ss_tot = np.sum((stages - stages.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    mae = float(np.mean(np.abs(preds - stages)))
    return {"r2": float(r2), "mae": mae}


def main():
    all_results = {}
    for dataset_id in ("A", "B", "C"):
        h_all, stages, texts = load_stage_index(dataset_id)
        groups = build_groups(texts)
        n_groups = len(set(groups))
        layer_results = []
        for layer in range(h_all.shape[1]):
            h = h_all[:, layer, :]
            result = group_kfold_r2(h, stages, groups, n_splits=min(8, n_groups))
            layer_results.append({"layer": layer, **result})
        all_results[dataset_id] = layer_results

    print(f"{'Layer':>6} | {'A R2':>8} | {'B R2':>8} | {'C R2':>8} | {'A MAE':>7} | {'C MAE':>7}")
    print("-" * 55)
    summary = []
    for layer in range(9):
        r2_a = all_results["A"][layer]["r2"]
        r2_b = all_results["B"][layer]["r2"]
        r2_c = all_results["C"][layer]["r2"]
        mae_a = all_results["A"][layer]["mae"]
        mae_c = all_results["C"][layer]["mae"]
        print(f"{layer:>6} | {r2_a:>8.3f} | {r2_b:>8.3f} | {r2_c:>8.3f} | {mae_a:>7.2f} | {mae_c:>7.2f}")
        summary.append({"layer": layer, "r2_A": r2_a, "r2_B": r2_b, "r2_C": r2_c,
                         "mae_A": mae_a, "mae_B": all_results["B"][layer]["mae"], "mae_C": mae_c})

    out = {
        "method": "GroupKFold(8) Ridge regression onto corpus-internal stage index (0-3), alpha=10.0",
        "n_samples": 960, "grouping": "(subject, setting) pair",
        "per_layer": summary,
        "raw_results": all_results,
        "redesign_note": "replaces exp3_year_regression.py (real-year probes were out-of-distribution "
                          "for this training corpus, producing an uninterpretable null result). This "
                          "version regresses onto the corpus's own stage-index variable.",
    }
    with open("exp3_stage_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> exp3_stage_results.json")

    best_a_layer = max(range(9), key=lambda l: all_results["A"][l]["r2"])
    r2_a_best = all_results["A"][best_a_layer]["r2"]
    r2_c_best = all_results["C"][best_a_layer]["r2"]
    print(f"\nAt A's best layer ({best_a_layer}): R2_A={r2_a_best:.3f}, R2_C={r2_c_best:.3f}")
    delta = r2_a_best - r2_c_best
    print(f"Delta (A - C): {delta:.3f}")
    baseline_mae = float(np.mean(np.abs(np.array([0, 1, 2, 3] * 240) - 1.5)))
    print(f"Baseline MAE (always predict mean stage 1.5): {baseline_mae:.2f}")
    if r2_a_best < 0.05:
        print("WARNING: even A's best R2 is near/below zero -- the stage-index signal may not be "
              "linearly decodable at this model scale/probe design either. Treat as inconclusive, "
              "not as evidence against H0.")
    elif delta > 0.15:
        print("Direction consistent with H0: C's stage-index decoding is meaningfully weaker than A's.")
    elif delta < -0.05:
        print("Direction INCONSISTENT with H0: C decodes stage index as well as or better than A.")
    else:
        print("No clear directional signal.")


if __name__ == "__main__":
    main()
