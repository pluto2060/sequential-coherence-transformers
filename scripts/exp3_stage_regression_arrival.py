"""T3.3 Exp3 (Arrival replication): Hidden -> stage-index (0-3) regression, per
layer, per Arrival dataset (A'/B'/C'). Arrival-domain analogue of
exp3_stage_regression.py -- identical method (GroupKFold Ridge regression),
retargeted to the Arrival checkpoints and Arrival-native stage-index probes
(probe_sentences_arrival.py), since Arrival's physical-causation vocabulary is
disjoint from the primary training-domain vocabulary exp3_stage_regression.py
was built for.

Falsifiability criterion (same as the primary Exp3, independent-domain check):
if this replicates the primary corpus's A>C R^2 pattern, that is evidence the
finding is a general property of how this architecture encodes causal/
sequential structure, not an artifact of the training grammar's lexical
quirks -- this is what Exp5 was designed to test (roadmap: "논문의 핵심").
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from probe_sentences_arrival import STAGE_PROBE_SUBJECTS, STAGE_PROBE_SETTINGS


def load_stage_index(dataset_id, act_dir="activations_arrival"):
    data = np.load(Path(act_dir) / f"dataset_{dataset_id}_stage_index.npz", allow_pickle=True)
    return data["hidden_states"], data["stages"], data["texts"]


def build_groups(texts):
    """Group id = which (subject, setting) pair this probe came from, so a
    GroupKFold never puts the same subject/setting's 4 stage-clauses in both
    train and test. Arrival-vocabulary analogue of exp3_stage_regression's
    build_groups.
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

    n_layers = len(all_results["A"])
    print(f"{'Layer':>6} | {'A R2':>8} | {'B R2':>8} | {'C R2':>8} | {'A MAE':>7} | {'C MAE':>7}")
    print("-" * 55)
    summary = []
    for layer in range(n_layers):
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
        "domain": "arrival (independent-domain replication)",
        "n_samples": len(np.load(Path("activations_arrival") / "dataset_A_stage_index.npz",
                                  allow_pickle=True)["stages"]),
        "grouping": "(subject, setting) pair",
        "per_layer": summary,
        "raw_results": all_results,
        "replication_note": "Arrival-domain analogue of exp3_stage_regression.py, using disjoint "
                             "physical-causation vocabulary (dataset_arrival.py) to test whether the "
                             "primary corpus's A/B-vs-C pattern generalizes beyond this architecture's "
                             "training-grammar lexical quirks.",
    }
    with open("exp3_stage_results_arrival.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> exp3_stage_results_arrival.json")

    best_a_layer = max(range(n_layers), key=lambda l: all_results["A"][l]["r2"])
    r2_a_best = all_results["A"][best_a_layer]["r2"]
    r2_c_best = all_results["C"][best_a_layer]["r2"]
    print(f"\nAt A's best layer ({best_a_layer}): R2_A={r2_a_best:.3f}, R2_C={r2_c_best:.3f}")
    delta = r2_a_best - r2_c_best
    print(f"Delta (A - C): {delta:.3f}")
    if r2_a_best < 0.05:
        print("WARNING: even A's best R2 is near/below zero -- inconclusive at this scale, not "
              "evidence against H0.")
    elif delta > 0.15:
        print("Direction consistent with H0 (replicates primary corpus pattern): C's stage-index "
              "decoding is meaningfully weaker than A's.")
    elif delta < -0.05:
        print("Direction INCONSISTENT with H0: C decodes stage index as well as or better than A.")
    else:
        print("No clear directional signal.")


if __name__ == "__main__":
    main()
