"""Phase 3 (Arrival replication): Temporal Entropy on the Arrival checkpoints.
Arrival-domain analogue of exp_temporal_entropy.py -- identical method, using
exp3_stage_regression_arrival's load_stage_index/build_groups (Arrival-native
stage-index probes) instead of the primary-domain versions.

H_time = H(p(stage|h)): same measurement axis as the primary-domain run.
Hypothesis (retargeted, same as primary): H_A (forward-trained) < H_C
(permutation-trained) -- ordered training should make stage-identity MORE
confidently decodable (lower entropy) than permutation-trained representations.

This is the independent-domain check for the Temporal Entropy metric itself --
the paper's stated most-novel contribution -- so replication here matters more
than any single other experiment for the paper's core claim.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from probe_utils import temporal_entropy
from exp3_stage_regression_arrival import load_stage_index, build_groups


def compute_entropy_per_layer(h_all, stages, groups, n_splits=8):
    n_layers = h_all.shape[1]
    layer_entropies_mean = []
    layer_entropies_std = []
    all_entropies = []

    for layer in range(n_layers):
        h = h_all[:, layer, :]
        gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
        oof_proba = np.zeros((len(stages), 4))
        for train_idx, test_idx in gkf.split(h, stages, groups=groups):
            clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
            clf.fit(h[train_idx], stages[train_idx])
            oof_proba[test_idx] = clf.predict_proba(h[test_idx])

        entropies = temporal_entropy(oof_proba)
        layer_entropies_mean.append(float(entropies.mean()))
        layer_entropies_std.append(float(entropies.std()))
        all_entropies.append(entropies.tolist())

    return layer_entropies_mean, layer_entropies_std, all_entropies


def main():
    max_entropy = float(np.log(4))
    print(f"max possible entropy (uniform over 4 stages): {max_entropy:.4f} nats\n")

    all_results = {}
    for dataset_id in ("A", "B", "C"):
        h_all, stages, texts = load_stage_index(dataset_id)
        groups = build_groups(texts)
        mean_h, std_h, raw_h = compute_entropy_per_layer(h_all, stages, groups)
        all_results[dataset_id] = {"mean_entropy": mean_h, "std_entropy": std_h, "raw_entropy": raw_h}
        print(f"dataset_{dataset_id}: mean H_time per layer = {[f'{x:.4f}' for x in mean_h]}")

    from scipy.stats import mannwhitneyu

    n_layers = len(all_results["A"]["mean_entropy"])
    print(f"\n{'Layer':>6} | {'H_A':>8} | {'H_B':>8} | {'H_C':>8} | {'A vs C p':>10} | {'sig?':>5}")
    print("-" * 60)
    per_layer = []
    for layer in range(n_layers):
        h_a = all_results["A"]["mean_entropy"][layer]
        h_b = all_results["B"]["mean_entropy"][layer]
        h_c = all_results["C"]["mean_entropy"][layer]
        raw_a = np.array(all_results["A"]["raw_entropy"][layer])
        raw_c = np.array(all_results["C"]["raw_entropy"][layer])
        stat, p = mannwhitneyu(raw_a, raw_c, alternative="two-sided")
        sig = p < 0.05
        print(f"{layer:>6} | {h_a:>8.4f} | {h_b:>8.4f} | {h_c:>8.4f} | {p:>10.5f} | {'YES' if sig else 'no':>5}")
        per_layer.append({
            "layer": layer, "H_A": h_a, "H_B": h_b, "H_C": h_c,
            "A_vs_C_p": float(p), "A_vs_C_significant": bool(sig),
            "H0_direction_supported": bool(h_a < h_c),
        })

    out = {
        "max_entropy_nats": max_entropy,
        "domain": "arrival (independent-domain replication)",
        "hypothesis": "H0 predicts H_A (forward) < H_C (permuted) -- ordered training yields more confident stage decoding",
        "per_layer": per_layer,
        "raw_results": all_results,
        "replication_note": "Arrival-domain analogue of exp_temporal_entropy.py -- tests whether the "
                             "primary corpus's entropy pattern (the paper's stated most-novel "
                             "contribution) generalizes to an independent, disjoint-vocabulary domain.",
    }
    with open("temporal_entropy_results_arrival.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> temporal_entropy_results_arrival.json")

    n_supporting = sum(1 for row in per_layer if row["H0_direction_supported"])
    n_sig_supporting = sum(1 for row in per_layer if row["H0_direction_supported"] and row["A_vs_C_significant"])
    print(f"\nLayers where H_A < H_C (H0 direction): {n_supporting}/{n_layers}")
    print(f"Layers where this is ALSO statistically significant: {n_sig_supporting}/{n_layers}")


if __name__ == "__main__":
    main()
