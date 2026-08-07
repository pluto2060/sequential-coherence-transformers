"""T3.3 Exp4 (Arrival replication): attention order-sensitivity on the Arrival
checkpoints. Arrival-domain analogue of exp4_attention_order.py -- identical
method (matched forward/reversed content pairs, mean |attn_fwd - attn_rev| per
layer, Wilcoxon A vs C), using dataset_arrival.py's physical-causation
vocabulary and pointed at checkpoints_arrival/.

This is the strongest primary-domain result (p<0.00001 all layers) -- the most
important single experiment to check for independent-domain replication.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

from dataset_arrival import CAUSAL_SUBJECTS, CAUSAL_SETTINGS, CAUSAL_STAGE_VARIANTS

SUBJECTS = CAUSAL_SUBJECTS[:5]
SETTINGS = CAUSAL_SETTINGS[:3]
CONNECTORS = ["", " Then, ", " After that, ", " Eventually, "]


def compose(subj, setting, variant_choice, order):
    parts = []
    for i, stage_idx in enumerate(order):
        clause = f"{subj} {CAUSAL_STAGE_VARIANTS[stage_idx][variant_choice]} {setting}."
        prefix = CONNECTORS[i] if i < len(CONNECTORS) else ""
        if prefix:
            clause = prefix + clause[0].lower() + clause[1:]
        parts.append(clause)
    return " ".join(parts)


def build_order_pairs(n_pairs=15, seed=0):
    rng = np.random.default_rng(seed)
    combos = list(itertools.product(SUBJECTS, SETTINGS, [0, 1]))
    rng.shuffle(combos)
    pairs = []
    for subj, setting, variant_choice in combos[:n_pairs]:
        order_fwd = [0, 1, 2, 3]
        order_rev = [3, 2, 1, 0]
        pairs.append((
            compose(subj, setting, variant_choice, order_fwd),
            compose(subj, setting, variant_choice, order_rev),
        ))
    return pairs


def get_attention_matrices(model, tokenizer, text, device="cuda"):
    ids = tokenizer.encode(text).ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=input_ids, output_attentions=True)
    return [a[0].float().cpu().numpy() for a in out.attentions]


def attention_change_score(attn_fwd, attn_rev):
    scores = []
    for layer_fwd, layer_rev in zip(attn_fwd, attn_rev):
        n = min(layer_fwd.shape[-1], layer_rev.shape[-1])
        diff = np.abs(layer_fwd[:, :n, :n] - layer_rev[:, :n, :n])
        scores.append(float(diff.mean()))
    return scores


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("/tmp/tm_tokenizer_v5.json")
    pairs = build_order_pairs(n_pairs=30)
    print(f"built {len(pairs)} matched (forward, reversed) content pairs (arrival vocab)")

    all_results = {}
    for dataset_id in ("A", "B", "C"):
        model = GPT2LMHeadModel.from_pretrained(
            f"checkpoints_arrival/dataset_{dataset_id}/final", attn_implementation="eager"
        ).to(device).to(dtype=torch.bfloat16)
        model.eval()

        per_pair_scores = []
        for fwd_text, rev_text in pairs:
            attn_fwd = get_attention_matrices(model, tokenizer, fwd_text, device=device)
            attn_rev = get_attention_matrices(model, tokenizer, rev_text, device=device)
            per_pair_scores.append(attention_change_score(attn_fwd, attn_rev))

        per_pair_scores = np.array(per_pair_scores)
        layer_mean = per_pair_scores.mean(axis=0)
        layer_std = per_pair_scores.std(axis=0)
        all_results[dataset_id] = {
            "layer_mean_change": layer_mean.tolist(),
            "layer_std_change": layer_std.tolist(),
            "n_pairs": len(pairs),
            "per_pair_raw": per_pair_scores.tolist(),
        }
        print(f"dataset_{dataset_id}: mean order-sensitivity per layer = "
              f"{[f'{x:.4f}' for x in layer_mean]}")

        del model
        torch.cuda.empty_cache()

    out = {
        "domain": "arrival (independent-domain replication)",
        "method": "mean |attn_forward - attn_reversed| per layer, averaged over heads and "
                  f"{len(pairs)} matched content pairs (same subject/setting/variant, only clause order differs)",
        "results": all_results,
    }
    with open("exp4_results_arrival.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> exp4_results_arrival.json")

    from scipy.stats import wilcoxon

    n_layers = len(all_results["A"]["layer_mean_change"])
    print(f"\n{'Layer':>6} | {'A change':>10} | {'C change':>10} | {'A-C p (Wilcoxon)':>17} | {'sig?':>5}")
    print("-" * 65)
    per_layer_sig = []
    for layer in range(n_layers):
        a = all_results["A"]["layer_mean_change"][layer]
        c = all_results["C"]["layer_mean_change"][layer]
        a_raw = np.array(all_results["A"]["per_pair_raw"])[:, layer]
        c_raw = np.array(all_results["C"]["per_pair_raw"])[:, layer]
        stat, p = wilcoxon(a_raw, c_raw)
        sig = p < 0.05
        per_layer_sig.append({"layer": layer, "A_minus_C_p": float(p), "significant": bool(sig)})
        print(f"{layer:>6} | {a:>10.4f} | {c:>10.4f} | {p:>17.5f} | {'YES' if sig else 'no':>5}")

    out["per_layer_significance_A_vs_C"] = per_layer_sig
    with open("exp4_results_arrival.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
