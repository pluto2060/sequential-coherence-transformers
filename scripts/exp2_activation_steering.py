"""T2.1/T2.2 (Exp2): Activation Steering.

Time Vector = mean(stage=3 representations) - mean(stage=0 representations),
computed per dataset per layer from the T1.5 stage_index activations
(RETARGETED from future/past framing to the same corpus-internal stage-index
used in the Exp3/Temporal-Entropy redesigns, for consistency -- this vector
is literally "late-stage minus early-stage" in the causal chain).

Two measurements:
  1. Vector norm and stability (cosine similarity across bootstrap resamples)
     per dataset/layer -- does A/B produce a more stable, larger-magnitude
     vector than C? (static representation-geometry question)
  2. Steering intervention: add alpha * time_vector to the hidden state at a
     chosen layer during generation, and measure whether generated
     continuations shift toward stage-3-like vocabulary (resolution/outcome
     words) vs stage-0-like vocabulary (opening/initiation words), using a
     simple lexical scoring rubric drawn from STAGE_VARIANTS itself (in-corpus,
     not an external proxy).
"""
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

from dataset_hybrid import STAGE_VARIANTS


def load_stage_activations(dataset_id, act_dir="activations"):
    data = np.load(Path(act_dir) / f"dataset_{dataset_id}_stage_index.npz", allow_pickle=True)
    return data["hidden_states"], data["stages"]


def compute_time_vector(h_all, stages, layer):
    h = h_all[:, layer, :]
    mu_late = h[stages == 3].mean(axis=0)
    mu_early = h[stages == 0].mean(axis=0)
    return mu_late - mu_early


def bootstrap_stability(h_all, stages, layer, n_boot=50, seed=0):
    """Cosine similarity between time-vectors computed on random half-splits --
    measures whether the vector direction is stable/reproducible or noisy.
    """
    rng = np.random.default_rng(seed)
    h = h_all[:, layer, :]
    idx_late = np.where(stages == 3)[0]
    idx_early = np.where(stages == 0)[0]

    sims = []
    for _ in range(n_boot):
        sub_late = rng.choice(idx_late, size=len(idx_late) // 2, replace=False)
        sub_early = rng.choice(idx_early, size=len(idx_early) // 2, replace=False)
        v1 = h[sub_late].mean(axis=0) - h[sub_early].mean(axis=0)

        rest_late = np.setdiff1d(idx_late, sub_late)
        rest_early = np.setdiff1d(idx_early, sub_early)
        v2 = h[rest_late].mean(axis=0) - h[rest_early].mean(axis=0)

        cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
        sims.append(cos_sim)
    return float(np.mean(sims)), float(np.std(sims))


STAGE0_LEXICON = set(" ".join(v for v in STAGE_VARIANTS[0]).lower().split())
STAGE3_LEXICON = set(" ".join(v for v in STAGE_VARIANTS[3]).lower().split())
STAGE0_LEXICON -= STAGE3_LEXICON  # keep only discriminative words
STAGE3_LEXICON -= set(" ".join(v for v in STAGE_VARIANTS[0]).lower().split())


def lexical_stage_score(text):
    """+1 per stage3-word, -1 per stage0-word, in generated continuation."""
    words = set(text.lower().split())
    return len(words & STAGE3_LEXICON) - len(words & STAGE0_LEXICON)


def generate_with_steering(model, tokenizer, prompt_ids, layer_idx, steer_vec, alpha,
                            max_new_tokens=20, device="cuda"):
    """Adds alpha * steer_vec to the residual stream at layer_idx via a forward
    hook, then greedy-generates max_new_tokens continuation tokens.
    """
    steer_tensor = torch.tensor(steer_vec, dtype=model.dtype, device=device)

    def hook(module, input, output):
        if isinstance(output, tuple):
            hidden = output[0]
            hidden = hidden + alpha * steer_tensor
            return (hidden,) + output[1:]
        return output + alpha * steer_tensor

    handle = model.transformer.h[layer_idx].register_forward_hook(hook)
    try:
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = model(input_ids=input_ids)
                next_id = out.logits[0, -1].argmax().item()
                input_ids = torch.cat([input_ids, torch.tensor([[next_id]], device=device)], dim=1)
        gen_ids = input_ids[0, len(prompt_ids):].tolist()
    finally:
        handle.remove()
    return tokenizer.decode(gen_ids)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("/tmp/tm_tokenizer_v4.json")

    # Part 1: vector stability across datasets/layers
    print("=== Part 1: Time Vector norm and stability ===")
    stability_results = {}
    for dataset_id in ("A", "B", "C"):
        h_all, stages = load_stage_activations(dataset_id)
        n_layers = h_all.shape[1]
        layer_rows = []
        for layer in range(n_layers):
            vec = compute_time_vector(h_all, stages, layer)
            norm = float(np.linalg.norm(vec))
            mean_sim, std_sim = bootstrap_stability(h_all, stages, layer)
            layer_rows.append({"layer": layer, "norm": norm, "stability_cos_sim": mean_sim,
                                "stability_std": std_sim})
        stability_results[dataset_id] = layer_rows
        print(f"dataset_{dataset_id}: " +
              " | ".join(f"L{r['layer']}:norm={r['norm']:.2f},stab={r['stability_cos_sim']:.3f}"
                         for r in layer_rows))

    print(f"\n{'Layer':>6} | {'A norm':>8} | {'A stab':>8} | {'C norm':>8} | {'C stab':>8}")
    print("-" * 55)
    for layer in range(9):
        a = stability_results["A"][layer]
        c = stability_results["C"][layer]
        print(f"{layer:>6} | {a['norm']:>8.2f} | {a['stability_cos_sim']:>8.3f} | "
              f"{c['norm']:>8.2f} | {c['stability_cos_sim']:>8.3f}")

    # Part 2: steering intervention at a mid-depth layer (layer 4, where earlier
    # experiments showed the clearest A/C separation)
    print("\n=== Part 2: Steering intervention (layer 4) ===")
    steering_layer = 4
    alphas = [0.0, 1.0, 2.0, 4.0]
    steering_results = {}

    prompt_text = "the researcher"
    prompt_ids = tokenizer.encode(prompt_text).ids

    for dataset_id in ("A", "B", "C"):
        h_all, stages = load_stage_activations(dataset_id)
        vec = compute_time_vector(h_all, stages, steering_layer)
        vec_normalized = vec / (np.linalg.norm(vec) + 1e-12)

        model = GPT2LMHeadModel.from_pretrained(
            f"checkpoints/dataset_{dataset_id}/final"
        ).to(device).to(dtype=torch.bfloat16)
        model.eval()

        alpha_scores = []
        for alpha in alphas:
            gen_text = generate_with_steering(
                model, tokenizer, prompt_ids, steering_layer, vec_normalized, alpha, device=device
            )
            score = lexical_stage_score(gen_text)
            alpha_scores.append({"alpha": alpha, "generated": gen_text, "stage_score": score})
            print(f"dataset_{dataset_id} alpha={alpha}: score={score} text={gen_text!r}")

        steering_results[dataset_id] = alpha_scores
        del model
        torch.cuda.empty_cache()

    out = {
        "stability": stability_results,
        "steering": steering_results,
        "steering_layer": steering_layer,
        "note": "Time Vector retargeted to corpus-internal stage-index (late-stage minus "
                "early-stage), consistent with the Exp3/Temporal-Entropy redesigns.",
    }
    with open("exp2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved -> exp2_results.json")

    # Falsifiability check: does steering effect (score at alpha=4 minus alpha=0)
    # differ meaningfully between A and C?
    a_effect = steering_results["A"][-1]["stage_score"] - steering_results["A"][0]["stage_score"]
    c_effect = steering_results["C"][-1]["stage_score"] - steering_results["C"][0]["stage_score"]
    print(f"\nSteering effect (alpha=4 - alpha=0): A={a_effect}, C={c_effect}")


if __name__ == "__main__":
    main()
