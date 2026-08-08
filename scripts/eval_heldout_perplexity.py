"""Section 6 item 1 (paper v5): held-out perplexity / loss-normalized control.

Directly tests the Section 5.4 confound: training loss differs by condition
(C consistently highest in both domains), but training loss confounds two
explanations that cannot be told apart from training-set loss alone --
(1) C genuinely encodes representations differently ("harder to fit" IS part
of the sequential-coherence story), vs (2) C is simply intrinsically harder
to predict due to broken local n-gram statistics, independent of any
representational claim, and the training-loss gap is not evidence for either
side over the other without a held-out check.

This script computes per-token cross-entropy loss (and perplexity = exp(loss))
for each of the 6 final checkpoints (2 domains x A/B/C) against a held-out
eval set that is provably disjoint from that checkpoint's training data
(see build_heldout_eval.py -- WikiText-103 validation-split real-text
wrapping + a fresh eval-seed combinatorial draw, verified 0/136 exact-text
overlap against training JSONLs for every condition in both domains).

Reads: checkpoints/dataset_{A,B,C}/final, checkpoints_arrival/dataset_{A,B,C}/final
       data/v4_hybrid_heldout/dataset_{A,B,C}.jsonl, data/v5_arrival_heldout/dataset_{A,B,C}.jsonl
       tokenizer_v4_rebuilt.json, tokenizer_v5_rebuilt.json
Writes: heldout_perplexity_results.json

Interpretation contract (fixed BEFORE looking at results, to avoid the
exact post-hoc-hypothesis-shift failure mode the paper's own Section 5.3
already flags and discloses for the original A~B-vs-C reframe):
  - If the held-out C-vs-{A,B} gap survives at a similar magnitude to the
    training-loss gap: "harder to fit" is NOT ruled out by this control --
    the Section 5.4 confound remains open, consistent with C being
    intrinsically harder to predict regardless of representational content.
  - If the held-out gap shrinks/vanishes relative to the training gap:
    that is evidence C's higher training loss was partly memorization-
    adjacent overfitting to A/B's more learnable structure, which would
    somewhat (not fully -- single seed, single scale) support treating the
    training-loss gap as informative about representational difference
    rather than pure predictability difference.
  - Either outcome is reported; this is a diagnostic control, not a test
    designed to produce a particular conclusion.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

DOMAINS = [
    {
        "name": "primary",
        "checkpoint_dir": "checkpoints",
        "heldout_dir": "data/v4_hybrid_heldout",
        "tokenizer": "tokenizer_v4_rebuilt.json",
        "train_loss_tailmean": {"A": 2.566, "B": 2.589, "C": 2.750},  # from paper Section 5.4, for direct comparison
    },
    {
        "name": "arrival",
        "checkpoint_dir": "checkpoints_arrival",
        "heldout_dir": "data/v5_arrival_heldout",
        "tokenizer": "tokenizer_v5_rebuilt.json",
        "train_loss_tailmean": {"A": 2.512, "B": 2.563, "C": 2.727},
    },
]

SEQ_LEN = 512  # matches model_config.PRIMARY_CONFIG.n_positions / training seq_len


def compute_heldout_loss(model, tokenizer, texts, device="cuda", seq_len=SEQ_LEN):
    """Per-token cross-entropy loss over a held-out text set, teacher-forced,
    truncated to seq_len (matches training's context window -- no
    train/eval context-length mismatch confound). Returns per-example losses
    (not just the mean) so downstream stats (mean, std, per-example spread)
    match the paper's own tail-mean+/-sigma convention from Section 5.4.
    """
    model.eval()
    per_example_losses = []
    total_tokens = 0
    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text).ids[:seq_len]
            if len(ids) < 2:
                continue
            input_ids = torch.tensor([ids], device=device)
            out = model(input_ids)
            shift_logits = out.logits[:, :-1, :]
            shift_labels = input_ids[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                reduction="mean",
            )
            per_example_losses.append(loss.item())
            total_tokens += shift_labels.numel()
    return per_example_losses, total_tokens


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    results = {}
    for domain_cfg in DOMAINS:
        name = domain_cfg["name"]
        print(f"\n=== domain: {name} ===")
        tokenizer = Tokenizer.from_file(domain_cfg["tokenizer"])
        domain_results = {}

        for cond in ("A", "B", "C"):
            ckpt_path = f"{domain_cfg['checkpoint_dir']}/dataset_{cond}/final"
            heldout_path = Path(domain_cfg["heldout_dir"]) / f"dataset_{cond}.jsonl"

            model = GPT2LMHeadModel.from_pretrained(ckpt_path).to(device)
            texts = []
            with heldout_path.open() as f:
                for line in f:
                    texts.append(json.loads(line)["text"])

            losses, n_tokens = compute_heldout_loss(model, tokenizer, texts, device=device)
            mean_loss = sum(losses) / len(losses)
            var = sum((l - mean_loss) ** 2 for l in losses) / len(losses)
            std_loss = math.sqrt(var)
            perplexity = math.exp(mean_loss)

            domain_results[cond] = {
                "n_examples": len(losses),
                "n_tokens_scored": n_tokens,
                "heldout_mean_loss": mean_loss,
                "heldout_std_loss": std_loss,
                "heldout_perplexity": perplexity,
                "train_loss_tailmean_for_comparison": domain_cfg["train_loss_tailmean"][cond],
                "heldout_minus_train_gap": mean_loss - domain_cfg["train_loss_tailmean"][cond],
                "per_example_losses": losses,  # kept for a paired significance test (same chain_id order across A/B/C)
            }
            print(f"  {cond}: heldout_loss={mean_loss:.4f} +/- {std_loss:.4f}  "
                  f"(train_tailmean={domain_cfg['train_loss_tailmean'][cond]:.4f}, "
                  f"gap={mean_loss - domain_cfg['train_loss_tailmean'][cond]:+.4f})  "
                  f"perplexity={perplexity:.3f}  n={len(losses)}")

            del model
            torch.cuda.empty_cache()

        # C-vs-{A,B} gap on held-out data, mirroring Section 5.4's framing exactly
        ab_mean = (domain_results["A"]["heldout_mean_loss"] + domain_results["B"]["heldout_mean_loss"]) / 2
        c_minus_ab = domain_results["C"]["heldout_mean_loss"] - ab_mean
        train_ab_mean = (domain_cfg["train_loss_tailmean"]["A"] + domain_cfg["train_loss_tailmean"]["B"]) / 2
        train_c_minus_ab = domain_cfg["train_loss_tailmean"]["C"] - train_ab_mean

        # Paired significance test: each held-out example triples (A,B,C) share
        # the same chain_id (same subject/setting/variant draw, only order
        # differs -- see build_heldout_eval.py), so this is a matched-pairs
        # design, same convention as the paper's own Exp4 (Wilcoxon signed-rank
        # on matched pairs, not an unpaired test on pooled scores).
        from scipy import stats
        a_losses = domain_results["A"]["per_example_losses"]
        b_losses = domain_results["B"]["per_example_losses"]
        c_losses = domain_results["C"]["per_example_losses"]
        n = min(len(a_losses), len(b_losses), len(c_losses))
        ab_per_example = [(a_losses[i] + b_losses[i]) / 2 for i in range(n)]
        c_trunc = c_losses[:n]
        diffs = [c_trunc[i] - ab_per_example[i] for i in range(n)]
        n_c_higher = sum(1 for d in diffs if d > 0)
        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(c_trunc, ab_per_example)
        except ValueError as e:
            wilcoxon_stat, wilcoxon_p = None, None
            print(f"  (wilcoxon failed: {e})")

        domain_results["_summary"] = {
            "heldout_C_minus_AB_mean_gap": c_minus_ab,
            "train_C_minus_AB_mean_gap": train_c_minus_ab,
            "gap_ratio_heldout_over_train": c_minus_ab / train_c_minus_ab if train_c_minus_ab != 0 else None,
            "n_matched_pairs": n,
            "n_pairs_C_higher_than_AB": n_c_higher,
            "n_pairs_C_higher_fraction": n_c_higher / n,
            "wilcoxon_statistic": wilcoxon_stat,
            "wilcoxon_p_value": wilcoxon_p,
        }
        print(f"  SUMMARY: held-out C-vs-AB gap = {c_minus_ab:+.4f}  "
              f"(training-set gap was {train_c_minus_ab:+.4f}, ratio={c_minus_ab/train_c_minus_ab:.2f}x)")
        print(f"  C higher than AB-mean in {n_c_higher}/{n} matched pairs "
              f"({100*n_c_higher/n:.1f}%), Wilcoxon p={wilcoxon_p:.3g}" if wilcoxon_p is not None else "")

        results[name] = domain_results

    out_path = Path("heldout_perplexity_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
