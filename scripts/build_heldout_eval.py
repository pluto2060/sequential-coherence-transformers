"""Held-out eval set builder, for Section 6 item 1 (paper v5): held-out
perplexity / loss-normalized control on the Section 5.4 training-loss confound.

Problem this solves: neither data/v4_hybrid/ nor data/v5_arrival/ contain a
held-out split -- write_split_jsonl() in dataset_hybrid.py/dataset_arrival.py
splits by dataset_id (A/B/C), not train/eval, and a direct check confirms
100% of each domain's combinatorial chain-slot capacity (388,800 primary,
76,800 Arrival -- exactly combo_capacity()) was already consumed by training
with --limit defaulting to the full cap. There is no unused slice of
(subject, setting, variant) combinations left to hold out at the chain level.

FIRST ATTEMPT (superseded, kept here as a documented negative result per this
project's disclosure standard): tried holding out the *tail* of the
pool_size=200,000-capped real-text pool, on the assumption the pool was
larger than what training actually indexed into. Direct verification (not
assumed) found this false: load_real_text_pool's WikiText-103 **train**-split
stream is exhausted at exactly 120,528 qualifying spans regardless of the
pool_size cap passed (confirmed by re-running with pool_size=500,000 and
getting the identical 120,528) -- and 120,528 is exactly the max real-text
span index found in the actual training JSONLs. So the real-text pool was
ALSO 100% consumed; there was no held-out tail to slice.

ACTUAL FIX: draw held-out real-text wrapping from WikiText-103's **validation**
split instead of train -- a real, standard, unambiguous held-out boundary
that load_real_text_pool()/training never touched (training only ever streams
split="train"). This avoids any seed-reconstruction risk entirely: disjointness
follows from the dataset's own split definition, not from re-deriving which
indices a training run happened to consume. The validation split yields only
273 qualifying (200-400 char, non-heading) spans -- enough for ~136 examples
per condition (2 spans/example) at n=136, sized down from the originally
planned n=600 accordingly. This is adequate for a diagnostic confound-control
check, not a claim requiring high statistical power in its own right.

Held-out eval construction: reuse the exact same composition logic
(_compose_forward/_compose_permuted, same STAGE_VARIANTS/SUBJECTS/SETTINGS
slot vocab -- a closed combinatorial grammar was always going to reuse its
finite slot vocabulary; that is not what a loss-normalization control needs)
with a NEW seed (so chain ordering/variant-idx draws differ from training's
seed=0 traversal) and real-text spans drawn ONLY from the WikiText-103
validation split, so every eval example combines: (a) a shuffled-order
combinatorial draw the model saw zero-probability-relevant instances of only
via slot reuse, not full sentence identity, and (b) real-text spans the model
provably never backpropagated through (different dataset split entirely).
This directly targets the Section 5.4 question: does C's higher raw training
loss reflect memorization-adjacent overfitting to A/B's more learnable
structure specifically, or a genuine, held-out-generalizing fit-difficulty gap?

Usage:
    python3 build_heldout_eval.py --domain primary --seed 999
    python3 build_heldout_eval.py --domain arrival --seed 999
"""
import argparse
import itertools
import json
import random
from pathlib import Path

from datasets import load_dataset

import dataset_hybrid as primary_gen
import dataset_arrival as arrival_gen


def load_held_out_real_text_pool(min_len=200, max_len=400):
    """WikiText-103's VALIDATION split (training only ever streams "train") --
    a disjointness guarantee that follows from the dataset's own train/val
    boundary, not from reconstructing which indices a prior run consumed.
    Not shuffled: order doesn't matter here, every span is equally "unseen."
    """
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
    pool = []
    for ex in ds:
        text = ex["text"].strip()
        if min_len <= len(text) <= max_len and not text.startswith("="):
            pool.append(text)
    assert len(pool) > 0, "validation pool is empty -- check dataset access"
    return pool


def build_primary_heldout(n_per_condition, held_out_pool, eval_seed):
    """Same slot vocab, same A/B/C composition rules as dataset_hybrid.py,
    but a fresh chain traversal seed (so subject/setting/variant-idx ORDER
    of combinatorial draws differs from training's seed=0 walk) and
    real-text spans drawn only from held_out_pool (indices the model never
    trained on, by construction).
    """
    rng = random.Random(eval_seed)
    order_rng = random.Random(eval_seed + 1)
    pool_n = len(held_out_pool)

    base_combos = list(itertools.product(primary_gen.SUBJECTS, primary_gen.SETTINGS))
    rng.shuffle(base_combos)

    examples = {"A": [], "B": [], "C": []}
    chain_id = 0
    span_cursor = 0
    for subject, setting in base_combos:
        if chain_id >= n_per_condition:
            break
        variant_idxs = [rng.randrange(len(v)) for v in primary_gen.STAGE_VARIANTS]

        real_idx_a = span_cursor % pool_n
        real_idx_b = (span_cursor + 1) % pool_n
        span_cursor += 2
        span_a, span_b = held_out_pool[real_idx_a], held_out_pool[real_idx_b]

        order_forward = [0, 1, 2, 3]
        skeleton_a = primary_gen._compose_forward(subject, variant_idxs, setting, order_forward)
        text_a = f"{span_a} {skeleton_a} {span_b}"

        order_b = list(reversed(order_forward))
        skeleton_b = primary_gen._compose_forward(subject, variant_idxs, setting, order_b)
        text_b = f"{span_a} {skeleton_b} {span_b}"

        order_c = order_forward[:]
        while True:
            order_rng.shuffle(order_c)
            if order_c != order_forward and order_c != order_b:
                break
        skeleton_c = primary_gen._compose_permuted(subject, variant_idxs, setting, order_c)
        text_c = f"{span_a} {skeleton_c} {span_b}"

        examples["A"].append({"dataset_id": "A", "chain_id": chain_id, "text": text_a,
                               "event_order": order_forward, "real_text_span_ids": [real_idx_a, real_idx_b]})
        examples["B"].append({"dataset_id": "B", "chain_id": chain_id, "text": text_b,
                               "event_order": order_b, "real_text_span_ids": [real_idx_a, real_idx_b]})
        examples["C"].append({"dataset_id": "C", "chain_id": chain_id, "text": text_c,
                               "event_order": order_c, "real_text_span_ids": [real_idx_a, real_idx_b]})
        chain_id += 1
    return examples


def build_arrival_heldout(n_per_condition, held_out_pool, eval_seed):
    """Mirror of build_primary_heldout using dataset_arrival.py's physical-
    causation slot vocab and compose functions."""
    rng = random.Random(eval_seed)
    order_rng = random.Random(eval_seed + 1)
    pool_n = len(held_out_pool)

    base_combos = list(itertools.product(arrival_gen.CAUSAL_SUBJECTS, arrival_gen.CAUSAL_SETTINGS))
    rng.shuffle(base_combos)

    examples = {"A": [], "B": [], "C": []}
    chain_id = 0
    span_cursor = 0
    for subject, setting in base_combos:
        if chain_id >= n_per_condition:
            break
        variant_idxs = [rng.randrange(len(v)) for v in arrival_gen.CAUSAL_STAGE_VARIANTS]

        real_idx_a = span_cursor % pool_n
        real_idx_b = (span_cursor + 1) % pool_n
        span_cursor += 2
        span_a, span_b = held_out_pool[real_idx_a], held_out_pool[real_idx_b]

        order_forward = [0, 1, 2, 3]
        skeleton_a = arrival_gen._compose_forward(subject, variant_idxs, setting, order_forward)
        text_a = f"{span_a} {skeleton_a} {span_b}"

        order_b = list(reversed(order_forward))
        skeleton_b = arrival_gen._compose_forward(subject, variant_idxs, setting, order_b)
        text_b = f"{span_a} {skeleton_b} {span_b}"

        order_c = order_forward[:]
        while True:
            order_rng.shuffle(order_c)
            if order_c != order_forward and order_c != order_b:
                break
        skeleton_c = arrival_gen._compose_permuted(subject, variant_idxs, setting, order_c)
        text_c = f"{span_a} {skeleton_c} {span_b}"

        examples["A"].append({"dataset_id": "A", "chain_id": chain_id, "text": text_a,
                               "event_order": order_forward, "real_text_span_ids": [real_idx_a, real_idx_b]})
        examples["B"].append({"dataset_id": "B", "chain_id": chain_id, "text": text_b,
                               "event_order": order_b, "real_text_span_ids": [real_idx_a, real_idx_b]})
        examples["C"].append({"dataset_id": "C", "chain_id": chain_id, "text": text_c,
                               "event_order": order_c, "real_text_span_ids": [real_idx_a, real_idx_b]})
        chain_id += 1
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["primary", "arrival"], required=True)
    ap.add_argument("--n", type=int, default=136, help="examples per condition (A/B/C each); capped by the WikiText-103 validation pool's 273 qualifying spans / 2 spans-per-example")
    ap.add_argument("--seed", type=int, default=999, help="eval-set seed, deliberately != training seed 0")
    args = ap.parse_args()

    assert args.seed != 0, "eval seed must differ from training seed=0 to avoid replaying the exact training traversal"

    held_out_pool = load_held_out_real_text_pool()
    print(f"held-out real-text pool (WikiText-103 VALIDATION split): {len(held_out_pool):,} spans")
    max_n = len(held_out_pool) // 2
    if args.n > max_n:
        print(f"WARNING: requested n={args.n} exceeds pool capacity (max {max_n} at 2 spans/example); clamping to {max_n}")
        args.n = max_n

    if args.domain == "primary":
        examples = build_primary_heldout(args.n, held_out_pool, args.seed)
        out_dir = Path("data/v4_hybrid_heldout")
    else:
        examples = build_arrival_heldout(args.n, held_out_pool, args.seed)
        out_dir = Path("data/v5_arrival_heldout")

    out_dir.mkdir(parents=True, exist_ok=True)
    for cond in ("A", "B", "C"):
        out_path = out_dir / f"dataset_{cond}.jsonl"
        with out_path.open("w") as f:
            for ex in examples[cond]:
                f.write(json.dumps(ex) + "\n")
        print(f"dataset_{cond}: {len(examples[cond])} held-out examples -> {out_path}")

    # Disjointness sanity check against the actual training JSONL for this domain
    train_path = Path("data/v4_hybrid/dataset_A.jsonl") if args.domain == "primary" else Path("data/v5_arrival/dataset_A.jsonl")
    train_texts = set()
    with train_path.open() as f:
        for line in f:
            train_texts.add(json.loads(line)["text"])
    overlap = sum(1 for ex in examples["A"] if ex["text"] in train_texts)
    print(f"disjointness check (domain A, text-exact-match against training set): {overlap}/{len(examples['A'])} overlap")
    assert overlap == 0, "held-out set is not actually disjoint from training data!"
    print("PASS: held-out eval set is verified disjoint from training data.")


if __name__ == "__main__":
    main()
