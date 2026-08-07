"""T3.1/T3.2 (Exp5): Arrival Dataset -- independent-domain replication corpus.

Distinct from the training grammar (dataset_hybrid.py's abstract "effort
stages": apprentice/veteran/committee + took-first-step/settled-into-result)
by design: this uses concrete PHYSICAL causal chains (rain -> wet road ->
car skids), disjoint vocabulary, disjoint subject/setting pools. If the
A~B-vs-C pattern found on the training-domain corpus (Exp1/3/4/Entropy/2)
replicates here, that is evidence the finding is a general property of how
this architecture encodes causal/sequential structure -- not an artifact of
the specific training grammar's lexical quirks.

Same A(forward)/B(reversed)/C(permuted) structure and hybrid real-text
wrapping (WikiText-103) as dataset_hybrid.py, for methodological parity.
"""
import argparse
import itertools
import json
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path

from dataset_hybrid import load_real_text_pool


@dataclass
class Example:
    dataset_id: str
    chain_id: int
    text: str
    event_order: list
    real_text_span_ids: list = field(default_factory=list)


# Physical causal chains: (trigger, intermediate, consequence, resolution) --
# 4 stages of everyday physical causation, disjoint from the abstract
# "effort/project" vocabulary used in the training-domain grammar.
CAUSAL_SUBJECTS = [
    "the storm", "the fire", "the flood", "the earthquake", "the frost",
    "the drought", "the landslide", "the heatwave", "the blizzard", "the wildfire",
    "the hurricane", "the avalanche", "the tornado", "the mudslide", "the drought spell",
    "the cold snap", "the monsoon", "the tremor", "the gale", "the downpour",
    "the tidal surge", "the dust storm", "the hailstorm", "the sinkhole", "the thaw",
    "the tremor swarm", "the erosion", "the sandstorm", "the squall", "the cyclone",
]

CAUSAL_SETTINGS = [
    "across the valley", "near the coastline", "throughout the region",
    "along the mountain pass", "over the farmland", "across the plateau",
    "near the river delta", "throughout the highlands", "along the shoreline",
    "over the grasslands",
]

# 4 physical-causation stages, disjoint vocabulary from STAGE_VARIANTS
CAUSAL_STAGE_VARIANTS = [
    [  # stage 0: trigger
        "began building pressure without warning",
        "started as a small, barely noticeable disturbance",
        "first appeared on the horizon",
        "triggered the initial chain of events",
    ],
    [  # stage 1: intermediate spread
        "spread rapidly through the surrounding area",
        "intensified as conditions worsened",
        "grew until it could no longer be contained",
        "moved steadily toward populated areas",
    ],
    [  # stage 2: peak impact
        "reached its most destructive point",
        "caused widespread damage at its peak",
        "overwhelmed the local defenses",
        "forced immediate evacuation of the area",
    ],
    [  # stage 3: aftermath
        "gradually subsided, leaving visible damage behind",
        "was brought under control after significant effort",
        "left the landscape permanently altered",
        "finally passed, allowing recovery to begin",
    ],
]

CONNECTORS_FORWARD = ["", " Then, ", " After that, ", " Eventually, "]


def _clause(subject, variant_idxs, stage_idx, setting):
    variant = CAUSAL_STAGE_VARIANTS[stage_idx][variant_idxs[stage_idx]]
    return f"{subject} {variant} {setting}."


def _compose_forward(subject, variant_idxs, setting, order):
    parts = []
    for i, stage_idx in enumerate(order):
        clause = _clause(subject, variant_idxs, stage_idx, setting)
        prefix = CONNECTORS_FORWARD[i] if i < len(CONNECTORS_FORWARD) else ""
        if prefix:
            clause = prefix + clause[0].lower() + clause[1:]
        parts.append(clause)
    return " ".join(parts)


def _compose_permuted(subject, variant_idxs, setting, order):
    return " ".join(_clause(subject, variant_idxs, stage_idx, setting) for stage_idx in order)


def combo_capacity():
    n_variant_combos = 1
    for v in CAUSAL_STAGE_VARIANTS:
        n_variant_combos *= len(v)
    return len(CAUSAL_SUBJECTS) * len(CAUSAL_SETTINGS) * n_variant_combos


def iter_chain_combos(seed=0, limit=None):
    rng = random.Random(seed)
    base_combos = list(itertools.product(CAUSAL_SUBJECTS, CAUSAL_SETTINGS))
    rng.shuffle(base_combos)
    chain_id = 0
    for subject, setting in base_combos:
        variant_orderings = list(itertools.product(*[range(len(v)) for v in CAUSAL_STAGE_VARIANTS]))
        rng.shuffle(variant_orderings)
        for variant_idxs in variant_orderings:
            if limit is not None and chain_id >= limit:
                return
            yield chain_id, subject, setting, list(variant_idxs)
            chain_id += 1


def make_examples_streaming(real_text_pool, seed=0, limit=None, real_spans_per_example=2):
    order_rng = random.Random(seed + 1)
    pool_n = len(real_text_pool)

    for chain_id, subject, setting, variant_idxs in iter_chain_combos(seed=seed, limit=limit):
        real_idx_a = (chain_id * real_spans_per_example) % pool_n
        real_idx_b = (chain_id * real_spans_per_example + 1) % pool_n
        span_a = real_text_pool[real_idx_a]
        span_b = real_text_pool[real_idx_b]
        span_ids = [real_idx_a, real_idx_b]

        order_forward = [0, 1, 2, 3]
        skeleton_a = _compose_forward(subject, variant_idxs, setting, order_forward)
        text_a = f"{span_a} {skeleton_a} {span_b}"

        order_b = list(reversed(order_forward))
        skeleton_b = _compose_forward(subject, variant_idxs, setting, order_b)
        text_b = f"{span_a} {skeleton_b} {span_b}"

        order_c = order_forward[:]
        while True:
            order_rng.shuffle(order_c)
            if order_c != order_forward and order_c != order_b:
                break
        skeleton_c = _compose_permuted(subject, variant_idxs, setting, order_c)
        text_c = f"{span_a} {skeleton_c} {span_b}"

        yield Example("A", chain_id, text_a, order_forward, span_ids)
        yield Example("B", chain_id, text_b, order_b, span_ids)
        yield Example("C", chain_id, text_c, order_c, span_ids)


def write_split_jsonl(out_dir: Path, real_text_pool, seed=0, limit=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {k: (out_dir / f"dataset_{k}.jsonl").open("w") for k in ("A", "B", "C")}
    counts = {"A": 0, "B": 0, "C": 0}
    tok_counts = {"A": 0, "B": 0, "C": 0}
    for ex in make_examples_streaming(real_text_pool, seed=seed, limit=limit):
        files[ex.dataset_id].write(json.dumps(asdict(ex)) + "\n")
        counts[ex.dataset_id] += 1
        tok_counts[ex.dataset_id] += len(ex.text.split())
    for f in files.values():
        f.close()
    return counts, tok_counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v5_arrival")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)  # different seed from v4 -> different real-text sampling
    ap.add_argument("--pool_size", type=int, default=200_000)
    args = ap.parse_args()

    cap = combo_capacity()
    print(f"combinatorial skeleton capacity: {cap:,} unique chains")
    limit = args.limit or cap

    print("loading real-text pool from WikiText-103 (streaming)...")
    pool = load_real_text_pool(pool_size=args.pool_size, seed=args.seed)
    print(f"real-text pool size: {len(pool):,} spans")

    counts, tok_counts = write_split_jsonl(Path(args.out), pool, seed=args.seed, limit=limit)
    for k in ("A", "B", "C"):
        print(f"dataset_{k}: {counts[k]:,} examples, {tok_counts[k]:,} tokens (whitespace-split)")
    assert tok_counts["A"] == tok_counts["B"], "A/B token count must match exactly (skeleton-only manipulation)"
    print(f"A vs B: exact match ({tok_counts['A']:,} tokens)")

    import os
    os._exit(0)
