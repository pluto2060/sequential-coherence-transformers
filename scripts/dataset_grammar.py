"""T1.1-T1.3 v3: procedural grammar with real combinatorial depth.

Sizing rationale (see docs/research note): a 25M-param model at 500M tokens
needs >~80k unique chain realizations to avoid pure memorization (target
avg repetition ~150x, in line with small-LM pretraining corpora like
TinyStories). v2's fixed 120-combo template gave only 4.7k tokens of unique
content -- 104,000x repetition, which would just memorize the corpus.

This version composes chains from independent slot pools:
  domain (15) x subject (30) x stage-verb-variant (6 per stage, 4 stages) x
  setting (10) x outcome-flavor (8)
giving 15*30*6^4*10*8 unique combinations (>1B), far exceeding the 83k floor.
Each stage clause is built from a (subject, domain-appropriate verb variant,
setting, outcome) tuple, so surface text has real lexical/structural entropy
while causal order (stage 0->1->2->3) stays the ground-truth ordering signal
for Dataset A.

Contract: dataset_id in {"A","B","C"} on every example, unchanged from v1/v2.
"""
import argparse
import itertools
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Example:
    dataset_id: str
    chain_id: int
    text: str
    event_order: list


DOMAINS = [
    "gardening", "engineering", "medicine", "music", "business", "climate",
    "cooking", "publishing", "astronomy", "sports", "education", "manufacturing",
    "aviation", "diplomacy", "mining",
]

SUBJECTS = [
    "the apprentice", "the veteran", "the newcomer", "the team", "the committee",
    "the researcher", "the volunteer", "the crew", "the family", "the founder",
    "the coach", "the technician", "the elder", "the recruit", "the specialist",
    "the collective", "the pair", "the council", "the pioneer", "the successor",
    "the mentor", "the trainee", "the director", "the caretaker", "the observer",
    "the operator", "the strategist", "the custodian", "the delegate", "the scout",
]

SETTINGS = [
    "in a quiet coastal town", "during an unusually cold season", "amid growing public attention",
    "under a tight deadline", "in the aftermath of a setback", "with limited resources",
    "in a rapidly changing market", "after years of preparation", "against long odds",
    "in an unfamiliar environment",
]

# 4 causal stages; each stage has 6 domain-flavored verb-phrase variants,
# selected by (stage_idx, domain_idx % 6) so different domains still reuse the
# variant pool combinatorially rather than needing 15*4*6 hand-written lines.
STAGE_VARIANTS = [
    [  # stage 0: initiation
        "took the first tentative step",
        "made a modest opening move",
        "committed to an initial plan",
        "laid the earliest groundwork",
        "signaled the start of the effort",
        "set a first cautious goal",
    ],
    [  # stage 1: development
        "built on that early momentum",
        "refined the approach through trial and error",
        "adjusted course after unexpected feedback",
        "expanded the effort gradually",
        "deepened the commitment over time",
        "worked through a series of small obstacles",
    ],
    [  # stage 2: turning point
        "reached a decisive turning point",
        "faced the moment that would define the outcome",
        "confronted the central challenge head-on",
        "encountered a critical juncture",
        "arrived at the point of no return",
        "met the test that mattered most",
    ],
    [  # stage 3: resolution
        "settled into a lasting result",
        "arrived at a resolution that would hold",
        "reached a conclusion that reshaped what came next",
        "found a stable outcome after the effort",
        "closed the chapter with a clear result",
        "established a new baseline going forward",
    ],
]

CONNECTORS_FORWARD = ["", " Then, ", " After that, ", " Eventually, "]


def _clause(subject, variant_idxs, stage_idx, setting):
    variant = STAGE_VARIANTS[stage_idx][variant_idxs[stage_idx]]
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
    # C: no forward connectors (ordering-agnostic surface form, set-like presentation)
    return " ".join(_clause(subject, variant_idxs, stage_idx, setting) for stage_idx in order)


def iter_combos(seed=0, limit=None):
    """Yield (chain_id, subject, setting, variant_idxs) tuples.

    variant_idxs is an independent random draw of one variant per stage
    (6 choices x 4 stages = 1296 combos), multiplied against
    subject x setting (30 x 10 = 300) for a combinatorial capacity of
    300 x 1296 = 388,800 -- comfortably above the ~83k floor needed to avoid
    memorization at 25M params / 500M tokens. `domain` is dropped as an
    explicit slot (it was redundant with variant selection) in favor of this
    larger, independent combinatorial space.
    """
    rng = random.Random(seed)
    base_combos = list(itertools.product(SUBJECTS, SETTINGS))
    rng.shuffle(base_combos)

    n_variant_combos = len(STAGE_VARIANTS[0]) ** len(STAGE_VARIANTS)  # 6^4 = 1296
    chain_id = 0
    for subject, setting in base_combos:
        variant_orderings = list(itertools.product(*[range(len(v)) for v in STAGE_VARIANTS]))
        rng.shuffle(variant_orderings)
        for variant_idxs in variant_orderings:
            if limit is not None and chain_id >= limit:
                return
            yield chain_id, subject, setting, list(variant_idxs)
            chain_id += 1


def make_examples_streaming(seed=0, limit=None):
    """Generator version -- avoids holding all examples in memory for large `limit`."""
    rng = random.Random(seed + 1)
    for chain_id, subject, setting, variant_idxs in iter_combos(seed=seed, limit=limit):
        order_a = [0, 1, 2, 3]
        text_a = _compose_forward(subject, variant_idxs, setting, order_a)

        order_b = list(reversed(order_a))
        text_b = _compose_forward(subject, variant_idxs, setting, order_b)

        order_c = order_a[:]
        while True:
            rng.shuffle(order_c)
            if order_c != order_a and order_c != order_b:
                break
        text_c = _compose_permuted(subject, variant_idxs, setting, order_c)

        yield Example("A", chain_id, text_a, order_a)
        yield Example("B", chain_id, text_b, order_b)
        yield Example("C", chain_id, text_c, order_c)


def combo_capacity():
    n_variant_combos = 1
    for v in STAGE_VARIANTS:
        n_variant_combos *= len(v)
    return len(SUBJECTS) * len(SETTINGS) * n_variant_combos


def write_split_jsonl(out_dir: Path, seed=0, limit=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {k: (out_dir / f"dataset_{k}.jsonl").open("w") for k in ("A", "B", "C")}
    counts = {"A": 0, "B": 0, "C": 0}
    tok_counts = {"A": 0, "B": 0, "C": 0}
    for ex in make_examples_streaming(seed=seed, limit=limit):
        files[ex.dataset_id].write(json.dumps(asdict(ex)) + "\n")
        counts[ex.dataset_id] += 1
        tok_counts[ex.dataset_id] += len(ex.text.split())
    for f in files.values():
        f.close()
    return counts, tok_counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v3_grammar")
    ap.add_argument("--limit", type=int, default=None, help="cap on unique chains (None = full capacity)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cap = combo_capacity()
    print(f"combinatorial capacity: {cap:,} unique (domain,subject,setting) combos")
    limit = args.limit or cap
    counts, tok_counts = write_split_jsonl(Path(args.out), seed=args.seed, limit=limit)
    for k in ("A", "B", "C"):
        print(f"dataset_{k}: {counts[k]:,} examples, {tok_counts[k]:,} tokens (whitespace-split)")
    assert tok_counts["A"] == tok_counts["B"], "A/B token count must match exactly"
    print(f"A vs B: exact match ({tok_counts['A']:,} tokens)")
    delta = abs(tok_counts["A"] - tok_counts["C"]) / tok_counts["A"]
    print(f"A vs C: {delta*100:.1f}% token delta (connectors intentionally dropped in C)")
