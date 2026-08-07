"""T1.1-T1.3: Dataset A (forward-order causal chains), B (reversed), C (permuted/set).

Contract (Sheet 5 Contract Tracking): every emitted example carries `dataset_id`
in {"A","B","C"} so downstream stages (T1.4 training tags, T1.5 activation
metadata, T1.6+ groupby keys) never lose the field.

A/B/C must be exactly vocab/token-count matched (T1.2/T1.3 exit criterion) —
enforced here by deriving B and C from A via order-only transforms, never by
independent generation.
"""
import argparse
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Example:
    dataset_id: str          # "A" | "B" | "C" -- contract field, propagate verbatim
    chain_id: int            # links A/B/C variants of the same underlying event chain
    text: str
    event_order: list        # ground-truth event indices in the order they appear in `text`


# Causal-chain templates: each is a strictly ordered list of event fragments.
# Kept domain-diverse (nature/tech/routine/social) to avoid the single-domain
# n-gram confound flagged in Risk Register R3.
CHAIN_TEMPLATES = [
    ["The seed was planted in the soil.", "A small sprout emerged.", "The sapling grew taller each week.", "The tree finally bore fruit."],
    ["Rain began to fall over the city.", "The streets grew wet and slick.", "A car lost traction on the curve.", "The car slid into the guardrail."],
    ["The engineer drafted the initial design.", "The team reviewed the draft.", "The prototype was built.", "The prototype passed final testing."],
    ["The chef marinated the ribs overnight.", "The ribs were placed on the grill.", "The ribs were basted with sauce.", "The ribs were served at the party."],
    ["The student enrolled in the course.", "The student studied the material each night.", "The student sat the final exam.", "The student received the diploma."],
    ["The company hired new engineers.", "The team built the first version.", "The product launched publicly.", "The company reached profitability."],
    ["The ice began to melt at the poles.", "Sea levels rose gradually.", "Coastal towns saw more flooding.", "Residents relocated further inland."],
    ["The battery was fully charged overnight.", "The phone was used heavily all day.", "The battery drained by evening.", "The phone was plugged in again."],
    ["The author outlined the plot.", "The author wrote the first draft.", "An editor revised the manuscript.", "The book was published."],
    ["The volcano showed early tremors.", "Pressure built beneath the surface.", "The volcano erupted violently.", "Ash covered the surrounding valley."],
    ("The colonists declared independence in 1776.", "A new government was formed.", "The nation expanded westward through the 1800s.", "The country became an industrial power by the 1900s."),
    ["The infection began as a mild fever.", "Symptoms worsened over three days.", "The patient was hospitalized.", "The patient recovered after treatment."],
    ["The band recorded their first demo.", "A local radio station played the song.", "The band signed with a label.", "The album went platinum."],
    ["The startup raised its seed round.", "The team shipped the MVP.", "Early users churned quickly.", "The startup pivoted to a new market."],
    ["The glacier calved a large iceberg.", "The iceberg drifted into shipping lanes.", "A ship altered its course to avoid it.", "The iceberg slowly melted over months."],
]


def make_examples(chain_templates=CHAIN_TEMPLATES, repeats_per_chain=1, seed=0):
    rng = random.Random(seed)
    examples = {"A": [], "B": [], "C": []}
    for chain_id, chain in enumerate(chain_templates):
        chain = list(chain)
        for _ in range(repeats_per_chain):
            # A: forward order (ground truth)
            order_a = list(range(len(chain)))
            text_a = " ".join(chain[i] for i in order_a)
            examples["A"].append(Example("A", chain_id, text_a, order_a))

            # B: exact reverse of A (content identical, order flipped)
            order_b = list(reversed(order_a))
            text_b = " ".join(chain[i] for i in order_b)
            examples["B"].append(Example("B", chain_id, text_b, order_b))

            # C: permutation with ordering signal removed (random shuffle, re-rolled
            # so it never coincides with A or its exact reverse)
            order_c = order_a[:]
            while True:
                rng.shuffle(order_c)
                if order_c != order_a and order_c != order_b:
                    break
            text_c = " ".join(chain[i] for i in order_c)
            examples["C"].append(Example("C", chain_id, text_c, order_c))
    return examples


def verify_matched(examples):
    """T1.2/T1.3 exit criterion: A/B/C must share identical vocab and token count."""
    def tokenset(exs):
        toks = []
        for e in exs:
            toks.extend(e.text.split())
        return toks

    tok_a, tok_b, tok_c = (tokenset(examples[k]) for k in ("A", "B", "C"))
    assert len(tok_a) == len(tok_b) == len(tok_c), (
        f"token count mismatch: A={len(tok_a)} B={len(tok_b)} C={len(tok_c)}"
    )
    assert sorted(tok_a) == sorted(tok_b) == sorted(tok_c), "vocab/multiset mismatch across A/B/C"
    return True


def write_jsonl(examples, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset_id, exs in examples.items():
        path = out_dir / f"dataset_{dataset_id}.jsonl"
        with path.open("w") as f:
            for e in exs:
                f.write(json.dumps(asdict(e)) + "\n")
        print(f"wrote {len(exs)} examples -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy_v1")
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()

    examples = make_examples(repeats_per_chain=args.repeats)
    verify_matched(examples)
    print("A/B/C vocab+token-count match: VERIFIED")
    write_jsonl(examples, Path(args.out))
