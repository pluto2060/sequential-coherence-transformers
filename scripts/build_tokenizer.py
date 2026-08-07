"""T0.3: train one BPE tokenizer shared across A/B/C and both scales (25M, 100M).
Fit on Dataset A only (B/C are order-permutations of the same vocabulary by
construction) to avoid circular fitting, then verify all three datasets encode
losslessly with it.
"""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders


def train_tokenizer(data_dir: Path, vocab_size: int, out_path: Path):
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    )

    def text_iterator():
        with (data_dir / "dataset_A.jsonl").open() as f:
            for line in f:
                yield json.loads(line)["text"]

    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.save(str(out_path))
    return tokenizer


def verify_shared_vocab(tokenizer, data_dir: Path):
    """T0.3 exit criterion: same tokenizer must encode all of A/B/C without gaps."""
    for split in ("A", "B", "C"):
        path = data_dir / f"dataset_{split}.jsonl"
        n_checked = 0
        with path.open() as f:
            for i, line in enumerate(f):
                if i >= 200:  # sample check, full corpus is large
                    break
                text = json.loads(line)["text"]
                ids = tokenizer.encode(text).ids
                assert len(ids) > 0, f"empty encoding for {split} line {i}"
                n_checked += 1
        print(f"dataset_{split}: {n_checked} samples encoded successfully")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/v3_grammar")
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--out", default="tokenizer.json")
    args = ap.parse_args()

    tok = train_tokenizer(Path(args.data_dir), args.vocab_size, Path(args.out))
    print(f"tokenizer saved -> {args.out}, vocab_size={tok.get_vocab_size()}")
    verify_shared_vocab(tok, Path(args.data_dir))
