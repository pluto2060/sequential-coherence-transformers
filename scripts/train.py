"""T1.4: from-scratch pretrain on Dataset A/B/C.

Contract: dataset_id (A/B/C) is baked into --dataset_id and propagated into
every checkpoint dir name + the run manifest, so T1.5 (activation extraction)
and everything downstream can key on it without ambiguity.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).parent))
from model_config import PRIMARY_CONFIG, PRIMARY_TOKEN_BUDGET


def check_gpu_idle():
    import os
    out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
    competing = [
        line for line in out.splitlines()
        if "python" in line and ("dryrun_" in line or "train.py" in line)
        and str(os.getpid()) not in line
    ]
    if competing:
        print("WARNING: possible competing GPU process:", file=sys.stderr)
        for line in competing:
            print(" ", line, file=sys.stderr)


class JsonlTokenStream:
    """Loads one dataset_id split as a list of per-example token sequences
    (not pre-concatenated), so each training epoch can reshuffle example
    order and re-pack into seq_len chunks independently. A fixed
    concatenate-once + linear-stride scheme (the v1 approach) produces
    byte-identical seq_len windows on every pass through the corpus --
    confirmed empirically: loss collapsed to 0.15 within 1.7 epochs on
    Dataset A, i.e. the model was memorizing a fixed loop, not learning
    from varied contexts. Shuffling example order (and re-concatenating)
    each epoch fixes this while preserving intra-example causal order.
    """
    def __init__(self, jsonl_path: Path, tokenizer: Tokenizer, seq_len: int, batch_encode_size: int = 5000):
        self.seq_len = seq_len
        self.eos_id = tokenizer.token_to_id("[EOS]")
        texts = []
        with jsonl_path.open() as f:
            for line in f:
                texts.append(json.loads(line)["text"])
        self.examples = []  # list[list[int]], one token-id list per example
        for i in range(0, len(texts), batch_encode_size):
            batch = texts[i:i + batch_encode_size]
            encoded = tokenizer.encode_batch(batch)
            self.examples.extend(e.ids for e in encoded)
        self.n_unique_tokens = sum(len(e) for e in self.examples) + len(self.examples)  # + EOS per example

    def _packed_epoch(self, rng: random.Random):
        order = list(range(len(self.examples)))
        rng.shuffle(order)
        ids = []
        for idx in order:
            ids.extend(self.examples[idx])
            ids.append(self.eos_id)
        return ids

    def batch_iterator(self, batch_size: int, device: str, seed: int = 0):
        """Infinite generator of (batch_size, seq_len) token id tensors.
        Each epoch reshuffles example order before re-packing into a flat
        token stream, so repeated passes through the corpus see different
        seq_len windows (different document boundaries/offsets) instead of
        an identical fixed loop.
        """
        rng = random.Random(seed)
        epoch = 0
        ids = self._packed_epoch(rng)
        n = len(ids)
        pos = 0
        while True:
            batch = []
            for _ in range(batch_size):
                if pos + self.seq_len + 1 > n:
                    epoch += 1
                    ids = self._packed_epoch(rng)
                    n = len(ids)
                    pos = 0
                chunk = ids[pos: pos + self.seq_len]
                batch.append(chunk)
                pos += self.seq_len
            yield torch.tensor(batch, dtype=torch.long, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_id", required=True, choices=["A", "B", "C"])
    ap.add_argument("--data_dir", default="data/v3_grammar")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--token_budget", type=int, default=PRIMARY_TOKEN_BUDGET)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--ckpt_every_tokens", type=int, default=100_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume_from", default=None, help="checkpoint dir to resume model weights from (optimizer state is reinitialized)")
    ap.add_argument("--resume_tokens", type=int, default=0, help="tokens already consumed by the checkpoint being resumed from")
    args = ap.parse_args()

    check_gpu_idle()

    device = "cuda"
    tokenizer = Tokenizer.from_file(args.tokenizer)
    jsonl_path = Path(args.data_dir) / f"dataset_{args.dataset_id}.jsonl"
    stream = JsonlTokenStream(jsonl_path, tokenizer, args.seq_len)
    print(f"dataset_id={args.dataset_id} unique_corpus_tokens={stream.n_unique_tokens:,} "
          f"repetition_needed={args.token_budget / stream.n_unique_tokens:.1f}x")

    if args.resume_from:
        model = GPT2LMHeadModel.from_pretrained(args.resume_from).to(device).to(dtype=torch.bfloat16)
        print(f"resumed model weights from {args.resume_from} (resume_tokens={args.resume_tokens:,})")
    else:
        model = GPT2LMHeadModel(PRIMARY_CONFIG).to(device).to(dtype=torch.bfloat16)
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out_dir = Path(args.out_dir) / f"dataset_{args.dataset_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokens_per_step = args.batch_size * args.seq_len
    total_steps = args.token_budget // tokens_per_step
    ckpt_every_steps = max(1, args.ckpt_every_tokens // tokens_per_step)

    batches = stream.batch_iterator(args.batch_size, device, seed=args.seed)

    manifest = {
        "dataset_id": args.dataset_id,
        "token_budget": args.token_budget,
        "total_steps": total_steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "vocab_size": tokenizer.get_vocab_size(),
        "chinchilla_ratio_nonembed": args.token_budget / sum(
            p.numel() for n, p in model.named_parameters() if "wte" not in n and "wpe" not in n
        ),
    }
    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    print("manifest:", json.dumps(manifest, indent=2))

    t_start = time.time()
    t_window = t_start
    tokens_seen = args.resume_tokens
    resume_steps = args.resume_tokens // tokens_per_step
    for step in range(resume_steps, total_steps):
        input_ids = next(batches)
        out = model(input_ids=input_ids, labels=input_ids)
        loss = out.loss
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        tokens_seen += tokens_per_step

        if step % args.log_every == 0:
            now = time.time()
            window_elapsed = now - t_window
            window_tokens = args.log_every * tokens_per_step if step > resume_steps else tokens_per_step
            tok_s = window_tokens / max(window_elapsed, 1e-6)  # rolling-window rate, not cumulative-since-start
            t_window = now
            eta_h = (args.token_budget - tokens_seen) / max(tok_s, 1) / 3600
            print(f"step={step}/{total_steps} tokens={tokens_seen:,} loss={loss.item():.4f} "
                  f"tok/s={tok_s:,.0f} eta_h={eta_h:.2f}")

        if step > 0 and step % ckpt_every_steps == 0:
            ckpt_path = out_dir / f"step_{step}"
            model.save_pretrained(ckpt_path)
            print(f"checkpoint saved -> {ckpt_path} (tokens_seen={tokens_seen:,})")

    final_path = out_dir / "final"
    model.save_pretrained(final_path)
    print(f"training complete. final checkpoint -> {final_path}")
    print(f"total wall time this invocation: {(time.time()-t_start)/3600:.2f}h")


if __name__ == "__main__":
    main()
