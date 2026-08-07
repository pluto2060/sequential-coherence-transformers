"""T0.2b: same throughput measurement for the SCALE_CHECK config (100M-class).

NOTE: the first run of this script (2026-07-29) reported 2,439 tok/s while a
second dry-run process was still winding down on the same GPU -- clean
subprocess re-measurement gave ~25.8k tok/s (10.6x higher). check_gpu_idle()
guards against repeating that mistake.
"""
import subprocess
import sys
import time
import torch
from transformers import GPT2LMHeadModel
from model_config import SCALE_CHECK_CONFIG, SCALE_CHECK_TOKEN_BUDGET


def check_gpu_idle():
    out = subprocess.run(["ps", "aux"], capture_output=True, text=True).stdout
    competing = [
        line for line in out.splitlines()
        if "python" in line and ("dryrun_" in line or "train" in line.lower())
        and str(__import__("os").getpid()) not in line
    ]
    if competing:
        print("WARNING: possible competing GPU process detected:", file=sys.stderr)
        for line in competing:
            print(" ", line, file=sys.stderr)
        print("Throughput measurement may be contaminated -- consider waiting.", file=sys.stderr)


def main():
    check_gpu_idle()
    device = "cuda"
    model = GPT2LMHeadModel(SCALE_CHECK_CONFIG).to(device).to(dtype=torch.bfloat16)
    model.train()

    seq_len = 512
    batch_size = 16  # smaller batch, bigger model
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    vocab = SCALE_CHECK_CONFIG.vocab_size

    def step():
        input_ids = torch.randint(0, vocab, (batch_size, seq_len), device=device)
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        return out.loss.item()

    torch.cuda.reset_peak_memory_stats()
    for _ in range(8):
        step()
    torch.cuda.synchronize()

    t0 = time.time()
    n_measure = 30
    for _ in range(n_measure):
        step()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    tok_per_s = (batch_size * seq_len * n_measure) / elapsed
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    eta_days = SCALE_CHECK_TOKEN_BUDGET / tok_per_s / 3600 / 24

    print(f"batch_size={batch_size} seq_len={seq_len} bf16")
    print(f"throughput: {tok_per_s:,.0f} tok/s")
    print(f"peak VRAM: {peak_gb:.2f} GB")
    print(f"ETA per run ({SCALE_CHECK_TOKEN_BUDGET:,} tok): {eta_days:.2f}d")
    print(f"ETA for 3 sequential runs: {eta_days*3:.2f}d")


if __name__ == "__main__":
    main()
