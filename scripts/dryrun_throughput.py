"""T0.2a: measure real 3070Ti throughput for PRIMARY config, no OOM, 1000 steps.
Uses random token ids (no real dataset yet) purely to measure tok/s for ETA planning.
"""
import time
import torch
from transformers import GPT2LMHeadModel
from model_config import PRIMARY_CONFIG, PRIMARY_TOKEN_BUDGET

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "T0.2a requires the 3070Ti"

    model = GPT2LMHeadModel(PRIMARY_CONFIG).to(device)
    model.train()
    model = model.to(dtype=torch.bfloat16)

    seq_len = 512
    batch_size = 32
    grad_accum = 1

    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

    vocab = PRIMARY_CONFIG.vocab_size
    n_warmup = 10
    n_measure = 50

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    def step():
        input_ids = torch.randint(0, vocab, (batch_size, seq_len), device=device)
        out = model(input_ids=input_ids, labels=input_ids)
        loss = out.loss
        loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        return loss.item()

    for _ in range(n_warmup):
        step()
    torch.cuda.synchronize()

    t0 = time.time()
    last_loss = None
    for _ in range(n_measure):
        last_loss = step()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    tokens_per_step = batch_size * seq_len
    total_tokens = tokens_per_step * n_measure
    tok_per_s = total_tokens / elapsed
    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9

    eta_hours = PRIMARY_TOKEN_BUDGET / tok_per_s / 3600
    eta_days = eta_hours / 24

    print(f"batch_size={batch_size} seq_len={seq_len} bf16")
    print(f"measured over {n_measure} steps ({total_tokens:,} tokens) in {elapsed:.1f}s")
    print(f"throughput: {tok_per_s:,.0f} tok/s")
    print(f"peak VRAM: {peak_mem_gb:.2f} GB")
    print(f"last loss (sanity, random data so expect ~ln(vocab)={torch.log(torch.tensor(float(vocab))):.2f}): {last_loss:.3f}")
    print(f"ETA for {PRIMARY_TOKEN_BUDGET:,} tokens (1 run): {eta_hours:.1f}h ({eta_days:.2f}d)")
    print(f"ETA for 3 sequential runs (A/B/C): {eta_days*3:.2f}d")


if __name__ == "__main__":
    main()
