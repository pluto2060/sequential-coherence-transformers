"""T3.5 alternatives probe: measure throughput gains from TF32 + torch.compile +
larger batch, to see whether the 100M scale-check's 28.47d (v1 baseline) can be
cut without changing the model or dropping the Chinchilla ratio.
"""
import time
import torch
from transformers import GPT2LMHeadModel
from model_config import SCALE_CHECK_CONFIG, SCALE_CHECK_TOKEN_BUDGET

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def bench(model, batch_size, seq_len, vocab, n_warmup=5, n_measure=15, label=""):
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)

    def step():
        input_ids = torch.randint(0, vocab, (batch_size, seq_len), device="cuda")
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        optim.step()
        optim.zero_grad(set_to_none=True)
        return out.loss.item()

    for _ in range(n_warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    for _ in range(n_measure):
        step()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    tok_s = (batch_size * seq_len * n_measure) / elapsed
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    eta_days = SCALE_CHECK_TOKEN_BUDGET / tok_s / 3600 / 24
    print(f"[{label}] batch={batch_size} tok/s={tok_s:,.0f} peak={peak_gb:.2f}GB eta/run={eta_days:.2f}d eta_x3={eta_days*3:.2f}d")
    return tok_s, peak_gb


def main():
    import sys
    vocab = SCALE_CHECK_CONFIG.vocab_size
    seq_len = 512
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 16

    model = GPT2LMHeadModel(SCALE_CHECK_CONFIG).to("cuda").to(dtype=torch.bfloat16)
    model.train()
    bench(model, batch_size=batch_size, seq_len=seq_len, vocab=vocab, label=f"TF32, batch={batch_size}")


if __name__ == "__main__":
    main()
