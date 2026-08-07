"""T0.2a/T0.2b: Chinchilla-compliant GPT2-style configs for the temporal-manifold study.

Ratio = tokens / non-embedding params, target ~20 (Hoffmann et al. 2022).
Param counts below are the actual instantiated non-embedding total (see count_params.py).
"""
from transformers import GPT2Config

ACTUAL_VOCAB_SIZE = 8000  # measured from build_tokenizer.py on the v4 hybrid corpus (dataset_hybrid.py, real WikiText + synthetic skeleton)

PRIMARY_CONFIG = GPT2Config(
    vocab_size=ACTUAL_VOCAB_SIZE,
    n_positions=512,
    n_embd=512,
    n_layer=8,
    n_head=8,
    n_inner=2048,
    resid_pdrop=0.1,
    embd_pdrop=0.1,
    attn_pdrop=0.1,
)
PRIMARY_TOKEN_BUDGET = 500_000_000

SCALE_CHECK_CONFIG = GPT2Config(
    vocab_size=ACTUAL_VOCAB_SIZE,
    n_positions=512,
    n_embd=768,
    n_layer=16,
    n_head=12,
    n_inner=3072,
    resid_pdrop=0.1,
    embd_pdrop=0.1,
    attn_pdrop=0.1,
)
SCALE_CHECK_TOKEN_BUDGET = 2_000_000_000
