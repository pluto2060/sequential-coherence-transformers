"""T0.2a: verify actual param count and Chinchilla ratio before committing to a token budget."""
from transformers import GPT2LMHeadModel
from model_config import PRIMARY_CONFIG, PRIMARY_TOKEN_BUDGET, SCALE_CHECK_CONFIG, SCALE_CHECK_TOKEN_BUDGET


def report(name, config, token_budget):
    model = GPT2LMHeadModel(config)
    total = sum(p.numel() for p in model.parameters())
    embed = config.vocab_size * config.n_embd
    non_embed = total - embed
    ratio_total = token_budget / total
    ratio_non_embed = token_budget / non_embed
    print(f"--- {name} ---")
    print(f"total params:      {total:,}")
    print(f"embedding params:  {embed:,}")
    print(f"non-embed params:  {non_embed:,}")
    print(f"token budget:      {token_budget:,}")
    print(f"ratio (total):     {ratio_total:.2f} tok/param")
    print(f"ratio (non-embed): {ratio_non_embed:.2f} tok/param")
    print()
    return total, non_embed


if __name__ == "__main__":
    report("PRIMARY (target 25M)", PRIMARY_CONFIG, PRIMARY_TOKEN_BUDGET)
    report("SCALE_CHECK (target 100M)", SCALE_CHECK_CONFIG, SCALE_CHECK_TOKEN_BUDGET)
