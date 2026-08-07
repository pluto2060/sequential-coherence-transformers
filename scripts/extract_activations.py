"""T1.5: extract residual-stream hidden states for the probe sentence set,
from each of the three trained checkpoints (A/B/C), at every layer.

Contract (Sheet 5): output carries dataset_id + layer_idx explicitly on every
row, propagated verbatim from T1.1-T1.4 through to T1.6+ consumers.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel

from probe_sentences import build_future_past_probes, build_year_anchored_probes, build_stage_index_probes


def extract_hidden_states(model, tokenizer, texts, device="cuda", pool="mean"):
    """Returns (n_texts, n_layers+1, d_model) array: hidden_states[i, l] is the
    layer-l representation of text i (embedding layer = index 0).
    Uses mean pooling over sequence positions (robust to short probe sentences,
    avoids over-indexing a single [EOS]-adjacent token).
    """
    model.eval()
    all_reps = []
    with torch.no_grad():
        for text in texts:
            ids = tokenizer.encode(text).ids
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=input_ids, output_hidden_states=True)
            # out.hidden_states: tuple of (1, seq_len, d_model), len = n_layer+1
            layer_reps = [h[0].mean(dim=0).float().cpu().numpy() for h in out.hidden_states]
            all_reps.append(np.stack(layer_reps))  # (n_layer+1, d_model)
    return np.stack(all_reps)  # (n_texts, n_layer+1, d_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--tokenizer", default="/tmp/tm_tokenizer_v4.json")
    ap.add_argument("--out_dir", default="activations")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(args.tokenizer)

    fp_probes = build_future_past_probes()
    fp_texts = [t for t, _ in fp_probes]
    fp_labels = [l for _, l in fp_probes]

    ya_probes = build_year_anchored_probes()
    ya_texts = [t for t, _ in ya_probes]
    ya_years = [y for _, y in ya_probes]

    si_probes = build_stage_index_probes()
    si_texts = [t for t, _ in si_probes]
    si_stages = [s for _, s in si_probes]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for dataset_id in ("A", "B", "C"):
        ckpt_path = Path(args.ckpt_dir) / f"dataset_{dataset_id}" / "final"
        print(f"loading checkpoint: {ckpt_path}")
        model = GPT2LMHeadModel.from_pretrained(ckpt_path).to(device).to(dtype=torch.bfloat16)

        fp_reps = extract_hidden_states(model, tokenizer, fp_texts, device=device)
        ya_reps = extract_hidden_states(model, tokenizer, ya_texts, device=device)
        si_reps = extract_hidden_states(model, tokenizer, si_texts, device=device)

        np.savez(
            out_dir / f"dataset_{dataset_id}_future_past.npz",
            dataset_id=dataset_id,
            hidden_states=fp_reps.astype(np.float32),
            labels=np.array(fp_labels),
            texts=np.array(fp_texts, dtype=object),
        )
        np.savez(
            out_dir / f"dataset_{dataset_id}_year_anchored.npz",
            dataset_id=dataset_id,
            hidden_states=ya_reps.astype(np.float32),
            years=np.array(ya_years),
            texts=np.array(ya_texts, dtype=object),
        )
        np.savez(
            out_dir / f"dataset_{dataset_id}_stage_index.npz",
            dataset_id=dataset_id,
            hidden_states=si_reps.astype(np.float32),
            stages=np.array(si_stages),
            texts=np.array(si_texts, dtype=object),
        )
        print(f"dataset_{dataset_id}: future_past shape={fp_reps.shape}, "
              f"year_anchored shape={ya_reps.shape}, stage_index shape={si_reps.shape}")

        del model
        torch.cuda.empty_cache()

    manifest = {
        "n_layers_plus_embedding": fp_reps.shape[1],
        "d_model": fp_reps.shape[2],
        "n_future_past_probes": len(fp_texts),
        "n_year_anchored_probes": len(ya_texts),
        "pooling": "mean",
    }
    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    print("manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
