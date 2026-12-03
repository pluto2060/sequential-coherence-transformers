# Sequential Coherence, Not Temporal Direction

A controlled, from-scratch replication and extension of order-sensitivity
effects in transformer representations. Full paper: [`docs/paper.md`](docs/paper.md).

**Read this before the paper.** This project's headline finding is a
*partial* replication of prior work, with a named unresolved confound. That
is stated plainly here and in the paper itself, not buried — see
[Honest status](#honest-status) below.

## What this is

Three 25.5M-parameter GPT-2-style transformers, trained from random
initialization to 500M tokens each, identical in every hyperparameter except
the clause order of their training corpus (forward / reversed / permuted).
The question: does an LLM's apparent "time axis" reflect a genuine
directional representation of time, or just whether its training data had
*any* coherent sequential order? We test this directly with a controlled
ablation rather than probing a pretrained model, and attempt an
independent-domain replication.

**tl;dr result**: in the primary domain, ordered training (forward and
reversed alike) produces measurably different downstream representations
than permuted training, across four metrics. The independent-domain
replication attempt is **partial** — it holds cleanly on 4 of 9 layers and
is inverted on 5 of 9 layers on the paper's own central, discriminating
test. We also found, during review, that a closely related finding was
already reported concurrently by [arXiv:2505.08739](https://arxiv.org/pdf/2505.08739);
this narrows our contribution to a from-scratch, clause-level,
semantics-controlled version of an existing result, not a first
demonstration.

## Honest status

This is not a polished, confident claim. It is a real experiment reported
with its actual limitations:

- **Single seed, single scale** (25.5M params) — no seed-variance or
  scale-sweep data exists for any result here.
- **An unresolved confound**: the permuted-order condition has the highest
  final training loss in both domains tested. We cannot currently rule out
  "harder to fit, therefore noisier representations" as an alternative to
  "represents sequential coherence as a semantic construct." See
  [`docs/paper.md`](docs/paper.md) §5.4.
- **Most reported p-values are pseudoreplicated** (computed on per-sentence
  outputs from one trained model per condition, not independent seeds) —
  see §3.2 for exactly how to read them.
- **A prior data-provenance error was caught and corrected** during a
  structured peer-review pass before this version — see Appendix B of the
  paper for the full account, published rather than silently fixed.

If you're deciding whether this is worth your time: the strongest, cleanest
result here is the **Temporal Entropy** metric (§4.1), which replicates at
9/9 layers on its weaker directional test in both domains. The paper's
*stronger* claim (order-coherence vs. direction) is weaker evidence — read
§4.1's full per-layer breakdown before citing it.

## Reproducing this

```
scripts/
  dataset_hybrid.py           # primary-domain corpus generator
  dataset_arrival.py          # independent-domain (Arrival) corpus generator
  build_tokenizer.py          # shared BPE tokenizer, fit on Dataset A
  train.py                    # training loop (GPT2Config from-scratch)
  extract_activations.py      # residual-stream hidden states for probe sets
  exp1_time_direction.py      # Separation Ratio
  exp2_activation_steering.py # Time Vector steering
  exp3_stage_regression.py    # Stage-Index Regression (GroupKFold Ridge)
  exp4_attention_order.py     # Attention order-sensitivity
  exp_temporal_entropy.py     # Temporal Entropy metric
  *_arrival.py                # independent-domain analogues of the above
  probe_sentences.py          # controlled probe sentence sets
  model_config.py             # GPT2Config definitions (25.5M / 113.8M)
  train_watchdog.sh           # checkpoint-resume auto-recovery for long runs
```

Also included (kept for transparency, not because they're recommended):
`dataset_builder.py`, `dataset_builder_v2.py`, `exp3_year_regression.py` —
three earlier design iterations that failed for documented reasons
(memorization collapse from insufficient corpus entropy; an
out-of-distribution real-year probe). See the paper's Appendix A and
§3.2/§3.3 for why each was abandoned and what replaced it.

**Checkpoints, raw training data, and extracted activations are not
included in this repository** (they total several GB) — only the code and
the small, final result JSONs in `results/`. If you want to verify a
specific number, run the pipeline yourself; the corpus generators are
deterministic given a seed.

```bash
python3 scripts/dataset_hybrid.py --out data/v4_hybrid
python3 scripts/build_tokenizer.py --data_dir data/v4_hybrid --out /tmp/tokenizer.json
python3 scripts/train.py --dataset_id A --data_dir data/v4_hybrid --tokenizer /tmp/tokenizer.json --token_budget 500000000
# repeat for B, C, then:
python3 scripts/extract_activations.py --ckpt_dir checkpoints --tokenizer /tmp/tokenizer.json
python3 scripts/exp_temporal_entropy.py
```

## Results

Raw output JSONs are in [`results/`](results/) — every number in the paper
is pulled directly from these files, cross-checked twice (see paper
Appendix B for why that mattered).

## Citation / prior art

If this is useful, please also cite the closely related concurrent work it
replicates and extends: arXiv:2505.08739 ("Probability Consistency in Large
Language Models"). See the paper's §2 (Related Work) for the full comparison.

## Feedback welcome

This is independent research, not affiliated with any lab. Corrections,
replications, and disagreements are genuinely welcome — please open an
issue rather than assuming good faith wasn't already attempted; see
[`docs/paper.md`](docs/paper.md) Appendix B for what "we found a mistake and
fixed it in public" looks like here.

## License

This repository is released under the MIT license (see [`LICENSE`](LICENSE)), except the paper style
files `tmlr-submission/fancyhdr.sty`, `tmlr-submission/tmlr.sty` and `tmlr-submission/tmlr.bst`.
Those are third-party files and follow their own original terms.

`tmlr-submission/tmlr.sty` is an unmodified copy from
[JmlrOrg/tmlr-style-file](https://github.com/JmlrOrg/tmlr-style-file) (commit `7bf90ef`). That repository is
licensed under Apache-2.0, and a copy of its license is in [`tmlr-submission/LICENSE.tmlr-style-file`](tmlr-submission/LICENSE.tmlr-style-file).
The header of the file says it was adapted from earlier ICLR and JMLR style files; the terms of those were not traced.
