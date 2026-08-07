# Sequential Coherence, Not Temporal Direction: A Controlled Replication and Extension of Order-Sensitivity Effects in From-Scratch Transformers

**Authors:** M19 Research Program

**Status:** Draft v3. Content unchanged from the peer-reviewed v2 (Appendix B); reformatted to standard conference structure.

---

## Abstract

Prior work on "temporal manifolds" in language models (e.g. TTE-style
Chronological Manifold extraction, arXiv:2601.06437) implicitly treats the
representational structure models acquire from naturally-ordered text as
*directional* — an axis distinguishing past from future — without testing
whether that structure survives scrambling or reversing the training data's
clause order. We run this ablation directly: three from-scratch
25.5M-parameter transformers, identical in every respect except the clause
order of their training corpus (A: forward, B: reversed, C: permuted),
trained to 500M tokens each on a hybrid corpus (synthetic causal skeleton +
real WikiText-103 text). In the primary domain, A and B are more similar to
each other than either is to C across all four metrics tested. We attempted
to replicate this pattern in a second, largely-but-not-fully independent
domain (disjoint stage-content vocabulary, shared function words and shared
real-text wrapping); the replication is **partial**: Temporal Entropy's
weaker directional test ($H_A < H_C$) holds at 9/9 layers in both domains,
but the stronger, actually-discriminating test our hypothesis requires (A
and B closer to each other than either is to C) holds at only 4/9 Arrival
layers. We further find that a near-identical forward≈backward-vs-permuted
entropy asymmetry was already reported by concurrent work (arXiv:2505.08739,
2025) at the token level; our contribution narrows to a from-scratch,
clause-level, semantics-held-constant version of that same test. We report
the partial replication, the prior art, and an unresolved confound (permuted
corpora have higher final training loss, so "harder to fit" cannot currently
be ruled out as an alternative to "encodes sequential coherence") as this
study's honest current state, along with concrete next experiments that
would resolve each open question.

---

## 1. Introduction

The originating research question was posed as: is an LLM's apparent
"time axis" a fact about the world it was trained to model, or an inductive
bias created by human language's temporal serialization and autoregressive
training? This framing borrows its central construct — the "Chronological
Manifold" — from prior representation-engineering work (TTE; An, Liu, Wang,
and Fang, 2026), which discovers era-anchor points by contrasting activations
elicited by era-chartered prompts against contemporary baselines, projects
these via PCA, and fits a cubic spline through them to obtain a continuous
manifold used at inference time to steer generations toward a target era
(reducing future-information leakage from 0.338 to 0.169 and increasing
correct-era recall from 0.362 to 0.747 on epistemic-cutoff benchmarks). TTE's
focus is era-conditioned steering of pretrained models, not an ablation of
training-data clause order; we found no evidence in its accessible method
description that it tests whether its manifold survives scrambled or
reversed training order (Section 2, Related Work), though full verification
of this absence in TTE's complete appendix was not possible (PDF extraction
was unreliable).

We test this directly with a controlled, from-scratch causal experiment:
three identically-configured transformers differing only in the clause
order of their training corpus. Over the course of running this experiment,
early results led us to reframe the working hypothesis from "models encode
a *directional* time axis" to "models encode the *presence* of coherent
sequential order, independent of direction" — a reframe we flag as
post-hoc relative to the primary-domain data (Section 4.3), and which our
independent-domain replication attempt only partially supports (Section
5.1). We report this study, including where it falls short of its own
stated hypothesis, as a controlled but modest contribution to the literature
on order-sensitivity in transformer representations, not as a settled
finding.

### 1.1 Contributions

1. A controlled from-scratch causal experiment isolating the effect of
   training-corpus **clause** order (as opposed to token order, the level at
   which the closest prior work, arXiv:2505.08739, operates) on downstream
   representational geometry, holding architecture, token budget,
   vocabulary, and semantic content fixed.
2. **Temporal Entropy** at the stage-identity level — $H_{\text{time}} =
   H(p(\text{stage}\mid h))$ — an application of posterior-entropy probing
   (a technique with precedent in Semantic Entropy Probes and Entropy-Lens;
   Section 2) to a discrete causal-position variable, rather than a new
   technique in its own right.
3. An independent-domain replication attempt whose partial result (full
   replication on one test, contradiction on the stronger, discriminating
   test, at more than half the layers) is itself informative: it suggests
   the primary-domain pattern is more domain-fragile than a first read would
   suggest, and identifies a specific, checkable confound (Section 5.4) for
   future work to control.

---

## 2. Related Work

**Chronological Manifold / era-steering.** TTE (An et al., 2026) is the
direct antecedent of this study's framing (Section 1). Its method (era-anchor
extraction via PCA and cubic-spline fitting) operates on a pretrained model
and is not, to our knowledge, evaluated under a training-order ablation.

**Order-sensitivity of transformer representations.** The closest prior
result we are aware of is arXiv:2505.08739 ("Probability Consistency in
Large Language Models," 2025), which reports that "models trained on forward
and backward token orders show similar entropy patterns, while models
trained on permuted token order exhibit much higher and more divergent
entropy, especially in early to middle layers" — at the level of the
underlying phenomenon (forward≈backward, permuted diverges, entropy metric,
early-to-middle-layer concentration), this is substantially the same finding
as this study's headline result. We were unaware of this paper while running
our experiments and are disclosing it here rather than presenting our result
as a first demonstration. What we believe remains distinct: arXiv:2505.08739
operates at token-level order manipulation; this study runs a **from-
scratch**, **clause-level** manipulation with semantic content held fixed
across conditions, plus an independent-domain replication attempt and a
stage-identity probe rather than a generic entropy measure. We characterize
this as a **narrower, more controlled replication and extension**, not a
novel discovery of the underlying phenomenon (see also arXiv:2506.23875 on
learning-friendly generation orders, and arXiv:2511.00341 /
arXiv:2403.00758 on forward-vs-reversed training producing comparable
downstream performance more generally).

**Posterior-entropy probing.** The Temporal Entropy metric (Section 3.2)
uses softmax posterior entropy as a confidence signal, a technique with
precedent in Semantic Entropy Probes (2024) and Entropy-Lens (2025); our
contribution is applying this family of technique to a discrete causal-
stage-identity target, not the entropy-probing technique itself.

---

## 3. Method

### 3.1 Controlled causal design

Three GPT-2-architecture models (n_embd=512, n_layer=8, n_head=8, 25.5M
non-embedding params; Chinchilla ratio ≈19.8, within the normal 15–25:1
replication range for the canonical 20:1 ratio) were trained from random
initialization, identical in every hyperparameter, differing only in the
clause order of their training corpus:

- **Dataset A** (forward): causal-chain clauses in natural order
  (trigger → spread → peak → aftermath).
- **Dataset B** (reversed): the same clause content, order reversed.
- **Dataset C** (permuted): the same clause content, a fixed random
  permutation, excluding the forward and reverse orders by construction.
  We note C is *a different fixed order*, not the absence of order — the
  A/B-vs-C gap may partly reflect how well the permuted ordering aligns
  with the model's inductive biases relative to natural clause sequencing,
  not "order-presence" in a domain-independent sense.

Each dataset is a hybrid corpus: a synthetic causal skeleton (subject +
stage-variant + setting — the only component subject to the A/B/C ordering
manipulation) wrapped in real WikiText-103 spans, achieving an 18.2x
gzip-compressed-entropy margin over the model's raw parameter-capacity
estimate (a ~2 bits/param heuristic used as an internal engineering check;
this heuristic's precision has not been independently validated against the
memorization-capacity literature and should be read as approximate). This
corpus design was the product of three prior iterations that collapsed into
trivial memorization at insufficient entropy margins (Appendix A). Each
model trained to 500M tokens with a shared BPE tokenizer (vocab=8000) fit on
Dataset A and verified to encode all three splits without empty/degenerate
output on a 200-sample check per split.

The skeleton's clause order is the primary manipulated variable; semantic
content is held fixed within each (subject, setting, stage-variant)
combination across A/B/C. This is weaker than "zero shared vocabulary
between conditions" — see Section 5.5 for the corrected accounting of what
is and is not shared between the primary and Arrival (independent-domain
replication) corpora.

### 3.2 Metrics and analyses

- **Separation Ratio (Exp1):** linear-probe mean-difference-norm /
  within-class-std for a future/past-tense-marker probe set (content held
  fixed across classes; only tense frame varies). An earlier probe-set
  version saturated at 100% accuracy from layer 0 due to lexical leakage; a
  redesign holding content fixed did not fully resolve this
  (`probe_accuracy = 1.0` at every layer, both domains, in the current
  data). We report separation-ratio growth through depth (layer 8 / layer 0)
  as a descriptive signal only, with no significance testing attached.
- **Activation Steering (Exp2):** Time Vector = mean(future-probe
  activations) − mean(past-probe activations); bootstrap stability (cosine
  similarity across resampled halves) and vector norm, per layer, primary
  domain only.
- **Stage-Index Regression (Exp3):** GroupKFold(8) Ridge regression from
  mean-pooled hidden state to corpus-internal causal stage index (0–3),
  grouped by (subject, setting) pair to prevent trivial memorization.
  Retargeted from an original real-year regression design after that design
  produced an uninterpretable null result, traced to the training corpus
  containing zero real historical-year content (making the year probe
  out-of-distribution by construction, not a real test of the ordering
  hypothesis).
- **Attention Order-Sensitivity (Exp4):** for 30 matched (forward, reversed)
  content pairs per dataset, mean $|\text{attn}_{\text{fwd}} -
  \text{attn}_{\text{rev}}|$ per layer, averaged over heads; Wilcoxon
  signed-rank test, A vs C, per layer, n=30 pairs. At n=30, the two-sided
  Wilcoxon test has a minimum attainable p-value of $2^{-29} \approx
  1.863\times10^{-9}$; 6 of 8 reported per-layer p-values equal this floor
  to full float precision, meaning the test indicates "every pair agreed in
  sign," not a continuously varying strength of evidence. We report this as
  floor-saturated agreement, not a p-value gradient (Section 5.2).
- **Temporal Entropy:** $H_{\text{time}} = H(p(\text{stage}\mid h))$ via
  out-of-fold GroupKFold(8) multinomial logistic regression posteriors, per
  layer, per dataset; Mann-Whitney U test, A vs C, n=960 (primary) / n=640
  (Arrival) per-sentence entropy values. These are per-sentence values from
  a single trained model per condition, not independent model/seed
  replicates; resulting p-values (as low as ~$10^{-274}$ in the raw data)
  should be read as "this model's per-sentence entropy distribution for A
  differs measurably from its distribution for C," not as evidence the
  effect would replicate across random seeds — no seed-level replication was
  run (Section 5.4). This metric and Exp3's R² are computed from the same
  activations against the same target with the same grouping; entropy is a
  related, non-identical transform of linear separability, and the two
  metrics rank A/B/C identically in our data — we do not claim Temporal
  Entropy is demonstrably non-redundant with Exp3 without a decorrelation
  analysis we have not run (Section 6).

### 3.3 Independent-domain replication (Exp5)

The entire A/B/C pipeline (corpus generation, tokenizer, training, activation
extraction, all analyses above except Exp2) was re-run on a second domain —
physical-causation semantics (storm/fire/flood/earthquake;
trigger/spread/peak/aftermath) with a distinct stage-content vocabulary from
the primary training grammar (apprentice/veteran/committee; took-first-
step/settled-into-result). Running the primary domain's probe sentences
directly against Arrival checkpoints would have reproduced the same
out-of-distribution-probe bug that already invalidated the original Exp3
year-regression design, so a separate probe/analysis pipeline was built
using the Arrival corpus's own stage-content vocabulary. This pipeline is
not independent in every component: the corpus generator directly imports
the real-text-wrapping function from the primary pipeline, so both domains'
corpora are wrapped in draws from the *same* WikiText-103 pool (Section
5.5).

---

## 4. Results

### 4.1 Temporal Entropy

**Primary domain**, $H_{\text{time}}$ (nats), by layer:

| Layer | $H_A$ | $H_B$ | $H_C$ | $\|H_A-H_B\|$ | $\|H_A-H_C\|$ |
|---|---|---|---|---|---|
| 0 | 1.2242 | 1.2139 | 1.3314 | 0.010 | 0.107 |
| 1 | 0.1122 | 0.0832 | 0.2412 | 0.029 | 0.129 |
| 2 | 0.0956 | 0.0666 | 0.1845 | 0.029 | 0.089 |
| 3 | 0.0834 | 0.0497 | 0.1626 | 0.034 | 0.079 |
| 4 | 0.0694 | 0.0421 | 0.1131 | 0.027 | 0.044 |
| 5 | 0.0610 | 0.0392 | 0.1021 | 0.022 | 0.041 |
| 6 | 0.0576 | 0.0380 | 0.1011 | 0.020 | 0.044 |
| 7 | 0.0502 | 0.0363 | 0.0918 | 0.014 | 0.042 |
| 8 | 0.0416 | 0.0386 | 0.0626 | 0.003 | 0.021 |

At every layer, $H_A < H_C$ and $H_B < H_C$ (Mann-Whitney U, A vs C,
p<0.00001 at every layer — see Section 3.2's reading caveat), and
$|H_A-H_B|$ is substantially smaller than $|H_A-H_C|$ at every layer,
supporting the sequential-order hypothesis over the directional-time
hypothesis **in this domain**.

**Arrival domain (independent-domain replication attempt)**:

| Layer | $H_A$ | $H_B$ | $H_C$ | $\|H_A-H_B\|$ | $\|H_B-H_C\|$ | Closer pair |
|---|---|---|---|---|---|---|
| 0 | 1.1691 | 1.1854 | 1.2520 | 0.016 | 0.067 | A≈B |
| 1 | 0.0762 | 0.0867 | 0.1284 | 0.011 | 0.042 | A≈B |
| 2 | 0.0528 | 0.0719 | 0.1025 | 0.019 | 0.031 | A≈B |
| 3 | 0.0378 | 0.0686 | 0.0734 | 0.031 | **0.005** | **B≈C** |
| 4 | 0.0309 | 0.0592 | 0.0581 | 0.028 | **0.001** | **B≈C** |
| 5 | 0.0301 | 0.0497 | 0.0513 | 0.020 | **0.002** | **B≈C** |
| 6 | 0.0294 | 0.0462 | 0.0477 | 0.017 | **0.001** | **B≈C** |
| 7 | 0.0267 | 0.0439 | 0.0434 | 0.017 | **0.0005** | **B≈C** |
| 8 | 0.0308 | 0.0323 | 0.0423 | 0.002 | 0.010 | A≈B |

At layers 3–7 (5 of 9), B is closer to C than to A, by up to 34x at layer 7.
Our own falsification criterion (Section 4.3) is that the sequential-order
hypothesis is falsified by $A \approx C$ or $B \approx C$; by this criterion,
the replication **partially falsifies** the hypothesis. The weaker,
frequently-cited test ($H_A < H_C$, 9/9 layers) rules out the strictly
stronger directional-time prediction but does not discriminate between
"A≈B, C outlier" (our hypothesis) and "A alone is low-entropy, B drifts
toward C" — a pattern the data is equally consistent with at 5 of 9 layers.

### 4.2 Attention Order-Sensitivity (Exp4)

Primary domain: 8/8 layers show a consistent-signed difference across all
30 matched pairs (Wilcoxon, A vs C; 6 of 8 layers at the n=30 floor p-value
of $2^{-29}$, per Section 3.2 — read as "consistent direction across all
pairs tested," not a graded significance gradient). Independent-domain
replication: same pattern, same floor behavior. Effect sizes (mean
$|\text{attn}_{\text{fwd}}-\text{attn}_{\text{rev}}|$ per layer): primary
domain A ranges 0.0082–0.0133, C ranges 0.0075–0.0108 — a real but modest
absolute difference (roughly 10–35% relative).

### 4.3 Stage-Index Regression (Exp3)

Both domains show near-ceiling R² (>0.99 by layer 2) for all three
conditions from layer 1 onward. At layers 1–4 in the primary domain,
$R^2_B > R^2_A$ (e.g. layer 1: A=0.9966, B=0.9980) — the same direction of
anomaly Exp1 shows (Section 4.4): B, not C, is the outlier at these layers
on this metric. The ceiling effect limits this experiment's discriminative
power at this scale.

### 4.4 Separation Ratio (Exp1)

Primary domain shows a clear B-outlier pattern (ratio_B consistently
15–35% higher than ratio_A/ratio_C from layer 2 onward). The independent-
domain replication does not reproduce this spread (layer 8/layer-0 growth:
primary A=0.68/B=0.96/C=0.68 vs Arrival A=0.71/B=0.71/C=0.72 — flat across
all three conditions). Probe accuracy remains saturated at 1.0 at every
layer in both domains (Section 3.2). We report separation-ratio growth as
descriptive only and note the B-outlier pattern recurring here and in
Exp3's early layers — on the two metrics with the most headroom below
ceiling — is worth further investigation.

### 4.5 Activation Steering (Exp2, primary domain only)

Time Vector norm and bootstrap stability both show A/B > C at every layer
(norm: 2.2–4x larger for A/B vs C; stability: cosine similarity 0.97–0.997
for A/B vs 0.955–0.979 for C). Not replicated in the Arrival domain, so
this is additional primary-domain evidence only. Generation-level steering
effects (single prompt, 4 alpha values) remain preliminary/qualitative.

---

## 5. Discussion

### 5.1 What the evidence actually supports

In the primary domain, four methods (Temporal Entropy, Attention, Exp3 R²
at later layers, Exp2 steering) show A and B patterning together with C as
the outlier — consistent with, but (Section 5.4) not uniquely establishing,
a model representing whether its input has coherent sequential structure,
independent of direction. In the independent-domain replication, this
pattern holds cleanly at 4 of 9 layers and is inverted at 5 of 9 layers on
the central metric. We consider the primary-domain finding real and worth
reporting, and the cross-domain generalization claim not currently
established.

### 5.2 What the evidence does not support

It does not support a literal "Chronological Manifold" in the TTE sense — an
axis whose direction corresponds to the arrow of time; nothing here tests
whether B's representations would produce outputs a human reader would
judge as "temporally backwards." It also does not, at this point, cleanly
support the "presence of sequential order, not direction" reframe as a
cross-domain-general finding (Sections 4.1, 5.4). What it supports, narrowly:
in this specific from-scratch, 25M-parameter, single-seed setup, on this
specific corpus, ordered training (A, B) produces measurably different
downstream representational statistics than permuted training (C) in the
primary domain, on several metrics, with a partial and not-fully-understood
replication in a second domain.

### 5.3 The hypothesis reframe and its evidentiary status

Over the course of running Experiments 1–4, we found early evidence that A
and B were consistently more similar to each other than either was to C in
the primary domain, and reframed the working hypothesis from "directional
time axis" to "presence of coherent sequential order" accordingly. This
reframe happened after seeing Exp1/Exp4 results and before Exp5 (the
independent-domain replication) was run — it was not preregistered. Exp5
is therefore the first genuinely out-of-sample test of the reframed
hypothesis, and (Section 4.1) it is not a clean pass.

| | "Directionality of time" (TTE-style) | "Presence of sequential order" (this paper) |
|---|---|---|
| Predicts | A ≠ B (opposite arrows must differ) | A ≈ B (both orders are "coherent") |
| Predicts | B ≈ C is false (reversed ≠ scrambled) | A, B > C in coherence-sensitive metrics |
| Falsified by | A ≈ B | A ≈ C or B ≈ C |

### 5.4 An unresolved confound: final training loss differs by condition

Final training loss (last logged step before completion, all runs at ~500M
tokens): primary domain A=2.578, B=2.500, C=2.703; Arrival domain A=2.422,
B=2.469, C=2.641. In both domains, **C has the highest final training
loss.** C's representations may be lower-quality/noisier simply because C's
next-token prediction task is intrinsically harder — permuted clause order
breaks local n-gram statistics that forward and reversed order both
preserve, in opposite directions — independent of whether the model
represents "sequential coherence" as a semantic construct. Under this
alternative, all four converging metrics may be downstream of one shared
quantity (overall fit quality) rather than four independent confirmations
of an order-coherence representation. We did not run the control that would
discriminate these explanations (e.g. normalizing metrics by held-out
perplexity, or constructing a permutation condition matched for local
n-gram predictability) and flag this as the single most important open
methodological question for this line of work (Section 6).

### 5.5 What is and is not shared between the primary and Arrival domains

We initially described the Arrival domain as sharing "zero tokens" with the
primary domain. Corrected: the two domains' skeleton vocabularies share 21
word types (a mix of function words and a small number of stage-marking
content words such as "reached," "rapidly," "gradually," "initial"). Both
domains also use the identical four-stage structural template
(trigger/spread/peak/aftermath-equivalent), and both draw real-text
wrapping from the same WikiText-103 pool via a shared function (Section
3.3). What genuinely differs is the core subject/setting/stage-variant
vocabulary and the semantic content of the causal chains (abstract-effort
narratives vs. physical-disaster narratives). We describe Exp5 as testing
vocabulary and semantic-domain independence within a shared structural
template and shared real-text-wrapping source, not full domain
independence.

---

## 6. Limitations and Future Work

- Single architecture (GPT-2-style decoder-only), single scale (25.5M
  non-embedding params), single seed per condition, no independent-model
  replication anywhere in the study (2 domains × 3 conditions × 1 seed = 6
  model instances total). No scale-sweep was run (a 113.8M-param
  configuration exists in the codebase but was not executed).
- Significance tests throughout are computed on per-sentence or per-pair
  outputs from a single trained model per condition, not on independent
  model/seed replicates (Section 3.2); reported p-values should not be read
  as evidence the effects would replicate across random initializations.
- Exp1's probe-accuracy saturation was not resolved by its redesign
  (Section 4.4).
- Final training loss differs systematically by condition (Section 5.4) —
  an unresolved confound affecting every metric in this study.
- The Exp5 replication shares structural template, function words, some
  content words, and real-text source with the primary domain (Section
  5.5) — narrower independence than originally intended.
- A closely related finding exists in concurrent literature
  (arXiv:2505.08739) at the token-order level (Section 2); this study's
  contribution is a narrower, from-scratch, clause-level,
  semantics-controlled version, not a first demonstration.

**Concrete next steps, ranked by how directly they resolve an open question
above:**

1. **Held-out perplexity/loss-normalized metrics**, to directly test the
   Section 5.4 confound. Highest priority — bears on whether the central
   claim is about representational content or fit difficulty.
2. **Multi-seed replication** (3+ seeds per condition, primary domain), to
   attach model-level (not sentence-level) significance to the core
   comparisons.
3. **A third domain with a structurally different template** (not a
   4-stage trigger/spread/peak/aftermath analogue), to properly test
   structure- and vocabulary-independent generalization.
4. **Direct comparison against arXiv:2505.08739's setup**, to determine
   whether the clause-level/semantics-controlled design changes the
   pattern relative to token-level manipulation or merely reproduces it.
5. **An Exp3/Temporal-Entropy decorrelation analysis** — do these metrics
   carry independent information given the same activations and target?
6. Scale-check run (113.8M params) — relevant, but lower priority than
   items 1–5, which bear on whether the current-scale finding is even
   correctly characterized.

---

## 7. Conclusion

The controlled, from-scratch A/B/C ablation in the primary domain is a
real, carefully-executed test showing that ordered and permuted training
produce measurably different downstream representational statistics.
Whether this reflects "sequential coherence" as a semantic construct, a
simpler fit-quality confound (Section 5.4), or is domain-general at all
(Section 4.1's partial replication) are open questions this paper states
plainly rather than answers it does not have evidence for. We present this
as a partial, narrower-than-initially-claimed replication and extension of
a concurrently-discovered effect (Section 2), with a named unresolved
confound and a concrete resolution plan (Section 6).

---

## References

1. An, J., Liu, W., Wang, Q., & Fang, F. (2026). Time Travel Engine: A
   Shared Latent Chronological Manifold Enables Historical Navigation in
   Large Language Models. arXiv:2601.06437.
2. Probability Consistency in Large Language Models. (2025).
   arXiv:2505.08739.
3. Discovering Learning-Friendly Generation Orders. (2025).
   arXiv:2506.23875.
4. On forward-vs-reversed training producing comparable downstream
   performance. arXiv:2511.00341; arXiv:2403.00758.
5. Semantic Entropy Probes. (2024). arXiv:2406.15927.
6. Entropy-Lens. (2025). arXiv:2502.16570.

---

## Appendix A. Corpus Construction Iteration History

The hybrid corpus design (Section 3.1) was the product of three prior
iterations (v1–v3) that collapsed into trivial memorization at insufficient
entropy margins, diagnosed via a gzip-compressed-entropy-vs-model-capacity
check that is now a standing pre-training verification step for this
codebase. The working v4 design (real WikiText-103 text wrapped around the
ordering-manipulated synthetic skeleton) achieved an 18.2x entropy margin
and was used for all results reported in this paper.

## Appendix B. Revision Log (v1 → v2 content; v2 → v3 formatting)

**v1 → v2** (content correction, following a structured three-agent peer
review — independent analysis, external fact-verification, adversarial
critique):

- **A data-provenance error**: v1's Section 3.1 "primary domain" table
  printed the Arrival-domain numbers in both places, caught by direct
  comparison against source JSON files. Fixed by regenerating both tables
  from the correct files (Section 4.1 of this version).
- **A missed prior-art risk**: arXiv:2505.08739 reports a closely related
  finding, uncited in v1. Fixed by adding Related Work (Section 2) and
  narrowing the novelty claim throughout.
- **An overclaimed domain independence**: v1 said "zero shared tokens" and
  "fully independent domain"; 21 shared word types and a shared structural
  template/real-text source exist. Fixed via Section 5.5.
- **A statistical-artifact misreading**: Exp4's p-values were reported as a
  graded range when 6 of 8 are an identical floor value determined by
  sample size (n=30). Fixed by reframing Section 4.2 and flagging the issue
  in Section 3.2.
- **An unexamined confound**: per-condition training loss was never
  reported in v1; it shows C is consistently hardest to fit in both
  domains. Fixed by adding Section 5.4.
- **The replication's actual falsification status was not checked against
  the paper's own stated criterion.** v1 reported only the weaker
  $H_A<H_C$ test as "not partial"; the stronger, discriminating test
  (Section 5.3's table) was never computed. Fixed by adding the full
  per-layer breakdown (Section 4.1).

**v2 → v3** (structural reformat only, no content change): reorganized from
an informal draft structure (numbered sections mixing results, meta-
commentary, and a standalone revision-log section in the main body) into
standard conference-paper structure — Abstract, Introduction, Related Work,
Method, Results, Discussion, Limitations & Future Work, Conclusion,
References, Appendices. The v1→v2 revision log and corpus-iteration history
moved to appendices; formerly separate "Reproducibility Notes" and
"Concrete Next Steps" sections merged into Limitations & Future Work per
standard practice.

## Appendix C. Reproducibility Notes

All training was interrupted multiple times by host-level
`DPC_WATCHDOG_VIOLATION` kernel events (traced to a stale GPU driver,
unrelated to this study's code) during the Arrival replication run. A
watchdog/checkpoint-resume system, hardened through six production-
incident-driven bug-fix iterations over the course of this study, recovered
every interruption with zero data loss, confirmed by direct log/checkpoint
inspection at each recovery. Every checkpoint used in this paper's results
reached its full 500M-token budget before analysis; the issues discussed in
Sections 4–5 are independent of these infrastructure incidents.

**Source data files** (in `scripts/temporal-manifold/`): `exp1_results.json`,
`exp1_results_arrival.json`, `exp3_stage_results.json`,
`exp3_stage_results_arrival.json`, `exp4_results.json`,
`exp4_results_arrival.json`, `temporal_entropy_results.json`,
`temporal_entropy_results_arrival.json`, `exp2_results.json`. Training loss
figures (Section 5.4) are from `logs/train_{A,B,C}_v4*.log` (primary) and
`logs/train_arrival_{A,B,C}*.log` (Arrival), last logged step before each
run's completion line.
