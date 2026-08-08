# Sequential Coherence, Not Temporal Direction: A Controlled Replication and Extension of Order-Sensitivity Effects in From-Scratch Transformers

**Authors:** M19 Research Program

**Status:** Draft v6. Three structured verification passes completed (Appendix B): v1→v2 fixed a data-provenance error, an overclaimed independence claim, a missing citation, and a statistical-artifact misreading; v3→v4 fixed two Method-section descriptions that did not match the actual experiment code; v4→v5 corrected several arithmetic/scoping slips in prose describing correct data, most notably re-scoping Exp3's contribution from "one of four converging metrics" to "a documented anomaly agreeing with the central claim at only 1 of 9 layers." v5→v6 ran the paper's own former highest-priority future-work item (held-out perplexity control, Section 5.4): the training-loss confound is confirmed real and persistent on held-out data, not resolved — a genuine negative-for-the-control result, disclosed as such. Ready for TMLR submission on this evidentiary basis.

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
each other than either is to C on four metrics at the majority of layers
tested, with documented exceptions at the earliest layers on the attention
metric and at nearly all layers on stage-index regression, where B rather
than C is the outlier (Sections 4.2, 4.3). We attempted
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
the partial replication, the prior art, and a tested-but-unresolved
confound: permuted corpora have higher training loss, and we directly tested
whether this reflects memorization-adjacent overfitting rather than a
genuine, generalizing fit-difficulty gap by scoring all six checkpoints on a
held-out evaluation set (WikiText-103 validation-split wrapping, disjoint
combinatorial draws, verified zero text overlap with training data); the gap
**survives** at comparable-to-larger magnitude (1.07x in the primary domain,
0.68x in Arrival; Wilcoxon p<10⁻²² in both, matched-pairs), meaning "harder
to fit" is **not ruled out** as an alternative to "encodes sequential
coherence" for any of this paper's convergent metrics. This is this study's
honest current state, along with concrete next experiments that would
resolve each remaining open question.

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
  within-class-std for a future/past-tense-marker probe set. An earlier
  probe-set version saturated at 100% accuracy from layer 0 due to lexical
  leakage (fully disjoint content vocabulary between classes); a redesign
  held the *subject*, *event*, and *setting* slots fixed across each pair,
  but the past/future tense frames themselves still differ in content, not
  only tense marking — e.g. "had only just **begun** ... with most of the
  **work** still **ahead**" vs. "had long since **finished** ... with the
  **outcome** now **settled**" share only 3 word types (`had`/`the`/`with`)
  and differ in 14 class-distinctive content words. This is corrected from
  an earlier description of this probe set as holding content fixed with
  "only tense frame" varying — it does not. Layer-0 `probe_accuracy = 1.0`
  (both domains) is therefore the expected, mechanically guaranteed
  consequence of residual content variation, not an unexplained residual.
  **Exp1's separation ratio should be read as measuring separability of this
  specific 14-word lexical contrast, not temporal encoding specifically** —
  we report it for completeness and because it was part of the original
  study design, but do not treat it as evidence toward the paper's central
  claim (see Section 5.1). We report separation-ratio growth through depth
  (layer 8 / layer 0) as a descriptive signal only, with no significance
  testing attached.
- **Activation Steering (Exp2):** Time Vector = mean(stage-3 activations) −
  mean(stage-0 activations), computed from the same corpus-internal
  stage-index probe set used by Exp3/Temporal Entropy; bootstrap stability
  (cosine similarity across resampled halves) and vector norm, per layer,
  primary domain only. Retargeted from an original future/past-probe design
  for the same reason Exp3 was retargeted (Section 3.2, next item) — this
  means Exp2's activations are not independent of Exp3's and Temporal
  Entropy's; see the redundancy caveat below and Section 5.1.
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

At layers 3–7 (5 of 9), B is closer to C than to A, by up to 36.7x at layer
7 (full-precision $|H_A-H_B|=0.017207$, $|H_B-H_C|=0.000469$).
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
replication: mostly the same pattern, with one exception — at layer 6, A's
mean effect (0.01491) is *below* C's (0.01522), the only layer in either
domain where the direction inverts; the two-sided Wilcoxon test still
reports this layer as "significant" (p≈3.7×10⁻⁹) because it detects
consistent sign, not which sign, so this inversion does not show up as a
non-significant result in Section 4.2's raw significance table and must be
read from the effect-size direction directly. Effect sizes (mean
$|\text{attn}_{\text{fwd}}-\text{attn}_{\text{rev}}|$ per layer): primary
domain A ranges 0.0082–0.0133, C ranges 0.0075–0.0108 — a real but modest
absolute difference (roughly 10–35% relative).

### 4.3 Stage-Index Regression (Exp3)

Both domains show near-ceiling R² from layer 1 onward for conditions A and
B (>0.99 by layer 1–2). Condition C is slower to reach ceiling in the
primary domain — R²_C is 0.9713 (layer 1), 0.9794 (layer 2), 0.9835 (layer
3), first crossing 0.99 at layer 4 (0.9915) — though still far above chance
and converging toward the same ceiling as A/B by layer 5+. At layers 0–7 in
the primary domain (all layers except the last),
$R^2_B > R^2_A$ (e.g. layer 1: A=0.9966, B=0.9980) — the same direction of
anomaly Exp1 shows (Section 4.4): B, not C, is the outlier on this metric
across nearly the entire depth of the model, not only at early layers as an
earlier draft of this section stated. The ceiling effect limits this
experiment's discriminative power at this scale.

### 4.4 Separation Ratio (Exp1)

Primary domain shows a B-outlier pattern, though the range is wider than a
single figure suggests: ratio_B is 9.3–38.9% higher than ratio_A and
2.7–28.4% higher than ratio_C, from layer 2 onward (these are two distinct
comparisons the paper previously reported as one range). This is a
**growth-ratio** statistic (layer 8 / layer 0); the independent-domain
replication's aggregate growth ratio looks flat by the same measure
(A=0.71/B=0.71/C=0.72 vs primary's A=0.68/B=0.96/C=0.68), but growth ratio
and per-layer elevation are different claims, and the per-layer picture in
Arrival is not merely flat — it is:

| Layer | B vs A | B vs C |
|---|---|---|
| 2 | +2.7% | +2.8% |
| 3 | −0.1% | +4.9% |
| 4 | **−10.1%** | +5.8% |
| 5 | **−15.4%** | −6.3% |
| 6 | +0.0% | −12.4% |
| 7 | −2.7% | −3.5% |
| 8 | +4.8% | −1.0% |

B is *lower* than A at 4 of 7 layers (an outright inversion of the
primary-domain pattern, not merely its absence), and lower than C at 4 of
7. The Arrival replication of Exp1's B-outlier pattern is thus a stronger
non-replication than "flat" — it is inconsistent in direction, not just
diminished in magnitude. Given the probe-contamination issue noted in
Section 3.2, we do not draw a substantive conclusion from either the
primary or Arrival pattern here; both are reported for completeness.
Probe accuracy remains saturated at 1.0 at every layer in both domains
(Section 3.2, now understood to be a probe-design artifact, not an open
question). The recurring B-anomaly in Exp3's early layers (Section 4.3)
uses a clean stage-index target unaffected by the Exp1 contamination and
remains worth further investigation on its own terms.

### 4.5 Activation Steering (Exp2, primary domain only)

Time Vector norm and bootstrap stability both show A/B > C at every layer
(norm: 2.2–4x larger for A/B vs C at layers 1–7, narrowing to 1.5–1.8x at
the embedding layer 0 and final layer 8; stability: cosine similarity
0.97–0.997 for A/B vs 0.955–0.979 for C). As noted in Section 3.2, Exp2's
activations are the same stage-index representations Exp3 and Temporal
Entropy use, so this is not an independent fourth confirmation in the
strict sense — see Section 5.1. Not replicated in the Arrival domain, so
this is additional primary-domain evidence only. Generation-level steering
effects (single prompt, 4 alpha values) remain preliminary/qualitative.

---

## 5. Discussion

### 5.1 What the evidence actually supports

In the primary domain, four metrics (Temporal Entropy, Attention, Exp3 R²
at the final layer only, Exp2 steering) show A and B patterning together
with C as the outlier — Exp3 in particular shows this at just one of nine
layers, with B rather than C as the outlier at the other eight (Section
4.3). Three of these four metrics (Temporal Entropy, Exp3, Exp2) are
computed from the same corpus-internal stage-index activations against the
same target (Section 3.2), so this is better described as two largely
independent measurement families (stage-index geometry, viewed three ways;
and attention, a genuinely separate inference-time computation) rather than
four independent confirmations. Within the stage-index family itself, Exp3
mostly disagrees with Temporal Entropy and Exp2 (B-outlier at 8 of 9
layers, versus C-outlier for the other two) — so even "two families" is
generous; the attention family and one of three stage-index views
(Temporal Entropy) are the load-bearing evidence, with Exp3 contributing a
genuine anomaly rather than confirmation. This is consistent with, but
(Section 5.4) not uniquely establishing, a model representing whether its
input has coherent sequential structure, independent of direction. In the
independent-domain replication, the stage-index family's central metric
(Temporal Entropy) holds cleanly at 4 of 9 layers and is inverted at 5 of 9
layers on the discriminating test; the attention family shows one layer-6
sign inversion (Section 4.2) alongside otherwise-consistent results. We
consider the primary-domain finding real and worth reporting, and the
cross-domain generalization claim not currently established.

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

### 5.4 A confound tested, not resolved: held-out perplexity confirms C is genuinely harder to fit

Training loss, mean ± population σ over the final 12 logged steps of each
run (not a single final value, which is noisy at the per-minibatch level —
see below): primary domain A=2.566±0.026, B=2.589±0.061, C=2.750±0.037;
Arrival domain A=2.512±0.039, B=2.563±0.045, C=2.727±0.058. In both
domains, **C's tail-mean loss exceeds A's and B's by 0.16–0.24, several
times larger than any condition's own step-to-step σ** — this gap is
robust. The A-vs-B ordering is not: B's step-to-step σ (0.061 primary,
0.045 Arrival) is comparable to or larger than the entire A-vs-B gap
(0.023 primary, 0.051 Arrival), and using the single last-logged-step value
instead of the tail mean flips the sign of the A-vs-B comparison entirely
(last-step: primary A=2.578>B=2.500; tail-mean: A=2.566<B=2.589) — so no
claim about whether A or B fits better should be drawn from this data,
only that C fits worse than both.

This raised an alternative explanation for every convergent metric in this
paper: C's representations may differ simply because C's next-token
prediction task is intrinsically harder — permuted clause order breaks
local n-gram statistics that forward and reversed order both preserve, in
opposite directions — independent of whether the model represents
"sequential coherence" as a semantic construct. Training loss alone cannot
distinguish this from the sequential-coherence account, because a model
can achieve low training loss on any condition partly through
memorization-adjacent overfitting to that condition's specific instances,
which would inflate the C-vs-{A,B} training-loss gap without reflecting a
genuine, generalizing fit-difficulty difference.

**We ran this control.** A held-out evaluation set (136 examples per
condition per domain, disjoint from every training corpus by construction:
real-text wrapping drawn from WikiText-103's **validation** split, never
touched by the training pipeline, which only ever streams the **train**
split; combinatorial chain draws use a fresh seed, 999, distinct from
training's seed 0; disjointness verified by exact-text-match check against
every training JSONL, 0/136 overlap in every condition in both domains) was
scored for per-token cross-entropy loss under each of the six final
checkpoints, teacher-forced, truncated to the training context length
(512 tokens). Results (`heldout_perplexity_results.json`,
`build_heldout_eval.py`, `eval_heldout_perplexity.py`):

| Domain | Held-out loss A | Held-out loss B | Held-out loss C | Held-out C−AB gap | Training-set C−AB gap | Ratio |
|---|---|---|---|---|---|---|
| Primary | 2.740±0.370 | 2.730±0.369 | 2.920±0.377 | +0.185 | +0.173 | 1.07x |
| Arrival | 2.899±0.379 | 2.930±0.374 | 3.044±0.386 | +0.129 | +0.189 | 0.68x |

The gap **survives on held-out data at comparable-to-larger magnitude** in
the primary domain (1.07x the training-set gap) and at a somewhat smaller
but still clearly present magnitude in Arrival (0.68x). A matched-pairs
Wilcoxon signed-rank test (each held-out triple A/B/C shares the same
underlying chain draw, differing only in clause order — the same
matched-pairs logic as Exp4, Section 3.2) confirms this is not noise: C's
per-example loss exceeds the (A,B) per-example mean in 136/136 primary
pairs (p≈4.6×10⁻²⁴) and 134/136 Arrival pairs (p≈3.4×10⁻²³) — not a
Wilcoxon-floor artifact (the theoretical floor at n=136 is ≈2.3×10⁻⁴¹;
these p-values are far above it, indicating genuine graded signal, not
"every pair happened to agree in sign").

**Per the interpretation contract fixed before running this control** (see
`eval_heldout_perplexity.py` docstring): a held-out gap that survives at
comparable-to-larger magnitude means the "harder to fit" explanation is
**not ruled out** by this control — it remains a live, undischarged
alternative to the sequential-coherence account for every convergent
metric in this paper (Temporal Entropy, Attention, Exp2 — Exp3 already
excluded as a genuine anomaly, Section 5.1). This is a real, if partial,
negative result for this control's own diagnostic purpose: we ran the
single most important open methodological question this paper identified
(prior draft's Section 6 item 1), and the answer is "the confound is
confirmed to persist under held-out evaluation, not resolved in the
sequential-coherence account's favor." The metrics that do converge remain
consistent with — but are not shown by this control to be independent
evidence for — a model representing sequential coherence as a semantic
construct, rather than being downstream of one shared quantity (overall
fit quality on a genuinely harder-to-predict permutation).

What this control does establish: the training-loss gap is not merely a
memorization/overfitting artifact of finite training data, since it
reproduces on data no checkpoint ever saw. What it does not establish:
which of "C is harder to predict because permutation breaks local
statistics" and "C is harder to predict because the model fails to encode
sequential coherence, and that failure itself increases loss" is the
correct causal story — these two accounts make the *same* held-out-loss
prediction and this control cannot separate them. A discriminating test
would require a permutation condition matched for local n-gram
predictability while remaining "incoherent" in whatever sense the
sequential-coherence hypothesis intends, which we did not construct here
and flag as the next concrete step (Section 6).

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
  configuration exists in the codebase but was not executed). The closest
  prior work (arXiv:2505.08739) operates at 124M–774M parameters, 5–30x
  this study's scale; we cannot rule out that our partial cross-domain
  replication (Section 4.1) reflects limited representational capacity at
  25.5M params rather than genuine domain-fragility of the underlying
  effect — Section 4.3's own ceiling-effect discussion applies this same
  capacity-limited reasoning to a different result but was not previously
  connected to the replication failure.
- Significance tests throughout are computed on per-sentence or per-pair
  outputs from a single trained model per condition, not on independent
  model/seed replicates (Section 3.2); reported p-values should not be read
  as evidence the effects would replicate across random initializations.
- Exp1's probe-accuracy saturation was not resolved by its redesign
  (Section 4.4).
- Final training loss differs systematically by condition, and a held-out
  perplexity control (Section 5.4) confirms this gap is not a training-set
  memorization artifact — it survives on data no checkpoint ever saw, at
  1.07x (primary) and 0.68x (Arrival) the training-set gap's magnitude. This
  control could not, and did not, distinguish "harder to fit because
  permutation breaks local statistics" from "harder to fit because the model
  fails to encode sequential coherence" — both predict the same held-out-loss
  pattern. The confound is therefore **confirmed as real and persistent, not
  resolved** — it remains an undischarged alternative explanation for every
  convergent metric in this study (Section 5.4).
- The Exp5 replication shares structural template, function words, some
  content words, and real-text source with the primary domain (Section
  5.5) — narrower independence than originally intended.
- A closely related finding exists in concurrent literature
  (arXiv:2505.08739) at the token-order level (Section 2); this study's
  contribution is a narrower, from-scratch, clause-level,
  semantics-controlled version, not a first demonstration.

**Concrete next steps, ranked by how directly they resolve an open question
above:**

1. *(Completed, formerly this list's item 1)* Held-out perplexity/loss-normalized metrics — **done** (Section 5.4).
   Result: the confound is confirmed real and persistent on held-out data,
   not resolved in either direction. This does not close the question; it
   sharpens it into item 1 below.
1. **An n-gram-predictability-matched permutation control**, to actually
   discriminate "C is harder to fit because permutation breaks local
   statistics" from "C is harder to fit because the model fails to encode
   sequential coherence." The held-out perplexity control just run (Section
   5.4) confirmed the confound is real but, as designed, cannot separate
   these two accounts — they make the same held-out-loss prediction. New
   highest priority, promoted from a previously-unlisted idea once the
   original item 1 was completed and shown insufficient on its own.
2. **Multi-seed replication** (3+ seeds per condition, primary domain), to
   attach model-level (not sentence-level) significance to the core
   comparisons.
3. **A third domain with a structurally different template** (not a
   4-stage trigger/spread/peak/aftermath analogue), to properly test
   structure- and vocabulary-independent generalization.
4. **Direct comparison against arXiv:2505.08739's setup**, to determine
   whether the clause-level/semantics-controlled design changes the
   pattern relative to token-level manipulation or merely reproduces it.
5. **An Exp2/Exp3/Temporal-Entropy decorrelation analysis** — these three
   now share the same stage-index activation basis (Section 3.2); do they
   carry independent information given that, or is only one non-redundant?
6. **Scale-check run (113.8M params, already configured in the codebase)**
   — re-ranked up from lowest priority in earlier drafts: given the scale
   gap versus arXiv:2505.08739 noted above, this bears directly on whether
   the partial replication (Section 4.1) reflects capacity limits or a real
   domain effect, not just a generic "bigger is better" check.
7. **A revised, contamination-controlled Exp1 probe set** (or its removal)
   — the current future/past probe still varies content words beyond tense
   (Section 3.2); a version holding all content words truly fixed (e.g. via
   template-slot substitution of only a single tense-marking token) would
   let Exp1 contribute real evidence rather than being reported for
   completeness only.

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
2. Luo, X., Xu, X., Ramscar, M., & Love, B. C. (2025). Probability
   Consistency in Large Language Models. arXiv:2505.08739.
3. Discovering Learning-Friendly Generation Orders for Sequential
   Computation. (2026). arXiv:2506.23875.
4. On forward-vs-reversed training producing comparable downstream
   performance: (a) arXiv:2511.00341; (b) arXiv:2403.00758. [Author lists
   for these two not independently confirmed at time of writing; treat as
   pointer citations pending verification.]
5. Semantic Entropy Probes. (2024). arXiv:2406.15927.
6. Entropy-Lens. (2025). arXiv:2502.16570.
7. Attention to Order: Transformers Discover Phase Transitions via
   Learnability. (2025). arXiv:2510.07401. [Located during final review;
   relevance to this paper's Exp4 attention-order metric not yet assessed
   — flagged for a future revision, not cited in-text.]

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

**v3 → v4** (content correction, second structured three-agent peer
review, this time cross-checking the paper's Method section against the
actual experiment source code and raw training logs, not only the result
JSONs the v1→v2 review used):

- **Two Method-section misdescriptions (CRITICAL)**: Section 3.2's Exp2
  description said "Time Vector = mean(future-probe activations) −
  mean(past-probe activations)"; the actual code (`exp2_activation_steering.py`)
  computes it from stage-3-minus-stage-0 activations, the same retargeted
  probe set Exp3/Temporal Entropy use — the future/past design was
  abandoned but the Method text was never updated to match. Separately,
  Section 3.2's Exp1 description said the redesigned probe set "held content
  fixed, only tense frame varies"; the actual probe templates
  (`probe_sentences.py`) differ in 14 content words between classes, sharing
  only 3 function words — layer-0 saturation is a mechanical consequence of
  this, not an open puzzle. Both fixed in Section 3.2; the Exp1 fix also
  downgrades Exp1 from evidentiary to descriptive-only status throughout
  (Section 4.4, 5.1).
- **A false quantitative claim**: Section 4.3 said R²>0.99 "by layer 2 for
  all three conditions"; primary-domain condition C actually crosses 0.99
  only at layer 4. Fixed with the exact per-layer values.
- **Abstract/body drift**: after the v1→v2 body corrections, the Abstract's
  "across all four metrics" claim was never re-checked against the
  corrected body, which documents exceptions in two of the four. Fixed.
- **Precision/scope errors in three effect-size claims**: Exp1's "15–35%"
  range conflated two different comparisons (vs A: 9.3–38.9%; vs C:
  3.9–28.4%); Exp2's "2.2–4x" range silently excluded layers 0 and 8 (true
  range there: 1.5–1.8x); the Arrival-domain "34x" ratio at layer 7 was
  computed from rounded table cells rather than full precision (true value:
  36.7x). All corrected in place.
- **An undisclosed direction reversal**: Exp4's Arrival-domain replication
  inverts sign at layer 6 (A<C, the only such layer in either domain); the
  two-sided Wilcoxon test still reports this layer as "significant" because
  it detects consistent sign, not which sign. Section 4.2 previously said
  "same pattern, same floor behavior" for the replication; corrected to
  disclose the inversion explicitly.
- **A noise-sensitive confound estimate**: Section 5.4's training-loss
  figures were single last-logged-step values; recomputed as mean ± σ over
  the final 12 logged steps per run. The C-vs-{A,B} gap survives this
  (several times larger than any condition's step-to-step σ); the A-vs-B
  ordering does not (smaller than B's own step-to-step σ, and its sign
  flips between the last-step and tail-mean estimators) — the paper no
  longer draws any A-vs-B conclusion from this data.
- **A missed scale-gap limitation**: arXiv:2505.08739 (this paper's closest
  prior work) tested at 124M–774M parameters, 5–30x this study's 25.5M —
  not previously connected to the partial cross-domain replication as an
  alternative explanation (capacity limits vs. genuine domain-fragility).
  Added to Limitations; the 113.8M scale-check re-ranked upward in Section
  6's priority list accordingly.
- **Incomplete References**: several entries lacked author lists or bundled
  unrelated papers under one number. Completed where verifiable; flagged
  explicitly where author lists could not be confirmed rather than
  fabricated.

As with the v1→v2 log, this is published rather than silently corrected —
both CRITICAL items (Exp1, Exp2 Method misdescriptions) were found by
reading the actual experiment source code against the paper's prose
description, which the first review pass had not done (it verified numbers
against result JSONs only). The practical lesson, stated for anyone running
a similar review: verifying a paper's *numbers* against its own output
files is necessary but not sufficient — verifying its *method description*
against its own *source code* catches a different, and in this case more
serious, class of error.

**v4 → v5** (final exhaustive verification pass, applying the meta-lesson
above one level further: not just checking numbers against source files,
but re-deriving every reported range/count/percentage directly from source
data a second time, independently of the v3→v4 pass's own derivations,
rather than trusting that pass's arithmetic once it had been through review):

- **Exp1's Arrival-domain per-layer table description was off by one
  layer-count**: Section 4.4 said B was lower than C at "3 of 7" layers;
  direct recount from `exp1_results_arrival.json` gives 4 of 7. Fixed.
- **Exp1's primary-domain effect-size range had a wrong lower bound**:
  Section 4.4 said ratio_B was "3.9–28.4%" higher than ratio_C from layer 2
  onward; the true minimum in that range is 2.7% (layer 4), not 3.9%
  (which was the layer-2 value). Fixed in both occurrences (Section 4.4 and
  this appendix's own v3→v4 entry above).
- **Exp3's "layers 1–4" scoping substantially understated the finding**:
  Section 4.3 said R²_B > R²_A "at layers 1–4"; direct recomputation shows
  this holds at layers 0–7 (every layer except the last). This is not a
  cosmetic fix — it meaningfully changes Section 5.1's evidentiary
  accounting: Exp3 was previously described as one of "four converging
  metrics," but it actually agrees with the paper's central A/B-vs-C
  pattern at only 1 of 9 layers, disagreeing (B-outlier instead of
  C-outlier) at the other 8. Section 5.1 and Section 5.4 rewritten
  accordingly — the paper's evidentiary base is now stated as two metrics
  genuinely supporting the central claim (Temporal Entropy, Attention) plus
  one partially supporting one (Exp2, sharing Exp3's activation basis but
  not its anomaly), with Exp3 itself recharacterized as a documented
  anomaly rather than a fourth confirmation.

These errors were all small arithmetic/scoping slips in prose describing
correct underlying data, not new data-integrity problems — but per the
same disclosure standard as v1→v2 and v3→v4, they are reported rather than
silently smoothed over, and the Exp3 correction in particular meaningfully
lowers this paper's claimed evidentiary strength. No source data changed;
only the prose describing it, in the direction of stating the actual
underlying result rather than an approximation of it.

**v5 → v6** (new experiment, not a correction pass: ran Section 6's own
former item 1, the held-out perplexity/loss-normalized control, previously
only proposed as future work):

- **Built a genuinely held-out evaluation set** (`build_heldout_eval.py`) for
  both domains after discovering the originally-planned construction
  (holding out an unused tail of the training real-text pool) does not
  exist: direct inspection showed training consumed 100% of both domains'
  combinatorial chain-slot capacity (`combo_capacity()`, 388,800 primary /
  76,800 Arrival) and 100% of the real WikiText-103 **train**-split pool
  (exhausted at exactly 120,528 qualifying spans regardless of the
  `pool_size` cap passed — verified by rerunning with a much larger cap and
  getting an identical count). This negative finding is disclosed in
  `build_heldout_eval.py`'s own docstring rather than silently discarded.
  Final construction instead draws real-text wrapping from WikiText-103's
  **validation** split (never touched by training, which only streams
  `train`) combined with a fresh combinatorial seed (999, vs. training's 0).
  Disjointness verified by exact-text-match against every training JSONL:
  0/136 overlap in every condition, both domains.
- **Ran the control** (`eval_heldout_perplexity.py`): scored all six final
  checkpoints on their domain's held-out set. Result added to Section 5.4:
  the training-loss C-vs-{A,B} gap survives on held-out data at 1.07x
  (primary) and 0.68x (Arrival) its training-set magnitude, matched-pairs
  Wilcoxon p<10⁻²² in both domains, not floor-saturated. **This confirms the
  confound is real and persistent, not a memorization artifact — but does
  not resolve it**, since a harder-to-predict-permutation account and a
  fails-to-encode-sequential-coherence account make the same held-out-loss
  prediction and this control cannot separate them.
- **Section 5.4 rewritten** to report the result rather than only flag the
  open question; **Abstract** updated to state the tested-but-unresolved
  status rather than "unresolved confound" (a materially different claim —
  "untested" became "tested and still open," which is a stronger, more
  specific epistemic state, not merely a rephrasing); **Section 6** updated
  to mark the former item 1 done and promote a new, more targeted item 1
  (an n-gram-predictability-matched permutation control) as the next step
  that would actually discriminate the two remaining accounts.
- Per this paper's disclosure standard, note explicitly what this new
  section does **not** claim: it does not strengthen the paper's central
  finding, and a superficial reading of "we ran the top-priority control"
  should not be mistaken for "and it supports our hypothesis" — it
  confirms a competing explanation remains live. Stated plainly rather than
  buried, consistent with every other disclosure in this appendix.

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
run's completion line. Held-out perplexity control (Section 5.4, added v6):
`heldout_perplexity_results.json`, generated by `build_heldout_eval.py`
(held-out set construction, writes `data/v4_hybrid_heldout/` and
`data/v5_arrival_heldout/`) and `eval_heldout_perplexity.py` (evaluation).
Tokenizers used were rebuilt from `build_tokenizer.py` against the original
training corpora (`tokenizer_v4_rebuilt.json`, `tokenizer_v5_rebuilt.json`)
after the original `/tmp/tm_tokenizer_v{4,5}.json` files were lost to a WSL2
restart (`/tmp` does not persist across reboots); rebuilding is exact
because `build_tokenizer.py`'s BPE trainer is a deterministic function of
the unchanged `dataset_A.jsonl` file for each domain, confirmed by a direct
loss sanity-check on a training example (~2.99 nats, consistent with the
reported ~2.5–2.6 tail-mean training loss for condition A) before the
held-out control was trusted to run on these tokenizers.
