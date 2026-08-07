# Draft: LessWrong / Alignment Forum post

**Working title**: Sequential coherence, not temporal direction: a
from-scratch ablation on training-order effects (partial replication of
existing work)

**Post type**: Research report / question. Not claiming a novel discovery —
explicitly framed as a controlled replication-and-extension with an honest
account of what didn't work.

---

## Draft body

I ran a controlled experiment on a question that's implicit in some
"temporal manifold" / "time neuron" interpretability work: when a model
trained on naturally-ordered text seems to encode something like a time
axis, is that axis *directional* (does it know which way time runs), or
does it just encode *whether* the input has coherent sequential order at
all?

These predict different things. If it's directional, a model trained on
reversed-order data should look like a model trained on scrambled data —
both have had "the correct direction" destroyed. If it's just
order-coherence, forward- and reversed-trained models should look similar
to each other and different from a scrambled-trained model, since both
forward and reversed orderings are internally coherent.

**Setup**: three 25.5M-param GPT-2-style transformers, trained from
scratch, identical except the clause order of their training corpus
(forward / reversed / permuted). Four analysis methods, the strongest being
a metric I'm calling Temporal Entropy — basically "how confidently can a
probe recover the causal-chain position from a hidden state."

**Primary-domain result**: forward and reversed pattern together, permuted
is the outlier, across all four methods. Consistent with the
order-coherence hypothesis.

**Where it gets less clean**: I tried to replicate this in a second,
disjoint-vocabulary domain (physical-causation narratives instead of
abstract-effort narratives). It replicates on the weaker test (forward <
permuted in entropy, 9/9 layers) but *not* on the actual discriminating test
my own hypothesis needs (forward-vs-reversed closer than either to
permuted) — that fails at 5 of 9 layers, where reversed ends up closer to
permuted instead. I don't have a resolution for this; I'm reporting it
because pretending the replication was clean would be worse than the
replication itself being messy.

**A confound I didn't control for**: the permuted condition has higher
final training loss than forward/reversed, in both domains. So it's
possible everything I measured is downstream of "permuted text is just
harder to predict, so its representations are noisier" rather than anything
about sequential coherence specifically. I don't have the held-out-loss-
normalized control that would rule this out yet.

**Also relevant**: I found out partway through review that
[arXiv:2505.08739](https://arxiv.org/pdf/2505.08739) already reports
essentially the same forward≈backward-vs-permuted entropy pattern, at the
token level, on (I believe) a pretrained/fine-tuned setup rather than
from-scratch. So this isn't a new discovery — it's a narrower, from-scratch,
clause-level, semantics-held-constant version of an existing result. I'm
citing it and scoping my claim down accordingly.

Full writeup with all the numbers: [link to paper.md]
Code (from-scratch, reproducible given a seed): [link to GitHub repo]

**What I'd find most useful from this community**:
1. Does the training-loss confound above seem like the right next thing to
   control for, or is there a cleaner way to think about it?
2. Has anyone seen the forward-vs-reversed-vs-permuted pattern behave
   differently across domains before, the way mine does here? Is a 5/9
   partial replication normal noise at this scale, or a sign something else
   is going on?
3. Is anyone aware of prior work besides 2505.08739 doing this specific
   ordering ablation that I should be citing/comparing against?

---

## Notes for whoever posts this (not part of the post itself)

- Tag: mechanistic interpretability, if a tag system is in use.
- Consider cross-posting to Alignment Forum if it clears LW's bar for AF
  crossposting (check current AF crosspost criteria before assuming).
- The "what I'd find most useful" section is deliberately structured as
  genuine open questions, not rhetorical ones — per the roadmap research,
  this community responds well to calibrated uncertainty, not to
  disguised advocacy.
- Before posting: swap in the actual GitHub repo URL once it exists
  publicly (this draft was prepared before a GitHub account/push was
  available in this session — see M19 stone thread for why).
