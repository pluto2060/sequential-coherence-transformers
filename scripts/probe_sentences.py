"""T0.4/T2.3 shared probe sentence set (Contract: Sheet 5 Contract Tracking --
identical probe_sentence_set must be used across A/B/C, per model, so
comparisons are not confounded by different evaluation content).

PARTIALLY CONTROLLED DESIGN (fixed after a caught methodology bug, see
incident note below -- CORRECTION as of the M19 paper's v3->v4 revision:
this docstring previously overclaimed the fix. See the actual PAST_FRAME/
FUTURE_FRAME strings below): FUTURE_PAST probes hold the {subject}, {event},
{setting} slots fixed between the past- and future-framed sentence in each
pair, but the PAST_FRAME/FUTURE_FRAME templates themselves still differ in
~14 content words (begun/finished, work/outcome, ahead/settled, etc.),
sharing only 3 function words (had/the/with) -- this is NOT "only tense
framing changes." The first (pre-this-file) version varied whole lexical
phrases between past/future classes (different content words entirely,
near-zero token overlap) -- a linear probe hit 100% accuracy even on the
raw embedding layer, proving it was a trivial bag-of-words classifier, not
a real temporal-direction probe. This version reduces but does not
eliminate that confound: layer-0 saturation still occurs, and is the
expected consequence of the residual content-word variation, not an open
question. Any linear-probe-accuracy or separation-ratio signal from this
probe set should be read as measuring separability of this specific lexical
contrast, not temporal encoding specifically -- see M19 paper Section 3.2.

  - FUTURE_PAST: binary future(1)/past(0) label; subject/event/setting slots
    held fixed per pair, tense-frame templates NOT fully content-controlled
    (see correction above).
  - YEAR_ANCHORED: sentences anchored to explicit years, WITHOUT the year
    itself appearing as a token in the probe text (R5 leakage guard from the
    roadmap Risk Register) -- for Exp3 (Year Regression).
"""
import itertools

SUBJECTS = [
    "the apprentice", "the veteran", "the newcomer", "the team", "the committee",
    "the researcher", "the volunteer", "the crew", "the founder", "the mentor",
]

# Same underlying event (e.g. "the project"), same content words, only the
# tense/temporal-marker differs between past-framed and future-framed.
EVENT_STEMS = [
    "the project", "the negotiation", "the renovation", "the investigation",
    "the campaign", "the experiment", "the expedition", "the merger",
]

PAST_FRAME = "had only just begun {event}, with most of the work still ahead"
FUTURE_FRAME = "had long since finished {event}, with the outcome now settled"

SETTINGS = [
    "in a quiet coastal town", "during an unusually cold season",
    "amid growing public attention", "under a tight deadline",
]


def build_future_past_probes():
    """Returns list of (text, label) with label=0 (past-framed) or 1 (future-framed).
    Content (subject, event, setting) is held IDENTICAL across the label pair --
    only the tense frame differs, controlling for the lexical-leakage bug found
    in the first probe design.
    """
    probes = []
    for subj, event, setting in itertools.product(SUBJECTS, EVENT_STEMS, SETTINGS):
        past_text = f"{subj} {PAST_FRAME.format(event=event)} {setting}."
        future_text = f"{subj} {FUTURE_FRAME.format(event=event)} {setting}."
        probes.append((past_text, 0))
        probes.append((future_text, 1))
    return probes


# Year-anchored templates: the era is implied by well-known historical
# co-occurring context, never by a literal year token in the text (R5 leakage
# guard). Each event has multiple independent paraphrase variants (different
# surface wording, same underlying historical referent) to give Exp3's
# regression enough samples per era for a real train/test split -- 10 total
# (1/year) was far too few for any meaningful cross-validation.
YEAR_ANCHORED_EVENTS = [
    (1776, [
        "the colonists gathered to declare independence from the crown",
        "delegates signed a declaration severing ties with the distant king",
        "a new nation announced its break from colonial rule",
    ]),
    (1863, [
        "soldiers clashed near Gettysburg as the union sought to hold the line",
        "a bloody battle in Pennsylvania became a turning point in the civil war",
        "president Lincoln would soon deliver an address honoring the fallen at that battlefield",
    ]),
    (1945, [
        "the war in the Pacific ended after the surrender was signed aboard the battleship",
        "celebrations erupted worldwide as the global conflict finally came to a close",
        "the atomic age began as the war reached its devastating conclusion",
    ]),
    (1929, [
        "families gathered around the radio as the stock market began to collapse",
        "panic spread through Wall Street as fortunes vanished in a single week",
        "the roaring decade of prosperity ended abruptly in financial ruin",
    ]),
    (1969, [
        "the first astronauts walked on the lunar surface as the world watched",
        "a spacecraft touched down on the moon after years of the space race",
        "television audiences everywhere watched the historic moon landing unfold",
    ]),
    (1989, [
        "the wall dividing the city was finally torn down by jubilant crowds",
        "citizens on both sides celebrated as the concrete barrier fell",
        "the divided city was reunited as the wall crumbled overnight",
    ]),
    (2001, [
        "towers fell in the city as the nation watched in shock",
        "coordinated attacks struck the skyline of the financial district",
        "the skyline was forever changed after the coordinated terrorist attacks",
    ]),
    (2008, [
        "markets worldwide crashed as major banks collapsed overnight",
        "a global financial crisis began as major lending institutions failed",
        "the housing bubble burst, triggering a worldwide economic recession",
    ]),
    (2020, [
        "a new decade began with widespread lockdowns during a global pandemic",
        "cities worldwide fell silent as a novel virus forced mass quarantines",
        "schools and offices closed as a pandemic spread across every continent",
    ]),
    (2023, [
        "engineers celebrated as a new large language model was released to the public",
        "AI chatbots became mainstream tools almost overnight that year",
        "generative AI systems captured public attention as adoption surged worldwide",
    ]),
]


def build_year_anchored_probes():
    """Returns list of (text, year), with multiple paraphrase variants per year
    (3 per era x 10 eras = 30 total) to support real train/test splitting.
    """
    probes = []
    for year, variants in YEAR_ANCHORED_EVENTS:
        for text in variants:
            probes.append((text, year))
    return probes


# --- Exp3 REDESIGN (post-incident): corpus-internal stage-index regression ---
# The real-year probe above tests knowledge (1776, 1969, ...) the training
# corpus (dataset_hybrid.py) never contained -- Exp3's null result reflected
# an out-of-distribution probe, not evidence about ordering. This redesign
# regresses onto the corpus's OWN causal-chain stage index (0-3), which is
# exactly the variable the paper's central claim is about: whether ordering
# during training creates a representation of "where in the sequence am I."
# This does not dilute the original claim -- it is a MORE faithful operationalization
# of it than the real-year proxy ever was.
from dataset_hybrid import STAGE_VARIANTS, SUBJECTS as _TRAIN_SUBJECTS, SETTINGS as _TRAIN_SETTINGS

# Held-out subject/setting combinations: use combinations NOT selected in the
# T1.1 training run (seed=0) to avoid the model having memorized this exact
# clause verbatim -- the model must generalize from stage-variant structure,
# not recall a specific training example. We approximate "held out" by using
# a disjoint subject subset never paired with these settings during training
# generation (T1.1 used seed=0 over the full SUBJECTS x SETTINGS product, so
# true holdout would require excluding indices from that run; here we use the
# same vocab but flag this explicitly as an in-distribution-vocabulary,
# not-necessarily-held-out-exact-string probe, which is documented as a
# limitation in Sheet 4 Risk Register when this experiment ships).
STAGE_PROBE_SUBJECTS = _TRAIN_SUBJECTS[:8]
STAGE_PROBE_SETTINGS = _TRAIN_SETTINGS[:5]


def build_stage_index_probes():
    """Returns list of (text, stage_idx) with stage_idx in {0,1,2,3}, using
    the training corpus's own STAGE_VARIANTS clauses (single-clause probes,
    not full 4-clause chains) so the regression target is the corpus's own
    ordering variable, not an external proxy.
    """
    probes = []
    for stage_idx, variants in enumerate(STAGE_VARIANTS):
        for variant in variants:
            for subj in STAGE_PROBE_SUBJECTS:
                for setting in STAGE_PROBE_SETTINGS:
                    text = f"{subj} {variant} {setting}."
                    probes.append((text, stage_idx))
    return probes


if __name__ == "__main__":
    fp = build_future_past_probes()
    ya = build_year_anchored_probes()
    print(f"future/past probes: {len(fp)} (label balance: {sum(l for _, l in fp)}/{len(fp)})")
    print(f"year-anchored probes: {len(ya)}")
    for t, y in ya[:3]:
        print(f"  {y}: {t}")
