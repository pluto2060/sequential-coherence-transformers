"""T3.3: Arrival-domain-native probe sentence set (Exp5 analysis).

Mirrors probe_sentences.py's design exactly, but built from dataset_arrival.py's
physical-causation vocabulary instead of dataset_hybrid.py's abstract-effort
vocabulary -- required because the Arrival checkpoints were trained on a
disjoint corpus (storm/fire/flood.../trigger-spread-peak-aftermath), not the
primary training-domain grammar (apprentice/veteran.../took-first-step-...).

Reusing probe_sentences.py's stage_index probes directly on Arrival checkpoints
would repeat the exact out-of-distribution-probe bug already caught and fixed
once for Exp3 (see probe_sentences.py's redesign note) -- the model would be
probed with content words its tokenizer/training never saw in this role.

FUTURE_PAST and YEAR_ANCHORED probes are NOT domain-specific to either corpus
(generic English historical/tense content) -- point extract_activations_arrival.py
at probe_sentences.py's build_future_past_probes/build_year_anchored_probes
unchanged for those two. Only stage-index probes need an Arrival-native version.
"""
from dataset_arrival import CAUSAL_STAGE_VARIANTS, CAUSAL_SUBJECTS, CAUSAL_SETTINGS

# Held-out-style subset, mirroring probe_sentences.py's STAGE_PROBE_SUBJECTS/
# STAGE_PROBE_SETTINGS sizing (8 subjects x 5 settings) for parity of sample
# count with the primary-domain stage-index probe set (960 samples).
STAGE_PROBE_SUBJECTS = CAUSAL_SUBJECTS[:8]
STAGE_PROBE_SETTINGS = CAUSAL_SETTINGS[:5]


def build_stage_index_probes_arrival():
    """Returns list of (text, stage_idx) with stage_idx in {0,1,2,3}, using
    the ARRIVAL corpus's own CAUSAL_STAGE_VARIANTS clauses (single-clause
    probes, not full 4-clause chains) -- the Arrival-domain analogue of
    probe_sentences.build_stage_index_probes().
    """
    probes = []
    for stage_idx, variants in enumerate(CAUSAL_STAGE_VARIANTS):
        for variant in variants:
            for subj in STAGE_PROBE_SUBJECTS:
                for setting in STAGE_PROBE_SETTINGS:
                    text = f"{subj} {variant} {setting}."
                    probes.append((text, stage_idx))
    return probes


if __name__ == "__main__":
    si = build_stage_index_probes_arrival()
    print(f"arrival stage-index probes: {len(si)}")
    for t, s in si[:3]:
        print(f"  stage={s}: {t}")
