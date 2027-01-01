"""truth/ — THE REFERENCE OBJECT THE PROJECT DECLARED ABSENT.

FM's disposition census ranks **A1 — an independently grounded truth/reference object — as the single
largest missing authority, blocking 53 rows.** §61.5 records meaning-with-a-complete-warranty as
"absent from the field as well as from ATLAS," and the standing instrument debt reads: *"the Genesis
value has a transition matrix; natural text has no corresponding declared transition object."*

That is true of **semantic** truth, and it is the wrong requirement. ATLAS does not need semantic
truth. It needs an **independently authored, exactly evaluable reference**. Those are different
objects, and the second is *manufacturable by a theorem this project already proved*:

    **FM.235 applies to the REFERENT, not just to the model.** The structural compilation theorem says
    a pinned deterministic program compiles into an exactly evaluable map. Nothing in it is about
    transformers. A referent is a program too. So for any pinned deterministic referent, truth is not
    annotated, assumed, or crowdsourced — it is COMPUTED, by the same theorem that makes the forward
    knowable. The instrument that grounds the model grounds the answer key.

THE LADDER

    rung 0   a pinned deterministic program        exact, COMPUTED       referent.py + certificate.py
    rung 1   the prompt itself declares the fact   machine-exact         BANKED ALREADY — C31
    rung 2   held-out empirical conditional        exact (FM.247–249)    corpus.py — the Γ_opt debt
    rung 3   a declared truth CONSUMER g_T         ω = 1 − sᵀR_E⁺s       pullback.py — FM.480

Rung 1 was banked years of sessions ago and never recognised: FM §58.11 records C31 outright — *"the
prompt itself supplies machine-exact external ground truth"* — a positive, natural A1 instance typed as
a *class label* rather than as *truth*. Rung 3's apparatus (`typed_transport.response`, H49 cells k–m)
has been built and gated since s28 **with a `truth_pullback` argument and nothing to put in it.**

THE FORCED SIMPLIFICATION (the reason rung 0 is free). FM.300's three accuracies "coincide only under
additional conditions" — because FM's sources are STOCHASTIC. On a deterministic referent the truth
distribution is a point mass, so `max_v P_cv = 1`, `P_{c,ŷ} = 1[ŷ ∈ K]`, and all three COLLAPSE to one
number. The truth-distribution-completeness ambiguity that produced the standing debt is created by
stochastic sources and destroyed by deterministic ones. `PopulationScore.fm300_collapse` measures the
collapse rather than assuming it.

THIS IS A READ, NOT A PLANT. Planting mutates weights and can only establish a reader. Here the model
is natural and untouched: **this drawer authors the QUESTION, never the answer-in-the-weights.** Posing
a question is not an intervention. Gate cell 12 asserts `weights_hash(before) == weights_hash(after)`
on every public path, so that is mechanical rather than promised.

THE BINDING NON-GOALS
  * **No semantics.** This establishes REFERENCE, never MEANING. Referent id, source sha, tokenizer id,
    read position, tie policy, and the declared population ride in EVERY record. Scope rides with the result.
  * **No epsilon-regularised scores.** A degenerate key, an unresolvable tokenization, an empty
    population, a zero pullback → a typed `TruthVoid` with a reason code. Never `1e-12`.
  * **No vacuous keys.** FM.731's trap: claiming the whole vocabulary makes `max ∅ = −∞` and yields a
    vacuous `+∞` pass. `0 < |K| < |V|` or `VOID(degenerate_key)`.
  * **No substring matching.** The key is a `frozenset` of TOKEN IDS (napkin 12). An answer not
    resolvable as a single admitted token at the read position is REJECTED, TYPED — and the rejected
    set is returned, because it IS the C66/C89 tokenizer seam in native coordinates.

THE JOIN THAT IS THE POINT. `sufficiency/` Tier 0 asks "is coordinate ρ sufficient for F?". Give it an
`F` that a deterministic referent authored *independently of the model* and the question becomes:
**is this internal coordinate sufficient for the CORRECT ANSWER?** Not "does it correlate with a
label." Not "does it beat a matched null." *Sufficient for a truth the model did not supply.* The
program has never been able to ask that. Gate cell 10 is that join.

Gate: `python atlas_tools/gates.py --truth-check` (12 cells, no download, seconds).
"""
from .referent import TRUTH_VOID_REASONS, TruthVoid, is_truth_void, Tokenizer, FixtureTokenizer, HFTokenizer, fixture_tokenizer, Referent, make_referent, Admission, admit, admission_census, REFERENTS, referent, source_sha_of, population_id
from .certificate import TIE_POLICY, TruthCertificate, PopulationScore, truth_certificate, certify_instance, certify_population
from .pullback import METRIC_TYPES, TruthPullback, truth_pullback, truth_coverage, truth_proxy_dose
from .corpus import EmpiricalConditional, VariationalGap, empirical_conditional, variational_floor, variational_gap, logprobs_from_logits
__all__ = ['TRUTH_VOID_REASONS', 'TruthVoid', 'is_truth_void', 'Tokenizer', 'FixtureTokenizer', 'HFTokenizer', 'fixture_tokenizer', 'Referent', 'make_referent', 'Admission', 'admit', 'admission_census', 'REFERENTS', 'referent', 'source_sha_of', 'population_id', 'TIE_POLICY', 'TruthCertificate', 'PopulationScore', 'truth_certificate', 'certify_instance', 'certify_population', 'METRIC_TYPES', 'TruthPullback', 'truth_pullback', 'truth_coverage', 'truth_proxy_dose', 'EmpiricalConditional', 'VariationalGap', 'empirical_conditional', 'variational_floor', 'variational_gap', 'logprobs_from_logits']
