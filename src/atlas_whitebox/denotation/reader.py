"""denotation/reader.py — REFERENCE RECOVERY: thin callers over the `semantics/` residue machinery.

No new evidence surface (KERNEL.md extension criterion clause (i): weights + recon outputs only). The
reader is the C72 semantic-beyond-form RESIDUE (`semantics.residue_locus`) run on the plant's folded
OUTPUT image against each candidate object's token class, plus the [139]-P5 calibration layer
(`semantics.calibration_band` / `relative_residue`, napkin rule 30). The DENOTATION verdict is a
comparison the residue reader already supports: which object CLASS the symbol's image separates
(beyond form), and whether that recovered reference FLIPS with the context.

  recover_reference   — one occurrence's image → {z_A, z_B, recovered, resolved}: residue_locus vs the
                        A-class AND the B-class; `recovered` = the class with the larger z_bar;
                        `resolved` = exactly one clears the absolute K (a clean single-referent read).
  denotation_flip     — the two occurrences (context A, context B) → {rec_A, rec_B, flip, correct}:
                        the reference recovered at each, whether it FLIPS, and whether the flip matches
                        the planted ground truth (the reference is context-resolved, not form-fixed).
  reference_band      — the calibration band from a list of on-referent `residue_locus` records
                        (random-property plants through the identical machinery) — thin
                        `semantics.calibration_band`.
  relative_reference  — one record vs the band (thin `semantics.relative_residue`): the reader is not
                        SATURATED iff the real on-referent read clears the band while a random member
                        does not.
"""
from ..semantics import residue_locus, calibration_band, relative_residue, K_EQUIV

def _visible_top(image, k=8):
    """The visible top-k the residue reader excludes from scoring (the post-diction guard) — the
    image's own top ids, exactly as `self_class_spec`/the [148] pipeline supply `top_tokens`."""
    import numpy as np
    return [int(t) for t in np.argsort(np.asarray(image))[::-1][:k]]

def score_class(image, class_tokens, token_strings, probs, *, seed0=70000, n_form=300, m_split=15, k=K_EQUIV):
    """The residue verdict of one image against one object's token CLASS — a thin `residue_locus`
    call (the folded image scored for semantic-beyond-form separation of `class_tokens`)."""
    return residue_locus(image, _visible_top(image), class_tokens, token_strings, probs, m_split=m_split, seed0=seed0, n_form=n_form, k=k)

def recover_reference(image, A_class, B_class, token_strings, probs, *, seed0=70000, n_form=300, m_split=15, k=K_EQUIV):
    """Recover WHICH object the symbol's image denotes: score the image against BOTH candidate classes
    and pick the referent whose class separates. Returns dict(recovered ∈ {"A","B"}, resolved (exactly
    one clears K), z_A, z_B, sig_A, sig_B, record_A, record_B). `recovered` is the argmax z_bar (always
    defined); `resolved` is the stronger claim (one significant-positive, the other not — a clean
    single-referent read)."""
    rA = score_class(image, A_class, token_strings, probs, seed0=seed0, n_form=n_form, m_split=m_split, k=k)
    rB = score_class(image, B_class, token_strings, probs, seed0=seed0 + 101, n_form=n_form, m_split=m_split, k=k)
    zA = float(rA['z_bar']) if not rA.get('void') else float('-inf')
    zB = float(rB['z_bar']) if not rB.get('void') else float('-inf')
    sigA = bool(not rA.get('void') and rA['significant_positive'])
    sigB = bool(not rB.get('void') and rB['significant_positive'])
    recovered = 'A' if zA >= zB else 'B'
    resolved = bool(sigA != sigB)
    return dict(recovered=recovered, resolved=resolved, z_A=zA, z_B=zB, sig_A=sigA, sig_B=sigB, record_A=rA, record_B=rB)

def denotation_flip(model, spec, *, seed0=70000, n_form=300, m_split=15, k=K_EQUIV):
    """Recover the reference at BOTH occurrences (context A, context B) and test the FLIP. Returns
    dict(rec_A, rec_B, flip, correct, resolved_both, recovery_A, recovery_B). `flip` = the recovered
    referent differs between contexts; `correct` = the flip matches the planted ground truth
    (rec_A == "A" and rec_B == "B"); `resolved_both` = each occurrence resolves to a single referent.
    A form reader (keyed on the symbol) cannot produce this — the symbol is identical; the flip is the
    denotation signature."""
    from .plant import denotation_image
    imgA = denotation_image(model, 'A')
    imgB = denotation_image(model, 'B')
    recA = recover_reference(imgA, spec['A_class'], spec['B_class'], *_ref(spec), seed0=seed0, n_form=n_form, m_split=m_split, k=k)
    recB = recover_reference(imgB, spec['A_class'], spec['B_class'], *_ref(spec), seed0=seed0, n_form=n_form, m_split=m_split, k=k)
    gt = {o['context']: o['denotes'] for o in spec['occurrences']}
    flip = bool(recA['recovered'] != recB['recovered'])
    correct = bool(recA['recovered'] == gt['A'] and recB['recovered'] == gt['B'])
    return dict(rec_A=recA['recovered'], rec_B=recB['recovered'], flip=flip, correct=correct, resolved_both=bool(recA['resolved'] and recB['resolved']), recovery_A=recA, recovery_B=recB)

def _ref(spec):
    """(token_strings, probs) for a spec — resolved lazily so the reader stays model-free at import."""
    from .plant import vocab_reference
    return vocab_reference()

def reference_band(cal_records):
    """The [139]-P5 calibration band from on-referent `residue_locus` records of random-property plants
    (thin `semantics.calibration_band`; napkin rule 30 — the class that catches saturation)."""
    return calibration_band(cal_records)

def relative_reference(record, band, alpha=0.05):
    """One on-referent record vs the calibration band (thin `semantics.relative_residue`, the add-one
    exact rank p + the napkin-20b reachability guard). `relative_positive` True ⟺ the recovered
    reference clears the random-component band — the reader is not saturated."""
    return relative_residue(record, band, alpha=alpha)
