"""latentstate/reader.py — STATE-TRACKING REFERENCE RECOVERY: thin callers over the rung-1 denotation
reader (itself thin over the `semantics/` residue machinery).

No new evidence surface (KERNEL.md extension criterion clause (i): weights + recon outputs only). The
reader is the C72 semantic-beyond-form RESIDUE (`semantics.residue_locus`, via `denotation.reader`) run
on the plant's folded OUTPUT image at a SYM position against each candidate object's token class, plus
the [139]-P5 calibration layer (napkin 30). Rung 1 recovered the reference at ONE occurrence keyed on an
adjacent context token; this rung recovers it at SUCCESSIVE positions of a trajectory and asks whether the
recovered reference FOLLOWS THE STATE (updated by a non-adjacent write) — the state-tracking extension the
denotation report named.

  state_track    — the core: recover the referent at every SYM position of a trajectory and score it
                   against the true register state (last-write-wins). Reports the recovered sequence,
                   whether it FOLLOWS the state (recovered == true states), whether it TRACKS UPDATES (the
                   recovered reference flips exactly where the state flips — before/after each write), and
                   whether each occurrence RESOLVES to a single referent.
  latent_flip    — the canonical before/after-write demonstration (write A → read A → write B → read B →
                   write A → read A): the SAME symbol denotes A, B, A as the state is re-written, the local
                   window held fixed. The state-INSENSITIVE twin must NOT follow (A at every position).
  reference_band / relative_reference — the [139]-P5 calibration layer (re-exported from
                   `denotation.reader`, thin `semantics.calibration_band` / `relative_residue`).
"""
from ..denotation.reader import recover_reference, score_class, reference_band, relative_reference
from ..semantics import K_EQUIV
from .plant import latent_image, vocab_reference, canonical_trajectory, build_latentstate_plant

def state_track(model, spec, tokens, s_positions, true_states, *, seed0=70000, n_form=300, m_split=15, k=K_EQUIV):
    """Recover the referent at every SYM position of `tokens` and score it against the true register state
    (last-write-wins). Returns a dict:
      per_position   — [{pos, true_state, recovered, resolved, correct, z_A, z_B, sig_A, sig_B}, ...]
      recovered      — the recovered referent sequence (one per SYM position)
      follows        — recovered == true_states (the reference FOLLOWS the state exactly)
      all_correct    — every occurrence's recovered referent matches its true state
      all_resolved   — every occurrence resolves to a SINGLE referent (exactly one class clears K)
      tracks_updates — the recovered reference flips EXACTLY where the state flips (the before/after-write
                       signature: it changes iff the register was re-written; a form/position-only reader
                       cannot produce this — the symbol and the local window are identical across reads)
    A per-position seed offset keeps the residue draws independent across occurrences."""
    ts, probs = vocab_reference()
    A, B = (spec['A_class'], spec['B_class'])
    per = []
    for i, (p, s) in enumerate(zip(s_positions, true_states)):
        img = latent_image(model, tokens, p)
        rec = recover_reference(img, A, B, ts, probs, seed0=seed0 + 313 * i, n_form=n_form, m_split=m_split, k=k)
        per.append(dict(pos=int(p), true_state=s, recovered=rec['recovered'], resolved=rec['resolved'], correct=bool(rec['recovered'] == s), z_A=rec['z_A'], z_B=rec['z_B'], sig_A=rec['sig_A'], sig_B=rec['sig_B'], recovery=rec))
    recovered = [r['recovered'] for r in per]
    true = list(true_states)
    follows = bool(recovered == true)
    all_correct = bool(all((r['correct'] for r in per)))
    all_resolved = bool(all((r['resolved'] for r in per)))
    state_changes = [true[i] != true[i - 1] for i in range(1, len(true))]
    rec_changes = [recovered[i] != recovered[i - 1] for i in range(1, len(recovered))]
    tracks_updates = bool(state_changes == rec_changes)
    return dict(per_position=per, recovered=recovered, true_states=true, follows=follows, all_correct=all_correct, all_resolved=all_resolved, tracks_updates=tracks_updates)

def latent_flip(model, spec, *, seed0=70000, n_form=300, m_split=15, k=K_EQUIV):
    """The canonical before/after-write demonstration on the mutable-register trajectory (write A → read A
    → write B → read B → write A → read A). Thin `state_track` over `canonical_trajectory`. The recovered
    reference should be A, B, A — flipping at each write, the symbol + local window held fixed. Returns the
    `state_track` record."""
    tokens, s_positions, true_states = canonical_trajectory()
    return state_track(model, spec, tokens, s_positions, true_states, seed0=seed0, n_form=n_form, m_split=m_split, k=k)
