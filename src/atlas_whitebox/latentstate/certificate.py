"""latentstate/certificate.py — THE STATE-CONDITIONED DISTRIBUTION CERTIFICATE (the second grade the
Codex adoption demands: a KL certificate against an EXACT state-conditioned law, stronger than a binary
argmax test).

This is the truth-distribution certificate (`certify/truthcert.py`) made STATE-CONDITIONED. truthcert's
truth is a first-order Markov law indexed by the LAST TOKEN (P[c]); here the truth is indexed by the
HIDDEN REGISTER STATE (P_state[z]), because the same symbol token in different states denotes different
objects. The statistic, band, and skill are the SAME closed forms as truthcert (napkin 5: the KL/band
math is copied, not re-derived) — only the conditioning changes.

THE STATISTIC (declared, exact per context — no asymptotics). At a scored SYM position with true register
state z, let p = P_state[z] (the exact state-conditioned target law, > 0 everywhere via eps) and
q = softmax(model logits[:V]) the model's emission (a NATIVE read — recon logits sliced to the class
vocab). Then, exactly as truthcert:
    CE_t = −Σ_j p_j ln q_j ;  H_t = −Σ_j p_j ln p_j ;  KL_t = CE_t − H_t = Σ_j p_j ln(p_j/q_j) ≥ 0
The certificate reports D̄ = mean_t KL_t over the scored SYM positions. Its EXACT reference band:
    ideal (q == p):     KL = 0  — realized by `oracle_logits_of` to fp64 zero.
    uniform (q = 1/V):  KL_t = ln V − H_t, mean D_uniform = ln V − mean_t H_t — realized by
                        `uniform_logits_of` to fp64 zero.
The normalized SKILL = 1 − D̄/D_uniform ∈ (−∞, 1]. The verdict thresholds are declared (tau_high/tau_low).

THE TWO REFERENCES (the HIGH/LOW pair):
  MATCHED   — each SYM position scored against the target law of its TRUE state → the plant's emission
              matches the state-correct object → skill HIGH.
  SCRAMBLED — each SYM position scored against the target law of the OPPOSITE (wrong) state → the plant's
              emission (state-correct) mismatches → skill LOW. This is the "state-scrambled / mismatched-
              law reference" that closes the rung at a stronger grade than argmax.

WHAT A CERTIFICATE LICENSES: that on the scored SYM positions of the given trajectories, the model's
state-conditioned emission sits a stated KL from the exact state-conditioned truth, between a stated exact
ideal (0) and a stated exact uniform baseline. It does NOT license anything about a different law, about
trajectories outside those scored, or about real-model behavior — the law is a synthetic two-state
transducer, and the claim is scoped to it by the banked `law_hash`. Gated by `--latentstate-check`.
"""
import numpy as np
from .plant import latent_image, STATES
_STATE_IDX = {s: i for i, s in enumerate(STATES)}

def _logrow(logits_row):
    """Numerically stable log-softmax of one logit row -> log q (sums to 1 in prob space). Copied from
    `certify.truthcert._logrow` (napkin 5)."""
    x = np.asarray(logits_row, np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))

def _state_seq(trajectories, scramble=False):
    """Flatten the trajectory family into scored contexts [(traj_idx, s_pos, state_index), ...]. With
    `scramble=True` each context's state index is FLIPPED to the opposite state (the mismatched-law
    reference — for a two-state register, the maximal scramble). Deterministic."""
    seq = []
    for ti, tr in enumerate(trajectories):
        for sp, st in zip(tr['s_positions'], tr['states']):
            si = _STATE_IDX[st]
            if scramble:
                si = 1 - si
            seq.append((ti, int(sp), int(si)))
    return seq

def state_certificate_from_logits(P_state, state_seq, logits_of, tau_high=0.5, tau_low=0.1, protocol=None):
    """THE STATE-CONDITIONED CERTIFICATE. For every scored context (traj_idx, s_pos, state_index) obtain
    the model's emission logits row via `logits_of(traj_idx, s_pos) -> [V]`, form q = softmax(logits), and
    compare to the exact state-conditioned truth p = P_state[state_index]. Report the mean forward KL D̄
    with the EXACT reference band and the normalized skill. Returns the CLAIM OBJECT (law-agnostic here;
    the caller pins `law_hash`). `logits_of` is the ONLY model coupling. Mirrors
    `certify.truthcert.certificate_from_logits` exactly, conditioned on state rather than last token."""
    P = np.asarray(P_state, np.float64)
    V = P.shape[1]
    logP = np.log(P)
    kl_sum = ce_sum = h_sum = 0.0
    n = 0
    for ti, sp, si in state_seq:
        lg = np.asarray(logits_of(ti, sp), np.float64)
        if lg.shape != (V,):
            raise ValueError(f'logits_of returned {lg.shape}, expected {(V,)} (vocab mismatch)')
        logq = _logrow(lg)
        p = P[si]
        ce_t = float(-(p * logq).sum())
        h_t = float(-(p * logP[si]).sum())
        kl_sum += ce_t - h_t
        ce_sum += ce_t
        h_sum += h_t
        n += 1
    if n == 0:
        raise ValueError('no scored contexts (empty trajectory family)')
    d_bar = kl_sum / n
    ce_bar = ce_sum / n
    floor_emp = h_sum / n
    ln_v = float(np.log(V))
    d_uniform = ln_v - floor_emp
    skill = 1.0 - d_bar / d_uniform if d_uniform > 0 else float('nan')
    verdict = 'HIGH' if skill >= tau_high else 'LOW' if skill <= tau_low else 'INDETERMINATE'
    return {'vocab': int(V), 'statistic': 'mean_forward_kl_nats', 'conditioning': 'hidden_register_state', 'n_scored': int(n), 'value': float(d_bar), 'skill': float(skill), 'model_cross_entropy_nats': float(ce_bar), 'band': {'ideal_kl': 0.0, 'uniform_kl': float(d_uniform), 'empirical_floor_ce': float(floor_emp), 'ln_vocab': ln_v}, 'thresholds': {'tau_high': float(tau_high), 'tau_low': float(tau_low)}, 'protocol': protocol, 'verdict': verdict}

def state_certificate(model, spec, trajectories, scramble=False, tau_high=0.5, tau_low=0.1, protocol=None):
    """The state-conditioned certificate on the latent-state plant, read through the standard recon path.
    `latent_image(model, tokens, s_pos)` re-derives the emission FROM THE WEIGHTS (a read, per the one
    rule — not a hooked forward), sliced to the class vocab [:V]. `scramble=True` scores each context
    against the OPPOSITE state's law (the mismatched-law reference → LOW). Returns the claim object with
    `law_hash` pinned + the reference tag."""
    from .plant import law_hash
    P_state = np.asarray(spec['P_state'], np.float64)
    seq = _state_seq(trajectories, scramble=scramble)

    def logits_of(ti, sp):
        return latent_image(model, trajectories[ti]['tokens'], sp)
    claim = state_certificate_from_logits(P_state, seq, logits_of, tau_high=tau_high, tau_low=tau_low, protocol=protocol)
    claim['law_hash'] = law_hash(spec)
    claim['reference'] = 'scrambled_state' if scramble else 'matched_state'
    return claim

def uniform_row(V):
    """The uniform baseline logit row (flat) — softmax is 1/V, so the certificate's KL equals the exact
    `uniform_kl` band endpoint at every context (realized to fp64 zero)."""
    return np.zeros(int(V), np.float64)

def realize_band(P_state, state_seq, tau_high=0.5, tau_low=0.1):
    """Realize the EXACT band endpoints to fp64 zero (the harness exactness proof, mirroring truthcert
    cell 3). Returns (oracle_claim, uniform_claim): the ORACLE feeds ln P_state[state] at each context
    (softmax == the truth → KL 0, skill 1); the UNIFORM feeds a flat row (softmax == 1/V → KL ==
    uniform_kl, skill 0). Both computed over the SAME scored contexts as the model certificate, so the
    band is realized, not asymptotic."""
    P = np.asarray(P_state, np.float64)
    V = P.shape[1]
    logP = np.log(P)
    idx_of = {(ti, sp): si for ti, sp, si in state_seq}
    oracle = state_certificate_from_logits(P, state_seq, lambda ti, sp: logP[idx_of[ti, sp]], tau_high, tau_low)
    uniform = state_certificate_from_logits(P, state_seq, lambda ti, sp: uniform_row(V), tau_high, tau_low)
    return (oracle, uniform)
