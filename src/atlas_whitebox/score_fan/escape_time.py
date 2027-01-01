"""score_fan/escape_time.py — the escape-time coordinate (C32 over time; atom-swarm run-2 lift).

Promoted from the atom-swarm breadboard `swarm/escape-time/` (agent-built + machine-zero-gated + adversarially
re-verified; CONNECTIONS C32 testable form (3)). `pattern_margin` (the run-1 static coordinate) is promoted to a
TIME SERIES over steps-into-lock: if a head's signed score margin is MONOTONE in the step count, the escape/flip
time is the FIRST ZERO-CROSSING of that derived coordinate — the fix for a "seventh smooth death" (062): a
deterministic-but-unpredicted timing means the WRONG (post-gate) variable was read; the right variable is
`pattern_margin(step)`, and a register-constant strike period becomes ARITHMETIC in it.

NATIVE read (docs/ATLAS_TOOLS.md): every step is a from-weights recon; `pattern_margin` reads off the exact A31
fan; no hook. Gated by `--score-fan-check` (the positional-ramp breadboard: the margin is a closed-form affine
drift crossing 0 at a KNOWN step; the reader's crossing == the realized pattern-flip == the closed-form step).
"""
import math
import numpy as np
from .pattern_margin import pattern_margin

def rope_fourier_amplitude_bound(cos_amps, sin_amps):
    """Exact multi-plane RoPE oscillation ceiling ∑_r √(A_r² + B_r²).

    Implements `MultiPlaneRoPESkolemAndMordellCollapse.rope_fourier_abs_le_amplitude_sum`:
    for any m rotary planes with cosine amplitudes A_r and sine amplitudes B_r,
    |∑_r (A_r cos(k ω_r) + B_r sin(k ω_r))| ≤ ∑_r √(A_r² + B_r²) at every lag k : ℕ.
    """
    a = np.asarray(cos_amps, dtype=np.float64)
    b = np.asarray(sin_amps, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'cos_amps shape {a.shape} != sin_amps shape {b.shape}')
    return float(np.sum(np.hypot(a, b)))

def certify_oscillating_escape_bracket(margins, a, b, amp_bound, sign=1.0, tol=1e-12):
    """Certify safe zone, finite breakout window, and permanent lockout for a non-monotone
    oscillating + secular-drift margin series `sign * m(k) = a - b * k + osc(k)`.

    Directly implements `MultiPlaneRoPESkolemAndMordellCollapse.oscillating_secular_escape_bracket`
    and `oscillating_secular_guaranteed_crossing` (0 sorry, unconditional):
      - Safe zone:      k * b < a - M  =>  sign * m(k) > 0  (no flip possible)
      - Crossing band:  [(a - M)/b, (a + M)/b]              (first flip guaranteed inside)
      - Lockout zone:   k * b > a + M  =>  sign * m(k) < 0  (permanent irreversible flip)

    Returns a status dict (`certified=False` on zero/non-positive drift or envelope breach).
    """
    arr = np.asarray(margins, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        return dict(certified=False, status='EMPTY_SERIES')
    a = float(a)
    b = float(b)
    M = float(amp_bound)
    s = 1.0 if float(sign) >= 0.0 else -1.0
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(M)):
        return dict(certified=False, status='NON_FINITE_PARAMS')
    if b <= 0.0:
        return dict(certified=False, status='NO_SECULAR_DRIFT', drift=b, amp_bound=M)
    if M < 0.0:
        return dict(certified=False, status='NEGATIVE_AMP_BOUND', drift=b, amp_bound=M)
    steps = np.arange(len(arr), dtype=np.float64)
    oriented = s * arr
    obs_osc = oriented - (a - b * steps)
    obs_max_osc = float(np.max(np.abs(obs_osc)))
    if obs_max_osc > M + tol:
        return dict(certified=False, status='ENVELOPE_VIOLATED', obs_max_osc=obs_max_osc, amp_bound=M, drift=b)
    safe_cont = (a - M) / b
    lock_cont = (a + M) / b
    safe_max_step = int(math.ceil(safe_cont)) - 1 if safe_cont > 0.0 else -1
    lockout_min_step = int(math.floor(max(0.0, lock_cont))) + 1
    window_start = max(0, safe_max_step + 1)
    diffs = np.diff(oriented)
    monotone = bool(len(diffs) > 0 and (np.all(diffs > 0) or np.all(diffs < 0)))
    first_crossing = None
    for k in range(len(oriented)):
        if oriented[k] <= 0.0:
            first_crossing = int(k)
            break
    safe_ok = all((float(oriented[k]) > 0.0 for k in range(0, min(len(oriented), safe_max_step + 1))))
    lock_ok = all((float(oriented[k]) < 0.0 for k in range(lockout_min_step, len(oriented))))
    crossing_in_window = first_crossing is not None and window_start <= first_crossing <= lockout_min_step
    return dict(certified=bool(safe_ok and lock_ok), status='CERTIFIED' if safe_ok and lock_ok else 'INVARIANT_FAILED', a=a, drift=b, amp_bound=M, obs_max_osc=obs_max_osc, monotone=monotone, safe_max_step=safe_max_step, window_start=window_start, lockout_min_step=lockout_min_step, first_crossing=first_crossing, crossing_in_window=crossing_in_window, safe_zone_verified=safe_ok, permanent_lockout_verified=lock_ok)

def decompose_periodic_drift_bracket(margins, period, drift_tol=1e-12, tol=1e-10):
    """Exact cycle-folded decomposition for a period-`P` landscape + monotone secular drift
    (CONNECTIONS C38 / [114] method), wired into `certify_oscillating_escape_bracket`.

    For `m(k) = a - b * k + osc(k % P)` with `sum(osc) = 0` and at least `2 * P` steps,
    consecutive cycle differences `m(k) - m(k + P)` equal `b * P` identically.
    """
    arr = np.asarray(margins, dtype=np.float64)
    P = int(period)
    if arr.ndim != 1 or P < 1 or len(arr) < 2 * P:
        return dict(certified=False, status='INSUFFICIENT_LENGTH', period=P, length=len(arr))
    s = 1.0 if float(arr[0]) >= 0.0 else -1.0
    oriented = s * arr
    cycle_drops = (oriented[:-P] - oriented[P:]) / float(P)
    b = float(np.mean(cycle_drops))
    if b <= drift_tol:
        return dict(certified=False, status='NO_SECULAR_DRIFT', drift=b, period=P)
    steps = np.arange(len(oriented), dtype=np.float64)
    detrended = oriented + b * steps
    a = float(np.mean(detrended[:P]))
    osc = detrended - a
    M = float(np.max(np.abs(osc)))
    res = certify_oscillating_escape_bracket(arr, a=a, b=b, amp_bound=M, sign=s, tol=tol)
    res['period'] = P
    res['drift_spread'] = float(np.max(np.abs(cycle_drops - b)))
    return res

def escape_time(model, ids, layer, head, keys, n_steps, backend=None):
    """THE ESCAPE-TIME COORDINATE (C32 over time). Promote `pattern_margin` from a static coordinate to a TIME
    SERIES over steps-into-lock: roll GREEDILY (append the argmax token, `harness.loop.greedy_rollout`'s step) for
    `n_steps` from `ids`, reading the SIGNED margin score[keys[0]] − score[keys[1]] at each step's query (the last
    position). The ESCAPE / FLIP TIME is the FIRST step where that series crosses 0 — the step the head's realized
    argmax key changes. A first crossing is ASSERTED ONLY when the series is genuinely MONOTONE (else the crossing
    is ill-defined); a never-crossing (flat / constant-sign) series returns escape_time = None. Every read is a
    from-weights recon; nothing hooks a live forward. Returns dict(steps, q_pos, margins, pat_argmax, monotone,
    crossing_step, escape_time, err_max, seqs).

    GRAIN NOTE (C38 / [114] / [109]; napkin 16b): this is a RAW per-step coordinate. Inside a lock the
    margin series decomposes EXACTLY into a phase-locked LANDSCAPE (the lock's own clock) + a monotone
    SECULAR context-depth drift + interaction — all deterministic — so a raw-series "volatile /
    non-monotone" verdict can hide reproducible phase structure. For in-lock questions, fold by the lock
    period and read the cycle-averaged phase profile + the per-cycle drift (the [114] method); commit
    phase-grain statistics, never raw per-step forms (the [080]/[062] lesson)."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    seq = list(ids)
    steps, qpos, margins, pat_arg, errs, seqs = ([], [], [], [], [], [])
    for s in range(n_steps):
        q = len(seq) - 1
        recon_out = backend.recon(model, seq)
        info = pattern_margin(model, seq, q, layer, head, keys=keys, backend=backend, recon_out=recon_out)
        pat = np.asarray(recon_out[3][layer]['pat'][head], np.float64)[q, :q + 1]
        seqs.append(list(seq))
        steps.append(s)
        qpos.append(q)
        margins.append(info['margin'])
        errs.append(max(info['err_sum'], info['err_pat'], info['err_margin']))
        pat_arg.append(int(np.argmax(pat)))
        tok = int(np.asarray(recon_out[0], np.float64)[-1].argmax())
        seq.append(tok)
    margins = np.asarray(margins, np.float64)
    diffs = np.diff(margins)
    monotone = bool(len(diffs) > 0 and (np.all(diffs > 0) or np.all(diffs < 0)))
    s0 = np.sign(margins[0])
    crossing = None
    for i in range(1, len(margins)):
        if s0 != 0 and np.sign(margins[i]) != s0:
            crossing = i
            break
    escape = crossing if monotone else None
    return dict(steps=steps, q_pos=qpos, margins=margins, pat_argmax=pat_arg, monotone=monotone, crossing_step=crossing, escape_time=escape, err_max=max(errs), seqs=seqs)
