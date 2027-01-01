"""ledger/train.py — the endpoint-ledger trainers, optima, and certificates.

Provenance (the s35→s36 engine lift, 2026-07-13): the R0 table pieces are VERBATIM lifts from
atlas-whitebox `experiments/213-endpoint-ledger/probe_burn_213.py` (softmax_rows / center_rows /
counts_from_corpus / table_twin / table_sgd / corpus_nll); the R1 factored pieces are VERBATIM lifts
from `experiments/215-capacity-implicit-bias/probe_burn_215.py` (init_factored / factored_loss_grads /
factored_gd / factored_sgd); the shape parameter V is passed explicitly instead of a module constant
(the only change — op order untouched, so banked-value ties stay on the producer's code path,
napkin 10). The R2 MLP pieces (one erf-GELU hidden layer; the first ladder rung where NEURONS exist)
are NEW code, gated here before first scientific use. The margin fan is an ADDITIVE IDENTITY
(sum == margin by construction, residual → 0), the drawer's native-discipline read.

Type note (matches the operation-typed command matrix): these are TRAINERS and pure-array
derivations on declared toy substrates — instrument machinery for the derivation ladder
([213]→[216], lane R0–R4), not model-evidence reads.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
try:
    _erf = _wb_from_optional_one('scipy.special', 'erf', extra='symbolic')
except Exception:
    from math import erf as _m_erf
    _erf = np.vectorize(_m_erf)

def softmax_rows(W):
    z = W - W.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def center_rows(W):
    return W - W.mean(axis=1, keepdims=True)

def counts_from_corpus(corpus, V):
    """Bigram count table C[x, y] over all adjacent pairs of every corpus row."""
    x = corpus[:, :-1].ravel()
    y = corpus[:, 1:].ravel()
    C = np.zeros((V, V), np.float64)
    np.add.at(C, (x, y), 1.0)
    return (C, x, y)

def mle_floor(C):
    """The MLE/entropy floor: min achievable corpus NLL (the §3b stationarity target)."""
    n_x = C.sum(axis=1)
    P_emp = np.divide(C, n_x[:, None], out=np.zeros_like(C), where=n_x[:, None] > 0)
    with np.errstate(divide='ignore'):
        lp = np.where(C > 0, np.log(P_emp), 0.0)
    return float(-(C * lp).sum() / C.sum())

def corpus_nll(W, corpus):
    """Mean corpus NLL of a logit table W (log-sum-exp stabilized)."""
    C, _, _ = counts_from_corpus(corpus, W.shape[0])
    logp = W - W.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    return float(-(C * logp).sum() / C.sum())

def table_twin(C, steps, lr, W0=None):
    """The exact deterministic full-batch twin: W <- W - lr * (n_x/N)(p_model - P_emp)."""
    n_x = C.sum(axis=1)
    N = C.sum()
    P_emp = np.divide(C, n_x[:, None], out=np.zeros_like(C), where=n_x[:, None] > 0)
    W = np.zeros(C.shape, np.float64) if W0 is None else W0.copy()
    scale = (n_x / N)[:, None]
    for _ in range(steps):
        W -= lr * scale * (softmax_rows(W) - P_emp)
    return W

def table_sgd(corpus, V, steps, lr, batch, seed, W0=None):
    """Minibatch SGD on the table, sequence-row batches (the recipe's batch shape), deterministic."""
    rng = np.random.default_rng(seed)
    W = np.zeros((V, V), np.float64) if W0 is None else W0.copy()
    n_rows = corpus.shape[0]
    for _ in range(steps):
        rows = rng.integers(0, n_rows, size=batch)
        xb = corpus[rows, :-1].ravel()
        yb = corpus[rows, 1:].ravel()
        Cb = np.zeros((V, V), np.float64)
        np.add.at(Cb, (xb, yb), 1.0)
        nb = Cb.sum(axis=1)
        Pb = np.divide(Cb, nb[:, None], out=np.zeros_like(Cb), where=nb[:, None] > 0)
        scale = (nb / xb.size)[:, None]
        W -= lr * scale * (softmax_rows(W) - Pb)
    return W

def init_factored(seed, V, d, scale=0.1):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((V, d)) * scale, rng.standard_normal((d, V)) * scale)

def factored_loss_grads(E, U, C, n_x, N, P_emp):
    Z = E @ U
    p = softmax_rows(Z)
    w = (n_x / N)[:, None]
    G = w * (p - P_emp)
    logp = Z - Z.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    L = float(-(C * logp).sum() / N)
    return (L, G @ U.T, E.T @ G)

def factored_gd(E, U, steps, lr, C, n_x, N, P_emp, log_every=None):
    hist = []
    for t in range(steps):
        L, dE, dU = factored_loss_grads(E, U, C, n_x, N, P_emp)
        if log_every and t % log_every == 0:
            hist.append(L)
        E = E - lr * dE
        U = U - lr * dU
    L, dE, dU = factored_loss_grads(E, U, C, n_x, N, P_emp)
    gnorm = float(np.sqrt((dE ** 2).sum() + (dU ** 2).sum()))
    return (E, U, L, gnorm, hist)

def factored_sgd(E, U, steps, lr, batch, seed, corpus, V):
    rng = np.random.default_rng(seed)
    n_rows = corpus.shape[0]
    for _ in range(steps):
        rows = rng.integers(0, n_rows, size=batch)
        xb = corpus[rows, :-1].ravel()
        yb = corpus[rows, 1:].ravel()
        Cb = np.zeros((V, V))
        np.add.at(Cb, (xb, yb), 1.0)
        nb = Cb.sum(axis=1)
        Pb = np.divide(Cb, nb[:, None], out=np.zeros_like(Cb), where=nb[:, None] > 0)
        Z = E @ U
        p = softmax_rows(Z)
        G = (nb / xb.size)[:, None] * (p - Pb)
        E = E - lr * (G @ U.T)
        U = U - lr * (E.T @ G)
    return (E, U)

def _factored_sgd_taped_step(E, U, lr, corpus, V, rows):
    """One `factored_sgd` step for a GIVEN `rows` draw — the loop body of `factored_sgd` (train.py) copied
    VERBATIM with only the `rng.integers` draw lifted to the caller. Same ops, same order, so it is the
    byte-identical code path (napkin 10): the RNG producer and the from-tape replay share this exact
    arithmetic and therefore tie at 0.0."""
    xb = corpus[rows, :-1].ravel()
    yb = corpus[rows, 1:].ravel()
    Cb = np.zeros((V, V))
    np.add.at(Cb, (xb, yb), 1.0)
    nb = Cb.sum(axis=1)
    Pb = np.divide(Cb, nb[:, None], out=np.zeros_like(Cb), where=nb[:, None] > 0)
    Z = E @ U
    p = softmax_rows(Z)
    G = (nb / xb.size)[:, None] * (p - Pb)
    E = E - lr * (G @ U.T)
    U = U - lr * (E.T @ G)
    return (E, U)

def _thread_config():
    """OMP/MKL/OpenBLAS env + torch intra-op thread counts (napkin 4) — recorded beside every taped
    artifact so a cross-session endpoint tie is a SAME-config determinism assertion, not a cross-config
    gamble (fp reduction order is thread-config-local; the draws themselves are thread-invariant)."""
    import os
    cfg = {k: os.environ.get(k, 'unset') for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    try:
        torch = _wb_import_optional('torch', extra='torch')
        cfg['torch_threads'] = int(torch.get_num_threads())
    except Exception:
        cfg['torch_threads'] = 'n/a'
    return cfg

def _tape_sha256(tape):
    """SHA-256 over the draw tape — its artifact identity (§4). Shape-tagged then int64 little-endian
    bytes, so a truncated tape digests differently from its own prefix and a single changed draw flips
    the digest. Computed identically at produce- and verify-time (same host; the `weights_hash` native
    `tobytes()` convention, genesis.py)."""
    import hashlib
    t = np.ascontiguousarray(np.asarray(tape, dtype=np.int64))
    h = hashlib.sha256()
    h.update(repr(t.shape).encode())
    h.update(t.tobytes())
    return h.hexdigest()

def factored_sgd_taped(E, U, steps, lr, batch, seed, corpus, V, *, checkpoints=None):
    """Byte-faithful, TAPE-RECORDING extension of `factored_sgd` — the s45 R1-noise run engine
    (PREREG_FACTORED_SGD_NOISE_S45 §4). Op order UNTOUCHED (draws lifted into `_factored_sgd_taped_step`),
    so on the same (init, corpus, seed, thread config) the endpoint ties `factored_sgd` at exactly 0.0
    (a gate P0; napkin 10). It ADDS ONLY: (a) the per-step `rows` draws recorded into a [steps, batch]
    tape (τ ∈ χ — the stochastic program made DECLARED, FM §1); (b) PRE-update (E_t, U_t) snapshots at
    each step in `checkpoints` (genesis.py's checkpoint discipline — snapshot t == θ_t, the state after t
    updates; `steps` itself snapshots the final θ_T). Returns
    (E, U, {"tape", "tape_sha256", "snapshots", "seed", "steps", "batch", "thread_config"}). Replay the
    tape with `factored_sgd_replay` (no RNG); check it with `verify_tape`."""
    steps, batch = (int(steps), int(batch))
    rng = np.random.default_rng(seed)
    n_rows = corpus.shape[0]
    want = set() if checkpoints is None else {int(s) for s in checkpoints}
    tape = np.empty((steps, batch), dtype=np.int64)
    snapshots = {}
    for step in range(steps):
        if step in want:
            snapshots[step] = (E.copy(), U.copy())
        rows = rng.integers(0, n_rows, size=batch)
        tape[step] = rows
        E, U = _factored_sgd_taped_step(E, U, lr, corpus, V, rows)
    if steps in want:
        snapshots[steps] = (E.copy(), U.copy())
    return (E, U, {'tape': tape, 'tape_sha256': _tape_sha256(tape), 'snapshots': snapshots, 'seed': int(seed), 'steps': steps, 'batch': batch, 'thread_config': _thread_config()})

def factored_sgd_replay(E, U, lr, corpus, V, tape, *, checkpoints=None):
    """Replay a `factored_sgd_taped` trajectory FROM ITS TAPE, with NO RNG (τ ∈ χ — the DECLARED program,
    FM §1). Each step reads its `rows` from `tape` instead of drawing them, running the same
    `_factored_sgd_taped_step` op order, so it reproduces the producer's endpoint AND snapshots at exactly
    0.0 (napkin 10). `steps`/`batch` are taken from `tape.shape`. Returns
    (E, U, {"snapshots": {t:(E_t,U_t)}, "tape_sha256"})."""
    tape = np.asarray(tape, dtype=np.int64)
    steps = int(tape.shape[0])
    want = set() if checkpoints is None else {int(s) for s in checkpoints}
    snapshots = {}
    for step in range(steps):
        if step in want:
            snapshots[step] = (E.copy(), U.copy())
        E, U = _factored_sgd_taped_step(E, U, lr, corpus, V, tape[step])
    if steps in want:
        snapshots[steps] = (E.copy(), U.copy())
    return (E, U, {'snapshots': snapshots, 'tape_sha256': _tape_sha256(tape)})

def verify_tape(tape, seed, steps, batch, n_rows, *, expected_sha256=None):
    """Typed integrity check for a `factored_sgd_taped` draw tape (τ ∈ χ — the DECLARED program). Re-derives
    the canonical draws from `seed` (`default_rng(seed).integers`, thread-invariant — napkin 4) and compares
    byte-for-byte. Every failure mode is a TYPED refusal, not a numeric drift (napkin 20c); each reason is
    exercised by its own gate cell (napkin 0e):
      TAPE_MALFORMED     not 2-D, or the batch width != `batch`
      TAPE_TRUNCATED     fewer recorded steps than the declared `steps`
      TAPE_TAMPERED      right shape, but >= 1 draw disagrees with the seed re-derivation
      TAPE_SHA_MISMATCH  draws match the seed, but `expected_sha256` disagrees (committed identity)
    Public fields present on EVERY return (asserted by the gate, napkin 20c): status, void_reason, n_steps,
    n_mismatch, sha256, sha_ok."""
    steps, batch, n_rows = (int(steps), int(batch), int(n_rows))
    arr = np.asarray(tape)
    base = {'status': 'VOID', 'n_steps': None, 'n_mismatch': None, 'sha256': None, 'sha_ok': None}
    if arr.ndim != 2 or arr.shape[1] != batch:
        return {**base, 'void_reason': 'TAPE_MALFORMED', 'n_steps': int(arr.shape[0]) if arr.ndim >= 1 else None}
    if arr.shape[0] != steps:
        return {**base, 'void_reason': 'TAPE_TRUNCATED', 'n_steps': int(arr.shape[0])}
    rng = np.random.default_rng(int(seed))
    canonical = np.empty((steps, batch), dtype=np.int64)
    for step in range(steps):
        canonical[step] = rng.integers(0, n_rows, size=batch)
    arr64 = np.asarray(arr, dtype=np.int64)
    n_mismatch = int((arr64 != canonical).sum())
    sha = _tape_sha256(arr64)
    if n_mismatch > 0:
        sha_ok = None if expected_sha256 is None else sha == expected_sha256
        return {**base, 'void_reason': 'TAPE_TAMPERED', 'n_steps': steps, 'n_mismatch': n_mismatch, 'sha256': sha, 'sha_ok': sha_ok}
    if expected_sha256 is not None and sha != expected_sha256:
        return {**base, 'void_reason': 'TAPE_SHA_MISMATCH', 'n_steps': steps, 'n_mismatch': 0, 'sha256': sha, 'sha_ok': False}
    return {'status': 'OK', 'void_reason': None, 'n_steps': steps, 'n_mismatch': 0, 'sha256': sha, 'sha_ok': True if expected_sha256 is not None else None}

def gelu(a):
    """The exact erf GELU (the engine's gpt2-gelu convention): a * Phi(a)."""
    return a * 0.5 * (1.0 + _erf(a / np.sqrt(2.0)))

def gelu_prime(a):
    """d/da [a * Phi(a)] = Phi(a) + a * phi(a)."""
    return 0.5 * (1.0 + _erf(a / np.sqrt(2.0))) + a * np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)

def init_mlp(seed, V, H, scale=0.1):
    """Same rng draw order as init_factored, so seed blocks stay comparable across rungs."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((V, H)) * scale, rng.standard_normal((H, V)) * scale)

def mlp_logits(E, U):
    """Z[x] = gelu(E[x]) @ U — the R2 forward on one-hot contexts (h = the neuron activations)."""
    return gelu(E) @ U

def mlp_loss_grads(E, U, C, n_x, N, P_emp):
    """Closed-form loss + gradients: dL/dU = h^T G; dL/dE = (G U^T) ⊙ gelu'(E)."""
    h = gelu(E)
    Z = h @ U
    p = softmax_rows(Z)
    w = (n_x / N)[:, None]
    G = w * (p - P_emp)
    logp = Z - Z.max(axis=1, keepdims=True)
    logp = logp - np.log(np.exp(logp).sum(axis=1, keepdims=True))
    L = float(-(C * logp).sum() / N)
    return (L, G @ U.T * gelu_prime(E), h.T @ G)

def mlp_gd(E, U, steps, lr, C, n_x, N, P_emp, log_every=None):
    hist = []
    for t in range(steps):
        L, dE, dU = mlp_loss_grads(E, U, C, n_x, N, P_emp)
        if log_every and t % log_every == 0:
            hist.append(L)
        E = E - lr * dE
        U = U - lr * dU
    L, dE, dU = mlp_loss_grads(E, U, C, n_x, N, P_emp)
    gnorm = float(np.sqrt((dE ** 2).sum() + (dU ** 2).sum()))
    return (E, U, L, gnorm, hist)

def mlp_sgd(E, U, steps, lr, batch, seed, corpus, V):
    rng = np.random.default_rng(seed)
    n_rows = corpus.shape[0]
    for _ in range(steps):
        rows = rng.integers(0, n_rows, size=batch)
        xb = corpus[rows, :-1].ravel()
        yb = corpus[rows, 1:].ravel()
        Cb = np.zeros((V, V))
        np.add.at(Cb, (xb, yb), 1.0)
        nb = Cb.sum(axis=1)
        Pb = np.divide(Cb, nb[:, None], out=np.zeros_like(Cb), where=nb[:, None] > 0)
        h = gelu(E)
        Z = h @ U
        p = softmax_rows(Z)
        G = (nb / xb.size)[:, None] * (p - Pb)
        E = E - lr * (G @ U.T * gelu_prime(E))
        U = U - lr * (h.T @ G)
    return (E, U)

def mlp_margin_fan(E, U, x, a, b):
    """The exact per-neuron fan of the (a − b) margin at context x:
    c_j = h_j(x) * (U[j, a] − U[j, b]);  sum_j c_j == margin (bias-free — no const term)."""
    h = gelu(E[x])
    c = h * (U[:, a] - U[:, b])
    margin = float(gelu(E[x]) @ (U[:, a] - U[:, b]))
    return (c, margin)

def participation_ratio(c):
    """Effective committee size of a contribution vector: (Σ|c|)² / Σc² (k equal carriers → k)."""
    c = np.asarray(c, np.float64)
    s2 = float((c ** 2).sum())
    if s2 == 0.0:
        return 0.0
    return float(np.abs(c).sum() ** 2 / s2)

def certified_cell(kind, seed_or_W0, d_or_H, C, n_x, N, P_emp, T, lr, margin_idx=None, cert_frac=0.9, stats=None):
    """One certified optimum with loss + margin tail certificates ([216]'s form).
    kind ∈ {'factored', 'mlp'}; margin_idx = (x, a, b) for the science coordinate.
    Runs cert_frac·T then the remainder; returns the record + final params.
    stats: optional callable (E, U) → {name: float} evaluated at BOTH checkpoints —
    each extra read gets its OWN tail certificate |stats(0.9T) − stats(T)|
    (rec['stats_cert'/'stats_final'/'stats_tail']); the [217] PR certificate's home."""
    if kind == 'factored':
        init, gd = (init_factored, factored_gd)

        def marg(E, U):
            z = E[margin_idx[0]] @ U
            return float(z[margin_idx[1]] - z[margin_idx[2]])
    elif kind == 'mlp':
        init, gd = (init_mlp, mlp_gd)

        def marg(E, U):
            z = gelu(E[margin_idx[0]]) @ U
            return float(z[margin_idx[1]] - z[margin_idx[2]])
    else:
        raise ValueError(f'unknown kind {kind!r}')
    V = C.shape[0]
    E, U = init(seed_or_W0, V, d_or_H)
    T1 = int(round(cert_frac * T))
    E, U, L1, _, _ = gd(E, U, T1, lr, C, n_x, N, P_emp)
    m1 = marg(E, U)
    s1 = stats(E, U) if stats is not None else None
    E, U, L2, g, _ = gd(E, U, T - T1, lr, C, n_x, N, P_emp)
    m2 = marg(E, U)
    rec = {'kind': kind, 'cap': d_or_H, 'init': seed_or_W0, 'L': L2, 'gnorm': g, 'loss_tail': L1 - L2, 'margin': m2, 'margin_tail': abs(m1 - m2)}
    if stats is not None:
        s2 = stats(E, U)
        rec['stats_cert'] = s1
        rec['stats_final'] = s2
        rec['stats_tail'] = {k: abs(s2[k] - s1[k]) for k in s2}
    return (rec, E, U)
