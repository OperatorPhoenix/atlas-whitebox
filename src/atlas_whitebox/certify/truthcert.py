"""certify/truthcert.py — THE TRUTH-DISTRIBUTION CERTIFICATE (instrument-completion package 4).

The genesis drawer (`harness/genesis`) already gives a low-order source whose conditionals are EXACTLY
computable in closed form (a first-order Markov `markov_corpus`: the truth next-token law given the last
token `c` is exactly the row `P[c]`). What was missing was the last mile that turns "the model gets this
natural continuation right" into a *calibrated claim*: (1) a FROZEN, hash-verified source object so the
truth is a banked artifact, not a rebuilt recipe; (2) a HELD-OUT certificate harness that compares the
model's next-token conditional to the source's exact conditional on a declared split and reports a
DECLARED divergence statistic against an EXACT reference band; (3) the band endpoints computed exactly
(a source-matched ideal, a uniform baseline) rather than asymptotically. This module is those three.

  source_hash        the ARTIFACT IDENTITY of a source spec — sha256 over the transition tensor's raw
                     bytes + the derangement (succ/pred/noise) + a canonical meta JSON. Deterministic.
  freeze_source      bank the frozen truth distribution: np.savez_compressed(P, succ, pred, noise, pi,
                     entropy, meta, source_hash) — napkin 12b (lossless, byte-identical on reload).
  load_source        load + VERIFY the banked hash (recompute from the loaded arrays; refuse a corrupted
                     or tampered file). A hash mismatch RAISES `SourceHashError` — the loader is the gate.
  exact_conditional  the source's exact next-token law given the last token: P[last_id] [V] (> 0 all j).

  held_out_split     draw N sequences from the frozen source and INDEX-PARTITION them into a train split
                     (calibration; the trainer's only input) and a disjoint held-out eval split — a
                     declared, deterministic split protocol; the eval sequences never enter calibration.
  train_source_model a tiny LM trained ON THE TRAIN SPLIT (pins OMP/MKL/torch threads + records them and
                     the seeds + the weights hash + the source hash — napkin 4; the artifact's provenance
                     is banked, not conventional). Returns (model_fp64, provenance).

  certificate_from_logits  the core: given a `logits_of(seq)->[T,V]` producer and the held-out draws,
                     the mean forward-KL D̄ = mean_t KL(P[c_t] ‖ softmax(logits_t)) (nats) with the EXACT
                     band {ideal 0, uniform ln V − floor} + the normalized skill 1 − D̄/D_uniform + a
                     HIGH/LOW/INDETERMINATE verdict. Returns the CLAIM OBJECT (source hash, split, n,
                     statistic, value, band, verdict).
  certify            wraps a torch model through the STANDARD BACKEND RECON PATH (`backend.recon`, a
                     from-weights re-derivation — a read, not a hooked forward) as the `logits_of`.
  oracle_logits_of / uniform_logits_of  the two EXACT band endpoints as realizable predictors: the oracle
                     feeds ln P[c] as its logits, so softmax == P[c] and D̄ == 0 to machine precision; the
                     uniform predictor feeds a flat row, so D̄ == the uniform band endpoint exactly. The
                     reference band is thus not asymptotic — it is realized to fp64 zero.

THE STATISTIC (declared, exact per context — no asymptotics). At a scored position t on a held-out
sequence, let c = the last token and p = P[c] (the exact truth, > 0 everywhere via p_floor), and let
q_t = softmax(logits_t) be the model's next-token conditional (from the recon). Then
    CE_t   = −Σ_j p_j ln q_{t,j}        the model's expected next-token surprise under truth (nats)
    H_t    = −Σ_j p_j ln p_j            the truth row's own entropy (the loss floor at this context)
    KL_t   = CE_t − H_t = Σ_j p_j ln(p_j/q_{t,j}) ≥ 0     forward KL(p ‖ q_t) — the divergence statistic
The certificate reports D̄ = mean_t KL_t over the N scored held-out positions. Its EXACT reference band:
    ideal (source-matched q == p): KL = 0 at every context — realized by `oracle_logits_of` to fp64 zero.
    uniform (q = 1/V):             KL_t = ln V − H_t, mean D_uniform = ln V − (mean_t H_t) — exact given
                                   the drawn contexts; the stationary form ln V − entropy_floor is banked
                                   too. Realized by `uniform_logits_of` to fp64 zero.
The normalized SKILL = 1 − D̄/D_uniform ∈ (−∞, 1]: 1 = a source-matched model, 0 = no better than uniform,
< 0 = worse than uniform. The verdict thresholds are declared in the claim (`tau_high`/`tau_low`).

WHAT A CERTIFICATE LICENSES: that on N contexts drawn from THIS frozen source under THIS split, the model's
next-token conditional sits a stated KL from the exact truth, between a stated exact ideal and a stated
exact uniform baseline. It does NOT license anything about a different source, about contexts outside the
declared split, or about the model's behavior on natural language — the source is a synthetic low-order
Markov law, and the claim is scoped to it by the banked hash. Gated by `--truthcert-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import hashlib
import json
import os
import numpy as np
sample_corpus = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'sample_corpus', extra='optional')

class SourceHashError(RuntimeError):
    """Raised by `load_source` when the banked source hash does not match the hash recomputed from the
    loaded arrays — a corrupted, truncated, or tampered frozen source is REFUSED, never silently used."""

def _canonical_meta(meta):
    """A deterministic JSON serialization of a source spec's meta (sorted keys; numpy scalars/arrays
    coerced to native) — the same bytes whether the spec is freshly built or JSON-round-tripped on load,
    so `source_hash` is reload-invariant."""

    def _default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f'unserializable meta value of type {type(o)!r}')
    return json.dumps(meta, sort_keys=True, separators=(',', ':'), default=_default)

def source_hash(spec):
    """The ARTIFACT IDENTITY of a source spec: sha256 over the transition tensor's raw little-endian bytes
    (float64, C-contiguous), the derangement arrays succ/pred/noise (int64, when present), and the canonical
    meta JSON. Deterministic across process/reload and sensitive to any change in the truth conditionals
    (a single perturbed P entry flips the digest). The conditionals ARE `P`, so hashing `P` is hashing the
    truth."""
    h = hashlib.sha256()
    P = np.ascontiguousarray(np.asarray(spec['P'], np.float64))
    h.update(b'P')
    h.update(str(P.shape).encode())
    h.update(P.tobytes())
    for key in ('succ', 'pred', 'noise'):
        v = spec.get(key)
        if v is None:
            continue
        a = np.ascontiguousarray(np.asarray(v, np.int64))
        if a.size == 0:
            continue
        h.update(key.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    h.update(b'meta')
    h.update(_canonical_meta(spec['meta']).encode())
    return h.hexdigest()

def freeze_source(spec, path):
    """Bank the frozen truth distribution to `path` (an .npz) with `np.savez_compressed` (napkin 12b —
    lossless, arrays byte-identical on reload, smaller): the transition tensor P, the derangement
    (succ/pred/noise), the stationary law pi, the exact entropy floor, the canonical meta JSON, and the
    banked `source_hash`. Returns the hash. The frozen file IS the truth — `load_source` refuses any copy
    whose recomputed hash disagrees."""
    hsh = source_hash(spec)
    payload = dict(P=np.asarray(spec['P'], np.float64), pi=np.asarray(spec['pi'], np.float64), entropy=np.asarray(float(spec['entropy']), np.float64), meta_json=np.asarray(_canonical_meta(spec['meta'])), source_hash=np.asarray(hsh))
    for key in ('succ', 'pred', 'noise'):
        if spec.get(key) is not None:
            payload[key] = np.asarray(spec[key], np.int64)
    np.savez_compressed(path, **payload)
    return hsh

def load_source(path, expect_hash=None):
    """Load a frozen source and VERIFY its identity. Recomputes `source_hash` from the loaded arrays and
    compares it to the banked hash; a mismatch RAISES `SourceHashError` (a corrupted/tampered/truncated
    file is refused — the loader is the hash gate). If `expect_hash` is given, the banked hash must also
    equal it (pin a certificate to a specific source). Returns the spec dict with `source_hash` filled in.
    `allow_pickle=False` — no code paths in the load."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta_json']))
        spec = {'P': np.asarray(z['P'], np.float64), 'pi': np.asarray(z['pi'], np.float64), 'entropy': float(z['entropy']), 'meta': meta}
        for key in ('succ', 'pred', 'noise'):
            if key in z.files:
                spec[key] = np.asarray(z[key], np.int64)
        banked = str(z['source_hash'])
    recomputed = source_hash(spec)
    if recomputed != banked:
        raise SourceHashError(f'frozen source hash mismatch: banked {banked[:12]}... != recomputed {recomputed[:12]}... - the file at {path!r} is corrupted or tampered and is REFUSED')
    if expect_hash is not None and banked != expect_hash:
        raise SourceHashError(f'frozen source hash {banked[:12]}... != expected {expect_hash[:12]}... (wrong source)')
    spec['source_hash'] = banked
    return spec

def exact_conditional(spec, last_id):
    """The source's EXACT next-token conditional given the last token: P[last_id] [V]. First-order Markov,
    so the truth depends only on the last token; every entry is > 0 (p_floor), so ln P is finite."""
    return np.asarray(spec['P'], np.float64)[int(last_id)]

def held_out_split(spec, n_train, n_eval, seq_len, seed=0):
    """Draw `n_train + n_eval` sequences from the frozen source and INDEX-PARTITION them into a train split
    (the first `n_train` sequences — the calibration/training input) and a DISJOINT held-out eval split (the
    last `n_eval`). The two splits share no sequence by construction (an index partition of one seeded
    draw). The eval sequences are never presented to any calibration step, so the certificate scores
    contexts the model has never trained on — the held-out discipline. (The training set is deliberately
    the larger split: a low-order source is memorizable, so generalization must be FORCED by data volume,
    not read off an early-stopped checkpoint; the eval split stays small so the certificate is a handful of
    recons.) Returns {"train", "eval", "protocol"} where `protocol` is the declared descriptor banked in
    the claim."""
    n_train, n_eval, seq_len = (int(n_train), int(n_eval), int(seq_len))
    n_seq = n_train + n_eval
    ids = sample_corpus(spec, n_seq, seq_len, seed=int(seed))
    protocol = {'kind': 'index_partition_disjoint', 'n_seq': n_seq, 'seq_len': seq_len, 'n_train': n_train, 'n_eval': n_eval, 'draw_seed': int(seed), 'note': 'train = sequences [0:n_train); eval = [n_train:n_train+n_eval); index-disjoint, eval never calibrated'}
    return {'train': ids[:n_train], 'eval': ids[n_train:], 'protocol': protocol}

def train_source_model(spec, train_ids, arch='gpt2', d=32, n_layer=2, n_head=2, n_positions=None, steps=400, batch=32, lr=0.003, model_seed=0, train_seed=3, threads=2):
    """Train a tiny LM ON THE TRAIN SPLIT of a frozen source and bank its provenance. Pins the thread
    configuration (OMP/MKL env + torch.set_num_threads) and RECORDS it (napkin 4 — fp32 training
    determinism is thread-config-local, so a banked artifact's identity needs the recorded config beside
    it), along with the model/trainer seeds, the source hash, and the artifact's weights hash. The model is
    returned as `.double().eval()` (the read dtype). Returns (model_fp64, provenance)."""
    torch = _wb_import_optional('torch', extra='torch')
    build_tiny = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'build_tiny', extra='optional')
    train_tiny_lm = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'train_tiny_lm', extra='optional')
    weights_hash = _wb_from_optional_one('atlas_whitebox.harness.genesis', 'weights_hash', extra='optional')
    prev_env = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    prev_threads = torch.get_num_threads()
    os.environ['OMP_NUM_THREADS'] = str(int(threads))
    os.environ['MKL_NUM_THREADS'] = str(int(threads))
    torch.set_num_threads(int(threads))
    try:
        V = int(np.asarray(spec['P']).shape[0])
        T = int(np.asarray(train_ids).shape[1])
        n_pos = int(n_positions) if n_positions is not None else T
        model = build_tiny(arch=arch, d=d, n_layer=n_layer, n_head=n_head, vocab=V, n_positions=n_pos, seed=int(model_seed))
        train_tiny_lm(model, np.asarray(train_ids), steps=int(steps), batch=int(batch), lr=float(lr), seed=int(train_seed))
        provenance = {'source_hash': spec.get('source_hash') or source_hash(spec), 'arch': arch, 'd': int(d), 'n_layer': int(n_layer), 'n_head': int(n_head), 'vocab': V, 'n_positions': n_pos, 'steps': int(steps), 'batch': int(batch), 'lr': float(lr), 'model_seed': int(model_seed), 'train_seed': int(train_seed), 'threads': {'requested': int(threads), 'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'), 'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS'), 'torch_num_threads': int(torch.get_num_threads())}, 'weights_hash': weights_hash(model)}
        return (model.double().eval(), provenance)
    finally:
        torch.set_num_threads(prev_threads)
        for key, value in prev_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

def _logrow(logits_row):
    """Numerically stable log-softmax of one logit row -> log q (sums to 1 in prob space)."""
    x = np.asarray(logits_row, np.float64)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))

def certificate_from_logits(spec, eval_ids, logits_of, ctx_min=1, tau_high=0.5, tau_low=0.1, protocol=None):
    """THE HELD-OUT CERTIFICATE. For every scored position t (t in [ctx_min, seq_len)) on each held-out
    sequence, obtain the model's next-token logits row via `logits_of(seq) -> [seq_len, V]`, form
    q_t = softmax(logits_t), and compare to the exact truth p = P[c] (c = the last token). Report the mean
    forward KL D̄ = mean_t KL(p ‖ q_t) (nats) with the EXACT reference band and the normalized skill.
    Returns the CLAIM OBJECT — a dict stating: source_hash, vocab, split_protocol, n_scored, statistic,
    value, skill, model_cross_entropy_nats, band (ideal / uniform / floors — all exact), thresholds,
    verdict. `logits_of` is the ONLY model coupling; for a native read pass `certify`'s recon closure.

    The band is exact, not asymptotic: `ideal_kl` = 0 (a source-matched model, realized by
    `oracle_logits_of` to fp64 zero), `uniform_kl` = ln V − mean_t H(P[c_t]) (the uniform predictor's mean
    KL on these contexts, realized by `uniform_logits_of` to fp64 zero). The model number is an exact
    finite computation over the N held-out contexts (no CLT / confidence-interval hand-waving)."""
    P = np.asarray(spec['P'], np.float64)
    V = P.shape[0]
    logP = np.log(P)
    eval_ids = np.asarray(eval_ids)
    if eval_ids.ndim == 1:
        eval_ids = eval_ids[None, :]
    T = eval_ids.shape[1]
    if not 0 <= ctx_min < T:
        raise ValueError(f'ctx_min {ctx_min} out of range for seq_len {T}')
    kl_sum = ce_sum = h_sum = 0.0
    n = 0
    for seq in eval_ids:
        lg = np.asarray(logits_of(seq), np.float64)
        if lg.shape != (T, V):
            raise ValueError(f'logits_of returned {lg.shape}, expected {(T, V)} (vocab/seq_len mismatch)')
        for t in range(int(ctx_min), T):
            c = int(seq[t])
            p = P[c]
            logq = _logrow(lg[t])
            ce_t = float(-(p * logq).sum())
            h_t = float(-(p * logP[c]).sum())
            kl_sum += ce_t - h_t
            ce_sum += ce_t
            h_sum += h_t
            n += 1
    if n == 0:
        raise ValueError('no scored positions (empty eval split or ctx_min >= seq_len)')
    d_bar = kl_sum / n
    ce_bar = ce_sum / n
    floor_emp = h_sum / n
    ln_v = float(np.log(V))
    d_uniform = ln_v - floor_emp
    skill = 1.0 - d_bar / d_uniform if d_uniform > 0 else float('nan')
    verdict = 'HIGH' if skill >= tau_high else 'LOW' if skill <= tau_low else 'INDETERMINATE'
    return {'source_hash': spec.get('source_hash') or source_hash(spec), 'vocab': int(V), 'split_protocol': protocol, 'n_scored': int(n), 'n_eval_seq': int(eval_ids.shape[0]), 'seq_len': int(T), 'ctx_min': int(ctx_min), 'statistic': 'mean_forward_kl_nats', 'value': float(d_bar), 'skill': float(skill), 'model_cross_entropy_nats': float(ce_bar), 'band': {'ideal_kl': 0.0, 'uniform_kl': float(d_uniform), 'empirical_floor_ce': float(floor_emp), 'population_floor_ce': float(spec['entropy']), 'population_uniform_kl': float(ln_v - float(spec['entropy'])), 'ln_vocab': ln_v}, 'thresholds': {'tau_high': float(tau_high), 'tau_low': float(tau_low)}, 'verdict': verdict}

def certify(model, backend, spec, eval_ids, ctx_min=1, tau_high=0.5, tau_low=0.1, protocol=None):
    """The held-out certificate on a trained torch model, read through the STANDARD BACKEND RECON PATH.
    `backend.recon(model, seq)` re-derives the whole forward FROM THE WEIGHTS (a read, per the one rule —
    not a hooked/mutated forward); its logits row at position t is the model's next-token conditional given
    the prefix. `model` must be `.double().eval()` and its vocab must equal the source's V. Returns the
    claim object (see `certificate_from_logits`)."""

    def logits_of(seq):
        lg, *_ = backend.recon(model, [int(t) for t in np.asarray(seq).ravel()])
        return np.asarray(lg, np.float64)
    return certificate_from_logits(spec, eval_ids, logits_of, ctx_min=ctx_min, tau_high=tau_high, tau_low=tau_low, protocol=protocol)

def oracle_logits_of(spec):
    """The SOURCE-MATCHED ideal predictor as a `logits_of`: it feeds ln P[c] as the logit row, so
    softmax(logits_t) == P[c_t] exactly and the certificate's KL is 0 at every context (the ideal band
    endpoint, realized to fp64 zero — the exactness proof for the harness)."""
    logP = np.log(np.asarray(spec['P'], np.float64))
    return lambda seq: logP[np.asarray(seq, int).ravel()]

def uniform_logits_of(spec):
    """The UNIFORM baseline predictor as a `logits_of`: a flat logit row, so softmax is 1/V and the
    certificate's KL equals the exact `uniform_kl` band endpoint at every context (realized to fp64 zero)."""
    V = int(np.asarray(spec['P']).shape[0])
    return lambda seq: np.zeros((int(np.asarray(seq).ravel().shape[0]), V), np.float64)
