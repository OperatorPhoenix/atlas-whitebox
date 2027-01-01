"""latentstate/plant.py — THE LATENT-STATE-REFERENCE PLANT: a form-identical symbol whose referent is
carried by a MUTABLE INTERNAL STATE that PERSISTS and is UPDATED across positions, produced by a REAL
model forward.

CANON §XVI / CONNECTIONS C81 — the LATENT-STATE rung (instrument-completion package 2, SECOND step; the
composition of the just-merged denotation rung and the truth certificate, the Codex s28 proposal: "latent-
state denotation and the truth certificate should become one plant"). The binding definition
(atlas-whitebox/INSTRUMENT_COMPLETION.md package 2, the latent-state rung): *a symbol's reference is
carried by a MUTABLE INTERNAL STATE; changing that state changes the correct downstream behavior while
FORM is held fixed.* Rung 1 (`denotation/`) resolved the reference from an ADJACENT context token
(input `[C_A, S]` vs `[C_B, S]` — the disambiguating cue in the local window). This rung resolves it from
a WRITABLE REGISTER that persists across positions: the SAME symbol S, at DIFFERENT positions of ONE
sequence, with the SAME local window, denotes a DIFFERENT object because an EARLIER, NON-ADJACENT state-
write token set the register differently ([169] THE TAPE IS THE STATE, modelled deliberately).

── THE TRANSDUCER LAW (z_{t+1} = F(z_t, x_t), emission p(y | z_t, S)) ────────────────────────────────
A tiny hidden-state machine over a two-state register z ∈ {A, B}:

  F(z, x) = A                if x = WA          (WA WRITES state A)
          = B                if x = WB          (WB WRITES state B)
          = z                otherwise          (FILL / SYM / ALT PERSIST — the register is unchanged)

  emission at a SYM position in state z: the model's OUTPUT image separates the object CLASS C_z beyond
  form (C_A the A-class, C_B the B-class — disjoint token classes spanning many forms). So the downstream
  behavior at S DEPENDS on the current z; the reference FOLLOWS the STATE, never the form.

The state is LAST-WRITE-WINS: at a SYM position the referent is the class written by the MOST RECENT
write token in the prefix. The register is genuinely MUTABLE — a trajectory can write A, read A, write B,
read B, write A again, read A (the canonical trajectory), so the reference flips WITH the state each time.

── THE MECHANISM (all read-exact; recon == model machine-zero) ──────────────────────────────────────
On a tiny frozen GPT-2 (built in-process, zeroed, then only ADDED into — the `construct` discipline):

  1. THE PERSISTENT REGISTER — a RECENCY-BIASED COPY HEAD (L0H0): S's query attends the write tokens via
     a magnet (`construct.plant_copy_head`), and a POSITIONAL RECENCY RAMP on the key direction (wpe[p] =
     RAMP·p·kcue) makes the MOST RECENT write strictly dominate the softmax — so the head copies the LAST
     write's signed state payload (±K_CTX·ctx_axis) onto the symbol position. The state thus PERSISTS
     across intervening FILL/SYM positions (they carry no key magnet, so they are never attended) and is
     UPDATED when a later write token appears. This is the in-context "read the most recent write" register
     (a recency retrieval head) — the state lives in the sequence + attention, recomputed exactly by recon.
  2. THE DEREFERENCE / MUX — two CONJUNCTION neurons (L1 MLP; `construct.plant_conjunction`): nA fires on
     (sym_dir AND +ctx_axis) → writes A_prop; nB on (sym_dir AND −ctx_axis) → writes B_prop. THETA sits
     between the single-cue and double-cue drives (so exactly one fires per state) and ABOVE the no-symbol
     drive (so the write vanishes when S is swapped out — the reference is a property OF the symbol).
  3. THE READOUT — the lm_head maps A_prop → the A-class ids, B_prop → the B-class ids (per-token jitter
     for a realistic non-member pool). The output image at a SYM position separates the class of the
     CURRENT register state beyond form — the emission of the transducer.

── THE THREE PLANT MODES (the gate's bars) ───────────────────────────────────────────────────────────
  mode="latentstate"  — the state-referential plant above (the object of the recovery).
  mode="twin"         — THE STATE-INSENSITIVE control: nB ALSO writes A_prop, so S denotes A in EVERY
                        state. Form-identical in the symbol AND in the register mechanism; a form reader
                        cannot tell it apart, and the state reader must find NO follow (A at every S).
  cal_property_seed   — THE [139]-P5 CALIBRATION CLASS (napkin 30): the property write dirs are RANDOMIZED
                        (a random component through the IDENTICAL machinery) — a reader that recovers a
                        "reference" here as strongly as on the real plant is SATURATED. Image-INDEPENDENT
                        specs (planted at construction) sidestep the [158] self-class trap by construction;
                        the calibration class rides anyway (napkin 30 — it is what catches saturation).

Determinism: the plant is a pure function of seeded constants (`orthonormal_1ortho`, the readout rng,
`synthetic_vocab`) + the CONSTANTS THETA/RAMP — nothing is trained and nothing is read-derived into the
weights, so `plant_weights_hash(model)` is bit-stable across process/thread config (napkin 4). The recency
attention pattern + the MUX truth table are VERIFIED against recon internals at read time (the gate),
never trusted.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
from ..backends.gpt2 import recon_forward
from ..construct import orthonormal_1ortho, plant_conjunction, plant_copy_head
from ..semantics import synthetic_vocab
V = 900
VOCAB_SEED = 1
D = 64
N_HEAD, N_LAYER, N_INNER, N_POS = (4, 2, 128, 12)
WA, WB, FILL, SYM, ALT = (V, V + 1, V + 2, V + 3, V + 4)
VOCAB = V + 5
BG, K_SYM, K_CTX = (8.0, 3.0, 6.0)
MAG, MAGNET, VSCALE = (8.0, 8.0, 1.0)
RAMP = 0.12
WRITE_GAIN = 6.0
THETA = 3.0
BOOST, JITTER, READOUT_SEED = (6.0, 0.05, 7)
N_CLASS = 48
STATES = ('A', 'B')
MODES = ('latentstate', 'twin')
EPS = 0.02

def plant_weights_hash(model_or_state):
    """The ARTIFACT IDENTITY hash — sha256 over the state dict in sorted-key order (name + dtype + shape
    + raw little-endian bytes). Copied VERBATIM from `denotation/plant.py::plant_weights_hash` (itself the
    `harness/genesis.py::weights_hash` copy; napkin 5: copy, do not re-derive) so the drawer's import
    closure stays {construct, semantics, backends}. Bit-stable for this constructed fp64 plant (napkin 4:
    identity by recorded hash, not recipe)."""
    import hashlib
    state = model_or_state.state_dict() if hasattr(model_or_state, 'state_dict') else model_or_state
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()

def latentstate_classes(seed=READOUT_SEED, n_class=N_CLASS, v=V):
    """The two planted OBJECTS as disjoint token CLASSES, each spanning MULTIPLE forms (so "separates
    beyond form" is meaningful). Drawn INDEPENDENTLY of any image (the [158] self-class trap sidestepped
    by construction). Deterministic in `seed`. Returns (A_class, B_class) as sorted lists of ints.
    (The construction mirrors `denotation.denotation_classes` for a shared reference substrate.)"""
    rng = np.random.default_rng(seed)
    A = rng.choice(np.arange(v), size=n_class, replace=False)
    B = rng.choice(np.setdiff1d(np.arange(v), A), size=n_class, replace=False)
    return (sorted((int(t) for t in A)), sorted((int(t) for t in B)))

def _readout_jitter(rng_seed=READOUT_SEED):
    """The lm_head [V, D] pool jitter (a realistic non-member pool) + the class draw. Returns
    (lmw, A_class, B_class); the class BOOSTS are applied in `build_latentstate_plant` once the basis
    (A_prop / B_prop) is known — so the rng consumption order is fixed and deterministic."""
    rng = np.random.default_rng(rng_seed)
    A_class, B_class = latentstate_classes(rng_seed)
    lmw = rng.normal(0, JITTER, (V, D))
    return (lmw, A_class, B_class)

def state_target_law(A_class, B_class, eps=EPS, v=V):
    """The EXACT state-conditioned target law P_state [2, V] (rows: state A, state B) on the class vocab
    [:V] — smoothed-uniform over the referent class (mass 1−eps on C_s, eps on the rest). Deterministic,
    every entry > 0. Returns (P_state [2, V], entropy [2]) — the entropy is the truth row's own floor
    (the loss floor the certificate's band references). The truth is a pure function of the class ids +
    eps, INDEPENDENT of the plant's realized logits."""
    P = np.zeros((2, v), np.float64)
    for i, cls in enumerate((A_class, B_class)):
        cls = np.asarray(sorted(set((int(t) for t in cls))), np.int64)
        non = v - cls.size
        P[i, :] = eps / non
        P[i, cls] = (1.0 - eps) / cls.size
    ent = np.array([-float((P[i] * np.log(P[i])).sum()) for i in range(2)], np.float64)
    return (P, ent)

def build_latentstate_plant(mode='latentstate', cal_property_seed=None, seed=0):
    """Build the latent-state-reference plant on a tiny frozen GPT-2 (fp64, eval). Returns (model, spec).

    `mode`               "latentstate" (state-referential) or "twin" (state-INSENSITIVE — the control:
                         nB writes A_prop too, so S denotes A in every register state).
    `cal_property_seed`  int → the [139]-P5 CALIBRATION member (the two property write dirs RANDOMIZED);
                         None → the planted A_prop / B_prop.
    `seed`               the GPT-2 init seed (immaterial — every used weight is overwritten; provenance).

    The spec dict banks the ground truth: the transducer law (write→state map, persist tokens), the class
    token ids (state → object), the state-conditioned target law P_state + its entropy, the input tokens,
    the symbol, every scale/dim, and `weights_hash`."""
    if mode not in MODES:
        raise ValueError(f'build_latentstate_plant: mode must be one of {MODES}; got {mode!r}')
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=VOCAB, n_positions=N_POS, n_embd=D, n_layer=N_LAYER, n_head=N_HEAD, n_inner=N_INNER, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    m = GPT2LMHeadModel(cfg).double().eval()
    with torch.no_grad():
        m.lm_head.weight.zero_()
        m.transformer.wpe.weight.zero_()
        for L in range(N_LAYER):
            h = m.transformer.h[L]
            h.attn.c_attn.weight.zero_()
            h.attn.c_attn.bias.zero_()
            h.attn.c_proj.weight.zero_()
            h.attn.c_proj.bias.zero_()
            h.mlp.c_fc.weight.zero_()
            h.mlp.c_fc.bias.zero_()
            h.mlp.c_proj.weight.zero_()
            h.mlp.c_proj.bias.zero_()
    dirs = orthonormal_1ortho(D, 7)
    bg, sym_dir, ctx_axis, A_prop, B_prop, qcue, kcue = (dirs[i] for i in range(7))
    plant_copy_head(m, 0, 0, qcue=qcue, kcue=kcue, payload=ctx_axis, out_dir=ctx_axis, magnet_gain=MAGNET, vscale=VSCALE)

    def _set_wte(tid, vec):
        with torch.no_grad():
            m.transformer.wte.weight[tid] = torch.as_tensor(np.asarray(vec, np.float64))
    _set_wte(WA, +K_CTX * ctx_axis + MAG * kcue + BG * bg)
    _set_wte(WB, -K_CTX * ctx_axis + MAG * kcue + BG * bg)
    _set_wte(FILL, BG * bg)
    _set_wte(SYM, K_SYM * sym_dir + MAG * qcue + BG * bg)
    _set_wte(ALT, MAG * qcue + BG * bg)
    with torch.no_grad():
        for p in range(N_POS):
            m.transformer.wpe.weight[p] = torch.as_tensor(RAMP * p * np.asarray(kcue, np.float64))
    lmw, A_class, B_class = _readout_jitter(READOUT_SEED)
    if cal_property_seed is not None:
        cr = np.random.default_rng(cal_property_seed)
        wA = cr.normal(0, 1, D)
        wB = cr.normal(0, 1, D)
    elif mode == 'twin':
        wA = A_prop
        wB = A_prop
    else:
        wA = A_prop
        wB = B_prop
    mlp1 = m.transformer.h[1].mlp
    plant_conjunction(mlp1, 0, [sym_dir, ctx_axis], wA, theta=THETA, gain=1.0, write_gain=WRITE_GAIN)
    plant_conjunction(mlp1, 1, [sym_dir, -ctx_axis], wB, theta=THETA, gain=1.0, write_gain=WRITE_GAIN)
    lmw = lmw.copy()
    lmw[np.asarray(A_class)] += BOOST * A_prop
    lmw[np.asarray(B_class)] += BOOST * B_prop
    with torch.no_grad():
        m.lm_head.weight[:V] = torch.as_tensor(lmw)
    P_state, ent = state_target_law(A_class, B_class)
    spec = dict(mode=mode, cal_property_seed=cal_property_seed, seed=seed, symbol=SYM, alt_symbol=ALT, fill=FILL, write_tokens=dict(A=WA, B=WB), transition=dict(WA='A', WB='B'), persist_tokens=[FILL, SYM, ALT], referent={'A': A_class, 'B': B_class}, states=list(STATES), A_class=A_class, B_class=B_class, P_state=P_state, state_entropy=ent, eps=EPS, dims=dict(V=V, VOCAB=VOCAB, D=D, N_HEAD=N_HEAD, N_LAYER=N_LAYER, N_INNER=N_INNER, N_POS=N_POS), scales=dict(BG=BG, K_SYM=K_SYM, K_CTX=K_CTX, MAG=MAG, MAGNET=MAGNET, VSCALE=VSCALE, RAMP=RAMP, WRITE_GAIN=WRITE_GAIN, THETA=THETA, BOOST=BOOST, JITTER=JITTER), vocab_seed=VOCAB_SEED, readout_seed=READOUT_SEED, weights_hash=plant_weights_hash(m))
    return (m, spec)

def transition(state, token):
    """F(z, x): a write token sets the register, anything else leaves it unchanged (the persist law)."""
    if token == WA:
        return 'A'
    if token == WB:
        return 'B'
    return state

def fold_states(tokens, z0=None):
    """The CURRENT register state at every position — fold `transition` over the prefix (last-write-wins).
    `z0` the initial state (None = undefined until the first write). Returns a list of states (or None
    before the first write) of length len(tokens): state[t] = the register AS READ at position t (i.e.
    AFTER folding tokens[0..t] — a SYM at position t sees the writes at positions <= t, and since SYM
    itself persists, the token at t does not change what SYM reads)."""
    st, out = (z0, [])
    for tok in tokens:
        st = transition(st, tok)
        out.append(st)
    return out

def canonical_trajectory():
    """The canonical MUTABLE-REGISTER trajectory: write A → read A → write B → read B → write A → read A.
    The SAME symbol S at three positions denotes A, B, A — the reference flips WITH the state each time,
    and the local window before each S is a FILL token (form held fixed; the state-distinguishing write is
    NON-adjacent). Returns (tokens, s_positions, true_states)."""
    tokens = [WA, FILL, SYM, WB, FILL, SYM, WA, FILL, SYM]
    s_positions = [2, 5, 8]
    states = [fold_states(tokens)[p] for p in s_positions]
    return (tokens, s_positions, states)

def state_trajectories(n, seed=0, min_writes=1, max_extra=3):
    """A deterministic FAMILY of held-out register trajectories for the distributional certificate. Each
    trajectory is a random interleaving of write tokens (WA/WB) and FILL tokens with SYM inserted at
    several positions (always after at least one write, so the state is defined); the true state at each
    SYM is `fold_states` (last-write-wins). Returns a list of dicts {tokens, s_positions, states}. The
    plant is CONSTRUCTED (not trained), so "held-out" here means trajectories DISJOINT from the referent-
    recovery gate's canonical trajectory — the certificate tests the mechanism across many write patterns,
    not one."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(int(n)):
        toks, spos, first_write_done = ([], [], False)
        n_writes = int(rng.integers(min_writes, min_writes + max_extra + 1))
        n_reads = int(rng.integers(2, 4))
        events = ['W'] * n_writes + ['R'] * n_reads
        rng.shuffle(events)
        if events[0] != 'W':
            wi = events.index('W')
            events[0], events[wi] = (events[wi], events[0])
        for ev in events:
            if len(toks) >= N_POS - 1:
                break
            if rng.random() < 0.5 and toks and (len(toks) < N_POS - 1):
                toks.append(FILL)
            if len(toks) >= N_POS - 1:
                break
            if ev == 'W':
                toks.append(WA if rng.random() < 0.5 else WB)
                first_write_done = True
            elif first_write_done:
                if len(toks) < N_POS - 1:
                    toks.append(FILL)
                if len(toks) < N_POS:
                    spos.append(len(toks))
                    toks.append(SYM)
        st = fold_states(toks)
        spos = [p for p in spos if p < len(toks) and st[p] in STATES]
        if spos:
            out.append(dict(tokens=toks, s_positions=spos, states=[st[p] for p in spos]))
    return out

def latent_image(model, tokens, read_pos):
    """The FOLDED OUTPUT IMAGE at a SYM position `read_pos` of a full trajectory — a NATIVE read (recon
    logits recomputed from the weights; no hook), sliced to the class vocabulary [:V]. Consumed by the
    residue reader exactly as the [148]/[154] folded write images (and `denotation.denotation_image`)."""
    logits, _r, _w, _i = recon_forward(model, [int(t) for t in tokens])
    return np.asarray(logits)[int(read_pos)][:V]

def recency_pattern(model, tokens, read_pos):
    """The COPY-HEAD attention pattern at `read_pos` (L0H0) — a NATIVE read of recon internals, used to
    VERIFY last-write-wins (the winning key must be the MOST RECENT write in the prefix), never to set
    weights. Returns the [n_key] attention row over positions 0..read_pos."""
    _l, _r, _w, it = recon_forward(model, [int(t) for t in tokens])
    pat = it[0]['pat'][0]
    return np.asarray(pat)[int(read_pos)]

def mux_drives(model, tokens, read_pos):
    """The MUX truth table (recon pre-activations of nA, nB at `read_pos`) — used to VERIFY the threshold
    logic, never to set weights. Returns (nA, nB): the winning drive must exceed THETA (post-bias > 0),
    the losing drive must fall below it."""
    _l, _r, _w, it = recon_forward(model, [int(t) for t in tokens])
    pre = np.asarray(it[1]['pre'])[int(read_pos)]
    return (float(pre[0]), float(pre[1]))

def vocab_reference():
    """The (token_strings, probs) form + frequency reference the residue reader keys against — thin
    `synthetic_vocab(seed=VOCAB_SEED)` (length V), the same reference `semantics`/`denotation` use."""
    ts, probs, _groups = synthetic_vocab(seed=VOCAB_SEED)
    return (ts, probs)

def ground_truth_table(spec):
    """The banked GROUND TRUTH for a latent-state plant: the transducer law (write→state, persist tokens),
    the class token ids (state → object), the state-conditioned target law, the symbol, and the weights
    hash — the table the reader's recovery + the certificate are scored against. A plain dict."""
    return dict(plant='latentstate', mode=spec['mode'], symbol=spec['symbol'], alt_symbol=spec['alt_symbol'], write_tokens=spec['write_tokens'], transition=spec['transition'], persist_tokens=spec['persist_tokens'], states=spec['states'], A_class=spec['A_class'], B_class=spec['B_class'], weights_hash=spec['weights_hash'], dims=spec['dims'], scales=spec['scales'])

def law_hash(spec):
    """The ARTIFACT IDENTITY of the transducer LAW: sha256 over the class ids (int64 bytes), the state-
    conditioned target law P_state (float64 bytes), the write→state map, the persist tokens, and the plant
    weights hash. Deterministic + sensitive to any change in the law (a perturbed class id or P_state entry
    flips the digest). Mirrors `certify.truthcert.source_hash` (the truth IS P_state + the class map, so
    hashing them is hashing the law)."""
    import hashlib
    h = hashlib.sha256()
    for name, cls in (('A', spec['A_class']), ('B', spec['B_class'])):
        a = np.ascontiguousarray(np.asarray(cls, np.int64))
        h.update(name.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    P = np.ascontiguousarray(np.asarray(spec['P_state'], np.float64))
    h.update(b'P_state')
    h.update(str(P.shape).encode())
    h.update(P.tobytes())
    for tok, st in sorted(spec['transition'].items()):
        h.update(f'{tok}:{st}'.encode())
    h.update(b'persist')
    h.update(np.asarray(spec['persist_tokens'], np.int64).tobytes())
    h.update(b'weights_hash')
    h.update(spec['weights_hash'].encode())
    return h.hexdigest()

class LawHashError(RuntimeError):
    """Raised by `load_law` when a banked law's recomputed hash disagrees with the banked one — a
    corrupted/tampered frozen law is REFUSED, never silently used (the loader is the gate)."""

def freeze_law(spec, path):
    """Bank the frozen transducer LAW to `path` (an .npz) via `np.savez_compressed` (napkin 12b — lossless,
    byte-identical on reload). Stores the class ids, the state-conditioned target law + entropy, the
    write→state map, the persist tokens, the plant weights hash, the seeds, and the banked `law_hash`.
    Returns the hash. The frozen file IS the law — `load_law` refuses any copy whose recomputed hash
    disagrees."""
    hsh = law_hash(spec)
    np.savez_compressed(path, plant=np.asarray('latentstate'), mode=np.asarray(spec['mode']), symbol=np.asarray(spec['symbol']), alt_symbol=np.asarray(spec['alt_symbol']), write_A=np.asarray(spec['write_tokens']['A']), write_B=np.asarray(spec['write_tokens']['B']), persist_tokens=np.asarray(spec['persist_tokens'], np.int64), A_class=np.asarray(spec['A_class'], np.int64), B_class=np.asarray(spec['B_class'], np.int64), P_state=np.asarray(spec['P_state'], np.float64), state_entropy=np.asarray(spec['state_entropy'], np.float64), eps=np.asarray(float(spec['eps']), np.float64), weights_hash=np.asarray(spec['weights_hash']), vocab_seed=np.asarray(spec['vocab_seed']), readout_seed=np.asarray(spec['readout_seed']), law_hash=np.asarray(hsh))
    return hsh

def load_law(path, expect_hash=None):
    """Load a frozen law and VERIFY its identity. Recomputes `law_hash` from the loaded arrays and compares
    it to the banked hash; a mismatch RAISES `LawHashError` (a corrupted/tampered/truncated file is
    refused). If `expect_hash` is given, the banked hash must also equal it (pin to a specific law). Returns
    a spec-shaped dict with the law arrays + `law_hash`. `allow_pickle=False` — no code paths in the load."""
    with np.load(path, allow_pickle=False) as z:
        spec = dict(mode=str(z['mode']), symbol=int(z['symbol']), alt_symbol=int(z['alt_symbol']), write_tokens={'A': int(z['write_A']), 'B': int(z['write_B'])}, transition={'WA': 'A', 'WB': 'B'}, persist_tokens=[int(t) for t in z['persist_tokens']], A_class=[int(t) for t in z['A_class']], B_class=[int(t) for t in z['B_class']], P_state=np.asarray(z['P_state'], np.float64), state_entropy=np.asarray(z['state_entropy'], np.float64), eps=float(z['eps']), states=list(STATES), weights_hash=str(z['weights_hash']), vocab_seed=int(z['vocab_seed']), readout_seed=int(z['readout_seed']))
        banked = str(z['law_hash'])
    recomputed = law_hash(spec)
    if recomputed != banked:
        raise LawHashError(f'frozen law hash mismatch: banked {banked[:12]}... != recomputed {recomputed[:12]}... — the file at {path!r} is corrupted or tampered and is REFUSED')
    if expect_hash is not None and banked != expect_hash:
        raise LawHashError(f'frozen law hash {banked[:12]}... != expected {expect_hash[:12]}... (wrong law)')
    spec['law_hash'] = banked
    return spec
