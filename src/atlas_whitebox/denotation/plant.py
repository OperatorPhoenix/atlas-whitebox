"""denotation/plant.py — THE DENOTATION PLANT: a form-identical symbol that REFERS to two planted
objects, the reference resolved by CONTEXT STATE, produced by a REAL model forward.

CANON §XVI / CONNECTIONS C81 — the DENOTATION RUNG (instrument-completion package 2, first step; the
C81 forward rule made a plant: "harden a soft grade by extending the PLANT, not the reader"). The
binding definition (atlas-whitebox/INSTRUMENT_COMPLETION.md package 2): *a form-identical symbol
can refer to different planted objects/properties, and the instrument recovers the REFERENCE rather
than the string/form.* Every earlier semantics plant (`semantics/plant.py`) plants an IMAGE directly;
this one plants a MECHANISM whose write is referent-dependent, so "reference recovery" is a claim
about the model's FUNCTION, not a hand-built logit array.

── THE ONTOLOGY (a polyseme, disambiguated by context) ─────────────────────────────────────────────
The symbol S is a POLYSEMOUS token (think "bank"). Two CONTEXT tokens select its sense:

    input [C_A, S]  →  S denotes OBJECT A   (A is a token CLASS — "the A-sense continuations")
    input [C_B, S]  →  S denotes OBJECT B   (B is a disjoint token class, spanning MANY forms)

The two occurrences are FORM-IDENTICAL in the symbol: S is the SAME token id at the SAME position;
only the preceding context differs (the disambiguating state). A reader that keys on the symbol's
FORM (its string / its embedding) sees one thing; the DENOTATION reader recovers the reference (A vs
B), and it FLIPS with the context.

── THE MECHANISM (all read-exact; recon == model machine-zero) ─────────────────────────────────────
On a tiny frozen GPT-2 (built in-process, zeroed, then only ADDED into — the `construct` discipline):

  1. REFERENCE DELIVERY — a COPY HEAD (L0) whose read position (S) attends the source position (the
     context token) via a magnet and copies a SIGNED context scalar onto `ctx_axis`: the context
     token injects ±K_CTX·ctx_axis as the copy payload (C_A → +, C_B → −), so after L0 the symbol
     position carries the context state. (`construct.plant_copy_head`.)
  2. THE DEREFERENCE / MUX — two CONJUNCTION neurons (L1 MLP): nA fires on (sym_dir AND +ctx_axis)
     and writes A_prop; nB fires on (sym_dir AND −ctx_axis) and writes B_prop. THETA sits between the
     single-cue drive and the double-cue drive, so nA fires ONLY in context A and nB ONLY in context
     B — and, because THETA also sits ABOVE the no-symbol (alt) drive, the write vanishes when the
     symbol is swapped out (the reference is a property OF THE SYMBOL). (`construct.plant_conjunction`.)
  3. THE READOUT — the lm_head maps A_prop → the A-class token ids and B_prop → the B-class ids
     (a small per-token jitter gives the non-member pool realistic variance). So the model's OUTPUT
     image at S separates the A-class beyond form in context A, the B-class in context B — the
     downstream behavior DEPENDS on the referent (otherwise the plant would be vacuous).

── THE THREE PLANT MODES (the reader gate's three bars) ────────────────────────────────────────────
  mode="denotation"  — the bi-referential plant above (the object of the recovery).
  mode="twin"        — THE MATCHED-FORM CONTROL: nB ALSO writes A_prop, so the symbol is
                       MONO-REFERENTIAL (denotes A in BOTH contexts). Form-identical to the
                       denotation plant in the symbol; a form reader cannot tell them apart, and the
                       denotation reader must find NO context-flip here.
  cal_property_seed  — THE [139]-P5 CALIBRATION CLASS (napkin rule 30): the property write dirs are
                       RANDOMIZED (no planted class alignment) — a random component through the
                       IDENTICAL machinery. A reader that recovers a "reference" here as strongly as
                       on the real plant is SATURATED (the [158] failure). The class specs are
                       IMAGE-INDEPENDENT (planted at construction), so the self-class saturation trap
                       is sidestepped by construction — but the calibration class RIDES the census
                       anyway (napkin 30: it is what catches saturation).

Determinism: the plant is a pure function of seeded constants (`orthonormal_1ortho`, the readout rng,
`synthetic_vocab`) plus the CONSTANT `THETA` — nothing is trained and nothing is read-derived into the
weights, so `plant_weights_hash(model)` is bit-stable across process/thread config (napkin rule 4: an
artifact's identity is a recorded hash, not a recipe). The MUX truth table is VERIFIED against recon
pre-activations at read time (the gate), never trusted.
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
N_HEAD, N_LAYER, N_INNER, N_POS = (4, 2, 128, 8)
C_A, C_B, SYM, ALT = (V, V + 1, V + 2, V + 3)
VOCAB = V + 4
BG, K_SYM, K_CTX, MAG = (8.0, 3.0, 6.0, 6.0)
MAGNET, VSCALE = (4.0, 1.0)
WRITE_GAIN = 6.0
THETA = 4.0
BOOST, JITTER, READOUT_SEED = (6.0, 0.4, 7)
N_CLASS = 48
MODES = ('denotation', 'twin')

def plant_weights_hash(model_or_state):
    """The ARTIFACT IDENTITY hash — sha256 over the state dict in sorted-key order (name + dtype +
    shape + raw little-endian bytes). Copied VERBATIM from `harness/genesis.py::weights_hash` (napkin
    rule 5: copy, do not re-derive) so the drawer's import closure stays {construct, semantics, nulls,
    backends} (KERNEL.md: construct is kernel-only — no harness dependency). Bit-stable for this
    constructed fp64 plant (napkin rule 4: identity by recorded hash, not recipe)."""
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

def denotation_classes(seed=READOUT_SEED, n_class=N_CLASS, v=V):
    """The two planted OBJECTS as disjoint token CLASSES, each spanning MULTIPLE forms (so "separates
    beyond form" is meaningful — the plant_pure_semantic construction). Drawn INDEPENDENTLY of any
    image (image-independent specs — the [158] self-class trap is sidestepped by construction).
    Deterministic in `seed`. Returns (A_class, B_class) as sorted lists of ints."""
    rng = np.random.default_rng(seed)
    A = rng.choice(np.arange(v), size=n_class, replace=False)
    B = rng.choice(np.setdiff1d(np.arange(v), A), size=n_class, replace=False)
    return (sorted((int(t) for t in A)), sorted((int(t) for t in B)))

def _readout_jitter(rng_seed=READOUT_SEED):
    """The lm_head [V, D] pool jitter (a realistic non-member pool) + the class draw. Returns
    (lmw, A_class, B_class); the class BOOSTS are applied in `build_denotation_plant` once the basis
    (A_prop / B_prop) is known — so the rng consumption order is fixed and deterministic."""
    rng = np.random.default_rng(rng_seed)
    A_class, B_class = denotation_classes(rng_seed)
    lmw = rng.normal(0, JITTER, (V, D))
    return (lmw, A_class, B_class)

def build_denotation_plant(mode='denotation', cal_property_seed=None, seed=0):
    """Build the denotation plant on a tiny frozen GPT-2 (fp64, eval). Returns (model, spec).

    `mode`               "denotation" (bi-referential) or "twin" (mono-referential — the matched-form
                         control: nB writes A_prop too, so the symbol denotes A in BOTH contexts).
    `cal_property_seed`  int → the [139]-P5 CALIBRATION member: the two property write dirs are
                         RANDOMIZED (random components through the identical machinery); None → the
                         planted A_prop / B_prop.
    `seed`               the GPT-2 init seed (immaterial — every used weight is overwritten; kept for
                         provenance).

    The spec dict banks the ground truth: the referent map (context → object), the class token ids,
    the input token ids, the symbol, every scale/dim, and `weights_hash`."""
    if mode not in MODES:
        raise ValueError(f'build_denotation_plant: mode must be one of {MODES}; got {mode!r}')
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
    _set_wte(C_A, +K_CTX * ctx_axis + MAG * kcue + BG * bg)
    _set_wte(C_B, -K_CTX * ctx_axis + MAG * kcue + BG * bg)
    _set_wte(SYM, K_SYM * sym_dir + MAG * qcue + BG * bg)
    _set_wte(ALT, MAG * qcue + BG * bg)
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
    lmw, A_class, B_class = _readout_jitter(READOUT_SEED)
    lmw = lmw.copy()
    lmw[np.asarray(A_class)] += BOOST * A_prop
    lmw[np.asarray(B_class)] += BOOST * B_prop
    with torch.no_grad():
        m.lm_head.weight[:V] = torch.as_tensor(lmw)
    spec = dict(mode=mode, cal_property_seed=cal_property_seed, seed=seed, symbol=SYM, alt_symbol=ALT, context_tokens=dict(A=C_A, B=C_B), referent={'A': A_class, 'B': B_class}, occurrences=[dict(context='A', context_token=C_A, denotes='A'), dict(context='B', context_token=C_B, denotes='B')], A_class=A_class, B_class=B_class, dims=dict(V=V, VOCAB=VOCAB, D=D, N_HEAD=N_HEAD, N_LAYER=N_LAYER, N_INNER=N_INNER, N_POS=N_POS), scales=dict(BG=BG, K_SYM=K_SYM, K_CTX=K_CTX, MAG=MAG, MAGNET=MAGNET, VSCALE=VSCALE, WRITE_GAIN=WRITE_GAIN, THETA=THETA, BOOST=BOOST, JITTER=JITTER), vocab_seed=VOCAB_SEED, readout_seed=READOUT_SEED, weights_hash=plant_weights_hash(m))
    return (m, spec)

def denotation_image(model, context, symbol='sym'):
    """The FOLDED OUTPUT IMAGE at the symbol position — a NATIVE read (recon logits recomputed from the
    weights; no hook), sliced to the class vocabulary [:V]. `context` ∈ {"A","B"} (→ C_A/C_B) and
    `symbol` ∈ {"sym","alt"} (→ SYM/ALT). The residue reader consumes this exactly as the [148]/[154]
    folded write images were consumed."""
    ctok = {'A': C_A, 'B': C_B}[context]
    stok = {'sym': SYM, 'alt': ALT}[symbol]
    logits, _r, _w, _i = recon_forward(model, [ctok, stok])
    return np.asarray(logits)[-1][:V]

def mux_drives(model):
    """The MUX truth table (recon pre-activations of nA, nB at the read position) — used to VERIFY the
    threshold logic, never to set weights. Returns {"ctxA":(nA,nB), "ctxB":(nA,nB), "alt":(nA_ctxA,
    nB_ctxB)} — the winning drive must exceed THETA, the losing + alt drives must fall below it."""

    def _pre(ids, n):
        _l, _r, _w, it = recon_forward(model, ids)
        return float(np.asarray(it[1]['pre'])[-1][n])
    return dict(ctxA=(_pre([C_A, SYM], 0), _pre([C_A, SYM], 1)), ctxB=(_pre([C_B, SYM], 0), _pre([C_B, SYM], 1)), alt=(_pre([C_A, ALT], 0), _pre([C_B, ALT], 1)))

def vocab_reference():
    """The (token_strings, probs) form + frequency reference the residue reader keys against — thin
    `synthetic_vocab(seed=VOCAB_SEED)` (length V), the same reference `semantics/plant.py` uses."""
    ts, probs, _groups = synthetic_vocab(seed=VOCAB_SEED)
    return (ts, probs)

def ground_truth_table(spec):
    """The banked GROUND TRUTH for a denotation plant: the referent map (context → object), the class
    token ids, the input tokens, and the weights hash — the table the reader's recovery is scored
    against. A plain dict (JSON/npz-friendly)."""
    return dict(plant='denotation', mode=spec['mode'], symbol=spec['symbol'], alt_symbol=spec['alt_symbol'], context_tokens=spec['context_tokens'], occurrences=spec['occurrences'], A_class=spec['A_class'], B_class=spec['B_class'], weights_hash=spec['weights_hash'], dims=spec['dims'], scales=spec['scales'])

def bank_ground_truth(path, spec):
    """Bank the ground-truth table + plant identity to `path` via `np.savez_compressed` (napkin rule
    12b: freeze-dir .npz is the raw grain, always savez_compressed). Stores the class ids, input ids,
    the referent map (as parallel arrays), the weights hash, and the seeds — everything a cross-session
    re-derivation ties against (the hash equality is the strongest tie)."""
    gt = ground_truth_table(spec)
    np.savez_compressed(path, plant=np.array(gt['plant']), mode=np.array(gt['mode']), symbol=np.array(gt['symbol']), alt_symbol=np.array(gt['alt_symbol']), context_A=np.array(spec['context_tokens']['A']), context_B=np.array(spec['context_tokens']['B']), A_class=np.array(spec['A_class'], np.int64), B_class=np.array(spec['B_class'], np.int64), occ_context=np.array([o['context'] for o in spec['occurrences']]), occ_denotes=np.array([o['denotes'] for o in spec['occurrences']]), weights_hash=np.array(spec['weights_hash']), vocab_seed=np.array(spec['vocab_seed']), readout_seed=np.array(spec['readout_seed']))
    return path
