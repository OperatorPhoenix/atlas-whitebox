"""The backend read-contract: one architecture's exact-read surface (ATLAS_TOOLS_MANIFEST.md §2).

The agnostic readers consume ONLY this surface, so any reader runs on any backend (GPT-2 / Llama-Qwen / GPT-NeoX). A
backend provides:
    recon(model, ids, remove=None, transplant=None, remove_pos=None) -> (logits, resid_final, writes, internals)
    final_norm(model) -> (gamma, beta_or_None, center)   # LayerNorm: center=True, β given; RMSNorm: center=False, β=None
    unembed(model)    -> U [V, D]
    (+ neuron_decompose / composition / mlp_sources / load — added as the finer readers are parametrized)

The `writes` keys are uniform across architectures: ("h", L, head) / ("ab", L) / ("mlp", L) / ("neuron", L, j) /
"embed". The fan kernel is norm-aware: LayerNorm centers the write, RMSNorm does not.

SCOPE OF THE WRITES-SUM IDENTITY. `writes` records each component's ORIGINAL contribution — that is what the fan
reads — so `Σ writes == resid_final` holds for the UNTOUCHED forward and NOT under a component-grain carve-out.
Removing or substituting an ("h",L,hd)/("mlp",L)/("ab",L) changes the residual while `writes` keeps the original,
so the sum parts from `resid_final` by exactly the edit (measured identically under `remove=` and `transplant=`,
which is why this is a property of the carve-out, not of either kwarg). Neuron-grain edits are the exception: they
flow INTO the recorded mlp write, so the sum still closes. A consumer decomposing an EDITED forward must use the
effective writes it supplied, not this dict — fanning an edited program from the original contributions closes
cleanly on the wrong program. Gated both ways in `--removal-check`.

`transplant=` carries TWO grains under one kwarg, partitioned by `split_transplant` and refused by type outside
the schema (`TransplantSchemaError`):
    {("neuron", L, j): value}                   SET a neuron's ACTIVATION before the down-projection (sufficiency edit)
    {("h", L, head) | ("ab", L) | ("mlp", L): W}  SET that component's additive residual WRITE [n_positions, d_model]
The write grain is the counterfactual-substitution surface the from-weights removal already implies: `remove` sets a
write to zero, `transplant` sets it to a value, and `transplant(key → 0) == remove(key)` is the gated contract==direct
invariant (`--removal-check`). "embed" is NOT substitutable — it has no removal counterpart to gate against.
"""
import math
import numpy as np

def softmax_causal(scores):
    n = scores.shape[0]
    s = scores.copy()
    s[np.triu(np.ones((n, n), bool), 1)] = -np.inf
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)

class CarveOutSchemaError(ValueError):
    """Base for a typed refusal of an ill-formed counterfactual presentation (`remove=` or `transplant=`)."""

class RemoveSchemaError(CarveOutSchemaError):
    """TYPED REFUSAL for an ill-formed `remove=` presentation.

    `remove` is consumed as `key in remove` at each write site, so a key naming a component that does not exist
    — a layer past the stack, a head past n_head, an unknown kind, "embed" on a backend that never removes it —
    matches nothing and the run completes having carved out NOTHING. Silent, and invisible to every residual and
    closure gate, exactly as the transplant grain's never-reached keys are.
    """

class TransplantSchemaError(CarveOutSchemaError):
    """TYPED REFUSAL for an ill-formed `transplant=` presentation (napkin 20c's ill-formed stratum).

    Raised — never silently absorbed — when a transplant key is outside the declared schema, collides with a
    `remove` key, carries a wrong-shaped value, or names a component this architecture never writes. The
    pre-s3 dispatch (`{k[2]: val for k, val in transplant.items() if k[1] == i}`) read ANY 3-tuple as a
    neuron key, so `("h", i, hd)` was silently written into `act_w[:, hd]` — a head substitution landing on
    an MLP neuron with no error. That hole is what this type closes.
    """
WRITE_TRANSPLANT_KINDS = ('h', 'ab', 'mlp')

def _index(key, pos, val, err=None):
    """An index in a carve-out key, refused unless it is a genuine non-negative integer.

    `bool` is excluded DELIBERATELY: `isinstance(True, int)` is True in Python, so an unguarded check lets
    ("mlp", True) through as layer 1 and ("h", 0, True) through as head 1 — a SILENT WRONG WRITE inside the
    very function that exists to stop them. Negative indices are refused rather than wrapped: ("neuron", -1, j)
    is the natural way to write "the last layer", it is not what the per-layer filters mean, and Python's
    wrap-around would make it a silent no-op on some backends and a wrong layer on others.
    """
    err = err or TransplantSchemaError
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise err(f'carve-out key {key!r} has a non-integer index at position {pos} ({val!r}, {type(val).__name__}). Indices are plain non-negative ints (bool is refused: it would silently read as 0/1).')
    if int(val) < 0:
        raise err(f'carve-out key {key!r} has a NEGATIVE index at position {pos} ({val!r}). Negative indices are not wrapped — write the explicit layer/head/neuron number (e.g. n_layer-1 for the last layer).')
    return int(val)

def validate_remove(remove, n_layer, n_head, has_attn_bias=True):
    """Check every `remove=` key names a component this model actually has; return it as a set.

    The sibling of `TransplantPlan.finish()`, done statically because a removal needs no value and the bounds are
    known at entry: `remove` is consumed as `key in remove`, so a key that matches no component carves out nothing
    and the run reports success having done nothing at all.

    Refuses (`RemoveSchemaError`): an unknown kind; "embed" (no backend implements an embedding-write removal, so
    it is a silent no-op today); a bool / negative / non-integer index; a layer past the stack; a head past
    n_head; and ("ab", L) where this architecture writes no distinct attention bias (Llama's o_proj).
    Neuron indices are bounds-checked by the backend against the layer's activation width.
    """
    if not remove:
        return set()
    out = set()
    for key in remove:
        if not isinstance(key, tuple) or not key:
            raise RemoveSchemaError(f"remove key {key!r} is not a non-empty tuple. The schema is ('h',L,head) / ('ab',L) / ('mlp',L) / ('neuron',L,j)" + ("; 'embed' has no implemented removal and would be a silent no-op" if key == 'embed' else ''))
        kind = key[0]
        arity = {'h': 3, 'ab': 2, 'mlp': 2, 'neuron': 3}.get(kind)
        if arity is None:
            raise RemoveSchemaError(f"remove key {key!r} names no removable component (kinds: 'h', 'ab', 'mlp', 'neuron').")
        if len(key) != arity:
            raise RemoveSchemaError(f'remove key {key!r} has the wrong arity for kind {kind!r} (expected {arity}).')
        idx = tuple((_index(key, i + 1, v, RemoveSchemaError) for i, v in enumerate(key[1:])))
        if idx[0] >= n_layer:
            raise RemoveSchemaError(f"remove key {key!r} names layer {idx[0]}, past this model's {n_layer}-layer stack — it would match no component and carve out NOTHING.")
        if kind == 'h' and idx[1] >= n_head:
            raise RemoveSchemaError(f"remove key {key!r} names head {idx[1]}, past this block's {n_head} heads — it would match no component and carve out NOTHING.")
        if kind == 'ab' and (not has_attn_bias):
            raise RemoveSchemaError(f"remove key {key!r}: this architecture writes no distinct attention output bias, so ('ab', L) matches nothing here.")
        out.add((kind,) + idx)
    return out

def split_transplant(transplant, remove=None, remove_pos=None):
    """Validate `transplant` against the declared schema and return a `TransplantPlan`, REFUSING anything else.

    Two grains, deliberately distinct:
      ("neuron", L, j): value  — SET neuron j's ACTIVATION before the down-projection (the original
                                 sufficiency edit; the grain is the activation, NOT the write).
      ("h",L,head) | ("ab",L) | ("mlp",L): W  — SET a component's additive residual WRITE, keys in the
                                 uniform `writes` convention.

    Refusals (all `TransplantSchemaError`, all typed rather than silent):
      * a non-mapping `transplant` — `remove=` is a SET, so `transplant={("mlp",0)}` is a very easy slip;
      * any key outside the two schemas above — including "embed" (named explicitly: no removal counterpart);
      * a key present in BOTH `remove` and `transplant` — the intended edit would be ambiguous;
      * a bool, negative, or non-integer index (see `_index`);
      * a WRITE transplant combined with `remove_pos` — a write substitution is whole-position by
        construction, so the pair has no defined meaning. Position scoping is expressed IN THE VALUE (carry
        the component's own write at the positions that must not change), never by this kwarg. Left
        unrefused, `remove_pos` would be silently ignored and `transplant(key→0) == remove(key)` would
        quietly stop holding.

    Keys that are well-formed but never REACHED — a layer past the stack, a head past n_head, an ("ab",L) on
    an architecture that writes no attention bias — are refused by `TransplantPlan.finish()`, which validation
    at entry structurally cannot do (it does not know this model's depth or width). That is the load-bearing
    half: without it a mis-indexed substitution is a SILENT NO-OP that every residual and closure gate passes
    cleanly (napkin 20c: the silent-wrong-answer class lives exactly where every residual closes).
    """
    if not transplant:
        return TransplantPlan({}, {})
    if not hasattr(transplant, 'items'):
        raise TransplantSchemaError(f'transplant must be a MAPPING {{key: value}}, got {type(transplant).__name__}. (`remove=` is a set; `transplant=` is a dict — passing a set of keys here is the common slip.)')
    remove = remove or set()
    neuron_tp, write_tp = ({}, {})
    for key, val in transplant.items():
        if not isinstance(key, tuple) or not key:
            raise TransplantSchemaError(f"transplant key {key!r} is not a non-empty tuple. The schema is ('neuron',L,j) for an activation substitution or {WRITE_TRANSPLANT_KINDS} for a write substitution" + (" ('embed' has no removal counterpart, so contract==direct could not gate it, and it is not substitutable)" if key == 'embed' else ''))
        if key in remove:
            raise TransplantSchemaError(f'transplant key {key!r} is ALSO in remove=. A component cannot be both zeroed and substituted; the intended edit is ambiguous. Pass it in exactly one of the two.')
        kind = key[0]
        if kind == 'neuron':
            if len(key) != 3:
                raise TransplantSchemaError(f"transplant key {key!r} is not a well-formed ('neuron', layer, j)")
            neuron_tp[_index(key, 1, key[1]), _index(key, 2, key[2])] = val
        elif kind in WRITE_TRANSPLANT_KINDS:
            want = 2 if kind in ('ab', 'mlp') else 3
            if len(key) != want:
                raise TransplantSchemaError(f"transplant key {key!r} is not a well-formed {('(kind, layer)' if want == 2 else '(kind, layer, head)')}")
            if remove_pos is not None:
                raise TransplantSchemaError(f"transplant key {key!r} (a WRITE substitution) was passed with remove_pos={remove_pos!r}. A write substitution is whole-position by construction and remove_pos would be silently ignored. To scope a substitution to some positions, carry the component's OWN write at the positions that must not change.")
            write_tp[(kind,) + tuple((_index(key, i + 1, v) for i, v in enumerate(key[1:])))] = val
        else:
            raise TransplantSchemaError(f"transplant key {key!r} names no substitutable component. Write kinds: {WRITE_TRANSPLANT_KINDS}; activation kind: 'neuron'.")
    return TransplantPlan(neuron_tp, write_tp)

class TransplantPlan:
    """One recon pass's validated substitutions, at BOTH grains, with consumption bookkeeping on each.

    A backend composes it with its own `_eff` removal closure::

        plan = split_transplant(transplant, remove, remove_pos)
        def _sub(w, key):
            return plan.write(key, w) if key in plan else _eff(w, key in remove)
        ...
        tp = plan.neurons_for(i, act.shape[1])     # per-layer activation sets, bounds-checked
        ...
        plan.finish()                              # refuses every declared key the forward never reached

    Both grains are tracked because both have the same hole. The per-layer neuron filters
    (`{j: val for (lay, j), val in ... if lay == i}`) drop a non-matching layer SILENTLY, so ("neuron", 99, j)
    and ("neuron", -1, j) would complete a run having done nothing at all — the identical failure the write
    grain's `finish()` exists to stop. Applying the discipline to one grain and not its sibling is the
    asymmetry this class removes.
    """
    __slots__ = ('_neuron', '_write', '_seen_n', '_seen_w')

    def __init__(self, neuron_tp, write_tp):
        self._neuron = dict(neuron_tp or {})
        self._write = dict(write_tp or {})
        self._seen_n, self._seen_w = (set(), set())

    def __bool__(self):
        return bool(self._neuron) or bool(self._write)

    def __contains__(self, key):
        return key in self._write

    def write(self, key, like):
        """The substituted write for `key`, shape-checked against the original write `like`, marked consumed."""
        v = np.asarray(self._write[key], np.float64)
        want = np.shape(like)
        if v.shape != want:
            raise TransplantSchemaError(f"transplant value for {key!r} has shape {v.shape}, but that component's write is {want}. The write grain is [n_positions, d_model] — the ORIGINAL contribution this substitutes.")
        if not np.all(np.isfinite(v)):
            raise TransplantSchemaError(f'transplant value for {key!r} contains NaN or inf. A non-finite write propagates silently through the rest of the forward and lands as a non-finite logit with nothing to attribute it to.')
        self._seen_w.add(key)
        return v

    def neurons_for(self, layer, width):
        """{j: value} for `layer`, each j bounds-checked against this layer's activation `width` and consumed."""
        if not self._neuron:
            return {}
        out = {}
        for (lay, j), val in self._neuron.items():
            if lay != layer:
                continue
            if j >= width:
                raise TransplantSchemaError(f"transplant key ('neuron', {lay}, {j}) is past this layer's activation width ({width}). Unrefused this is an IndexError at best and a wrong-neuron write at worst.")
            self._seen_n.add((lay, j))
            out[j] = val
        return out

    def finish(self):
        """Raise if any declared key — either grain — was never reached by the forward."""
        missed = sorted([('neuron',) + k for k in set(self._neuron) - self._seen_n] + list(set(self._write) - self._seen_w), key=repr)
        if missed:
            raise TransplantSchemaError(f"transplant keys {missed} were never reached by this forward — the substitution silently did NOTHING. Check the layer/head/neuron indices against this model's depth and width, and note that not every architecture writes every kind (Llama has no ('ab', L) attention-bias write).")

class Backend:
    """Base — subclasses (gpt2 / llama / neox) implement recon / final_norm / unembed (+ the finer readers later)."""
    name = '?'
    exact_load_kwargs = {}

    def exact_context(self):
        """Context manager for the exact + twice-differentiable true-model forward. Default: no-op."""
        import contextlib
        return contextlib.nullcontext()

    def recon(self, model, ids, remove=None, transplant=None, remove_pos=None):
        raise NotImplementedError

    def final_norm(self, model):
        raise NotImplementedError

    def unembed(self, model):
        raise NotImplementedError

    def unembed_bias(self, model):
        """The per-CLASS additive bias on the raw logits AFTER the unembed (ViT classifier heads carry one;
        decoder lm_heads do NOT). Returns a [num_labels] vector or None (default None — decoders). The fan
        names it "unembed_bias": the reference-adjusted term is ub[target] − ub[ref] (ref = foil / class-mean
        for the margin fan, 0/raw for the single-logit fan) — the unembed-side analog of the final-norm β
        term ("ln_f_bias")."""
        return None

def norm_sigma(r, center, eps=1e-05):
    """The normalization scale the fan divides by: LayerNorm centered std (center=True) vs RMSNorm RMS (center=False)."""
    r = np.asarray(r, np.float64)
    rc = r - r.mean() if center else r
    return float(np.sqrt((rc * rc).mean() + eps))

def fan_through_norm(write, gamma, sigma, d, center):
    """The signed-fan kernel, norm-aware: a component write's exact contribution to a logit direction `d` through the
    final norm. LayerNorm centers the write (w − mean); RMSNorm does not. center=True reproduces atoms.dla_dir_through_lnf."""
    w = np.asarray(write, np.float64)
    w = w - w.mean() if center else w
    return float((w * gamma / sigma * d).sum())

def norm_forward(x, gamma, beta, center, eps=1e-05):
    """The final-norm forward, norm-aware: LayerNorm y=(x−mean)/√(var+eps)·γ+β; RMSNorm y=x/√(mean(x²)+eps)·γ (no
    centering, no β). x [..., d]. center=True + β reproduces atoms.ln_forward."""
    x = np.asarray(x, np.float64)
    if center:
        xc = x - x.mean(-1, keepdims=True)
        y = xc / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps) * gamma
        return y + beta if beta is not None else y
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * gamma

def norm_jacobian(x, gamma, center, eps=1e-05):
    """The EXACT final-norm Jacobian d(norm(x))/dx [d,d] for a single vector x [d], norm-aware. LayerNorm:
    (γ/σ)·[(I−11ᵀ/d) − x_c x_cᵀ/(d(var+eps))]; RMSNorm: (γ/rms)·[I − x xᵀ/(d·rms²)] (no centering projection).
    center=True reproduces atoms.ln_jacobian."""
    x = np.asarray(x, np.float64)
    gamma = np.asarray(gamma, np.float64)
    d = x.shape[0]
    if center:
        xc = x - x.mean()
        var = float((xc * xc).mean())
        sig = math.sqrt(var + eps)
        return gamma[:, None] * (np.eye(d) - np.ones((d, d)) / d - np.outer(xc, xc) / (d * (var + eps))) / sig
    rms = math.sqrt(float((x * x).mean()) + eps)
    return gamma[:, None] / rms * (np.eye(d) - np.outer(x, x) / (d * rms * rms))

def shadow_through_norm(x, v, gamma, center, eps=1e-05):
    """The LN/RMS-SHADOW, norm-aware: how much of a write direction `v` survives the final norm CAUSALLY at residual
    `x` — ‖J·v‖/‖naive‖, J the exact norm Jacobian, naive = (γ/σ)·(v centered iff LayerNorm). ≈1 = real (v ⊥ the
    σ-inflating direction); ≪1 = a shadow (v aligned with x inflates σ and is divided out). LayerNorm: centering
    projection P + σ on the centered residual; RMSNorm: no centering, rms in place of σ. center=True reproduces
    atoms.ln_shadow_factor."""
    x = np.asarray(x, np.float64)
    v = np.asarray(v, np.float64)
    gamma = np.asarray(gamma, np.float64)
    d = x.shape[0]
    if center:
        xc = x - x.mean()
        var = float((xc * xc).mean())
        sig = math.sqrt(var + eps)
        J = gamma[:, None] * (np.eye(d) - np.ones((d, d)) / d - np.outer(xc, xc) / (d * (var + eps))) / sig
        naive = gamma / sig * (v - v.mean())
    else:
        rms = math.sqrt(float((x * x).mean()) + eps)
        J = gamma[:, None] / rms * (np.eye(d) - np.outer(x, x) / (d * rms * rms))
        naive = gamma / rms * v
    return float(np.linalg.norm(J @ v) / (np.linalg.norm(naive) + 1e-12))
