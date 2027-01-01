"""The GPT-2 backend — the reference implementation of the read-contract, and the OWNER of the GPT-2 recon.

The LayerNorm / gelu_new / absolute-position / tied-embedding family. `recon_forward` (the whole forward re-derived
from the weights, nothing trusted) lives HERE — the backend owns its recon; the agnostic readers (`readers.py`) and
the legacy higher reads (`native_compiler.py`) route through it. Stage-1 dissolution: recon moved out of
native_compiler into this backend, reversing the earlier wrap (the backend no longer depends on native_compiler — it
depends only on `atoms` + the `backends` contract, so the import graph is acyclic).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import numpy as np
from ..atoms import ln_forward, attn_scores_qk, attn_pattern
from . import Backend, split_transplant, validate_remove
try:
    _erf = _wb_from_optional_one('scipy.special', 'erf', extra='symbolic')
except Exception:
    _erf_vec = np.vectorize(math.erf)

    def _erf(x):
        return _erf_vec(np.asarray(x, np.float64))

def npd(t):
    return t.detach().double().numpy()

def gelu_new(x):
    """The GPT-2 gelu_new, from the formula (NOT a captured activation) — the rung forward_recon convention."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def gelu_new_prime(x):
    """The EXACT derivative of `gelu_new` (the tanh form differentiated, not a finite difference) — the activation
    slope the controller multiplier needs (readers.neuron_controller): d/dx [0.5x(1+tanh(z))], z = c(x+ax³),
    c=√(2/π), a=0.044715."""
    c = np.sqrt(2.0 / np.pi)
    a = 0.044715
    z = c * (x + a * x ** 3)
    t = np.tanh(z)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * c * (1.0 + 3.0 * a * x ** 2)

def gelu_erf(x):
    """The EXACT erf-GELU, x·Φ(x). `gelu_new` (the tanh APPROX) is NOT byte-faithful to GPT-2-ARCHITECTURE
    checkpoints trained with the exact GELU (config `activation_function="gelu"`, e.g. Cerebras-GPT): recon on
    such a model closes only to ~5e-2 under gelu_new, ~1e-13 under this."""
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))

def gelu_erf_prime(x):
    """d/dx [x·Φ(x)] = Φ(x) + x·φ(x) — the exact-GELU controller slope (the erf-config analog of gelu_new_prime;
    a config-'gelu' GPT-2-arch model needs THIS prime for the controller-grain reads, not gelu_new_prime)."""
    x = np.asarray(x, np.float64)
    return 0.5 * (1.0 + _erf(x / math.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def _gelu_for(cfg):
    """The MLP activation the recon must use, CONFIG-DRIVEN: the exact erf-GELU for `activation_function="gelu"`
    (Cerebras-GPT and other exact-GELU GPT-2-arch checkpoints), else `gelu_new` (the GPT-2 tanh-approx default,
    which also covers 'gelu_new' / 'gelu_pytorch_tanh')."""
    return gelu_erf if getattr(cfg, 'activation_function', 'gelu_new') == 'gelu' else gelu_new

def gelu_prime_for(cfg):
    """The activation DERIVATIVE matching `_gelu_for` — for controller-grain reads on a config-'gelu' model."""
    return gelu_erf_prime if getattr(cfg, 'activation_function', 'gelu_new') == 'gelu' else gelu_new_prime

def _ln_eps(model):
    """The LayerNorm epsilon the recon and every accessor use: READ from `model.config.layer_norm_epsilon` (s141,
    exact-rounding B1-F2), never hardcoded. GPT-2's default is `1e-5`, so every default model's recon is byte-identical to the
    hardcoded one it replaces; a v2 layer declares `0` (`construct/world.build_model(layer_norm_epsilon=...)`)."""
    return model.config.layer_norm_epsilon
SITE_HIDDEN = 'hidden'
SITE_RESID = 'resid'
SITE_RESID_FINAL = 'resid_final'
SUB_ATTN = 'attn'
SUB_MLP = 'mlp'
'The site tags a `round_at` hook is called with, as tuples, in this order per block `L` (then once at the end):\n\n    (SITE_RESID, L, SUB_ATTN)   the residual immediately after block L\'s attention write is summed in (it then enters\n                                ln_2 and is `internals[L]["ln2_in"]`)\n    (SITE_HIDDEN, L)            block L\'s MLP hidden activation, AFTER the activation and BEFORE the per-neuron\n                                carve-out and `c_proj` (it is `internals[L]["act"]`)\n    (SITE_RESID, L, SUB_MLP)    the residual immediately after block L\'s MLP write is summed in (it is block L+1\'s\n                                `resid_in`)\n    (SITE_RESID_FINAL,)         the residual entering ln_f (it is the returned `resid_final`)\n\ni.e. `("resid", L, "attn")`, `("hidden", L)`, `("resid", L, "mlp")`, `("resid_final",)`. These are the FIELD sites only:\na layer\'s outputs, never an intermediate inside a LayerNorm, an attention pattern or a pre-activation.'

class RoundAtRefusal(TypeError):
    """`recon_forward(round_at=...)`'s hook returned something that is not a float64 numpy array of the site's shape.
    The recon never rounds by itself and never coerces a hook's return: a hook that changed the array's shape, its
    dtype (which would silently move the rest of the forward to another arithmetic) or its type is refused at the
    first site it returns from.

    The public fields are `site` (the site tuple), `expected_shape`, `offered_type` (the type's name),
    `offered_shape` and `offered_dtype` (the dtype's name; both `None` for a non-array)."""

    def __init__(self, message, *, site=None, expected_shape=None, offered_type=None, offered_shape=None, offered_dtype=None):
        super().__init__(message)
        self.site = site
        self.expected_shape = expected_shape
        self.offered_type = offered_type
        self.offered_shape = offered_shape
        self.offered_dtype = offered_dtype

def _at_site(round_at, site, t):
    """Apply the caller's `round_at` hook at one field site; refuse a malformed return (`RoundAtRefusal`)."""
    out = round_at(site, t)
    if not isinstance(out, np.ndarray) or out.dtype != np.float64 or out.shape != t.shape:
        is_arr = isinstance(out, np.ndarray)
        raise RoundAtRefusal(f"round_at at site {site!r} returned {type(out).__name__}{(f' {out.dtype} {out.shape}' if is_arr else '')}; the recon takes back only a float64 ndarray of the site's shape {t.shape} (it never coerces a hook's return)", site=site, expected_shape=t.shape, offered_type=type(out).__name__, offered_shape=out.shape if is_arr else None, offered_dtype=str(out.dtype) if is_arr else None)
    return out

def recon_forward(model, ids, remove=None, transplant=None, remove_pos=None, round_at=None):
    """Re-derive the whole forward of `model` on token-id list `ids` FROM THE WEIGHTS (model must be .double().eval()).
    Every LayerNorm uses the config's epsilon (`model.config.layer_norm_epsilon`, s141; GPT-2's default 1e-5).
    `round_at` (s141, exact-rounding B1-F2) = None -> the recon as it always was (it NEVER rounds by itself); else a caller-
    supplied callable `(site, array) -> array` applied at the FIELD sites only, in the order the module constants'
    docstring declares: `(SITE_RESID, L, SUB_ATTN)` after each attention write is summed in, `(SITE_HIDDEN, L)` on the
    MLP activation before the per-neuron carve-out and `c_proj`, `(SITE_RESID, L, SUB_MLP)` after each MLP write is
    summed in, `(SITE_RESID_FINAL,)` entering ln_f. Its return must be a float64 ndarray of the site's shape
    (`RoundAtRefusal` otherwise). The rounded values are what the rest of the forward consumes and what `resid_final`,
    `internals[L]["ln2_in"]`, `["act"]` and `["resid_in"]` report; `writes` keep the writes as computed, so under a
    residual hook the writes no longer sum to `resid_final` by the hook's rounding.
    `remove` = a set of component keys (("h",i,hh) / ("ab",i) / ("mlp",i) / ("neuron",i,j)) whose writes are ZEROED — the FROM-WEIGHTS
    EXACT REMOVAL (route b): a deterministic re-forward (the removed write doesn't enter the residual, so its DIRECT and
    INDIRECT/downstream effects are both gone), NOT a hook ablation. remove=None -> the full forward (the fan is exact).
    `transplant` carries TWO grains (`backends.split_transplant`; anything outside the schema RAISES
    `TransplantSchemaError` rather than being silently absorbed): {("neuron",i,j): val} SETS neuron j's activation to
    `val` before c_proj (the sufficiency edit — set a firing and let it propagate, NOT a circular readout-add); and
    {("h",i,hd) | ("ab",i) | ("mlp",i): W} SETS that component's additive residual WRITE to `W` [T,D] — the
    counterfactual-substitution surface, of which removal is the W=0 case (`transplant(key→0) == remove(key)`, gated
    contract==direct in `--removal-check`). Still a deterministic re-forward from the weights, NOT a hook.
    `remove_pos` = None -> zero the removed write at EVERY
    position (whole-component); an int -> zero it only at that read position (the read-position-scoped carve-out).
    Returns:
      logits      [T, vocab]   — re-derived; certified == model to machine-zero in self_test_tiny_lab2
      resid_final [T, D]        — the residual entering ln_f
      writes      {key: [T,D]}  — every additive write (the ORIGINAL contributions, for the fan); COMPLETE (sum to resid)
      internals   {i: dict}     — per-layer (ln2_in, pre, act, pat) for the stage-3 per-neuron read
    Unembed = lm_head.weight (correct for tied [tiny_lab2] AND untied [rungs/grok])."""
    remove = remove or set()

    def _eff(w, removed):
        if not removed:
            return w
        if remove_pos is None:
            return np.zeros_like(w)
        w = np.array(w, copy=True)
        w[remove_pos] = 0.0
        return w
    plan = split_transplant(transplant, remove, remove_pos)

    def _sub(w, key):
        return plan.write(key, w) if key in plan else _eff(w, key in remove)
    cfg = model.config
    remove = validate_remove(remove, cfg.n_layer, cfg.n_head)
    L, NH, D = (cfg.n_layer, cfg.n_head, cfg.n_embd)
    DH = D // NH
    eps = _ln_eps(model)
    m = model
    wte = npd(m.transformer.wte.weight)
    wpe = npd(m.transformer.wpe.weight)
    U = npd(m.lm_head.weight)
    lnfw = npd(m.transformer.ln_f.weight)
    lnfb = npd(m.transformer.ln_f.bias)
    n = len(ids)
    x = wte[list(ids)] + wpe[np.arange(n)]
    writes = {'embed': x.copy()}
    internals = {}
    for i in range(L):
        h_ = m.transformer.h[i]
        ln1w = npd(h_.ln_1.weight)
        ln1b = npd(h_.ln_1.bias)
        ln2w = npd(h_.ln_2.weight)
        ln2b = npd(h_.ln_2.bias)
        caW = npd(h_.attn.c_attn.weight)
        cab = npd(h_.attn.c_attn.bias)
        apW = npd(h_.attn.c_proj.weight)
        apb = npd(h_.attn.c_proj.bias)
        fcW = npd(h_.mlp.c_fc.weight)
        fcb = npd(h_.mlp.c_fc.bias)
        pjW = npd(h_.mlp.c_proj.weight)
        pjb = npd(h_.mlp.c_proj.bias)
        resid_in = x.copy()
        h = ln_forward(x, ln1w, ln1b, eps)
        qkv = h @ caW + cab
        Q, Kk, V = (qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:])
        z = np.zeros((n, D))
        pats = {}
        head_sub = None
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            pat = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH))
            full = pat @ V[:, sl]
            hw = full @ apW[sl, :]
            writes['h', i, hd] = hw
            pats[hd] = pat
            if ('h', i, hd) in plan:
                z[:, sl] = 0.0
                sub = plan.write(('h', i, hd), hw)
                head_sub = sub if head_sub is None else head_sub + sub
            else:
                z[:, sl] = _eff(full, ('h', i, hd) in remove)
        bias_w = _sub(np.broadcast_to(apb, (n, D)), ('ab', i))
        writes['ab', i] = np.broadcast_to(apb, (n, D)).copy()
        attn_out = z @ apW + bias_w
        x = x + (attn_out if head_sub is None else attn_out + head_sub)
        if round_at is not None:
            x = _at_site(round_at, (SITE_RESID, i, SUB_ATTN), x)
        ln2_in = x.copy()
        pre = ln_forward(x, ln2w, ln2b, eps) @ fcW + fcb
        act = _gelu_for(cfg)(pre)
        if round_at is not None:
            act = _at_site(round_at, (SITE_HIDDEN, i), act)
        nrm = [k[2] for k in remove if isinstance(k, tuple) and len(k) == 3 and (k[0] == 'neuron') and (k[1] == i)]
        tp = plan.neurons_for(i, act.shape[1])
        act_w = act
        if nrm or tp:
            act_w = act.copy()
            if nrm:
                if remove_pos is None:
                    act_w[:, nrm] = 0.0
                else:
                    act_w[remove_pos, nrm] = 0.0
            for j, val in tp.items():
                act_w[:, j] = val
        mout = act_w @ pjW + pjb
        writes['mlp', i] = mout
        internals[i] = {'resid_in': resid_in, 'ln2_in': ln2_in, 'mlp_in': ln2_in, 'pre': pre, 'act': act, 'pat': pats}
        x = x + _sub(mout, ('mlp', i))
        if round_at is not None:
            x = _at_site(round_at, (SITE_RESID, i, SUB_MLP), x)
    plan.finish()
    if round_at is not None:
        x = _at_site(round_at, (SITE_RESID_FINAL,), x)
    resid_final = x.copy()
    logits = ln_forward(x, lnfw, lnfb, eps) @ U.T
    return (logits, resid_final, writes, internals)

class GPT2Backend(Backend):
    exact_load_kwargs = {'attn_implementation': 'eager'}
    name = 'gpt2'

    def recon(self, model, ids, remove=None, transplant=None, remove_pos=None):
        return recon_forward(model, ids, remove=remove, transplant=transplant, remove_pos=remove_pos)

    def final_norm(self, model):
        return (npd(model.transformer.ln_f.weight), npd(model.transformer.ln_f.bias), True, _ln_eps(model))

    def unembed(self, model):
        return npd(model.lm_head.weight)

    def mlp_neuron_writes(self, model, layer):
        """Per-neuron WRITE rows [n_inner, d_model] + the c_proj bias [d_model]. GPT-2 c_proj is Conv1D
        (weight [n_inner, d_model]); row j = weight[j]."""
        mlp = model.transformer.h[layer].mlp
        return (npd(mlp.c_proj.weight), npd(mlp.c_proj.bias))

    def mlp_in_proj(self, model, layer):
        """The MLP INPUT projection [d_model, d_mlp] (the read into the hidden — the selector for mlp_sources). GPT-2
        c_fc is Conv1D weight [d_model, n_inner]."""
        return npd(model.transformer.h[layer].mlp.c_fc.weight)

    def mlp_norm(self, model, layer):
        """The pre-MLP norm (ln_2): (gamma, center, eps). LayerNorm -> center=True."""
        return (npd(model.transformer.h[layer].ln_2.weight), True, _ln_eps(model))

    def mlp_pre(self, model, layer):
        """EVERYTHING the per-neuron PRE-ACTIVATION needs, at the raw-residual grain (the neuron_controller read):
        (gamma, beta_or_None, center, eps, in_bias_or_None). GPT-2: ln_2 LayerNorm (γ, β, center=True) + the c_fc bias
        [n_inner]. With these, u_j = k_read·a/σ + c₀ is an exact identity (a = the residual's component on the γ-folded
        read axis; c₀ = β·r_j + in_bias[j])."""
        h_ = model.transformer.h[layer]
        return (npd(h_.ln_2.weight), npd(h_.ln_2.bias), True, _ln_eps(model), npd(h_.mlp.c_fc.bias))

    def attn_norm(self, model, layer):
        """The pre-ATTENTION norm (ln_1): (gamma, center, eps). LayerNorm -> center=True."""
        return (npd(model.transformer.h[layer].ln_1.weight), True, _ln_eps(model))

    def attn_value_path(self, model, layer):
        """The REALIZED value path of attention `layer` — everything needed to recompute V exactly as the recon does:
        (ln_gamma, ln_beta, eps, Wv [d, NH, DH], bv [NH, DH]). GPT-2: ln_1 + the c_attn V third (weight columns +
        bias slice), head h owning sub-dims [h·DH, (h+1)·DH). The substrate of `head_source_split` (A30)."""
        h_ = model.transformer.h[layer]
        caW = npd(h_.attn.c_attn.weight)
        cab = npd(h_.attn.c_attn.bias)
        D = model.config.n_embd
        NH = model.config.n_head
        DH = D // NH
        return (npd(h_.ln_1.weight), npd(h_.ln_1.bias), _ln_eps(model), caW[:, 2 * D:].reshape(D, NH, DH), cab[2 * D:].reshape(NH, DH))

    def attn_qk_path(self, model, layer, n=None):
        """The REALIZED query/key path of attention `layer` — everything needed to recompute the pre-softmax
        SCORES exactly as the recon does: (ln_gamma, ln_beta, eps, Wq [d, NH, DH], bq [NH, DH], Wk, bk, scale).
        GPT-2: ln_1 + the c_attn Q and K thirds (weight columns + bias slices); `scale` honors the config's
        scale_attn_weights (1/√DH) and scale_attn_by_inverse_layer_idx flags. The substrate of
        `query_score_account` (A31). `n` (the sequence length) is accepted for accessor-signature parity with the
        RoPE backends and IGNORED here — GPT-2 has no per-position rotation, so the plain 8-tuple is position-free
        (the NeoX accessor appends cos/sin/rot; the reader branches on the tuple length)."""
        h_ = model.transformer.h[layer]
        caW = npd(h_.attn.c_attn.weight)
        cab = npd(h_.attn.c_attn.bias)
        D = model.config.n_embd
        NH = model.config.n_head
        DH = D // NH
        scale = 1.0
        if getattr(model.config, 'scale_attn_weights', True):
            scale /= float(DH) ** 0.5
        if getattr(model.config, 'scale_attn_by_inverse_layer_idx', False):
            scale /= float(layer + 1)
        return (npd(h_.ln_1.weight), npd(h_.ln_1.bias), _ln_eps(model), caW[:, :D].reshape(D, NH, DH), cab[:D].reshape(NH, DH), caW[:, D:2 * D].reshape(D, NH, DH), cab[D:2 * D].reshape(NH, DH), scale)

    def embed_matrix(self, model):
        """The INPUT token-embedding matrix [V, d] (wte; the in-side of vocab_exposure). GPT-2 TIES it to lm_head."""
        return npd(model.transformer.wte.weight)

    def head_qkv_reads(self, model, layer):
        """The per-head Q/K/V READ matrices (Wq, Wk, Wv), each [d_model, n_head, head_dim] — the c_attn columns that
        feed head h's query/key/value (the READ-side dual of the write rows; the direction_exposure substrate).
        GPT-2 c_attn Conv1D [d, 3d] = [Q | K | V], head h owning sub-dims [h·DH, (h+1)·DH)."""
        caW = npd(model.transformer.h[layer].attn.c_attn.weight)
        D = model.config.n_embd
        NH = model.config.n_head
        DH = D // NH
        return (caW[:, :D].reshape(D, NH, DH), caW[:, D:2 * D].reshape(D, NH, DH), caW[:, 2 * D:].reshape(D, NH, DH))

    def head_out_proj(self, model, layer):
        """The per-head OUTPUT rows [n_head, head_dim, d_model] — head h's slice of the attention output projection
        (the WRITE-side dual of head_qkv_reads: head h's residual write is z_h @ O_h). GPT-2 c_proj is Conv1D
        (weight [d, d], out = z @ W), so O_h = weight[h·DH:(h+1)·DH, :]."""
        W = npd(model.transformer.h[layer].attn.c_proj.weight)
        D = model.config.n_embd
        NH = model.config.n_head
        DH = D // NH
        return W.reshape(NH, DH, D)

    def block_forward(self, model, layer, x):
        """Run transformer block `layer` on residual x [T, d_model] from the weights -> the residual AFTER the block.
        The per-block / suffix-forward primitive (a weight change at layer k needs only blocks k+1.. re-run). Plain
        forward of one block (no removal/internals capture)."""
        x = np.asarray(x, np.float64)
        h_ = model.transformer.h[layer]
        D = model.config.n_embd
        NH = model.config.n_head
        DH = D // NH
        n = x.shape[0]
        caW = npd(h_.attn.c_attn.weight)
        cab = npd(h_.attn.c_attn.bias)
        eps = _ln_eps(model)
        hn = ln_forward(x, npd(h_.ln_1.weight), npd(h_.ln_1.bias), eps)
        qkv = hn @ caW + cab
        Q, Kk, V = (qkv[:, :D], qkv[:, D:2 * D], qkv[:, 2 * D:])
        z = np.zeros((n, D))
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            z[:, sl] = attn_pattern(attn_scores_qk(Q[:, sl], Kk[:, sl], DH)) @ V[:, sl]
        x = x + (z @ npd(h_.attn.c_proj.weight) + npd(h_.attn.c_proj.bias))
        pre = ln_forward(x, npd(h_.ln_2.weight), npd(h_.ln_2.bias), eps) @ npd(h_.mlp.c_fc.weight) + npd(h_.mlp.c_fc.bias)
        return x + (_gelu_for(model.config)(pre) @ npd(h_.mlp.c_proj.weight) + npd(h_.mlp.c_proj.bias))

    def head_qk_pattern(self, model, layer, head, resid_q, resid_k):
        """The head's causal-softmax attention PATTERN [n,n], recomputed from a QUERY-path residual and a KEY-path
        residual SEPARATELY (so an upstream write can be removed from keys vs queries — the K/Q-composition split).
        resid_q/resid_k [n, d_model] are block-INPUT residuals (before ln_1). GPT-2: ln_1 (LayerNorm) -> c_attn QK
        slices (+ the load-bearing c_attn bias); no RoPE."""
        h_ = model.transformer.h[layer]
        D = model.config.n_embd
        DH = D // model.config.n_head
        ca_w = npd(h_.attn.c_attn.weight)
        ca_b = npd(h_.attn.c_attn.bias)
        s = slice(head * DH, (head + 1) * DH)
        g, b, eps = (npd(h_.ln_1.weight), npd(h_.ln_1.bias), _ln_eps(model))
        Q = ln_forward(np.asarray(resid_q, np.float64), g, b, eps) @ ca_w[:, :D][:, s] + ca_b[:D][s]
        K = ln_forward(np.asarray(resid_k, np.float64), g, b, eps) @ ca_w[:, D:2 * D][:, s] + ca_b[D:2 * D][s]
        return attn_pattern(attn_scores_qk(Q, K, DH))
GPT2 = GPT2Backend()
