"""The Llama/Qwen2 backend — RMSNorm + RoPE(full) + SwiGLU + GQA, serial residual, qkv-bias auto-detect, tied or
untied embeddings. Extracted from llama_port.py (the 70B streaming reader's resident path).

Stage 1b: `recon` (resident) + `final_norm` (RMSNorm, no centering, no bias) + `unembed`. The SwiGLU
`neuron_decompose` / `mlp_sources` trace + the planted self-test (stranded in the 06-refusal-circuit demos) consolidate
HERE when the finer readers are parametrized; the off-disk streaming path lands with the streaming variant. Attention
writes are PER-HEAD (`("h",i,hh)`, uniform with gpt2); o_proj has no output bias (no `("ab",i)`).

THE ROTARY RULE (A15, 2026-11-17, lane LLAMA15): `_cfg_from` carries the config's `rope_scaling`; `_cos_sin` applies the
"llama3" rule (Llama-3.1) and leaves None/"default" unchanged; every other rope type is a typed `RopeScalingRefusal`.
Gated by `--llama-family-check` (`_check_llama_family.py`): a planted llama3 model on which the backend FAILS without
the rule and ties with it.
"""
import math
import numpy as np
from . import Backend, softmax_causal, split_transplant, validate_remove

def npd(t):
    return t.detach().double().numpy()

def rms_forward(x, gamma, eps):
    """RMSNorm (fp64): x / sqrt(mean(x^2)+eps) * gamma. No mean-subtract, no bias."""
    v = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x / v * gamma

def silu(x):
    return x / (1.0 + np.exp(-x))

def silu_prime(x):
    """The exact SiLU derivative: σ(x)·(1 + x·(1 − σ(x))) — the SwiGLU gain grain (`swiglu_layer_gain`)."""
    s = 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))
    return s * (1.0 + np.asarray(x, np.float64) * (1.0 - s))

class RopeScalingRefusal(ValueError):
    """TYPED REFUSAL for a `rope_scaling` this backend does not implement (A15, 2026-11-17). The backend computes the
    default table and the "llama3" rule (Llama-3.1); every other rope type ("linear", "dynamic", "yarn", "longrope",
    ...) and an ill-formed llama3 dict REFUSE here, never silently read as the default table."""

def _rope_kind(scaling):
    """The rope type a `rope_scaling` value names: None for no scaling, else the "rope_type" key (or the legacy
    "type"). A non-dict value is refused."""
    if scaling is None:
        return None
    if not isinstance(scaling, dict):
        raise RopeScalingRefusal(f'rope_scaling {scaling!r} is not a dict')
    return scaling.get('rope_type', scaling.get('type'))

def _rope_inv_freq(head_dim, theta, scaling=None):
    """The rotary inverse frequencies [head_dim/2], fp64. scaling None / "default": theta^(-2i/d), unchanged. "llama3"
    (transformers 4.57.3 `modeling_rope_utils._compute_llama3_parameters`, its attention factor 1.0): with
    lambda_i = 2*pi/inv_i, lambda_hi = C/f_hi, lambda_lo = C/f_lo -- lambda_i < lambda_hi kept, lambda_i > lambda_lo
    divided by f, between them (1 - s)*inv/f + s*inv with s = (C/lambda_i - f_lo)/(f_hi - f_lo). Computed in fp64
    (HF computes it in fp32: a declared difference of the reference, not of the network). Other types REFUSE."""
    inv = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    kind = _rope_kind(scaling)
    if kind in (None, 'default'):
        return inv
    if kind != 'llama3':
        raise RopeScalingRefusal(f'rope_scaling type {kind!r} is not implemented by the llama backend (default and llama3 only); refused, never read as the default table')
    try:
        f = float(scaling['factor'])
        f_lo = float(scaling['low_freq_factor'])
        f_hi = float(scaling['high_freq_factor'])
        C = float(scaling['original_max_position_embeddings'])
    except (KeyError, TypeError, ValueError) as e:
        raise RopeScalingRefusal(f'llama3 rope_scaling {scaling!r} lacks a well-formed key: {e!r}') from e
    if not (f > 0 and f_lo > 0 and (f_hi > f_lo) and (C > 0)):
        raise RopeScalingRefusal(f'llama3 rope_scaling {scaling!r} outside its domain (factor, low > 0, high > low, C > 0)')
    lam = 2.0 * math.pi / inv
    lam_lo, lam_hi = (C / f_lo, C / f_hi)
    s = (C / lam - f_lo) / (f_hi - f_lo)
    return np.where(lam < lam_hi, inv, np.where(lam > lam_lo, inv / f, (1.0 - s) * inv / f + s * inv))

def _cos_sin(n, head_dim, theta, scaling=None):
    """HF Llama/Qwen RoPE table: emb = cat(freqs, freqs); cos/sin over the FULL head_dim. [n, head_dim] fp64.
    `scaling` = the config's rope_scaling (None/"default" unchanged; "llama3" applied; any other type REFUSES)."""
    inv = _rope_inv_freq(head_dim, theta, scaling)
    fr = np.outer(np.arange(n, dtype=np.float64), inv)
    emb = np.concatenate([fr, fr], axis=-1)
    return (np.cos(emb), np.sin(emb))

def _rope(t, cos, sin):
    half = t.shape[-1] // 2
    x1, x2 = (t[..., :half], t[..., half:])
    rot = np.concatenate([-x2, x1], axis=-1)
    return t * cos[:, None, :] + rot * sin[:, None, :]

def _recon_core(get, cfg, ids, qkv_bias, remove=None, transplant=None, remove_pos=None):
    """Re-derive the whole Llama/Qwen2 forward FROM THE WEIGHTS via `get(tensor_name)`. Returns (logits, x_final, writes,
    internals). writes = {"embed", ("h",i,hh), ("mlp",i)} the additive residual-stream writes (sum to x_final; the fan
    reads these). remove = a set of ("h",i,hh)/("mlp",i)/("neuron",i,j) keys whose writes are ZEROED in the re-derivation
    — the FROM-WEIGHTS removal (route b): direct AND downstream effects gone, NOT a hook. transplant SETS neuron
    ACTIVATIONS ({("neuron",i,j): val}, the sufficiency edit) or component WRITES ({("h",i,hh) | ("mlp",i): W [n,H]},
    the counterfactual substitution of which removal is the W=0 case); anything outside that schema RAISES
    `TransplantSchemaError`. NOTE Llama has no ("ab",i) attention-bias write (o_proj carries no output bias), so an
    ("ab",i) transplant is refused here by `finish()` as never-reached. remove_pos = None -> whole-component; an int ->
    only at that read position."""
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
    L, NH, NKV, H, HD = (cfg['L'], cfg['NH'], cfg['NKV'], cfg['H'], cfg['HD'])
    remove = validate_remove(remove, L, NH, has_attn_bias=False)
    eps, theta, rep = (cfg['eps'], cfg['theta'], NH // NKV)
    n = len(ids)
    emb = get('model.embed_tokens.weight')
    U = emb if cfg['tie'] else get('lm_head.weight')
    x = emb[list(ids)].astype(np.float64).copy()
    cos, sin = _cos_sin(n, HD, theta, cfg.get('scaling'))
    scale = 1.0 / math.sqrt(HD)
    writes = {'embed': x.copy()}
    internals = {}
    for i in range(L):
        p = f'model.layers.{i}.'
        resid_in = x.copy()
        h = rms_forward(x, get(p + 'input_layernorm.weight'), eps)
        q = h @ get(p + 'self_attn.q_proj.weight').T
        k = h @ get(p + 'self_attn.k_proj.weight').T
        v = h @ get(p + 'self_attn.v_proj.weight').T
        if qkv_bias:
            q = q + get(p + 'self_attn.q_proj.bias')
            k = k + get(p + 'self_attn.k_proj.bias')
            v = v + get(p + 'self_attn.v_proj.bias')
        q = _rope(q.reshape(n, NH, HD), cos, sin)
        k = _rope(k.reshape(n, NKV, HD), cos, sin)
        v = v.reshape(n, NKV, HD)
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        z = np.zeros((n, NH * HD))
        pats = {}
        for hh in range(NH):
            pat = softmax_causal(q[:, hh] @ k[:, hh].T * scale)
            pats[hh] = pat
            z[:, hh * HD:(hh + 1) * HD] = pat @ v[:, hh]
        o_proj = get(p + 'self_attn.o_proj.weight')
        attn_acc = np.zeros((n, H))
        for hh in range(NH):
            sl = slice(hh * HD, (hh + 1) * HD)
            head_w = z[:, sl] @ o_proj[:, sl].T
            writes['h', i, hh] = head_w.copy()
            attn_acc = attn_acc + _sub(head_w, ('h', i, hh))
        x = x + attn_acc
        mlp_in = x.copy()
        h2 = rms_forward(x, get(p + 'post_attention_layernorm.weight'), eps)
        act = silu(h2 @ get(p + 'mlp.gate_proj.weight').T) * (h2 @ get(p + 'mlp.up_proj.weight').T)
        internals[i] = {'act': act.copy(), 'resid_in': resid_in, 'mlp_in': mlp_in, 'pat': pats}
        nrm = [key[2] for key in remove if isinstance(key, tuple) and len(key) == 3 and (key[0] == 'neuron') and (key[1] == i)]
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
        mlp_out = act_w @ get(p + 'mlp.down_proj.weight').T
        writes['mlp', i] = mlp_out.copy()
        x = x + _sub(mlp_out, ('mlp', i))
    plan.finish()
    logits = rms_forward(x, get('model.norm.weight'), eps) @ U.T
    return (logits, x, writes, internals)

def _cfg_from(c):
    """Arch params from an HF config object OR a config.json dict (one shape, both sources)."""
    g = (lambda k, d=None: getattr(c, k, d)) if not isinstance(c, dict) else lambda k, d=None: c.get(k, d)
    H, NH = (g('hidden_size'), g('num_attention_heads'))
    rs = g('rope_scaling')
    _rope_kind(rs)
    return {'L': g('num_hidden_layers'), 'NH': NH, 'NKV': g('num_key_value_heads', NH), 'H': H, 'HD': g('head_dim') or H // NH, 'eps': g('rms_norm_eps', 1e-06), 'theta': g('rope_theta', 10000.0), 'tie': bool(g('tie_word_embeddings', False)), 'scaling': dict(rs) if rs else None}

def _resident_getter(model):
    tbl = dict(model.named_parameters())
    tbl.update(dict(model.named_buffers()))
    qkv_bias = 'model.layers.0.self_attn.q_proj.bias' in tbl
    return (lambda name: npd(tbl[name]), qkv_bias)

class LlamaBackend(Backend):
    exact_load_kwargs = {'attn_implementation': 'eager'}
    name = 'llama'

    def recon(self, model, ids, remove=None, transplant=None, remove_pos=None):
        get, qkv_bias = _resident_getter(model)
        logits, x_final, writes, internals = _recon_core(get, _cfg_from(model.config), ids, qkv_bias, remove=remove, transplant=transplant, remove_pos=remove_pos)
        return (logits, x_final, writes, internals)

    def final_norm(self, model):
        return (npd(model.model.norm.weight), None, False, float(getattr(model.config, 'rms_norm_eps', 1e-06)))

    def unembed(self, model):
        emb = npd(model.model.embed_tokens.weight)
        return emb if bool(getattr(model.config, 'tie_word_embeddings', False)) else npd(model.lm_head.weight)

    def mlp_neuron_writes(self, model, layer):
        """Per-neuron WRITE rows [n_inner, d_model] + the down-proj bias (None — SwiGLU down_proj is bias-free).
        Llama down_proj is Linear (weight [d_model, n_inner]); row j = down.weight[:, j]."""
        return (npd(model.model.layers[layer].mlp.down_proj.weight).T, None)

    def mlp_in_proj(self, model, layer):
        """The MLP INPUT projection [d_model, d_mlp] (the selector for mlp_sources). SwiGLU's GATE is the selector
        (the trace reads gate_proj); gate_proj is Linear [n_inner, d_model], so [d_model, n_inner] = gate_proj.weight.T."""
        return npd(model.model.layers[layer].mlp.gate_proj.weight).T

    def mlp_norm(self, model, layer):
        """The pre-MLP norm (post_attention_layernorm, RMSNorm): (gamma, center=False, eps)."""
        return (npd(model.model.layers[layer].post_attention_layernorm.weight), False, float(getattr(model.config, 'rms_norm_eps', 1e-06)))

    def mlp_up_proj(self, model, layer):
        """The SwiGLU UP projection [d_model, d_mlp] — the neuron's SECOND read column set (act = silu(gate)·up;
        `mlp_in_proj` is the GATE). The `readers.swiglu_layer_gain` substrate."""
        return npd(model.model.layers[layer].mlp.up_proj.weight).T

    def mlp_pre(self, model, layer):
        """The per-neuron PRE-ACTIVATION constants (the neuron_controller read): (gamma, beta_or_None, center, eps,
        in_bias_or_None). Llama: RMSNorm (no β, center=False), gate_proj bias-free. GRAIN: the u-identity covers the
        SwiGLU GATE pre-activation (mlp_in_proj = gate_proj); the scalar controller map (act = f(u)) does NOT apply —
        SwiGLU's activation is silu(gate)·up, not a scalar function of one pre-activation. The RESPONSE account at
        this grain is `readers.swiglu_layer_gain` (both read paths; gated --controller-check (8))."""
        return (npd(model.model.layers[layer].post_attention_layernorm.weight), None, False, float(getattr(model.config, 'rms_norm_eps', 1e-06)), None)

    def attn_norm(self, model, layer):
        """The pre-ATTENTION norm (input_layernorm, RMSNorm): (gamma, center=False, eps)."""
        return (npd(model.model.layers[layer].input_layernorm.weight), False, float(getattr(model.config, 'rms_norm_eps', 1e-06)))

    def attn_value_path(self, model, layer):
        """The REALIZED value path of Llama/Qwen2 attention `layer` — (ln_gamma, ln_beta=None, eps, Wv [d, NH, HD],
        bv [NH, HD]). beta=None SIGNALS RMSNorm (center=False) to `head_source_split` (A30, the reader picks
        `rms_forward` when β is None). GQA: v_proj has NKV heads — EXPANDED per query head via np.repeat(rep)
        (query head h ← kv head h//rep, the recon grouping in `_recon_core`) so the shapes are uniform with
        gpt2/neox. RoPE is Q/K-only, so the value path is rotation-free (recon: v = v.reshape, no _rope). Qwen2's
        attention_bias adds a per-kv value bias, expanded the same way; without it bv is zeros. Closes
        `readers.head_source_split`'s stated 'llama/GQA deferred'."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        NKV = int(getattr(c, 'num_key_value_heads', NH))
        HD = getattr(c, 'head_dim', None) or H // NH
        rep = NH // NKV
        at = model.model.layers[layer].self_attn
        Wv = np.repeat(npd(at.v_proj.weight).T.reshape(H, NKV, HD), rep, axis=1)
        if getattr(at.v_proj, 'bias', None) is not None:
            bv = np.repeat(npd(at.v_proj.bias).reshape(NKV, HD), rep, axis=0)
        else:
            bv = np.zeros((NH, HD), np.float64)
        return (npd(model.model.layers[layer].input_layernorm.weight), None, float(getattr(c, 'rms_norm_eps', 1e-06)), Wv, bv)

    def embed_matrix(self, model):
        """The INPUT token-embedding matrix [V, d] (embed_tokens; the in-side of vocab_exposure). Tying varies by
        model (config.tie_word_embeddings — e.g. Qwen2-0.5B ties, TinyLlama does not)."""
        return npd(model.model.embed_tokens.weight)

    def head_qkv_reads(self, model, layer):
        """The per-head Q/K/V READ matrices (Wq, Wk, Wv), each [d_model, n_head, head_dim]. Llama q/k/v_proj are
        Linear [out, d]; GQA: K/V have n_kv heads — EXPANDED per query head (head h reads kv-head h·n_kv//n_head,
        the recon grouping) so the shapes are uniform across backends. RoPE is orthogonal within the head, so K/Q
        exposure NORMS are rotation-invariant. head_dim is the config's, as in `attn_qk_path` (A20: until then H // NH,
        which cannot lay out a model whose head_dim differs; gated by `--exposure-check` (2))."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        NKV = int(getattr(c, 'num_key_value_heads', NH))
        HD = getattr(c, 'head_dim', None) or H // NH
        rep = NH // NKV
        at = model.model.layers[layer].self_attn
        Wq = npd(at.q_proj.weight).T.reshape(H, NH, HD)
        Wk = np.repeat(npd(at.k_proj.weight).T.reshape(H, NKV, HD), rep, axis=1)
        Wv = np.repeat(npd(at.v_proj.weight).T.reshape(H, NKV, HD), rep, axis=1)
        return (Wq, Wk, Wv)

    def head_out_proj(self, model, layer):
        """The per-head OUTPUT rows [n_head, head_dim, d_model] — head h's slice of the attention output projection
        (head h's residual write is z_h @ O_h; the recon per-head split). Llama o_proj is Linear [d, d]
        (out = z @ W.T, no bias), so O_h = weight[:, h·HD:(h+1)·HD].T. head_dim is the config's (A20, as in
        `head_qkv_reads`; gated by `--exposure-check` (6))."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        HD = getattr(c, 'head_dim', None) or H // NH
        W = npd(model.model.layers[layer].self_attn.o_proj.weight)
        return W.T.reshape(NH, HD, H)

    def block_forward(self, model, layer, x):
        """Run Llama block `layer` on residual x [T, d_model] from the weights -> the residual AFTER the block (the
        suffix-forward primitive). Serial RMSNorm -> qkv(+bias) -> RoPE -> GQA -> o_proj -> RMSNorm -> SwiGLU."""
        cfg = _cfg_from(model.config)
        NH, NKV, HD = (cfg['NH'], cfg['NKV'], cfg['HD'])
        eps, theta = (cfg['eps'], cfg['theta'])
        rep = NH // NKV
        scale = 1.0 / math.sqrt(HD)
        get, qkv_bias = _resident_getter(model)
        p = f'model.layers.{layer}.'
        x = np.asarray(x, np.float64)
        n = x.shape[0]
        cos, sin = _cos_sin(n, HD, theta, cfg['scaling'])
        h = rms_forward(x, get(p + 'input_layernorm.weight'), eps)
        q = h @ get(p + 'self_attn.q_proj.weight').T
        k = h @ get(p + 'self_attn.k_proj.weight').T
        v = h @ get(p + 'self_attn.v_proj.weight').T
        if qkv_bias:
            q = q + get(p + 'self_attn.q_proj.bias')
            k = k + get(p + 'self_attn.k_proj.bias')
            v = v + get(p + 'self_attn.v_proj.bias')
        q = _rope(q.reshape(n, NH, HD), cos, sin)
        k = _rope(k.reshape(n, NKV, HD), cos, sin)
        v = v.reshape(n, NKV, HD)
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        z = np.zeros((n, NH * HD))
        for hh in range(NH):
            z[:, hh * HD:(hh + 1) * HD] = softmax_causal(q[:, hh] @ k[:, hh].T * scale) @ v[:, hh]
        x = x + z @ get(p + 'self_attn.o_proj.weight').T
        h2 = rms_forward(x, get(p + 'post_attention_layernorm.weight'), eps)
        act = silu(h2 @ get(p + 'mlp.gate_proj.weight').T) * (h2 @ get(p + 'mlp.up_proj.weight').T)
        return x + act @ get(p + 'mlp.down_proj.weight').T

    def head_qk_pattern(self, model, layer, head, resid_q, resid_k):
        """The head's causal-softmax attention PATTERN [n,n] from a QUERY-path + KEY-path residual (the K/Q-composition
        split). Llama: input_layernorm (RMSNorm) -> q/k_proj (+ qkv bias for Qwen) -> RoPE -> GQA (head's kv head =
        head // (NH/NKV)). resid_q/resid_k [n, d_model] are block-INPUT residuals."""
        cfg = _cfg_from(model.config)
        NH, NKV, HD = (cfg['NH'], cfg['NKV'], cfg['HD'])
        eps, theta = (cfg['eps'], cfg['theta'])
        kv = head // (NH // NKV)
        get, qkv_bias = _resident_getter(model)
        p = f'model.layers.{layer}.'
        gln = get(p + 'input_layernorm.weight')
        rq = np.asarray(resid_q, np.float64)
        rk = np.asarray(resid_k, np.float64)
        n = rq.shape[0]
        cos, sin = _cos_sin(n, HD, theta, cfg['scaling'])
        q = rms_forward(rq, gln, eps) @ get(p + 'self_attn.q_proj.weight').T
        k = rms_forward(rk, gln, eps) @ get(p + 'self_attn.k_proj.weight').T
        if qkv_bias:
            q = q + get(p + 'self_attn.q_proj.bias')
            k = k + get(p + 'self_attn.k_proj.bias')
        q = _rope(q.reshape(n, NH, HD), cos, sin)[:, head]
        k = _rope(k.reshape(n, NKV, HD), cos, sin)[:, kv]
        return softmax_causal(q @ k.T * (1.0 / math.sqrt(HD)))

    def attn_qk_path(self, model, layer, n=None):
        """The REALIZED query/key path of llama attention `layer`, INCLUDING the RMS norm mode, the GQA head→group
        mapping, and the FULL per-position rotary rotation — everything to recompute the pre-softmax SCORES exactly
        as `_recon_core` does:
            (g, beta=None, eps, Wq [d,NH,HD], bq, Wk [d,NH,HD], bk, scale, cos [n,HD], sin [n,HD], rot=HD, center=False).
        The 12-tuple's trailing `center=False` (β=None) marks an RMSNorm-RoPE path (gpt2 returns 8, neox 11 — the
        reader branches on the length). Llama q/k/v_proj are Linear [out, d]; Wq = q_proj.T.reshape(d, NH, HD). GQA:
        Wk = np.repeat(k_proj.T.reshape(d, NKV, HD), rep, axis=1) → [d, NH, HD], so Wk[:, h] is query head h's KV
        group (uniform indexing across backends, same as head_qkv_reads). RMSNorm → beta=None, center=False (the
        reader skips centering + β). qkv bias only if present (Qwen2), expanded NKV→NH for the key side. cos/sin are
        the model's OWN `_cos_sin` table (exact); rot = HD (full rotary); scale = 1/√HD. The RoPE+GQA+RMSNorm
        substrate of `query_score_account` (A31), closing the gpt2 accessor's stated 'llama deferred'. `n` (the
        sequence length) is REQUIRED — the rotary tables are per-position."""
        if n is None:
            raise ValueError('llama attn_qk_path needs the sequence length n (rotary is per-position)')
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        NKV = int(getattr(c, 'num_key_value_heads', NH))
        HD = getattr(c, 'head_dim', None) or H // NH
        rep = NH // NKV
        theta = float(getattr(c, 'rope_theta', 10000.0))
        eps = float(getattr(c, 'rms_norm_eps', 1e-06))
        at = model.model.layers[layer].self_attn
        Wq = npd(at.q_proj.weight).T.reshape(H, NH, HD)
        Wk = np.repeat(npd(at.k_proj.weight).T.reshape(H, NKV, HD), rep, axis=1)
        qkv_bias = getattr(at.q_proj, 'bias', None) is not None
        bq = npd(at.q_proj.bias).reshape(NH, HD) if qkv_bias else None
        bk = np.repeat(npd(at.k_proj.bias).reshape(NKV, HD), rep, axis=0) if qkv_bias else None
        g = npd(model.model.layers[layer].input_layernorm.weight)
        cos, sin = _cos_sin(n, HD, theta, _cfg_from(c)['scaling'])
        return (g, None, eps, Wq, bq, Wk, bk, 1.0 / math.sqrt(HD), cos, sin, HD, False)
LLAMA = LlamaBackend()
