"""The GPT-NeoX / Pythia backend — LayerNorm + rotary(partial, rotary_pct) + erf-GELU + PARALLEL residual + untied
embed_out. Extracted from pythia_port.py. Stage 1c: recon (resident) + final_norm (LayerNorm) + unembed.

Borrows the model's OWN rotary cos/sin: a hand-rolled rotary table sits ~5e-8 off the model's fp32 table -> ~1e-6
residual, so recon takes the model's cos/sin directly (exact, and version-robust across transformers' rotary
refactors). remove=/transplant=/remove_pos= are wired (the from-weights removal, the sufficiency edit, and the
write-grain substitution over the parallel residual), mirroring gpt2/llama.

Every LayerNorm reads the config's epsilon (`config.layer_norm_eps`) through ONE helper, `_ln_eps(model)`, in the
recon, `block_forward`, `head_qk_pattern` and every accessor [s142, 2026-09-23, lane T1: the owner edit lane L0 made on
GPT-2 at e30d857c, made here; before it the recon and the two block reads called `ln_forward` at its default 1e-5
while the accessors reported the configured value; the contract gate's cells (e) and (f) certify it].
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..atoms import ln_forward
from . import Backend, softmax_causal, split_transplant, validate_remove
try:
    _erf = _wb_from_optional_one('scipy.special', 'erf', extra='symbolic')

    def erf(x):
        return _erf(x)
except Exception:
    _vec = np.vectorize(math.erf)

    def erf(x):
        return _vec(x)

def npd(t):
    return t.detach().double().numpy()

def _ln_eps(model):
    """The LayerNorm epsilon the recon, the block reads and every accessor use: READ from `model.config.layer_norm_eps`
    (s142, lane T1), never the atom's default. `1e-5` stands only for a config that carries no such field -- the
    accessors' prior fallback, kept -- so every default Pythia/NeoX model's recon is byte-identical to the
    unparameterized call it replaces."""
    return float(getattr(model.config, 'layer_norm_eps', 1e-05))

def gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))

def gelu_erf_prime(x):
    """The EXACT derivative of the erf-GELU (x·Φ(x)): Φ(x) + x·φ(x), Φ the standard-normal CDF, φ its pdf — the
    activation slope for the controller/layer-gain reads on this backend (readers.mlp_layer_gain act_prime=)."""
    x = np.asarray(x, np.float64)
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def recon_neox(model, ids, remove=None, transplant=None, remove_pos=None):
    """Re-derive Pythia's whole forward FROM THE WEIGHTS. Returns (logits, x_final, writes, internals).
    `remove` = a set of ("attn",i)/("mlp",i)/("neuron",i,j) keys whose writes are ZEROED in the re-derivation — the
    FROM-WEIGHTS removal (route b): direct AND downstream effects gone, NOT a hook. `transplant` = {("neuron",i,j): val}
    SETS neuron activations (the sufficiency edit) or {("h",i,hh) | ("ab",i) | ("mlp",i): W [n,H]} SETS that component's
    additive residual WRITE (the counterfactual substitution of which removal is the W=0 case); anything outside that
    schema RAISES `TransplantSchemaError`. `remove_pos` = None -> whole-component; an int -> only at that read
    position (still from-weights). NeoX is PARALLEL residual (attn and mlp both read the block input x), so removing one
    does not change what the other sees."""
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
    c = model.config
    L, NH, H = (c.num_hidden_layers, c.num_attention_heads, c.hidden_size)
    remove = validate_remove(remove, L, NH)
    HD = H // NH
    rot = int(HD * c.rotary_pct)
    eps = _ln_eps(model)
    ne = model.gpt_neox
    wte = npd(ne.embed_in.weight)
    n = len(ids)
    x = wte[list(ids)]
    with torch.no_grad():
        if hasattr(ne, 'rotary_emb'):
            _cos, _sin = ne.rotary_emb(torch.zeros(1, n, H, dtype=torch.float64), torch.arange(n).unsqueeze(0))
        else:
            _r = ne.layers[0].attention.rotary_emb
            _cos, _sin = _r(torch.zeros(1, 1, n, 1, dtype=torch.float64), seq_len=n)
    cos = npd(_cos)
    cos = cos.reshape(-1, cos.shape[-1])[:n, :rot]
    sin = npd(_sin)
    sin = sin.reshape(-1, sin.shape[-1])[:n, :rot]
    half = rot // 2

    def rope(t):
        tr, tp = (t[..., :rot], t[..., rot:])
        rh = np.concatenate([-tr[..., half:], tr[..., :half]], axis=-1)
        return np.concatenate([tr * cos[:, None, :] + rh * sin[:, None, :], tp], axis=-1)
    writes = {'embed': x.copy()}
    internals = {}
    for i in range(L):
        ly = ne.layers[i]
        resid_in = x.copy()
        a = ln_forward(x, npd(ly.input_layernorm.weight), npd(ly.input_layernorm.bias), eps)
        qkv = (a @ npd(ly.attention.query_key_value.weight).T + npd(ly.attention.query_key_value.bias)).reshape(n, NH, 3 * HD)
        q, k, v = (rope(qkv[..., :HD]), rope(qkv[..., HD:2 * HD]), qkv[..., 2 * HD:])
        z = np.zeros((n, H))
        scale = 1.0 / math.sqrt(HD)
        pats = {}
        for hh in range(NH):
            pat = softmax_causal(q[:, hh] @ k[:, hh].T * scale)
            pats[hh] = pat
            z[:, hh * HD:(hh + 1) * HD] = pat @ v[:, hh]
        dense_W = npd(ly.attention.dense.weight)
        dense_b = npd(ly.attention.dense.bias)
        attn_acc = np.zeros((n, H))
        for hh in range(NH):
            sl = slice(hh * HD, (hh + 1) * HD)
            head_w = z[:, sl] @ dense_W[:, sl].T
            writes['h', i, hh] = head_w.copy()
            attn_acc = attn_acc + _sub(head_w, ('h', i, hh))
        writes['ab', i] = np.broadcast_to(dense_b, (n, H)).copy()
        attn_acc = attn_acc + _sub(np.broadcast_to(dense_b, (n, H)), ('ab', i))
        b = ln_forward(x, npd(ly.post_attention_layernorm.weight), npd(ly.post_attention_layernorm.bias), eps)
        pre = b @ npd(ly.mlp.dense_h_to_4h.weight).T + npd(ly.mlp.dense_h_to_4h.bias)
        act = gelu(pre)
        internals[i] = {'act': act.copy(), 'pre': pre.copy(), 'resid_in': resid_in, 'mlp_in': resid_in, 'pat': pats}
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
        mlp_out = act_w @ npd(ly.mlp.dense_4h_to_h.weight).T + npd(ly.mlp.dense_4h_to_h.bias)
        writes['mlp', i] = mlp_out.copy()
        x = x + attn_acc + _sub(mlp_out, ('mlp', i))
    plan.finish()
    fln_w, fln_b = (npd(ne.final_layer_norm.weight), npd(ne.final_layer_norm.bias))
    U = npd(model.embed_out.weight)
    return (ln_forward(x, fln_w, fln_b, eps) @ U.T, x, writes, internals)

def _neox_rope_tables(model, n):
    """The model's OWN rotary cos/sin [n, rot] (borrowed, exact; version-robust) — the same tables recon_neox uses."""
    ne = model.gpt_neox
    c = model.config
    HD = c.hidden_size // c.num_attention_heads
    rot = int(HD * c.rotary_pct)
    with torch.no_grad():
        if hasattr(ne, 'rotary_emb'):
            _cos, _sin = ne.rotary_emb(torch.zeros(1, n, c.hidden_size, dtype=torch.float64), torch.arange(n).unsqueeze(0))
        else:
            _cos, _sin = ne.layers[0].attention.rotary_emb(torch.zeros(1, 1, n, 1, dtype=torch.float64), seq_len=n)
    cos = npd(_cos)
    cos = cos.reshape(-1, cos.shape[-1])[:n, :rot]
    sin = npd(_sin)
    sin = sin.reshape(-1, sin.shape[-1])[:n, :rot]
    return (cos, sin, rot)

class NeoXBackend(Backend):
    exact_load_kwargs = {}

    def exact_context(self):
        sdpa_kernel = _wb_from_optional_one('torch.nn.attention', 'sdpa_kernel', extra='torch')
        SDPBackend = _wb_from_optional_one('torch.nn.attention', 'SDPBackend', extra='torch')
        return sdpa_kernel([SDPBackend.MATH])
    name = 'neox'

    def recon(self, model, ids, remove=None, transplant=None, remove_pos=None):
        return recon_neox(model, ids, remove=remove, transplant=transplant, remove_pos=remove_pos)

    def final_norm(self, model):
        ne = model.gpt_neox
        return (npd(ne.final_layer_norm.weight), npd(ne.final_layer_norm.bias), True, _ln_eps(model))

    def unembed(self, model):
        return npd(model.embed_out.weight)

    def mlp_neuron_writes(self, model, layer):
        """Per-neuron WRITE rows [n_inner, d_model] + the down-proj bias [d_model]. NeoX dense_4h_to_h is Linear
        (weight [d_model, n_inner], with bias); row j = weight[:, j]."""
        mlp = model.gpt_neox.layers[layer].mlp
        return (npd(mlp.dense_4h_to_h.weight).T, npd(mlp.dense_4h_to_h.bias))

    def mlp_in_proj(self, model, layer):
        """The MLP INPUT projection [d_model, d_mlp] (the selector for mlp_sources). NeoX dense_h_to_4h is Linear
        [n_inner, d_model], so [d_model, n_inner] = dense_h_to_4h.weight.T."""
        return npd(model.gpt_neox.layers[layer].mlp.dense_h_to_4h.weight).T

    def mlp_norm(self, model, layer):
        """The pre-MLP norm (post_attention_layernorm, LayerNorm): (gamma, center=True, eps)."""
        return (npd(model.gpt_neox.layers[layer].post_attention_layernorm.weight), True, _ln_eps(model))

    def mlp_pre(self, model, layer):
        """The per-neuron PRE-ACTIVATION constants (the neuron_controller read): (gamma, beta, center, eps, in_bias).
        NeoX: post_attention_layernorm is a full LayerNorm (γ AND β), dense_h_to_4h carries a bias. PARALLEL residual:
        the MLP reads the block INPUT (recon's mlp_in), not a post-attention residual — the identity holds at that x."""
        ly = model.gpt_neox.layers[layer]
        return (npd(ly.post_attention_layernorm.weight), npd(ly.post_attention_layernorm.bias), True, _ln_eps(model), npd(ly.mlp.dense_h_to_4h.bias))

    def attn_norm(self, model, layer):
        """The pre-ATTENTION norm (input_layernorm, LayerNorm): (gamma, center=True, eps)."""
        return (npd(model.gpt_neox.layers[layer].input_layernorm.weight), True, _ln_eps(model))

    def attn_value_path(self, model, layer):
        """The REALIZED value path of attention `layer` — (ln_gamma, ln_beta, eps, Wv [d, NH, DH], bv [NH, DH]).
        NeoX: input_layernorm + the query_key_value V slice per the INTERLEAVED head layout (head h owns rows
        [h·3HD, (h+1)·3HD) as [q | k | v]; RoPE touches Q/K only — the value path is rotation-free). The
        substrate of `head_source_split` (A30)."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        HD = H // NH
        ly = model.gpt_neox.layers[layer]
        Wt = npd(ly.attention.query_key_value.weight).T.reshape(H, NH, 3 * HD)
        bt = npd(ly.attention.query_key_value.bias).reshape(NH, 3 * HD)
        return (npd(ly.input_layernorm.weight), npd(ly.input_layernorm.bias), _ln_eps(model), Wt[..., 2 * HD:].copy(), bt[:, 2 * HD:].copy())

    def embed_matrix(self, model):
        """The INPUT token-embedding matrix [V, d] (embed_in; the in-side of vocab_exposure). NeoX UNTIES it from
        embed_out."""
        return npd(model.gpt_neox.embed_in.weight)

    def head_qkv_reads(self, model, layer):
        """The per-head Q/K/V READ matrices (Wq, Wk, Wv), each [d_model, n_head, head_dim]. NeoX query_key_value is
        Linear [3D, d] INTERLEAVED per head — head h owns rows [h·3HD, (h+1)·3HD) as [q | k | v] (the recon reshape
        convention). RoPE is orthogonal within the head, so K/Q exposure NORMS are rotation-invariant."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        HD = H // NH
        Wt = npd(model.gpt_neox.layers[layer].attention.query_key_value.weight).T.reshape(H, NH, 3 * HD)
        return (Wt[..., :HD].copy(), Wt[..., HD:2 * HD].copy(), Wt[..., 2 * HD:].copy())

    def head_out_proj(self, model, layer):
        """The per-head OUTPUT rows [n_head, head_dim, d_model] — head h's slice of the attention output projection
        (head h's residual write is z_h @ O_h; the recon per-head split). NeoX attention.dense is Linear [d, d]
        (out = z @ W.T), so O_h = weight[:, h·HD:(h+1)·HD].T."""
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        HD = H // NH
        W = npd(model.gpt_neox.layers[layer].attention.dense.weight)
        return W.T.reshape(NH, HD, H)

    def block_forward(self, model, layer, x):
        """Run NeoX block `layer` on residual x [T, d_model] from the weights -> the residual AFTER the block (the
        suffix-forward primitive). PARALLEL residual (attn + mlp both read x), partial RoPE, erf-GELU."""
        ne = model.gpt_neox
        c = model.config
        NH = c.num_attention_heads
        H = c.hidden_size
        HD = H // NH
        scale = 1.0 / math.sqrt(HD)
        ly = ne.layers[layer]
        x = np.asarray(x, np.float64)
        n = x.shape[0]
        cos, sin, rot = _neox_rope_tables(model, n)
        half = rot // 2

        def rope(t):
            tr, tp = (t[..., :rot], t[..., rot:])
            rh = np.concatenate([-tr[..., half:], tr[..., :half]], axis=-1)
            return np.concatenate([tr * cos[:, None, :] + rh * sin[:, None, :], tp], axis=-1)
        eps = _ln_eps(model)
        a = ln_forward(x, npd(ly.input_layernorm.weight), npd(ly.input_layernorm.bias), eps)
        qkv = (a @ npd(ly.attention.query_key_value.weight).T + npd(ly.attention.query_key_value.bias)).reshape(n, NH, 3 * HD)
        q, k, v = (rope(qkv[..., :HD]), rope(qkv[..., HD:2 * HD]), qkv[..., 2 * HD:])
        z = np.zeros((n, H))
        for hh in range(NH):
            z[:, hh * HD:(hh + 1) * HD] = softmax_causal(q[:, hh] @ k[:, hh].T * scale) @ v[:, hh]
        attn_out = z @ npd(ly.attention.dense.weight).T + npd(ly.attention.dense.bias)
        b = ln_forward(x, npd(ly.post_attention_layernorm.weight), npd(ly.post_attention_layernorm.bias), eps)
        act = gelu(b @ npd(ly.mlp.dense_h_to_4h.weight).T + npd(ly.mlp.dense_h_to_4h.bias))
        mlp_out = act @ npd(ly.mlp.dense_4h_to_h.weight).T + npd(ly.mlp.dense_4h_to_h.bias)
        return x + attn_out + mlp_out

    def head_qk_pattern(self, model, layer, head, resid_q, resid_k):
        """The head's causal-softmax attention PATTERN [n,n] from a QUERY-path + KEY-path residual (the K/Q-composition
        split). NeoX: input_layernorm (LayerNorm) -> query_key_value -> PARTIAL RoPE (rotary_pct). resid_q/resid_k
        [n, d_model] are block-INPUT residuals."""
        ne = model.gpt_neox
        c = model.config
        NH = c.num_attention_heads
        HD = c.hidden_size // NH
        ly = ne.layers[layer]
        rq = np.asarray(resid_q, np.float64)
        rk = np.asarray(resid_k, np.float64)
        n = rq.shape[0]
        cos, sin, rot = _neox_rope_tables(model, n)
        half = rot // 2

        def rope(t):
            tr, tp = (t[..., :rot], t[..., rot:])
            rh = np.concatenate([-tr[..., half:], tr[..., :half]], axis=-1)
            return np.concatenate([tr * cos[:, None, :] + rh * sin[:, None, :], tp], axis=-1)
        ln1w, ln1b = (npd(ly.input_layernorm.weight), npd(ly.input_layernorm.bias))
        eps = _ln_eps(model)
        qkv_w = npd(ly.attention.query_key_value.weight)
        qkv_b = npd(ly.attention.query_key_value.bias)
        qq = (ln_forward(rq, ln1w, ln1b, eps) @ qkv_w.T + qkv_b).reshape(n, NH, 3 * HD)
        kk = (ln_forward(rk, ln1w, ln1b, eps) @ qkv_w.T + qkv_b).reshape(n, NH, 3 * HD)
        q = rope(qq[..., :HD])[:, head]
        k = rope(kk[..., HD:2 * HD])[:, head]
        return softmax_causal(q @ k.T * (1.0 / math.sqrt(HD)))

    def attn_qk_path(self, model, layer, n=None):
        """The REALIZED query/key path of neox attention `layer`, INCLUDING the per-position rotary rotation —
        everything to recompute the pre-softmax SCORES exactly as `recon_neox` does:
            (ln_gamma, ln_beta, eps, Wq [d,NH,HD], bq [NH,HD], Wk, bk, scale, cos [n,rot], sin [n,rot], rot).
        NeoX query_key_value is Linear [3H, H] INTERLEAVED per head (head h owns [q|k|v] within its 3·HD block);
        scale = 1/√HD; cos/sin are the model's OWN rotary tables (`_neox_rope_tables`, exact + version-robust).
        `n` (the sequence length) is REQUIRED — the rotary tables are per-position. The RoPE-family substrate of
        `query_score_account` (A31), closing the gpt2 backend's stated deferral (the extra cos/sin/rot tail is what
        marks a rope path; the gpt2 accessor returns the plain 8-tuple)."""
        if n is None:
            raise ValueError('neox attn_qk_path needs the sequence length n (rotary is per-position)')
        c = model.config
        H = c.hidden_size
        NH = c.num_attention_heads
        HD = H // NH
        ly = model.gpt_neox.layers[layer]
        Wt = npd(ly.attention.query_key_value.weight).T.reshape(H, NH, 3 * HD)
        bt = npd(ly.attention.query_key_value.bias).reshape(NH, 3 * HD)
        g = npd(ly.input_layernorm.weight)
        b = npd(ly.input_layernorm.bias)
        eps = _ln_eps(model)
        cos, sin, rot = _neox_rope_tables(model, n)
        scale = 1.0 / np.sqrt(HD)
        return (g, b, eps, Wt[..., :HD].copy(), bt[:, :HD].copy(), Wt[..., HD:2 * HD].copy(), bt[:, HD:2 * HD].copy(), scale, cos, sin, rot)
NEOX = NeoXBackend()
