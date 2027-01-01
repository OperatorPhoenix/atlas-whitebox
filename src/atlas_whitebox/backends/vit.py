"""The ViT backend — the read-contract for a Vision Transformer (HF `ViTModel` / `ViTForImageClassification`).

The wrinkles vs a decoder LM (gpt2/llama/neox), each handled here so the agnostic readers run unchanged on the
vision substrate:
  - PATCH EMBEDDING as the "token embedding": a Conv2d(kernel=stride=patch_size) IS a patchify + linear projection.
    We re-derive it exactly from the conv weight (reshape [hidden, C·P·P], matmul against the flattened patches in
    the model's own `flatten(2).transpose(1,2)` order) — no trusted forward of the conv.
  - a CLS token PREPENDED (position 0) + learned position embeddings over (CLS + patches). The classifier reads the
    CLS row, so CLS (read_pos=0) is the fan's read position — the analog of a decoder's last-token position.
  - PRE-NORM blocks (LayerNorm BEFORE attention `layernorm_before` and BEFORE the MLP `layernorm_after`), two
    residual adds per block — the same additive-write topology as gpt2 (the fan sums the writes to the residual).
  - BIDIRECTIONAL attention: the softmax runs over ALL positions (no causal mask). `softmax_full` (not the causal
    softmax) is the only structural change in the attention read.
  - the CLASSIFIER HEAD is the "unembed" (class logits are the fan target — there is no vocab). ViT's classifier
    carries a BIAS (decoder lm_heads do not); it is a per-class additive constant, so a raw-logit / margin fan closes
    to machine-zero ONLY once that bias is added (exactly as `from_weights_fan` adds the final-LayerNorm β term). The
    reader `from_weights_fan` does not yet add an unembed-bias term — the gate `_check_vit_contract.py` adds it
    explicitly and demonstrates the closure. (For a bias-free head the standard reader closes with no change.)

recon(model, x) takes x = pixel_values ([C,H,W] or [1,C,H,W], numpy or torch); it patchifies exactly as the model,
runs the encoder from the weights, and returns (logits [n, num_labels], resid_final [n, hidden], writes, internals) —
uniform `writes` keys with gpt2/neox: ("h",L,head) / ("ab",L) / ("mlp",L) / ("neuron",L,j) / "embed".
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import numpy as np
from ..atoms import ln_forward
from . import Backend, split_transplant, validate_remove
try:
    _erf = _wb_from_optional_one('scipy.special', 'erf', extra='symbolic')
except Exception:
    _erf_vec = np.vectorize(math.erf)

    def _erf(x):
        return _erf_vec(np.asarray(x, np.float64))

def npd(t):
    return t.detach().double().numpy()

def gelu(x):
    """The EXACT erf-GELU x·Φ(x). HF `ACT2FN["gelu"]` (ViTConfig default `hidden_act="gelu"`) is the exact erf form
    (`nn.functional.gelu`), NOT the gpt2 tanh approx — recon must use this to close to machine-zero."""
    x = np.asarray(x, np.float64)
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))

def gelu_prime(x):
    """d/dx [x·Φ(x)] = Φ(x) + x·φ(x) — the erf-GELU slope for the controller-grain reads on this backend."""
    x = np.asarray(x, np.float64)
    return 0.5 * (1.0 + _erf(x / math.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

def softmax_full(scores):
    """The BIDIRECTIONAL row-softmax [n,n] — no causal mask (ViT attends over all patch positions + CLS)."""
    s = np.asarray(scores, np.float64)
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)

def _as_image(x):
    """Coerce a pixel_values input to a fp64 numpy image [C, H, W] (accepts torch/numpy, [C,H,W] or [1,C,H,W])."""
    if hasattr(x, 'detach'):
        x = x.detach().double().numpy()
    x = np.asarray(x, np.float64)
    if x.ndim == 4:
        if x.shape[0] != 1:
            raise ValueError(f'vit recon takes a single image (batch 1); got batch {x.shape[0]}')
        x = x[0]
    if x.ndim != 3:
        raise ValueError(f'vit recon expects pixel_values [C,H,W] or [1,C,H,W]; got shape {x.shape}')
    return x

def patchify(img, patch_size):
    """Extract patches from a [C,H,W] image into [num_patches, C·P·P] in the model's own order: patch index
    p = oh·grid_w + ow (the `Conv2d(...).flatten(2).transpose(1,2)` order), features flattened (c_in, kh, kw)
    C-order (matching `conv_weight.reshape(hidden, -1)`). Exact — this is the linear half of the conv patch-embed."""
    C, H, W = img.shape
    P = patch_size
    gh, gw = (H // P, W // P)
    if gh * P != H or gw * P != W:
        raise ValueError(f'image {H}x{W} not divisible by patch {P}')
    pt = img.reshape(C, gh, P, gw, P).transpose(1, 3, 0, 2, 4)
    return pt.reshape(gh * gw, C * P * P)

def _vit_parts(model):
    """The ViTModel core + the classifier head, whether `model` is a ViTModel or a ViTForImageClassification."""
    if hasattr(model, 'vit'):
        return (model.vit, getattr(model, 'classifier', None))
    return (model, None)

def recon_vit(model, x, remove=None, transplant=None, remove_pos=None):
    """Re-derive the whole forward of a ViT on pixel_values `x` FROM THE WEIGHTS (model .double().eval()).
    `remove` = component keys (("h",i,head) / ("ab",i) / ("mlp",i) / ("neuron",i,j)) whose ADDITIVE writes are zeroed
    in the re-forward — the from-weights removal (route b), NOT a hook. `transplant` = {("neuron",i,j): val} SETS a
    neuron activation, or {("h",i,head) | ("ab",i) | ("mlp",i): W [n,hidden]} SETS that component's additive residual
    WRITE (the counterfactual substitution of which removal is the W=0 case); anything outside that schema RAISES
    `TransplantSchemaError`. `remove_pos` = None -> whole-component; an int -> only at that read position.
    Returns:
      logits      [n, num_labels]  — the classifier applied at EVERY position (row 0 = the CLS class logits == model)
      resid_final [n, hidden]      — the residual entering the final LayerNorm
      writes      {key: [n,hidden]} — every additive write (sums to resid_final); keys uniform with gpt2/neox
      internals   {i: dict}        — per-layer (mlp_in, pre, act, pat, resid_in) for the per-neuron / composition reads
    Unembed = the classifier head (class logits). If `model` is a bare ViTModel (no head), logits is None."""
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
    vit, classifier = _vit_parts(model)
    cfg = model.config
    L = cfg.num_hidden_layers
    NH = cfg.num_attention_heads
    remove = validate_remove(remove, L, NH)
    D = cfg.hidden_size
    DH = D // NH
    P = cfg.patch_size
    eps = float(getattr(cfg, 'layer_norm_eps', 1e-12))
    img = _as_image(x)
    emb = vit.embeddings
    conv_w = npd(emb.patch_embeddings.projection.weight)
    conv_b = npd(emb.patch_embeddings.projection.bias)
    W_flat = conv_w.reshape(D, -1)
    patch_emb = patchify(img, P) @ W_flat.T + conv_b
    cls = npd(emb.cls_token).reshape(1, D)
    tokens = np.concatenate([cls, patch_emb], axis=0)
    pos = npd(emb.position_embeddings).reshape(-1, D)
    x_res = tokens + pos
    n = x_res.shape[0]
    writes = {'embed': x_res.copy()}
    internals = {}
    layers = vit.encoder.layer
    scale = 1.0 / math.sqrt(DH)
    for i in range(L):
        ly = layers[i]
        resid_in = x_res.copy()
        lnb_w = npd(ly.layernorm_before.weight)
        lnb_b = npd(ly.layernorm_before.bias)
        h = ln_forward(x_res, lnb_w, lnb_b, eps)
        sa = ly.attention.attention
        Q = h @ npd(sa.query.weight).T + npd(sa.query.bias)
        Kk = h @ npd(sa.key.weight).T + npd(sa.key.bias)
        V = h @ npd(sa.value.weight).T + npd(sa.value.bias)
        outW = npd(ly.attention.output.dense.weight)
        outB = npd(ly.attention.output.dense.bias)
        attn_acc = np.zeros((n, D))
        pats = {}
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            pat = softmax_full(Q[:, sl] @ Kk[:, sl].T * scale)
            pats[hd] = pat
            ctx = pat @ V[:, sl]
            head_w = ctx @ outW[:, sl].T
            writes['h', i, hd] = head_w.copy()
            attn_acc = attn_acc + _sub(head_w, ('h', i, hd))
        writes['ab', i] = np.broadcast_to(outB, (n, D)).copy()
        attn_acc = attn_acc + _sub(np.broadcast_to(outB, (n, D)), ('ab', i))
        x_res = x_res + attn_acc
        mlp_in = x_res.copy()
        lna_w = npd(ly.layernorm_after.weight)
        lna_b = npd(ly.layernorm_after.bias)
        fcW = npd(ly.intermediate.dense.weight)
        fcB = npd(ly.intermediate.dense.bias)
        pjW = npd(ly.output.dense.weight)
        pjB = npd(ly.output.dense.bias)
        pre = ln_forward(x_res, lna_w, lna_b, eps) @ fcW.T + fcB
        act = gelu(pre)
        internals[i] = {'resid_in': resid_in, 'mlp_in': mlp_in, 'ln2_in': mlp_in, 'pre': pre.copy(), 'act': act.copy(), 'pat': pats}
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
        mout = act_w @ pjW.T + pjB
        writes['mlp', i] = mout.copy()
        x_res = x_res + _sub(mout, ('mlp', i))
    plan.finish()
    resid_final = x_res.copy()
    fln_w = npd(vit.layernorm.weight)
    fln_b = npd(vit.layernorm.bias)
    normed = ln_forward(resid_final, fln_w, fln_b, eps)
    if classifier is not None:
        U = npd(classifier.weight)
        cb = npd(classifier.bias) if classifier.bias is not None else 0.0
        logits = normed @ U.T + cb
    else:
        logits = None
    return (logits, resid_final, writes, internals)

class VITBackend(Backend):
    name = 'vit'

    def recon(self, model, x, remove=None, transplant=None, remove_pos=None):
        return recon_vit(model, x, remove=remove, transplant=transplant, remove_pos=remove_pos)

    def final_norm(self, model):
        """The final LayerNorm (vit.layernorm): (gamma, beta, center=True, eps). ViT eps defaults to 1e-12."""
        vit, _ = _vit_parts(model)
        return (npd(vit.layernorm.weight), npd(vit.layernorm.bias), True, float(getattr(model.config, 'layer_norm_eps', 1e-12)))

    def unembed(self, model):
        """The CLASSIFIER head weight [num_labels, hidden] — class logits are the fan target (no vocab). NOTE: the
        classifier ALSO carries a per-class BIAS (unlike decoder lm_heads); see `classifier_bias`."""
        _, classifier = _vit_parts(model)
        if classifier is None:
            raise ValueError('this ViTModel has no classifier head (unembed) — use ViTForImageClassification')
        return npd(classifier.weight)

    def classifier_bias(self, model):
        """The classifier head's per-class bias [num_labels] (0.0 if absent). The raw-logit / margin fan closes to
        machine-zero only once this additive constant is included — the ViT analog of the final-LayerNorm β term
        (`from_weights_fan`'s "ln_f_bias"). ViT-specific: decoder lm_heads have no unembed bias."""
        _, classifier = _vit_parts(model)
        if classifier is None or classifier.bias is None:
            return 0.0
        return npd(classifier.bias)

    def unembed_bias(self, model):
        """The classifier head's per-class bias [num_labels], or None if absent — the contract-surface name for
        `classifier_bias` (so the backend-agnostic `readers.from_weights_fan` / `single_logit_fan` NAME it
        "unembed_bias" and the ViT fan closes to machine-zero without inline correction; decoder backends return
        None → bit-identical). Gated: `--vit-check` (2d), the library reader closes WITH the term and mis-closes
        by EXACTLY the bias without it."""
        _, classifier = _vit_parts(model)
        if classifier is None or classifier.bias is None:
            return None
        return npd(classifier.bias)

    def mlp_neuron_writes(self, model, layer):
        """Per-neuron WRITE rows [intermediate, hidden] + the down-proj bias [hidden]. ViT `output.dense` is Linear
        (weight [hidden, intermediate]); row j = weight[:, j] -> weight.T."""
        vit, _ = _vit_parts(model)
        out = vit.encoder.layer[layer].output.dense
        return (npd(out.weight).T, npd(out.bias))

    def mlp_in_proj(self, model, layer):
        """The MLP INPUT projection [hidden, intermediate] (the selector for mlp_sources). ViT `intermediate.dense`
        is Linear [intermediate, hidden] -> transpose."""
        vit, _ = _vit_parts(model)
        return npd(vit.encoder.layer[layer].intermediate.dense.weight).T

    def mlp_norm(self, model, layer):
        """The pre-MLP norm (layernorm_after, LayerNorm): (gamma, center=True, eps)."""
        vit, _ = _vit_parts(model)
        return (npd(vit.encoder.layer[layer].layernorm_after.weight), True, float(getattr(model.config, 'layer_norm_eps', 1e-12)))

    def mlp_pre(self, model, layer):
        """The per-neuron PRE-ACTIVATION constants (the neuron_controller read): (gamma, beta, center, eps, in_bias).
        ViT: layernorm_after (full LayerNorm γ,β) + the intermediate.dense bias. PRE-NORM (reads the post-attention
        residual, recon's `mlp_in`)."""
        vit, _ = _vit_parts(model)
        ly = vit.encoder.layer[layer]
        return (npd(ly.layernorm_after.weight), npd(ly.layernorm_after.bias), True, float(getattr(model.config, 'layer_norm_eps', 1e-12)), npd(ly.intermediate.dense.bias))

    def attn_norm(self, model, layer):
        """The pre-ATTENTION norm (layernorm_before, LayerNorm): (gamma, center=True, eps)."""
        vit, _ = _vit_parts(model)
        return (npd(vit.encoder.layer[layer].layernorm_before.weight), True, float(getattr(model.config, 'layer_norm_eps', 1e-12)))

    def attn_value_path(self, model, layer):
        """The REALIZED value path: (ln_gamma, ln_beta, eps, Wv [hidden, NH, HD], bv [NH, HD]). ViT `value` is a
        separate Linear [hidden, hidden]; head hd owns output sub-dims [hd·HD, (hd+1)·HD)."""
        vit, _ = _vit_parts(model)
        ly = vit.encoder.layer[layer]
        D = model.config.hidden_size
        NH = model.config.num_attention_heads
        DH = D // NH
        Wv = npd(ly.attention.attention.value.weight).T
        bv = npd(ly.attention.attention.value.bias)
        return (npd(ly.layernorm_before.weight), npd(ly.layernorm_before.bias), float(getattr(model.config, 'layer_norm_eps', 1e-12)), Wv.reshape(D, NH, DH), bv.reshape(NH, DH))

    def attn_qk_path(self, model, layer, n=None):
        """The REALIZED query/key path — (ln_gamma, ln_beta, eps, Wq [hidden,NH,HD], bq [NH,HD], Wk, bk, scale).
        ViT: layernorm_before + separate query/key Linear [hidden, hidden]; scale = 1/√HD; NO RoPE (plain 8-tuple,
        like gpt2). WRINKLE: ViT attention is BIDIRECTIONAL (`query_score_account` must read the pattern with
        `softmax_full`, not the causal softmax) — the caller/reader owns the mask choice. `n` accepted for accessor
        parity and ignored (no per-position rotation)."""
        vit, _ = _vit_parts(model)
        ly = vit.encoder.layer[layer]
        sa = ly.attention.attention
        D = model.config.hidden_size
        NH = model.config.num_attention_heads
        DH = D // NH
        Wq = npd(sa.query.weight).T
        bq = npd(sa.query.bias)
        Wk = npd(sa.key.weight).T
        bk = npd(sa.key.bias)
        return (npd(ly.layernorm_before.weight), npd(ly.layernorm_before.bias), float(getattr(model.config, 'layer_norm_eps', 1e-12)), Wq.reshape(D, NH, DH), bq.reshape(NH, DH), Wk.reshape(D, NH, DH), bk.reshape(NH, DH), 1.0 / math.sqrt(DH))

    def embed_matrix(self, model):
        """The INPUT patch-embedding matrix [C·P·P, hidden] — ViT has NO vocab, so this is the fixed input basis: each
        pixel-patch input dimension's write direction into the residual (the conv weight flattened (c_in, kh, kw)
        C-order, transposed). The in-side analog of a decoder's wte."""
        vit, _ = _vit_parts(model)
        conv_w = npd(vit.embeddings.patch_embeddings.projection.weight)
        return conv_w.reshape(conv_w.shape[0], -1).T

    def head_qkv_reads(self, model, layer):
        """The per-head Q/K/V READ matrices (Wq, Wk, Wv), each [hidden, NH, HD]. ViT query/key/value are separate
        Linear [hidden, hidden]; head hd owns output sub-dims [hd·HD, (hd+1)·HD)."""
        vit, _ = _vit_parts(model)
        sa = vit.encoder.layer[layer].attention.attention
        D = model.config.hidden_size
        NH = model.config.num_attention_heads
        DH = D // NH
        return (npd(sa.query.weight).T.reshape(D, NH, DH), npd(sa.key.weight).T.reshape(D, NH, DH), npd(sa.value.weight).T.reshape(D, NH, DH))

    def head_out_proj(self, model, layer):
        """The per-head OUTPUT rows [NH, HD, hidden] — head hd's slice of the attention output projection (its write
        is ctx_hd @ O_hd). ViT `attention.output.dense` is Linear [hidden, hidden] (out = ctx @ W.T), so
        O_hd = W[:, hd·HD:(hd+1)·HD].T -> W.T.reshape(NH, HD, hidden)."""
        vit, _ = _vit_parts(model)
        W = npd(vit.encoder.layer[layer].attention.output.dense.weight)
        D = model.config.hidden_size
        NH = model.config.num_attention_heads
        DH = D // NH
        return W.T.reshape(NH, DH, D)

    def block_forward(self, model, layer, x):
        """Run ViT block `layer` on residual x [n, hidden] from the weights -> the residual AFTER the block (the
        suffix-forward primitive). PRE-NORM, BIDIRECTIONAL, erf-GELU."""
        vit, _ = _vit_parts(model)
        cfg = model.config
        D = cfg.hidden_size
        NH = cfg.num_attention_heads
        DH = D // NH
        eps = float(getattr(cfg, 'layer_norm_eps', 1e-12))
        scale = 1.0 / math.sqrt(DH)
        x = np.asarray(x, np.float64)
        n = x.shape[0]
        ly = vit.encoder.layer[layer]
        sa = ly.attention.attention
        h = ln_forward(x, npd(ly.layernorm_before.weight), npd(ly.layernorm_before.bias), eps)
        Q = h @ npd(sa.query.weight).T + npd(sa.query.bias)
        Kk = h @ npd(sa.key.weight).T + npd(sa.key.bias)
        V = h @ npd(sa.value.weight).T + npd(sa.value.bias)
        ctx = np.zeros((n, D))
        for hd in range(NH):
            sl = slice(hd * DH, (hd + 1) * DH)
            ctx[:, sl] = softmax_full(Q[:, sl] @ Kk[:, sl].T * scale) @ V[:, sl]
        x = x + (ctx @ npd(ly.attention.output.dense.weight).T + npd(ly.attention.output.dense.bias))
        pre = ln_forward(x, npd(ly.layernorm_after.weight), npd(ly.layernorm_after.bias), eps) @ npd(ly.intermediate.dense.weight).T + npd(ly.intermediate.dense.bias)
        return x + (gelu(pre) @ npd(ly.output.dense.weight).T + npd(ly.output.dense.bias))

    def head_qk_pattern(self, model, layer, head, resid_q, resid_k):
        """The head's BIDIRECTIONAL-softmax attention PATTERN [n,n] from a QUERY-path + KEY-path residual separately
        (the K/Q-composition split). ViT: layernorm_before -> separate query/key Linear (+ bias); NO causal mask,
        NO RoPE. resid_q/resid_k [n, hidden] are block-INPUT residuals (before layernorm_before)."""
        vit, _ = _vit_parts(model)
        cfg = model.config
        D = cfg.hidden_size
        DH = D // cfg.num_attention_heads
        eps = float(getattr(cfg, 'layer_norm_eps', 1e-12))
        ly = vit.encoder.layer[layer]
        sa = ly.attention.attention
        sl = slice(head * DH, (head + 1) * DH)
        g, b = (npd(ly.layernorm_before.weight), npd(ly.layernorm_before.bias))
        Q = ln_forward(np.asarray(resid_q, np.float64), g, b, eps) @ npd(sa.query.weight).T[:, sl] + npd(sa.query.bias)[sl]
        K = ln_forward(np.asarray(resid_k, np.float64), g, b, eps) @ npd(sa.key.weight).T[:, sl] + npd(sa.key.bias)[sl]
        return softmax_full(Q @ K.T / math.sqrt(DH))
VIT = VITBackend()
