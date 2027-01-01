"""gpt2_torch.py — the CERTIFIED TORCH MIRROR of a gpt2 block chain (the [159] engine debt, lifted).

PROVENANCE. The [159] bridge-rank design-read cost pilot (atlas-whitebox
experiments/159-bridge-rank, DESIGN_NOTES D2/D3: a torch mirror of blocks 6–11 certifying 3.55e-15
against the recon's own pre-activations on real gpt2-small) rebuilt this ad hoc from the [141]
`build_l3fast` pattern; per the toolbox discipline the capability lives HERE, generalized, gated
(`--chain-check` cells 9–12), so [159] stays a thin caller.

THE ONE RULE OF EVIDENCE. This module is a FROM-WEIGHTS RE-DERIVATION of the same forward the
backend recon computes, written in torch-autograd form so `chains.LinOp.from_torch` can read its
EXACT Jacobian — no hook, nothing mutated, no live-model forward is touched or trusted. What makes
it a READ is the MANDATORY CERTIFICATE: `bridge_linop` ties fn(x0) to the recon's OWN
internals[L]["pre"] at every tap, `margin_pullback` ties its margin to the recon's OWN logits, and
both RAISE past 1e-9 — a mirror that disagrees with the recon is a bug, not a result; an
uncertified operator is never returned.

SCOPE. The gpt2 family ONLY: LayerNorm + eager causal-softmax attention (the recon's own scaling
convention, 1/√d_head) + config-driven GELU (`gelu_new` tanh default; the exact erf-GELU for
activation_function="gelu", mirroring `gpt2._gelu_for`). llama (RMSNorm/RoPE/GQA/SwiGLU) and neox
(parallel-residual/rotary) mirrors are DEFERRED — stated, not silently wrong.

NAPKIN 24 (causal truncation, made a gate fact in --chain-check cell 11): causal internals at
position p are identical on the prefix and the full sequence, so FULL ids + pos are accepted and
truncated INTERNALLY to ids[:pos+1]; a supplied full-sequence `recon_out` is sliced the same way,
with the slice-exact guard (its internals must cover pos+1 rows — a shorter recon_out raises,
never silently reads the wrong position).

THE INSERTION POINT (`insert`, the [159] head-write exactness fix — --chain-check cell 13). A
NEURON at layer L writes post-MLP, so entering at block-(L+1)'s input is exact; a HEAD at layer L
writes post-attn, PRE-MLP — a block-(L+1) entry silently DROPS the same-block-MLP-mediated path.
`insert="block_in"` (default, byte-identical to the original behavior) enters at block
`layer_from`'s input (`internals[layer_from]["resid_in"]`); `insert="post_attn"` makes the
variable row the residual AFTER block `layer_from`'s attention half and BEFORE its MLP half — the
recon banks that residual directly (`internals[layer_from]["ln2_in"]`/`"mlp_in"` = resid_in +
attn write + attn c_proj bias), so x0 and the frozen prefix rows come from the recon's OWN
values, same as block_in (no mirror-attn prefix recompute). The mandatory certificates are
UNCHANGED and certify the whole construction at either entry point.

KERNEL NOTE. backends/ is the KERNEL spine (docs/KERNEL.md); chains.py is not. The `LinOp` import
is therefore FUNCTION-LOCAL in `bridge_linop` (the atoms.py compat-exception pattern), keeping the
module import spine-pure.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import math
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from .gpt2 import GPT2, npd

def _ln_t(x, g, b, eps=1e-05):
    """The exact LayerNorm in torch — byte-mirrors `atoms.ln_forward` (biased var, eps inside the sqrt)."""
    xc = x - x.mean(-1, keepdim=True)
    return xc / torch.sqrt((xc ** 2).mean(-1, keepdim=True) + eps) * g + b

def _gelu_new_t(x):
    """gelu_new (the gpt2 tanh approx), from the formula — mirrors `gpt2.gelu_new`."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))

def _gelu_erf_t(x):
    """The exact erf-GELU x·Φ(x) — mirrors `gpt2.gelu_erf` (config activation_function="gelu")."""
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))

def _act_for(cfg):
    return _gelu_erf_t if getattr(cfg, 'activation_function', 'gelu_new') == 'gelu' else _gelu_new_t

def _t64(p):
    return p.detach().to(torch.float64)

def _layer_wts(model, lo, hi):
    """fp64 torch copies of blocks lo..hi (inclusive) — weights only, straight off the parameters."""
    wts = {}
    for i in range(lo, hi + 1):
        h_ = model.transformer.h[i]
        wts[i] = dict(ln1w=_t64(h_.ln_1.weight), ln1b=_t64(h_.ln_1.bias), ln2w=_t64(h_.ln_2.weight), ln2b=_t64(h_.ln_2.bias), caW=_t64(h_.attn.c_attn.weight), cab=_t64(h_.attn.c_attn.bias), apW=_t64(h_.attn.c_proj.weight), apb=_t64(h_.attn.c_proj.bias), fcW=_t64(h_.mlp.c_fc.weight), fcb=_t64(h_.mlp.c_fc.bias), pjW=_t64(h_.mlp.c_proj.weight), pjb=_t64(h_.mlp.c_proj.bias))
    return wts

def _attn_half(X, w, mask, D, NH, DH):
    """The attention half of a block: X → X + attn write (eager causal softmax, all heads at once —
    the pilot's einsum form; 1/√DH, the recon's own scaling)."""
    P = X.shape[0]
    hn = _ln_t(X, w['ln1w'], w['ln1b'])
    qkv = hn @ w['caW'] + w['cab']
    Q = qkv[:, :D].view(P, NH, DH)
    K = qkv[:, D:2 * D].view(P, NH, DH)
    V = qkv[:, 2 * D:].view(P, NH, DH)
    scores = torch.einsum('qhd,khd->hqk', Q, K) / math.sqrt(DH)
    scores = scores.masked_fill(mask.unsqueeze(0), float('-inf'))
    pat = torch.softmax(scores, dim=-1)
    z = torch.einsum('hqk,khd->qhd', pat, V).reshape(P, D)
    return X + z @ w['apW'] + w['apb']

def _mlp_pre(X, w):
    """The MLP PRE-ACTIVATION of a block (the tap grain): ln_2(X) @ c_fc + b."""
    return _ln_t(X, w['ln2w'], w['ln2b']) @ w['fcW'] + w['fcb']

def _mlp_out(X, pre, w, act):
    """The MLP half: X → X + act(pre) @ c_proj + b (pre passed explicitly so a caller can route the
    graph through / detach the tapped entries)."""
    return X + act(pre) @ w['pjW'] + w['pjb']

def _prep(model, ids, pos, layer_from, taps, recon_out, backend, to_layer, insert='block_in'):
    """Validate, truncate per napkin 24, fix the frozen prefix + operating row from the recon, and
    load the block weights layer_from..to_layer. Shared by all three public readers. `insert`
    picks the recon field the row/prefix are fixed from: "block_in" → resid_in (the block input);
    "post_attn" → mlp_in (== ln2_in, the recon's own post-attn residual of block layer_from)."""
    if insert not in ('block_in', 'post_attn'):
        raise ValueError(f"gpt2_chain_fn: insert must be 'block_in' or 'post_attn', got {insert!r}")
    if not hasattr(model, 'transformer') or not hasattr(model.transformer, 'h'):
        raise TypeError('gpt2_torch: model is not gpt2-shaped (no model.transformer.h) — llama/neox mirrors are deferred')
    backend = backend if backend is not None else GPT2
    cfg = model.config
    L, NH, D = (cfg.n_layer, cfg.n_head, cfg.n_embd)
    DH = D // NH
    ids = [int(t) for t in ids]
    if not 0 <= pos < len(ids):
        raise ValueError(f'gpt2_chain_fn: pos {pos} outside [0, {len(ids)})')
    if not 0 <= layer_from < L:
        raise ValueError(f'gpt2_chain_fn: layer_from {layer_from} outside [0, {L})')
    taps = [(int(l), [int(j) for j in idxs]) for l, idxs in taps]
    if not taps or any((not idxs for _l, idxs in taps)):
        raise ValueError('gpt2_chain_fn: taps must be a non-empty list of (layer, non-empty index list)')
    for l, _idxs in taps:
        if l < layer_from:
            raise ValueError(f'gpt2_chain_fn: tap layer {l} < layer_from {layer_from} (upstream of the variable)')
        if l >= L:
            raise ValueError(f'gpt2_chain_fn: tap layer {l} >= n_layer {L}')
    ids_p = ids[:pos + 1]
    P = pos + 1
    ro = recon_out if recon_out is not None else backend.recon(model, ids_p)
    internals = ro[3]
    src = 'resid_in' if insert == 'block_in' else 'mlp_in'
    ri = np.asarray(internals[layer_from][src], np.float64)
    if ri.shape[0] < P:
        raise ValueError(f'gpt2_chain_fn: recon_out covers {ri.shape[0]} positions < pos+1={P} (napkin-24 guard: only slice-exact prefixes are valid)')
    x0 = ri[pos].copy()
    x_fixed = torch.from_numpy(ri[:pos].copy())
    L_hi = L - 1 if to_layer is None else int(to_layer)
    wts = _layer_wts(model, layer_from, L_hi)
    mask = torch.triu(torch.ones(P, P, dtype=torch.bool), diagonal=1)
    u_ref = np.concatenate([np.asarray(internals[l]['pre'], np.float64)[pos, idxs] for l, idxs in taps])
    return dict(ro=ro, internals=internals, x0=x0, x_fixed=x_fixed, wts=wts, mask=mask, taps=taps, P=P, L=L, NH=NH, D=D, DH=DH, L_hi=L_hi, act=_act_for(cfg), u_ref=u_ref, ids_p=ids_p, insert=insert)

def gpt2_chain_fn(model, ids, pos, layer_from, taps, recon_out=None, backend=None, insert='block_in'):
    """The torch fp64 mirror of the gpt2 block chain as ONE function of the entry-point residual:
        fn(row) : R^d → R^{n_out},  row = the residual at the insertion point of block `layer_from`
                  at position `pos`
                  → the MLP PRE-ACTIVATIONS u at `taps` = [(layer, [neuron indices]), …],
                    collected at position pos IN THE GIVEN TAP ORDER and concatenated.
    `insert="block_in"` (default): row = the residual ENTERING block layer_from (the original
    behavior, byte-identical). `insert="post_attn"` (the [159] head-write exactness fix): row = the
    residual AFTER block layer_from's attention half and BEFORE its MLP half — a HEAD at layer L
    writes there, and a block-(L+1) entry would drop the same-block-MLP-mediated path; taps at
    layer_from itself remain valid (the entry block's MLP pre is downstream of the entry point).
    The prefix rows 0..pos-1 of the entry-point residual are FROZEN at the recon's own values
    (block_in → internals["resid_in"], post_attn → internals["mlp_in"] == the recon's own
    post-attn residual); only the pos row is the variable — exactly the [159] bridge shape
    (and the pilot's). `ids` is the FULL token list; truncation to ids[:pos+1] is internal
    (napkin 24); a supplied `recon_out` (full-sequence fine) is sliced with the slice-exact guard.
    Returns (fn, x0, meta): x0 = the recon's operating row at the insertion point;
    meta = dict(n_out, taps, P, layer_span, u_ref, insert) with u_ref = the recon's OWN preacts at
    the taps (the certificate's reference — `bridge_linop` ties fn(x0) to it, mandatorily)."""
    pr = _prep(model, ids, pos, layer_from, taps, recon_out, backend, to_layer=max((l for l, _ in taps)), insert=insert)
    x_fixed, wts, mask, taps = (pr['x_fixed'], pr['wts'], pr['mask'], pr['taps'])
    P, D, NH, DH, L_hi, act = (pr['P'], pr['D'], pr['NH'], pr['DH'], pr['L_hi'], pr['act'])

    def fn(row):
        X = torch.cat([x_fixed, row.reshape(1, -1)], dim=0)
        got = {}
        for i in range(layer_from, L_hi + 1):
            if i > layer_from or insert == 'block_in':
                X = _attn_half(X, wts[i], mask, D, NH, DH)
            pre = _mlp_pre(X, wts[i])
            for k, (l, idxs) in enumerate(taps):
                if l == i:
                    got[k] = pre[P - 1, idxs]
            if i < L_hi:
                X = _mlp_out(X, pre, wts[i], act)
        return torch.cat([got[k] for k in range(len(taps))])
    meta = dict(n_out=int(pr['u_ref'].shape[0]), taps=[(l, list(idxs)) for l, idxs in taps], P=P, layer_span=(int(layer_from), int(L_hi)), u_ref=pr['u_ref'], insert=insert)
    return (fn, pr['x0'], meta)

def bridge_linop(model, ids, pos, layer_from, taps, recon_out=None, backend=None, name=None, insert='block_in'):
    """The CERTIFIED bridge operator B = d(tapped preacts)/d(entry-point residual row) at the
    recon's operating point, as a `chains.LinOp` (exact autograd J/Jᵀ via `LinOp.from_torch` — a
    genuine adjoint pair). `insert` as in `gpt2_chain_fn` ("block_in" default / "post_attn" the
    [159] head-write entry — perturbations along a layer-L HEAD write direction enter there, and
    the operator keeps the same-block-MLP-mediated path a block-(L+1) entry drops). THE
    CERTIFICATE IS MANDATORY: cert_preact_maxabs = max |fn(x0) − the recon's OWN
    internals[L]["pre"][pos, idx]| over every tap, computed ALWAYS; RAISES past 1e-9
    (a mirror that disagrees with the recon is a bug, not a result — no uncertified operator is
    ever returned; the pilot measured 3.55e-15 on real gpt2). Returns dict(linop,
    cert_preact_maxabs, x0, meta, u0, fn): u0 = fn(x0) as numpy (the determinism/truncation gate
    grain), fn = the underlying torch mirror (for FD ties)."""
    from ..chains import LinOp
    fn, x0, meta = gpt2_chain_fn(model, ids, pos, layer_from, taps, recon_out=recon_out, backend=backend, insert=insert)
    u0 = fn(torch.from_numpy(np.asarray(x0, np.float64))).detach().numpy().copy()
    cert = float(np.max(np.abs(u0 - meta['u_ref'])))
    if cert > 1e-09:
        raise RuntimeError(f"bridge_linop: MIRROR CERTIFICATE FAILED — max |fn(x0) − recon pre| = {cert:.3e} > 1e-9 (the mirror disagrees with the recon's own pre-activations: a bug, not a result)")
    lo, hi = meta['layer_span']
    tag = f'L{lo}' if insert == 'block_in' else f'L{lo}.post_attn'
    linop = LinOp.from_torch(fn, x0, name=name if name is not None else f'gpt2_bridge[{tag}->L{hi}]')
    return dict(linop=linop, cert_preact_maxabs=cert, x0=x0, meta=meta, u0=u0, fn=fn)

def margin_pullback(model, ids, pos, layer_from, taps, pair, recon_out=None, backend=None, insert='block_in'):
    """The [159] CONSUMER COVECTOR c_s: extend the SAME mirror through the remaining blocks + the
    final LN + the unembed to the exact logit margin m = logit[pair[0]] − logit[pair[1]] at `pos`,
    and read ∇_{u_taps} m — the margin gradient w.r.t. the TAPPED PRE-ACTIVATIONS as INTERMEDIATE
    NODES of that one graph (`torch.autograd.grad` on the layer pre tensors; total-derivative
    semantics — with taps in several layers, an earlier tap's gradient includes paths through the
    later taps). `insert` as in `gpt2_chain_fn` ("block_in" default / "post_attn" the [159]
    head-write entry: the row is block layer_from's post-attn residual; grad_input/grad_bypass are
    then gradients w.r.t. THAT row). A pure derivative read of the from-weights forward — no hook,
    axiom-3 clean.

    THE CERTIFICATE IS MANDATORY: cert_margin_abs = |mirror margin − the recon's OWN logit margin|,
    computed ALWAYS; RAISES past 1e-9. Returns dict(margin, c_s [n_out, tap order], cert_margin_abs,
    grad_input, grad_bypass, margin_fn, x0, meta):
      grad_input  = dm/d(row) — the TOTAL input-row gradient (autograd, free co-read);
      grad_bypass = dm/d(row) with the tapped ENTRIES detached — every path AVOIDING the taps.
        When no tap feeds another tap (a SINGLE tap layer; tapped entries are parallel scalar
        nodes), the path split is EXACT: grad_input == grad_bypass + Bᵀ·c_s with B the
        `bridge_linop` operator for the same taps — the --chain-check cell-12 identity. With taps
        in several layers the identity is NOT claimed (tap-through-tap paths are counted in both
        factors; stated, not silent).
      margin_fn(row) → float — the no-grad margin mirror (the FD surface for the composition tie)."""
    pr = _prep(model, ids, pos, layer_from, taps, recon_out, backend, to_layer=None, insert=insert)
    x_fixed, wts, mask, taps = (pr['x_fixed'], pr['wts'], pr['mask'], pr['taps'])
    P, L, D, NH, DH, act = (pr['P'], pr['L'], pr['D'], pr['NH'], pr['DH'], pr['act'])
    t_tok, f_tok = (int(pair[0]), int(pair[1]))
    if t_tok == f_tok:
        raise ValueError('margin_pullback: pair must name two DIFFERENT logits')
    U = npd(model.lm_head.weight)
    if not (0 <= t_tok < U.shape[0] and 0 <= f_tok < U.shape[0]):
        raise ValueError(f'margin_pullback: pair {pair} outside the vocab [0, {U.shape[0]})')
    dU = torch.from_numpy((U[t_tok] - U[f_tok]).copy())
    lnfw = _t64(model.transformer.ln_f.weight)
    lnfb = _t64(model.transformer.ln_f.bias)
    tap_layers = {}
    for l, idxs in taps:
        tap_layers.setdefault(l, []).extend(idxs)

    def _run(row_t, detach_taps):
        """One graph: blocks layer_from..L-1 + ln_f + the pair margin. Returns (margin, {layer: pre})."""
        X = torch.cat([x_fixed, row_t.reshape(1, -1)], dim=0)
        pres = {}
        for i in range(layer_from, L):
            if i > layer_from or insert == 'block_in':
                X = _attn_half(X, wts[i], mask, D, NH, DH)
            pre = _mlp_pre(X, wts[i])
            if i in tap_layers:
                if detach_taps:
                    pre2 = pre.clone()
                    pre2[P - 1, tap_layers[i]] = pre[P - 1, tap_layers[i]].detach()
                    pre = pre2
                else:
                    pres[i] = pre
            X = _mlp_out(X, pre, wts[i], act)
        h = _ln_t(X, lnfw, lnfb)
        return (h[P - 1] @ dU, pres)
    with torch.enable_grad():
        row_t = torch.tensor(np.asarray(pr['x0'], np.float64), dtype=torch.float64, requires_grad=True)
        m_t, pres = _run(row_t, detach_taps=False)
        uniq = sorted(pres)
        grads = torch.autograd.grad(m_t, [pres[l] for l in uniq] + [row_t])
        gmap = dict(zip(uniq, grads[:-1]))
        c_s = np.concatenate([gmap[l].detach().numpy()[P - 1, idxs] for l, idxs in taps])
        grad_input = grads[-1].detach().numpy().copy()
        row_t2 = torch.tensor(np.asarray(pr['x0'], np.float64), dtype=torch.float64, requires_grad=True)
        m2_t, _ = _run(row_t2, detach_taps=True)
        grad_bypass = torch.autograd.grad(m2_t, row_t2)[0].detach().numpy().copy()
    margin = float(m_t.detach())
    logits_ref = np.asarray(pr['ro'][0], np.float64)
    margin_ref = float(logits_ref[pos, t_tok] - logits_ref[pos, f_tok])
    cert = abs(margin - margin_ref)
    if cert > 1e-09:
        raise RuntimeError(f"margin_pullback: MARGIN CERTIFICATE FAILED — |mirror − recon| = {cert:.3e} > 1e-9 (the extended mirror disagrees with the recon's own logits)")

    def margin_fn(row):
        row_v = torch.as_tensor(np.asarray(row, np.float64), dtype=torch.float64).ravel()
        with torch.no_grad():
            m, _ = _run(row_v, detach_taps=False)
        return float(m)
    meta = dict(n_out=int(pr['u_ref'].shape[0]), taps=[(l, list(idxs)) for l, idxs in taps], P=P, layer_span=(int(layer_from), int(L - 1)), u_ref=pr['u_ref'], pair=(t_tok, f_tok), insert=insert)
    return dict(margin=margin, c_s=c_s, cert_margin_abs=float(cert), grad_input=grad_input, grad_bypass=grad_bypass, margin_fn=margin_fn, x0=pr['x0'], meta=meta)
