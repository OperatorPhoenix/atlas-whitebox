"""keys/condition.py — THE CONDITION-SET READER (C46: the atlas of KEYS, the condition-side dual
of the fan; the engine home for the [135]-T2 Q-side consultation read, promoted from a directional
derivative to the full exact gradient).

The fan answers WHO WRITES a quantity. This drawer answers the dual: WHAT A COMPONENT'S GATE
CONDITIONS ON — the exact gradient of its gating quantity with respect to the residual state at
the operating point, plus the source decomposition of that gate (who wrote the condition) and a
sensitivity spectrum over any supplied basis with a matched random-direction null.

The two gate quantities and their exact axes (all through `backends.norm_jacobian` — the norm-shadow
term included; nothing is σ-fixed, nothing is a hook):

  NEURON (A19/A28):  u_j(x) = N_{γβ}(x)·r_j + b_j           (x = the MLP branch input at pos; N = the
                     pre-MLP norm — LN gpt2/neox, RMS llama)
                     axis   = ∇_x u_j = J_N(x)ᵀ r_j
  HEAD (A31/C32):    margin(x_q) = scale·R(N_{γβ}(x_q)@Wq_h + bq)·(K_top − K_run) + const
                     (keys REALIZED and causality-fixed; R = the RoPE query rotation, identity
                     on gpt2; N = the pre-attention norm — LayerNorm or RMSNorm)
                     axis   = ∇_{x_q} margin = scale · J_N(x_q)ᵀ (Wq_h @ Rᵀ(K_top − K_run))
  HEAD, KEY SIDE (C82's scope amendment — the dual of the above): the same margin at FIXED
                     realized (rotated) QUERY, differentiated at the two KEY positions. With
                     m = scale·q_rotᵀ(k_rot[top] − k_rot[run]), k_rot[p] = R_p(N(x_p)@Wk_h + bk_h)
                     (R_p the RoPE rotation at the KEY's OWN position):
                     axis_top = ∇_{x_top} m =  scale · J_N(x_top)ᵀ (Wk_h @ R_topᵀ q_rot)
                     axis_run = ∇_{x_run} m = −scale · J_N(x_run)ᵀ (Wk_h @ R_runᵀ q_rot)

The Q-side axis (`head_condition_axis`) and the K-side axes (`head_key_axes`) are the two partial
gradients of ONE margin function; together with the per-source V/OV payload split
(`readers.head_source_split`, A30) they are the COMPLETE attention object named by KERNEL.md's
differential-structure section — `attention_object` assembles the four-part read
(q_axis, k_axis_top, k_axis_run, payload). The total differential
⟨q_axis,δx_q⟩ + ⟨axis_top,δx_top⟩ + ⟨axis_run,δx_run⟩ closes in the gate (FD-tied).

The axis IS the condition: the direction in residual space the component's decision listens to,
at this operating point. `condition_sensitivity(axis, dirs)` gives exact directional derivatives
(the [135]-T2 statistic) with a seeded random-direction null; `condition_sources` names WHO WROTE
the condition (the A28 pre-activation fan for neurons; the A31 margin fan for heads — inherited
machine-zero identities), with `deciding_set` over the source fan (const included as a member per
napkin 24's corollary). `condition_set` assembles the account.

THE NORM PULLBACK is backend-parametric via `backends.norm_jacobian` (J_Nᵀ r, the norm-shadow term
included) — no hook, a derivation from the weights. LayerNorm (gpt2/neox): J_LN = (γ/σ)·[(I−11ᵀ/d)
− x_c x_cᵀ/(d(var+eps))]. RMSNorm (llama): J_RMS = (γ/rms)·[I − x xᵀ/(d·rms²)], rms=√(mean(x²)+eps)
— NO centering projection, the outer product on the RAW residual (RMSNorm never subtracts the mean).

GRAIN: uncarved recons; gpt2-family + neox (LayerNorm) + llama (RMSNorm + full RoPE + GQA — the
rotation is orthogonal, Rᵀ = R with sin → −sin; the GQA head→group map lives in `attn_qk_path`'s
GQA-expanded Wk). On SwiGLU (llama) a neuron has no scalar pre-activation: the gating quantity read
here is the GATE pre-activation gate_j = N(x)·r_gate_j (the selector's condition — `mlp_in_proj` =
gate_proj), and `condition_sources` decomposes it via the SwiGLU read-side fan `preact_account_swiglu`.
Gated by `--keys-check`: planted exact recovery (the breadboard's discriminating axis recovered at
machine zero), true model-forward FD ties on both axes (gpt2 + neox + llama incl. GQA), the un-rotated
control fails (RoPE load-bearing), and the inherited A28/A31 identities; the KEY side by the
Q-FORM/K-CONTENT dissociation breadboard (one planted head whose query gate reads a FORM axis —
position parity in wpe — while its key gate discriminates a CONTENT axis — a token-class direction
in wte; both axes recovered machine-zero at one operating point), the layer-0 true-forward FD tie
(an input-embedding perturbation at a key position IS a direct x_key perturbation), the deep-layer
total-differential closure, the neox un-rotated key control failing, and the llama RMSNorm+GQA ties.
"""
import numpy as np
from ..backends import norm_forward, norm_jacobian, norm_sigma
from ..readers import _default_backend, _rope_rotate, head_source_split, preact_account, preact_account_swiglu
from ..score_fan import pattern_margin
from ..calculus.corner import deciding_set

def neuron_condition_axis(model, ids, pos, layer, j, backend=None, recon_out=None):
    """The EXACT condition axis of MLP neuron (`layer`, `j`) at `pos`: axis = J_N(x)ᵀ r_j, with x the
    recon's own MLP branch input and J the exact pre-MLP norm Jacobian (`backends.norm_jacobian` — γ
    folded, the norm-shadow term included; LayerNorm on gpt2/neox, RMSNorm on llama). u_closed = N(x)·r_j
    + b_j is the closed-form gating quantity (GELU backends: the neuron's scalar pre-activation, == the
    recon's own pre; SwiGLU/llama: the GATE pre-activation gate_j = N(x)·r_gate_j — the selector's
    condition, `mlp_in_proj` = gate_proj, b_j = 0). Also returns the σ-fixed ĝ (`neuron_controller`'s
    object) with cos(axis, ĝ) — the norm-shadow deviation of the condition, disclosed not hidden.
    Returns dict(axis [d], u_closed, ghat [d], cos_axis_ghat, sigma, x [d])."""
    backend = backend or _default_backend()
    _l, _rf, _w, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[pos]
    gamma, beta, center, eps, in_bias = backend.mlp_pre(model, layer)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    r = np.asarray(backend.mlp_in_proj(model, layer), np.float64)[:, j]
    b_j = float(in_bias[j]) if in_bias is not None else 0.0
    u_closed = float(norm_forward(x[None], gamma, beta, center, eps)[0] @ r + b_j)
    axis = norm_jacobian(x, gamma, center, eps).T @ r
    from ..readers import neuron_controller
    nc = neuron_controller(model, layer, j, backend=backend)
    ghat = np.asarray(nc['ghat'], np.float64)
    denom = float(np.linalg.norm(axis) * np.linalg.norm(ghat)) + 1e-300
    sigma = float(norm_sigma(x, center, eps))
    return dict(axis=axis, u_closed=u_closed, ghat=ghat, cos_axis_ghat=float(axis @ ghat / denom), sigma=sigma, x=x)

def neuron_condition_axes(model, ids, pos, layer, js, backend=None, recon_out=None):
    """Exact condition axes for an ordered batch of MLP neurons at one operating point.

    This is the array counterpart of :func:`neuron_condition_axis`, retaining only the fields shared
    by a batch: for every requested neuron ``j``, ``axes[k] = J_N(x).T @ r_j`` and
    ``u_closed[k] = N(x) @ r_j + b_j``.  It reads the recon's own MLP input and the model weights;
    it never installs a hook or mutates a forward.  ``js`` is preserved verbatim in the returned
    record so callers cannot silently lose their tap order.
    """
    backend = backend or _default_backend()
    js = np.asarray(js)
    if js.ndim != 1 or not np.issubdtype(js.dtype, np.integer):
        raise ValueError('js must be a one-dimensional integer sequence')
    if not len(js):
        raise ValueError('js must be non-empty')
    _l, _rf, _w, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[pos]
    gamma, beta, center, eps, in_bias = backend.mlp_pre(model, layer)
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    r = np.asarray(backend.mlp_in_proj(model, layer), np.float64)[:, js]
    normed = norm_forward(x[None], gamma, beta, center, eps)[0]
    bias = np.zeros(len(js), np.float64) if in_bias is None else np.asarray(in_bias, np.float64)[js]
    axes = (norm_jacobian(x, gamma, center, eps).T @ r).T
    return dict(js=js.copy(), axes=axes, u_closed=normed @ r + bias, sigma=float(norm_sigma(x, center, eps)), x=x)

def head_condition_axis(model, ids, q_pos, layer, head, keys=None, backend=None, recon_out=None):
    """The EXACT condition axis of attention head (`layer`, `head`) at `q_pos`: the gradient of
    its (top, runner) pre-softmax score margin w.r.t. the query-position residual, at fixed
    realized keys — axis = scale · J_N(x_q)ᵀ (Wq_h @ Rᵀ(K_top − K_run)), J_N the exact pre-attention
    norm Jacobian (`backends.norm_jacobian`: LayerNorm gpt2/neox, RMSNorm llama), R the RoPE query
    rotation (identity on gpt2; Rᵀ = R with sin → −sin, exact for full or partial rotary — llama's
    GQA head→group map lives in the accessor's GQA-expanded Wk). `keys=(a,b)` fixes the contested
    pair; None takes the head's own (argmax, runner-up). The closed-form margin is returned and tied
    against `pattern_margin`'s A31-derived margin in the gate (machine zero).
    Returns dict(axis [d], margin_closed, top, runner, u_pull [d], scores [q+1], sigma, x [d])."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    _l, _rf, _w, internals = ro
    x_all = np.asarray(internals[layer]['resid_in'], np.float64)
    n = x_all.shape[0]
    path = backend.attn_qk_path(model, layer, n)
    if len(path) == 8:
        gamma, beta, eps, Wq, bq, Wk, bk, scale = path
        cos = sin = rot = None
        center = True
    elif len(path) == 11:
        gamma, beta, eps, Wq, bq, Wk, bk, scale, cos, sin, rot = path
        center = True
    else:
        gamma, beta, eps, Wq, bq, Wk, bk, scale, cos, sin, rot, center = path
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    Wq_h = np.asarray(Wq, np.float64)[:, head, :]
    Wk_h = np.asarray(Wk, np.float64)[:, head, :]
    bq_h = 0.0 if bq is None else np.asarray(bq, np.float64)[head]
    bk_h = 0.0 if bk is None else np.asarray(bk, np.float64)[head]
    Kraw = (norm_forward(x_all, gamma, beta, center, eps) @ Wk_h + bk_h)[:q_pos + 1]
    if rot is not None:
        K = np.stack([_rope_rotate(Kraw[kk], cos[kk], sin[kk], rot) for kk in range(q_pos + 1)])
        rq = lambda vv: _rope_rotate(vv, cos[q_pos], sin[q_pos], rot)
        rqT = lambda vv: _rope_rotate(vv, cos[q_pos], -sin[q_pos], rot)
    else:
        K = Kraw
        rq = lambda vv: vv
        rqT = lambda vv: vv
    x = x_all[q_pos]
    qvec = rq(norm_forward(x[None], gamma, beta, center, eps)[0] @ Wq_h + bq_h)
    scores = scale * (K @ qvec)
    if keys is None:
        order = np.argsort(-scores, kind='stable')
        top, runner = (int(order[0]), int(order[1]))
    else:
        top, runner = (int(keys[0]), int(keys[1]))
    v = K[top] - K[runner]
    u_pull = Wq_h @ rqT(v)
    axis = scale * (norm_jacobian(x, gamma, center, eps).T @ u_pull)
    sigma = float(norm_sigma(x, center, eps))
    return dict(axis=axis, margin_closed=float(scores[top] - scores[runner]), top=top, runner=runner, u_pull=u_pull, scores=scores, sigma=sigma, x=x)

def head_key_axes(model, ids, q_pos, layer, head, keys=None, backend=None, recon_out=None):
    """The EXACT KEY-side condition axes of attention head (`layer`, `head`) at `q_pos` — the dual of
    `head_condition_axis` (C82's scope amendment): the gradients of the same (top, runner) pre-softmax
    score margin with respect to the KEY-position residuals, at FIXED realized (rotated) query. With
    m = scale·q_rotᵀ(k_rot[top] − k_rot[run]) and k_rot[p] = R_p(N(x_p)@Wk_h + bk_h),

        axis_top = ∇_{x_top} m =  scale · J_N(x_top)ᵀ (Wk_h @ R_topᵀ q_rot)
        axis_run = ∇_{x_run} m = −scale · J_N(x_run)ᵀ (Wk_h @ R_runᵀ q_rot)

    J_N the exact pre-attention norm Jacobian (`backends.norm_jacobian`: LayerNorm gpt2/neox, RMSNorm
    llama), R_p the RoPE rotation at the KEY's OWN position (identity on gpt2; Rᵀ = R with sin → −sin,
    orthogonal, exact for full or partial rotary; llama's GQA head→group map lives in the accessor's
    GQA-expanded Wk), q_rot the recon's own realized rotated query. `keys=(a,b)` fixes the contested
    pair; None takes the head's own (argmax, runner-up). `margin_closed` is the same closed-form margin
    `head_condition_axis` differentiates on the query side (tied against `pattern_margin`'s A31 margin
    in the gate, machine zero); the total differential ⟨q_axis,δx_q⟩+⟨axis_top,δx_top⟩+⟨axis_run,δx_run⟩
    closes in the gate (FD-tied), and at LAYER 0 an input-embedding perturbation at a key position is a
    DIRECT x_key perturbation the true model forward ties.
    Returns dict(axis_top [d], axis_run [d], margin_closed, top, runner, scores [q+1], sigma_top,
    sigma_run, x_top [d], x_run [d])."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    _l, _rf, _w, internals = ro
    x_all = np.asarray(internals[layer]['resid_in'], np.float64)
    n = x_all.shape[0]
    path = backend.attn_qk_path(model, layer, n)
    if len(path) == 8:
        gamma, beta, eps, Wq, bq, Wk, bk, scale = path
        cos = sin = rot = None
        center = True
    elif len(path) == 11:
        gamma, beta, eps, Wq, bq, Wk, bk, scale, cos, sin, rot = path
        center = True
    else:
        gamma, beta, eps, Wq, bq, Wk, bk, scale, cos, sin, rot, center = path
    gamma = np.asarray(gamma, np.float64)
    beta = None if beta is None else np.asarray(beta, np.float64)
    Wq_h = np.asarray(Wq, np.float64)[:, head, :]
    Wk_h = np.asarray(Wk, np.float64)[:, head, :]
    bq_h = 0.0 if bq is None else np.asarray(bq, np.float64)[head]
    bk_h = 0.0 if bk is None else np.asarray(bk, np.float64)[head]
    Kraw = (norm_forward(x_all, gamma, beta, center, eps) @ Wk_h + bk_h)[:q_pos + 1]
    if rot is not None:
        K = np.stack([_rope_rotate(Kraw[kk], cos[kk], sin[kk], rot) for kk in range(q_pos + 1)])
        rq = lambda vv: _rope_rotate(vv, cos[q_pos], sin[q_pos], rot)
        rkT = lambda vv, p: _rope_rotate(vv, cos[p], -sin[p], rot)
    else:
        K = Kraw
        rq = lambda vv: vv
        rkT = lambda vv, p: vv
    qvec = rq(norm_forward(x_all[q_pos][None], gamma, beta, center, eps)[0] @ Wq_h + bq_h)
    scores = scale * (K @ qvec)
    if keys is None:
        order = np.argsort(-scores, kind='stable')
        top, runner = (int(order[0]), int(order[1]))
    else:
        top, runner = (int(keys[0]), int(keys[1]))
    x_top, x_run = (x_all[top], x_all[runner])
    axis_top = scale * (norm_jacobian(x_top, gamma, center, eps).T @ (Wk_h @ rkT(qvec, top)))
    axis_run = -scale * (norm_jacobian(x_run, gamma, center, eps).T @ (Wk_h @ rkT(qvec, runner)))
    return dict(axis_top=axis_top, axis_run=axis_run, margin_closed=float(scores[top] - scores[runner]), top=top, runner=runner, scores=scores, sigma_top=float(norm_sigma(x_top, center, eps)), sigma_run=float(norm_sigma(x_run, center, eps)), x_top=x_top, x_run=x_run)

def attention_object(model, ids, q_pos, layer, head, keys=None, backend=None, recon_out=None):
    """THE COMPLETE ATTENTION OBJECT of head (`layer`, `head`) at `q_pos` — the four-part read named
    by KERNEL.md's differential-structure section (C82's scope amendment), assembled thin over the
    existing exact readers on ONE recon: the QUERY-side condition axis (`head_condition_axis` — what
    the query gate listens to, at fixed realized keys), the two KEY-side axes (`head_key_axes` — what
    each contested key's gate listens to, at fixed realized query), and the PAYLOAD (the per-source
    V/OV split `readers.head_source_split`, A30 — what the head DELIVERS from each source position,
    identity-tied). `keys=(a,b)` fixes the contested pair; None takes the head's own (argmax,
    runner-up), then the SAME pair is used on both sides. Returns dict(q_axis [d], k_axis_top [d],
    k_axis_run [d], payload [T, d], payload_err, top, runner, margin_closed, q_record, k_record)."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    qa = head_condition_axis(model, ids, q_pos, layer, head, keys=keys, backend=backend, recon_out=ro)
    ka = head_key_axes(model, ids, q_pos, layer, head, keys=(qa['top'], qa['runner']), backend=backend, recon_out=ro)
    split, err = head_source_split(model, ids, q_pos, layer, head, backend=backend, recon_out=ro)
    return dict(q_axis=qa['axis'], k_axis_top=ka['axis_top'], k_axis_run=ka['axis_run'], payload=split, payload_err=float(err), top=qa['top'], runner=qa['runner'], margin_closed=ka['margin_closed'], q_record=qa, k_record=ka)

def condition_sensitivity(axis, directions, n_null=1000, seed=0):
    """Exact directional derivatives of the gate quantity along named `directions`
    ({name: vec [d]}), each normalized — the [135]-T2 statistic as a spectrum — with a seeded
    random-unit-direction null (the matched-norm null of the frozen [135] protocol). Pure algebra
    on the axis (the axis IS the exact gradient). Returns dict(derivs {name: d/dε}, null_abs_p95,
    null_abs_p99, pct {name: percentile of |deriv| in the |null|}, n_null, seed)."""
    axis = np.asarray(axis, np.float64)
    d = axis.shape[0]
    rng = np.random.default_rng(seed)
    null_dirs = rng.standard_normal((int(n_null), d))
    null_dirs /= np.linalg.norm(null_dirs, axis=1, keepdims=True)
    null = np.abs(null_dirs @ axis)
    derivs, pct = ({}, {})
    for name, vec in directions.items():
        u = np.asarray(vec, np.float64)
        u = u / (np.linalg.norm(u) + 1e-300)
        val = float(axis @ u)
        derivs[name] = val
        pct[name] = float(100.0 * np.mean(null <= abs(val)))
    return dict(derivs=derivs, null_abs_p95=float(np.percentile(null, 95)), null_abs_p99=float(np.percentile(null, 99)), pct=pct, n_null=int(n_null), seed=int(seed))

def condition_sources(model, ids, pos, spec, backend=None, recon_out=None):
    """WHO WROTE THE CONDITION — the source decomposition of the gate quantity, with the
    inherited machine-zero identity and the deciding set over the source fan (napkin 24: the
    constant term enters as a member).

    spec = ("neuron", layer, j): the A28 pre-activation fan — members are the upstream components'
    exact contributions to the neuron's gating quantity plus "c0"; Σ == the recon's own gate (err
    returned). GELU backends (gpt2/neox): the scalar pre-activation via `preact_account`. SwiGLU
    (llama): the GATE pre-activation via `preact_account_swiglu` (the selector's condition, the same
    quantity `neuron_condition_axis` reads on SwiGLU), c0 = 0 exactly (RMSNorm β-free + gate bias-free).
    spec = ("head", layer, head[, top, runner]): the A31 margin fan (`pattern_margin`) — members are
    the query-writers' margin pushes plus "const" (backend-parametric: gpt2/neox/llama incl. GQA+RoPE).

    ORIENTATION (the [139] ⚑ fix): `deciding_set` takes a positively-oriented margin, so the
    fan and gate are oriented by sign(gate_value) before the corner read (orient ∈ {+1, −1},
    returned; +1 path bit-identical to the pre-fix behavior). gate_value stays the true SIGNED
    quantity. This is exactly the composition both [139] wave tracks used, lead-re-derived.
    Returns dict(kind, gate_value, orient, fan {name: contrib}, err,
    deciding {k_star, members, ...})."""
    backend = backend or _default_backend()
    kind = spec[0]
    if kind == 'neuron':
        layer, j = (int(spec[1]), int(spec[2]))
        if getattr(backend, 'mlp_up_proj', None) is not None:
            acct, _acct_up, c0, gate_pre, _up_pre, err, _err_up = preact_account_swiglu(model, ids, pos, layer, backend=backend, recon_out=recon_out)
            pre = gate_pre
        else:
            acct, c0, pre, err = preact_account(model, ids, pos, layer, backend=backend, recon_out=recon_out)
        fan = {str(k): float(np.asarray(v, np.float64)[j]) for k, v in acct.items()}
        fan['c0'] = float(np.asarray(c0, np.float64)[j])
        gate_value = float(np.asarray(pre, np.float64)[j])
        err = abs(float(err))
    elif kind == 'head':
        layer, head = (int(spec[1]), int(spec[2]))
        keys = (int(spec[3]), int(spec[4])) if len(spec) > 4 else None
        pm = pattern_margin(model, ids, pos, layer, head, keys=keys, backend=backend, recon_out=recon_out)
        fan = {str(k): float(v) for k, v in pm['fan'].items()}
        fan['const'] = float(pm['const_margin'])
        gate_value = float(pm['margin'])
        err = abs(float(pm['err_margin']))
    else:
        raise ValueError(f'condition_sources: unknown spec kind {kind!r}')
    names = list(fan.keys())
    contribs = np.array([fan[nm] for nm in names], np.float64)
    orient = 1.0 if gate_value >= 0.0 else -1.0
    ds = deciding_set(contribs * orient, gate_value * orient, names=names)
    return dict(kind=kind, gate_value=gate_value, orient=orient, fan=fan, err=err, deciding=dict(k_star=ds['k_star'], members=ds['members'], loo_necessary=ds['loo_necessary'], n_pos=ds['n_pos']))

def condition_set(model, ids, pos, spec, basis=None, n_null=1000, seed=0, backend=None, recon_out=None):
    """THE ASSEMBLED CONDITION SET of a component at an operating point — C46's account object:
    the exact condition AXIS, the source decomposition of the gate (who wrote the condition,
    identity-tied), and the sensitivity spectrum over an optional interpretable `basis`
    ({name: vec}) against the seeded random-direction null. spec as in `condition_sources`.
    Returns dict(spec, axis record, sources record, sensitivity record | None)."""
    backend = backend or _default_backend()
    ro = recon_out if recon_out is not None else backend.recon(model, ids)
    if spec[0] == 'neuron':
        ax = neuron_condition_axis(model, ids, pos, int(spec[1]), int(spec[2]), backend=backend, recon_out=ro)
    elif spec[0] == 'head':
        keys = (int(spec[3]), int(spec[4])) if len(spec) > 4 else None
        ax = head_condition_axis(model, ids, pos, int(spec[1]), int(spec[2]), keys=keys, backend=backend, recon_out=ro)
    else:
        raise ValueError(f'condition_set: unknown spec kind {spec[0]!r}')
    src = condition_sources(model, ids, pos, spec, backend=backend, recon_out=ro)
    sens = condition_sensitivity(ax['axis'], basis, n_null=n_null, seed=seed) if basis else None
    return dict(spec=tuple(spec), axis=ax, sources=src, sensitivity=sens)
