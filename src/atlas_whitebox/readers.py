"""readers.py — the BACKEND-AGNOSTIC reads.

Each reader takes a `backend` (default the GPT-2 backend) and consumes ONLY the contract surface (recon / final_norm /
unembed), so it runs on ANY architecture (GPT-2 / Llama-Qwen / GPT-NeoX). The fan math is norm-aware
(`fan_through_norm`): LayerNorm centers the write, RMSNorm does not.

Stage 1d: the parametric signed fan + coverage. account / redundancy / the arch-specific finer reads (composition,
mlp_sources, neuron_decompose) follow as the backends gain those methods (Stage 1e+). The Stage-1 dissolution
COMPLETED (session 24): the legacy gpt2-only fan copy is deleted; `native_compiler` re-imports `from_weights_fan`
from here (gpt2 default backend — identical numbers).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import itertools
import math
import numpy as np
from .backends import norm_sigma, fan_through_norm, shadow_through_norm
from .atoms import exact_coverage_decompose, participation_ratio, carriers_read_dir

def _default_backend():
    from .backends.gpt2 import GPT2
    return GPT2

def from_weights_fan(model, ids, read_pos, target_id, foil_id=None, backend=None):
    """The signed fan toward (target − foil) at `read_pos`, routed through `backend` (default gpt2). foil_id=None ->
    target vs the vocab mean. Returns (con, logit_diff, residual); residual -> 0 by construction (the fan is an identity,
    not a fit). Backend-agnostic — `con` keys are the backend's `writes` keys + "ln_f_bias" (LayerNorm only; RMSNorm has none)
+ "unembed_bias" (the per-class classifier bias — ViT only; decoder lm_heads have none).

    WHAT A CLOSING RESIDUAL DOES **NOT** ESTABLISH — this reader's own blind class, derived (s78).
    Both sides of the residual come from ONE `backend.recon(model, ids)`: `logit_diff` is read off that
    recon and `con` decomposes that same recon's writes. So the residual asks "does the decomposition
    sum to the thing it decomposes?" and NOTHING else. It is an algebraic identity in
    `(model, ids, read_pos, target_id, foil_id)` and closes for ANY values of them. Therefore:

      B(residual -> 0) = every proposition about those five arguments.

    In particular a closing fan is NOT evidence that the weights are the declared ones, that `ids` is
    the declared input, that `read_pos` is the intended position, that `target_id`/`foil_id` are the
    intended readout rows, or that a PLANT realizes its declared construction. **The fan verifies the
    FAITHFULNESS OF THE DECOMPOSITION, never the IDENTITY OF THE OBJECT DECOMPOSED.**

    Measured instance (e164's freeze review, `reasoner/percept.py`'s planted perceiver): reading a
    position-0-calibrated plant at position 1 leaves the off-target logit at 3.1e-2 where position 0
    gives 4.4e-16 -- and **the fan residual closes at BOTH, at 0.000e+00 on the inexact one.** The
    argmax survived too, so a decode-shaped bar would not have noticed either.

    THE COMPLEMENT IS ALREADY BUILT, and naming it is the point of this note: the weights are covered
    by the gates' roster digests + git HEAD blobs, `ids` by the declared-roster refusals and wire
    alphabet inversions, the readout rows by the strict-argmax requirement at the emission sites, and
    the plant's exactness by an OFF-TARGET MAGNITUDE check. **A plant-exactness claim owes that
    magnitude check; a closing fan is not evidence for one.** Full derivation and the per-cell
    coverage map: `atlas_tools/docs/FAN_BLIND_CLASS_S78.md`."""
    backend = backend or _default_backend()
    logits, resid_final, writes, _ = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    logits = np.asarray(logits, np.float64)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    if foil_id is None:
        d = U[target_id] - U.mean(0)
        logit_diff = float(logits[read_pos][target_id] - logits[read_pos].mean())
    else:
        d = U[target_id] - U[foil_id]
        logit_diff = float(logits[read_pos][target_id] - logits[read_pos][foil_id])
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    if beta is not None:
        con['ln_f_bias'] = float(beta @ d)
    ub_fn = getattr(backend, 'unembed_bias', None)
    ub = ub_fn(model) if ub_fn is not None else None
    if ub is not None:
        ub = np.asarray(ub, np.float64)
        ub_ref = float(ub[foil_id]) if foil_id is not None else float(ub.mean())
        con['unembed_bias'] = float(ub[target_id] - ub_ref)
    return (con, logit_diff, logit_diff - sum(con.values()))

def single_logit_fan(model, ids, read_pos, target_id, backend=None):
    """The signed fan toward ONE RAW logit (no foil, no vocab-mean reference): every component's exact
    contribution to logit_target at `read_pos`, d = U[target]. Σ con (+ "ln_f_bias" under LayerNorm) ==
    the logit itself, residual → 0 — the same identity as `from_weights_fan` at the rawest reference. The
    building block for CROSS-SEQUENCE logit differences (e.g. the pair grain's Δ_v = L_v(c+[v]) − L_v(c+[w]):
    the difference of two single-logit fans is an identity on Δ_v, and the sequence-independent β·d term
    cancels exactly). Returns (con, logit, residual)."""
    backend = backend or _default_backend()
    logits, resid_final, writes, _ = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    d = np.asarray(backend.unembed(model), np.float64)[target_id]
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    if beta is not None:
        con['ln_f_bias'] = float(beta @ d)
    ub_fn = getattr(backend, 'unembed_bias', None)
    ub = ub_fn(model) if ub_fn is not None else None
    if ub is not None:
        con['unembed_bias'] = float(np.asarray(ub, np.float64)[target_id])
    logit = float(np.asarray(logits, np.float64)[read_pos][target_id])
    return (con, logit, logit - sum(con.values()))

def single_logit_neurons(model, ids, read_pos, layer, target_id, backend=None, recon_out=None):
    """The per-neuron grain of `single_logit_fan`: MLP `layer`'s contributions to the RAW logit_target at
    `read_pos` (contrib_j = act_j · (write row j through the final norm along U[target]); + bias write).
    Returns (contribs [n_inner], gate_r) with gate_r = |Σ contribs + bias_con − the ("mlp", layer) component
    of `single_logit_fan`| → 0. Differenced across two continuations this is the NEURON grain of the pair
    account's Δ terms (who carries the chosen token's self-inhibition — the 022 circuit read). Pass a
    precomputed `recon_out` (the `injection_response` pattern) to read many layers from one forward."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    d = np.asarray(backend.unembed(model), np.float64)[target_id]
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    act = np.asarray(internals[layer]['act'], np.float64)[read_pos]
    rows, bias = backend.mlp_neuron_writes(model, layer)
    per_row = np.array(rows, dtype=np.float64, order='C')
    if center:
        per_row -= per_row.mean(1, keepdims=True)
    per_row *= gamma
    per_row /= sigma
    per_row *= d
    contribs = act * per_row.sum(1)
    bias_con = fan_through_norm(np.asarray(bias, np.float64), gamma, sigma, d, center) if bias is not None else 0.0
    mlp_fan = fan_through_norm(np.asarray(writes['mlp', layer], np.float64)[read_pos], gamma, sigma, d, center)
    return (contribs, abs(float(contribs.sum() + bias_con) - float(mlp_fan)))

def neuron_decompose(model, ids, read_pos, layer, target_id, foil_id=None, backend=None):
    """The per-neuron contributions of MLP `layer` to the (target − foil) margin at `read_pos`, routed through
    `backend`. contrib_j = act_j · (neuron j's write row through the final norm) — the SAME kernel for GELU / SwiGLU /
    erf-GELU; only `act` and the write rows differ per backend. Returns (contribs [n_inner], gate_r), where
    gate_r = |Σ contrib + bias_contrib − the MLP component's fan| -> 0 (the per-neuron GATE-R, the construction
    invariant across architectures). The fan kernel is linear in the write, so the neurons exactly partition the MLP fan."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    d = U[target_id] - U[foil_id] if foil_id is not None else U[target_id] - U.mean(0)
    act = np.asarray(internals[layer]['act'], np.float64)[read_pos]
    rows, bias = backend.mlp_neuron_writes(model, layer)
    rows = np.asarray(rows, np.float64)
    rc = rows - rows.mean(1, keepdims=True) if center else rows
    contribs = act * (rc * (gamma / sigma) @ d)
    bias_contrib = fan_through_norm(np.asarray(bias, np.float64), gamma, sigma, d, center) if bias is not None else 0.0
    mlp_fan = fan_through_norm(np.asarray(writes['mlp', layer], np.float64)[read_pos], gamma, sigma, d, center)
    gate_r = abs(float(contribs.sum()) + bias_contrib - mlp_fan)
    return (contribs, gate_r)

def neuron_reflexivity(model, layer, backend=None):
    """Per-neuron alignment of an MLP neuron's WRITE direction with its READ direction — does neuron j write back onto the
    axis it READS (self-restoring / REFLEXIVE) or onto a DIFFERENT axis (OUTWARD — a containment-field / cross-variable
    emitter, CHIDI-T principles 12–14)? `reflexivity_j = cos(center(W_in[:, j]), center(write_row_j))`: |cos| ≈ 1 =
    reflexive (writes what it read), ≈ 0 = outward (writes an axis it did NOT read). A pure WEIGHT read — no forward: the
    input-dependent σ of the pre-MLP norm is a positive scalar (cosine-invariant), so it drops out. Both directions are
    mean-centered — the all-ones component is LayerNorm-invisible (the e35 law). Backend-parametric (gpt2 / llama / neox):
    read = the `mlp_in_proj` column (what the neuron responds to), write = the `mlp_neuron_writes` row. GRAIN: the
    coordinate-basis alignment of the input-projection column and the write row; folding the pre-MLP norm's γ (the
    raw-residual-dynamics grain, `mlp_norm`) into the read is the next read. Returns (reflexivity [n_inner], write_norm
    [n_inner]) — `write_norm` (the write-row norm, centered iff the norm centers) says which neurons actually write, so
    the caller can weight/filter (a near-zero-write neuron's cosine is meaningless).

    CENTERING IS THE NORM'S (Plan 3, S-I3.1): both directions are centered exactly when `backend.mlp_norm(model,
    layer)` says center (LayerNorm: gpt2 / neox / vit). Under RMSNorm (llama) the all-ones direction is NOT invisible
    (mechanisms/common_mode: "NOT RMSNorm"; Lean orthogonal_sq), so the raw column and row are compared — the
    `neuron_controller` / `direction_exposure` rule. A llama neuron reading and writing along 1_d reads +1 here; the
    centered form would read 0 (both centered vectors vanish)."""
    backend = backend or _default_backend()
    read = np.asarray(backend.mlp_in_proj(model, layer), np.float64).T
    write, _bias = backend.mlp_neuron_writes(model, layer)
    write = np.asarray(write, np.float64)
    _g, center, _eps = backend.mlp_norm(model, layer)
    if center:
        read = read - read.mean(1, keepdims=True)
        write = write - write.mean(1, keepdims=True)
    rn = np.linalg.norm(read, axis=1)
    wn = np.linalg.norm(write, axis=1)
    denom = rn * wn
    cos = np.where(denom > 1e-30, (read * write).sum(1) / np.where(denom > 1e-30, denom, 1.0), 0.0)
    return (cos, wn)

def reflexivity_scan(model, backend=None, layers=None, z=4.0, write_quantile=0.5, top_k=8):
    """Scan a WHOLE model's MLP neurons for REFLEXIVE (self-restoring: write ∥ read) vs OUTWARD (write ⟂ read) structure,
    aggregating `neuron_reflexivity` across layers AGAINST THE ISOTROPIC NULL. Two independent directions are
    near-orthogonal (cos std ≈ 1/√d_eff; d_eff = d − 1 when the pre-MLP norm centers, d under RMSNorm, read from
    `backend.mlp_norm` as `direction_exposure` does — Plan 3, S-I3.2), so OUTWARD (|cos|≈0) is the BASELINE — a bare outward neuron is
    indistinguishable from random — and REFLEXIVE (|cos| well above the null) is the signal. A pure WEIGHT read (no
    forward). Each neuron is weighted by its write-norm (how much it can write); a neuron is flagged REFLEXIVE when
    z = |cos|/null_std ≥ `z` AND its write-norm is ≥ the `write_quantile` quantile (a near-zero-write neuron's cos is
    meaningless). Signed cos separates self-AMPLIFY (cos→+1, writes what it read) from self-SUPPRESS / negative feedback
    (cos→−1, writes the OPPOSITE — the settle.py restoring constraint). Backend-parametric. Returns
      {d_eff, null_std, null_mean_abscos, n_reflexive, reflexive_frac_w,
       layers: [{layer, n, mean_abscos_w, excess, n_reflexive, reflexive_frac_w, top: [(j, cos, wnorm, z)]}],
       top_reflexive: [(layer, j, cos, wnorm, z)]}   (top by |z|; `excess` = layer mean|cos| − the null mean)."""
    backend = backend or _default_backend()
    if layers is None:
        n_layer = getattr(model.config, 'n_layer', None) or getattr(model.config, 'num_hidden_layers', None)
        layers = list(range(int(n_layer)))
    per_layer, flagged = ([], [])
    d_eff = null_std = null_mean = None
    tot_w = tot_reflex_w = 0.0
    for L in layers:
        cos, wn = neuron_reflexivity(model, L, backend=backend)
        acos = np.abs(cos)
        if d_eff is None:
            rows, _b = backend.mlp_neuron_writes(model, L)
            _g, center, _eps = backend.mlp_norm(model, L)
            d_eff = int(np.asarray(rows).shape[1]) - (1 if center else 0)
            null_std = 1.0 / np.sqrt(d_eff)
            null_mean = float(np.sqrt(2.0 / (np.pi * d_eff)))
        zsc = acos / null_std
        w = wn / (wn.sum() + 1e-30)
        wq = float(np.quantile(wn, write_quantile)) if len(wn) else 0.0
        mask = (zsc >= z) & (wn >= wq)
        order = [int(j) for j in np.argsort(-(acos * (wn >= wq)))[:top_k]]
        per_layer.append({'layer': int(L), 'n': int(len(cos)), 'mean_abscos_w': round(float((w * acos).sum()), 4), 'excess': round(float((w * acos).sum()) - null_mean, 4), 'n_reflexive': int(mask.sum()), 'reflexive_frac_w': round(float(w[mask].sum()), 4), 'top': [(j, round(float(cos[j]), 3), round(float(wn[j]), 3), round(float(zsc[j]), 1)) for j in order]})
        for j in np.nonzero(mask)[0]:
            flagged.append((int(L), int(j), float(cos[j]), float(wn[j]), float(zsc[j])))
        tot_w += float(wn.sum())
        tot_reflex_w += float(wn[mask].sum())
    flagged.sort(key=lambda t: -abs(t[4]))
    return {'d_eff': d_eff, 'null_std': round(null_std, 4), 'null_mean_abscos': round(null_mean, 4), 'n_reflexive': len(flagged), 'reflexive_frac_w': round(tot_reflex_w / (tot_w + 1e-30), 4), 'layers': per_layer, 'top_reflexive': [(L, j, round(c, 3), round(wnn, 3), round(zz, 1)) for L, j, c, wnn, zz in flagged[:top_k]]}

def neuron_controller(model, layer, j, backend=None):
    """The CONTROLLER CONSTANTS of MLP neuron j — the reflexive/outward read (`neuron_reflexivity`) taken to the
    RAW-RESIDUAL grain (the γ-fold its docstring names as the next read) and made an exact ACCOUNT. Folding the pre-MLP
    norm's γ into the read column gives the axis the neuron reads off the raw residual, and the pre-activation becomes
    an EXACT affine function of the residual's component on that axis:

        u_j = k_read · a / σ + c₀        (a = x·ĝ ; σ = the pre-MLP norm scale of x ; EXACT, no fit)

    where ĝ = unit(center_if_LN(γ⊙r_j)) is the folded read axis, k_read = |center_if_LN(γ⊙r_j)|, and c₀ = β·r_j +
    in_bias_j (the σ-independent offset; 0 for RMSNorm/bias-free). The neuron's write onto its OWN read axis is
    act_j·k_write with k_write = w_j·ĝ — so the single-neuron map on the axis is a + f(k_read·a/σ + c₀)·k_write, and
    its slope (the per-pass map multiplier, `construct.dynamics.derive_stability`'s 1+dΔ/dx in closed form) is
    1 + f′(u)·k_read·k_write/σ — a DAMPER (multiplier < 1 while firing) iff k_write < 0. σ-fixed form; the exact
    slope including the LN-shadow term is `controller_multiplier(..., x=residual)`. GRAIN: GELU-family backends
    (gpt2/neox — act = f(u) scalar); for SwiGLU (llama) the u-identity covers the GATE pre-activation only.
    Returns {ghat [d], k_read, c0, k_write, cos_folded, write_norm, read_col [d]}."""
    backend = backend or _default_backend()
    r = np.asarray(backend.mlp_in_proj(model, layer), np.float64)[:, j]
    gamma, beta, center, eps, in_bias = backend.mlp_pre(model, layer)
    w = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)[j]
    g = np.asarray(gamma, np.float64) * r
    gc = g - g.mean() if center else g
    k_read = float(np.linalg.norm(gc))
    ghat = gc / (k_read + 1e-300)
    c0 = float(np.asarray(beta, np.float64) @ r if beta is not None else 0.0) + float(in_bias[j] if in_bias is not None else 0.0)
    k_write = float(w @ ghat)
    wc = w - w.mean() if center else w
    wn = float(np.linalg.norm(wc))
    cos_folded = float(gc @ wc / (k_read * wn + 1e-300))
    return {'ghat': ghat, 'k_read': k_read, 'c0': c0, 'k_write': k_write, 'cos_folded': cos_folded, 'write_norm': wn, 'read_col': r}

def controller_u(k, a, sigma):
    """The EXACT pre-activation from the controller constants: u = k_read·a/σ + c₀ (an identity, verifiable against
    recon internals['pre'] to machine zero). `a` = residual·ghat, `sigma` = norm_sigma of the pre-MLP residual."""
    return k['k_read'] * np.asarray(a, np.float64) / np.asarray(sigma, np.float64) + k['c0']

def controller_multiplier(k, u, sigma, act_prime, x=None, gamma=None, center=True, eps=1e-05):
    """The per-pass MAP MULTIPLIER of the single-neuron loop on its own read axis: d(a + f(u(a))·k_write)/da.
    σ-FIXED form (x=None): 1 + f′(u)·k_read·k_write/σ — the interpretable damping factor (< 1 = contractive while
    firing). EXACT form (pass the pre-MLP residual `x` + the norm's γ): the read gain becomes r·(J_norm(x)·ĝ) — the
    LN-SHADOW term included, so the slope matches a finite difference of the recon map to machine precision.
    `act_prime` = the activation derivative (gpt2: backends.gpt2.gelu_new_prime)."""
    fp = np.asarray(act_prime(u), np.float64)
    if x is None:
        return 1.0 + fp * k['k_read'] * k['k_write'] / np.asarray(sigma, np.float64)
    from .backends import norm_jacobian
    Jg = norm_jacobian(np.asarray(x, np.float64), np.asarray(gamma, np.float64), center, eps) @ k['ghat']
    return 1.0 + fp * float(k['read_col'] @ Jg) * k['k_write']

def preact_account(model, ids, read_pos, layer, backend=None, recon_out=None):
    """WHO WRITES A NEURON'S PRE-ACTIVATION — the read-side fan. For MLP `layer` at `read_pos`: every
    upstream component's EXACT contribution to every neuron's pre-activation, through the pre-MLP norm
    at the realized scale — the output-fan identity pointed at an INTERIOR read surface. With ĝ_j the
    folded read axis and c₀_j the σ-independent offset (`neuron_controller`'s objects, vectorized) and
    x the MLP branch input:

        u_j = Σ_k (w_k · gc_j)/σ(x) + c₀_j ,   Σ_k acct_k[j] + c₀[j] == the recon's own pre[j]

    (machine zero; gated `--controller-check` (9)). Branch MEMBERSHIP is arch-derived and
    SELF-VERIFIED against the recon's `mlp_in` (sequential backends include same-layer attention
    writes; parallel-residual backends do not) — a membership mismatch fails loudly, never silently.
    GRAIN: defined on UNCARVED recons (under `remove=` the recon banks ORIGINAL head writes while the
    stream accumulates carved ones, so the membership sum cannot verify — recompute on the carved
    forward is not supported here). Returns (acct {component → [n_inner]}, c0 [n_inner],
    pre [n_inner], err)."""
    backend = backend or _default_backend()
    _l, _rf, writes, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[read_pos]
    gamma, beta, center, eps, in_bias = backend.mlp_pre(model, layer)
    R = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    G = np.asarray(gamma, np.float64)[:, None] * R
    Gc = G - G.mean(axis=0, keepdims=True) if center else G
    sigma = norm_sigma(x, center, eps)
    lay = lambda k: k[1] if isinstance(k, tuple) else -1
    older = [k for k in writes if k == 'embed' or (isinstance(k, tuple) and lay(k) < layer)]
    same_attn = [k for k in writes if isinstance(k, tuple) and lay(k) == layer and (k[0] in ('h', 'ab'))]
    best = None
    for members in (older + same_attn, older):
        s = np.zeros_like(x)
        for k in members:
            s = s + np.asarray(writes[k], np.float64)[read_pos]
        e = float(np.max(np.abs(s - x)))
        if best is None or e < best[0]:
            best = (e, members)
    if best[0] > 1e-09:
        raise AssertionError(f'preact_account: branch membership unresolved (residual {best[0]:.1e} — carved recon, or a backend outside the seq/parallel contract)')
    acct = {k: np.asarray(writes[k], np.float64)[read_pos] @ Gc / sigma for k in best[1]}
    c0 = np.asarray(beta, np.float64) @ R if beta is not None else np.zeros(R.shape[1])
    if in_bias is not None:
        c0 = c0 + np.asarray(in_bias, np.float64)
    pre = np.asarray(internals[layer]['pre'], np.float64)[read_pos]
    err = float(np.max(np.abs(sum(acct.values()) + c0 - pre)))
    return (acct, c0, pre, err)

def preact_channels(model, ids, read_pos, layer, backend=None, recon_out=None):
    """The two CONTROL CHANNELS of a neuron's pre-activation, `preact_account` (A28) FACTORED:
    `u_j = numerator_j / σ(x) + c0_j`, the NUMERATOR / READ channel `numerator_j = Σ_k (w_k · gc_j)` and
    the DENOMINATOR / SCALE channel `σ(x)`. A writer ORTHOGONAL to neuron j's folded read axis contributes
    EXACTLY 0 to `numerator_j` yet moves `u_j` through σ (it inflates ‖x‖ → σ grows → every term's 1/σ
    shrinks) — the TWO NON-INTERACTING control surfaces the corps rides (ATLAS_MAP scale-3 [043+045]: the
    corps is absent from u's numerator AND its scale term), here a from-weights read rather than measured.
    Returns {sigma, c0, pre, numerator [n_inner], component_numerator {component → [n_inner]}, err}.
    Backend-parametric (σ's centering follows the pre-MLP norm — LN gpt2/neox, RMS llama)."""
    backend = backend or _default_backend()
    recon_out = recon_out if recon_out is not None else backend.recon(model, ids)
    acct, c0, pre, err = preact_account(model, ids, read_pos, layer, backend=backend, recon_out=recon_out)
    x = np.asarray(recon_out[3][layer]['mlp_in'], np.float64)[read_pos]
    _g, _b, center, eps, _ib = backend.mlp_pre(model, layer)
    sigma = float(norm_sigma(x, center, eps))
    c0 = np.asarray(c0, np.float64)
    pre = np.asarray(pre, np.float64)
    return {'sigma': sigma, 'c0': c0, 'pre': pre, 'numerator': (pre - c0) * sigma, 'component_numerator': {k: np.asarray(v, np.float64) * sigma for k, v in acct.items()}, 'err': err}

def preact_account_swiglu(model, ids, read_pos, layer, backend=None, recon_out=None, _force_center=False, _force_members=None):
    """WHO WROTE A SwiGLU NEURON'S PRE-ACTIVATION — the read-side fan on the TWO gated read surfaces (A28, the
    SwiGLU/RMSNorm sibling of `preact_account`). A SwiGLU MLP has NO scalar pre and the recon stores none; its
    activation act_j = silu(gate_j)·up_j is a PRODUCT of two read paths (gate r_g, up r_u). This reader folds the
    same read-side fan across BOTH surfaces: with x = mlp_in[read_pos] = Σ_c w_c the residual the pre-MLP RMSNorm
    reads, γ the norm gain, R_gate/R_up the gate/up in-proj columns, σ = √(mean(x²)+eps) (RMSNorm: NO mean-subtract,
    NO β), and the γ-folded columns G• = γ⊙R•,

        gate_pre_j = Σ_c (w_c · G_gate[:,j])/σ + c₀ ,   up_pre_j = Σ_c (w_c · G_up[:,j])/σ + c₀ ,   c₀ = 0 exactly

    (RMSNorm β-free + gate/up bias-free), and silu(gate_pre)·up_pre == the recon's OWN `act` machine-zero. gate_pre/
    up_pre are RECOMPUTED from the recon's mlp_in + the weights (the recon stores neither) — the recon's own inner
    quantity. Branch MEMBERSHIP is self-verified against mlp_in (serial-llama: older writes + same-layer attention),
    exactly as A28 — a mismatch RAISES (never silently mis-attributes). GRAIN: uncarved recons; the llama/SwiGLU
    family. `_force_center`/`_force_members` are the gate CONTROLS (LN-center the read / override membership). Returns
    (acct_gate, acct_up, c0, gate_pre, up_pre, err_gate, err_up), each acct_• a dict {component → [n_inner]}."""
    from .backends.llama import rms_forward
    backend = backend or _default_backend()
    _l, _rf, writes, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    x = np.asarray(internals[layer]['mlp_in'], np.float64)[read_pos]
    gamma, beta, center, eps, in_bias = backend.mlp_pre(model, layer)
    center = True if _force_center else center
    gamma = np.asarray(gamma, np.float64)
    R_gate = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    R_up = np.asarray(backend.mlp_up_proj(model, layer), np.float64)
    G_gate = gamma[:, None] * R_gate
    G_up = gamma[:, None] * R_up
    if center:
        G_gate = G_gate - G_gate.mean(axis=0, keepdims=True)
        G_up = G_up - G_up.mean(axis=0, keepdims=True)
    sigma = norm_sigma(x, center, eps)
    lay = lambda k: k[1] if isinstance(k, tuple) else -1
    older = [k for k in writes if k == 'embed' or (isinstance(k, tuple) and lay(k) < layer)]
    same_attn = [k for k in writes if isinstance(k, tuple) and lay(k) == layer and (k[0] in ('h', 'ab'))]
    candidates = [_force_members] if _force_members is not None else [older + same_attn, older]
    best = None
    for members in candidates:
        s = np.zeros_like(x)
        for k in members:
            s = s + np.asarray(writes[k], np.float64)[read_pos]
        e = float(np.max(np.abs(s - x)))
        if best is None or e < best[0]:
            best = (e, members)
    if best[0] > 1e-09:
        raise AssertionError(f'preact_account_swiglu: branch membership unresolved (residual {best[0]:.1e} — carved recon, or a write outside the serial-SwiGLU contract)')
    members = best[1]
    acct_gate = {k: np.asarray(writes[k], np.float64)[read_pos] @ G_gate / sigma for k in members}
    acct_up = {k: np.asarray(writes[k], np.float64)[read_pos] @ G_up / sigma for k in members}
    c0 = np.asarray(beta, np.float64) @ R_gate if beta is not None else np.zeros(R_gate.shape[1])
    if in_bias is not None:
        c0 = c0 + np.asarray(in_bias, np.float64)
    h2 = rms_forward(np.asarray(internals[layer]['mlp_in'], np.float64), gamma, float(eps))[read_pos]
    gate_pre = h2 @ R_gate
    up_pre = h2 @ R_up
    err_gate = float(np.max(np.abs(sum(acct_gate.values()) + c0 - gate_pre)))
    err_up = float(np.max(np.abs(sum(acct_up.values()) + c0 - up_pre)))
    return (acct_gate, acct_up, c0, gate_pre, up_pre, err_gate, err_up)

def head_source_split(model, ids, read_pos, layer, head, backend=None, recon_out=None):
    """The per-SOURCE-POSITION split of a head's realized write (A30) — WHICH CONTEXT POSITIONS feed what
    attention head (`layer`, `head`) writes at `read_pos`, exact: the head's write is BY CONSTRUCTION the
    pattern-weighted sum of per-position value images,

        write_h[q] = Σ_k pat[q, k] · ((LN(resid_in[k]) @ Wv_h + bv_h) @ O_h),

    so `split[k] = pat[q, k] · v_img(k)` is an identity — Σ_k split == the recon's own
    `writes[("h", layer, head)][read_pos]` to machine zero (the returned `err`), and `split[k > read_pos]`
    is EXACTLY zero (causality; the pattern row is causal). The position-grain dual of `preact_account`:
    that names WHICH COMPONENT delivered a read surface's input; this names WHICH CONTEXT POSITION a head's
    delivery came from — the deformation/recomposition read (atlas-whitebox C14/052: what in the
    accumulated context feeds a trigger). Compose downstream by projection: `split @ dd` is each source
    position's exact share of the head's write along any direction. GRAIN: uncarved recons (under `remove=`
    the recon banks original head writes); the realized pattern + values are the recon's own. Backends:
    gpt2-family + neox + llama (`attn_value_path`) — NORM-AWARE: RMSNorm (β=None) picks `rms_forward` (no
    centering), LayerNorm keeps `ln_forward`; GQA is handled in the accessor (Wv np.repeat-expanded NKV→NH, so
    head h reads its own KV group). Returns (split [T, d], err)."""
    backend = backend or _default_backend()
    _l, _rf, writes, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    from .atoms import ln_forward
    x = np.asarray(internals[layer]['resid_in'], np.float64)
    gamma, beta, _eps, Wv, bv = backend.attn_value_path(model, layer)
    if beta is None:
        from .backends.llama import rms_forward
        vnorm = rms_forward(x, np.asarray(gamma, np.float64), float(_eps))
    else:
        vnorm = ln_forward(x, np.asarray(gamma, np.float64), np.asarray(beta, np.float64))
    v = vnorm @ np.asarray(Wv, np.float64)[:, head, :] + np.asarray(bv, np.float64)[head]
    O = np.asarray(backend.head_out_proj(model, layer), np.float64)[head]
    pat = np.asarray(internals[layer]['pat'][head], np.float64)
    split = pat[read_pos][:, None] * (v @ O)
    target = np.asarray(writes['h', layer, head], np.float64)[read_pos]
    err = float(np.abs(split.sum(axis=0) - target).max())
    return (split, err)

def _rope_rotate(t, cos_row, sin_row, rot):
    """Apply RoPE at ONE position to a single head-vector t [HD] (partial rotary on the first `rot` dims): rotate
    the first `rot` dims by (cos_row, sin_row), leave the tail untouched. LINEAR in t (a rotation, no additive
    term) — the property that lets the A31 query-side fan survive the rotation: Σ_c R(qvec_c) = R(Σ_c qvec_c),
    so the per-component contributions rotate but the identity Σ==scores stays exact. Mirrors the neox backend's
    own `rope` for a single vector."""
    t = np.asarray(t, np.float64)
    half = rot // 2
    tr, tp = (t[:rot], t[rot:])
    rh = np.concatenate([-tr[half:], tr[:half]])
    return np.concatenate([tr * cos_row + rh * sin_row, tp])

def query_score_account(model, ids, q_pos, layer, head, backend=None, recon_out=None):
    """WHO WRITES THE QUERY — the Q-side fan (A31). For attention head (`layer`, `head`) reading at
    `q_pos`: every upstream component's EXACT contribution to the head's pre-softmax SCORE against
    every key position, through the pre-attention norm at the realized scale. The keys are REALIZED
    (causality-fixed given the prefix); the query state decomposes over the components that wrote it:

        score[k] = scale · (LN(x_q) @ Wq_h + bq_h) · kvec_k ,   x_q = Σ_c w_c[q_pos]
        acct_c[k] = scale · (((w_c − mean(w_c))·γ)/σ(x_q) @ Wq_h) · kvec_k

    so Σ_c acct_c[k] + const[k] == score[k] (machine zero, the returned err_sum; const carries the
    β/bq terms), and softmax(score) == the recon's own pattern row (err_pat) — the reader is tied to
    the recon through its own realized object. The COMPONENT-grain dual of `head_source_split`: A30
    names WHICH CONTEXT POSITION a head's delivery came from; A31 names WHICH COMPONENT steered the
    head's pattern there (the deformation's driver — atlas-whitebox 053/056: what moves the
    patterns). Δ-composition across two contexts is the caller's (old keys are causality-fixed, so
    Δscore over old k is carried by the QUERY side alone). Branch membership is strictly-upstream
    components (attention reads the block input) and is SELF-VERIFIED against the recon's resid_in —
    a mismatch fails loudly. GRAIN: uncarved recons; gpt2-family AND the RoPE family (neox AND llama) — the
    backend's `attn_qk_path` returns per-position cos/sin/rot for RoPE and the reader applies the (linear) rotation
    to the keys + query components, so the fan survives it exactly (C32; the score_fan/ RoPE Q-side). The reader is
    NORM-AWARE: LayerNorm backends (gpt2/neox) center the write + carry β; the RMSNorm backend (llama) skips both
    (β=None, GQA-expanded Wk from `LLAMA.attn_qk_path`), the read survives GQA + full RoPE + RMSNorm at once.
    Returns (acct {component → [q_pos+1]}, const [q_pos+1], scores [q_pos+1], err_sum, err_pat)."""
    backend = backend or _default_backend()
    _l, _rf, writes, internals = recon_out if recon_out is not None else backend.recon(model, ids)
    from .atoms import ln_forward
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
    if center:
        Kraw = (ln_forward(x_all, gamma, beta, eps) @ Wk_h + bk_h)[:q_pos + 1]
    else:
        from .backends.llama import rms_forward
        Kraw = (rms_forward(x_all, gamma, eps) @ Wk_h + bk_h)[:q_pos + 1]
    if rot is not None:
        K = np.stack([_rope_rotate(Kraw[kk], cos[kk], sin[kk], rot) for kk in range(q_pos + 1)])
        rq = lambda vv: _rope_rotate(vv, cos[q_pos], sin[q_pos], rot)
    else:
        K = Kraw
        rq = lambda vv: vv
    x = x_all[q_pos]
    lay = lambda k: k[1] if isinstance(k, tuple) else -1
    members = [k for k in writes if k == 'embed' or (isinstance(k, tuple) and lay(k) < layer)]
    s = x * 0.0
    for k in members:
        s = s + np.asarray(writes[k], np.float64)[q_pos]
    e_mem = float(np.max(np.abs(s - x)))
    if e_mem > 1e-09:
        raise AssertionError(f'query_score_account: branch membership unresolved (residual {e_mem:.1e} — carved recon, or a backend outside the strictly-upstream contract)')
    if center:
        xc = x - x.mean()
        sig = float(np.sqrt((xc ** 2).mean() + eps))
    else:
        sig = float(np.sqrt((x ** 2).mean() + eps))
    acct = {}
    for k in members:
        w = np.asarray(writes[k], np.float64)[q_pos]
        if center:
            acct[k] = scale * (rq((w - w.mean()) / sig * gamma @ Wq_h) @ K.T)
        else:
            acct[k] = scale * (rq(w / sig * gamma @ Wq_h) @ K.T)
    if center:
        const = scale * (rq(beta @ Wq_h + bq_h) @ K.T)
        qvec = ln_forward(x[None], gamma, beta, eps)[0] @ Wq_h + bq_h
    else:
        from .backends.llama import rms_forward
        const = scale * (rq(np.zeros(Wq_h.shape[1]) + bq_h) @ K.T)
        qvec = rms_forward(x[None], gamma, eps)[0] @ Wq_h + bq_h
    scores = scale * (rq(qvec) @ K.T)
    err_sum = float(np.max(np.abs(sum(acct.values()) + const - scores)))
    e = np.exp(scores - scores.max())
    pat = np.asarray(internals[layer]['pat'][head], np.float64)[q_pos, :q_pos + 1]
    err_pat = float(np.max(np.abs(e / e.sum() - pat)))
    return (acct, const, scores, err_sum, err_pat)

def mlp_layer_gain(model, layer, dd, x, pre, backend=None, act_prime=None, per_neuron=False):
    """The LAYER-level first-order response gain of MLP `layer` along a unit direction `dd` — the whole layer's
    Jacobian element on that axis at operating point (x, pre): J_dd = Σ_m f′(u_m)·(r_mᵀ·J_norm(x)·d̂)·(w_m·d̂),
    the LN-shadow included. The multi-neuron generalization of `controller_multiplier` (for a single live neuron the
    layer gain is its multiplier − 1): how hard the WHOLE MLP pushes back on a feature injected along d̂ at this
    residual — < 0 = active counter-suppression (the distributed-homeostasis read), ≈ 0 = indifferent (the untrained
    null). `x`/`pre` are the layer's `mlp_in`/`pre` at ONE position (from recon internals) — loop positions in the
    caller. FIRST-ORDER: exact against an infinitesimal injection; a finite removal's exact response is the paired
    recon(remove=) account. act_prime defaults to gelu_new_prime (the GELU-family grain; SwiGLU needs its own).
    `per_neuron=True` returns the [n_inner] c_m vector instead (Σ c_m == the scalar gain — the population-share
    decomposition, the SwiGLU `per_neuron` counterpart)."""
    backend = backend or _default_backend()
    if act_prime is None:
        from .backends.gpt2 import gelu_new_prime as act_prime
    from .backends import norm_jacobian
    gamma, _beta, center, eps, _ib = backend.mlp_pre(model, layer)
    W_in = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    kw = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64) @ np.asarray(dd, np.float64)
    Jd = norm_jacobian(np.asarray(x, np.float64), np.asarray(gamma, np.float64), center, eps) @ np.asarray(dd, np.float64)
    c = np.asarray(act_prime(np.asarray(pre, np.float64)), np.float64) * (Jd @ W_in) * kw
    return c if per_neuron else float(c.sum())

def swiglu_layer_gain(model, layer, dd, x, backend=None, per_neuron=False):
    """The SwiGLU counterpart of `mlp_layer_gain` — the whole MLP's first-order response gain along unit `dd` at
    operating point `x` (the raw pre-MLP residual, recon internals `mlp_in`[t]), for gated MLPs where the scalar
    map act = f(u) does NOT apply (act_j = silu(g_j)·u_j — TWO read columns per neuron, gate r_g and up r_u):

        c_j  = [silu′(g_j)·(r_gⱼ·J_norm(x)·d̂)·u_j + silu(g_j)·(r_uⱼ·J_norm(x)·d̂)] · (w_j·d̂)
        J_dd = Σ_j c_j                      (per_neuron=True returns the [n_inner] c vector instead)

    g, u are computed from x through the backend's own norm + projections (no internals needed); J_norm is exact
    (RMS: no centering), so the closed form matches a central difference of the from-weights MLP map to machine
    precision (the --controller-check (8) tie). The single-neuron per-pass MAP MULTIPLIER on its own axis is
    1 + c_j — the A19 quantity at the SwiGLU grain (this closes the `mlp_pre` docstring's caveat: the u-identity
    covers the gate path; the RESPONSE account needs both paths, and this is it). < 0 = active counter-suppression
    (damper), ≈ 0 = the untrained null — same reading as A20."""
    backend = backend or _default_backend()
    from .backends import norm_forward, norm_jacobian
    from .backends.llama import silu, silu_prime
    gamma, center, eps = backend.mlp_norm(model, layer)
    x = np.asarray(x, np.float64)
    dd = np.asarray(dd, np.float64)
    Rg = np.asarray(backend.mlp_in_proj(model, layer), np.float64)
    Ru = np.asarray(backend.mlp_up_proj(model, layer), np.float64)
    W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
    h = norm_forward(x, np.asarray(gamma, np.float64), None, center, eps)
    g, u = (h @ Rg, h @ Ru)
    Jd = norm_jacobian(x, np.asarray(gamma, np.float64), center, eps) @ dd
    c = (silu_prime(g) * (Jd @ Rg) * u + silu(g) * (Jd @ Ru)) * (W @ dd)
    return c if per_neuron else float(c.sum())

def _fold_through_norm(D, gamma, center):
    """The σ-fixed IMAGE of residual directions through a pre-norm, unit per row: unit(γ ⊙ P_c d), P_c the centring
    exactly when the norm centres. The norm computes γ ⊙ (P_c x)/σ (+ β): it CENTRES FIRST and applies the GAIN SECOND,
    so γ ⊙ P_c d is what its reading rows receive from d (the norm's own output on d, less β, up to the positive 1/σ).
    The other order, P_c(γ ⊙ ·), belongs to a READ ROW (`neuron_controller`'s gc, `preact_account`'s Gc), by the
    identity P_c(γ ⊙ r) · d == (γ ⊙ P_c d) · r. Applied to the DIRECTION it reads (γ ⊙ d)ᵀ P_c W in place of
    (γ ⊙ P_c d)ᵀ W: the two differ wherever a centring norm's γ is not constant (P3G, 2026-11-22: the four direction-side
    readers below folded that way until then; --exposure-check (12) plants the case). Exact under RMSNorm and wherever
    γ is constant; bit-identical to the old fold where γ ≡ 1. D [N, d] -> [N, d]."""
    g = np.asarray(gamma, np.float64)
    Dc = D - D.mean(1, keepdims=True) if center else D
    G = g * Dc
    return G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-300)

def _norm_image_proj(gamma, center):
    """The space H a pre-norm's output (less β) spans, H = {γ ⊙ P_c v}, as (project, dim): `project(W, axis)` maps W
    orthogonally onto H along `axis` (the residual axis, default 0); `dim` = dim H. `_fold_through_norm`'s unit vectors
    lie in H, so a g̃ uniform on H's unit sphere reads E‖Wᵀg̃‖² = ‖project(W)‖_F² / dim EXACTLY (the exposure readers'
    null; the mean over any orthonormal basis of H is exactly 1). RMSNorm with no zero gain: H = R^d, dim d, W as it is.
    LayerNorm with no zero gain: H = (1/γ)^⊥ (Σ_i (γ_i v_i)/γ_i = Σ_i v_i = 0 on 1^⊥), dim d − 1, and EXACTLY the
    centred W − mean(W) when γ is constant (1/γ ∥ 1: the pre-P3G denominator, computed the same way). With a zero gain
    (either norm) H is the support of γ: the restriction of 1^⊥ to a proper support is onto."""
    g = np.asarray(gamma, np.float64)
    n = g.shape[0]
    nz = g != 0.0
    if not nz.all():
        m = nz.astype(np.float64)

        def project(W, axis=0):
            shape = [1] * np.ndim(W)
            shape[axis] = n
            return W * m.reshape(shape)
        return (project, int(nz.sum()))
    if not center:
        return (lambda W, axis=0: W, n)
    if np.all(g == g[0]):
        return (lambda W, axis=0: W - W.mean(axis, keepdims=True), n - 1)
    u = 1.0 / g
    u = u / np.linalg.norm(u)

    def project(W, axis=0):
        Wm = np.moveaxis(np.asarray(W, np.float64), axis, 0)
        return np.moveaxis(Wm - np.multiply.outer(u, np.tensordot(u, Wm, axes=(0, 0))), 0, axis)
    return (project, n - 1)

def direction_exposure(model, dd, backend=None, layers=None, mlp=True):
    """WHO READS a direction — the read-side dual of the fan. A pure WEIGHT read (no forward). For every attention
    head, the EXPOSURE of unit direction `dd` into the head's Q / K / V read subspaces, `dd` folded through the
    pre-attention norm in the norm's own order (g̃ = unit(γ ⊙ P_c dd), P_c the centring iff LayerNorm:
    `_fold_through_norm`, what the head's rows receive from a raw-residual direction):

        exposure = ‖W_sliceᵀ · g̃‖ · √d_eff / ‖Π_H W_slice‖_F        (isotropic null: E[exposure²] = 1, g̃ uniform on H)

    H the space the norm's output spans and d_eff = dim H (`_norm_image_proj`: (1/γ)^⊥ and d − 1 under LayerNorm, the
    centred W exactly when γ is constant; R^d and d under RMSNorm). ≫1 = the head's read subspace is preferentially
    aligned with dd (the head READS dd: V = consumes its content, Q/K = routes on it); RoPE is orthogonal within the
    head, so K/Q exposure norms are rotation-invariant. With `mlp=True`, also every MLP layer's cosine of dd with each
    neuron's FOLDED READ AXIS (the 003 tier-partner / who-sees-the-feature read; null std 1/√d_eff):

        mlp_cos[j] = unit(P_c dd) · unit(P_c(γ ⊙ r_j))        (r_j the in-proj column; P_c iff the pre-MLP norm centres)

    THE GAIN ENTERS ONCE, ON THE READ SIDE (P3G, 2026-11-22). Neuron j reads dd as r_jᵀ(γ ⊙ P_c dd) = dd · P_c(γ ⊙ r_j).
    The cosine puts γ in the read axis, `neuron_controller`'s ĝ_j (its gc; `preact_account`'s Gc and
    `recovered.coupling_spectrum`'s r_j are the same vector), and leaves the direction raw, because (i) that axis is the
    neuron's read axis at the raw-residual grain, and (ii) the stated null std 1/√d_eff holds exactly only on this
    side: for dd isotropic in the residual (in 1^⊥ under LayerNorm) against a fixed unit axis, E[cos²] = 1/d_eff, which
    `harness.regulation`'s reader count leans on; folded on the direction side, the angle would be taken in the norm's
    output space, where γ makes the image anisotropic. Until P3G the direction was folded too, so the cosine carried γ²
    (cos(P_c(γ ⊙ dd), P_c(γ ⊙ r_j))); a constant γ cancels in every cosine, so γ ≡ c nets read as before, and the Q/K/V
    exposures under RMSNorm are unchanged bit for bit. --exposure-check (11) and (12) plant both defects. BATCHED: `dd`
    may be [d] (scalar exposures) or [N, d] (one row per direction; exposures are [N] arrays, mlp_cos [N, n_inner]) —
    one matmul pass serves a whole population (the 006 survey grain). Returns
    {"heads": {(L,h): (eq, ek, ev)}, "mlp_cos": {L: [n_inner]}, "d_eff": int} (d_eff: the first layer's dim H)."""
    backend = backend or _default_backend()
    dd = np.asarray(dd, np.float64)
    single = dd.ndim == 1
    D = dd.reshape(1, -1) if single else dd
    n_layer = getattr(model.config, 'n_layer', None) or getattr(model.config, 'num_hidden_layers', None)
    layers = list(range(int(n_layer))) if layers is None else list(layers)
    heads, mlp_cos, d_eff = ({}, {}, None)
    for L in layers:
        gamma, center, eps = backend.attn_norm(model, L)
        G = _fold_through_norm(D, gamma, center)
        project, dim_h = _norm_image_proj(gamma, center)
        if d_eff is None:
            d_eff = dim_h
        Wq, Wk, Wv = backend.head_qkv_reads(model, L)
        NH, DH = (Wq.shape[1], Wq.shape[2])
        per_kind = []
        for W in (Wq, Wk, Wv):
            Wc = project(W)
            fro = np.linalg.norm(Wc, axis=(0, 2))
            img = (G @ W.reshape(W.shape[0], NH * DH)).reshape(-1, NH, DH)
            per_kind.append(np.linalg.norm(img, axis=2) * np.sqrt(dim_h) / (fro[None, :] + 1e-300))
        for h in range(NH):
            heads[L, h] = tuple((float(e[0, h]) for e in per_kind)) if single else tuple((e[:, h] for e in per_kind))
        if mlp:
            g2, center2, _eps2 = backend.mlp_norm(model, L)
            R = np.asarray(g2, np.float64)[:, None] * np.asarray(backend.mlp_in_proj(model, L), np.float64)
            if center2:
                R = R - R.mean(0, keepdims=True)
            Dm = D - D.mean(1, keepdims=True) if center2 else D
            Dm = Dm / (np.linalg.norm(Dm, axis=1, keepdims=True) + 1e-300)
            cosm = Dm @ (R / (np.linalg.norm(R, axis=0, keepdims=True) + 1e-300))
            mlp_cos[L] = cosm[0] if single else cosm
    return {'heads': heads, 'mlp_cos': mlp_cos, 'd_eff': d_eff}

def vocab_exposure(model, dd, backend=None):
    """The VOCAB LEAK of a direction — how visible `dd` is at the model's token surfaces, vs the isotropic null.
    A pure WEIGHT read, batched like `direction_exposure` (`dd` [d] or [N, d]):

      out  ‖g̃ @ U^T‖·√d_eff / ‖Π_H U^T‖_F — the direction's exposure at the LOGIT surface (g̃ = dd folded through
           the FINAL norm in its own order, `_fold_through_norm`: centred iff LayerNorm, then γ (P3G); Π_H onto the
           space the norm's output spans, `_norm_image_proj`, the centred U^T when γ is constant; logits are linear in it).
           ≫1 = content on this axis leaks straight into token logits; ≪1 = the axis is logit-shielded.
      in   the same against the INPUT embedding rows (no norm — the embed write enters the residual raw; dd
           centered-unit). ≫1 = token identities carry the axis into the stream.

    E[exposure²] = 1 under the isotropic null for both. For TIED models (`tied` in the return; wte == lm_head) the
    two differ only by the final-γ fold; untied models can dissociate input-content from output-content — the 007
    tied-embeddings read. Returns {"out": e|[N], "in": e|[N], "d_eff": int, "tied": bool}."""
    backend = backend or _default_backend()
    dd = np.asarray(dd, np.float64)
    single = dd.ndim == 1
    D = dd.reshape(1, -1) if single else dd
    gamma, _beta, center, _eps = backend.final_norm(model)
    d_eff = D.shape[1] - 1 if center else D.shape[1]

    def _exp(G, W, Wc=None, dim=None):
        if Wc is None:
            Wc = W - W.mean(1, keepdims=True) if center else W
        dim = d_eff if dim is None else dim
        return np.linalg.norm(G @ W.T, axis=1) * np.sqrt(dim) / (np.linalg.norm(Wc) + 1e-300)
    G = _fold_through_norm(D, gamma, center)
    project, dim_out = _norm_image_proj(gamma, center)
    U_ = np.asarray(backend.unembed(model), np.float64)
    out = _exp(G, U_, project(U_, axis=1), dim_out)
    Gi = D - D.mean(1, keepdims=True) if center else D
    Gi = Gi / (np.linalg.norm(Gi, axis=1, keepdims=True) + 1e-300)
    inn = _exp(Gi, np.asarray(backend.embed_matrix(model), np.float64))
    tied = bool(getattr(model.config, 'tie_word_embeddings', False))
    return {'out': float(out[0]) if single else out, 'in': float(inn[0]) if single else inn, 'd_eff': d_eff, 'tied': tied}

def head_ov_image(model, dd, backend=None, layers=None):
    """The per-head OV IMAGE of a direction — WHAT a head writes when it attends content on `dd` (the WRITE-side
    dual of `direction_exposure`'s V-read: exposure says the head SEES the axis; this says what it EMITS). A pure
    WEIGHT read: fold `dd` through the pre-attention norm exactly as `direction_exposure` does (`_fold_through_norm`:
    unit(γ ⊙ P_c dd), centred iff LayerNorm and THEN the gain, the norm's own order — P3G), project into head h's V
    subspace, map through its output rows:

        image_h = (Wv_hᵀ · g̃) @ O_h            (O_h = backend.head_out_proj — the recon per-head write split)

    Per head: `gain` = ‖image_h‖ (the OV throughput on this axis, in raw-residual units per unit normed content)
    and `cos` = image_h · unit(center_iff_LN(dd)) / gain — the axis-return: +1 the head COPIES the axis forward, −1 it
    INVERTS it, ≈0 it ROTATES the content elsewhere. The reference is centered exactly when the layer's attention
    norm centers (Plan 3, I3's class at its sixth site): under RMSNorm the all-ones direction is visible, so a head
    copying 1_d reads +1, where the centered reference would read 0. BATCHED like the exposure readers (`dd` [d] or
    [N, d]); the full [d]-image per head is returned only on the single-direction path (`"image"`). GRAIN: the
    linear (derivative) map — the operating point's 1/σ and pattern weights are the recon's; this is the weights-only
    shape. Returns {"heads": {(L,h): {"gain": g|[N], "cos": c|[N], "image": [d] (single only)}}, "d_eff": int}."""
    backend = backend or _default_backend()
    dd = np.asarray(dd, np.float64)
    single = dd.ndim == 1
    D = dd.reshape(1, -1) if single else dd
    refs = {}

    def _ref(center):
        if center not in refs:
            Dr = D - D.mean(1, keepdims=True) if center else D
            refs[center] = Dr / (np.linalg.norm(Dr, axis=1, keepdims=True) + 1e-300)
        return refs[center]
    n_layer = getattr(model.config, 'n_layer', None) or getattr(model.config, 'num_hidden_layers', None)
    layers = list(range(int(n_layer))) if layers is None else list(layers)
    heads, d_eff = ({}, None)
    for L in layers:
        gamma, center, eps = backend.attn_norm(model, L)
        G = _fold_through_norm(D, gamma, center)
        if d_eff is None:
            d_eff = G.shape[1] - 1 if center else G.shape[1]
        _Wq, _Wk, Wv = backend.head_qkv_reads(model, L)
        O = np.asarray(backend.head_out_proj(model, L), np.float64)
        NH = Wv.shape[1]
        v = np.einsum('nd,dhk->nhk', G, np.asarray(Wv, np.float64))
        img = np.einsum('nhk,hkd->nhd', v, O)
        gain = np.linalg.norm(img, axis=2)
        cosr = np.einsum('nhd,nd->nh', img, _ref(bool(center))) / (gain + 1e-300)
        for h in range(NH):
            entry = {'gain': float(gain[0, h]) if single else gain[:, h], 'cos': float(cosr[0, h]) if single else cosr[:, h]}
            if single:
                entry['image'] = img[0, h]
            heads[L, h] = entry
    return {'heads': heads, 'd_eff': d_eff}

def _sv_coverage(sv, eps):
    """Pick the smallest rank b whose top-b singular values cover ≥ 1−eps of the spectral (L1-singular-value)
    mass; return (b, covered_share, residual_share). Matches `characterize.locate._coverage`'s mass convention on
    an already-descending spectrum (SVD order) — the head_ov_image→subspace lift of the residual→0 discipline: the
    off-chart tail is the EXACT reported residual, never silently dropped. A zero spectrum → b=0, fully covered
    (nothing to cover)."""
    sv = np.asarray(sv, np.float64)
    total = float(sv.sum())
    if total <= 1e-300:
        return (0, 1.0, 0.0)
    cum, b = (0.0, len(sv))
    for i, s in enumerate(sv):
        cum += float(s)
        if cum / total >= 1.0 - eps:
            b = i + 1
            break
    return (b, float(cum / total), float(max(0.0, 1.0 - cum / total)))

def head_ov_subspace(model, dd, backend=None, layers=None, eps=1e-06):
    """The per-head OV IMAGE SUBSPACE — the b-DIMENSIONAL CHART a head can WRITE, DERIVED from the weights (SVD,
    not fit). The b-D generalization of `head_ov_image`'s single dominant `jmax` direction: fold the probe set `dd`
    through the pre-attention norm EXACTLY as `head_ov_image` does (`_fold_through_norm`: centre iff LayerNorm, then γ,
    unit — the norm's own order, P3G), map each
    probe through head h's OV (image = (Wv_hᵀ·g̃) @ O_h), STACK the images into IMG_h [N, d], and take its thin SVD
    IMG_h = U Σ Vᵀ. The chart is the top-b RIGHT singular directions Vᵀ[:b] — an SVD-ORDERED orthonormal basis for
    the coordinated subspace the head writes (a pure WEIGHT object: the row space of the head's OV map on the
    folded-normed content — NO dictionary, NO reconstruction fit), Σ the singular spectrum, and the off-chart
    RESIDUAL the EXACT tail spectral mass. b = the smallest rank covering ≥ 1−eps of the L1-singular-value mass
    (`_sv_coverage`, so ranking + truncating carries the residual→0 warranty). TWO EXACT RESOLUTIONS: PRESENCE of a
    residual x on the chart = ‖basis @ x‖ (basis orthonormal); GEOMETRY = the SVD-ordered intrinsic coordinates
    `coords` = U[:,:b]·Σ[:b] (the probes' chart coords — `coords @ basis` is the EXACT rank-b reconstruction of the
    on-chart image, residual → 0 ON the chart). GAUGE: the subspace + the SVD-ordered basis, O(b)-rotation-invariant
    (a degenerate spectrum leaves the basis defined only up to O(b); the SUBSPACE and Σ are canonical). WEIGHTS-ONLY:
    the chart the head CAN write over its own vocabulary; any data-realized traversal stays deferred. Backend-
    parametric (same fold path as `head_ov_image`). Returns {"heads": {(L,h): {basis [b,d], sv [rank], b,
    coords [N,b], off_chart_resid, sv_mass, image [N,d]}}, "d_eff": int}."""
    backend = backend or _default_backend()
    dd = np.asarray(dd, np.float64)
    D = dd.reshape(1, -1) if dd.ndim == 1 else dd
    n_layer = getattr(model.config, 'n_layer', None) or getattr(model.config, 'num_hidden_layers', None)
    layers = list(range(int(n_layer))) if layers is None else list(layers)
    heads, d_eff = ({}, None)
    for L in layers:
        gamma, center, _e = backend.attn_norm(model, L)
        G = _fold_through_norm(D, gamma, center)
        if d_eff is None:
            d_eff = G.shape[1] - 1 if center else G.shape[1]
        _Wq, _Wk, Wv = backend.head_qkv_reads(model, L)
        O = np.asarray(backend.head_out_proj(model, L), np.float64)
        NH = Wv.shape[1]
        v = np.einsum('nd,dhk->nhk', G, np.asarray(Wv, np.float64))
        img = np.einsum('nhk,hkd->nhd', v, O)
        for h in range(NH):
            IMG = img[:, h, :]
            U, S, Vt = np.linalg.svd(IMG, full_matrices=False)
            b, _cov, resid = _sv_coverage(S, eps)
            heads[L, h] = {'basis': Vt[:b], 'sv': S, 'b': int(b), 'coords': U[:, :b] * S[:b], 'off_chart_resid': float(resid), 'sv_mass': float(S.sum()), 'image': IMG}
    return {'heads': heads, 'd_eff': d_eff}

def neuron_write_subspace(model, layer, neurons=None, backend=None, eps=1e-06):
    """The MLP neuron-group WRITE SUBSPACE — the b-D chart a group of MLP neurons SPANS with their write rows,
    DERIVED from the weights (SVD of the write matrix, not fit). Stack the write rows W[group] [g, d]
    (`backend.mlp_neuron_writes` — the c_proj rows) and take the thin SVD W = U Σ Vᵀ: the chart is Vᵀ[:b] (an
    SVD-ORDERED orthonormal basis for the coordinated subspace the group can write), Σ the spectrum, and the
    off-chart RESIDUAL the EXACT tail spectral mass; b covers ≥ 1−eps of the L1-singular-value mass (`_sv_coverage`,
    the residual→0 warranty). TWO EXACT RESOLUTIONS: PRESENCE of a residual x on the chart = ‖basis @ x‖; GEOMETRY =
    `coords` = U[:,:b]·Σ[:b] (each neuron's intrinsic write coordinates — `coords @ basis` is the EXACT rank-b
    reconstruction of the write rows, residual → 0 ON the chart). O(b)-rotation-invariant (subspace + spectrum
    canonical). WEIGHTS-ONLY: the chart the group CAN write; which directions a corpus actually excites is deferred.
    Backend-parametric. `neurons` selects the group (default: the whole inner layer). Returns {layer, neurons,
    basis [b,d], sv [rank], b, coords [g,b], off_chart_resid, sv_mass, writes [g,d]}."""
    backend = backend or _default_backend()
    W = np.asarray(backend.mlp_neuron_writes(model, layer)[0], np.float64)
    idx = list(range(W.shape[0])) if neurons is None else [int(j) for j in neurons]
    Wg = W[idx]
    U, S, Vt = np.linalg.svd(Wg, full_matrices=False)
    b, _cov, resid = _sv_coverage(S, eps)
    return {'layer': int(layer), 'neurons': idx, 'basis': Vt[:b], 'sv': S, 'b': int(b), 'coords': U[:, :b] * S[:b], 'off_chart_resid': float(resid), 'sv_mass': float(S.sum()), 'writes': Wg}

def reader_relative_chart(model, read_axis, backend=None, upstream=None, thresh=0.1, eps=1e-06):
    """The READER-RELATIVE SUPERPOSED CHART — the b-D chart a downstream reader integrates ACROSS upstream
    write-sources in SUPERPOSITION (E3-T2). `head_ov_subspace`/`neuron_write_subspace` (E3-T1) resolve EACH
    component to a chart from its OWN read/write map; they MISS a factor that lives ACROSS components — two heads
    whose OV writes jointly span a 2-plane a single downstream neuron reads as ONE axis are TWO separate rank-1
    charts to E3-T1, not the 2-plane. This closes that grain by a READER-RELATIVE grouping: given `read_axis` r [d]
    (a downstream reader's read direction — a neuron's folded read axis `neuron_controller`'s `ghat`, or a logit
    direction from `unembed`), it GROUPS the upstream write-sources r reads and SVDs the group into the superposed
    chart. The grouping criterion is DISSOLVED into an exact read (no fit, no dictionary) — every step a weights-only
    read (no forward):

      1. SOURCES: per-head DOMINANT OV write vector w_c = σ₁·v₁ (the direction a head emits — the top singular pair
         of its vocab OV image, `head_ov_subspace`) + per-neuron write row (`mlp_neuron_writes`), at `upstream`
         layers (default: every layer). Zero-write sources are dropped (an undefined emit direction).
      2. COUPLING: α_c = |unit(w_c) · unit(r)| — how strongly the reader reads source c's write (scale-clean).
      3. GROUP: the sources with α_c ≥ thresh·max_c α_c — the group the reader integrates. The chart = the thin SVD
         of the STACKED included write vectors {w_c}: the top-b right singular directions `basis` (b via
         `_sv_coverage` at `eps` — the residual→0 warranty), `sv` the spectrum, `coords` = U[:,:b]·Σ[:b] the
         included sources' intrinsic coordinates (`coords @ basis` == the stacked writes ON-chart), `off_chart_resid`
         the EXACT SVD tail mass. The EXCLUDED sources' read-projected magnitude is REPORTED (`excluded_mass`),
         never silently dropped.

    O(b)-ROTATION-INVARIANT: the plane, Σ, and residual are canonical; re-parameterizing the plane's orthonormal
    basis (with the reader tracking the plane) rotates only the intrinsic coords — that is the gauge (`_sv_coverage`
    ranks the plane, the projector `basis.T @ basis` is basis-choice-free). WEIGHTS-ONLY: the superposed chart the
    reader CAN integrate over the net's own vocabulary; any data-realized traversal stays deferred. Backend-
    parametric (reuses `head_ov_subspace`'s fold path + `mlp_neuron_writes`). Returns {basis [b,d], sv [rank],
    coords [g,b], b, off_chart_resid, included [source keys, coords-aligned], coupling {source → α}, excluded
    [keys], excluded_mass}."""
    backend = backend or _default_backend()
    r = np.asarray(read_axis, np.float64)
    rn = float(np.linalg.norm(r))
    if rn <= 1e-300:
        raise ValueError('reader_relative_chart: read_axis is the zero vector (no read direction)')
    runit = r / rn
    n_layer = getattr(model.config, 'n_layer', None) or getattr(model.config, 'num_hidden_layers', None)
    layers = list(range(int(n_layer))) if upstream is None else [int(L) for L in upstream]
    E = np.asarray(backend.embed_matrix(model), np.float64)
    d = E.shape[1]
    sources = []
    ov = head_ov_subspace(model, E, backend=backend, layers=layers, eps=eps)
    for (L, h), hd in ov['heads'].items():
        sv = np.atleast_1d(np.asarray(hd['sv'], np.float64))
        basis_h = np.asarray(hd['basis'], np.float64)
        if basis_h.shape[0] == 0 or sv[0] <= 1e-300:
            continue
        sources.append((('head', int(L), int(h)), sv[0] * basis_h[0]))
    for L in layers:
        W = np.asarray(backend.mlp_neuron_writes(model, L)[0], np.float64)
        for j in range(W.shape[0]):
            if np.linalg.norm(W[j]) <= 1e-300:
                continue
            sources.append((('neuron', int(L), int(j)), W[j]))
    coupling = {key: abs(float(w / np.linalg.norm(w) @ runit)) for key, w in sources}
    amax = max(coupling.values()) if coupling else 0.0
    keep = [(key, w) for key, w in sources if amax > 1e-300 and coupling[key] >= thresh * amax]
    kept = {key for key, _ in keep}
    excluded = [key for key, _ in sources if key not in kept]
    excluded_mass = float(sum((abs(float(w @ runit)) for key, w in sources if key not in kept)))
    if not keep:
        return {'basis': np.zeros((0, d)), 'sv': np.zeros(0), 'coords': np.zeros((0, 0)), 'b': 0, 'off_chart_resid': 0.0, 'included': [], 'coupling': coupling, 'excluded': excluded, 'excluded_mass': excluded_mass}
    included = [key for key, _ in keep]
    W_inc = np.stack([w for _, w in keep])
    Uu, S, Vt = np.linalg.svd(W_inc, full_matrices=False)
    b, _cov, resid = _sv_coverage(S, eps)
    return {'basis': Vt[:b], 'sv': S, 'coords': Uu[:, :b] * S[:b], 'b': int(b), 'off_chart_resid': float(resid), 'included': included, 'coupling': coupling, 'excluded': excluded, 'excluded_mass': excluded_mass}

def vocab_return(model, dd, x, T=1.0, backend=None):
    """The SOFTMAX-RETURN Jacobian of a direction through the token bottleneck — the generation-loop link no
    within-context read can see. At an emitting position with final-layer residual `x` [d] (pre-final-norm; a row of
    recon's resid_final), the return map is

        x → norm(x) → logits = U·norm(x) → p = softmax(logits/T) → ē = Eᵀp    (the expected next-token embedding)

    and this reader is d(ē·d̂)/d(x·d̂), closed form at the operating point — per unit content on d̂ at the logit
    surface NOW, how much re-enters the NEXT position's initial residual on the same axis:

        J_ret(d̂) = (E d̂)ᵀ (diag(p) − p pᵀ) (U · J_norm(x) · d̂) / T

    BATCHED (`dd` [d] or [N, d]; two [V,·] matmuls serve a population). Exact against a finite difference of the
    same elementary map (the --loop-check tie). E is `backend.embed_matrix` — untied models dissociate the out-leak
    from the in-return natively (the 007 grain). GRAIN: the T-smoothed decoding loop; greedy is the T→0 limit where
    the map is a.e. flat with argmax-flip discontinuities — the finite greedy trajectory is the paired rollout
    (the 011/012 protocol), this is its differentiable account. Returns {"j_return": g|[N], "p": [V]}."""
    backend = backend or _default_backend()
    from .backends import norm_jacobian, norm_forward
    dd = np.asarray(dd, np.float64)
    single = dd.ndim == 1
    D = dd.reshape(1, -1) if single else dd
    x = np.asarray(x, np.float64)
    gamma, beta, center, eps = backend.final_norm(model)
    U = np.asarray(backend.unembed(model), np.float64)
    E = np.asarray(backend.embed_matrix(model), np.float64)
    z = U @ norm_forward(x, np.asarray(gamma, np.float64), None if beta is None else np.asarray(beta, np.float64), center, eps)
    z = (z - z.max()) / T
    p = np.exp(z)
    p /= p.sum()
    q = U @ (norm_jacobian(x, np.asarray(gamma, np.float64), center, eps) @ D.T)
    ed = E @ D.T
    j = ((ed * (p[:, None] * q)).sum(0) - (ed * p[:, None]).sum(0) * (p @ q)) / T
    return {'j_return': float(j[0]) if single else j, 'p': p}

def injection_response(model, ids, dd, pos, eps=0.0001, backend=None, internals=None, read_dd=None):
    """The exact stack response to content INJECTED on unit axis d̂ at position `pos`'s INITIAL residual —
    d(x_final[q]·d̂)/d(x_init[pos]·d̂) for every position q, by a centered difference of two from-weights
    block-chain forwards (`backend.block_forward` composed from recon's own embedding state; chain == recon is
    gated by --suffix-check). No hook: the perturbed forward is a full re-derivation, like `recon(remove=)`.

      response[pos]   = the same-position SURVIVAL gain S(d̂) — every pathway included (attention at its own
                        position, every MLP, the LN-shadow): the finite-difference generalization of composing
                        `mlp_layer_gain` per layer, and arch-general (no activation-derivative grain).
      response[q>pos] = the WITHIN-CONTEXT memory kernel — the attention path to later positions, i.e. the channel
                        teacher-forcing KEEPS (the sampled-token channel is `vocab_return`'s).
      response[q<pos] = 0 exactly (causality — a free integrity check).

    `read_dd` (default: dd) reads the response on a DIFFERENT axis than the injection —
    d(x_final[q]·read_dd)/d(x_init[pos]·d̂), the CROSS-response (inject pole i, read pole j): the off-diagonal
    of the stack's response Jacobian, the subspace TRANSFER-MATRIX entry (read_dd=dd is the diagonal — bit-
    identical to the default path, gated). FIRST-ORDER at the centered-difference grain (O(eps²)); the finite
    response to a real removal is the paired recon(remove=) account (the A20 note). Returns the [T] response
    vector."""
    backend = backend or _default_backend()
    dd = np.asarray(dd, np.float64)
    rd = dd if read_dd is None else np.asarray(read_dd, np.float64)
    if internals is None:
        internals = backend.recon(model, ids)[3]
    x0 = np.asarray(internals[0]['resid_in'], np.float64)
    L = max(internals.keys()) + 1

    def _chain(sgn):
        x = x0.copy()
        x[pos] = x[pos] + sgn * eps * dd
        for j in range(L):
            x = backend.block_forward(model, j, x)
        return x @ rd
    return (_chain(+1.0) - _chain(-1.0)) / (2.0 * eps)

def decision_redundancy(model, ids, read_pos, target_id, foil_id=None, grain='neuron', cover=0.99, max_carriers=40, causal=True, backend=None):
    """Count-vs-redundancy for a readout, BACKEND-AGNOSTIC (the e82/e84 read on ANY architecture). ADDITIVE:
    `carrier_concentration` over the per-carrier contributions (the component fan, or the per-neuron contributions
    across all MLPs). CAUSAL: `causal_redundancy_depth` over the significant carriers via `backend.recon(remove=)`
    (route-b removal; needs the backend to support removal — gpt2/llama do; neox recon is read-only for now).
    grain in {"component", "neuron"}. Returns {grain, base_margin, concentration, causal}."""
    from .atoms import carrier_concentration, causal_redundancy_depth
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    d = U[target_id] - U[foil_id] if foil_id is not None else U[target_id] - U.mean(0)
    lg = np.asarray(logits, np.float64)[read_pos]
    base = float(lg[target_id] - (lg[foil_id] if foil_id is not None else lg.mean()))
    con = {}
    if grain == 'component':
        for k, w in writes.items():
            con[k] = fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center)
    else:
        for L in sorted(internals.keys()):
            act = np.asarray(internals[L]['act'], np.float64)[read_pos]
            rows, _bias = backend.mlp_neuron_writes(model, L)
            rows = np.asarray(rows, np.float64)
            rc = rows - rows.mean(1, keepdims=True) if center else rows
            c = act * (rc * (gamma / sigma) @ d)
            for j in np.nonzero(np.abs(c) > 1e-09)[0]:
                con['neuron', L, int(j)] = float(c[j])
    conc = carrier_concentration({k: v for k, v in con.items() if isinstance(k, tuple)})
    caus = None
    carriers = [k for k, v in sorted(con.items(), key=lambda kv: -abs(kv[1])) if abs(v) > 1e-09 and isinstance(k, tuple)]
    if causal and base > 0 and carriers:
        tot = sum((abs(con[k]) for k in carriers)) + 1e-12
        cum = 0.0
        sig = []
        for k in carriers:
            sig.append(k)
            cum += abs(con[k])
            if cum / tot >= cover or len(sig) >= max_carriers:
                break

        def mfn(kill):
            lg2 = np.asarray(backend.recon(model, ids, remove={sig[i] for i in kill})[0], np.float64)[read_pos]
            return float(lg2[target_id] - (lg2[foil_id] if foil_id is not None else lg2.mean()))
        cr = causal_redundancy_depth(mfn, len(sig))
        caus = {'n_significant': len(sig), 'depth': cr['depth'], 'rand_break': cr['rand_break']}
    return {'grain': grain, 'base_margin': round(base, 3), 'concentration': conc, 'causal': caus}

def _readout(U, logits, read_pos, target_id, foil_id):
    """The readout direction d and the behavior's logit_diff. foil_id=None -> target vs the VOCAB MEAN (the single-
    answer convention, e.g. grok modular addition); else target vs the explicit foil."""
    if foil_id is None:
        d = U[target_id] - U.mean(0)
        ld = float(logits[read_pos, target_id] - logits[read_pos].mean())
    else:
        d = U[target_id] - U[foil_id]
        ld = float(logits[read_pos, target_id] - logits[read_pos, foil_id])
    return (d, ld)

def _name(key):
    if isinstance(key, tuple) and key[0] == 'h':
        return f'h{key[1]}.{key[2]}'
    if isinstance(key, tuple) and key[0] == 'neuron':
        return f'neuron{key[1]}.{key[2]}'
    if isinstance(key, tuple):
        return f'{key[0]}{key[1]}'
    return str(key)

def _significant(con, cover=0.99):
    """The components to deep-read, selected NATIVELY from the exact fan: ranked by |contribution|, taken until the
    cumulative |contribution| reaches `cover` of the total (ADAPTIVE, no fixed magnitude cutoff). Excludes scalar
    (non-tuple) keys like ln_f_bias. Returns (sig_set, tail_n, tail_frac); the excluded tail is REPORTED (no silent cap)."""
    items = sorted([(k, v) for k, v in con.items() if isinstance(k, tuple)], key=lambda kv: -abs(kv[1]))
    total = sum((abs(v) for _, v in items)) + 1e-12
    cum = 0.0
    sig = set()
    for k, v in items:
        sig.add(k)
        cum += abs(v)
        if cum / total >= cover:
            break
    tail = [k for k, _ in items if k not in sig]
    return (sig, len(tail), float(sum((abs(con[k]) for k in tail)) / total))

def certify(model, id_list, backend=None):
    """max |backend.recon − the model's own forward| over a set of inputs (the whole forward re-derived from the
    weights, nothing trusted). Returns the worst |Δlogit|; its floor is the model's OWN precision (gpt2/neox fp64-exact
    ~1e-16; HF Llama upcasts an internal op to fp32 even when .double()'d, floor ~1e-8 — not a recon bug)."""
    torch = _wb_import_optional('torch', extra='torch')
    backend = backend or _default_backend()
    err = 0.0
    for ids in id_list:
        with torch.no_grad():
            real = np.asarray(model(torch.tensor([list(ids)])).logits[0].double().numpy(), np.float64)
        rec = np.asarray(backend.recon(model, ids)[0], np.float64)
        err = max(err, float(np.abs(rec - real).max()))
    return err

def redundancy(model, ids, read_pos, target_id, foil_id=None, cover=0.99, max_depth=5, n_random=20, backend=None):
    """Returns {carriers, writer_pr, n_writers, margin, route_a, route_b}. route_a = per-carrier margin-survivability
    (NO removal); route_b = the from-weights removal account (single dispensable/load-bearing, cumulative DEPTH = the
    minimal flipping set, a same-size-control rand_break ~0 = a specific set). route-b needs backend removal (gpt2/llama)."""
    backend = backend or _default_backend()
    logits, resid_final, writes, _ = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    logits = np.asarray(logits, np.float64)
    r = np.asarray(resid_final, np.float64)[read_pos]
    sigma = norm_sigma(r, center, eps)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    carriers = [k for k in sorted(sig, key=lambda k: -con[k]) if con[k] > 0]
    cnames = [_name(k) for k in carriers]
    pr = participation_ratio([con[k] for k in carriers]) if carriers else 0.0
    base_argmax = int(logits[read_pos].argmax())
    lg = logits[read_pos]
    lg2 = lg.copy()
    lg2[target_id] = -1e+30
    runner = int(lg2.argmax())
    margin = float(lg[target_id] - lg[runner])
    d_m = U[target_id] - U[runner]
    con_m = {k: fan_through_norm(np.asarray(writes[k], np.float64)[read_pos], gamma, sigma, d_m, center) for k in carriers}
    route_a = [{'name': _name(k), 'contrib_to_margin': round(con_m[k], 3), 'single_loss_survivable': bool(con_m[k] < margin)} for k in carriers]

    def flips(rm):
        return int(np.asarray(backend.recon(model, ids, remove=set(rm))[0], np.float64)[read_pos].argmax()) != base_argmax
    single = [{'name': _name(k), 'flips': bool(flips({k}))} for k in carriers]
    depth = None
    for j in range(1, min(max_depth, len(carriers)) + 1):
        if flips(carriers[:j]):
            depth = j
            break
    rand_break = None
    rand_exact = None
    if depth is not None and len(carriers) > depth:
        combos = list(itertools.combinations(range(len(carriers)), depth))
        if len(combos) <= 120:
            f = sum((flips([carriers[i] for i in c]) for c in combos))
            rand_break = round(f / len(combos), 3)
            rand_exact = True
        else:
            rng = np.random.RandomState(0)
            f = 0
            for _ in range(n_random):
                f += flips([carriers[i] for i in rng.choice(len(carriers), depth, replace=False)])
            rand_break = round(f / n_random, 3)
            rand_exact = False
    return {'carriers': cnames, 'writer_pr': round(pr, 2), 'n_writers': len(carriers), 'margin': round(margin, 3), 'route_a': route_a, 'route_b': {'base_argmax': base_argmax, 'single_dispensable': [s['name'] for s in single if not s['flips']], 'single_loadbearing': [s['name'] for s in single if s['flips']], 'depth': depth, 'min_set': cnames[:depth] if depth else None, 'rand_break': rand_break, 'rand_exact': rand_exact}}

def mlp_sources(model, ids, read_pos, target_id, foil_id=None, cover=0.99, top_drivers=4, backend=None):
    """Returns [{mlp, n_carriers, drivers:[(name, drive)...]}] for each significant MLP (drive = w_upstream · R_out).
    R_out = Σ_carriers contrib_j · readdir_j where readdir_j = (γ2/σ2)·W_in[:,j] (the selector through the pre-MLP norm)."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    logits = np.asarray(logits, np.float64)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    v_d = np.asarray(gamma, np.float64) / sigma * d
    if center:
        v_d = v_d - v_d.mean()
    out = []
    for _, L in sorted([k for k in sig if k[0] == 'mlp'], key=lambda k: -abs(con[k])):
        mlp_in = np.asarray(internals[L]['mlp_in'], np.float64)[read_pos]
        g2, center2, eps2 = backend.mlp_norm(model, L)
        s2 = norm_sigma(mlp_in, center2, eps2)
        W_in = np.asarray(backend.mlp_in_proj(model, L), np.float64)
        rw = (np.asarray(g2, np.float64) / s2)[:, None] * W_in
        act = np.asarray(internals[L]['act'], np.float64)[read_pos]
        down_rows, _bias = backend.mlp_neuron_writes(model, L)
        R_out, csum, k = carriers_read_dir(act, np.asarray(down_rows, np.float64), rw, v_d, center=center2)
        ups = ['embed'] + [u for u in writes if isinstance(u, tuple) and (u[1] < L or (u[1] == L and u[0] in ('h', 'ab')))]
        drivers = sorted([(_name(u), float(np.asarray(writes[u], np.float64)[read_pos] @ R_out)) for u in ups], key=lambda x: -abs(x[1]))
        out.append({'mlp': f'mlp{L}', 'n_carriers': int(k), 'drivers': [(n, round(v, 3)) for n, v in drivers[:top_drivers]]})
    return out

def per_component_read(model, ids, read_pos, target_id, foil_id=None, cover=0.99, backend=None):
    """Returns (rows, con, logit_diff): rows = the per-significant-component HOW; con = the full fan; logit_diff."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    logits = np.asarray(logits, np.float64)
    gamma = np.asarray(gamma, np.float64)
    r = np.asarray(resid_final, np.float64)[read_pos]
    sigma = norm_sigma(r, center, eps)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {key: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for key, w in writes.items()}
    if beta is not None:
        con['ln_f_bias'] = float(np.asarray(beta, np.float64) @ d)
    sig, _, _ = _significant(con, cover)
    rows = []
    for key, c in sorted(con.items(), key=lambda kv: -abs(kv[1])):
        if key not in sig:
            continue
        if isinstance(key, tuple) and key[0] == 'h':
            i, hh = (key[1], key[2])
            w = np.asarray(writes[key], np.float64)[read_pos]
            shadow = shadow_through_norm(r, w, gamma, center, eps)
            pat_row = np.asarray(internals[i]['pat'][hh], np.float64)[read_pos]
            att = sorted(range(len(pat_row)), key=lambda p: -pat_row[p])[:3]
            rows.append({'kind': 'head', 'layer': i, 'head': hh, 'contrib': round(c, 3), 'ln_shadow': round(shadow, 3), 'attends': [(int(p), round(float(pat_row[p]), 3)) for p in att]})
        elif isinstance(key, tuple) and key[0] == 'mlp':
            i = key[1]
            contribs, gate_r = neuron_decompose(model, ids, read_pos, i, target_id, foil_id, backend=backend)
            pr = participation_ratio(contribs)
            topn = sorted(range(len(contribs)), key=lambda j: -abs(contribs[j]))[:3]
            rows.append({'kind': 'mlp', 'layer': i, 'contrib': round(c, 3), 'pr_neurons': round(pr, 2), 'n_neurons': int(len(contribs)), 'top_neurons': [(int(j), round(float(contribs[j]), 3)) for j in topn], 'internal_gate_r': bool(gate_r < 1e-06), 'mlp_total_dla': round(c, 3)})
    return (rows, con, logit_diff)

def _ld_resid(r, gamma, beta, d, center, eps, sigma=None):
    """The behavior's logit_diff for residual r through the final norm onto d. sigma=None -> σ-EXACT (recompute on r);
    sigma=value -> σ-FIXED (hold it). Norm-aware: LayerNorm centers + adds β; RMSNorm neither."""
    rc = r - r.mean() if center else r
    sig = sigma if sigma is not None else math.sqrt(float((rc * rc).mean()) + eps)
    out = float((rc * gamma / sig * d).sum())
    if beta is not None:
        out += float((beta * d).sum())
    return out

def faithfulness(model, ids, read_pos, target_id, foil_id=None, cover=0.99, backend=None):
    """Returns ({name: {additive, sigma_exact, gap, rel_mag, ln_shadow}}, fixed_match_err). fixed_match_err -> 0 is the
    correctness gate (σ-fixed removal == additive DLA, exact). rel_mag = ‖w‖/‖resid‖ over the σ-inflating component."""
    backend = backend or _default_backend()
    logits, resid_final, writes, _ = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    gamma = np.asarray(gamma, np.float64)
    beta_arr = np.asarray(beta, np.float64) if beta is not None else None
    logits = np.asarray(logits, np.float64)
    R = np.asarray(resid_final, np.float64)[read_pos]
    sigma = norm_sigma(R, center, eps)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    Rc = R - R.mean() if center else R
    Rnorm = float(np.linalg.norm(Rc))
    full_exact = _ld_resid(R, gamma, beta_arr, d, center, eps)
    full_fixed = _ld_resid(R, gamma, beta_arr, d, center, eps, sigma)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    out = {}
    fixed_match_err = 0.0
    for key, c in con.items():
        if key not in sig:
            continue
        w = np.asarray(writes[key], np.float64)[read_pos]
        exact = full_exact - _ld_resid(R - w, gamma, beta_arr, d, center, eps)
        fixed = full_fixed - _ld_resid(R - w, gamma, beta_arr, d, center, eps, sigma)
        fixed_match_err = max(fixed_match_err, abs(fixed - c))
        wc = w - w.mean() if center else w
        out[_name(key)] = {'additive': round(float(c), 3), 'sigma_exact': round(exact, 3), 'gap': round(float(c) - exact, 3), 'rel_mag': round(float(np.linalg.norm(wc)) / (Rnorm + 1e-12), 3), 'ln_shadow': round(shadow_through_norm(R, w, gamma, center, eps), 3)}
    return (out, fixed_match_err)

def composition(model, ids, read_pos, target_id, foil_id=None, cover=0.99, top_routers=4, backend=None):
    """Returns {fallback, heads:[{head, prefers_target, src_positions, routers:[(name, dK, dQ)...]}]} per decisive
    downstream head. dK/dQ = the upstream write's effect on attn(target_pos)−attn(foil_pos) via the key / query path."""
    backend = backend or _default_backend()
    logits, resid_final, writes, internals = backend.recon(model, ids)
    gamma, beta, center, eps = backend.final_norm(model)
    U = backend.unembed(model)
    logits = np.asarray(logits, np.float64)
    gamma = np.asarray(gamma, np.float64)
    sigma = norm_sigma(np.asarray(resid_final, np.float64)[read_pos], center, eps)
    d, logit_diff = _readout(U, logits, read_pos, target_id, foil_id)
    con = {k: fan_through_norm(np.asarray(w, np.float64)[read_pos], gamma, sigma, d, center) for k, w in writes.items()}
    sig, _, _ = _significant(con, cover)
    heads = sorted([k for k in sig if k[0] == 'h' and k[1] > 0], key=lambda k: -abs(con[k]))
    tp = [pos for pos in range(len(ids)) if ids[pos] == target_id]
    fp = [pos for pos in range(len(ids)) if foil_id is not None and ids[pos] == foil_id]
    if not tp and (not fp):
        return {'fallback': True, 'heads': []}
    out = []
    for _, L, hh in heads:
        rb = np.asarray(internals[L]['resid_in'], np.float64)
        pat_row = np.asarray(internals[L]['pat'][hh], np.float64)[read_pos]
        prefers = float((pat_row[tp].sum() if tp else 0.0) - (pat_row[fp].sum() if fp else 0.0))
        base_row = np.asarray(backend.head_qk_pattern(model, L, hh, rb, rb), np.float64)[read_pos]
        routers = []
        for uk in ['embed'] + [k for k in writes if isinstance(k, tuple) and k[1] < L]:
            no_w = rb - np.asarray(writes[uk], np.float64)
            k_only = np.asarray(backend.head_qk_pattern(model, L, hh, rb, no_w), np.float64)[read_pos]
            q_only = np.asarray(backend.head_qk_pattern(model, L, hh, no_w, rb), np.float64)[read_pos]
            kc = base_row - k_only
            qc = base_row - q_only
            dK = float((kc[tp].sum() if tp else 0.0) - (kc[fp].sum() if fp else 0.0))
            dQ = float((qc[tp].sum() if tp else 0.0) - (qc[fp].sum() if fp else 0.0))
            routers.append((_name(uk), dK, dQ))
        routers.sort(key=lambda x: -max(abs(x[1]), abs(x[2])))
        out.append({'head': f'h{L}.{hh}', 'prefers_target': round(prefers, 3), 'src_positions': {'target': tp, 'foil': fp}, 'routers': [(nm, round(dk, 3), round(dq, 3)) for nm, dk, dq in routers[:top_routers]]})
    return {'fallback': False, 'heads': out}

def account(model, ids, read_pos, target_id, foil_id=None, cover=0.99, backend=None):
    """Returns {con, logit_diff, residual, rows, coverage, faith_fixed_match_err, redundancy, composition, mlp_sources,
    deep_read}. Components selected by adaptive coverage; the un-read tail reported in deep_read (no silent cap)."""
    backend = backend or _default_backend()
    rows, con, logit_diff = per_component_read(model, ids, read_pos, target_id, foil_id, cover, backend=backend)
    residual = logit_diff - sum(con.values())
    cov = exact_coverage_decompose(con, logit_diff)
    faith, fixed_err = faithfulness(model, ids, read_pos, target_id, foil_id, cover, backend=backend)
    for rw in rows:
        nm = f"h{rw['layer']}.{rw['head']}" if rw['kind'] == 'head' else f"mlp{rw['layer']}"
        if nm in faith:
            rw['sigma_exact'] = faith[nm]['sigma_exact']
            rw['gap'] = faith[nm]['gap']
            rw['rel_mag'] = faith[nm]['rel_mag']
    red = redundancy(model, ids, read_pos, target_id, foil_id, cover, backend=backend)
    comp = composition(model, ids, read_pos, target_id, foil_id, cover, backend=backend)
    msrc = mlp_sources(model, ids, read_pos, target_id, foil_id, cover, backend=backend)
    sig, tail_n, tail_frac = _significant(con, cover)
    return {'con': con, 'logit_diff': logit_diff, 'residual': residual, 'rows': rows, 'coverage': cov, 'faith_fixed_match_err': fixed_err, 'redundancy': red, 'composition': comp, 'mlp_sources': msrc, 'deep_read': {'cover': cover, 'n_components': len(sig), 'tail_components': tail_n, 'tail_frac': round(tail_frac, 4)}}
