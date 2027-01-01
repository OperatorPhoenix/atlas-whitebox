"""calculus/edits.py — loss-aware compression + edit DESIGN (lifted from showcases/05).

Every edit is a SPECIFIED weight change, so the instrument forecasts its EXACT loss impact BEFORE applying — no
training, no probing:
  - prune  = zeroing a component's write = backend.recon(remove=...) -> the exact post-prune loss (interactions captured).
  - quantize = a round-to-grid ΔW on an MLP output weight -> the exact post-quant loss via the suffix re-forward.
  - DESIGN  = solve a loss-minimal last-MLP edit: minimize Σ|post-edit loss − base| over a PROTECTED set (optionally
    holding a target margin ≥ m*) by cheap exact gradient descent on the closed-form loss/grad (no full forward, no
    backprop). The instrument SOLVES the edit; it does not search the model.
Backend-parametric: consumes the contract (recon / final_norm / unembed / mlp_neuron_writes) + closed_form +
suffix_reforward + norm_forward / norm_jacobian.
"""
import numpy as np
from ..backends import norm_forward, norm_jacobian
from .closed_form import last_layer_calculator
from .suffix_reforward import suffix_loss_forecast, _ce

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def quantize_delta(W, bits):
    """Symmetric per-tensor round-to-grid ΔW = Wq − W for a weight matrix W at `bits` bit-width (pure).

    Its domain (Plan 3, S-E3.1): bits >= 2, since the grid's half-range 2^(bits−1) − 1 is 0 at bits = 1, and a finite W;
    either outside it is REFUSED with a ValueError (a raise, so it holds under python -O). An all-zero W lies on every
    grid, so its ΔW is np.zeros_like(W) (float64) — never the 0/0 NaN of a zero scale. This is an integer-grid change,
    not the stored change of a bf16 checkpoint (that is geometry/stored_word.py's)."""
    if not bits >= 2:
        raise ValueError(f'quantize_delta: bits must be >= 2 (the half-range 2^(bits-1) - 1 is {2 ** (bits - 1) - 1} at bits={bits!r}); refused')
    W = np.asarray(W, np.float64)
    if not np.all(np.isfinite(W)):
        raise ValueError(f'quantize_delta: W holds {int(np.size(W) - np.count_nonzero(np.isfinite(W)))} non-finite entries; refused (a NaN or inf scale has no grid)')
    amax = np.abs(W).max()
    if amax == 0.0:
        return np.zeros_like(W)
    scale = amax / (2 ** (bits - 1) - 1)
    return np.round(W / scale) * scale - W

def base_loss(model, ids, targets, backend=None):
    """The base LM CE (no edit), from recon's logits."""
    backend = backend or _default_backend()
    logits = np.asarray(backend.recon(model, ids)[0], np.float64)
    return _ce(logits, np.asarray(targets))

def prune_loss_forecast(model, ids, components, targets, backend=None):
    """The EXACT loss cost of pruning a SET of components (zeroing their writes) BEFORE pruning, via backend.recon(remove=)
    — the deterministic from-weights re-forward (interactions captured). Returns (delta_loss, base_loss). == the actual
    post-prune model loss (the components' output weights zeroed)."""
    backend = backend or _default_backend()
    base = _ce(np.asarray(backend.recon(model, ids)[0], np.float64), np.asarray(targets))
    pruned = _ce(np.asarray(backend.recon(model, ids, remove=set(components))[0], np.float64), np.asarray(targets))
    return (pruned - base, base)

def quantize_loss_forecast(model, ids, layer, bits, targets, backend=None):
    """The EXACT loss cost of quantizing layer `layer`'s MLP OUTPUT weight to `bits` BEFORE applying, via the suffix
    re-forward (ln_f-only for the last layer). Returns (delta_loss, base_loss). == the actual post-quant model loss."""
    backend = backend or _default_backend()
    W_out = backend.mlp_neuron_writes(model, layer)[0]
    dW = quantize_delta(W_out, bits)
    fc, _nb = suffix_loss_forecast(model, ids, layer, dW, targets, backend=backend)
    base, _ = suffix_loss_forecast(model, ids, layer, np.zeros_like(dW), targets, backend=backend)
    return (fc - base, base)

def _protected_calcs(model, protected, backend):
    """A closed-form calculator + base loss per protected (ids, targets) — the per-text loss/grad the design loop uses."""
    out = []
    for ids, targets in protected:
        calc = last_layer_calculator(model, ids, np.asarray(targets), backend=backend)
        base, _ = calc['loss_and_grad'](np.zeros(calc['dW_shape']))
        out.append((calc, base))
    return out

def protected_disturbance(model, protected, dW, backend=None):
    """Σ |post-edit loss − base| over a PROTECTED set [(ids, targets)] for a last-MLP output-weight change dW, from the
    closed-form read alone (no full forward). == the actual total |Δloss| after applying dW to the last MLP. The F5
    safety metric, forecast exactly."""
    backend = backend or _default_backend()
    tot = 0.0
    for calc, base in _protected_calcs(model, protected, backend):
        loss, _ = calc['loss_and_grad'](dW)
        tot += abs(loss - base)
    return tot

def design_safe_edit(model, protected, margin_spec=None, dW0=None, steps=25, lr=0.3, beta=3.0, backend=None):
    """DESIGN a last-MLP output-weight edit dW that MINIMIZES Σ|post-edit loss − base| over the PROTECTED set
    [(ids, targets)], optionally holding a target margin ≥ m* (margin_spec = (ids, read_pos, target_id, foil_id, m_star)),
    by cheap exact gradient descent on the closed-form loss/grad — no full forward, no backprop. Warm-start from dW0
    (default zero). Returns (dW, forecast_disturbance). The instrument SOLVES the edit."""
    backend = backend or _default_backend()
    calcs = _protected_calcs(model, protected, backend)
    dW_shape = calcs[0][0]['dW_shape']
    dW = np.zeros(dW_shape) if dW0 is None else np.array(dW0, np.float64)
    marg = None
    if margin_spec is not None:
        mids, mrp, mt, mf, m_star = margin_spec
        logits, resid, _w, internals = backend.recon(model, mids)
        gamma, beta_n, center, eps = backend.final_norm(model)
        U = np.asarray(backend.unembed(model), np.float64)
        gamma = np.asarray(gamma, np.float64)
        last = max(internals.keys())
        t_resid = np.asarray(resid, np.float64)[mrp]
        t_act = np.asarray(internals[last]['act'], np.float64)[mrp]
        dmar = U[mt] - U[mf]

        def margin(dW_):
            r = t_resid + t_act @ dW_
            return float(norm_forward(r, gamma, beta_n, center, eps) @ dmar)

        def margin_grad(dW_):
            r = t_resid + t_act @ dW_
            return np.outer(t_act, norm_jacobian(r, gamma, center, eps).T @ dmar)
        marg = (margin, margin_grad, m_star)
    for it in range(steps):
        G = np.zeros(dW_shape)
        for calc, base in calcs:
            loss, g = calc['loss_and_grad'](dW)
            G += 2.0 * (loss - base) * g
        if marg is not None and marg[0](dW) < marg[2]:
            G += -beta * marg[1](dW)
        dW = dW - lr / (1.0 + 0.1 * it) * G
    return (dW, protected_disturbance(model, protected, dW, backend=backend))
