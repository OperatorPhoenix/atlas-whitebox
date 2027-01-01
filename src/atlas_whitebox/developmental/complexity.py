"""complexity.py — the exact Hessian-spectrum DEGENERACY read (the developmental complexity coordinate).

The complexity of a trained net, read from its weights: the SPECTRUM of the loss Hessian in per-neuron
write-gain (calibration) space — the same calibration coordinate `calculus.curvature` reads for the
functional/gauge split, here summarized into a scalar COMPLEXITY (an effective rank on |λ|). A component
whose write barely moves the loss (an untrained / not-yet-engaged neuron) contributes a ~0 eigenvalue —
DEGENERATE, gauge; a component the loss curves in contributes a large |λ| — FUNCTIONAL. The effective rank
counts the engaged directions, so it RISES as training engages structure. This is the from-weights,
autograd-double-backward, exact read the trajectory reader traces over a genesis run to LOCATE a phase
transition (a capability onset = a jump in effective rank).

It REUSES `calculus.curvature`: `gain_loss` (the scaled_writes edit in gain space, `functional_call` on the
weight-scaled model — no hook), `param_curvature` (the exact autograd (grad, H) at s=1), and
`curvature_spectrum` (the eig / functional-dim / gauge-dim on |λ|, `abs_eig=True` since the loss Hessian in
gain space can be INDEFINITE). The three developmental metrics below are then read off the spectrum.

  effective_rank    (Σ|λ|)² / Σλ²  — the participation-ratio effective rank on |λ| (== the number of
                    directions of comparable curvature; = 1 for a rank-1 Hessian, = K for K equal |λ|).
                    This is the COMPLEXITY coordinate the phase-transition read tracks.
  null_dim          #{ |λ| < null_rel · max|λ| }  — the exact dimension of the DEGENERATE (gauge/null)
                    subspace at a STATED relative threshold (the re-settlement freedom; default 1e-6).
  spectral_entropy  −Σ p ln p, p = |λ|/Σ|λ| — the entropy of the normalized abs-spectrum (ln of
                    `curvature_spectrum`'s eff_rank; a scale-free complexity dual to effective_rank).

HONEST LIMITATION (load-bearing — the singular-model caveat). At a GENUINELY SINGULAR point (a degenerate
critical point of the population loss — the regime Singular Learning Theory / the Local Learning
Coefficient address) the loss is NOT locally quadratic: higher-order terms set the true effective
dimension, and the quadratic Hessian read here UNDER-counts the degeneracy the true (higher-order) LLC
captures — a flat quartic direction reads as a Hessian zero (null) exactly like a genuinely free gauge
direction, so the Hessian cannot distinguish "flat to 2nd order, curved at 4th" from "free." The Hessian
effective rank is therefore an UPPER bound on the rank of the local geometry and a read of the
2nd-order-engaged directions, NOT the LLC. A SAMPLED LLC (SGLD free-energy estimate) is the object that
captures the higher-order degeneracy; here it is at most a FLAGGED EXTERNAL cross-check — printed, never
asserted, never a gate criterion, never the primary read — because it is an estimate (a fit with a
sampler), and the discipline of this instrument is the exact from-weights read. The exact Hessian spectrum
is what we GATE; the sampled LLC is what we footnote.
"""
import numpy as np
from ..calculus.curvature import gain_loss, param_curvature, curvature_spectrum
_MLP_WRITE_PARAM = {'gpt2': ('transformer.h.{l}.mlp.c_proj.weight', 0), 'neox': ('gpt_neox.layers.{l}.mlp.dense_4h_to_h.weight', 1), 'llama': ('model.layers.{l}.mlp.down_proj.weight', 1)}

def _backend_name(backend):
    return getattr(backend, 'name', backend)

def _n_layer(model, name):
    cfg = model.config
    return int(cfg.n_layer) if name == 'gpt2' else int(cfg.num_hidden_layers)

def mlp_write_gain_axis(backend):
    """The GAIN AXIS of the backend's MLP write param — the axis a per-neuron write gain scales (0 = rows:
    gpt2 Conv1D [n_inner, d]; 1 = columns: neox Linear dense_4h_to_h [d, n_inner] AND llama SwiGLU
    down_proj [d, n_inner], neuron j's write is weight[:, j]). Pass this as `gain_loss(..., axes=...)`
    whenever the pairs come from `mlp_write_params` — a wrong axis builds a well-formed Hessian over the
    WRONG coordinate (output dims, not neurons) that conservation cannot catch. Gated: `--diff-check` neox
    cells (7)/(8) + llama cells (11)/(12)."""
    name = _backend_name(backend)
    if name not in _MLP_WRITE_PARAM:
        raise ValueError(f'developmental.mlp_write_gain_axis: no MLP-write param pattern for backend {name!r}')
    return _MLP_WRITE_PARAM[name][1]

def mlp_write_params(model, backend, layers=None, neurons=None):
    """Enumerate the per-neuron write-gain calibration params as (param_name, idx) pairs — ONE pair per MLP
    layer, `idx` the neurons scaled along the backend's GAIN AXIS (default: EVERY neuron in the layer; the
    count is shape[gain_axis], NOT shape[0] — on neox/llama the write param is [d, n_inner]). This is the
    default calibration space of the complexity read (the whole MLP write surface). `layers`/`neurons`
    restrict it (a component). Backend-parametric via `_MLP_WRITE_PARAM`; pair with `mlp_write_gain_axis(backend)`
    when building `gain_loss` (gpt2 + neox + llama gated: `--developmental-check` / `--diff-check` cells
    (7)–(9)/(11)–(13))."""
    name = _backend_name(backend)
    if name not in _MLP_WRITE_PARAM:
        raise ValueError(f'developmental.mlp_write_params: no MLP-write param pattern for backend {name!r}')
    pat, ax = _MLP_WRITE_PARAM[name]
    layers = range(_n_layer(model, name)) if layers is None else layers
    params = dict(model.named_parameters())
    pairs = []
    for l in layers:
        nm = pat.format(l=l)
        n_gain = int(params[nm].shape[ax])
        idx = list(range(n_gain)) if neurons is None else list(neurons)
        pairs.append((nm, idx))
    return pairs

def spectrum_metrics(H, null_rel=1e-06):
    """The developmental metrics from a calibration Hessian `H` [K,K], reusing `curvature_spectrum`
    (`abs_eig=True` — the loss Hessian in gain space is INDEFINITE, so the functional/gauge split is on
    |λ|). Returns effective_rank ((Σ|λ|)²/Σλ²), null_dim (#|λ|<null_rel·max|λ|), spectral_entropy
    (−Σ p ln p, p=|λ|/Σ|λ|) + the passthrough spectrum fields (eig, functional_dim, gauge_dim, eff_rank,
    lambda_max/min). Pure linear algebra on the eigenvalues — exact, no threshold in effective_rank /
    spectral_entropy (null_dim is the only thresholded field; its threshold is STATED as `null_rel`)."""
    spec = curvature_spectrum(np.asarray(H, np.float64), abs_eig=True)
    eig = np.asarray(spec['eig'], np.float64)
    a = np.abs(eig)
    s1 = float(a.sum())
    s2 = float((a * a).sum())
    effective_rank = float(s1 * s1 / s2) if s2 > 0.0 else 0.0
    amax = float(a.max()) if a.size else 0.0
    ref = amax if amax > 1e-300 else 1.0
    null_dim = int((a < null_rel * ref).sum())
    p = a / (s1 + 1e-300)
    spectral_entropy = float(-(p * np.log(p + 1e-300)).sum())
    return {'effective_rank': effective_rank, 'null_dim': null_dim, 'spectral_entropy': spectral_entropy, 'eig': eig, 'lambda_max': spec['lambda_max'], 'lambda_min': spec['lambda_min'], 'functional_dim': spec['functional_dim'], 'gauge_dim': spec['gauge_dim'], 'eff_rank_entropy': spec['eff_rank'], 'null_rel': float(null_rel), 'dim': int(eig.size)}

def _degeneracy(model, params, objective, null_rel, axes=None):
    """The shared core: build `gain_loss` over `params`, read the exact (grad, H) at s=1, summarize.
    `axes` = the gain axis of the pairs (backend-derived; None → axis 0, the pre-`axes` behavior)."""
    loss_of_s = gain_loss(model, params, logits_to_loss=objective['logits_to_loss'], inputs=objective['inputs'], read_pos=objective.get('read_pos', -1), axes=axes)
    K = int(sum((len(idx) for _, idx in params)))
    grad, H = param_curvature(loss_of_s, np.ones(K))
    out = spectrum_metrics(H, null_rel=null_rel)
    out['H'] = H
    out['grad'] = grad
    out['params'] = params
    return out

def hessian_degeneracy(model, objective, backend, null_rel=1e-06):
    """The PRIMARY developmental read — the EXACT loss-Hessian degeneracy in per-neuron write-gain space.

    `objective` = {"inputs": ids [B,T], "logits_to_loss": fn(logits[:,read_pos,:])->scalar,
                   "read_pos": -1 (opt), "params": [(name,idx),...] (opt; default = the whole MLP write
                   surface via `mlp_write_params`)}. `backend` selects the write-param pattern.

    Returns the `spectrum_metrics` dict (effective_rank / null_dim / spectral_entropy + the spectrum
    fields) plus H (the exact calibration Hessian), grad, and the params scanned. EXACT (autograd
    double-backward of the from-weights `functional_call` forward, fp64) — no sampling, no hook, no fit.
    The read is the PRIMARY object; the singular-point LLC caveat is in this module's docstring (the
    quadratic Hessian under-counts a genuinely singular degeneracy — a sampled LLC is a flagged external
    cross-check only)."""
    params = objective.get('params') or mlp_write_params(model, backend)
    return _degeneracy(model, params, objective, null_rel, axes=mlp_write_gain_axis(backend))

def component_degeneracy(model, component, objective, backend, null_rel=1e-06):
    """The per-COMPONENT degeneracy — `hessian_degeneracy` restricted to ONE component's calibration params
    (the per-head/per-neuron rLLC analogue). `component` is a single (param_name, idx) pair (a layer's — or
    a neuron-subset's — write rows). Building `gain_loss` over ONLY those params reads the loss Hessian's
    DIAGONAL BLOCK for that component exactly (the same 2nd derivatives; the cross-block coupling to other
    components is simply not scanned), and summarizes its degeneracy. Returns the `spectrum_metrics` dict
    (+ H/grad/params) for the component."""
    return _degeneracy(model, [component], objective, null_rel, axes=mlp_write_gain_axis(backend))
