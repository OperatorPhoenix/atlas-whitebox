"""trajectory.py — the COMPLEXITY CURVE over a genesis run + the EXACT change-point (phase-transition) read.

`complexity.hessian_degeneracy` reads one net's complexity; this traces it across the captured checkpoints
of a genesis training run (the `harness.genesis` trajectory) and reads the change points of that curve. A
capability ONSET (a scheduled feature acquired at a scheduled step) shows up as a JUMP in the effective
rank — the loss curves in a set of newly-engaged write directions that were flat (degenerate) before. The
change-point read is EXACT and parameter-light: the largest successive jump in the curve is the dominant
phase transition; it needs no fit and no smoothing.

  read_model         a fresh EAGER fp64 eval model from a captured state dict (double-backward on HF gpt2
                     needs eager attn — the autograd-Hessian-on-SDPA-CPU caveat; forces
                     `_attn_implementation="eager"` on a config copy).
  complexity_curve   {step: hessian_degeneracy} across sorted checkpoints — the effective_rank /
                     null_dim / spectral_entropy curves, on a FIXED objective (so the curve reads the
                     model's structure, not a moving probe).
  phase_transitions  the exact change-point read: the successive jumps of a chosen curve, the DOMINANT
                     transition (argmax |Δ|), and every boundary whose |Δ| ≥ rel · max|Δ| — deterministic.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import copy
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from .complexity import hessian_degeneracy

def read_model(template, state, dtype=torch.float64, eager=True):
    """A fresh eval model of `template`'s class/config loaded from a captured state dict, EAGER + fp64 —
    the developmental read model. `template` supplies class + config; `state` a captured state dict
    (`harness.genesis` checkpoints). Forces `_attn_implementation="eager"` on a config COPY (the autograd
    loss-Hessian double-backward fails on flash/SDPA CPU — the read17/exp088 caveat), then loads and casts
    to `dtype` (fp64, the read dtype)."""
    cfg = copy.deepcopy(template.config)
    if eager:
        cfg._attn_implementation = 'eager'
    m = type(template)(cfg)
    m.load_state_dict(state)
    if dtype is not None:
        m = m.to(dtype)
    return m.eval()

def complexity_curve(model, checkpoints, objective, backend, dtype=torch.float64, eager=True, null_rel=1e-06, components=None):
    """The complexity read at EVERY checkpoint of a genesis run — the developmental trajectory.

    `model` is the template (class + config); `checkpoints` a {step: state_dict} map (the
    `train_tiny_lm` capture). At each sorted step a fresh eager fp64 model is built (`read_model`) and
    `hessian_degeneracy` is read on the SHARED `objective` (a fixed probe + logits_to_loss + params — so
    the curve reflects the weights, not a drifting probe). Returns
    {"steps":[...], "effective_rank":[...], "null_dim":[...], "spectral_entropy":[...],
     "lambda_max":[...], "functional_dim":[...], "reads":{step: full metric dict}}.
    `components` (opt): a {label: (name, idx)} map — also traces each component's effective_rank (the
    per-component developmental curve) into "components"[label]."""
    steps = sorted((int(s) for s in checkpoints))
    curve = {'steps': steps, 'effective_rank': [], 'null_dim': [], 'spectral_entropy': [], 'lambda_max': [], 'functional_dim': [], 'reads': {}}
    comp_curves = {lab: [] for lab in components or {}}
    for st in steps:
        rm = read_model(model, checkpoints[st], dtype=dtype, eager=eager)
        d = hessian_degeneracy(rm, objective, backend, null_rel=null_rel)
        curve['effective_rank'].append(d['effective_rank'])
        curve['null_dim'].append(d['null_dim'])
        curve['spectral_entropy'].append(d['spectral_entropy'])
        curve['lambda_max'].append(d['lambda_max'])
        curve['functional_dim'].append(d['functional_dim'])
        curve['reads'][st] = d
        if components:
            from .complexity import component_degeneracy
            for lab, comp in components.items():
                comp_curves[lab].append(component_degeneracy(rm, comp, objective, backend, null_rel=null_rel)['effective_rank'])
    if components:
        curve['components'] = comp_curves
    return curve

def phase_transitions(curve, key='effective_rank', rel=0.5):
    """The EXACT change-point read on a complexity `curve` (from `complexity_curve`). Deterministic,
    parameter-light: the successive jumps Δ_i = y[i+1] − y[i] of the chosen `key`, the DOMINANT transition
    (the boundary of maximal |Δ|), and every boundary whose |Δ| ≥ `rel` · max|Δ| flagged as a transition.

    A transition is reported AT the checkpoint the jump lands on (steps[i+1] — the first checkpoint that
    reflects the newly-acquired capability), with the preceding checkpoint (steps[i]) as `from_step` and
    the signed jump `delta`. Returns
    {"key", "diffs":[...], "boundaries":[(from,to)...], "dominant": {...} or None,
     "transitions":[{...} sorted by |delta| desc]}. A flat curve (max|Δ|≈0) → no transitions."""
    steps = list(curve['steps'])
    y = np.asarray(curve[key], np.float64)
    if y.size < 2:
        return {'key': key, 'diffs': [], 'boundaries': [], 'dominant': None, 'transitions': []}
    diffs = np.diff(y)
    ad = np.abs(diffs)
    mx = float(ad.max())
    boundaries = [(steps[i], steps[i + 1]) for i in range(len(steps) - 1)]

    def _rec(i):
        return {'step': steps[i + 1], 'from_step': steps[i], 'index': i, 'delta': float(diffs[i]), 'abs_delta': float(ad[i]), 'direction': 'up' if diffs[i] > 0 else 'down' if diffs[i] < 0 else 'flat'}
    if mx <= 1e-300:
        return {'key': key, 'diffs': diffs.tolist(), 'boundaries': boundaries, 'dominant': None, 'transitions': []}
    dom_i = int(np.argmax(ad))
    trans = [_rec(i) for i in range(len(diffs)) if ad[i] >= rel * mx]
    trans.sort(key=lambda r: r['abs_delta'], reverse=True)
    return {'key': key, 'diffs': diffs.tolist(), 'boundaries': boundaries, 'dominant': _rec(dom_i), 'transitions': trans}
