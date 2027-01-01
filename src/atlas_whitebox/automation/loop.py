"""automation/loop.py — the autonomous characterize→install-with-warranty→verify loop (FRONTIER_PLAN §E2).

The engine home for the telos's automation meta-goal: POINT the instrument at a net and it (1) LOCATES the loci worth
editing, (2) INSTALLS an edit WITH A WARRANTY — derive a functional edit in per-neuron write-GAIN (calibration) space,
FORECAST its loss change via the 2nd-order Taylor BEFORE touching a weight, apply, `pred == actual` — and (3) VERIFIES
(the forecast lands + the gauge re-settlement is function-preserving). [101] demonstrated this closes autonomously at
the tiny grain; this lifts it from a one-off script into a reusable, gated capability (the toolbox discipline), so
E2-at-scale is a thin caller.

No new READ: the loop COMPOSES the existing exact readers — `characterize.locate` (the weights-only locus-finder picks
the target, autonomous), `calculus.curvature` (`gain_loss`/`param_curvature`/`curvature_spectrum`/`forecast_edit` — the
install-with-warranty half). The CAPABILITY is the AUTONOMY: locate picks the target, then install+verify runs on it,
self-certifying. The warranty (`forecast == actual`) is exact to O(δ³); the gauge (`null(H)`) re-settlement is
function-preserving at any magnitude.

WARRANTY vs SAFETY (the honest bound, in-code). `forecast_edit`'s 2nd-order Taylor lands within O(δ³) for ANY net (it
is a Taylor expansion, not a discriminator of "good" targets). What the loop DISCRIMINATES is the net's REDUNDANCY: the
`gauge_dim` (= dim null(H)) is the re-settlement freedom install-with-warranty can exploit — large on a redundant crowd,
ZERO on an all-independent net. The a-priori error BOUND on the O(δ³) truncation (turning "the forecast lands" into
"guaranteed-within-ε") is FRONTIER_PLAN Stage 3, still open — this loop reports the residual, it does not yet bound it.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from ..characterize.locate import locate
from ..calculus.curvature import gain_loss, param_curvature, curvature_spectrum, forecast_edit
from ..developmental.complexity import mlp_write_params, mlp_write_gain_axis

def pick_target(locate_out, model, backend, write_frac=0.9):
    """AUTONOMOUS target selection from a `locate` run: the MLP layer carrying the most write-mass, and the neurons in
    it whose write-mass covers `write_frac` of that layer's total — the regulation apparatus `locate` found (the
    NEURONS angle, ranked by write-mass), mapped to its write-gain calibration params (the space install acts on;
    the param name + gain axis come from the ONE registry, `developmental._MLP_WRITE_PARAM` — the session-15 neox
    gain-axis fix; this module's former private copy is gone).
    Returns (param_name, [neuron idx sorted], layer)."""
    ranked = locate_out['neurons']['ranked']
    by_layer = {}
    for it in ranked:
        _k, L, j = it['addr']
        by_layer.setdefault(int(L), []).append((int(j), abs(float(it['write_norm']))))
    L = max(by_layer, key=lambda L: sum((w for _, w in by_layer[L])))
    js = sorted(by_layer[L], key=lambda t: -t[1])
    total = sum((w for _, w in js)) + 1e-300
    keep, cum = ([], 0.0)
    for j, w in js:
        keep.append(int(j))
        cum += w
        if cum / total >= write_frac:
            break
    name = mlp_write_params(model, backend, layers=[L])[0][0]
    return (name, sorted(keep), int(L))

def characterize_install_verify(model, backend, objective, alpha=0.03, func_tol=0.002, gauge_tol=1e-09, gauge_mag=3.0, target=None):
    """The autonomous loop as ONE self-certifying pass. `objective` = {inputs, logits_to_loss, read_pos}.

      (1) LOCATE   — pick the target write-gain params (autonomous via `pick_target`, unless `target` is supplied).
      (2) INSTALL-WITH-WARRANTY — read the exact (grad, H) in gain space (`param_curvature`); split
          functional/gauge (`curvature_spectrum`); FORECAST a functional edit (α along the top functional eigenvector)
          via `forecast_edit`; APPLY it; the warranty residual |forecast − actual| → 0 (exact to O(α³)).
      (3) VERIFY   — the gauge (`null(H)`) edits are function-preserving (|ΔL| → 0 at magnitude `gauge_mag`); the loop
          is CLOSED when the warranty lands AND the gauge is free.

    Returns {target, functional_dim, gauge_dim, forecast, actual, warranty_residual, gauge_free, closed, spec, grad, H}.
    `gauge_dim` is the exact re-settlement freedom (the redundancy the warranty exploits) — the loop's discriminator.

    SCALE PATH (the [111] follow-up): `locate` runs ONLY when the target is autonomous (`target=None`) — a supplied
    target skips it entirely (the pre-fix code ran full locate unconditionally, infeasible at 1.5B) — and the
    autonomous call restricts to the NEURONS angle (all `pick_target` consumes; the σ/selffeed censuses are
    vocab-sized recon sweeps, [102]). The gain axis is backend-specific (`mlp_write_gain_axis` — neox writes are
    COLUMNS; the session-15 fix)."""
    if target is None:
        target = pick_target(locate(model, backend, angles=('neurons',)), model, backend)
    name, idx, layer = target
    loss_of_s = gain_loss(model, name, idx, objective['logits_to_loss'], objective['inputs'], read_pos=objective.get('read_pos', -1), axes=mlp_write_gain_axis(backend))
    K = len(idx)
    s0 = np.ones(K)
    grad, H = param_curvature(loss_of_s, s0)
    spec = curvature_spectrum(H, abs_eig=True)

    def L(s):
        return float(loss_of_s(torch.as_tensor(np.asarray(s), dtype=torch.float64)).detach())
    base = L(s0)
    vfunc = np.asarray(spec['evecs'], np.float64)[:, -1]
    delta_f = float(alpha) * vfunc
    forecast = forecast_edit(grad, H, delta_f)
    actual = L(s0 + delta_f) - base
    warranty_residual = abs(forecast - actual)
    gdim = int(spec['gauge_dim'])
    gvecs = np.asarray(spec['evecs'], np.float64)[:, :gdim]
    gauge_free = max((abs(L(s0 + gauge_mag * gvecs[:, k]) - base) for k in range(gdim)), default=0.0)
    closed = bool(warranty_residual < func_tol and gauge_free < gauge_tol)
    return {'target': (name, list(idx), int(layer)), 'functional_dim': int(spec['functional_dim']), 'gauge_dim': gdim, 'forecast': float(forecast), 'actual': float(actual), 'warranty_residual': float(warranty_residual), 'gauge_free': float(gauge_free), 'closed': closed, 'spec': spec, 'grad': grad, 'H': H}
