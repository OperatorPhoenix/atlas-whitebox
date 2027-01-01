"""diff/weight_delta.py — model diffing by the EXACT weight-delta (the crosscoder counterpart, no fit).

FRONTIER_PLAN §F / field-parity M1. Given two SAME-ARCH nets (base W_b, fine-tuned W_ft), read WHICH LOCI MOVED and by
how much — EXACTLY, by subtracting the weight objects the `characterize/locate` angles already read. ΔW = W_ft − W_b is
a subtraction: no crosscoder, no L1-trained shared dictionary, no fit (the field's model-diffing FITS a crosscoder; the
exact-read version is arithmetic). Each per-locus change-mass is ranked with the SAME `_coverage` convention `locate`
uses, so the "unmoved" tail is the EXACT reported residual — the residual→0 discipline applied to the diff (never a
silent cap). Signed reads (Δk_write; the OV rotation cos) annotate each moved locus.

Two static angles (v1, weights-only, same-arch):
  - NEURONS — the per-neuron MLP write-row delta, ranked by ‖δ_write‖ (conserving to ‖ΔW_mlp‖_F); the raw write-row
    change CATCHES A ROTATION (a neuron whose write turns without changing norm), which Δ(write_norm) alone would miss.
    Signed annotation Δk_write = the change in the neuron's write onto its OWN read axis (the self-gain).
  - HEADS — the per-head OV-map delta OV_h = Wv_h·O_h, ranked by ‖δ_OV‖_F; `rot_cos` reports scale (≈1) vs rotation (<1).

DEFERRED (v2, named): the σ/loops delta (Δσ), the E3 subspace-chart ROTATION between models (a chart can move with NO
1-D screen moving — the diff analogue of the hidden-cycle), the QK-path delta, and cross-arch (permutation-aligned)
diffing. Same-arch only in v1.

THE FUNCTION-WEIGHTED DIFF (`locate_delta_functional`, session 14, CONNECTIONS C35). The raw NEURONS angle ranks by
‖δ_write‖ — WEIGHT-MASS — but [108] measured that raw weight-mass is NOT the function grain (the developmental
event is weight-light; the late overfit drift is weight-heavy but function-light). This reader SPLITS each neuron's
write-row change against the CALIBRATION HESSIAN's functional/gauge geometry (`calculus/curvature` × this drawer):
(1) the GAIN component of δ_write[j] (its projection on the base write axis ŵ_b,j — a scalar per neuron, living in
the K-dim gain space the loss Hessian governs) + the ROTATION residual (the orthogonal remainder — a NEW write
direction the calibration Hessian is BLIND to); (2) the gain K-vector split by the base model's gain-Hessian
functional/gauge projection (`edit_decompose`). So a weight change decomposes THREE ways — FUNCTIONAL-calibration
(the loss cares, ½λδ²-predictable) / GAUGE-calibration (null(H), the re-settlement freedom [C33]) / ROTATION (new
function outside the calibration model). The exact-read answer to why the field's weight-mass diff tools miss the
function grain: they read ‖δ‖, this reads P_func‖δ‖.
"""
import numpy as np
from ..characterize.locate import _n_layers
from ..readers import neuron_controller

class DiffInvalid(ValueError):
    """A TYPED rejection of an ill-posed diff call (FM.447: `epsilon_c` was never range-checked). Raised — never
    silently absorbed into a coverage number — so a bad `eps` cannot masquerade as a reading."""
VOID = 'VOID'
READ = 'READ'

def _check_eps(eps):
    """RANGE-CHECK `epsilon_c` (FM.447/§34.1: unchecked, `eps >= 1` stops on the first item — "everything is in the
    covered head" — and a negative `eps` retains the whole list, both silently). The tail-share convention is only
    defined for a coverage target in (0, 1)."""
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or (not np.isfinite(eps)):
        raise DiffInvalid(f'epsilon_c must be a finite real number, got {eps!r}')
    if not 0.0 < float(eps) < 1.0:
        raise DiffInvalid(f'epsilon_c must lie strictly in (0, 1) — got {float(eps)!r}. eps >= 1 truncates the covered head to the single largest locus; eps <= 0 is unreachable (the covered share never strictly exceeds 1) and silently retains every locus.')
    return float(eps)

def _coverage_typed(items, key, eps, *, void_floor=0.0):
    """THE COVERAGE CERTIFICATE, TYPED — the fix for FM.447/FM.448.

    THE DEFECT (REPAIRED IN PLACE s43 — this fork carried the fix first): `characterize.locate._coverage`
    regularised its denominator, `S_eps = 1e-300 + Σ m_i`. On an ALL-ZERO diff (two IDENTICAL models) that made
    `S_eps = 1e-300`, `covered_share = 0`, `residual_share = 1`, and `k_selected = N` — so the public `moved` list
    contained EVERY LOCUS while every reported delta was exactly zero. The diff reported that everything moved
    precisely when nothing had. (The identical-copy gate arm only checked the two regularised TOTALS against a
    floor; it never checked that `moved` was empty.) The primitive itself is now typed at the source
    (status READ/VOID, exact total, None shares at zero mass); this wrapper keeps the diff-specific contract
    (`moved`, `void_floor`, eps validation) unchanged.

    THE FIX: no epsilon-regularised score. The denominator is the EXACT total. If the total mass is at or below
    `void_floor` (default: exactly zero) the reader returns a TYPED VOID — `status="VOID"`, `moved=[]`,
    `covered_share=None`, `residual_share=None` — which says what was established (nothing moved) instead of
    manufacturing a share out of 1e-300. Above the floor the convention is unchanged (rank by |mass| descending, take
    the smallest head covering >= 1-eps, report the exact residual tail)."""
    eps = _check_eps(eps)
    ranked = sorted(items, key=lambda it: -abs(it[key]))
    total = float(sum((abs(it[key]) for it in ranked)))
    if total <= float(void_floor):
        return {'status': VOID, 'ranked': ranked, 'n_total': len(ranked), 'k_selected': 0, 'covered_share': None, 'residual_share': None, 'total': total, 'moved': [], 'reason': f'all-zero (or below-floor) diff: total change-mass {total:.3e} <= floor {float(void_floor):.3e}. NOTHING moved — the covered/residual shares are UNDEFINED (they are 0/0), not 0 and 1, and `moved` is empty.'}
    cum, k_sel = (0.0, len(ranked))
    for i, it in enumerate(ranked):
        cum += abs(it[key])
        if cum / total >= 1.0 - eps:
            k_sel = i + 1
            break
    return {'status': READ, 'ranked': ranked, 'n_total': len(ranked), 'k_selected': k_sel, 'covered_share': float(cum / total), 'residual_share': float(max(0.0, 1.0 - cum / total)), 'total': total, 'moved': [it['addr'] for it in ranked[:k_sel]], 'reason': ''}

def _angle_neuron_delta(model_b, model_ft, backend, eps, void_floor=0.0):
    """The per-neuron MLP write-row delta. Rank by ‖δ_write[j]‖ (the raw write-row change — rotation included);
    annotate the SIGNED self-gain change Δk_write and Δ(write_norm)."""
    items = []
    for L in range(_n_layers(model_b)):
        Wb = np.asarray(backend.mlp_neuron_writes(model_b, L)[0], np.float64)
        Wf = np.asarray(backend.mlp_neuron_writes(model_ft, L)[0], np.float64)
        dW = Wf - Wb
        for j in range(dW.shape[0]):
            kb = neuron_controller(model_b, L, j, backend=backend)
            kf = neuron_controller(model_ft, L, j, backend=backend)
            items.append({'addr': ('neuron', L, int(j)), 'delta_write': float(np.linalg.norm(dW[j])), 'd_k_write': float(kf['k_write'] - kb['k_write']), 'd_write_norm': float(kf['write_norm'] - kb['write_norm'])})
    return _coverage_typed(items, 'delta_write', eps, void_floor=void_floor)

def _ov_map(model, layer, backend):
    """The per-head OV WEIGHT map OV_h = Wv_h · O_h [NH, d, d] — residual-content → residual-write, the pure weight
    object `head_ov_image` folds the pre-attn norm through. Subtracting these IS the head's OV change (rotation
    included), independent of the shared per-layer norm."""
    Wv = np.asarray(backend.head_qkv_reads(model, layer)[2], np.float64)
    O = np.asarray(backend.head_out_proj(model, layer), np.float64)
    return np.einsum('dhk,hke->hde', Wv, O)

def _angle_head_delta(model_b, model_ft, backend, eps, void_floor=0.0):
    """The per-head OV-map delta. Rank by ‖δ_OV‖_F; annotate `rot_cos` (1 = pure scale, <1 = rotated) and the
    relative change. A head whose OV map is EXACTLY ZERO in either model has NO angle — `rot_cos`/`rel_change` come
    back None (a typed undefined), never the regularised 0.0 the `+1e-300` denominator manufactured (FM.446)."""
    items = []
    for L in range(_n_layers(model_b)):
        Ob = _ov_map(model_b, L, backend)
        Of = _ov_map(model_ft, L, backend)
        dOV = Of - Ob
        for h in range(dOV.shape[0]):
            nb = float(np.linalg.norm(Ob[h]))
            nf = float(np.linalg.norm(Of[h]))
            degenerate = nb == 0.0 or nf == 0.0
            items.append({'addr': ('head', L, int(h)), 'delta_ov': float(np.linalg.norm(dOV[h])), 'rel_change': None if nb == 0.0 else float(np.linalg.norm(dOV[h]) / nb), 'rot_cos': None if degenerate else float((Ob[h] * Of[h]).sum()) / (nb * nf)})
    return _coverage_typed(items, 'delta_ov', eps, void_floor=void_floor)

def locate_delta(model_b, model_ft, backend=None, eps=0.001, void_floor=0.0):
    """WEIGHTS-ONLY MODEL DIFF: enumerate which loci MOVED between two same-arch nets, each ranked by the EXACT
    per-locus weight-object change-mass with an exact coverage residual (the "unmoved" tail, reported not dropped).
    Angles: NEURONS (the per-neuron MLP write-row delta ‖δ_write‖ + the signed Δk_write) + HEADS (the per-head OV-map
    delta ‖δ_OV‖_F + the rotation cos). `moved` = the loci in the covered head; the residual is the exact unmoved mass.

    TYPED VOID (the FM.447/FM.448 fix). An ALL-ZERO diff — two IDENTICAL models — no longer reports that EVERY locus
    moved. Each angle carries a `status`: "VOID" (total change-mass <= `void_floor`; `moved` is EMPTY and the
    coverage/residual shares are None, because 0/0 is undefined, not 0-and-1) or "READ" (real mass; the shares are
    exact). The report's top-level `status` is VOID iff every angle run is VOID. `eps` (`epsilon_c`) is RANGE-CHECKED:
    it must lie strictly in (0, 1) or `DiffInvalid` is raised — `eps >= 1` would truncate the covered head to the
    single largest locus and `eps <= 0` would silently retain the whole list.

    Returns {status, neurons, heads, angles_run, angles_deferred}. Same-arch v1 (the σ/loops + subspace-chart-rotation
    + QK-path + cross-arch diffs are `angles_deferred`)."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    neurons = _angle_neuron_delta(model_b, model_ft, backend, eps, void_floor=void_floor)
    heads = _angle_head_delta(model_b, model_ft, backend, eps, void_floor=void_floor)
    return {'status': VOID if neurons['status'] == VOID and heads['status'] == VOID else READ, 'neurons': neurons, 'heads': heads, 'angles_run': ['neurons(Δwrite)', 'heads(ΔOV)'], 'angles_deferred': ['loops(Δσ)', 'subspace(chart-rotation)', 'qk(Δpattern)', 'cross-arch(permutation-aligned)']}

def locate_delta_functional(model_b, model_ft, objective, backend=None, layers=None, func_rel=0.01, gauge_rel=0.0001, abs_eig=False, method='dense', lanczos_k=64, lanczos_seed=0, resid_rel=1e-09, lanczos_max_k=None, require_max_k=False, progress=None):
    """THE FUNCTION-WEIGHTED DIFF (CONNECTIONS C35) — split the MLP write-row change between two same-arch nets
    against the base model's CALIBRATION-HESSIAN functional/gauge geometry, so weight movement is read at the
    FUNCTION grain, not the raw ‖δ‖ mass grain.

    `objective` = {"inputs": ids [B,T], "logits_to_loss": fn(logits[:,read_pos,:])->scalar, "read_pos": -1 (opt)}
    — the objective the gain-Hessian is read at (FIRST-CLASS, the 088 finding: TF vs loop; C36). `layers` restrict
    the MLP write-gain calibration space (default: every layer). Steps (all exact, from weights):
      1. GAIN vs ROTATION per neuron j: δ_write[j] = w_ft,j − w_b,j splits into its component ALONG ŵ_b,j (the
         GAIN change g_j = (δ_write[j]·w_b,j)/‖w_b,j‖² — a scalar, the pure-calibration part `scaled_writes`
         models) + the orthogonal ROTATION residual (a NEW write direction the gain-Hessian cannot see).
      2. The gain K-vector δg = [g_j] is split by the base model's gain-Hessian (`developmental.mlp_write_params`
         → `calculus.curvature.gain_loss`/`param_curvature` at that objective → `edit_decompose`): FUNCTIONAL
         part (projection on the |λ| ≥ func_rel·ref eigenvectors — the loss cares, ½λg²-predictable) + GAUGE part
         (null(H), the re-settlement freedom).
    Returns {functional_mass, gauge_mass, rotation_mass (each Σ over neurons, in gain²·‖w‖² / write² units as
    stated below), functional_share, gauge_share, rotation_share (of the TOTAL δ_write mass), per_neuron
    [{addr, delta_write, gain, rotation_norm, gain_functional, gain_gauge}], ranked_by_functional, K, spectrum}.

    MASS BOOKKEEPING (exact, stated): ‖δ_write‖² over the scanned neurons = Σ_j (g_j² ‖w_b,j‖² + ‖rot_j‖²) — the
    gain part carries the ‖w‖² scale. The FUNCTIONAL/GAUGE split is on the SCALED gain contributions
    (c_j = g_j·‖w_b,j‖, so Σ c_j² + Σ‖rot_j‖² == ‖δ_write‖² exactly), projected via the gain-Hessian eigenbasis
    embedded by the same ‖w‖ scaling — so functional_mass + gauge_mass + rotation_mass == ‖δ_write‖² to machine
    zero (the residual→0 warranty carries to the FUNCTION grain). `abs_eig` for an indefinite objective (C36).

    HONEST GRAIN NOTE (v1): the functional/gauge split projects the SCALED vector c (gain·‖w‖) with the
    GAIN-space eigenprojector — conservation is exact ALWAYS (orthogonal projector); the functional/gauge
    LABELS coincide with the gain-Hessian's own split exactly when the calibration set's write norms are
    uniform (the plants; near-uniform populations), else the split is taken in the c-metric (stated, not
    hidden — the norm-weighted eigenbasis is the v2 refinement).

    METHOD (the scale unlock, session 15): `method="dense"` (default — the K×K `param_curvature` +
    `eigh`; bit-identical to the pre-`method` behavior) or `method="lanczos"` — MATRIX-FREE: the
    functional eigenspace is found by `hvp_operator` + `lanczos_topk` (one double-backward per product,
    the dense H never formed), ADAPTIVELY growing k until the Ritz sweep certifiably CROSSES the
    functional threshold (min |λ_Ritz| < func_rel·max|λ_Ritz|) with every kept pair's exact residual
    ‖Hv−λv‖ ≤ resid_rel·max|λ| — so the split is certified without the K×K (whole-net K=36,864 becomes
    feasible). Lanczos requires `abs_eig=True` (the real-model convention); `gauge_dim` is None (the
    full null-space count needs the dense spectrum); if the adaptive k would exceed `lanczos_max_k` the
    result carries certified=False with the reason NAMED (no silent cap). The gauge SHARE semantics are
    unchanged (everything below the functional threshold, exactly as the dense path's c-split).

    H34 v2 (the [116] whole-net-settlement fixes, so the adaptive sweep survives a real-model K=36,864):
      (i)  `require_max_k` — pass True to make `lanczos_max_k` MANDATORY (a real-model call raises rather
           than running the sweep unbounded; [116]'s joint read was KILLED at a 30-min cap precisely
           because the probe left `lanczos_max_k=None`). Default False keeps the bare call working.
      (ii) `progress` — a callback fired once per doubling with {seed,k,krylov,m_eff,lam_max,lam_min,
           hvps,exhausted,ref}, so the silent-by-construction sweep reports (the second [116] fix).
      (iii) THICK-RESTART — the per-seed adaptive doubling now EXTENDS one Lanczos factorization
           (`state`) instead of restarting from k0, so a doubling only runs the NEW HVPs (the sweep
           cost drops from ~quadratic to ~linear in the final k; the result is byte-identical to the
           fresh restart because full reorthogonalization makes the sequence deterministic — the whole
           `method="lanczos"` split is UNCHANGED, still tied to the dense path at `--lanczos-check` (3)/(4)).
      (iv) SEED-1 WARM START — seed 1 begins its sweep at seed 0's FINAL k, not back at k0 (seed 0
           already ruled the small-k regime out); it can only extend the union subspace, and the block
           Rayleigh–Ritz keep-threshold guarantees the same functional dimension the cold start found."""
    from ..backends.gpt2 import GPT2
    from ..calculus.curvature import gain_loss, param_curvature, curvature_spectrum, hvp_operator, lanczos_topk
    from ..developmental.complexity import mlp_write_params, mlp_write_gain_axis
    backend = backend or GPT2
    params = mlp_write_params(model_b, backend, layers=layers)
    loss_of_s = gain_loss(model_b, params, logits_to_loss=objective['logits_to_loss'], inputs=objective['inputs'], read_pos=objective.get('read_pos', -1), axes=mlp_write_gain_axis(backend))
    K = int(sum((len(idx) for _, idx in params)))
    lanczos_info = None
    if method == 'dense':
        _grad, H = param_curvature(loss_of_s, np.ones(K))
        spec = curvature_spectrum(H, func_rel=func_rel, gauge_rel=gauge_rel, abs_eig=abs_eig)
        evecs = np.asarray(spec['evecs'], np.float64)
        evals = np.asarray(spec['evals'], np.float64)
        score = np.abs(evals) if abs_eig else evals
        sref = float(score.max()) if float(score.max()) > 1e-300 else 1.0
        fmask = score >= func_rel * sref
        Pf = evecs[:, fmask]
    elif method == 'lanczos':
        if not abs_eig:
            raise ValueError("locate_delta_functional(method='lanczos') requires abs_eig=True (the |curvature| convention; the dense path covers signed thresholds)")
        if require_max_k and lanczos_max_k is None:
            raise ValueError("locate_delta_functional(method='lanczos', require_max_k=True) needs an explicit lanczos_max_k — the [116] joint read was KILLED at a compute cap because the sweep ran unbounded; a real-model call must bound the adaptive k")
        hvp, _g = hvp_operator(loss_of_s, np.ones(K))
        seeds = (int(lanczos_seed), int(lanczos_seed) + 1)
        vec_union, certified, reason, k_used = ([], True, '', [])
        ref = 1.0
        warm_k = None
        total_hvps = 0
        for si, sd in enumerate(seeds):
            k = int(min(lanczos_k if warm_k is None else warm_k, K))
            fac_state = None
            while True:
                pairs, fac_state = lanczos_topk(hvp, K, k, seed=sd, state=fac_state, return_state=True)
                lam_abs = np.array([abs(l) for l, _v, _r in pairs])
                ref = float(max(ref if si != 0 else 0.0, lam_abs.max())) or 1.0
                crossed = bool(lam_abs.min() < func_rel * lam_abs.max()) or k >= K
                total_hvps = fac_state['hvps']
                if progress is not None:
                    progress({'seed': int(sd), 'k': int(k), 'krylov': int(fac_state['m_eff']), 'm_eff': int(fac_state['m_eff']), 'lam_max': float(lam_abs.max()), 'lam_min': float(lam_abs.min()), 'hvps': int(fac_state['hvps']), 'exhausted': bool(fac_state['exhausted']), 'ref': float(ref), 'crossed': bool(crossed)})
                if crossed:
                    break
                if lanczos_max_k is not None and 2 * k > int(lanczos_max_k):
                    certified = False
                    reason = f'adaptive k would exceed lanczos_max_k={lanczos_max_k} at seed {sd} (k={k})'
                    break
                k = min(2 * k, K)
            k_used.append(int(k))
            warm_k = k
            vec_union += [v for l, v, _r in pairs if abs(l) >= func_rel * lam_abs.max()]
        if vec_union:
            U, sv, _ = np.linalg.svd(np.stack(vec_union, axis=1), full_matrices=False)
            U = U[:, sv > 1e-08 * sv[0]]
            HU = np.stack([np.asarray(hvp(U[:, i]), np.float64) for i in range(U.shape[1])], axis=1)
            B = U.T @ HU
            bl, bv = np.linalg.eigh(0.5 * (B + B.T))
            keep = np.abs(bl) >= func_rel * ref
            Pf = U @ bv[:, keep]
            HP = np.stack([np.asarray(hvp(Pf[:, i]), np.float64) for i in range(Pf.shape[1])], axis=1) if Pf.shape[1] else np.zeros((K, 0))
            sub_resid = float(np.abs(HP - Pf @ (Pf.T @ HP)).max()) if Pf.shape[1] else 0.0
            if sub_resid > resid_rel * ref:
                certified = False
                reason = reason or f'subspace residual {sub_resid:.2e} > {resid_rel:.0e}*ref'
            block_evals = bl[keep]
        else:
            Pf = np.zeros((K, 0))
            sub_resid, block_evals = (0.0, np.array([]))
        spec = {'evals': np.sort(block_evals), 'lambda_max': float(block_evals.max()) if block_evals.size else 0.0, 'lambda_min': float(block_evals.min()) if block_evals.size else 0.0, 'functional_dim': int(Pf.shape[1]), 'gauge_dim': None, 'note': 'lanczos: the certified functional block only (the full spectrum needs the dense path)'}
        lanczos_info = {'k_used': k_used, 'seeds': list(seeds), 'n_union': len(vec_union), 'certified': bool(certified), 'reason': reason, 'subspace_resid': float(sub_resid), 'hvps': int(total_hvps)}
    else:
        raise ValueError(f'locate_delta_functional: unknown method {method!r}')
    rows, gain_c, w_norms, addrs = ([], np.zeros(K), np.zeros(K), [])
    off = 0
    for (name, idx), L in zip(params, _param_layers(params)):
        Wb = np.asarray(backend.mlp_neuron_writes(model_b, L)[0], np.float64)
        Wf = np.asarray(backend.mlp_neuron_writes(model_ft, L)[0], np.float64)
        for jj, j in enumerate(idx):
            k = off + jj
            wb = Wb[int(j)]
            dwrite = Wf[int(j)] - wb
            wn2 = float(wb @ wb)
            g_j = float(dwrite @ wb / wn2) if wn2 > 1e-300 else 0.0
            rot = dwrite - g_j * wb
            wn = float(np.sqrt(wn2))
            gain_c[k] = g_j * wn
            w_norms[k] = wn
            addrs.append(('neuron', int(L), int(j)))
            rows.append({'addr': ('neuron', int(L), int(j)), 'delta_write': float(np.linalg.norm(dwrite)), 'gain': g_j, 'rotation_norm': float(np.linalg.norm(rot)), 'k': k})
        off += len(idx)
    c_func = Pf @ (Pf.T @ gain_c)
    c_gauge = gain_c - c_func
    functional_mass = float(c_func @ c_func)
    gauge_mass = float(c_gauge @ c_gauge)
    rotation_mass = float(sum((r['rotation_norm'] ** 2 for r in rows)))
    total = float(sum((r['delta_write'] ** 2 for r in rows)))
    for r in rows:
        k = r['k']
        r['gain_functional'] = float(c_func[k])
        r['gain_gauge'] = float(c_gauge[k])
        del r['k']
    void = total <= 0.0
    out = {'status': VOID if void else READ, 'functional_mass': functional_mass, 'gauge_mass': gauge_mass, 'rotation_mass': rotation_mass, 'total_delta_write_mass': total, 'conservation_residual': abs(functional_mass + gauge_mass + rotation_mass - total), 'functional_share': None if void else functional_mass / total, 'gauge_share': None if void else gauge_mass / total, 'rotation_share': None if void else rotation_mass / total, 'reason': 'all-zero δ_write: the functional/gauge/rotation shares are UNDEFINED (0/0), not zero' if void else '', 'per_neuron': rows, 'ranked_by_functional': sorted(rows, key=lambda r: -abs(r['gain_functional'])), 'K': K, 'functional_dim': spec['functional_dim'], 'gauge_dim': spec['gauge_dim'], 'spectrum': spec, 'Pf': Pf}
    if lanczos_info is not None:
        out['lanczos'] = lanczos_info
    return out

def _param_layers(params):
    """The layer index of each (name, idx) pair — parsed from the write-param name (…h.{L}.mlp…)."""
    import re
    out = []
    for name, _idx in params:
        m = re.search('\\.h\\.(\\d+)\\.', name) or re.search('\\.layers\\.(\\d+)\\.', name)
        out.append(int(m.group(1)) if m else 0)
    return out
