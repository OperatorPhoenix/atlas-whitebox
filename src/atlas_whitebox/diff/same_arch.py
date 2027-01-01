"""diff/same_arch.py — SAME-ARCHITECTURE DIFF v2 (the crosscoder counterpart, no fit; the dynamic + geometric angles).

v1 (`diff/weight_delta.locate_delta`) reads WHICH LOCI MOVED between two same-arch nets by SUBTRACTING the weight
objects `characterize/locate` reads — a STATIC weights-only diff. It explicitly DEFERS four angles as v2:
`angles_deferred = ["loops(Δσ)", "subspace(chart-rotation)", "qk(Δpattern)", "cross-arch(permutation-aligned)"]`.
This drawer builds three of them — the DYNAMIC and GEOMETRIC deltas that a weight subtraction cannot see — plus the
composition. Cross-arch (permutation-aligned) stays deferred (v1's fourth item; same-arch only here, as in v1).

Each reader is the SAME native read applied to BOTH models with the DELTA as the object — never a hook, never a fit,
never a crosscoder. A delta is a difference of two exact from-weights reads (docs/ATLAS_TOOLS.md, the one rule of
evidence): `delta_sigma_loop` differences the σ/loop dynamics reads (`dynamics/sigma.py`), `chart_rotation` reads the
PRINCIPAL ANGLES between the two models' matched charts (`readers.reader_relative_chart`/`neuron_write_subspace`/
`head_ov_subspace` — a subspace-rotation a weight subtraction reports only as unstructured ‖δ‖), `qk_pattern_delta`
differences the head's score-margin / attention pattern / condition axis (`score_fan.pattern_margin` + `keys/`).

Why these three complete v1: v1 ranks ‖ΔW‖ per locus, but

  - a σ/loop change is a DYNAMIC fact (how appending a token feeds its own logit) that no static weight-mass ranks —
    two nets with the SAME ‖δ_write‖ can have opposite Δσ;
  - a subspace ROTATION with NO 1-D screen moving is the diff analogue of the hidden-cycle (v1's own docstring names
    it): the write rows turn as a group, ‖δ_write‖ catches the magnitude but not the PLANE the reader integrates;
  - a QK-pattern shift lives on the SELECTION surface (which key wins), orthogonal to the OV write-mass v1 ranks.

THE DECLARED METRIC (CERT_STANDARD §2). A covered/subspace quantity is NOT coordinate-invariant. `chart_rotation` and
the `qk_pattern_delta` axis-angle carry a DECLARED metric: the PRIMARY is the raw residual Euclidean inner product —
the coordinate in which the chart readers' SVD bases (write rows / OV images / condition axes) are already orthonormal,
i.e. the reader's OWN inner product. A γ-folded (norm-aware) coordinate M = diag(γ)² is carried as a STABILITY CONTROL
(`metric="folded"`): an angle that MOVES across the two coordinates is a normalization-visibility effect, not
architecture (the C82 norm-audit rider). NO bare cosines across d — the reported subspace quantity is the full
PRINCIPAL-ANGLE spectrum (the canonical O(b)-rotation-invariant subspace invariant), never a single cos(u,v).

Gated by `--diff2-check` (single-registry; v1's `--diff-check` stays untouched): each reader plants a KNOWN delta (a
scaled σ-source; a rotated chart subspace; a scaled QK weight edit), recovers it EQUALITY/FD, and reads ~zero on an
identical-pair control (the failable direction). `same_arch_diff_report` composes the three + v1 into one delta report.
"""
import numpy as np
from ..dynamics.sigma import self_gain, state_dependent_sigma, cycle_gain
from ..readers import reader_relative_chart, head_ov_subspace, neuron_write_subspace
from .weight_delta import locate_delta

def delta_sigma_loop(model_a, model_b, ctx, w, backend=None, nmax=8, cycle=None):
    """Δσ and Δ(loop quantities) between two SAME-ARCH models at a MATCHED period-1 loop (`ctx`, `w`). Every field is a
    difference of two NATIVE σ reads (`dynamics/sigma.py`) — recomputed from each model's weights, no hook, no fit:

      d_sigma1  = self_gain(b) − self_gain(a)                 — the marginal self-gain delta σ_b(w) − σ_a(w), where
                  σ(w) = logit_w(ctx+[w]) − logit_w(ctx) (how much appending w raises w's own next-logit, C26 form ii)
      sigma1_a, sigma1_b                                      — each model's native σ(w)
      ladder_a, ladder_b [nmax+1]                             — σ(w | n prior w's) as the loop accumulates (per model)
      d_ladder [nmax+1]                                       — the per-n Δσ (the basin-boundary delta)
      flip_a, flip_b                                          — each model's first σ≥0→σ<0 crossing index (or None)

    `cycle` (optional) = {"ids", "u", "v", "pos"} adds the HIDDEN-CYCLE σ-composition delta (`cycle_gain`): the
    output-invisible 2-cycle strength product σ_uv·σ_vu differenced between the two models (d_cycle_product), with the
    two legs (d_cycle_uv, d_cycle_vu) reported — the diff of the population-causal capture no forward-pass method sees.

    Returns dict(d_sigma1, sigma1_a, sigma1_b, ladder_a, ladder_b, d_ladder, flip_a, flip_b[, cycle...]). Same-arch:
    the two models share every hyperparameter; only the weights differ."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    w = int(w)
    ctx = list(ctx)
    s1a = self_gain(model_a, ctx, w, backend)
    s1b = self_gain(model_b, ctx, w, backend)
    la, fa = state_dependent_sigma(model_a, ctx, w, backend, nmax=nmax)
    lb, fb = state_dependent_sigma(model_b, ctx, w, backend, nmax=nmax)
    la = np.asarray(la, np.float64)
    lb = np.asarray(lb, np.float64)
    out = {'d_sigma1': float(s1b - s1a), 'sigma1_a': float(s1a), 'sigma1_b': float(s1b), 'ladder_a': la, 'ladder_b': lb, 'd_ladder': lb - la, 'flip_a': fa, 'flip_b': fb, 'ctx': ctx, 'w': w, 'nmax': int(nmax)}
    if cycle is not None:
        ids, u, v, pos = (cycle['ids'], cycle['u'], cycle['v'], cycle['pos'])
        uva, vua, pa = cycle_gain(model_a, list(ids), u, v, int(pos), backend)
        uvb, vub, pb = cycle_gain(model_b, list(ids), u, v, int(pos), backend)
        out['cycle'] = {'d_cycle_uv': float(uvb - uva), 'd_cycle_vu': float(vub - vua), 'd_cycle_product': float(pb - pa), 'product_a': float(pa), 'product_b': float(pb), 'uv_a': float(uva), 'uv_b': float(uvb), 'vu_a': float(vua), 'vu_b': float(vub)}
    return out

def _orthonormal_rows(Q, eps=1e-12):
    """An orthonormal row basis of the row space of Q [b, d] (thin SVD, rank-cut). Returns [r, d] with orthonormal
    rows spanning the same subspace (r ≤ b)."""
    Q = np.asarray(Q, np.float64)
    if Q.shape[0] == 0:
        return Q.reshape(0, Q.shape[-1])
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    r = int(np.sum(S > eps * (S[0] if S.size else 1.0)))
    return Vt[:r]

def principal_angles(basis_a, basis_b, metric=None):
    """The PRINCIPAL ANGLES between the subspaces spanned by rows of `basis_a` [ba, d] and `basis_b` [bb, d] — the
    canonical, O(b)-rotation-invariant measure of how far one subspace has rotated from another. NOT a bare cosine
    across d: the full spectrum θ_1 ≤ … ≤ θ_min(ba,bb), θ_i = arccos(σ_i(Q_a Q_bᵀ)). `metric` (an SPD [d,d] or a [d]
    diagonal, e.g. γ² for the γ-folded coordinate) re-orthonormalizes the bases in the M-inner-product ⟨x,y⟩_M = xᵀMy
    BEFORE the angle SVD (M^{1/2} whitening), so the angle is metric-DECLARED (CERT_STANDARD §2). Returns dict(
    angles_rad, angles_deg, cos_angles, n_angles, b_a, b_b, extra_orth) — extra_orth = |b_a − b_b| directions
    orthogonal by dimension (angle π/2), reported not dropped."""
    A = np.asarray(basis_a, np.float64)
    B = np.asarray(basis_b, np.float64)
    if metric is not None:
        M = np.asarray(metric, np.float64)
        half = np.sqrt(M) if M.ndim == 1 else _sqrtm_spd(M)
        Aw = A * half if M.ndim == 1 else A @ half
        Bw = B * half if M.ndim == 1 else B @ half
        A = _orthonormal_rows(Aw)
        B = _orthonormal_rows(Bw)
    else:
        A = _orthonormal_rows(A)
        B = _orthonormal_rows(B)
    ba, bb = (A.shape[0], B.shape[0])
    if ba == 0 or bb == 0:
        return {'angles_rad': np.zeros(0), 'angles_deg': np.zeros(0), 'cos_angles': np.zeros(0), 'n_angles': 0, 'b_a': int(ba), 'b_b': int(bb), 'extra_orth': int(abs(ba - bb))}
    sv = np.linalg.svd(A @ B.T, compute_uv=False)
    cos = np.clip(sv, -1.0, 1.0)
    ang = np.arccos(cos)
    order = np.argsort(ang)
    ang = ang[order]
    cos = cos[order]
    return {'angles_rad': ang, 'angles_deg': np.degrees(ang), 'cos_angles': cos, 'n_angles': int(ang.size), 'b_a': int(ba), 'b_b': int(bb), 'extra_orth': int(abs(ba - bb))}

def _sqrtm_spd(M):
    """The symmetric matrix square root of an SPD matrix M (eigh; clip tiny negatives from round-off)."""
    w, Q = np.linalg.eigh(0.5 * (M + M.T))
    w = np.clip(w, 0.0, None)
    return Q * np.sqrt(w) @ Q.T

def _chart_basis(model, chart_spec, backend, eps):
    """The b-D chart basis [b, d] a model spans for `chart_spec` (the reader's SVD-ordered orthonormal basis):
      ("neurons", layer, [j...])         → `neuron_write_subspace`  (the group's write-row chart)
      ("reader", read_axis)              → `reader_relative_chart`  (the superposed chart a reader integrates)
      ("head_ov", layer, head, probe_dd) → `head_ov_subspace`[(L,h)] (the head's OV write chart over `probe_dd`)."""
    kind = chart_spec[0]
    if kind == 'neurons':
        _l, layer, js = chart_spec
        return np.asarray(neuron_write_subspace(model, int(layer), neurons=list(js), backend=backend, eps=eps)['basis'], np.float64)
    if kind == 'reader':
        read_axis = chart_spec[1]
        return np.asarray(reader_relative_chart(model, read_axis, backend=backend, eps=eps)['basis'], np.float64)
    if kind == 'head_ov':
        _k, layer, head, dd = chart_spec
        heads = head_ov_subspace(model, np.asarray(dd, np.float64), backend=backend, layers=[int(layer)], eps=eps)['heads']
        return np.asarray(heads[int(layer), int(head)]['basis'], np.float64)
    raise ValueError(f'chart_rotation: unknown chart_spec kind {kind!r}')

def chart_rotation(model_a, model_b, chart_spec, backend=None, metric='raw', eps=1e-06, gammas=None):
    """The SUBSPACE-CHART ROTATION between two SAME-ARCH models for a MATCHED `chart_spec` — the PRINCIPAL ANGLES
    between the b-D charts model_a and model_b span (v1's deferred "subspace(chart-rotation)"). A subspace can rotate
    with NO single screen direction moving (the diff analogue of the hidden cycle): the write rows turn as a group.
    v1's ‖δ_write‖ catches the magnitude of the turn but not the PLANE; this reads the plane's rotation exactly, as
    the O(b)-rotation-invariant principal-angle spectrum (never a bare cos across d).

    `chart_spec` (matched — the SAME spec read on both models, so the charts are comparable):
      ("neurons", layer, [j...])         — the write-row chart of an MLP neuron group (`neuron_write_subspace`)
      ("reader", read_axis)              — the superposed chart a downstream reader integrates (`reader_relative_chart`)
      ("head_ov", layer, head, probe_dd) — a head's OV write chart over probes `probe_dd` (`head_ov_subspace`)

    THE DECLARED METRIC (CERT_STANDARD §2). `metric="raw"` (default) reports principal angles in the RAW residual
    Euclidean coordinate — the inner product in which the chart readers' SVD bases are already orthonormal (the
    reader's OWN metric). `metric="folded"` re-orthonormalizes the two bases in the γ-folded (norm-aware) coordinate
    M = diag(γ)² (γ from `gammas`, default the model's FINAL-norm γ via `backend.final_norm`) — the STABILITY CONTROL:
    the SAME two subspaces have a DIFFERENT principal-angle spectrum under M (b_ε is not coordinate-invariant), so a
    rotation that reads clean in one metric and vanishes in the other is a normalization-visibility artifact.
    `metric="both"` returns both spectra. Returns dict(metric, angles_rad, angles_deg, cos_angles, max_angle_rad,
    max_angle_deg, mean_angle_deg, b_a, b_b, extra_orth[, folded {...}]). The identical-pair control reads all angles
    ≈ 0 (same subspace, every metric); the failable direction is a real rotation reading > 0."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    Ba = _chart_basis(model_a, chart_spec, backend, eps)
    Bb = _chart_basis(model_b, chart_spec, backend, eps)

    def _pack(rec, mtag):
        ang = rec['angles_rad']
        return {'metric': mtag, 'angles_rad': ang, 'angles_deg': rec['angles_deg'], 'cos_angles': rec['cos_angles'], 'max_angle_rad': float(ang.max()) if ang.size else 0.0, 'max_angle_deg': float(np.degrees(ang.max())) if ang.size else 0.0, 'mean_angle_deg': float(np.degrees(ang.mean())) if ang.size else 0.0, 'b_a': rec['b_a'], 'b_b': rec['b_b'], 'extra_orth': rec['extra_orth']}
    raw = _pack(principal_angles(Ba, Bb, metric=None), 'raw')
    if metric == 'raw':
        return raw
    if gammas is None:
        gammas = np.asarray(backend.final_norm(model_a)[0], np.float64)
    folded = _pack(principal_angles(Ba, Bb, metric=np.asarray(gammas, np.float64) ** 2), 'folded')
    if metric == 'folded':
        return folded
    if metric == 'both':
        out = dict(raw)
        out['folded'] = folded
        return out
    raise ValueError(f'chart_rotation: unknown metric {metric!r} (raw|folded|both)')

def _declared_angle(u, v, metric=None):
    """The angle (radians) between two d-vectors in a DECLARED metric M (SPD [d,d] or diagonal [d]) — the condition
    axis is a single direction, so its rotation IS a well-defined angle (not a subspace); the metric declaration is
    what makes it more than a bare cos across d. Default (metric=None): raw Euclidean."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    if metric is None:
        nu, nv = (np.linalg.norm(u), np.linalg.norm(v))
        c = float(u @ v / (nu * nv)) if nu > 1e-300 and nv > 1e-300 else 0.0
    else:
        M = np.asarray(metric, np.float64)
        Mu = M * u if M.ndim == 1 else M @ u
        Mv = M * v if M.ndim == 1 else M @ v
        nu = float(np.sqrt(u @ Mu))
        nv = float(np.sqrt(v @ Mv))
        c = float(u @ Mv / (nu * nv)) if nu > 1e-300 and nv > 1e-300 else 0.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))

def qk_pattern_delta(model_a, model_b, ids, q_pos, layer, head, keys=None, backend=None, axis_metric='folded'):
    """QK-PATTERN DELTAS at a MATCHED state (`ids`, `q_pos`, `layer`, `head`) between two SAME-ARCH models — the
    selection-surface delta v1's OV-write-mass diff is orthogonal to. Every field a difference of two NATIVE reads
    (`score_fan.pattern_margin` (A31 Q-side fan) + `keys.condition.head_condition_axis`); nothing hooks a live forward.

    The contested (top, runner) key pair is FIXED once from model_a (`keys=None` → its argmax vs runner-up) and used on
    BOTH models, so the score margin is differenced on the SAME coordinate:

      d_margin  = margin_b − margin_a                          — Δ of the (top,runner) pre-softmax SCORE margin (the
                  head's signed distance to its wall; the selection coordinate)
      d_pattern [q_pos+1] = pat_b − pat_a                      — Δ of the REALIZED softmax attention row (what the head
                  actually attends), over keys 0..q_pos
      d_scores  [q_pos+1] = scores_b − scores_a                — Δ of the pre-softmax scores
      d_qaxis   = axis_b − axis_a                              — Δ of the exact QK CONDITION AXIS (the residual
                  direction the query gate listens to; `head_condition_axis`, the norm-shadow included)
      qaxis_angle                                              — the angle between axis_a and axis_b in a DECLARED
                  metric (`axis_metric`: "folded" γ² = the pre-attention-norm-aware coordinate the axis lives in,
                  "raw" Euclidean, or None) — NOT a bare cos across d

    Returns dict(d_margin, margin_a, margin_b, top, runner, d_pattern, pattern_a, pattern_b, d_scores, d_qaxis,
    qaxis_norm_a, qaxis_norm_b, qaxis_angle, axis_metric). The identical-pair control reads every delta ≈ 0; the
    failable direction is a real QK edit moving the margin/pattern/axis."""
    from ..backends.gpt2 import GPT2
    from ..score_fan.pattern_margin import pattern_margin
    from ..keys.condition import head_condition_axis
    backend = backend or GPT2
    ids = list(ids)
    pm_a = pattern_margin(model_a, ids, q_pos, layer, head, keys=keys, backend=backend)
    top, runner = (int(pm_a['top']), int(pm_a['runner']))
    pm_b = pattern_margin(model_b, ids, q_pos, layer, head, keys=(top, runner), backend=backend)
    sa = np.asarray(pm_a['scores'], np.float64)
    sb = np.asarray(pm_b['scores'], np.float64)
    pat_a = _softmax_causal(sa, q_pos)
    pat_b = _softmax_causal(sb, q_pos)
    ca = head_condition_axis(model_a, ids, q_pos, layer, head, keys=(top, runner), backend=backend)
    cb = head_condition_axis(model_b, ids, q_pos, layer, head, keys=(top, runner), backend=backend)
    axis_a = np.asarray(ca['axis'], np.float64)
    axis_b = np.asarray(cb['axis'], np.float64)
    if axis_metric == 'folded':
        gamma = np.asarray(backend.attn_norm(model_a, layer)[0], np.float64)
        amet = gamma ** 2
    elif axis_metric in ('raw', None):
        amet = None
    else:
        raise ValueError(f'qk_pattern_delta: unknown axis_metric {axis_metric!r} (folded|raw|None)')
    return {'d_margin': float(pm_b['margin'] - pm_a['margin']), 'margin_a': float(pm_a['margin']), 'margin_b': float(pm_b['margin']), 'top': top, 'runner': runner, 'd_pattern': pat_b - pat_a, 'pattern_a': pat_a, 'pattern_b': pat_b, 'd_scores': sb[:q_pos + 1] - sa[:q_pos + 1], 'd_qaxis': axis_b - axis_a, 'qaxis_norm_a': float(np.linalg.norm(axis_a)), 'qaxis_norm_b': float(np.linalg.norm(axis_b)), 'qaxis_angle': _declared_angle(axis_a, axis_b, metric=amet), 'axis_metric': axis_metric}

def _softmax_causal(scores, q_pos):
    """The causal softmax attention row at `q_pos` over keys 0..q_pos (stable), from the pre-softmax scores."""
    s = np.asarray(scores, np.float64)[:q_pos + 1]
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()

def same_arch_diff_report(model_a, model_b, spec, backend=None):
    """THE SAME-ARCHITECTURE DELTA REPORT — compose the three v2 delta readers (+ v1's weight-delta locate) into one
    report between two SAME-ARCH nets. `spec` selects the angles run (each key optional; a missing key is skipped):

      spec["weights"]        = {"eps": 1e-3} | {}          → `diff.weight_delta.locate_delta` (v1: which loci moved)
      spec["sigma_loop"]     = {"ctx","w","nmax","cycle"}  → `delta_sigma_loop`      (the Δσ/loop dynamics)
      spec["chart_rotation"] = [chart_spec, ...]           → `chart_rotation` per matched chart (the subspace rotation)
                               or [{"chart_spec","metric","eps"}, ...] for per-chart options
      spec["qk_pattern"]     = [{"ids","q_pos","layer","head"[,"keys","axis_metric"]}, ...] → `qk_pattern_delta` per state

    Returns dict(weights, sigma_loop, chart_rotation [list], qk_pattern [list], angles_run, angles_deferred). Same-arch
    only; cross-arch (permutation-aligned) diffing stays deferred (v1's fourth angle)."""
    from ..backends.gpt2 import GPT2
    backend = backend or GPT2
    out = {'weights': None, 'sigma_loop': None, 'chart_rotation': [], 'qk_pattern': [], 'angles_run': [], 'angles_deferred': ['cross-arch(permutation-aligned)']}
    if spec.get('weights') is not None:
        out['weights'] = locate_delta(model_a, model_b, backend=backend, **spec['weights'])
        out['angles_run'].append('weights(Δ‖write‖,ΔOV)')
    if spec.get('sigma_loop') is not None:
        sl = dict(spec['sigma_loop'])
        out['sigma_loop'] = delta_sigma_loop(model_a, model_b, sl.pop('ctx'), sl.pop('w'), backend=backend, **sl)
        out['angles_run'].append('loops(Δσ)')
    for cs in spec.get('chart_rotation') or []:
        if isinstance(cs, dict):
            opts = dict(cs)
            cspec = opts.pop('chart_spec')
            out['chart_rotation'].append({'chart_spec': cspec, 'result': chart_rotation(model_a, model_b, cspec, backend=backend, **opts)})
        else:
            out['chart_rotation'].append({'chart_spec': cs, 'result': chart_rotation(model_a, model_b, cs, backend=backend)})
    if spec.get('chart_rotation'):
        out['angles_run'].append('subspace(chart-rotation)')
    for st in spec.get('qk_pattern') or []:
        st = dict(st)
        out['qk_pattern'].append({'state': st, 'result': qk_pattern_delta(model_a, model_b, st['ids'], st['q_pos'], st['layer'], st['head'], keys=st.get('keys'), backend=backend, axis_metric=st.get('axis_metric', 'folded'))})
    if spec.get('qk_pattern'):
        out['angles_run'].append('qk(Δpattern)')
    return out
