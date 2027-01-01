"""control/cancellation.py — THE C92 CONTROL PACKAGE (instrument-completion package 1).

Four objects that make [172] (THE CANCELLATION INJECTION) a genuinely CAUSAL decision-health test
rather than a dose sweep, all built over the standing gated readers (compose, never fork):

1. `censored_redundancy` — a RIGHT-CENSORED deciding-set redundancy reader. `calculus.corner.deciding_set`
   returns an EXACT multiplicity count capped at `count_cap`; at redundant (healthy) states the count
   SATURATES ([166]'s first real use: count_cap=1000 saturated at 19/49 wraps — "redundant" became a
   FLOOR statement, not a number). Treating `>= 1000` as the number is the defect this package exists
   to kill. This reader keeps the multiplicity a CENSORED OBJECT (value + a `>=`/`==` comparator +
   the cap), never a bare int, and adds a GRADED, censoring-ROBUST redundancy scalar (`eff_positives`,
   the participation ratio of the positive contributions) that STAYS informative when the count
   saturates — it discriminates the 19 wraps that all read multiplicity `>= 1000`.

2. `cancellation_pair` — the +/- paired write construction (napkin 6: the closed form BEFORE the run).
   Two carrier neurons at the SAME layer get grafted write-deltas whose EXACT fixed-σ margin
   contributions are +c and −c through the delivery pullback r_s (`delivery.delivery_pullback`), so
   the pair's NET margin contribution cancels EXACTLY (0, machine-zero) while positive opposing mass
   rises with dose. The net residual change lands on a chosen r_s-ORTHOGONAL direction (a REAL
   computation change — not a residual-zero degenerate), so the margin holds to first order while the
   continuation can move. Returns the grafts + the closed-form predicted ΔCS, Δpos_mass, ΔM_fixed_σ=0.

3. `injection_certificate` — the exact pre/post NATIVE account at a dose via `grafted_write` +
   `backend.recon` (the one sanctioned removal pattern, a from-weights re-forward — NO hooks). Confirms
   |ΔM| <= a declared floor (the margin did NOT drift), CS moved as predicted (opposing mass rose),
   and the SELECTION INVARIANT (argmax held + bit-identity below the edit surface — the [161]/[169]
   L<=row certificate). The forecast (the exact fixed-σ ±c cancellation) is re-verified from the
   grafts, then the finite re-forward confirms (napkin 6/11).

4. `sham_pair` — the CS-flat matched control: the same per-carrier graft-delta NORM along a
   margin-ORTHOGONAL pair (both carriers write purely r_s-orthogonal), so the fixed-σ contributions
   are 0 and CS is flat BY CONSTRUCTION — then `injection_certificate` fan-VERIFIES CS-flat under the
   re-forward (not assumed from construction, the [172]-D1 requirement).

These are the three [172]-D1 binding certificates (ΔM certificate / CS-flat sham / the CAP_HIT
censoring object). The gate cells (`--control-check` (4)/(5)) plant them at a realistic scale regime
(napkin 13: n_pos ~ 18k, cap 1000, k* up to 13) with closed-form ground truth.

5. `fixed_fan_robustness` — the C100 sharp local warranty.  For a closing, positively oriented fan
   ``M=Σf_i>0`` under ``|δf_i|≤ε|f_i|``, it certifies ``κ=Σ|f_i|/M=2CS−1`` and the exact worst-case
   boundary ``r*=1/κ``.  The returned adversarial direction ``−|f|`` reaches zero at the boundary and
   flips above it.  This is deliberately labeled fixed-fan: it is not a native-edit warranty.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
from ..atoms import participation_ratio
from ..calculus.corner import deciding_set
__all__ = ['censored_redundancy', 'fixed_fan_robustness', 'cancellation_pair', 'injection_certificate', 'sham_pair']

def _censored_count(value, cap, cap_hit):
    """A censored integer: the value, the cap, and a comparator that FORCES the reader to see the
    censoring. `cap_hit` True -> value == cap and the true count is `>= cap` (a floor, not a number)."""
    return dict(value=None if value is None else int(value), cap=int(cap), censored=bool(cap_hit), comparator='>=' if cap_hit else '==')

def censored_redundancy(contribs, margin, names=None, tol=0.0, count_cap=1000, profile_window=2):
    """The RIGHT-CENSORED deciding-set redundancy of a decided margin fan — the C92 censoring object.

    `contribs` [n] signed contributions to `margin` M > 0 (the fan/preact grain, an identity so subset
    removal is exact subtraction), oriented by the caller (decided side minus alternative). Composes
    `calculus.corner.deciding_set` (the minimal closing corner + the EXACT capped multiplicity) and
    `atoms.participation_ratio` (the censoring-free graded scalar). It NEVER exposes the multiplicity
    as a bare number: the count is a CENSORED OBJECT and every degradation is explicit.

    Returns dict:
      k_star, n_pos, class_share (CS = Σpos/M), residual   — as `deciding_set`
      multiplicity     the k*-subset count as a CENSORED OBJECT {value, cap, censored, comparator}:
                       comparator '==' (value is the exact count) or '>=' (value == cap, a FLOOR — the
                       true count saturated the branch-and-bound; the [166] "redundant is a floor"
                       state). Reachable value range: [1, C(n_pos, k*)] when uncensored; a lower bound
                       `>= cap` when censored. NEVER read `value` without the comparator.
      redundancy_profile   the closing-subset-size PROFILE [{k, count (a censored object), closes} for
                       k in k* .. min(k*+profile_window, n_pos)] — each k carries its OWN cap flag, so
                       the censoring is visible per size, not collapsed.
      eff_positives    the GRADED, censoring-ROBUST redundancy scalar: participation_ratio of the
                       POSITIVE contributions = (Σp)²/Σp². Reachable range [1, n_pos]: 1 = ONE positive
                       carries the whole margin (a unique tight corner), n_pos = all positives equal
                       (maximal degeneracy). Computed from the contributions directly — NEVER censored,
                       so it stays informative and discriminating when `multiplicity` saturates.
      slack_ratio      (Σpos − M)/M = CS − 1. Reachable range [0, ∞): 0 = the positives sum to exactly
                       the margin (no spare mass), large = heavily-cancelled (high opposing mass). Never
                       censored.

    CAP SEMANTICS. `count_cap` bounds `deciding_set`'s branch-and-bound; the returned count equals the
    cap EXACTLY when the search saturated (`censored=True`). A censored count is a LOWER BOUND, not a
    measurement — use `eff_positives`/`slack_ratio` (never censored) for the graded read across
    saturated states, and the comparator to gate any threshold on the count itself."""
    ds = deciding_set(list(contribs), margin, names=names, tol=tol, count_cap=count_cap)
    c = np.asarray(list(contribs), np.float64).ravel()
    pos = c[c > 0]
    k_star = ds['k_star']
    mult = _censored_count(ds['multiplicity'] if k_star is not None else None, count_cap, ds['cap_hit'])
    profile = []
    if k_star is not None and pos.size:
        need = float(margin) - float(tol)
        pos_desc = np.sort(pos)[::-1]
        from ..calculus.corner import _count_closing
        for k in range(k_star, min(k_star + int(profile_window), int(pos.size)) + 1):
            cnt, hit = _count_closing(pos_desc, k, need, int(count_cap))
            closes = bool(float(pos_desc[:k].sum()) >= need)
            profile.append(dict(k=int(k), count=_censored_count(cnt, count_cap, hit), closes=closes))
    eff_pos = participation_ratio(pos) if pos.size else 0.0
    P = float(pos.sum())
    slack = (P - float(margin)) / float(margin)
    return dict(k_star=k_star, n_pos=int(ds['n_pos']), class_share=float(ds['class_share']), residual=float(ds['residual']), members=ds['members'], multiplicity=mult, redundancy_profile=profile, eff_positives=float(eff_pos), slack_ratio=float(slack))

def fixed_fan_robustness(contribs, margin, *, rtol=1e-09, atol=1e-12):
    """Certify the sharp coordinatewise-relative no-flip radius of a fixed signed fan.

    ``contribs`` must be the complete fan for an oriented decided margin ``margin=M>0``: this reader
    verifies ``Σ_i f_i == M`` before returning.  Under the declared perturbation class

        ``|δf_i| <= ε |f_i|``

    the gross-to-net condition number and sharp radius are

        ``κ = Σ_i |f_i| / M = 2 CS - 1`` and ``r* = 1 / κ``.

    The returned ``adversarial_direction`` is the change *per unit ε*, ``-abs(contribs)``.  Thus
    ``boundary_perturbation = r* * adversarial_direction`` reaches zero margin at equality, and the
    same direction at any ``ε>r*`` flips it.  Every admissible perturbation with ``ε<r*`` preserves
    the sign by the triangle inequality.  The boundary is therefore necessary and sufficient for
    this perturbation class, not merely a conservative bound.

    Returns a dictionary containing the recovered parent margin, ``class_share`` (CS), ``kappa``,
    ``radius``, the explicit adversary and boundary perturbation, the boundary margin, identity and
    recovery residuals, and the mandatory scope label ``fixed_fan_coordinatewise_relative``.

    This function says nothing about whether a native weight edit stays in this envelope: activation,
    normalization, consumer, committee, and trajectory movement require a re-forward at their own
    grains.  Non-closing, non-finite, empty, zero, or negatively oriented fans are refused.
    """
    try:
        M = float(margin)
    except (TypeError, ValueError) as e:
        raise ValueError('fixed_fan_robustness: margin must be a finite positive scalar') from e
    c = np.asarray(list(contribs), np.float64)
    if c.ndim != 1 or c.size == 0:
        raise ValueError('fixed_fan_robustness: contribs must be a non-empty one-dimensional fan')
    if not np.isfinite(M) or M <= 0.0:
        raise ValueError('fixed_fan_robustness: margin must be finite and positively oriented (M > 0)')
    if not np.all(np.isfinite(c)):
        raise ValueError('fixed_fan_robustness: contributions must be finite')
    if not np.isfinite(rtol) or not np.isfinite(atol) or rtol < 0.0 or (atol < 0.0):
        raise ValueError('fixed_fan_robustness: rtol and atol must be finite and non-negative')
    recovered_margin = float(c.sum())
    margin_recovery_residual = abs(recovered_margin - M)
    margin_bar = max(float(atol), float(rtol) * abs(M))
    if margin_recovery_residual > margin_bar:
        raise ValueError(f'fixed-fan parent recovery FAILED: |Σf_i - M| = {margin_recovery_residual:.3e} > {margin_bar:.3e} (Σf_i={recovered_margin!r}, M={M!r}); refusing a non-closing fan')
    positive_mass = float(c[c > 0.0].sum())
    negative_mass_abs = float(-c[c < 0.0].sum())
    gross_mass = float(np.abs(c).sum())
    if gross_mass <= 0.0:
        raise ValueError('fixed_fan_robustness: gross fan mass is zero')
    class_share = positive_mass / M
    kappa = gross_mass / M
    kappa_from_cs = 2.0 * class_share - 1.0
    kappa_identity_residual = abs(kappa - kappa_from_cs)
    radius = 1.0 / kappa
    adversarial_direction = -np.abs(c)
    boundary_perturbation = radius * adversarial_direction
    boundary_margin = float(M + boundary_perturbation.sum())
    boundary_residual = abs(boundary_margin)
    identity_bar = max(float(atol), float(rtol) * abs(kappa))
    if kappa_identity_residual > identity_bar or boundary_residual > margin_bar or kappa < 1.0 - identity_bar:
        raise ValueError(f'fixed-fan robustness certificate FAILED: κ identity residual {kappa_identity_residual:.3e}, boundary residual {boundary_residual:.3e}, κ={kappa:.17g}')
    return dict(margin=M, recovered_margin=recovered_margin, margin_recovery_residual=margin_recovery_residual, positive_mass=positive_mass, negative_mass_abs=negative_mass_abs, gross_mass=gross_mass, class_share=class_share, kappa=kappa, kappa_from_cs=kappa_from_cs, kappa_identity_residual=kappa_identity_residual, radius=radius, adversarial_direction=adversarial_direction, boundary_perturbation=boundary_perturbation, boundary_margin=boundary_margin, boundary_residual=boundary_residual, scope='fixed_fan_coordinatewise_relative', sharp=True, certificate_ok=True)

def _orthonormal_to(v, basis, tol=1e-30):
    """The unit component of `v` orthogonal to span(`basis`), ⟨row, out⟩ == 0 to machine zero for EVERY
    row (not just the last). The basis is first orthonormalized (Gram-Schmidt), so a NON-orthogonal
    basis — e.g. [r_s, x_centered], which share a component — does not re-introduce a projection; a
    second sweep re-orthogonalizes against fp rounding. Raises if `v` lies in the span."""
    ortho = []
    for b in basis:
        b = np.asarray(b, np.float64).astype(np.float64, copy=True)
        for u in ortho:
            b = b - float(b @ u) * u
        nb = float(np.linalg.norm(b))
        if nb > tol:
            ortho.append(b / nb)
    out = np.asarray(v, np.float64).copy()
    for _ in range(2):
        for u in ortho:
            out = out - float(out @ u) * u
    n = float(np.linalg.norm(out))
    if n <= tol:
        raise ValueError('_orthonormal_to: vector lies in the span of the basis (no orthogonal part)')
    return out / n

def cancellation_pair(rs, carrier_a, carrier_b, act_a, act_b, dose, margin, base_line_a=0.0, base_line_b=0.0, e_perp=None, off_scale=1.0, seed=0):
    """Construct the +/- paired write deltas for a SAME-LAYER carrier pair whose net FIRST-ORDER
    (fixed-σ) margin contribution cancels EXACTLY while positive opposing mass rises with `dose`
    (napkin 6: this is the closed form, printed BEFORE the confirming re-forward).

    rs            : the delivery pullback covector r_s [d] (`delivery.delivery_pullback(...)["r"]`) —
                    the EXACT fixed-σ map δw ↦ Δm_s^{σ-fixed} = ⟨r_s, δw⟩ (linear in the write).
    carrier_a/b   : (L, j) the two carrier neurons. They MUST share the layer L (grafts on layer L's
                    write are downstream of layer L's read, so act_a/act_b are unaffected by each other
                    — the construction stays EXACT; a cross-layer pair would shift the downstream
                    carrier's activation). At the LAST layer there is no downstream response at all, so
                    |ΔM| reduces to the pure σ-shift (the tightest certificate).
    act_a/act_b   : the carriers' activations at the read position (grafted_write multiplies the row
                    delta by the activation: residual write = act · δ).
    dose          : c > 0, the per-carrier fixed-σ margin-contribution magnitude (carrier A gets +c,
                    carrier B gets −c). pos_mass rises by up to c, M holds.
    margin        : M > 0, the decided margin (for the predicted ΔCS = Δpos_mass / M).
    base_line_a/b : the carriers' BASE fine-fan contributions (for the exact closed-form Δpos_mass with
                    the correct sign bookkeeping). Default 0 (a fresh/positive-A, negative-B carrier).
    e_perp        : a unit d-vector orthogonal to r_s along which the NET injection lands (the real,
                    margin-invisible computation change). None -> a deterministic r_s-orthogonal draw
                    (seed). Pass e_perp ⟂ {r_s, x_centered} for the tightest |ΔM| (kills the first-order
                    σ-shift too).
    off_scale     : the net off-margin magnitude as a multiple of ‖w_a‖ = c/‖r_s‖ (0 -> a residual-ZERO
                    degenerate pair == a disguised sham; >0 -> a genuine injection). Default 1.

    Returns dict:
      grafts   [(La, ja, δ_a), (Lb, jb, δ_b)] ready for `grafted_write` (δ = w / act).
      w_a, w_b the residual writes act·δ; net = w_a + w_b (r_s-orthogonal, ‖net‖ = off_scale·c/‖r_s‖).
      delta_norms (‖δ_a‖, ‖δ_b‖) — the matched-norm reference for `sham_pair`.
      pred     {contrib_a: +c, contrib_b: −c, net_margin_proj: ⟨r_s,net⟩ (==0), dM_fixed_sigma: 0.0,
                d_pos_mass: the exact fixed-σ Δpos_mass, d_cs: d_pos_mass/M} — the forecast."""
    rs = np.asarray(rs, np.float64)
    r_norm = float(np.linalg.norm(rs))
    if r_norm <= 0:
        raise ValueError('cancellation_pair: r_s is zero (the state does not deliver to this margin)')
    if abs(act_a) <= 0 or abs(act_b) <= 0:
        raise ValueError('cancellation_pair: a carrier activation is zero (pick a firing carrier)')
    if carrier_a[0] != carrier_b[0]:
        raise ValueError('cancellation_pair: carriers must share a layer (see the docstring)')
    rhat = rs / r_norm
    c = float(dose)
    if e_perp is None:
        rng = np.random.default_rng(seed)
        e_perp = _orthonormal_to(rng.standard_normal(rs.shape[0]), [rs])
    else:
        e_perp = np.asarray(e_perp, np.float64)
        e_perp = e_perp / float(np.linalg.norm(e_perp))
    s_off = float(off_scale) * (c / r_norm)
    w_a = c / r_norm * rhat
    w_b = -(c / r_norm) * rhat + s_off * e_perp
    net = w_a + w_b
    delta_a = w_a / float(act_a)
    delta_b = w_b / float(act_b)
    la, lb = (float(base_line_a), float(base_line_b))
    d_pos_mass = max(0.0, la + c) - max(0.0, la) + (max(0.0, lb - c) - max(0.0, lb))
    pred = dict(contrib_a=c, contrib_b=-c, net_margin_proj=float(rs @ net), dM_fixed_sigma=0.0, d_pos_mass=float(d_pos_mass), d_cs=float(d_pos_mass / float(margin)))
    return dict(grafts=[(carrier_a[0], carrier_a[1], delta_a), (carrier_b[0], carrier_b[1], delta_b)], w_a=w_a, w_b=w_b, net=net, e_perp=e_perp, r_norm=r_norm, delta_norms=(float(np.linalg.norm(delta_a)), float(np.linalg.norm(delta_b))), pred=pred)

def sham_pair(rs, carrier_a, carrier_b, act_a, act_b, delta_norms, seed=1):
    """The CS-FLAT matched control (the [172]-D1 sham). The SAME per-carrier graft-delta NORM as the
    cancellation pair (`delta_norms` from `cancellation_pair`), but both carriers write along
    margin-ORTHOGONAL directions (⟨r_s, δ⟩ == 0), so the fixed-σ contributions are 0 and CS is FLAT by
    construction — `injection_certificate` then fan-VERIFIES CS-flat under the native re-forward (the
    requirement: not assumed from construction). Matched-magnitude perturbation, zero margin alignment.

    Returns the same shape as `cancellation_pair` (grafts / w / net / pred), with pred contrib 0 and
    d_pos_mass 0 (the CS-flat forecast)."""
    rs = np.asarray(rs, np.float64)
    rng = np.random.default_rng(seed)
    f_a = _orthonormal_to(rng.standard_normal(rs.shape[0]), [rs])
    f_b = _orthonormal_to(rng.standard_normal(rs.shape[0]), [rs, f_a])
    na, nb = (float(delta_norms[0]), float(delta_norms[1]))
    delta_a = na * f_a
    delta_b = nb * f_b
    w_a = float(act_a) * delta_a
    w_b = float(act_b) * delta_b
    net = w_a + w_b
    pred = dict(contrib_a=0.0, contrib_b=0.0, net_margin_proj=float(rs @ net), dM_fixed_sigma=0.0, d_pos_mass=0.0, d_cs=0.0)
    return dict(grafts=[(carrier_a[0], carrier_a[1], delta_a), (carrier_b[0], carrier_b[1], delta_b)], w_a=w_a, w_b=w_b, net=net, delta_norms=(na, nb), pred=pred)

def _key_layer(k):
    """The layer of a `writes` key ('embed' -> −1, upstream of every layer; ('mlp'/'ab', L) -> L;
    ('h', L, hd) -> L; else None)."""
    if k == 'embed':
        return -1
    if isinstance(k, tuple) and len(k) >= 2 and isinstance(k[1], int):
        return int(k[1])
    return None

def _default_backend():
    from ..backends.gpt2 import GPT2
    return GPT2

def injection_certificate(model, ids, pos, pair, top, runner, backend=None, margin_floor=1e-06, rs=None, anatomy_fn=None, pos_rel_tol=0.1, cs_flat_tol=1e-06):
    """The EXACT pre/post account of an injection (a `cancellation_pair` or `sham_pair` result) at the
    read position, via the one sanctioned removal pattern: a from-weights re-forward under
    `grafted_write` (`backend.recon`), NO hooks. Reads CS at the neuron-inclusive grain the consumer
    uses (`control.decision_anatomy`), and the internals for the selection invariant.

    Certifies (the three [172]-D1 binding requirements + the forecast tie):
      (A) ΔM CERTIFICATE       |M_post − M_base| <= `margin_floor` — the margin (the CS denominator)
                               did NOT drift; the fixed-σ forecast ΔM = 0 confirmed to the finite floor.
      (B) CS MOVED AS PREDICTED  ΔCS and Δpos_mass have the forecast SIGN and tie the closed form
                               (`pair['pred']`) within a σ-shift tolerance — CS moved because opposing
                               MASS moved, not the denominator. For a sham the forecast is 0 -> CS flat.
      (C) SELECTION INVARIANT   argmax (top) held AND bit-identity BELOW the edit surface — every write
                               component with layer < min(carrier layer) and the carrier layer's own
                               act are byte-identical (0.0e+00); the [161]/[169] L<=row certificate.
      (D) FAN CANCELLATION      (if `rs` given) the pair's per-carrier fixed-σ contributions ⟨r_s, w⟩
                               re-verify as +c/−c and the net as 0 to machine zero — "verified in the
                               fan itself, not assumed from construction."

    Returns a report dict with every number + the per-clause ok flags + `ok` (all clauses)."""
    backend = backend or _default_backend()
    if anatomy_fn is None:
        from .anatomy import decision_anatomy as anatomy_fn
    grafts = pair['grafts']
    edit_layer = min((int(g[0]) for g in grafts))
    grafted_write = _wb_from_optional_one('atlas_whitebox.harness.loop', 'grafted_write', extra='optional')
    lb, rfb, wb, ib = backend.recon(model, ids)
    A0 = anatomy_fn(model, ids, pos, backend=backend)
    M0 = float(A0['margin']['margin'])
    CS0 = float(A0['class_share'])
    top0 = int(A0['margin']['top'])
    pos_mass0 = CS0 * M0
    with grafted_write(model, grafts):
        lp, rfp, wp, ip = backend.recon(model, ids)
        A1 = anatomy_fn(model, ids, pos, backend=backend)
    M1 = float(A1['margin']['margin'])
    CS1 = float(A1['class_share'])
    top1 = int(A1['margin']['top'])
    pos_mass1 = CS1 * M1
    dM = M1 - M0
    dCS = CS1 - CS0
    d_pos_mass = pos_mass1 - pos_mass0
    pred = pair.get('pred', {})
    pred_dpm = float(pred.get('d_pos_mass', 0.0))
    ok_margin = bool(abs(dM) <= margin_floor)
    if abs(pred_dpm) <= 1e-12:
        rel_cs = abs(dCS) / max(abs(CS0), 1.0)
        ok_cs = bool(abs(dCS) <= cs_flat_tol or rel_cs <= cs_flat_tol)
    else:
        same_sign = (d_pos_mass > 0) == (pred_dpm > 0)
        rel = abs(d_pos_mass - pred_dpm) / abs(pred_dpm)
        ok_cs = bool(same_sign and dCS > 0 and (rel <= pos_rel_tol))
    below_keys = [k for k in wb if _key_layer(k) is not None and _key_layer(k) < edit_layer]
    below_diff = max((float(np.abs(np.asarray(wb[k], np.float64) - np.asarray(wp[k], np.float64)).max()) for k in below_keys), default=0.0)
    act_edit_diff = float(np.abs(np.asarray(ib[edit_layer]['act'], np.float64) - np.asarray(ip[edit_layer]['act'], np.float64)).max())
    mlp_key = ('mlp', edit_layer)
    injection_landed = float(np.abs(np.asarray(wb[mlp_key], np.float64) - np.asarray(wp[mlp_key], np.float64)).max())
    ok_sel = bool(top1 == top0 and below_diff == 0.0 and (act_edit_diff == 0.0) and (injection_landed > 0.0))
    fan = None
    if rs is not None:
        rs = np.asarray(rs, np.float64)
        w_a = np.asarray(pair['w_a'], np.float64)
        w_b = np.asarray(pair['w_b'], np.float64)
        ca, cb = (float(rs @ w_a), float(rs @ w_b))
        net_proj = float(rs @ (w_a + w_b))
        ea = abs(ca - float(pred.get('contrib_a', 0.0)))
        eb = abs(cb - float(pred.get('contrib_b', 0.0)))
        fan = dict(contrib_a=ca, contrib_b=cb, net_proj=net_proj, err_a=ea, err_b=eb, ok=bool(ea <= 1e-12 and eb <= 1e-12 and (abs(net_proj) <= 1e-11)))
    ok = bool(ok_margin and ok_cs and ok_sel and (fan is None or fan['ok']))
    return dict(edit_layer=edit_layer, M_base=M0, M_post=M1, dM=dM, margin_floor=float(margin_floor), CS_base=CS0, CS_post=CS1, dCS=dCS, pos_mass_base=pos_mass0, pos_mass_post=pos_mass1, d_pos_mass=d_pos_mass, pred_d_pos_mass=pred_dpm, top_base=top0, top_post=top1, below_diff=below_diff, act_edit_diff=act_edit_diff, injection_landed=injection_landed, fan=fan, ok_margin=ok_margin, ok_cs=ok_cs, ok_selection=ok_sel, ok=ok)
