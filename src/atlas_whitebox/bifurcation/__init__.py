"""bifurcation/ — the 1-D landscape-spectrum / bifurcation readers (atom-swarm lift).

The bifurcation/landscape drawer promoted from the atom-swarm run (`ATLAS-SCRATCHPAD/canon-parallels/swarm/`,
agent-built + machine-zero-gated + adversarially re-verified). NATIVE reads (recompute from the weights; no hook —
docs/ATLAS_TOOLS.md), the 1-D correction-map family `construct/dynamics.derive_stability` lacked (it fits ONE
endpoint slope → one fixed point; a bistable landscape's unstable separatrix and the m==1 marginal class are averaged
away):

  - fixed_point_spectrum — EVERY interior fixed point AND the unstable separatrix of a from-weights correction map,
                           each by its exact multiplier m* = decay + corr'(x*) (`swarm/separatrix-spectrum/`).
  - loop_multiplier      — the per-pass LOCAL map multiplier m = decay + (controller_multiplier − 1), the eigenvalue
                           whose crossings ARE the bifurcations: m→1 the saddle-node fold (`saddle-node-fold`,
                           `hysteresis-latch`, `critical-slowing`), m==1 the neutral/line-attractor mode
                           (`line-attractor-neutral-mode`).
  - unstable_mode / predict_winner — the 2-D winner-take-all basin selector: the runaway eigenvector of decay·I + J
                           (`feedback.loop_jacobian`) + the winner predicted before the recurrence is rolled
                           (`swarm/wta-basin-select/`).

Gate: `--bifurcation-check` (`check_bifurcation`) re-plants each atom's ground truth and reads it exact (plant → read
→ residual-0 + a null), the same discipline as `--dynamics-check`/`--feedback-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .fixed_point_spectrum import fixed_point_spectrum, loop_multiplier, unstable_mode, predict_winner
__all__ = ['fixed_point_spectrum', 'loop_multiplier', 'unstable_mode', 'predict_winner', 'check_bifurcation']

def check_bifurcation():
    """The bifurcation/ drawer establishment-tie — the 1-D landscape spectrum + the local-map multiplier + the WTA
    basin selector, each re-planted on frozen tiny GPT-2s and read exact (the atom-swarm bifurcation/landscape
    breadboards as the answer key). Six headlines, one plant→read→residual-0(+null) per atom: (1) fixed_point_spectrum
    resolves the bistable THREE-root separatrix (roots == an independent recon bisection, m* == the weights-read
    loop_multiplier), one root for the monostable, [] for the flat plant; (2) the SADDLE-NODE fold located by the
    multiplier m→1 (== a finite difference of the recon map), the tangent drive births/annihilates the fixed-point
    pair, the restoring null never folds; (3) the HYSTERESIS latch — two folds at m→1, path-dependence (two settled
    states at one drive), the monostable single-valued; (4) CRITICAL SLOWING — the trajectory's geometric contraction
    ratio == the weights-read multiplier, the near-marginal fold node relaxes slower than the saturated node, the
    monostable never folds; (5) the LINE-ATTRACTOR neutral mode — the closed-form leak-cancel gain drives m == 1
    EXACTLY (held ≠ leaked ≠ blown); (6) WINNER-TAKE-ALL — the closed-form loop Jacobian == FD, a positive circuit
    with an antisymmetric runaway mode, the winner predicted from eig + the initial margin matches the settled winner,
    both nulls (co-excitation / no coupling) hold."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2 import GPT2, gelu_new_prime
    from ..backends import norm_sigma, norm_jacobian
    from ..readers import neuron_controller, controller_u
    from ..construct.basis import orthonormal_1ortho
    from ..construct.dynamics import recurrence_run, basin_share
    from ..feedback import loop_jacobian, loop_product, loop_eigs
    from .fixed_point_spectrum import fixed_point_spectrum, loop_multiplier, unstable_mode, predict_winner
    from . import _breadboard as bb
    be = GPT2
    print('=== bifurcation gate: the landscape spectrum + the local multiplier + the WTA basin selector, planted + read exact (no download) ===\n')
    ok = True

    def _recon_max(model, ids):
        with torch.no_grad():
            mlog = model(torch.tensor([ids])).logits[0].double().numpy()
        return float(np.abs(mlog - np.asarray(be.recon(model, ids)[0], np.float64)).max())

    def _match(a, b):
        if not a:
            return 0.0
        return max((min((abs(r - q) for q in b)) for r in a)) if b else float('inf')
    model, sd, cd, bd = bb.sep_build_landscape(gain=2.0, setpoint=-0.5, threshold=1.0, bistable=True)
    cf = bb.sep_correction_fn(model, sd, cd, bd, backend=be)
    r_recon = 0.0
    for xchk in (2.0, 7.0):
        cf(xchk)
        r_recon = max(r_recon, _recon_max(model, [bb.SEP_DEV]))
    spec = fixed_point_spectrum(cf, bb.SEP_DECAY, bb.SEP_BRACKET, n_grid=200, bisect_iters=70)
    roots = [r['x_star'] for r in spec]
    indep = bb.sep_independent_roots(cf, bb.SEP_DECAY, bb.SEP_BRACKET)
    r_root = _match(roots, indep)
    r_mult = 0.0
    for r in spec:
        x, pre = bb.sep_operating_point(model, r['x_star'], sd, bd, backend=be)
        m_w = loop_multiplier(model, bb.SEP_LAYER, bb.SEP_N, x, pre, decay=bb.SEP_DECAY, backend=be)
        r_mult = max(r_mult, abs(r['multiplier'] - m_w))
    mults = [r['multiplier'] for r in spec]
    three = len(spec) == 3 and mults[0] < 1.0 and (mults[1] > 1.0) and (mults[2] < 1.0) and ([r['attractor'] for r in spec] == [True, False, True])
    mm, ms2, mc2, mb2 = bb.sep_build_landscape(gain=0.5, setpoint=5.0, threshold=1.0, bistable=False)
    mspec = fixed_point_spectrum(bb.sep_correction_fn(mm, ms2, mc2, mb2, backend=be), bb.SEP_DECAY, bb.SEP_BRACKET, n_grid=200, bisect_iters=70)
    mono_ok = len(mspec) == 1 and mspec[0]['attractor'] and (mspec[0]['multiplier'] < 1.0)
    zm, zs2, zc2, zb2 = bb.sep_build_landscape(gain=0.0, setpoint=-0.5, threshold=1.0, bistable=True)
    zspec = fixed_point_spectrum(bb.sep_correction_fn(zm, zs2, zc2, zb2, backend=be), bb.SEP_DECAY, bb.SEP_BRACKET, n_grid=200, bisect_iters=70)
    broken_ok = len(zspec) == 0
    s1 = r_recon < 1e-09 and r_root < 1e-09 and (r_mult < 1e-06) and three and mono_ok and broken_ok
    ok = ok and s1
    print(f"  (1) fixed-point spectrum: recon {r_recon:.0e} ; roots==indep {r_root:.0e} ; m*==weights {r_mult:.0e} ; 3-root separatrix {three} ; null mono {mono_ok}/flat {broken_ok}   {('OK' if s1 else 'FAIL')}")
    model, sd, bd = bb.sn_build(bistable=True)

    def sn_m(mdl, s):
        _d, x, pre = bb.sn_read_at(mdl, sd, bd, s, backend=be)
        return loop_multiplier(mdl, bb.SN_LAYER, bb.SN_N, x, pre, decay=bb.SN_DECAY, backend=be)
    r_recon = 0.0
    for s in (-6.0, -1.0, 0.5):
        bb.sn_read_at(model, sd, bd, s, backend=be)
        r_recon = max(r_recon, _recon_max(model, [bb.SN_DEV]))
    r_mfd = 0.0
    for s in (-3.0, -1.5, -0.4, 0.5):
        h = 1e-05
        dp = bb.sn_read_at(model, sd, bd, s + h, backend=be)[0]
        dm = bb.sn_read_at(model, sd, bd, s - h, backend=be)[0]
        r_mfd = max(r_mfd, abs(sn_m(model, s) - (bb.SN_DECAY + (dp - dm) / (2.0 * h))))
    s_star = bb.bisect(lambda s: sn_m(model, s) - 1.0, -2.5, 0.0)
    d_m1 = abs(sn_m(model, s_star) - 1.0)
    h_star = -bb.sn_read_at(model, sd, bd, s_star, backend=be)[0]
    lg = np.linspace(s_star - 1.5, s_star + 1.5, 600)
    dlg = np.array([bb.sn_read_at(model, sd, bd, s, backend=be)[0] for s in lg])
    n_below = len(bb.sn_interior_fps(lg, dlg, h_star - 0.03))
    n_above = len(bb.sn_interior_fps(lg, dlg, h_star + 0.03))
    mn, sn_, bn = bb.sn_build(bistable=False)
    grid_n = np.linspace(-9.0, 9.0, 700)
    dn = np.array([bb.sn_read_at(mn, sn_, bn, s, backend=be)[0] for s in grid_n])
    null_one = all((len(bb.sn_interior_fps(grid_n, dn, h)) == 1 for h in (0.0, 0.3, 0.6)))
    null_stable = all((-1.0 < sn_m(mn, bb.sn_interior_fps(grid_n, dn, h)[0]) < 1.0 for h in (0.0, 0.3, 0.6)))
    s2 = r_recon < 1e-09 and r_mfd < 1e-06 and (d_m1 < 1e-06) and (n_below == 2) and (n_above == 0) and null_one and null_stable
    ok = ok and s2
    print(f"  (2) saddle-node fold: recon {r_recon:.0e} ; m==FD {r_mfd:.0e} ; |m(s*)−1| {d_m1:.0e} ; birth/annihil {n_below}→{n_above} ; null 1-FP/no-fold {null_one and null_stable}   {('OK' if s2 else 'FAIL')}")
    dirs = [np.asarray(v, np.float64) for v in orthonormal_1ortho(bb.HY_D, 2, seeds=[1, 2])]
    sd, bd = (dirs[0], dirs[1])
    model = bb.hy_build(sd, bd, bistable=True)

    def hy_m(mdl, a):
        x, pre = bb.hy_operating_point(mdl, a, sd, bd, backend=be)
        return loop_multiplier(mdl, bb.HY_LAYER, bb.HY_N, x, pre, decay=bb.HY_DECAY, backend=be)
    bb.hy_set_state(model, 1.0, sd, bd)
    r_recon = _recon_max(model, [bb.HY_DEV])
    r_mfd = 0.0
    for a in np.linspace(-6.0, 6.0, 9):
        h = 1e-05
        fd = bb.HY_DECAY + (bb.hy_corr_net(model, a + h, sd, bd) - bb.hy_corr_net(model, a - h, sd, bd)) / (2.0 * h)
        r_mfd = max(r_mfd, abs(hy_m(model, a) - fd))
    a_grid = np.linspace(-15.0, 15.0, 81)
    mv = [hy_m(model, a) - 1.0 for a in a_grid]
    brackets = [(a_grid[i], a_grid[i + 1]) for i in range(len(a_grid) - 1) if mv[i] * mv[i + 1] < 0.0]
    a_folds = sorted((bb.bisect(lambda a: hy_m(model, a) - 1.0, lo, hi) for lo, hi in brackets))
    tang = max((abs(hy_m(model, a) - 1.0) for a in a_folds)) if a_folds else 1.0
    h_folds = [bb.hy_h_of_a(model, a, sd, bd) for a in a_folds]
    fpres = max((abs(bb.HY_DECAY * a + bb.hy_corr_net(model, a, sd, bd) + hf - a) for a, hf in zip(a_folds, h_folds))) if a_folds else 1.0
    h_mid = 0.5 * (max(h_folds) + min(h_folds)) if len(h_folds) == 2 else 0.0
    lo_state = bb.hy_settle(model, -15.0, h_mid, sd, bd, n=400)
    hi_state = bb.hy_settle(model, +15.0, h_mid, sd, bd, n=400)
    r_lo = abs(bb.HY_DECAY * lo_state + bb.hy_corr_net(model, lo_state, sd, bd) + h_mid - lo_state)
    r_hi = abs(bb.HY_DECAY * hi_state + bb.hy_corr_net(model, hi_state, sd, bd) + h_mid - hi_state)
    split = abs(hi_state - lo_state)
    m0 = bb.hy_build(sd, bd, bistable=False)
    a_scan = np.linspace(-15.0, 15.0, 61)
    mv0 = [hy_m(m0, a) - 1.0 for a in a_scan]
    n_null_folds = sum((1 for i in range(len(a_scan) - 1) if mv0[i] * mv0[i + 1] < 0.0))
    null_split = abs(bb.hy_settle(m0, +15.0, h_mid, sd, bd, n=250) - bb.hy_settle(m0, -15.0, h_mid, sd, bd, n=250))
    s3 = r_recon < 1e-09 and r_mfd < 1e-06 and (len(a_folds) == 2) and (tang < 1e-09) and (fpres < 1e-09) and (split > 1.0) and (max(r_lo, r_hi) < 1e-09) and (n_null_folds == 0) and (null_split < 1e-06)
    ok = ok and s3
    print(f"  (3) hysteresis latch: recon {r_recon:.0e} ; m==FD {r_mfd:.0e} ; 2 folds |m−1| {tang:.0e} ; memory split {split:.2f} (resid {max(r_lo, r_hi):.0e}) ; null 0-fold/no-mem {n_null_folds == 0 and null_split < 1e-06}   {('OK' if s3 else 'FAIL')}")
    model, dS, dBG, base = bb.cs_build(bistable=True)
    OFFSET, TOL = (0.001, 1e-08)

    def cs_m(mdl, dS_, dBG_, a):
        x, pre = bb.cs_operating_point(mdl, dS_, dBG_, a, backend=be)
        return loop_multiplier(mdl, bb.CS_LAYER, bb.CS_J, x, pre, decay=bb.CS_DECAY, backend=be)
    bb.cs_set_drive(model, base, dS, -1.0)
    bb.cs_set_state(model, dS, dBG, 0.0)
    r_recon = _recon_max(model, [bb.CS_DEV])
    fps = bb.cs_fixed_points(model, dS, dBG, n=700)
    fp_m = [(a, cs_m(model, dS, dBG, a)) for a in fps]
    stable = [(a, m) for a, m in fp_m if abs(m) < 1.0]
    a_fold, m_fold = max(stable, key=lambda t: t[1])
    a_sat, m_sat = min(stable, key=lambda t: t[1])
    x, pre = bb.cs_operating_point(model, dS, dBG, a_fold, backend=be)
    k = neuron_controller(model, bb.CS_LAYER, bb.CS_J, backend=be)
    sig = norm_sigma(x, True, 1e-05)
    u_id = abs(float(controller_u(k, float(x @ k['ghat']), sig)) - float(pre[bb.CS_J]))
    r_mfd = abs(m_fold - (bb.CS_DECAY + (bb.cs_corr(model, dS, dBG, a_fold + 1e-05) - bb.cs_corr(model, dS, dBG, a_fold - 1e-05)) / 2e-05))
    traj = bb.cs_settle(model, dS, dBG, a_fold + OFFSET, n=400)
    dev = traj - a_fold
    band = [i for i in range(len(dev) - 1) if 1e-09 < abs(dev[i]) < 0.5 * OFFSET]
    ratio = dev[band[-1] + 1] / dev[band[-1]] if band else float('nan')
    ratio_err = abs(ratio - m_fold)
    st_fold = bb.cs_steps_to_tol(traj, a_fold, TOL)
    st_sat = bb.cs_steps_to_tol(bb.cs_settle(model, dS, dBG, a_sat + OFFSET, n=400), a_sat, TOL)
    slowing = m_fold > m_sat and (st_fold is not None and st_sat is not None and (st_fold > st_sat))
    mono, dS2, dBG2, base2 = bb.cs_build(bistable=False, gain=bb.CS_GAIN_MONO)
    mono_ok = True
    for h in (-1.0, 0.0, 1.0):
        bb.cs_set_drive(mono, base2, dS2, h)
        a0 = bb.bisect(lambda a: bb.cs_Fmap(mono, dS2, dBG2, a) - a, -16.0, 16.0)
        stn = bb.cs_steps_to_tol(bb.cs_settle(mono, dS2, dBG2, a0 + OFFSET, n=400), a0, TOL)
        mono_ok = mono_ok and abs(cs_m(mono, dS2, dBG2, a0)) < 1.0 and (stn is not None) and (stn < 120)
    s4 = r_recon < 1e-09 and u_id < 1e-12 and (r_mfd < 1e-06) and (ratio_err < 0.0001) and slowing and mono_ok
    ok = ok and s4
    print(f"  (4) critical slowing: recon {r_recon:.0e} ; u-identity {u_id:.0e} ; m==FD {r_mfd:.0e} ; ratio==m {ratio_err:.0e} ; fold({m_fold:.3f}) slows>sat({m_sat:.3f}) {slowing} ; null no-fold {mono_ok}   {('OK' if s4 else 'FAIL')}")
    dhat, bg = [np.asarray(v, np.float64) for v in orthonormal_1ortho(bb.LA_D, 2, seeds=[1, 2])]
    m0 = bb.la_build(dhat, bg, write_gain=1.0, threshold=0.0)
    r0 = _recon_max(m0, [bb.LA_DEV])
    k0 = neuron_controller(m0, bb.LA_LAYER, bb.LA_NEU, backend=be)
    x_op, _pre0, sigma, a_op = bb.la_operating_point(m0, k0['ghat'], backend=be)
    G = float(k0['read_col'] @ (norm_jacobian(x_op, np.ones(bb.LA_D), True, bb.LA_EPS) @ k0['ghat']))
    fprime = float(gelu_new_prime(float(controller_u(k0, a_op, sigma))))
    k_write_star = (1.0 - bb.LA_DECAY) / (fprime * k0['k_read'] * G)
    write_gain_star = k_write_star / float(dhat @ k0['ghat'])
    model = bb.la_build(dhat, bg, write_gain=write_gain_star, threshold=0.0)
    r1 = _recon_max(model, [bb.LA_DEV])
    k = neuron_controller(model, bb.LA_LAYER, bb.LA_NEU, backend=be)
    x_op, pre, sigma, a_op = bb.la_operating_point(model, k['ghat'], backend=be)
    m_recur = loop_multiplier(model, bb.LA_LAYER, bb.LA_NEU, x_op, pre, decay=bb.LA_DECAY, backend=be)
    mw = bb.la_mlp_write_fn(model)
    corr = lambda s: float(mw(s * k['ghat'] + x_op) @ k['ghat'])
    hh = 1e-06
    r_mfd = abs(m_recur - (bb.LA_DECAY + (corr(hh) - corr(-hh)) / (2.0 * hh)))
    corr0 = corr(0.0)
    settled0 = recurrence_run(corr, 0.0, n_ticks=bb.LA_NTICKS, clip=None, decay=bb.LA_DECAY)[-1]

    def la_ratios(mdl):
        mw2 = bb.la_mlp_write_fn(mdl)
        xx, pp, _s, _a = bb.la_operating_point(mdl, k['ghat'], backend=be)
        c = lambda s: float(mw2(s * k['ghat'] + xx) @ k['ghat'])
        m = loop_multiplier(mdl, bb.LA_LAYER, bb.LA_NEU, xx, pp, decay=bb.LA_DECAY, backend=be)
        return (m, [recurrence_run(c, s0, n_ticks=bb.LA_NTICKS, clip=None, decay=bb.LA_DECAY)[-1] / s0 for s0 in (0.001, 0.0001, 1e-05)])
    m_neu, r_neu = la_ratios(model)
    m_dmp, r_dmp = la_ratios(bb.la_build(dhat, bg, write_gain=write_gain_star * 0.8, threshold=0.0))
    m_exp, r_exp = la_ratios(bb.la_build(dhat, bg, write_gain=write_gain_star * 1.2, threshold=0.0))
    held = max((abs(r - 1.0) for r in r_neu))
    leaked = max(r_dmp)
    blew = min(r_exp)
    s5 = r0 < 1e-09 and r1 < 1e-09 and (r_mfd < 1e-06) and (abs(m_recur - 1.0) < 1e-12) and (abs(corr0) < 1e-12) and (abs(settled0) < 1e-12) and (m_dmp < 0.95) and (m_exp > 1.05) and (held < 0.05) and (leaked < 0.1) and (blew > 5.0)
    ok = ok and s5
    print(f"  (5) line-attractor neutral mode: recon {max(r0, r1):.0e} ; m==FD {r_mfd:.0e} ; |m−1| {abs(m_recur - 1.0):.0e} ; held {held:.0e}/leak {leaked:.3f}/blow {blew:.1f} (m={m_dmp:.3f}/{m_neu:.3f}/{m_exp:.3f})   {('OK' if s5 else 'FAIL')}")
    dirs = [np.asarray(v, np.float64) for v in orthonormal_1ortho(bb.WTA_D, 3, seeds=[1, 2, 3])]
    dirAB = np.stack([dirs[bb.WTA_A], dirs[bb.WTA_B]])
    g, thresh, C, decay, clip, nt = (1.0, -0.5, float(np.sqrt(bb.WTA_D)), 1.0, (-8.0, 8.0), 40)
    vals = [0.5, 1.5, 2.5]
    model = bb.wta_build(dirs, g, sgn=-1.0, thresh=thresh, C=C)
    bb.wta_set_state(model, 1.0, 1.0, dirs, C)
    r_recon = _recon_max(model, [bb.WTA_DEV])
    a_star, b_star = bb.wta_settle(model, 2.0, 2.0, dirs, C, decay, clip, 60)
    fixed = (a_star, b_star)
    Jw, xw, prew = bb.wta_read_J_at(model, a_star, dirs, C, dirAB, backend=be)
    r_J = float(np.abs(Jw - bb.wta_fd_jacobian(model, [dirs[bb.WTA_A], dirs[bb.WTA_B]], xw)).max())
    Pi = loop_product(Jw)
    eigs = loop_eigs(Jw, decay=decay)
    _lam, vu = unstable_mode(Jw, decay)
    anti = bb.wta_antisymmetry(vu)
    g2 = Pi > 1e-09 and float(np.max(np.abs(eigs))) > 1.0 and (anti > 0.99)

    def settled_winner(sab):
        return 0 if sab[0] > sab[1] else 1

    def single_winner(sab):
        return min(sab) <= clip[0] + 0.5 and max(sab) > clip[0] + 0.5
    share_A = basin_share(lambda t: bb.wta_settle(model, 2.0 + t, 2.0 - t, dirs, C, decay, clip, nt), lambda sab: settled_winner(sab) == 0, lo=-1.5, hi=1.5, n=6)
    share_single = basin_share(lambda t: bb.wta_settle(model, 2.0 + t, 2.0 - t, dirs, C, decay, clip, nt), single_winner, lo=-1.5, hi=1.5, n=6)
    g3 = 0.0 < share_A < 1.0 and share_single > 0.99
    total = matched = 0
    for a0 in vals:
        for b0 in vals:
            if a0 == b0:
                continue
            total += 1
            matched += int(predict_winner(Jw, decay, [a0, b0], fixed) == settled_winner(bb.wta_settle(model, a0, b0, dirs, C, decay, clip, nt)))
    g4 = matched == total

    def _single_count(mdl):
        return sum((int(single_winner(bb.wta_settle(mdl, a0, b0, dirs, C, decay, clip, nt))) for a0 in vals for b0 in vals if a0 != b0))
    model_co = bb.wta_build(dirs, g, sgn=+1.0, thresh=thresh, C=C)
    Jco = bb.wta_read_J_at(model_co, a_star, dirs, C, dirAB, backend=be)[0]
    _lc, vu_co = unstable_mode(Jco, decay)
    null_a = loop_product(Jco) > 1e-09 and bb.wta_antisymmetry(vu_co) < -0.99 and (_single_count(model_co) == 0)
    model0 = bb.wta_build(dirs, 0.0, sgn=-1.0, thresh=thresh, C=C)
    J0 = bb.wta_read_J_at(model0, a_star, dirs, C, dirAB, backend=be)[0]
    null_b = max(abs(J0[0, 1]), abs(J0[1, 0])) < 1e-12 and abs(loop_product(J0)) < 1e-12 and (_single_count(model0) == 0)
    s6 = r_recon < 1e-09 and r_J < 1e-06 and g2 and g3 and g4 and null_a and null_b
    ok = ok and s6
    print(f"  (6) winner-take-all: recon {r_recon:.0e} ; closed J==FD {r_J:.0e} ; Π {Pi:+.3f}>0 antisym {anti:+.2f} ; 2 basins/pred==settled {matched}/{total} ; null co-exc/no-coup {null_a and null_b}   {('OK' if s6 else 'FAIL')}")
    print(f"\n  -> bifurcation gate: {('PASS' if ok else 'FAIL')}")
    return ok
