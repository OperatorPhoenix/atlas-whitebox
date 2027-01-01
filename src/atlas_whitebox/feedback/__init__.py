"""feedback/ — the MLP feedback-controller readers (atom-swarm lift).

Two from-weights readers extending the A19/A20 controller family, promoted from the atom-swarm run
(`ATLAS-SCRATCHPAD/canon-parallels/swarm/`, agent-built + machine-zero-gated + adversarially re-verified). NATIVE
reads (recompute from the weights; no hook — docs/ATLAS_TOOLS.md):

  - loop_jacobian — the k×k CROSS-NEURON loop Jacobian of the MLP correction map (+ `loop_eigs` / `loop_product`):
                    the off-diagonal generalization of A20 `mlp_layer_gain` (the diagonal ties A20 machine-zero),
                    with Thomas' signed feedback-circuit indicator Π = J[0,1]·J[1,0] (positive/negative circuit).
                    At k=3 it reads the n=3 cyclic ring's complex eigen-pair (the repressilator; one real + a
                    rotation no 2-neuron loop can express — sub-check (4), `swarm/loop3-repressilator-spectrum/`).
  - erase_ratio  — the per-pass ERASE LEVEL e′ of a damper neuron (the −⅓-per-pass consumption calibration),
                    DISTINCT from A19's slope multiplier; e′_closed == the recon's own isolated-write erase fraction.
  - swiglu_loop_jacobian / swiglu_erase_ratio — the SwiGLU (llama) analogs (act_j = silu(g_j)·u_j, the PRODUCT of
                    two read paths — the response derivative carries TWO terms, not the GELU's single f'(pre)); the
                    diagonal ties A20 `swiglu_layer_gain`, e′ ties the isolated-write fraction (`swarm/swiglu-feedback/`).

Gate: `--feedback-check` (`check_feedback`) re-plants the breadboard ground truth and reads each exact
(plant → read → residual-0), the same discipline as `--controller-check`/`--dynamics-check`.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
from .loop_jacobian import loop_jacobian, loop_eigs, loop_product
from .erase_ratio import erase_ratio
from .swiglu import swiglu_loop_jacobian, swiglu_erase_ratio
__all__ = ['loop_jacobian', 'loop_eigs', 'loop_product', 'erase_ratio', 'swiglu_loop_jacobian', 'swiglu_erase_ratio', 'check_feedback']

def check_feedback():
    """The feedback/ drawer establishment-tie — the cross-neuron loop Jacobian + the per-pass erase ratio, re-planted
    on frozen tiny GPT-2s and read exact (the atom-swarm `loop-jacobian-2x2` + `erase-ratio` breadboards as the answer
    key). Four headlines, each a plant→read→residual-0 (no download): (1) the LOOP JACOBIAN — over a positive circuit,
    a negative circuit, and a broken (uncoupled) plant: recon==model, the closed-form J == the finite-difference
    Jacobian of the recon's own MLP-write map, the diagonal == A20 `mlp_layer_gain`, the negative circuit reports a
    loop (Π<0) while the broken plant's off-diagonal is exactly 0 (Π=0) with the diagonal invariant; (2) the ERASE
    RATIO — the self-eraser's closed-form e′ == the recon's own erase fraction Δw_j·ĝ/a (machine-zero), a write_gain
    sweep holds the identity at every dose, a closed-form solve lands e′ exactly on −⅓, and the controls hold (an
    amplifier reads e′>0, an outward write reads e′=0 — both gate, neither self-erases); (3) the SwiGLU (llama)
    analogs — `swiglu_loop_jacobian` == the FD Jacobian of the recon's own SwiGLU write map (act = silu(gate)·up), its
    diagonal == A20 `swiglu_layer_gain`, negative circuit Π<0 / broken off-diag exactly 0, and `swiglu_erase_ratio`
    e′ == the recon's isolated-write fraction (damper<0 / amplifier>0 / outward=0, solve→−⅓); (4) the loop3
    REPRESSILATOR — the n=3 cyclic inhibitory ring read by `loop_jacobian` at k=3: J==FD, diag==A20, the ring's
    eigen-spectrum has a COMPLEX PAIR (|eig|==the closed-form √(δ²+δc+c²) modulus) with a Hopf crossing (unstable
    |λ|>1, stable |λ|<1) while the broken chain is purely REAL — the rotation no 2-neuron loop can carry."""
    import numpy as np
    torch = _wb_import_optional('torch', extra='torch')
    from ..backends.gpt2 import GPT2
    from ..readers import mlp_layer_gain
    from .loop_jacobian import loop_jacobian, loop_product
    from .erase_ratio import erase_ratio
    from ._breadboard import build_jacobian, jac_operating_point, fd_jacobian, JAC_D, JAC_LAYER, JAC_A, JAC_B, JAC_DEV, build_eraser, measured_ratio, ER_L, ER_J, ER_DEV, ER_POS
    from ..construct.basis import orthonormal_1ortho
    be = GPT2
    print('=== feedback gate: the loop Jacobian + the per-pass erase ratio, planted + read exact (no download) ===\n')
    ok = True
    dirs = [np.asarray(v, np.float64) for v in orthonormal_1ortho(JAC_D, 3, seeds=[1, 2, 3])]
    dirAB = np.stack([dirs[JAC_A], dirs[JAC_B]])
    s_A = s_B = 0.4
    thresh = -0.5
    C = float(np.sqrt(JAC_D))
    worst_recon = worst_fd = worst_a20 = 0.0
    J_by = {}
    for name, gAB, gBA in (('pos', +0.6, +0.6), ('neg', +0.6, -0.6), ('null', 0.0, 0.0)):
        model = build_jacobian(dirs, s_A, s_B, gAB, gBA, thresh, C)
        with torch.no_grad():
            mlog = model(torch.tensor([[JAC_DEV]])).logits[0].double().numpy()
        worst_recon = max(worst_recon, float(np.abs(mlog - np.asarray(be.recon(model, [JAC_DEV])[0], np.float64)).max()))
        x, pre = jac_operating_point(model)
        J = loop_jacobian(model, JAC_LAYER, dirAB, x, pre, backend=be)
        worst_fd = max(worst_fd, float(np.abs(J - fd_jacobian(model, dirs[:2], x)).max()))
        a20 = np.array([mlp_layer_gain(model, JAC_LAYER, dirs[i], x, pre) for i in (JAC_A, JAC_B)])
        worst_a20 = max(worst_a20, float(np.abs(np.diag(J) - a20).max()))
        J_by[name] = J
    Pi_neg = loop_product(J_by['neg'])
    off_null = float(max(abs(J_by['null'][0, 1]), abs(J_by['null'][1, 0])))
    diag_inv = float(np.abs(np.diag(J_by['pos']) - np.diag(J_by['null'])).max())
    a1 = worst_recon < 1e-09 and worst_fd < 1e-06 and (worst_a20 < 1e-09) and (Pi_neg < -1e-06) and (off_null < 1e-12) and (abs(loop_product(J_by['null'])) < 1e-12) and (diag_inv < 1e-12)
    ok = ok and a1
    print(f"  (1) loop Jacobian: recon {worst_recon:.0e} ; closed==FD {worst_fd:.0e} ; diag==A20 {worst_a20:.0e} ; neg-circuit Π {Pi_neg:+.3f}<0 ; null off-diag {off_null:.0e} ; diag-invariant {diag_inv:.0e}   {('OK' if a1 else 'FAIL')}")

    def _egate(model, ghat):
        r = erase_ratio(model, ER_L, ER_J, [ER_DEV], ER_POS, backend=be)
        return (r, abs(r['e_prime'] - measured_ratio(model, [ER_DEV], ghat, r['a'])))
    md, gd = build_eraser(write_gain=-0.09)
    rd, damper_gate = _egate(md, gd)
    worst_sweep = 0.0
    for wg in (-0.3, -0.09, -0.02, 0.05, 0.2):
        m, gh = build_eraser(write_gain=wg)
        _r, dd = _egate(m, gh)
        worst_sweep = max(worst_sweep, dd)
    m0, gh0 = build_eraser(write_gain=-1.0)
    r0, _ = _egate(m0, gh0)
    wg_star = -1.0 / 3.0 * r0['a'] / r0['f_u']
    mc, ghc = build_eraser(write_gain=wg_star)
    rc, _ = _egate(mc, ghc)
    e_meas_c = measured_ratio(mc, [ER_DEV], ghc, rc['a'])
    ma, gha = build_eraser(write_gain=+0.2)
    ra, amp_gate = _egate(ma, gha)
    mb, ghb = build_eraser(write_gain=-0.5, write_dir_idx=2)
    rb, out_gate = _egate(mb, ghb)
    a2 = damper_gate < 1e-09 and worst_sweep < 1e-09 and (amp_gate < 1e-09) and (out_gate < 1e-09) and (rd['e_prime'] < -1e-09) and (ra['e_prime'] > 1e-09) and (abs(rb['e_prime']) < 1e-09) and (abs(e_meas_c + 1.0 / 3.0) < 1e-09)
    ok = ok and a2
    print(f"  (2) erase ratio: damper e′={rd['e_prime']:+.4f}(gate {damper_gate:.0e}, ERASE) ; sweep worst {worst_sweep:.0e} ; solve→−⅓ e′={e_meas_c:+.5f} ; amp e′={ra['e_prime']:+.3f}>0 ; outward e′={rb['e_prime']:+.0e}=0   {('OK' if a2 else 'FAIL')}")
    from ..readers import swiglu_layer_gain
    from ..backends.llama import LLAMA
    from .swiglu import swiglu_loop_jacobian, swiglu_erase_ratio
    from ._breadboard_swiglu import build_swiglu_loop, fd_swiglu_jacobian, sw_operating_x, sw_substrate_gate, build_swiglu_eraser, measured_swiglu_erase, SW_LAYER, SW_DEV, SW_POS, SW_RECON_TOL
    sw_recon = sw_fd = sw_diag = 0.0
    Jsw = {}
    for name, gAB, gBA in (('pos', +0.7, +0.7), ('neg', +0.7, -0.7), ('null', 0.0, 0.0)):
        model, dAB = build_swiglu_loop(0.5, 0.5, gAB, gBA)
        sw_recon = max(sw_recon, sw_substrate_gate(model))
        x = sw_operating_x(model)
        J = swiglu_loop_jacobian(model, SW_LAYER, dAB, x, backend=LLAMA)
        sw_fd = max(sw_fd, float(np.abs(J - fd_swiglu_jacobian(model, SW_LAYER, dAB, x)).max()))
        a20 = np.array([swiglu_layer_gain(model, SW_LAYER, dAB[i], x, backend=LLAMA) for i in (0, 1)])
        sw_diag = max(sw_diag, float(np.abs(np.diag(J) - a20).max()))
        Jsw[name] = J
    Pi_neg_sw = loop_product(Jsw['neg'])
    off_null_sw = float(max(abs(Jsw['null'][0, 1]), abs(Jsw['null'][1, 0])))
    diag_inv_sw = float(np.abs(np.diag(Jsw['pos']) - np.diag(Jsw['null'])).max())

    def _swgate(model, ghat):
        r = swiglu_erase_ratio(model, SW_LAYER, 0, [SW_DEV], SW_POS, backend=LLAMA)
        return (r, abs(r['e_prime'] - measured_swiglu_erase(model, SW_LAYER, 0, ghat, r['a'])))
    mds, ghds = build_swiglu_eraser(-0.3)
    rds, sw_damper = _swgate(mds, ghds)
    sw_sweep = 0.0
    for wg in (-0.5, -0.2, -0.05, 0.1, 0.3):
        m, gh = build_swiglu_eraser(wg)
        _r, dd = _swgate(m, gh)
        sw_sweep = max(sw_sweep, dd)
    m0s, gh0s = build_swiglu_eraser(-1.0)
    r0s, _ = _swgate(m0s, gh0s)
    mcs, ghcs = build_swiglu_eraser(-1.0 / 3.0 * r0s['a'] / r0s['act_j'])
    rcs, _ = _swgate(mcs, ghcs)
    e_meas_cs = measured_swiglu_erase(mcs, SW_LAYER, 0, ghcs, rcs['a'])
    mas, ghas = build_swiglu_eraser(+0.3)
    ras, sw_amp = _swgate(mas, ghas)
    mbs, ghbs = build_swiglu_eraser(-0.5, write_dir_idx=2)
    rbs, sw_out = _swgate(mbs, ghbs)
    a3 = sw_recon < SW_RECON_TOL and sw_fd < 1e-06 and (sw_diag < 1e-09) and (Pi_neg_sw < -1e-06) and (off_null_sw < 1e-12) and (diag_inv_sw < 1e-12) and (sw_damper < 1e-09) and (sw_sweep < 1e-09) and (sw_amp < 1e-09) and (sw_out < 1e-09) and (rds['e_prime'] < -1e-09) and (ras['e_prime'] > 1e-09) and (abs(rbs['e_prime']) < 1e-09) and (abs(e_meas_cs + 1.0 / 3.0) < 1e-09)
    ok = ok and a3
    print(f"  (3) SwiGLU loop+erase (llama): recon {sw_recon:.0e}(fp32 floor) ; J==FD {sw_fd:.0e} ; diag==A20 {sw_diag:.0e} ; neg-Π {Pi_neg_sw:+.2f}<0 ; null off-diag {off_null_sw:.0e} ; damper e′={rds['e_prime']:+.3f}(gate {sw_damper:.0e}) ; solve→−⅓ {e_meas_cs:+.5f}   {('OK' if a3 else 'FAIL')}")
    from ._breadboard import build_repressilator, jac_operating_point, fd_jacobian, REP_DECAY
    dirs4 = [np.asarray(v, np.float64) for v in orthonormal_1ortho(JAC_D, 4, seeds=[1, 2, 3, 4])]
    dirs3 = dirs4[:3]
    rep_recon = rep_fd = rep_a20 = rep_modtie = 0.0
    im = {}
    modc = {}
    for name, g, brk in (('unstable', 1.0, False), ('stable', 0.4, False), ('null', 1.0, True)):
        model = build_repressilator(dirs4, g, break_edge=brk)
        with torch.no_grad():
            mlog = model(torch.tensor([[JAC_DEV]])).logits[0].double().numpy()
        rep_recon = max(rep_recon, float(np.abs(mlog - np.asarray(be.recon(model, [JAC_DEV])[0], np.float64)).max()))
        x, pre = jac_operating_point(model)
        J = loop_jacobian(model, JAC_LAYER, dirs3, x, pre, backend=be)
        rep_fd = max(rep_fd, float(np.abs(J - fd_jacobian(model, dirs3, x)).max()))
        a20 = np.array([mlp_layer_gain(model, JAC_LAYER, dirs3[i], x, pre) for i in range(3)])
        rep_a20 = max(rep_a20, float(np.abs(np.diag(J) - a20).max()))
        eigs = loop_eigs(J, decay=REP_DECAY)
        im[name] = float(np.max(np.abs(eigs.imag)))
        c = float(-J[1, 0])
        cplx = np.abs(eigs)[np.abs(eigs.imag) > 1e-09]
        modc[name] = float(cplx.max()) if cplx.size else 0.0
        if name != 'null':
            rep_modtie = max(rep_modtie, float(np.abs(cplx - np.sqrt(REP_DECAY ** 2 + REP_DECAY * c + c * c)).max()))
    a4 = rep_recon < 1e-09 and rep_fd < 1e-06 and (rep_a20 < 1e-09) and (rep_modtie < 1e-09) and (im['unstable'] > 1e-06) and (im['stable'] > 1e-06) and (im['null'] < 1e-09) and (modc['unstable'] > 1.0) and (modc['stable'] < 1.0)
    ok = ok and a4
    print(f"  (4) loop3 repressilator (k=3 ring): recon {rep_recon:.0e} ; J==FD {rep_fd:.0e} ; diag==A20 {rep_a20:.0e} ; |eig|==closed {rep_modtie:.0e} ; ring |Im| {im['unstable']:.2f}/{im['stable']:.2f}>0 vs null {im['null']:.0e} ; Hopf |λ| {modc['unstable']:.3f}>1>{modc['stable']:.3f}   {('OK' if a4 else 'FAIL')}")
    print(f"\n  -> feedback gate: {('PASS' if ok else 'FAIL')}")
    return ok
