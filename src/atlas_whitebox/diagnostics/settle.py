"""E86 — the iterated multi-trigger loop, convergence DERIVED: quiesce / oscillate / contradict, each read BEFORE it runs.

e85 closed the loop one-shot (one trigger, one edit, one reprocess -- it happened to quiesce). The infrastructure's real
content is the loop's DYNAMICS: with >1 coupled trigger and iteration to quiescence, the loop has three fates, and -- because
ATLAS makes every link a read -- each fate is DERIVABLE from the weights before the loop is run. Planted (infrastructure, no
discovery claim); FAST timescale (ephemeral activation re-settle, the e71 recurrence); residual -> 0 the certificate.

THE NET (smallest that holds it): tiny GPT-2, L2, one [DEV] token. The state is 2-D (e_state1, e_state2), carried in the loop
and re-injected each step (e71). TWO triggers at layer 1, each a +/- pair (a SIGNED restoring constraint so the state can
overshoot): trigger i reads a linear combination a_i . s of the state, and writes a correction -W (a_i.s/sigma2 - T_i) along
a_i onto e_dstate. The loop integrates: s <- clip(s + the net's e_dstate write). Triggers = constraints; the fast loop =
settlement; quiescence = the satisfying configuration (the CHIDI-T thesis, in miniature).

THE DERIVATION (the ATLAS-native core): the edit map is M(s) = s + Delta(s). Read its JACOBIAN J = dDelta/ds natively
(finite-difference on the read), and the eigenvalues of (I + J) classify the dynamics; separately read the POSSIBILITY SPACE
(do the satisfied regions intersect?). The two failure modes are ORTHOGONAL and read by DIFFERENT instruments:
  QUIESCE     possibility space non-empty  AND  (I+J) contractive (all |eig| < 1)  -> reaches s*, all triggers silent.
  OSCILLATE   possibility space non-empty  BUT  an (I+J) eigenvalue <= -1 (over-gain) -> a limit cycle; a solution EXISTS,
              the dynamics overshoots it. (Damping the gain to the predicted threshold recovers quiesce -- it was dynamics.)
  CONTRADICT  possibility space EMPTY (the constraints can't be jointly satisfied) -> the loop settles to a fixed point of the
              map where the corrections CANCEL but each trigger still FIRES (v_i != 0). A geometry fact, not a gain fact.

Pre-registered: (1) the read PREDICTS the fate before the loop runs, the run CONFIRMS it; a mismatch is a FAILURE -> trace
the Jacobian, don't patch (read-don't-posit). (2) native total Delta == the analytic sum of the per-trigger corrections (the
circuit is what was planted). (3) every step's from_weights_fan residual -> 0. (4) oscillate != contradict is shown by the
reads (B has a non-empty possibility space, C an empty one). Controls: a DECOUPLED variant (diagonal J) quiesces trivially
-> the coupled off-diagonal J is the real test; DAMPING B to the predicted gain converts B->quiesce; C's empty intersection
is geometry, not slow convergence. 1-orthogonal basis (e35); sigma2 computed exactly from the (known) residual.
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
from ..readers import from_weights_fan
from ..native_compiler import recon_forward
from ..atoms import ln_jacobian, ln_forward, ln_shadow_factor
from ..construct.basis import orthonormal_1ortho

def build_model(seed=0):
    """The frozen substrate the loop is PLANTED on: a tiny untrained GPT-2 (vocab 64, n_pos 8, d 32, L2, H4, n_inner 64,
    fp64). Promoted from AFFECT-ATLAS e0_plant_and_read.build_model — planted, then read native (nothing fitted)."""
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=64, n_positions=8, n_embd=32, n_layer=2, n_head=4, n_inner=64, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
    return GPT2LMHeadModel(cfg).double().eval()
DEV, TOK_S1, TOK_S2 = (50, 51, 52)
BG = 8.0
EPS_FD = 0.001
CLIP = (-12.0, 18.0)
INSTANCES = {'A_quiesce': dict(a=[(1.0, 0.3), (0.3, 1.0)], T=[1.7, 1.7], W=1.0), 'B_oscillate': dict(a=[(1.0, 0.3), (0.3, 1.0)], T=[1.7, 1.7], W=3.2), 'C_contradict': dict(a=[(1.0, 0.3), (1.0, 0.3)], T=[1.7, 0.5], W=1.0), 'ctl_decoupled': dict(a=[(1.0, 0.0), (0.0, 1.0)], T=[1.2, 1.2], W=1.0)}

def _resid(model, E, s):
    """The EXACT input to ln_2 at [DEV]: the injected wte[DEV] + wpe[0] (attn + mlp0 are zeroed). Read the wpe, don't drop it."""
    wpe0 = model.transformer.wpe.weight[0].detach().numpy().astype(float)
    return s[0] * E['state1'] + s[1] * E['state2'] + BG * E['bg'] + wpe0

def _sigma2(model, E, s):
    """sigma of ln_2's input, from the EXACT residual (incl. wpe[0])."""
    r = _resid(model, E, s)
    return float(np.sqrt(r.var() + 1e-05))

def setup(inst):
    """Plant the two +/- pair triggers in mlp1 (layer 0 a pass-through). Each trigger i: neurons 2i (reads +a_i.s) and 2i+1
    (reads -a_i.s) -> a signed restoring write -W (a_i.s/sigma2 - T_i) along a_i onto e_dstate. Readout tokens read the state
    (for the residual cert). Attention + mlp0 + unused slots zeroed; native."""
    cfg = INSTANCES[inst]
    model = build_model()
    d = model.config.n_embd
    names = ['state1', 'state2', 'dstate1', 'dstate2', 'bg']
    p = orthonormal_1ortho(d, len(names))
    E = dict(zip(names, p))
    A = [np.asarray(a, dtype=float) for a in cfg['a']]
    with torch.no_grad():
        model.lm_head.weight.zero_()
        model.lm_head.weight[TOK_S1] = torch.tensor(E['state1'])
        model.lm_head.weight[TOK_S2] = torch.tensor(E['state2'])
        for L in range(model.config.n_layer):
            h_ = model.transformer.h[L]
            h_.attn.c_attn.weight.zero_()
            h_.attn.c_attn.bias.zero_()
            h_.attn.c_proj.weight.zero_()
            h_.attn.c_proj.bias.zero_()
            h_.mlp.c_fc.weight.zero_()
            h_.mlp.c_fc.bias.zero_()
            h_.mlp.c_proj.weight.zero_()
            h_.mlp.c_proj.bias.zero_()
        mlp1 = model.transformer.h[1].mlp
        for i, (a, T) in enumerate(zip(A, cfg['T'])):
            A_dir = a[0] * E['state1'] + a[1] * E['state2']
            U_dir = a[0] * E['dstate1'] + a[1] * E['dstate2']
            mlp1.c_fc.weight[:, 2 * i] = torch.tensor(A_dir)
            mlp1.c_fc.bias[2 * i] = -T
            mlp1.c_proj.weight[2 * i, :] = torch.tensor(-cfg['W'] * U_dir)
            mlp1.c_fc.weight[:, 2 * i + 1] = torch.tensor(-A_dir)
            mlp1.c_fc.bias[2 * i + 1] = T
            mlp1.c_proj.weight[2 * i + 1, :] = torch.tensor(cfg['W'] * U_dir)
    return (model, E, A, cfg)

def delta(model, E, s):
    """One native pass at state s: returns (Delta, residual). Delta = the net's 2-D e_dstate write (the correction), read
    from `writes` (machine-exact, pre-ln_f). The residual closes the from_weights_fan cert."""
    with torch.no_grad():
        model.transformer.wte.weight[DEV] = torch.tensor(s[0] * E['state1'] + s[1] * E['state2'] + BG * E['bg'])
    _con, _ld, res = from_weights_fan(model, [DEV], 0, TOK_S1, TOK_S2)
    _l, _R, writes, _i = recon_forward(model, [DEV])
    w = np.asarray(writes['mlp', 1])[0]
    return (np.array([w @ E['dstate1'], w @ E['dstate2']]), abs(res))

def jacobian_native(model, E, s):
    """dDelta/ds by finite-difference on the NATIVE map -- the O(eps) cross-check that the exact closed form below is right."""
    d0, _ = delta(model, E, s)
    cols = []
    for j in range(2):
        sp = list(s)
        sp[j] += EPS_FD
        dj, _ = delta(model, E, sp)
        cols.append((dj - d0) / EPS_FD)
    return np.array(cols).T

def G_ln(model, E, s):
    """The 2x2 restriction of the EXACT ln_2 Jacobian to the state subspace at s: G[p,q] = e_state_p . ln_jacobian(resid) .
    e_state_q. ln_jacobian = (gamma/sigma)[(I - 11T/d) - x_c x_cT/(d(var+eps))] -- the gain (gamma/sigma) AND the coupled-sigma
    shadow (the x_c x_cT term), read EXACTLY (the engine's tool), NOT finite-differenced. THIS is 'the coupled sigma', as a number."""
    gamma = model.transformer.h[1].ln_2.weight.detach().numpy().astype(float)
    St = np.stack([E['state1'], E['state2']])
    return St @ ln_jacobian(_resid(model, E, s), gamma) @ St.T

def jacobian(model, E, A, cfg, s):
    """The EXACT map Jacobian dDelta/ds = -W (sum_i a_i a_iT) G. The +/- pair makes Delta EXACTLY linear in the trigger
    preacts (gelu(u)-gelu(-u)=u, e39), so ln_2 is the ONLY nonlinearity -- G_ln handles it exactly. Closed form, no sigma-drift."""
    AA = sum((np.outer(a, a) for a in A))
    return -cfg['W'] * AA @ G_ln(model, E, s)

def analytic_delta(model, E, A, cfg, s):
    """The correction Delta, computed EXACTLY: Delta_k = -W sum_i a_ik (a_i . ln_2(resid) - T_i). The +/- pair is exactly
    linear (gelu(u)-gelu(-u)=u) and ln_2 is via ln_forward (the real gamma/beta). Matches native Delta to machine zero."""
    ln2 = model.transformer.h[1].ln_2
    lr = ln_forward(_resid(model, E, s), ln2.weight.detach().numpy().astype(float), ln2.bias.detach().numpy().astype(float))
    out = np.zeros(2)
    for a, T in zip(A, cfg['T']):
        preact = float((a[0] * E['state1'] + a[1] * E['state2']) @ lr) - T
        out = out - cfg['W'] * preact * a
    return out

def violations(model, E, A, cfg, s):
    """Per-trigger v_i = (the EXACT ln_2 reading of a_i) - T_i. |v_i| ~ 0 <=> trigger i SILENT. Exact via ln_forward."""
    ln2 = model.transformer.h[1].ln_2
    lr = ln_forward(_resid(model, E, s), ln2.weight.detach().numpy().astype(float), ln2.bias.detach().numpy().astype(float))
    return [float((a[0] * E['state1'] + a[1] * E['state2']) @ lr) - T for a, T in zip(A, cfg['T'])]

def possibility_empty(model, A, cfg, E, s):
    """Is the joint-silent set empty? Solve a_1.s = T_1*sigma2, a_2.s = T_2*sigma2; singular + inconsistent => empty."""
    sig = _sigma2(model, E, s)
    M = np.array(A)
    b = np.array(cfg['T']) * sig
    if abs(np.linalg.det(M)) > 1e-06:
        return (False, np.linalg.solve(M, b))
    return (abs(cfg['T'][0] - cfg['T'][1]) > 1e-06, None)

def run_loop(model, E, A, cfg, s0, steps=40):
    """Iterate s <- clip(s + native Delta(s)); return the trajectory + the per-step max|v_i| (the firing level)."""
    s = np.array(s0, dtype=float)
    traj = [s.copy()]
    fired = []
    worst = 0.0
    for _ in range(steps):
        dlt, res = delta(model, E, s)
        worst = max(worst, res)
        fired.append(max((abs(v) for v in violations(model, E, A, cfg, s))))
        s = np.clip(s + dlt, *CLIP)
        traj.append(s.copy())
    return (np.array(traj), fired, worst)

def classify_run(traj, fired):
    """quiesce (settles, all silent) | oscillate (settles to a 2-cycle, still firing) | contradict (settles, still firing)."""
    last = traj[-6:]
    moved = np.linalg.norm(last[-1] - last[-2])
    period2 = np.linalg.norm(last[-1] - last[-3]) < 0.01 and np.linalg.norm(last[-1] - last[-2]) > 0.01
    silent = fired[-1] < 0.05
    if period2 or moved > 0.01:
        return 'OSCILLATE'
    return 'QUIESCE' if silent else 'CONTRADICT'

def solve_fixed_point(model, A, cfg, E, iters=8):
    """The equilibrium s* where each trigger reads its target: a_i.s / sigma2(s) = T_i. Linear modulo sigma2(s)'s mild state
    dependence -> solve implicitly (a few iterations). None for parallel constraints (no unique fixed point). Computed from
    the GEOMETRY, before the loop runs."""
    M = np.array(A)
    if abs(np.linalg.det(M)) < 1e-06:
        return None
    s = np.zeros(2)
    for _ in range(iters):
        s = np.linalg.solve(M, np.array(cfg['T']) * _sigma2(model, E, s))
    return s

def predict(model, E, A, cfg):
    """The READ, before the loop runs. The trigger reads through ln_2, so the effective gain is W/sigma and sigma depends on
    the state -> stability is governed by J AT THE FIXED POINT, not the start (the e86 trace). So: solve s* from the geometry,
    read (I+J) THERE, and read the possibility space. Two instruments, two failure modes."""
    empty, _sol = possibility_empty(model, A, cfg, E, np.zeros(2))
    s_star = solve_fixed_point(model, A, cfg, E)
    s_lin = s_star if s_star is not None else np.array([4.0, 4.0])
    eig = np.linalg.eigvals(np.eye(2) + jacobian(model, E, A, cfg, s_lin))
    if empty:
        fate = 'CONTRADICT'
    elif np.max(np.abs(eig)) >= 1.0 + 1e-06:
        fate = 'OSCILLATE'
    else:
        fate = 'QUIESCE'
    return (fate, eig, empty, s_lin)

def gate():
    """The settle drawer's establishment-tie (AFFECT e86's pre-registration; run standalone:
    `python -m atlas_whitebox.diagnostics.settle` — atlas-whitebox gates.py is being edited by the concurrent reasoner line, so
    wiring `--settle-check` is a cleanup-pass task). The loop's FATE is a READ: solve the fixed point, read (I+J) there +
    the possibility space, PREDICT quiesce/oscillate/contradict BEFORE the loop runs, then RUN and confirm. Plus:
    analytic Δ == native Δ (machine zero — the circuit IS what was planted), exact J (ln_jacobian) == native finite-diff J
    (the coupled σ, read not narrated), every fan residual → 0, and the damping control (B is dynamics: damp to the
    predicted critical gain → B quiesces). No download."""
    print('=== settle gate: the multi-trigger loop — fate DERIVED (quiesce/oscillate/contradict), read exact (no download) ===\n')
    s0 = (6.0, 6.0)
    ok = True
    worst_res = worst_ana = worst_J = 0.0
    for inst in ['A_quiesce', 'B_oscillate', 'C_contradict']:
        model, E, A, cfg = setup(inst)
        fate, eig, empty, s_lin = predict(model, E, A, cfg)
        traj, fired, wr = run_loop(model, E, A, cfg, s0)
        worst_res = max(worst_res, wr)
        got = classify_run(traj, fired)
        Jx = jacobian(model, E, A, cfg, s_lin)
        Jn = jacobian_native(model, E, s_lin)
        dnat, _ = delta(model, E, s0)
        dana = analytic_delta(model, E, A, cfg, s0)
        dJ = float(np.max(np.abs(Jx - Jn)))
        dD = float(np.linalg.norm(dnat - dana))
        worst_ana = max(worst_ana, dD)
        worst_J = max(worst_J, dJ)
        match = got == fate
        ok = ok and match
        print(f"  {inst}: PREDICT {fate} (max|eig| {np.max(np.abs(eig)):.2f}, possibility {('EMPTY' if empty else 'non-empty')}) -> RUN {got}  {('MATCH' if match else '!! MISMATCH (read-dont-posit)')} ; native==analytic Δ |d|{dD:.0e} ; exact J==native J |d|{dJ:.0e} ; resid {wr:.0e}")
    mA, EA, AAi, cA = setup('A_quiesce')
    sA = solve_fixed_point(mA, AAi, cA, EA)
    gA = mA.transformer.h[1].ln_2.weight.detach().numpy().astype(float)
    G = G_ln(mA, EA, sA)
    shadow = ln_shadow_factor(_resid(mA, EA, sA), EA['state1'], gA)
    md, Ed, Adi, cd = setup('ctl_decoupled')
    sd = solve_fixed_point(md, Adi, cd, Ed)
    print(f'  control: ln_2 Jacobian off-diag {G[0, 1]:+.3f} = the exact x_c x_cᵀ shadow (e_state1 survives {shadow:.3f}) ; decoupled J off-diag {jacobian(md, Ed, Adi, cd, sd)[0, 1]:+.3f} (pure coupled-σ, exact)')
    cfgB = INSTANCES['B_oscillate']
    aB = [np.asarray(a, float) for a in cfgB['a']]
    _mg, Eg, _Ag, _cg = setup('A_quiesce')
    sB = solve_fixed_point(_mg, aB, cfgB, Eg)
    lam_max = float(np.max(np.linalg.eigvalsh(sum((np.outer(a, a) for a in aB)))))
    W_crit = 2.0 * _sigma2(_mg, Eg, sB) / lam_max
    INSTANCES['B_damped'] = dict(a=cfgB['a'], T=cfgB['T'], W=0.85 * W_crit)
    model, E, A, cfg = setup('B_damped')
    fate_d, _eig, _e, _sl = predict(model, E, A, cfg)
    traj, fired, wr = run_loop(model, E, A, cfg, s0)
    worst_res = max(worst_res, wr)
    got_d = classify_run(traj, fired)
    damp_ok = fate_d == 'QUIESCE' and got_d == 'QUIESCE'
    ok = ok and damp_ok
    print(f"  B_damped: W_crit {W_crit:.2f} -> damp 0.85x -> PREDICT {fate_d} -> RUN {got_d}  {('OK' if damp_ok else '!! FAIL')} (B was dynamics, not geometry)")
    ok = ok and worst_res < 1e-09 and (worst_ana < 1e-09) and (worst_J < 0.05)
    print(f"\n  -> settle gate: {('PASS' if ok else 'FAIL')} (the loop's fate is a READ — (I+J)'s spectrum + possibility-space geometry predict quiesce/oscillate/contradict before the run; analytic==native Δ {worst_ana:.0e}, exact==native J {worst_J:.0e}, worst residual {worst_res:.0e})")
    return ok
if __name__ == '__main__':
    raise SystemExit(0 if gate() else 1)
