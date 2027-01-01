"""bifurcation/_breadboard.py — the ground-truth plants for the landscape-spectrum / bifurcation readers (gate
fixtures).

The planted tiny GPT-2s the `--bifurcation-check` gate re-builds and reads to certify `fixed_point_spectrum`,
`loop_multiplier`, `unstable_mode` + `predict_winner`, promoted from the atom-swarm bifurcation/landscape cluster
(`swarm/{separatrix-spectrum,saddle-node-fold,hysteresis-latch,critical-slowing,line-attractor-neutral-mode,
wta-basin-select}/`). Nothing here is a reader; these are fixtures (cf. dynamics/_breadboard.py, feedback/_breadboard.py):

  - the SEPARATRIX plant — one `plant_restoring` self-feed landscape neuron (bistable = three interior fixed points),
    the native correction read on the state axis as a 1-D from-weights map + an independent bisection root finder.
  - the SADDLE-NODE plant — the same bistable landscape, decay=1, the fold drive baked into the read (the closure);
    the from-weights correction Δ(s) + its operating point (x, pre) for the loop multiplier.
  - the HYSTERESIS plant — bistable, decay<1, the N-shaped h(a) fixed-point relation + the recurrence settle.
  - the CRITICAL-SLOWING plant — bistable, the constant drive baked into the c_proj bias (still a weights read); the
    map F(a) = decay·a + corr(a), its fixed points, and the settle trajectory.
  - the LINE-ATTRACTOR plant — one self-coupled neuron at s*=0 (σ=1, c₀=0), the operating point that lets the
    closed-form leak-cancel gain be solved; the from-weights MLP-write map.
  - the WTA plant — two cross-inhibiting neurons (a Thomas positive circuit), the 2-D correction + the recurrence
    settle + the finite-difference Jacobian (the answer key for `feedback.loop_jacobian` on this loop).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
GPT2LMHeadModel = _wb_from_optional_one('transformers', 'GPT2LMHeadModel', extra='hf')
GPT2Config = _wb_from_optional_one('transformers', 'GPT2Config', extra='hf')
from ..construct.plant import inert_scaffold, plant_neuron, inject
from ..construct.basis import orthonormal_1ortho
from ..construct.dynamics import plant_restoring, recurrence_run
from ..backends.gpt2 import GPT2, gelu_new, gelu_new_prime
from ..backends import norm_sigma, norm_jacobian
from ..atoms import ln_forward

def _npd(t):
    return t.detach().double().numpy()

def _set_lns_identity(model):
    """γ=1, β=0 on every LayerNorm (so the folded read axis == the planted axis and the LN read is the exact
    σ-division)."""
    with torch.no_grad():
        for nm, p in model.named_parameters():
            if nm.endswith(('ln_1.weight', 'ln_2.weight', 'ln_f.weight')):
                p.fill_(1.0)
            if nm.endswith(('ln_1.bias', 'ln_2.bias', 'ln_f.bias')):
                p.zero_()

def _tiny(V, D, eps=1e-05):
    cfg = GPT2Config(vocab_size=V, n_positions=8, n_embd=D, n_layer=1, n_head=1, n_inner=D, tie_word_embeddings=False, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, layer_norm_epsilon=eps)
    return GPT2LMHeadModel(cfg).double().eval()
SEP_V, SEP_D = (8, 24)
SEP_DEV, SEP_N, SEP_LAYER = (0, 0, 0)
SEP_BG = 8.0
SEP_EPS = 1e-05
SEP_BRACKET = (0.3, 12.0)
SEP_DECAY = 0.3

def sep_build_landscape(gain, setpoint, threshold, bistable):
    """A tiny inert GPT2 with ONE `plant_restoring` self-feed landscape neuron on a 1-orthogonal state axis; the
    neuron's firing threshold set via c_fc.bias to place the spectrum at positive x. Returns (model, state_dir,
    corr_dir, bg_dir); corr_dir == state_dir (self-feed)."""
    model = _tiny(SEP_V, SEP_D, SEP_EPS)
    dirs = np.asarray(orthonormal_1ortho(SEP_D, 2, seeds=[1, 2]), np.float64)
    state_dir, bg_dir = (dirs[0], dirs[1])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    mlp = model.transformer.h[SEP_LAYER].mlp
    plant_restoring(mlp, SEP_N, state_dir, gain=gain, setpoint=setpoint, corr_dir=state_dir, bistable=bistable)
    with torch.no_grad():
        mlp.c_fc.bias[SEP_N] = float(-threshold)
    return (model, state_dir, state_dir.copy(), bg_dir)

def sep_correction_fn(model, state_dir, corr_dir, bg_dir, backend=GPT2):
    """The NATIVE correction read: inject state x on state_dir with the σ-pinning background, recompute the forward
    FROM THE WEIGHTS, project the ("mlp",0) write onto corr_dir. One from-weights feedforward per call."""
    sd = np.asarray(state_dir, np.float64)
    cd = np.asarray(corr_dir, np.float64)
    bd = np.asarray(bg_dir, np.float64)

    def correction_fn(x):
        inject(model, SEP_DEV, terms=[(float(x), sd)], bg=SEP_BG, bg_dir=bd)
        writes = backend.recon(model, [SEP_DEV])[2]
        return float(np.asarray(writes['mlp', SEP_LAYER], np.float64)[0] @ cd)
    return correction_fn

def sep_operating_point(model, state_x, state_dir, bg_dir, backend=GPT2):
    """Inject state `state_x` on state_dir (+ the σ-pinning background) and return the layer's (mlp_in, pre) — the
    operating point `loop_multiplier` reads the weights-multiplier at."""
    inject(model, SEP_DEV, terms=[(float(state_x), np.asarray(state_dir, np.float64))], bg=SEP_BG, bg_dir=np.asarray(bg_dir, np.float64))
    _l, _r, _w, internals = backend.recon(model, [SEP_DEV])
    x = np.asarray(internals[SEP_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[SEP_LAYER]['pre'], np.float64)[0]
    return (x, pre)

def sep_independent_roots(correction_fn, decay, bracket, n_grid=400, bisect_iters=70):
    """An INDEPENDENT bracketed-bisection root finder on the recon's OWN correction map (a different grid density +
    a from-scratch bisection) — the reference `fixed_point_spectrum`'s roots are gated against."""
    lo, hi = (float(bracket[0]), float(bracket[1]))
    g = lambda x: decay * x + float(correction_fn(x)) - x
    xs = np.linspace(lo, hi, n_grid)
    gv = [g(x) for x in xs]
    out = []
    for i in range(n_grid - 1):
        if gv[i] * gv[i + 1] < 0.0:
            a, b = (xs[i], xs[i + 1])
            for _ in range(bisect_iters):
                mid = 0.5 * (a + b)
                if g(a) * g(mid) <= 0.0:
                    b = mid
                else:
                    a = mid
            out.append(0.5 * (a + b))
    return sorted(out)
SN_V, SN_D = (8, 24)
SN_DEV, SN_N, SN_LAYER = (0, 0, 0)
SN_GAIN, SN_DECAY, SN_BG, SN_SETPOINT = (3.0, 1.0, 7.0, 0.0)

def sn_build(bistable, gain=SN_GAIN, setpoint=SN_SETPOINT):
    """A tiny inert GPT2, γ=1, one `plant_restoring` landscape neuron on state_dir (bistable = positive feedback).
    Returns (model, state_dir, bg_dir)."""
    model = _tiny(SN_V, SN_D)
    dirs = np.asarray(orthonormal_1ortho(SN_D, 2, seeds=[1, 2]), np.float64)
    state_dir, bg_dir = (dirs[0], dirs[1])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    plant_restoring(model.transformer.h[SN_LAYER].mlp, SN_N, state_dir, gain, setpoint, corr_dir=state_dir, bistable=bistable)
    return (model, state_dir, bg_dir)

def sn_read_at(model, sd, bd, s, backend=GPT2):
    """Inject state s on state_dir (+ background bg on bg_dir), recon FROM THE WEIGHTS; return (Δ(s) = the MLP
    correction on state_dir, x = the pre-MLP residual, pre = the pre-activations)."""
    inject(model, SN_DEV, terms=[(float(s), np.asarray(sd, np.float64))], bg=SN_BG, bg_dir=np.asarray(bd, np.float64))
    _lg, _rf, writes, internals = backend.recon(model, [SN_DEV])
    delta = float(np.asarray(writes['mlp', SN_LAYER], np.float64)[0] @ np.asarray(sd, np.float64))
    x = np.asarray(internals[SN_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[SN_LAYER]['pre'], np.float64)[0]
    return (delta, x, pre)

def bisect(f, lo, hi, tol=1e-10, it=200):
    """Plain bisection on a sign-changing f (locate the m(s)=1 fold state / the two hysteresis folds)."""
    flo = f(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(hi - lo) < tol:
            return mid
        if (flo > 0) == (fm > 0):
            lo, flo = (mid, fm)
        else:
            hi = mid
    return 0.5 * (lo + hi)

def sn_interior_fps(grid, delta_grid, h, decay=SN_DECAY):
    """Interior fixed points of the loop at drive h: roots of the total correction C(s)=Δ(s)+h−(1−decay)s on a
    from-weights grid (linear interpolation of the sign changes)."""
    C = delta_grid + h - (1.0 - decay) * grid
    idx = np.where(np.diff(np.sign(C)) != 0)[0]
    return [float(grid[i] - C[i] * (grid[i + 1] - grid[i]) / (C[i + 1] - C[i])) for i in idx]
HY_V, HY_D = (8, 32)
HY_DEV, HY_N, HY_LAYER = (0, 0, 0)
HY_BG = 8.0
HY_GAIN, HY_SETPOINT, HY_DECAY = (2.0, 1.0, 0.7)
HY_CLIP = (-40.0, 40.0)

def hy_build(state_dir, bg_dir, bistable):
    """A tiny inert GPT2, γ=1, ONE `plant_restoring` neuron (self-feed); state carried on state_dir, σ pinned by
    BG·bg_dir. Returns the model."""
    model = _tiny(HY_V, HY_D)
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    plant_restoring(model.transformer.h[HY_LAYER].mlp, HY_N, np.asarray(state_dir, np.float64), gain=HY_GAIN, setpoint=HY_SETPOINT, bistable=bistable)
    return model

def hy_set_state(model, a, sd, bd):
    with torch.no_grad():
        model.transformer.wte.weight[HY_DEV] = torch.as_tensor(a * np.asarray(sd, np.float64) + HY_BG * np.asarray(bd, np.float64), dtype=torch.float64)

def hy_corr_net(model, a, sd, bd, backend=GPT2):
    """The from-weights correction on state_dir at state a (NO drive): mlp_write · state_dir. 1 recon."""
    hy_set_state(model, a, sd, bd)
    _l, _r, writes, _i = backend.recon(model, [HY_DEV])
    return float(np.asarray(writes['mlp', HY_LAYER], np.float64)[0] @ np.asarray(sd, np.float64))

def hy_operating_point(model, a, sd, bd, backend=GPT2):
    """(mlp_in, pre) at state a — the operating point `loop_multiplier` reads m_map = decay + corr'(a) at."""
    hy_set_state(model, a, sd, bd)
    _l, _r, _w, internals = backend.recon(model, [HY_DEV])
    x = np.asarray(internals[HY_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[HY_LAYER]['pre'], np.float64)[0]
    return (x, pre)

def hy_h_of_a(model, a, sd, bd):
    """The drive h that makes state a a fixed point:  a = decay·a + corr(a) + h  =>  h = (1−decay)a − corr(a)."""
    return (1.0 - HY_DECAY) * a - hy_corr_net(model, a, sd, bd)

def hy_settle(model, x0, h, sd, bd, n=120):
    """Settle x <- clip(decay·x + corr_net(x) + h) to convergence; returns the settled state."""
    return recurrence_run(lambda a: hy_corr_net(model, a, sd, bd) + h, x0=x0, n_ticks=n, clip=HY_CLIP, decay=HY_DECAY)[-1]
CS_V, CS_D = (8, 24)
CS_DEV, CS_J, CS_LAYER = (0, 0, 0)
CS_DECAY, CS_BG, CS_GAIN, CS_GAIN_MONO, CS_SETPOINT = (0.5, 3.0, 1.6, 0.3, 2.0)

def cs_build(bistable=True, gain=None):
    """A tiny inert GPT2, γ=1, one restoring neuron on dirS; the state rides dirS ⊥ dirBG (BG·dirBG pins σ). The
    drive h is baked into the c_proj bias (h·dirS) — still a from-weights read. Returns (model, dirS, dirBG,
    base_bias)."""
    gain = CS_GAIN if gain is None else gain
    model = _tiny(CS_V, CS_D)
    dirs = np.asarray(orthonormal_1ortho(CS_D, 2, seeds=[1, 2]), np.float64)
    dirS, dirBG = (dirs[0], dirs[1])
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    m = model.transformer.h[CS_LAYER].mlp
    plant_restoring(m, CS_J, state_dir=dirS, gain=gain, setpoint=CS_SETPOINT, corr_dir=dirS, bistable=bistable)
    base_bias = _npd(m.c_proj.bias).copy()
    return (model, dirS, dirBG, base_bias)

def cs_set_drive(model, base_bias, dirS, h):
    with torch.no_grad():
        model.transformer.h[CS_LAYER].mlp.c_proj.bias.copy_(torch.tensor(base_bias + h * np.asarray(dirS, np.float64)))

def cs_set_state(model, dirS, dirBG, a):
    with torch.no_grad():
        model.transformer.wte.weight[CS_DEV] = torch.tensor(CS_BG * np.asarray(dirBG, np.float64) + a * np.asarray(dirS, np.float64))

def cs_corr(model, dirS, dirBG, a, backend=GPT2):
    cs_set_state(model, dirS, dirBG, a)
    _l, _r, writes, _itn = backend.recon(model, [CS_DEV])
    return float(np.asarray(writes['mlp', CS_LAYER], np.float64)[0] @ np.asarray(dirS, np.float64))

def cs_operating_point(model, dirS, dirBG, a, backend=GPT2):
    """(mlp_in, pre) at state a — the operating point + the recon's own pre[J] (the u = k_read·a/σ + c₀ identity)."""
    cs_set_state(model, dirS, dirBG, a)
    _l, _r, _w, itn = backend.recon(model, [CS_DEV])
    x = np.asarray(itn[CS_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(itn[CS_LAYER]['pre'], np.float64)[0]
    return (x, pre)

def cs_Fmap(model, dirS, dirBG, a):
    return CS_DECAY * a + cs_corr(model, dirS, dirBG, a)

def cs_fixed_points(model, dirS, dirBG, lo=-13.0, hi=11.0, n=900):
    """Roots of F(a)−a on an a-grid (from-weights), refined by bisection — the loop's fixed points at the current
    drive (the multiplier is read per root by `loop_multiplier` in the check)."""
    grid = np.linspace(lo, hi, n)
    g = np.array([cs_Fmap(model, dirS, dirBG, a) - a for a in grid])
    out = []
    for i in range(len(grid) - 1):
        if g[i] == 0.0 or g[i] * g[i + 1] < 0.0:
            a0, a1 = (grid[i], grid[i + 1])
            g0 = cs_Fmap(model, dirS, dirBG, a0) - a0
            for _ in range(80):
                am = 0.5 * (a0 + a1)
                gm = cs_Fmap(model, dirS, dirBG, am) - am
                if g0 * gm <= 0.0:
                    a1 = am
                else:
                    a0, g0 = (am, gm)
            out.append(0.5 * (a0 + a1))
    return out

def cs_settle(model, dirS, dirBG, a0, n=600, clip=(-16.0, 16.0)):
    a = float(a0)
    traj = [a]
    for _ in range(n):
        a = float(np.clip(cs_Fmap(model, dirS, dirBG, a), *clip))
        traj.append(a)
    return np.array(traj)

def cs_steps_to_tol(traj, a_star, tol):
    d = np.abs(traj - a_star)
    hit = np.nonzero(d <= tol)[0]
    return int(hit[0]) if len(hit) else None
LA_V, LA_D = (8, 24)
LA_DEV, LA_NEU, LA_LAYER = (0, 0, 0)
LA_EPS = 1e-05
LA_DECAY = 0.5
LA_NTICKS = 30

def la_build(dhat, bg, write_gain, threshold=0.0, bval=None):
    """A tiny inert GPT2, γ=1, wpe=0. Neuron NEU reads d̂ and writes write_gain·d̂ (self-coupled on the SAME axis).
    The DEV token embedding = bval·bg (bg ⊥ d̂), the fixed background that sets σ=1. threshold=0 → c₀=0 → u(0)=0,
    f(0)=0 (0 is a fixed point), f'(0)=½."""
    if bval is None:
        bval = float(np.sqrt(LA_D))
    model = _tiny(LA_V, LA_D, LA_EPS)
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    m = model.transformer.h[LA_LAYER].mlp
    plant_neuron(m, LA_NEU, np.asarray(dhat, np.float64), np.asarray(dhat, np.float64), read_gain=1.0, write_gain=write_gain, threshold=threshold)
    inject(model, LA_DEV, terms=[(bval, np.asarray(bg, np.float64))], bg=0.0, bg_dir=None)
    return model

def la_mlp_write_fn(model):
    """The from-weights MLP write map (reproduces the recon's MLP block bit-for-bit): x [d] -> the residual write."""
    h_ = model.transformer.h[LA_LAYER]
    ln2w, ln2b = (_npd(h_.ln_2.weight), _npd(h_.ln_2.bias))
    fcW, fcb = (_npd(h_.mlp.c_fc.weight), _npd(h_.mlp.c_fc.bias))
    pjW, pjb = (_npd(h_.mlp.c_proj.weight), _npd(h_.mlp.c_proj.bias))

    def mlp_write(x):
        pre = ln_forward(np.asarray(x, np.float64)[None], ln2w, ln2b) @ fcW + fcb
        return (gelu_new(pre) @ pjW + pjb)[0]
    return mlp_write

def la_operating_point(model, ghat, backend=GPT2):
    """The recon's own MLP-input residual x* + σ + the state a on the read axis (== 0) at the single position."""
    _lg, _rf, _w, internals = backend.recon(model, [LA_DEV])
    x = np.asarray(internals[LA_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[LA_LAYER]['pre'], np.float64)[0]
    sigma = norm_sigma(x, center=True, eps=LA_EPS)
    a = float(x @ np.asarray(ghat, np.float64))
    return (x, pre, sigma, a)
WTA_V, WTA_D = (8, 24)
WTA_DEV, WTA_A, WTA_B, WTA_LAYER = (0, 0, 1, 0)

def wta_build(dirs, g, sgn, thresh, C):
    """A tiny inert GPT2, γ=1, background C·dirC (⊥ dirA,dirB), two cross-coupled neurons. sgn=−1 → mutual
    INHIBITION (WTA); sgn=+1 → mutual EXCITATION (null a); g=0 → no coupling (null b). Returns the model."""
    model = _tiny(WTA_V, WTA_D)
    dirA, dirB, dirC = dirs
    with torch.no_grad():
        model.transformer.wpe.weight.zero_()
    _set_lns_identity(model)
    inert_scaffold(model)
    m = model.transformer.h[WTA_LAYER].mlp
    plant_neuron(m, WTA_A, dirA, sgn * g * dirB, read_gain=1.0, write_gain=1.0, threshold=thresh)
    plant_neuron(m, WTA_B, dirB, sgn * g * dirA, read_gain=1.0, write_gain=1.0, threshold=thresh)
    inject(model, WTA_DEV, terms=[(C, dirC)], bg=0.0, bg_dir=None)
    return model

def wta_set_state(model, a, b, dirs, C):
    dirA, dirB, dirC = dirs
    with torch.no_grad():
        model.transformer.wte.weight[WTA_DEV] = torch.tensor(a * np.asarray(dirA, np.float64) + b * np.asarray(dirB, np.float64) + C * np.asarray(dirC, np.float64))

def wta_correction_ab(model, a, b, dirs, C, backend=GPT2):
    """The NATIVE 2-D correction at state (a,b): recon the whole forward from the weights, read writes[('mlp',0)]
    and project onto (dirA, dirB). No hook — a from-weights recompute per tick."""
    dirA, dirB, _ = dirs
    wta_set_state(model, a, b, dirs, C)
    _lg, _rf, writes, _it = backend.recon(model, [WTA_DEV])
    w = np.asarray(writes['mlp', WTA_LAYER], np.float64)[0]
    return (float(w @ np.asarray(dirA, np.float64)), float(w @ np.asarray(dirB, np.float64)))

def wta_settle(model, a0, b0, dirs, C, decay, clip, n_ticks):
    """Roll the recurrence: (a,b) <- clip(decay·(a,b) + correction). Returns the settled (a,b)."""
    a, b = (float(a0), float(b0))
    for _ in range(n_ticks):
        ca, cb = wta_correction_ab(model, a, b, dirs, C)
        a = decay * a + ca
        b = decay * b + cb
        if clip is not None:
            a = float(np.clip(a, clip[0], clip[1]))
            b = float(np.clip(b, clip[0], clip[1]))
    return (a, b)

def wta_read_J_at(model, a_s, dirs, C, dirAB, backend=GPT2):
    """Read the closed-form loop Jacobian J (`feedback.loop_jacobian`) + the operating (x, pre) at the SYMMETRIC
    operating point (a_s, a_s)."""
    from ..feedback import loop_jacobian
    wta_set_state(model, a_s, a_s, dirs, C)
    _lg, _rf, _w, internals = backend.recon(model, [WTA_DEV])
    x = np.asarray(internals[WTA_LAYER]['mlp_in'], np.float64)[0]
    pre = np.asarray(internals[WTA_LAYER]['pre'], np.float64)[0]
    J = loop_jacobian(model, WTA_LAYER, dirAB, x, pre, backend=backend)
    return (J, x, pre)

def wta_fd_jacobian(model, dirs2, x, h=1e-05):
    """Finite-difference Jacobian of the RECON's own MLP-write map at residual x (central difference) — the ground
    truth `feedback.loop_jacobian` must equal on this loop."""
    h_ = model.transformer.h[WTA_LAYER]
    ln2w, ln2b = (_npd(h_.ln_2.weight), _npd(h_.ln_2.bias))
    fcW, fcb = (_npd(h_.mlp.c_fc.weight), _npd(h_.mlp.c_fc.bias))
    pjW, pjb = (_npd(h_.mlp.c_proj.weight), _npd(h_.mlp.c_proj.bias))

    def mlp_write(xrow):
        pre = ln_forward(xrow[None], ln2w, ln2b) @ fcW + fcb
        return (gelu_new(pre) @ pjW + pjb)[0]
    k = len(dirs2)
    J = np.zeros((k, k))
    for j in range(k):
        deriv = (mlp_write(x + h * dirs2[j]) - mlp_write(x - h * dirs2[j])) / (2.0 * h)
        for i in range(k):
            J[i, j] = float(deriv @ dirs2[i])
    return J

def wta_antisymmetry(vu):
    """|antisymmetric part| − |symmetric part| of a 2-vector eigenvector, normalized: +1 = pure [1,−1] (the MARGIN
    mode), −1 = pure [1,1] (the COMMON mode)."""
    vu = np.asarray(vu, np.float64) / (np.linalg.norm(vu) + 1e-30)
    anti = abs(vu[0] - vu[1]) / np.sqrt(2.0)
    symm = abs(vu[0] + vu[1]) / np.sqrt(2.0)
    return float(anti - symm)
