"""bifurcation/fixed_point_spectrum.py — the 1-D landscape spectrum + the local-map multiplier + the WTA basin
selector (atom-swarm lift).

Promoted from the atom-swarm bifurcation/landscape cluster (`ATLAS-SCRATCHPAD/canon-parallels/swarm/`, agent-built +
machine-zero-gated + adversarially re-verified). These are the 1-D correction-map / landscape readers `construct/
dynamics.derive_stability` lacked — it does a SINGLE endpoint-slope fit and returns exactly ONE fixed point + ONE
multiplier, so a bistable landscape's unstable separatrix (and the m==1 marginal class) is structurally averaged away.

NATIVE reads (docs/ATLAS_TOOLS.md — recompute from the weights; no hook):

  - fixed_point_spectrum — EVERY interior fixed point AND the unstable separatrix of a 1-D from-weights correction
                           map, each classified by its exact stability multiplier m* = decay + corr'(x*). The anchor
                           (`swarm/separatrix-spectrum/`), generalizing `derive_stability` to the whole spectrum.
  - loop_multiplier      — the per-pass LOCAL multiplier m = decay + corr'(s) of a single-neuron recurrence map,
                           read from the weights via the A19 controller grain (LN-shadow exact). The eigenvalue
                           whose crossings ARE the bifurcations: m→1 the saddle-node fold (`swarm/saddle-node-fold/`,
                           `swarm/hysteresis-latch/`, `swarm/critical-slowing/`), m==1 the neutral / line-attractor
                           mode (`swarm/line-attractor-neutral-mode/`). Ties `derive_stability`'s 1+dΔ/dx to the
                           leaky-integrator map decay·s + corr(s) in closed form.
  - unstable_mode        — the dominant eigenpair of the local loop map decay·I + J (the direction a multistable
                           state runs away along). The 2-D WTA counterpart (`swarm/wta-basin-select/`).
  - predict_winner       — the winner-take-all winner, predicted BEFORE the recurrence is rolled from eig(decay·I+J)
                           + the initial margin (understanding == manipulation; `swarm/wta-basin-select/`). The 2×2
                           loop Jacobian it consumes is `feedback.loop_jacobian` (reused, not re-lifted).

Gate: `--bifurcation-check` (`check_bifurcation`) re-plants each atom's ground truth and reads it exact
(plant → read → residual-0 + a null), the same discipline as `--dynamics-check`/`--feedback-check`.
"""
import numpy as np

def fixed_point_spectrum(correction_fn, decay, bracket, n_grid=600, fd_h=1e-05, bisect_iters=100):
    """The FIXED-POINT SPECTRUM + separatrix of a 1-D from-weights correction map (`swarm/separatrix-spectrum/`).
    Generalizes `construct.dynamics.derive_stability` (one endpoint-slope fixed point) to EVERY attractor AND the
    unstable barrier between them. `correction_fn(x) -> float` reads the net's correction at state x NATIVE from the
    weights (one from-weights feedforward per call — a read, not a hook). For the map x_{t+1} = decay·x + corr(x)
    returns the list of all interior fixed points x* in `bracket` (where g(x) = decay·x + corr(x) − x = 0), sorted
    ascending, each as

        {x_star, multiplier, attractor}

    with multiplier m* = decay + corr'(x*) (central difference of `correction_fn`, step `fd_h`) and
    attractor := |m*| < 1. METHOD: scan `bracket` on `n_grid` points for sign changes of g, bisect each to
    machine precision. A bistable landscape returns THREE (stable, UNSTABLE separatrix, stable); a monostable one
    returns ONE; a flat map returns []."""
    lo, hi = (float(bracket[0]), float(bracket[1]))
    g = lambda x: decay * x + float(correction_fn(x)) - x
    xs = np.linspace(lo, hi, n_grid)
    gv = np.array([g(x) for x in xs], np.float64)
    spectrum = []
    for i in range(n_grid - 1):
        if gv[i] == 0.0:
            xr = float(xs[i])
        elif gv[i] * gv[i + 1] < 0.0:
            a, b, fa = (xs[i], xs[i + 1], gv[i])
            for _ in range(bisect_iters):
                mid = 0.5 * (a + b)
                fm = g(mid)
                if fa * fm <= 0.0:
                    b = mid
                else:
                    a, fa = (mid, fm)
            xr = 0.5 * (a + b)
        else:
            continue
        cprime = (float(correction_fn(xr + fd_h)) - float(correction_fn(xr - fd_h))) / (2.0 * fd_h)
        mult = decay + cprime
        spectrum.append(dict(x_star=xr, multiplier=float(mult), attractor=bool(abs(mult) < 1.0)))
    spectrum.sort(key=lambda r: r['x_star'])
    return spectrum

def loop_multiplier(model, layer, j, x, pre, decay=1.0, backend=None, act_prime=None):
    """The per-pass LOCAL MULTIPLIER of the single-neuron recurrence map g(s) = decay·s + corr(s) at operating point
    (x, pre) — LN-shadow exact (`swarm/saddle-node-fold/`, `swarm/hysteresis-latch/`, `swarm/critical-slowing/`,
    `swarm/line-attractor-neutral-mode/`):

        m = decay + corr'(s) = decay + (controller_multiplier − 1)

    `corr'(s)` is the A19 single-neuron controller slope read from the weights (`controller_multiplier`'s EXACT form,
    the pre-MLP LayerNorm Jacobian included), so m equals a central finite difference of the from-weights correction
    map to machine precision. m < 1 = a stable fixed point; m == 1 = the SADDLE-NODE fold / the leak-canceling NEUTRAL
    (line-attractor) mode; m > 1 = an unstable barrier. The leaky-integrator (decay < 1) generalization of
    `construct.dynamics.derive_stability`'s 1 + dΔ/dx. `x`/`pre` are the layer's `mlp_in`/`pre` at ONE position (from
    recon internals; the caller injects the state + recons, then loops positions). Returns the scalar m."""
    from ..backends.gpt2 import GPT2
    from ..backends import norm_sigma
    from ..readers import neuron_controller, controller_multiplier
    backend = backend or GPT2
    if act_prime is None:
        from ..backends.gpt2 import gelu_new_prime as act_prime
    k = neuron_controller(model, layer, j, backend=backend)
    gamma, _beta, center, eps, _ib = backend.mlp_pre(model, layer)
    sigma = norm_sigma(np.asarray(x, np.float64), center, eps)
    u = float(np.asarray(pre, np.float64)[j])
    m_ctrl = float(controller_multiplier(k, u, sigma, act_prime, x=np.asarray(x, np.float64), gamma=np.asarray(gamma, np.float64), center=center, eps=eps))
    return decay + (m_ctrl - 1.0)

def unstable_mode(J, decay=1.0):
    """The DOMINANT eigenpair of the local loop map M = decay·I + J (the linearization of x_{t+1} = decay·x + J·x
    at a fixed point) — the direction a multistable state runs away along (`swarm/wta-basin-select/`). Returns
    (eigenvalue, eigenvector [k]); |eigenvalue| > 1 ⇒ the fixed point is unstable along this mode. Compose with
    `feedback.loop_eigs` (the whole spectrum) / `predict_winner`."""
    M = decay * np.eye(len(J)) + np.asarray(J, np.float64)
    vals, vecs = np.linalg.eig(M)
    iu = int(np.argmax(np.abs(vals)))
    return (vals[iu], np.real(vecs[:, iu]).astype(float))

def predict_winner(J, decay, state, fixed):
    """The WINNER-TAKE-ALL winner, predicted BEFORE the recurrence is rolled (understanding == manipulation;
    `swarm/wta-basin-select/`): project the initial displacement (state − the symmetric fixed point) onto the
    unstable eigenvector v_u of M = decay·I + J; the coordinate that grows (argmax of proj·v_u) is the winner.
    Convention-independent — flipping v_u → −v_u flips proj too, so proj·v_u is invariant. `J` = the 2×2 cross-neuron
    loop Jacobian (`feedback.loop_jacobian`). Returns the winner index (0 or 1)."""
    _lam, vu = unstable_mode(J, decay)
    d0 = np.asarray(state, np.float64) - np.asarray(fixed, np.float64)
    proj = float(d0 @ vu)
    return int(np.argmax(proj * vu))
