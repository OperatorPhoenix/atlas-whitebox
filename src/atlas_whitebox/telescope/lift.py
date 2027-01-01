"""telescope/lift.py — the `CERT-R1-NOISE-LIFT` STATE EXPOSURE (R1 training arm, s36).

WHAT R1 OWES, AND WHAT IT DOES NOT. `FORWARD_MECHANICS_RUN_QUEUE.md §4.4` is precise: the
endpoint-ledger's noise law is blocked by a TYPE OBSTRUCTION — FM.263–FM.265's corpus covariance Σ_x
lives in R0 output-logit-row gradient space, while FM.383–FM.385's field lives in the flattened R1
parameter space θ = (vec E, vec U), and no current FM map pushes the former into the latter. The
queue states the missing object literally: *"A future `CERT-R1-NOISE-LIFT` must define the complete
per-draw parameter transition Δθ_r(θ), enumerate or otherwise certify its moments, and then prove any
linearized transport law,"* and the R1 minibatch transition FM.255–FM.256 *"contains the ordered term
η² U_t (G_t^B)ᵀ G_t^B."*

R1 does NOT pay that certificate — the moment enumeration and the linearized transport law need
authority the telescope cannot manufacture (R1_PLAN §1.4). R1's obligation is narrower and exact:
EXPOSE the state the lift is a function of, at native fidelity, so the noise law can be built on a
real object instead of a posited one. `noise_lift_state` exposes, per training step:

  1. the per-draw parameter increment Δθ = θ_{t+1} − θ_t (parent-recovery: it reproduces the
     checkpoint delta EXACTLY — cell 11);
  2. the factored (E, U) SUBSTRATE SPLIT of Δθ (so the lift is coordinate-correct, not a flattened
     blob — the split reassembles to Δθ exactly);
  3. the ordered QUADRATIC UPDATE TERM η² U_t (G_t^B)ᵀ G_t^B as a named field (FM.255–FM.256 — the
     object the moment law needs and for which S1/S2/S3 per-context second moments are insufficient;
     cross-context products and higher moments live here).

WHAT STAYS OPEN, DISCLOSED — NOT EPSILONISED. The gate checks EXPOSURE FIDELITY, not that any noise
law closes. The linearized transport law, its stationarity / stability / independent-drive /
nonlinear-remainder authorities (FM.388's remainder is open), and the moment enumeration remain
`OPEN_AUTHORITY`, named as the next lift. `disposition` is `OPEN_AUTHORITY` on every returned state —
it is a state surface, never a certificate.

THE ONE RULE OF EVIDENCE. `noise_lift_state` reads banked checkpoints and caller-supplied per-draw
gradients; the substrate split and the quadratic term are pure array arithmetic. No hook, no live
forward — the gate proves this by proof-by-poison (cell 12 covers the tape/attribution surface; the
lift arithmetic touches no model).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..sufficiency.void import Void
__all__ = ['NoiseLiftState', 'noise_lift_state']

@dataclass
class NoiseLiftState:
    """The per-step state surface the R1 noise lift is a FUNCTION OF (exposure, never a certificate).

    Every field is exposed at native fidelity; NO field asserts a noise law. `disposition` is always
    `OPEN_AUTHORITY` (the linearized transport law + moment enumeration are the named next lift)."""
    dtheta: list
    substrate_split: list
    reassembly_residual: float
    quad_term: list
    per_draw_grads: list
    E_shape: tuple
    U_shape: tuple
    n_steps: int
    disposition: str = 'OPEN_AUTHORITY'
    open_authority: tuple = ('linearized_transport_law', 'moment_enumeration', 'FM388_nonlinear_remainder', 'stationarity', 'stability', 'independent_drive')
    void: object = None

def _flat(EU):
    """Flatten an (E, U) checkpoint into θ = concat(vec E, vec U) with the declared shapes."""
    E = np.asarray(EU[0], np.float64)
    U = np.asarray(EU[1], np.float64)
    return (np.concatenate([E.ravel(), U.ravel()]), E.shape, U.shape)

def noise_lift_state(backend, checkpoints, corpus, *, substrate='EU', learning_rate=None, per_draw_grads=None, u_of=None):
    """EXPOSE (never certify) the per-draw parameter transition Δθ_r(θ) and the ordered quadratic
    term η² U_t (G_t^B)ᵀ G_t^B on a training trajectory (R1_PLAN §6).

    `checkpoints`     : ordered θ checkpoints in the factored (E, U) substrate — each an `(E, U)`
                        pair (arrays). At least two are needed for one step.
    `corpus`          : the training corpus the per-draw gradients were taken on (carried for
                        provenance; the exposure arithmetic consumes `per_draw_grads`).
    `learning_rate`   : η (a scalar, or a per-step sequence of length `n_steps`).
    `per_draw_grads`  : `[G_t^B]` per step — each `G_t^B` a 2-D array whose Gram `(G_t^B)ᵀ G_t^B`
                        premultiplies `U_t` in FM.255–FM.256. Length `len(checkpoints) − 1`.
    `u_of`            : optional `(E,U) -> U_t` override; defaults to the checkpoint's own U factor.

    Returns a `NoiseLiftState`. `dtheta` ties the checkpoint delta EXACTLY; `substrate_split`
    reassembles to `dtheta` exactly (`reassembly_residual → 0`); `quad_term` is the hand-computable
    FM.255–FM.256 object. The noise LAW stays `OPEN_AUTHORITY`. `backend` is accepted for the general
    from-weights recompute path and is NOT required to run any forward for the exposure arithmetic.

    Fewer than two checkpoints → `VOID(empty_input)` (no step to expose)."""
    ck = list(checkpoints)
    n_steps = len(ck) - 1
    if n_steps < 1:
        return NoiseLiftState(dtheta=[], substrate_split=[], reassembly_residual=float('nan'), quad_term=[], per_draw_grads=[], E_shape=(), U_shape=(), n_steps=0, void=Void('empty_input', {'n_checkpoints': len(ck)}))
    thetas, E_shape, U_shape = ([], None, None)
    U_factors = []
    for c in ck:
        theta, es, us = _flat(c)
        if not np.all(np.isfinite(theta)):
            return NoiseLiftState(dtheta=[], substrate_split=[], reassembly_residual=float('nan'), quad_term=[], per_draw_grads=[], E_shape=es, U_shape=us, n_steps=0, void=Void('non_finite_input', {'where': 'checkpoint'}))
        if E_shape is None:
            E_shape, U_shape = (es, us)
        elif (es, us) != (E_shape, U_shape):
            raise ValueError(f'noise_lift_state: checkpoint substrate shapes drift {(es, us)} != {(E_shape, U_shape)}')
        thetas.append(theta)
        U_factors.append(np.asarray(c[1] if u_of is None else u_of(c), np.float64))
    n_E = int(np.prod(E_shape)) if E_shape else 0
    if learning_rate is None:
        etas = [None] * n_steps
    elif np.isscalar(learning_rate):
        etas = [float(learning_rate)] * n_steps
    else:
        etas = [float(x) for x in learning_rate]
        if len(etas) != n_steps:
            raise ValueError(f'noise_lift_state: learning_rate sequence has {len(etas)} entries for {n_steps} steps')
    grads = None if per_draw_grads is None else list(per_draw_grads)
    if grads is not None and len(grads) != n_steps:
        raise ValueError(f'noise_lift_state: per_draw_grads has {len(grads)} entries for {n_steps} steps')
    dthetas, splits, quads, gout = ([], [], [], [])
    reassembly = 0.0
    for t in range(n_steps):
        dtheta = thetas[t + 1] - thetas[t]
        dvecE, dvecU = (dtheta[:n_E], dtheta[n_E:])
        reassembly = max(reassembly, float(np.max(np.abs(np.concatenate([dvecE, dvecU]) - dtheta), initial=0.0)))
        dthetas.append(dtheta)
        splits.append((dvecE.copy(), dvecU.copy()))
        if grads is not None and etas[t] is not None:
            G = np.asarray(grads[t], np.float64)
            if G.ndim != 2:
                raise ValueError(f'noise_lift_state: per_draw_grads[{t}] must be 2-D (draws × dim), got shape {G.shape}')
            gram = G.T @ G
            U_t = U_factors[t]
            if U_t.shape[1] != gram.shape[0]:
                raise ValueError(f'noise_lift_state: U_t columns {U_t.shape[1]} do not match the gradient Gram dim {gram.shape[0]} at step {t}')
            quad = etas[t] ** 2 * (U_t @ gram)
            quads.append(quad)
            gout.append(G)
        else:
            quads.append(None)
            gout.append(None if grads is None else np.asarray(grads[t], np.float64))
    return NoiseLiftState(dtheta=dthetas, substrate_split=splits, reassembly_residual=float(reassembly), quad_term=quads, per_draw_grads=gout, E_shape=tuple(E_shape), U_shape=tuple(U_shape), n_steps=n_steps, disposition='OPEN_AUTHORITY', void=None)
