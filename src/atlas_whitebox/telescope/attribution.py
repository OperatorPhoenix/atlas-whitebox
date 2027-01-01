"""telescope/attribution.py — FM.765 the THREE-TERM hybrid trajectory calculus (R1, s36).

THE COORDINATE WHOSE ABSENCE PRODUCED G1. `FM_MINING.md §2` finds nearly half of all refutations are
one mistake — group G1, *the discrete branch / re-decision / keyed-strike event omitted by a
smooth/fixed-branch coordinate used across a jump* (C2, C38, C41, C42, C48, C91, C100, T26). C91
states it verbatim: divergence occurred "at discrete re-decision boundaries, exactly the event term a
fixed-branch coordinate omits." The mechanics parent is FM.765 (C101, §55.8): trajectory attribution
is a THREE-term calculus, not a scalar,

    z'_{t+1} − z_{t+1}
      = [F'_t^{b'_t}(z'_t) − F_t^{b'_t}(z'_t)]      (persistent edit, edited branch)
      + [F_t^{b'_t}(z'_t) − F_t^{b_t}(z'_t)]        (discrete branch / tape / committee jump)
      + [F_t^{b_t}(z'_t) − F_t^{b_t}(z_t)]          (state propagation, base branch).

The MIDDLE term "is an event value and CANNOT be absorbed by a Jacobian." Every G1 refutation is a
scalar/smooth account that dropped it. `attribute_step` returns it AS A VALUE — never linearized into
`step_linop`, never diagonalized. On a no-branch step (`base_branch == edited_branch`) the middle
term is EXACTLY zero. The gate's cell 7 (a base/edited pair with a KNOWN discrete branch jump) fails
for any reader that regresses to a diagonal/smooth-only account — the G1 refutation twin.

THE ONE RULE OF EVIDENCE. Every map is a from-weights recomputation. `backend` supplies two pure
from-weights step maps:

    backend.step(state, branch)         =  F_t^{branch}(state)        (BASE weights)
    backend.step_edited(state, branch)  =  F'_t^{branch}(state)       (EDITED weights — the persistent edit)

Neither installs a hook, neither runs a live mutated forward. `attribute_step` reads banked states;
the gate proves by proof-by-poison (cell 12) that it survives a `backend.recon.forward()` that
RAISES — because it never calls it.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
__all__ = ['ThreeTerm', 'attribute_step']

@dataclass
class ThreeTerm:
    """The exact FM.765 decomposition of `z'_{t+1} − z_{t+1}` into its three additive terms.

    `branch_jump` is the MIDDLE term — an event VALUE, returned as such. On a no-branch step it is
    exactly zero. `r_alg = ‖(persistent + branch_jump + propagation) − total‖_∞` closes the identity
    to the fp floor by construction; a nonzero `r_alg` is a bug in this reader, not a finding.
    `smooth_only = propagation` is the part a Jacobian/diagonal reader captures — `total −
    smooth_only` is exactly what such a reader omits (the persistent-edit + branch-jump terms), and
    it is reported so the omission is visible, not hidden."""
    persistent: np.ndarray
    branch_jump: np.ndarray
    propagation: np.ndarray
    total: np.ndarray
    reconstructed: np.ndarray
    r_alg: float
    smooth_only: np.ndarray
    branch_jump_norm: float
    is_no_branch: bool
    void: object = None

def attribute_step(backend, base_state, edited_state, base_branch, edited_branch):
    """The exact FM.765 three-term decomposition of one hybrid step (R1_PLAN §1.5(c), §4).

    `backend`       : an object exposing two PURE from-weights step maps —
                      `backend.step(state, branch)`        = F_t^{branch}(state)   (base weights),
                      `backend.step_edited(state, branch)` = F'_t^{branch}(state)  (edited weights).
                      Neither may hook or mutate a live forward.
    `base_state`    : z_t   (the base trajectory's state at t).
    `edited_state`  : z'_t  (the edited trajectory's state at t).
    `base_branch`   : b_t   (the base branch / active set / committee at t).
    `edited_branch` : b'_t  (the edited branch).

    Returns a `ThreeTerm`. The middle (branch-jump) term is the object G1 is named for: it is an
    EVENT VALUE and is returned as such, NOT absorbed into any Jacobian. On a no-branch step it is
    exactly zero.

    Provenance of the identity (each term differs by exactly one factor):
        persistent  = F'^{b'}(z') − F^{b'}(z')        (weights change; branch b', state z' fixed)
        branch_jump = F^{b'}(z')  − F^{b}(z')         (branch changes; weights base, state z' fixed)
        propagation = F^{b}(z')   − F^{b}(z)          (state changes; weights base, branch b fixed)
      telescoping the three collapses to  F'^{b'}(z') − F^{b}(z) = z'_{t+1} − z_{t+1} = total."""
    z_base = np.asarray(base_state, np.float64).ravel()
    z_edit = np.asarray(edited_state, np.float64).ravel()
    if z_base.shape != z_edit.shape:
        raise ValueError(f'attribute_step: base/edited states differ in shape {z_base.shape} vs {z_edit.shape}')
    if not (np.all(np.isfinite(z_base)) and np.all(np.isfinite(z_edit))):
        raise ValueError('attribute_step: states must be finite')

    def _vec(name, value):
        v = np.asarray(value, np.float64).ravel()
        if v.shape != z_base.shape:
            raise ValueError(f'attribute_step: {name} returned shape {v.shape}, expected {z_base.shape} (the step map must preserve the state dimension)')
        if not np.all(np.isfinite(v)):
            raise ValueError(f'attribute_step: {name} produced a non-finite state')
        return v
    f_base_edited_branch = _vec("step(z', b)", backend.step(z_edit, base_branch))
    f_base_edited_both = _vec("step(z', b')", backend.step(z_edit, edited_branch))
    f_edit_edited_both = _vec("step_edited(z', b')", backend.step_edited(z_edit, edited_branch))
    f_base_base = _vec('step(z, b)', backend.step(z_base, base_branch))
    persistent = f_edit_edited_both - f_base_edited_both
    branch_jump = f_base_edited_both - f_base_edited_branch
    propagation = f_base_edited_branch - f_base_base
    total = f_edit_edited_both - f_base_base
    reconstructed = persistent + branch_jump + propagation
    r_alg = float(np.max(np.abs(reconstructed - total), initial=0.0))
    is_no_branch = bool(base_branch == edited_branch)
    return ThreeTerm(persistent=persistent, branch_jump=branch_jump, propagation=propagation, total=total, reconstructed=reconstructed, r_alg=r_alg, smooth_only=propagation.copy(), branch_jump_norm=float(np.linalg.norm(branch_jump)), is_no_branch=is_no_branch, void=None)
