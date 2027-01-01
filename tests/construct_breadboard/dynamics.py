"""construct/dynamics.py — recurrence, restoring landscapes, and the state/correction split (the CHIDI-T tie).

A frozen feedforward net becomes a DYNAMICAL system when a Python loop carries a state across forward passes: one
feedforward per tick (so the read stays exact, no intra-pass loop), the net writes a correction, the loop integrates
it. The pieces:

  - `recurrence_run` — the integrator driver (e20/e34/e38 recurrence + e68/e71/e72 settlement): x ← clip(decay·x +
    correction), reading the net's correction at each tick.
  - `plant_restoring` — a LANDSCAPE neuron. MONOSTABLE: a restoring force toward a setpoint (one attractor). BISTABLE:
    positive feedback (a barrier + two basins). The state/correction SPLIT (the direct CHIDI-T tie): the readout reads
    the carried STATE on `state_dir`, the loop integrates the CORRECTION on a SEPARATE `corr_dir` (the e20/e34 split,
    so the readout reads the state cleanly, not the in-pass correction).
  - `derive_stability` — the e6_predict discipline: read the correction's slope from the weights → the fixed point + the
    map multiplier (1+dΔ/dx); a non-attractor is DERIVED, not just observed.
  - `basin_share` — settle a GRID of starts → the fraction landing in a target region (the multi-chain principle over
    the whole start space, e72's basin map).

Promoted from AFFECT-ATLAS (e5/e20/e34/e38/e68/e71/e72). The restoring neuron is a single GELU neuron (as in e68/e71/
e72); the correction it writes is monotonic-restoring (GELU-shaped) over the injected state range, not exactly linear —
read the trajectory + the multiplier, not an exact slope. Gate (in `--construct-check`): monostable converges to its
setpoint with multiplier < 1; bistable has a forbidden basin (share > 0) the monostable collapses (share 0).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
import numpy as np
torch = _wb_import_optional('torch', extra='torch')
from atlas_whitebox.construct.plant import plant_neuron, _t

def recurrence_run(correction_fn, x0, n_ticks=14, clip=(0.0, 10.0), decay=1.0):
    """The integrator loop (the recurrence is in Python — one feedforward per tick, so the read stays exact). Each tick:
    read the net's correction at the current state via `correction_fn(x) -> float` (the caller reads it native from the
    weights), then x ← clip(decay·x + correction). `clip=None` disables clipping. Returns the trajectory [x0, x1, ...]."""
    x = float(x0)
    traj = [x]
    for _ in range(n_ticks):
        x = decay * x + float(correction_fn(x))
        if clip is not None:
            x = float(np.clip(x, clip[0], clip[1]))
        traj.append(x)
    return traj

def plant_restoring(mlp, n, state_dir, gain, setpoint, corr_dir=None, bistable=False):
    """Plant a RESTORING / LANDSCAPE neuron `n` (e5/e68/e71/e72). MONOSTABLE (`bistable=False`): reads `state_dir` →
    writes −gain·corr_dir, with bias += gain·setpoint·corr_dir, so the correction ≈ gain·(setpoint − x) and the loop
    converges to `setpoint` (one attractor). BISTABLE (`bistable=True`): positive feedback — writes +gain·corr_dir, bias
    += −gain·setpoint·corr_dir, so a barrier at ≈ setpoint and attractors at the clip bounds (two basins). `corr_dir`
    defaults to `state_dir` (the e68 self-correcting form); pass a SEPARATE `corr_dir` for the e20/e34 STATE/CORRECTION
    SPLIT — the readout reads `state_dir` cleanly, the loop integrates the correction on `corr_dir` (the CHIDI-T tie).
    Adds to the MLP's c_proj bias (does not overwrite it). Returns n."""
    corr_dir = state_dir if corr_dir is None else np.asarray(corr_dir, np.float64)
    state_dir = np.asarray(state_dir, np.float64)
    sign = +1.0 if bistable else -1.0
    plant_neuron(mlp, n, state_dir, corr_dir, read_gain=1.0, write_gain=sign * gain, threshold=None)
    with torch.no_grad():
        bias = np.asarray(mlp.c_proj.bias.detach().double().numpy(), np.float64) + -sign * gain * setpoint * corr_dir
        mlp.c_proj.bias = torch.nn.Parameter(_t(bias))
    return n

def derive_stability(xs, corrections):
    """The e6_predict stability derivation: from the net's correction Δ(x) read at points `xs`, the local slope dΔ/dx,
    the map multiplier 1+dΔ/dx (< 1 ⇒ a stable attractor; ≥ 1 ⇒ no attractor / a repeller), and the fixed point (Δ=0).
    A non-attractor is DERIVED here, not just observed in a trajectory. Returns {slope, multiplier, attractor, fixed_point}."""
    xs = np.asarray(xs, np.float64)
    c = np.asarray(corrections, np.float64)
    slope = float((c[-1] - c[0]) / (xs[-1] - xs[0]))
    fp = float(xs[0] - c[0] / slope) if abs(slope) > 1e-12 else None
    return {'slope': slope, 'multiplier': 1.0 + slope, 'attractor': bool(1.0 + slope < 1.0 - 1e-09), 'fixed_point': fp}

def basin_share(settle_fn, region_fn, lo=0.5, hi=9.5, n=9):
    """Settle a GRID of starts (the multi-chain principle over the whole start space, e72's basin map) and return the
    fraction landing in `region_fn`. `settle_fn(x) -> settled` runs the recurrence to convergence; `region_fn(settled) ->
    bool` tests membership in the target region. 1-D; for 2-D pass a flattened settle/region. Returns the share in [0,1]."""
    grid = np.linspace(lo, hi, n)
    return float(np.mean([bool(region_fn(settle_fn(float(x)))) for x in grid]))
