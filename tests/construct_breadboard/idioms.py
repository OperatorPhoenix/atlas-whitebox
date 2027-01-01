"""construct/idioms.py — the signed-arithmetic GELU idioms (the math-clean core of the planting alphabet).

GELU is one-sided, but a PAIR of neurons reconstructs exact signed arithmetic:

  - `gelu(x) − gelu(−x) = x`  EXACTLY (the tanh terms cancel) — the ±-PAIR (`pm_pair`): an exact linear read of a
    signed input. (e39: the net reads its OWN carried fear and writes a signed decay.)
  - `gelu(x) + gelu(−x) = |x|`-shaped bump — the ABS-PAIR (`abs_pair`): a proximity / approach-avoidance magnitude
    (e49 Miller; |x| via gelu(x)+gelu(−x)).
  - TWO ±-pairs onto one readout with OPPOSITE write signs → readout = a − b — the COMPARATOR (`comparator`): a
    second-order / prediction-error primitive (e74).
  - a single neuron reading Σ G·E[A_i] over a threshold → fires only when ALL inputs clear it — the CONJUNCTION
    (`plant_conjunction`, e50/e61).

Each plants onto a GPT-2 `mlp` (Conv1D: c_fc[:, n] = read, c_proj[n, :] = write — see construct.plant). Promoted from
AFFECT-ATLAS; the affect SEMANTICS stay, the arithmetic is general. The exactness (gelu(x)−gelu(−x)=x) means the
read closes to residual 0 BY CONSTRUCTION — the ±-pair is an identity, not a fit.
"""
import numpy as np
from atlas_whitebox.construct.plant import plant_neuron

def pm_pair(mlp, n0, n1, read_dir, write_dir, read_gain=1.0, write_gain=1.0):
    """The ±-PAIR (gelu(x)−gelu(−x)=x): neuron n0 reads +read_gain·read_dir → writes +write_gain·write_dir; neuron n1
    reads −read_gain·read_dir → writes −write_gain·write_dir. The net write toward write_dir is then EXACTLY linear
    (odd) in the injected read_dir component — a signed linear self-read through the one-sided GELU. Returns (n0, n1)."""
    plant_neuron(mlp, n0, read_dir, write_dir, +read_gain, +write_gain)
    plant_neuron(mlp, n1, read_dir, write_dir, -read_gain, -write_gain)
    return (n0, n1)

def abs_pair(mlp, n0, n1, read_dir, write_dir, read_gain=1.0, write_gain=1.0):
    """The ABS-PAIR (gelu(x)+gelu(−x) → a |x|-shaped bump): neuron n0 reads +read_gain·read_dir → +write_gain·write_dir;
    neuron n1 reads −read_gain·read_dir → +write_gain·write_dir (SAME write sign). The net write toward write_dir is
    EVEN in the injected component (a magnitude / proximity bump — Miller's approach-avoidance). Returns (n0, n1)."""
    plant_neuron(mlp, n0, read_dir, write_dir, +read_gain, +write_gain)
    plant_neuron(mlp, n1, read_dir, write_dir, -read_gain, +write_gain)
    return (n0, n1)

def comparator(mlp, neurons, read_a, read_b, write_dir, read_gain=1.0, write_gain=1.0):
    """The COMPARATOR (a − b): TWO ±-pairs onto one `write_dir` readout with OPPOSITE write signs. `neurons` = four
    neuron indices (n0,n1,n2,n3); the a-pair (n0,n1) writes +(read_a component), the b-pair (n2,n3) writes −(read_b
    component), so the net write toward write_dir reads EXACTLY a − b (the difference of two injected signals — a
    prediction-error / second-order affect, e74). Returns the four neuron indices."""
    n0, n1, n2, n3 = neurons
    pm_pair(mlp, n0, n1, read_a, write_dir, +read_gain, +write_gain)
    pm_pair(mlp, n2, n3, read_b, write_dir, +read_gain, -write_gain)
    return (n0, n1, n2, n3)

def plant_conjunction(mlp, n, dirs, write_dir, theta, gain=1.0, write_gain=1.0):
    """The CONJUNCTION: neuron n reads Σ gain·E[A_i] over `dirs` (c_fc[:, n] = gain·Σ dir) with bias = −theta, so it
    fires (and writes write_gain·write_dir) only when the SUM of the injected components clears theta — a soft AND
    (one input alone stays below theta, all inputs together clear it). For "A AND not-B", pass −E[B] as one of `dirs`
    with a LOW theta — but note (e61 CARE caveat): absence-of-input is NOT a positive input, so an "A and not-B" gate
    fires on A alone unless B is actively injected to push it back below theta. Returns n."""
    s = np.zeros(mlp.c_fc.weight.shape[0], np.float64)
    for direction in dirs:
        s = s + gain * np.asarray(direction, np.float64)
    plant_neuron(mlp, n, s, write_dir, read_gain=1.0, write_gain=write_gain, threshold=theta)
    return n
