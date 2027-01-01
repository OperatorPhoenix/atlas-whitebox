"""dynamics/collapse.py — the collapse-as-limit-cycle readers (the letter/chart + P7 compression + T de-collapse).

Promoted from canon-parallels exp01/05/08 (CONNECTIONS C30). A repetition loop is a bounded, settled LIMIT CYCLE:
the choice-relevant STATE settles to a fixed point (canon P7 compression — distinct laps conflated), the output
MARGIN locks (P7 blocked correction), and the per-traversal entrenchment saturates (the Cyclic Budget Bound — no
closed loop self-amplifies without bound). Temperature is the de-collapse knob, governed by the lock margin.

These are the small NATIVE reads the experiment scripts compose over greedy rollouts (the rollout itself is
`harness.loop.greedy_rollout`; cycles are `harness.loop.detect_cycles`). The "letter" is the ATLAS_MAP scale-4
object; everything is read off the recon's own internals — no hook. Gated by `--dynamics-check` (the exp01 planted
aliasing/churn metric: a period-2 letter sequence is separated from a random walk)."""
import hashlib
import numpy as np

def letter_bits(internals, pos, layers=None):
    """The chart sign-pattern at position `pos`: concatenated sign(pre) over the chosen MLP layers (True = pre>0).
    For GELU the wall is pre=0 in folded coordinates, so sign(pre) over the neuron population identifies the active
    affine chart. `internals` is the recon's per-layer dict; layers=None → all layers. Returns a bool ndarray."""
    if layers is None:
        layers = sorted(internals.keys())
    return np.concatenate([np.asarray(internals[l]['pre'])[pos] > 0 for l in layers])

def letter_hash(bits):
    """A stable hash of a letter bit-vector, for exact chart-revisit counting."""
    return hashlib.blake2b(np.packbits(np.asarray(bits)).tobytes(), digest_size=16).hexdigest()

def hamming(bits_a, bits_b):
    """The number of walls that flipped between two letters — the chart-churn / multi-wall-jump size."""
    return int(np.count_nonzero(np.asarray(bits_a) != np.asarray(bits_b)))

def chart_churn(bits_seq):
    """Per-step fraction of walls that flip along a letter sequence: [hamming(b_t, b_{t-1})/n for t>0]. Low churn =
    a frozen chart (compression/aliasing); high churn = a fresh chart each step (healthy). The FULL-chart churn is
    the grain-NULL of P7 compression (the model keeps computing fresh charts even mid-loop); the faithful
    compression read is `same_phase_cos` on the residual STATE."""
    n = np.asarray(bits_seq[0]).size
    return [hamming(bits_seq[t], bits_seq[t - 1]) / n for t in range(1, len(bits_seq))]

def same_phase_cos(resids, p):
    """cos(resid_t, resid_{t−p}) along a sequence of residual states — the SAME-PHASE compression read (compare a
    state to one full lap `p` earlier). In a settled loop this → 1 (lap k ≈ lap k+1: the model can no longer tell
    how long it has looped = aliasing). Consecutive-step cos is period-confounded (a period-p loop cycles p distinct
    phases); same-phase is not. Returns [cos for t in p..len)."""
    out = []
    for t in range(p, len(resids)):
        a, b = (np.asarray(resids[t], np.float64), np.asarray(resids[t - p], np.float64))
        na, nb = (np.linalg.norm(a), np.linalg.norm(b))
        out.append(float(a @ b / (na * nb)) if na > 0 and nb > 0 else float('nan'))
    return out

def decollapse_pT(logits_row, token, T):
    """The per-step probability of STAYING in a formed loop at temperature T: softmax(logits/T)[token]. Read off
    the loop's own logits — no sampling. Falls monotone with T; the half-escape temperature T½ (p_T=0.5) scales
    with the lock margin (the sigmoid-of-margin/T law: deeper-locked loops need higher T). T flattens the choice
    surface — the external version of σ-flattening."""
    z = (np.asarray(logits_row, np.float64) - np.max(logits_row)) / T
    e = np.exp(z)
    return float(e[int(token)] / e.sum())

def half_escape_T(logits_row, token, tgrid):
    """The half-escape temperature T½ = the first T in `tgrid` (ascending) where decollapse_pT < 0.5, or None."""
    return next((T for T in tgrid if decollapse_pT(logits_row, token, T) < 0.5), None)
