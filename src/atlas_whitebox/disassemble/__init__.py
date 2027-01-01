"""disassemble/ — DISASSEMBLY-AS-A-READER (FRONTIER_PLAN §D1; the atlas-whitebox [089] lift).

`locate`/`characterize` answer WHERE structure is; this drawer answers WHAT DISCRETE OPERATION a locus computes.
A model makes a discrete BRANCH DECISION per input — a MUX routes a payload to token A vs B by sign(control u);
a router selects which source a copy head fetches by the argmax of its pattern. The decision is read EXACTLY off
the weights at the operating point (a pre-activation's sign, a pattern's argmax — the head's-wall/residual→0
discipline), never by a hook (docs/ATLAS_TOOLS.md). Disassembly DECODES the decision over a SET of inputs and
ties it to a GROUND-TRUTH event via mutual information + a KL→0 confusion — the §2.1 decoder discipline: recover
a KNOWN operation on a PLANTED circuit first, before trusting it on an unknown one.

  - branch_decision   — the discrete decision + the exact signed scalar it thresholds (a CERTIFIED sign);
                        locus kinds: ("gate", layer, (n_a, n_b)) / ("neuron", layer, j) / ("router", layer, head).
  - disassemble_branch — over an input set: the confusion + I(d;g) + H(g) + the deterministic-decode residuals
                        (mi_gap = H(g|d), kl); RECOVERED when I(d;g)==H(g) and kl→0.
  - decode_confusion  — the information decode between a decision array and a ground-truth array.

Native reads only (recompute-from-weights via `preact_account` / `pattern_margin`); backend-parametric. Gated by
`--disassemble-check` (`atlas_tools/_check_disassemble.py`): recon==model + the MUX/gate calibration (I(d;g)==H(g),
kl→0 machine-zero) + the broken-gate null (I≈0) + a genesis off-plant (report only)."""
from .branches import branch_decision, disassemble_branch, decode_confusion
__all__ = ['branch_decision', 'disassemble_branch', 'decode_confusion']
