"""construct/ — the CONSTRUCT half of the white-box method: plant a known circuit on a frozen GPT-2, read it exact.

The reads (from_weights_fan, neuron_decompose, ...) recover structure; these primitives PUT structure there, so the read
has a ground truth to recover. Every primitive is self-gating by the establishment-tie: plant it → read it with
from_weights_fan → the residual-0 fan recovers the planted answer (sign + magnitude match the planted gain). Gated by
`python atlas_tools/gates.py --construct-check`.

The clean core (★):
  basis    — orthonormal_1ortho (the e35 1-orthogonal LayerNorm-readable basis), overlap_direction, _orthonormal,
             _ortho_to_ones
  plant    — plant_neuron (c_fc read / c_proj write / bias threshold), inert_scaffold, inject, set_readout
  idioms   — pm_pair (±, gelu(x)−gelu(−x)=x), abs_pair (|x|), comparator (a−b), plant_conjunction (soft AND)
  reading  — read_ratio (the σ-shadow law: ratios cancel σ exactly), ratios_match (additivity verification)

The fold-after (☆):
  attention — plant_copy_head (the magnet→saturated-copy idiom, multi-position; e34/e70)
  dynamics  — recurrence_run (the integrator driver), plant_restoring (monostable/bistable landscape +
              the state/correction split — the CHIDI-T tie), derive_stability (e6_predict), basin_share (e72)
  learn     — the credit rule (plant_plastic_readout / eligibility_step / credit_update / credit_run; e21) +
              SGD-discovery (set_plastic / mask_plastic / sgd_discover; e63/e73)

Promoted from AFFECT-ATLAS's SUBSTRATE_COOKBOOK.md — the GENERAL "plant + read exact" method; the affect SEMANTICS
(fear/valence, DEV=50/BG=8.0) and worlds stay in AFFECT-ATLAS and pull these via its bridge. The planting is
GPT-2-weight-layout-specific by design (the affect substrate is gpt2; the reads are already multi-arch).

RELATIVE imports below (the Pass-2 lesson: `construct`/`affect` names are not unique across the sibling repos).
"""
from atlas_whitebox._optional_extras import import_optional as _wb_import_optional, from_optional_one as _wb_from_optional_one
World = _wb_from_optional_one('atlas_whitebox.construct.world', 'World', extra='optional')
build_model = _wb_from_optional_one('atlas_whitebox.construct.world', 'build_model', extra='optional')
inject_and_read = _wb_from_optional_one('atlas_whitebox.construct.world', 'inject_and_read', extra='optional')
two_pass_gate = _wb_from_optional_one('atlas_whitebox.construct.world', 'two_pass_gate', extra='optional')
DEV = _wb_from_optional_one('atlas_whitebox.construct.world', 'DEV', extra='optional')
FIRST_TOK = _wb_from_optional_one('atlas_whitebox.construct.world', 'FIRST_TOK', extra='optional')
BG = _wb_from_optional_one('atlas_whitebox.construct.world', 'BG', extra='optional')
from atlas_whitebox.construct.field import plant_field, calibrate_theta, read_field, predict_emission, run_sequence, field_inject, gelu_new, ln2_read, fate as field_fate
from atlas_whitebox.construct.basis import orthonormal_1ortho, overlap_direction, _orthonormal, _ortho_to_ones
from atlas_whitebox.construct.plant import plant_neuron, inert_scaffold, inject, set_readout
from atlas_whitebox.construct.idioms import pm_pair, abs_pair, comparator, plant_conjunction
from atlas_whitebox.construct.reading import read_ratio, ratios_match
from atlas_whitebox.construct.attention import plant_copy_head
from atlas_whitebox.construct.dynamics import recurrence_run, plant_restoring, derive_stability, basin_share
from atlas_whitebox.construct.learn import plant_plastic_readout, eligibility_step, credit_update, credit_run, set_plastic, mask_plastic, sgd_discover
PROPOSAL_FRAME_VERSION = 1
