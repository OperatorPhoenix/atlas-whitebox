# atlas-whitebox: Technical Reference

> Package coordinates, CLI and Python API reference, certificate status semantics, formal boundary IDs (`WB-B01`..`WB-B04`), compiled Lean 4 theorem anchors (`AtlasWhitebox`), and extended verification scripts for coding agents and technical specialists. For the human-first overview, see [README.md](README.md).

---

## 1. Package & Build Coordinates

| Field | Value |
| :--- | :--- |
| **PyPI Distribution** | `atlas-whitebox` (`v0.1.6`) |
| **Python Import Name** | `atlas_whitebox` (recommended alias `import atlas_whitebox as wb`) |
| **GitHub Repository** | `https://github.com/OperatorPhoenix/atlas-whitebox` |
| **Python Compatibility** | Python `>= 3.10` (`3.10–3.12` verified; run isolated with `python -I -B -O` on Python 3.10 and `python -I -P -B -O` on Python 3.11+) |
| **Core Runtime Dependencies (Zero-`torch`)** | `numpy>=1.24`, `verification-kernel>=0.1.6,<0.2` (`0` `torch`, `0` `transformers`, `0` `safetensors`, `0` `scipy`, `0` `sympy` imported at module load or during core exact-$\mathbb{Q}$ verification) |
| **Optional Extras (Lazy-on-Use)** | `atlas-whitebox[torch]` (`torch>=2.1`), `atlas-whitebox[hf]` (`transformers>=4.40`, `safetensors>=0.4`), `atlas-whitebox[symbolic]` (`scipy>=1.11`, `sympy>=1.12`), `atlas-whitebox[all]` |
| **Lean 4 Root & Toolchain** | `AtlasWhitebox` on `leanprover/lean4:v4.32.1` + `mathlib@v4.32.1` (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]`) |
| **Compiled Lean 4 Inventory (`public_theorem_index.json`)** | `322` compiled modules; `5,305` primary declarations; `3,813` explicit primary theorems (`3,651` `law`, `162` `point`); `1,626` compiler auxiliaries |
| **Upstream Lean Pillars** | `verification-kernel`, `formal-mathematics`, `exact-numerics`, `economic-networks`, `algebraic-inference`, `relic`, `sequence-optim` |
| **License** | MITNC-1.1 (`LicenseRef-MITNC-1.1`) (`LICENSE`; citation metadata in `CITATION.cff`) |

---

## 2. Public CLI & Python API Reference

### 2.1 CLI Entrypoints

```bash
python -I -B -O -m atlas_whitebox self-check
python -I -B -O -m atlas_whitebox inspect
python -I -B -O -m atlas_whitebox boundary
python -I -B -O -m atlas_whitebox boundary --id WB-B01
```

### 2.2 Core Python Certifiers & Auditors

| Entrypoint | Mathematical Role | Key Inputs & Return Semantics |
| :--- | :--- | :--- |
| `certify_normalized_readout_flip_radius(deltas, ...)` | Equal-bias normalized readout relative fan flip radius $r^\star = M / G = \sum f_i / \sum \|f_i\|$ | Exact dyadic `Fraction` inputs; checks `D > 0`, `eps > 0`, `bias_diff == 0`, `M > 0`, and optional `margin` consistency. Withholds radius (`flip_radius_exact = None`, `holds = False`, `applicability_status = "refuted"` or `certificate_status = "bounded_incomplete"`) when any premise fails. |
| `certify_swiglu_four_channel_diff(Wg, Wv, Wd, dWg, dWv, dWd, x)` | Zero-residual 4-channel nonlinear `SwiGLU` weight-diff decomposition (`Ch1..Ch4`) | Evaluates exact $\mathbb{Q}$ `quadratic_silu` proxy $\tilde\phi(z) = z/2 + z^2/4$ in the executable telescoping partition (distinct from Lean's `PD2` emergent-delta partition); checks `formal_constants["channel_count"] == "4"` and exact `0` vector residual. |
| `certify_swiglu_zero_ghost_merge(Wg, Wv, Wd, S_kept, S1, S2, x)` | Disjoint prune-and-graft `SwiGLU` slot merge verification | Checks partition coverage and pairwise disjointness of `(S_kept, S1, S2)`; certifies `ghost_cross_term_l1_exact == "0"` alongside `certify_swiglu_bilinear_ghost(...)` (`-23/16` ghost witness). |
| `certify_swiglu_subspace_firewall(...)` | All-order nonlinear `SwiGLU` subspace invariance firewall | Checks dual-kernel projector annihilation $W_g (I - P) = 0$ and $W_u (I - P) = 0$ in exact $\mathbb{Q}$; refuses nonzero nullspace residual or degenerate $W d = 0$. |
| `certify_swiglu_cubic_gauge_invariance(...)` | 1-parameter diagonal linear-branch gauge invariance $(u_j, d_j) \mapsto (\alpha_j u_j, \alpha_j^{-1} d_j)$ | Checks $\forall j, \alpha_j \neq 0$ (`hα`) in exact $\mathbb{Q}$ (`0` discrepancy); fails closed if any $\alpha_j = 0$. |
| `certify_aggregate_attention_write(O, V, p, p_prime, ...)` | Fixed-value aggregate attention write identifiability | Exact rational RREF rank tests (no float SVD) discharging `hO`, `hV`, `hs`, `hs'`. Supports `assume_injective_O=True` with mandatory `evidence_ref_O`, emitting `certificate_status = "conditional"`, `holds = False`, `conditional_holds = True`. |
| `certify_rdt_pullback_comp(f_fn, g_fn, dec_fn, dom, ...)` | Two-route contravariant Region-Decision Topology (RDT) pullback $(G \circ F)^* D = F^*(G^* D)$ | Checks exact pointwise and cell equality across finite domain `dom`; flags stage-order swaps via `composed_override` (`mismatches > 0`). |
| `audit_whitebox_fan_stream_resumable(stream, ...)` & `certify_whitebox_fan_stream_resumable(...)` | Resumable exact dyadic streaming across extreme scales ($2^{-1074}$, $2^{-600}$, $2^{54}$, $10^{308}$) | Zero `.limit_denominator`; hashes input prefix into `stream_word_sha256` and model parameters via `wb_model_digest(...)`; bit-identical `result_sha256` across any `stop_after` / `resume` split. |
| `verify_wb_receipt_integrity(receipt)` | Fail-closed receipt integrity verification | Validates `decision_projection_sha256`, `wb_receipt_sha256`, embedded `verification_kernel.verify_verdict(receipt["verdict"])`, 4-class hypothesis provenance (`verified`, `inherited`, `assumed`, `unresolved`), 4 applicability states (`unconditionally_applicable`, `conditionally_applicable`, `unresolved`, `refuted`), and algebraic-tier overclaim guards. |

### 2.3 Core Integrity Contracts

- `audit_whitebox_fan_stream_resumable` accumulates in exact dyadic `Fraction` arithmetic (zero `.limit_denominator`), verifies input-prefix integrity against `stream_word_sha256`, and produces bit-identical `result_sha256` across any pause/resume split (including $2^{-1074}$, $2^{-600}$, $2^{54}$, and $10^{308}$).
- Projected fan margin $M = \sum w_k \delta_k$ and gross mass $G = \sum |w_k \delta_k|$ come from the identical effective contributions ($0 < r^\star = M / G \le 1$). Inconsistent supplied margins or violated premises ($D \le 0$, $\varepsilon \le 0$, $c_t \ne c_j$, $M \le 0$, paused stream) withhold the radius (`bound_available = 0`, `upper_bound = None`). Non-finite (`NaN`, `±Inf`) or `bool` inputs raise `ValueError`.
- Every receipt binds `proposition_id`, `proposition_statement`, `theorem_applicability`, `formal_constants`, `interpretation_tier`, `conditional_holds`, and `verification-kernel` verdict fields into `decision_projection_sha256` and `wb_receipt_sha256`.
- Companion `audit_*`, `certify_*`, and `resumable_audit` entrypoints agree 1-to-1 across normal, subnormal, cancellation, overflow, and non-finite inputs.

---

## 3. Formal Mathematical Boundaries (`WB-B01`..`WB-B04`)

### `WB-B01`: Native Weight Recomputation Required
Exact-read zero-residual verification recomputes algebraically from raw weight tensors. Forward activation hooks, patching, and learned surrogates (SAEs, transcoders, linear probes) are non-authoritative.

### `WB-B02`: Equal-Bias Normalized Readout Shell Only
`equal_bias_normalized_readout_sharp_flip_iff_any_radius` requires four hypotheses: `hD` ($D > 0$), `heps` ($\varepsilon_{\text{norm}} > 0$), `hc` ($c_t = c_j$, equal class biases), and `hM` ($M = \sum f_i > 0$). Outside the certified ball or under unequal biases (such as a nonzero `LayerNorm` bias vector), radial sign-homogeneity breaks and no stability radius is emitted.

### `WB-B03`: Dual-Kernel Annihilation for Nonlinear Subspace Firewalls
Linear concept erasure (LEACE) leaves exact quadratic leakage via antipodal `SwiGLU` pairs ($\mathrm{SiLU}(z)z + \mathrm{SiLU}(-z)(-z) = z^2$). All-order invariance requires projector annihilation $P s = 0$ across both gate ($W_g$) and up ($W_u$) branches prior to Hadamard multiplication.

### `WB-B04`: Exact Dyadic Certificates vs. Pretrained Checkpoint Regimes
Core executable certifiers run in exact dyadic `Fraction` arithmetic and fail closed on non-finite inputs, while live `float64`/`bfloat16` model loaders sit behind optional `[torch]`/`[hf]` extras. Linear KV-cache nullspace firewalls (`kv_nullspace_edit_preserves_future_kv_cache_exact`) hold on direct linear $W_K, W_V$ stages and leak across intervening `RMSNorm`/MLP layers. Local offline pilots verified `13/13` checks across `6` cached open-weight model families (`9` snapshots). On dense pretrained checkpoints, cubic diagonalization currently attains partial (`0.44–0.55`) recovery, and wide-radius global guarantees across full 30-layer networks remain open.

---

## 4. Compiled Lean 4 Theorem Anchors & Manuscript Crosswalk

All theorem FQNs below are validated against `public_theorem_index.json` (`AtlasWhitebox`, `v0.1.6`):

| Capability Key | Compiled Lean 4 Theorem FQN |
| :--- | :--- |
| `aggregate_attention_write` | `AtlasWhitebox.Attention.AggregateAttentionWrite.fixed_value_aggregate_iff` |
| `kv_nullspace_firewall` | `AtlasWhitebox.Attention.AutoregressiveKVCacheFirewallAndTurnTransplant.kv_nullspace_edit_preserves_future_kv_cache_exact` |
| `normalized_readout_flip_radius` | `AtlasWhitebox.DecisionContracts.NormalizedReadoutFlipRadius.equal_bias_normalized_readout_sharp_flip_iff_any_radius` |
| `control_flip_adversary` | `AtlasWhitebox.DecisionContracts.ControlFlipLaw.adversary_flips_of_gt_flipRadius` |
| `rdt_pullback_comp` | `AtlasWhitebox.RDT.CompositionalRDTAlgebra.pullbackDecision_comp` |
| `construct_readback_betti_bridge` | `AtlasWhitebox.Foundations.ConstructReadbackBettiBridge.construct_readback_identical_betti_spectrum` |
| `swiglu_bilinear_ghost` | `AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.linear_merge_bilinear_ghost_cross_terms` |
| `swiglu_zero_ghost_merge` | `AtlasWhitebox.Editing.ZeroInterferenceSwiGLUMerging.prune_and_graft_swiglu_zero_ghost` |
| `swiglu_cubic_gauge_invariance` | `AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.swigluCubicForm_gauge_invariant` |
| `swiglu_four_channel_diff` | `AtlasWhitebox.Editing.PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff` |
| `swiglu_subspace_firewall` | `AtlasWhitebox.Editing.NonlinearSwiGLULEACESubspaceFirewall.swiglu_projector_complete_nonlinear_invariance` |

Companion manuscript: `P03` (*Weight-Native Exact Transformer Forensics: Aggregate Attention Recovery, Four-Channel Nonlinear SwiGLU Algebra, Equal-Bias vs. General Flip-Radius Certificates, and Construct-Readback Betti Bridges*) in `github.com/OperatorPhoenix/open-library`.

Provenance: Research questions, mathematical architecture, and adversarial falsification standards were directed by Phoenix. Lean 4 formalizations and executable Python verifiers were co-developed with AI research agents and checked independently by the Lean 4 kernel (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]`).




### Citation and External Literature

Cite this repository via [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* sidebar) as `Phoenix (2027), atlas-whitebox, https://github.com/OperatorPhoenix/atlas-whitebox`. Primary external literature engaged across this package and companion manuscript P03 includes Shazeer (2020, `arXiv:2002.05202`), Meng, Bau, Andonian, and Belinkov (2022, `arXiv:2202.05262`), Belrose et al. (2023, `arXiv:2306.03819`), Bricken et al. (2023, Transformer Circuits Thread), Cunningham et al. (2023, `arXiv:2309.08600`), Anandkumar et al. (2014, `arXiv:1210.7559`), and Mueller et al. (2025, `arXiv:2504.13151`). Full bibliographic records and BibTeX templates live in [`open-library/REFERENCES.md`](https://github.com/OperatorPhoenix/open-library/blob/main/REFERENCES.md).

---

## 5. Extended Verification Recipes (`-B -O` Safe)

### 5.1 SwiGLU 4-Channel Nonlinear Diff & Zero-Ghost Merge Certificates

```python
from fractions import Fraction
import atlas_whitebox as wb
import verification_kernel as vk

rec_diff = wb.certify_swiglu_four_channel_diff(
    Wg=[[1, 2], [0, 1]],
    Wv=[[2, -1], [1, 1]],
    Wd=[[1, 1], [-1, 2]],
    dWg=[[Fraction(1, 4), 0], [0, Fraction(1, 2)]],
    dWv=[[0, Fraction(1, 2)], [Fraction(-1, 4), 0]],
    dWd=[[Fraction(1, 2), 0], [0, Fraction(-1, 4)]],
    x=[Fraction(3, 2), Fraction(-1, 2)],
)
verdict_diff = wb.verify_wb_receipt_integrity(rec_diff)
vk_checked = vk.verify_verdict(rec_diff["verdict"])
if not (verdict_diff.holds and vk_checked.holds and rec_diff["formal_constants"]["channel_count"] == "4"):
    raise RuntimeError("SwiGLU 4-channel diff verification failed")

rec_merge = wb.certify_swiglu_zero_ghost_merge(
    Wg=[[1, 0], [0, 1], [1, 1]],
    Wv=[[2, 1], [-1, 2], [1, -1]],
    Wd=[[1, 0, 1], [0, 1, -1]],
    S_kept=[0],
    S1=[1],
    S2=[2],
    x=[Fraction(1, 2), Fraction(3, 2)],
)
if not (wb.verify_wb_receipt_integrity(rec_merge).holds and rec_merge["summary"]["ghost_cross_term_l1_exact"] == "0"):
    raise RuntimeError("SwiGLU zero-ghost merge verification failed")
print("Block 1 PASS:", rec_diff["theorem_fqn"], rec_merge["theorem_fqn"])
```

### 5.2 Aggregate Attention Identifiability: Unconditional vs. Conditional Applicability

```python
from fractions import Fraction
import atlas_whitebox as wb

rec_exact = wb.certify_aggregate_attention_write(
    O=[[1, 0], [0, 1]],
    V=[[1, 0], [0, 1]],
    p=[Fraction(1, 3), Fraction(2, 3)],
    p_prime=[Fraction(1, 3), Fraction(2, 3)],
)
if not (rec_exact["holds"] and rec_exact["certificate_status"] == "exact"):
    raise RuntimeError("Expected unconditional exact certificate")

rec_cond = wb.certify_aggregate_attention_write(
    O=[[1, 0], [0, 1]],
    V=[[1, 0], [0, 1]],
    p=[Fraction(1, 3), Fraction(2, 3)],
    p_prime=[Fraction(1, 3), Fraction(2, 3)],
    assume_injective_O=True,
    evidence_ref_O="reference:caller-assumed-hO",
)
wb.verify_wb_receipt_integrity(rec_cond)
if rec_cond["holds"] or not rec_cond["conditional_holds"] or rec_cond["certificate_status"] != "conditional":
    raise RuntimeError("Expected conditional applicability downgrade")
print("Block 2 PASS:", rec_exact["certificate_status"], rec_cond["certificate_status"])
```

### 5.3 Normalized Readout Flip Radius, Margin Binding & Two-Route RDT Pullback

```python
from fractions import Fraction
import atlas_whitebox as wb

rec_rad = wb.certify_normalized_readout_flip_radius([2, -1])
if not (wb.verify_wb_receipt_integrity(rec_rad).holds and rec_rad["summary"]["flip_radius_exact"] == "1/3"):
    raise RuntimeError("Expected exact flip radius 1/3")

rec_bad = wb.certify_normalized_readout_flip_radius([2, -1], margin=6)
wb.verify_wb_receipt_integrity(rec_bad)
if rec_bad["holds"] or rec_bad["summary"]["flip_radius_exact"] is not None:
    raise RuntimeError("Expected refuted refusal on inconsistent supplied margin")

dom = [0, 1, 2, 3, 4]
f_fn = lambda x: (2 * x + 1) % 5
g_fn = lambda y: (y * y) % 5
dec_fn = lambda z: z in (0, 1)
rec_rdt = wb.certify_rdt_pullback_comp(f_fn, g_fn, dec_fn, dom)
if not wb.verify_wb_receipt_integrity(rec_rdt).holds:
    raise RuntimeError("RDT pullback composition failed")
swapped = wb.compose_stage_maps(f_fn, g_fn, dom)
rec_swap = wb.certify_rdt_pullback_comp(f_fn, g_fn, dec_fn, dom, composed_override=swapped)
wb.verify_wb_receipt_integrity(rec_swap)
if rec_swap["holds"] or rec_swap["summary"]["mismatches"] == 0:
    raise RuntimeError("Expected RDT stage-order swap to be caught")
print("Block 3 PASS:", rec_rad["summary"]["flip_radius_exact"], rec_bad["theorem_applicability"]["applicability_status"], rec_swap["summary"]["mismatches"])
```

### 5.4 Exact Dyadic Resumable Fan Stream Across Subnormals ($2^{-600}$), Cancellation ($2^{54}$) & Weights

```python
from fractions import Fraction
import json
import atlas_whitebox as wb

stream = [2.0 ** -600, float(2 ** 54), -float(2 ** 54), 1e308, -1e308]
md = wb.wb_model_digest({"W_out": [[1.0, -0.5], [0.25, 0.75]]})

full = wb.audit_whitebox_fan_stream_resumable(stream, model_digest=md)
part = wb.audit_whitebox_fan_stream_resumable(stream, stop_after=2, model_digest=md)
resumed = wb.audit_whitebox_fan_stream_resumable(stream, resume=part["checkpoint"], model_digest=md)

if json.dumps(full, sort_keys=True) != json.dumps(resumed, sort_keys=True):
    raise RuntimeError("Resumable stream parity mismatch")

cert = wb.certify_whitebox_fan_stream_resumable([[(2, Fraction(1, 2))], [(-1, Fraction(1, 4))]], model_digest=md)
if not (wb.verify_wb_receipt_integrity(cert).holds and cert["summary"]["flip_radius_exact"] == "3/5"):
    raise RuntimeError("Weighted resumable stream certificate failed")
print("Block 4 PASS:", full["result_sha256"][:16], cert["summary"]["flip_radius_exact"])
```
