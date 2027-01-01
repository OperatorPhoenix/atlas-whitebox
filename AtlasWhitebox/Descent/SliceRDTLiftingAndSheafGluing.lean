import Mathlib
import AtlasWhitebox.RDT.DecisionTopologyNerve
import AtlasWhitebox.RDT.CertifiedCoverNerve
import EconomicNetworks.Hodge.DiscreteHodge
import EconomicNetworks.Foundations.CellularSheafObstruction
import EconomicNetworks.Foundations.GluingObstructionSpine
import EconomicNetworks.Hodge.CausalInterventionTransport
import AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature

/-!
# Slice-to-Global RDT Obstruction Lifting, 3-D Arch Non-Lifting Counterexample & Cover-Nerve `H⁰`/`H¹` Datasheet Sheaf Gluing

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` general-law extent) closure of two fundamental structural questions in Region-Decision
Topology (RDT) certification:
1. **Which certified 2-D / low-dimensional slice obstructions lift unconditionally to ambient
   `d`-dimensional space (`d = 4096`, etc.) — and which do NOT?**
2. **How do local linear datasheets / surrogates over a `CertifiedCoverNerve` glue into a global
   certificate via `CellularSheafObstruction` (`H⁰`/`H¹`) and `DiscreteHodge`?**

## Prior-Art Calibration & Honest Contribution Boundary (`#409`)
- **Cellular Sheaf & Gluing Foundations (`CONVERGENT_PRIOR_ART`):**
  - **Jakob Hansen & Robert Ghrist** (`arXiv:1808.01513`, *Toward a Spectral Theory of Cellular
    Sheaves*);
  - **Seely** (NeurReps 2025, `arXiv:2511.11092`) and **Volk** (`arXiv:2606.04227`, incremental
    edit rank-change bounds on `H⁰`/`H¹`).
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  Existing 2020–2026 2-D slice decision-boundary studies are purely empirical. This module proves
  the exact mathematical boundary of slice certification in Lean 4:
  1. **Unconditional Slice-to-Global Lifting (Section 1):** non-convexity (`¬ Convex`), midpoint
     flips, label occurrence, boundary adjacency (`BoundaryAdjacent`), intra-cell path-connectedness
     (`CellJoined`), 2-face Hodge/Harsanyi curl (`L² ≥ R²/4`, `L∞ ≥ |R|/4` against every global
     affine function), and principal 2-D plane `span{w, u}` Pre-Norm hyperboloid invariants
     (`apexRadius`, `vertexCurvature`, `asymptoticCosine`, `apexPoint`, `sheetPoint`) ALL lift
     identically from a 2-D affine slice to arbitrary ambient dimension `E`.
  2. **Sharp Converse — Concrete 3-D Parabolic Arch Counterexample (Section 2):** exhibits an
     explicit predicate `archClassifier (x, y, z) := decide (0 < x² + z - 1/2)` on `ℝ³` whose
     `z = 0` slice is strictly disconnected (`¬ CellJoined` across `x = 0`), YET whose ambient
     3-D positive region IS globally path-connected (explicit parabolic arch `(2s - 1, 0, 4s(1 - s))`
     satisfying `(2s - 1)² + 4s(1 - s) = 1` identically!), proving formally that slice
     disconnection does NOT lift without a codimension-1 wall certificate.
  3. **Cover-Nerve `H⁰`/`H¹` Datasheet Sheaf Gluing Unification (Section 3):** constructs the
     overlap graph `coverGraph` of any `CertifiedCoverNerve.BallCover`, equips it with any
     `CellularSheaf` of local datasheets, and proves global consistent sections `= H⁰`,
     `dim H¹ = 0 ↔` every overlap mismatch glues globally, nonzero `H¹` forces strictly positive
     irreducible harmonic `L²` energy `‖h‖² > 0`, abelian scalar mismatches obey exact cycle-residue
     `L²` + `L∞` (`|R| / |γ|`) floors (`GluingObstructionSpine`), and gluing obstructions survive
     every low-rank edit `rank(Δδ₀) < dim H¹` (`CellularSheafObstruction.obstruction_survives_low_rank_edit`).

## Main Results
1. **Section 1 — Slice-to-Global RDT Lifting Laws:**
   `affineSlice`, `affineSlice_convex_comb`, `slice_convex_of_global_convex`,
   `slice_nonconvex_lifts_global`, `slice_midpoint_flip_lifts_global`,
   `slice_labelOccurs_lifts_global`, `slice_boundaryAdjacent_lifts_global`,
   `slice_cellJoined_lifts_global`, `sliceParallelogram`, `slice_twoFaceCurl_global_affine_floors`,
   `principalPlane`, `principalPlaneWeight`, `principalPlane_norm_eq`,
   `principalPlane_inner_eq`, `principalPlane_prenormRead_eq`,
   `principalPlane_hyperboloid_invariants_exact_match`.
2. **Section 2 — 3-D Parabolic Arch Disconnection Non-Lifting Counterexample:**
   `sliceXY`, `archClassifier`, `archSliceLeft`, `archSliceRight`,
   `arch_slice_disconnected`, `arch_ambient_connected`, `arch_ambient_isPathConnected`,
   `slice_disconnection_does_not_lift`.
3. **Section 3 — Cover-Nerve `H⁰`/`H¹` Datasheet Sheaf Gluing Unification:**
   `CoverOverlapNerve`, `coverGraph`, `coverSheaf_H0_iff_global_consistent`,
   `coverSheaf_H1_zero_iff_all_gluing_exact`, `coverSheaf_nonzero_H1_harmonic_energy_floor`,
   `coverSheaf_abelian_gluing_iff`, `coverSheaf_abelian_cycle_l2_linf_floors`,
   `coverSheaf_obstruction_survives_low_rank_edit`, `coverSheaf_euler_poincare`.

Extent: pure `NO DATA` / `law` (arbitrary vector/topological/inner-product spaces, arbitrary finite
certified ball covers, arbitrary cellular sheaves, and concrete low-dimensional geometric
counterexamples; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Descent.SliceRDTLiftingAndSheafGluing

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Recovered
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.CertifiedCoverNerve
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.CellularSheafObstruction
open EconomicNetworks.Foundations.GluingObstructionSpine
open EconomicNetworks.Hodge.CausalInterventionTransport
open AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature

/-! ## Section 1: Unconditional Slice-to-Global RDT Lifting Laws -/

section SliceLifting

/-- Affine slice embedding `ι(t) = x₀ + U t` from a low-dimensional parameter space `F` into an
ambient space `E`. -/
def affineSlice {F E : Type*} [AddCommGroup F] [Module ℝ F] [AddCommGroup E] [Module ℝ E]
    (x₀ : E) (U : F →ₗ[ℝ] E) (t : F) : E :=
  x₀ + U t

/-- Every affine slice preserves convex combinations identically. -/
theorem affineSlice_convex_comb {F E : Type*} [AddCommGroup F] [Module ℝ F]
    [AddCommGroup E] [Module ℝ E] (x₀ : E) (U : F →ₗ[ℝ] E)
    {s t : F} {α β : ℝ} (hαβ : α + β = 1) :
    affineSlice x₀ U (α • s + β • t) =
      α • affineSlice x₀ U s + β • affineSlice x₀ U t := by
  unfold affineSlice
  rw [map_add, map_smul, map_smul, smul_add, smul_add]
  have hx : α • x₀ + β • x₀ = x₀ := by rw [← add_smul, hαβ, one_smul]
  calc x₀ + (α • U s + β • U t)
      = (α • x₀ + β • x₀) + (α • U s + β • U t) := by rw [hx]
    _ = (α • x₀ + α • U s) + (β • x₀ + β • U t) := by abel

/-- Pulling back a globally convex decision cell along any affine slice yields a convex slice cell. -/
theorem slice_convex_of_global_convex {F E L : Type*} [AddCommGroup F] [Module ℝ F]
    [AddCommGroup E] [Module ℝ E] (x₀ : E) (U : F →ₗ[ℝ] E) (D : E → L) (y : L)
    (hconv : Convex ℝ (DecisionCell D y)) :
    Convex ℝ (DecisionCell (D ∘ affineSlice x₀ U) y) := by
  intro s hs t ht α β hα hβ hαβ
  change D (affineSlice x₀ U (α • s + β • t)) = y
  rw [affineSlice_convex_comb x₀ U hαβ]
  exact hconv hs ht hα hβ hαβ

/-- **Slice-to-Global Non-Convexity Lifting:**
Certified non-convexity on ANY low-dimensional affine slice `D ∘ ι` lifts unconditionally to
**global non-convexity** of `DecisionCell D y` in ambient space `E` (ruling out global linear,
tie-broken greedy, or unbiased Pre-Norm realization in any ambient dimension `d`)! -/
theorem slice_nonconvex_lifts_global {F E L : Type*} [AddCommGroup F] [Module ℝ F]
    [AddCommGroup E] [Module ℝ E] (x₀ : E) (U : F →ₗ[ℝ] E) (D : E → L) (y : L)
    (hnc : ¬ Convex ℝ (DecisionCell (D ∘ affineSlice x₀ U) y)) :
    ¬ Convex ℝ (DecisionCell D y) :=
  fun hconv => hnc (slice_convex_of_global_convex x₀ U D y hconv)

/-- **Constructive Slice Midpoint-Flip Lifting:**
Any segment-flip witness `(s, t, λ)` on an affine slice produces an explicit global segment-flip
witness `(ι s, ι t, λ)` in ambient space `E` and proves `¬ Convex ℝ (DecisionCell D y)`. -/
theorem slice_midpoint_flip_lifts_global {F E L : Type*} [AddCommGroup F] [Module ℝ F]
    [AddCommGroup E] [Module ℝ E] (x₀ : E) (U : F →ₗ[ℝ] E) (D : E → L) (y : L)
    {s t : F} {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1)
    (hs : s ∈ DecisionCell (D ∘ affineSlice x₀ U) y)
    (ht : t ∈ DecisionCell (D ∘ affineSlice x₀ U) y)
    (hflip : (1 - r) • s + r • t ∉ DecisionCell (D ∘ affineSlice x₀ U) y) :
    affineSlice x₀ U s ∈ DecisionCell D y ∧
    affineSlice x₀ U t ∈ DecisionCell D y ∧
    (1 - r) • affineSlice x₀ U s + r • affineSlice x₀ U t ∉ DecisionCell D y ∧
    ¬ Convex ℝ (DecisionCell D y) := by
  have hmid_eq : (1 - r) • affineSlice x₀ U s + r • affineSlice x₀ U t =
      affineSlice x₀ U ((1 - r) • s + r • t) :=
    (affineSlice_convex_comb x₀ U (by ring)).symm
  have hflip_global : (1 - r) • affineSlice x₀ U s + r • affineSlice x₀ U t ∉ DecisionCell D y := by
    rw [hmid_eq]
    exact hflip
  refine ⟨hs, ht, hflip_global, fun hconv => hflip_global (hconv hs ht (sub_nonneg.mpr hr1) hr0 (by ring))⟩

/-- **Slice-to-Global Label Occurrence Lifting** (holds for any map `ι : X → Y`). -/
theorem slice_labelOccurs_lifts_global {X Y L : Type*} (ι : X → Y) (D : Y → L) (y : L)
    (h : LabelOccurs (D ∘ ι) y) :
    LabelOccurs D y := by
  obtain ⟨x, hx⟩ := h
  exact ⟨ι x, hx⟩

/-- **Slice-to-Global Boundary Adjacency Lifting:**
For ANY continuous embedding `ι : X → Y`, observing boundary adjacency on the slice `D ∘ ι` lifts
unconditionally to global boundary adjacency of `D` on `Y`! -/
theorem slice_boundaryAdjacent_lifts_global {X Y L : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (ι : X → Y) (hι : Continuous ι) (D : Y → L) (y₁ y₂ : L)
    (hadj : BoundaryAdjacent (D ∘ ι) y₁ y₂) :
    BoundaryAdjacent D y₁ y₂ := by
  obtain ⟨x, hx1, hx2⟩ := hadj
  have hsub : ∀ y : L, ι '' closure (DecisionCell (D ∘ ι) y) ⊆ closure (DecisionCell D y) := by
    intro y
    refine Set.Subset.trans (image_closure_subset_closure_image hι) (closure_mono ?_)
    rintro _ ⟨z, hz, rfl⟩
    exact hz
  exact ⟨ι x, hsub y₁ ⟨x, hx1, rfl⟩, hsub y₂ ⟨x, hx2, rfl⟩⟩

/-- **Slice-to-Global Intra-Cell Path-Connectedness Lifting:**
Any continuous path inside a slice decision cell lifts to a continuous path in the ambient
decision cell. (Section 2 proves the sharp converse fails!) -/
theorem slice_cellJoined_lifts_global {X Y L : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (ι : X → Y) (hι : Continuous ι) (D : Y → L) (y : L) {a b : X}
    (hjoin : CellJoined (D ∘ ι) y a b) :
    CellJoined D y (ι a) (ι b) := by
  obtain ⟨γ, hγ⟩ := hjoin
  exact ⟨γ.map hι, fun t => hγ t⟩

/-- 4-corner affine parallelogram embedding `S ↦ x₀ + (0 ∈ S) v₀ + (1 ∈ S) v₁` inside `E`. -/
def sliceParallelogram {E : Type*} [AddCommGroup E] (x₀ v₀ v₁ : E) (S : Finset (Fin 2)) : E :=
  x₀ + (if (0 : Fin 2) ∈ S then v₀ else 0) + (if (1 : Fin 2) ∈ S then v₁ else 0)

/-- **Slice-to-Global 2-Face Hodge Curl & Additive-Attribution Impossibility Lifting
(`CausalInterventionTransport` Bridge):**
For ANY global scalar function `f : E → ℝ` and ANY 2-D parallelogram `(x₀, v₀, v₁)` in ambient
inner-product space `E` carrying slice 2-face curl
`R = f(x₀ + v₀ + v₁) - f(x₀ + v₀) - f(x₀ + v₁) + f(x₀)`, EVERY global affine function
`x ↦ c + ⟨w, x⟩` on `E` simultaneously incurs:
- global 4-corner `L²` floor `R² / 4`, AND
- global worst-corner `L∞` floor `|R| / 4`! -/
theorem slice_twoFaceCurl_global_affine_floors
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (f : E → ℝ) (x₀ v₀ v₁ : E) (c : ℝ) (w : E) :
    let emb := sliceParallelogram x₀ v₀ v₁
    let R := twoFaceCurl (fun S => f (emb S)) ∅ (0 : Fin 2) (1 : Fin 2)
    R ^ 2 / 4 ≤
      (f (emb ∅) - (c + inner ℝ w (emb ∅))) ^ 2 +
      (f (emb {1}) - (c + inner ℝ w (emb {1}))) ^ 2 +
      (f (emb {0}) - (c + inner ℝ w (emb {0}))) ^ 2 +
      (f (emb {0, 1}) - (c + inner ℝ w (emb {0, 1}))) ^ 2 ∧
    ∃ U ∈ ({∅, {1}, {0}, {0, 1}} : Finset (Finset (Fin 2))),
      |R| / 4 ≤ |f (emb U) - (c + inner ℝ w (emb U))| := by
  intro emb R
  let cEff : ℝ := c + inner ℝ w x₀
  let aEff : Fin 2 → ℝ := fun k => if k = 0 then inner ℝ w v₀ else inner ℝ w v₁
  have hne01 : (0 : Fin 2) ≠ (1 : Fin 2) := by decide
  have haff_eq : ∀ S : Finset (Fin 2),
      c + inner ℝ w (emb S) = cEff + ∑ k ∈ S, aEff k := by
    intro S
    have hsum_split : ∑ k ∈ S, aEff k =
        (if (0 : Fin 2) ∈ S then aEff 0 else 0) + (if (1 : Fin 2) ∈ S then aEff 1 else 0) := by
      have hsub : S ⊆ ({0, 1} : Finset (Fin 2)) := by
        intro k _
        fin_cases k <;> simp
      have hpair : ∑ k ∈ ({0, 1} : Finset (Fin 2)), (if k ∈ S then aEff k else 0) =
          (if (0 : Fin 2) ∈ S then aEff 0 else 0) + (if (1 : Fin 2) ∈ S then aEff 1 else 0) :=
        Finset.sum_pair hne01
      calc ∑ k ∈ S, aEff k
          = ∑ k ∈ S, (if k ∈ S then aEff k else 0) :=
            Finset.sum_congr rfl fun k hk => by simp [hk]
        _ = ∑ k ∈ ({0, 1} : Finset (Fin 2)), (if k ∈ S then aEff k else 0) := by
            refine Finset.sum_subset hsub ?_
            intro k _ hkS
            simp [hkS]
        _ = (if (0 : Fin 2) ∈ S then aEff 0 else 0) + (if (1 : Fin 2) ∈ S then aEff 1 else 0) :=
            hpair
    rw [hsum_split]
    dsimp only [emb, sliceParallelogram, cEff, aEff]
    rw [inner_add_right, inner_add_right]
    by_cases h0 : (0 : Fin 2) ∈ S <;> by_cases h1 : (1 : Fin 2) ∈ S <;>
      simp [h0, h1] <;> ring
  have hl2 := additive_attribution_twoFace_l2_floor (fun S => f (emb S)) cEff aEff ∅ 0 1
    (by simp) (by simp) hne01
  have hlinf := additive_attribution_twoFace_linf_floor (fun S => f (emb S)) cEff aEff ∅ 0 1
    (by simp) (by simp) hne01
  dsimp only at hl2 hlinf
  have h1 : (insert (0 : Fin 2) (insert (1 : Fin 2) (∅ : Finset (Fin 2)))) = {0, 1} := rfl
  have h2 : (insert (0 : Fin 2) (∅ : Finset (Fin 2))) = {0} := rfl
  have h3 : (insert (1 : Fin 2) (∅ : Finset (Fin 2))) = {1} := rfl
  rw [h1, h2, h3] at hl2 hlinf
  refine ⟨?_, ?_⟩
  · rw [haff_eq ∅, haff_eq {1}, haff_eq {0}, haff_eq {0, 1}]
    exact hl2
  · obtain ⟨U, hU, hge⟩ := hlinf
    refine ⟨U, hU, ?_⟩
    rwa [haff_eq U]

/-! ### Principal 2-D Plane Exact Pre-Norm Hyperboloid Match (`QuadraticHyperboloidCurvature` Bridge) -/

section PrincipalPlane

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Isometric 2-D principal-plane embedding `span{w / ‖w‖, u} ↪ E` for `w ≠ 0` and unit `u ⊥ w`. -/
noncomputable def principalPlane (w u : E) (p : EuclideanSpace ℝ (Fin 2)) : E :=
  (p.ofLp 0) • (‖w‖⁻¹ • w) + (p.ofLp 1) • u

/-- Reduced 2-D weight vector `(‖w‖, 0) ∈ ℝ²` on the principal plane. -/
noncomputable def principalPlaneWeight (w : E) : EuclideanSpace ℝ (Fin 2) :=
  ‖w‖ • EuclideanSpace.single 0 (1 : ℝ)

omit [InnerProductSpace ℝ E] in
theorem principalPlaneWeight_norm (w : E) :
    ‖principalPlaneWeight w‖ = ‖w‖ := by
  unfold principalPlaneWeight
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (norm_nonneg w)]
  have h1 : ‖EuclideanSpace.single (0 : Fin 2) (1 : ℝ)‖ = 1 := by
    simp [EuclideanSpace.single, PiLp.norm_single]
  rw [h1, mul_one]

theorem principalPlane_norm_sq {w u : E} (hw : w ≠ 0) (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0)
    (p : EuclideanSpace ℝ (Fin 2)) :
    ‖principalPlane w u p‖ ^ 2 = ‖p‖ ^ 2 := by
  have hwn : 0 < ‖w‖ := norm_pos_iff.mpr hw
  set e : E := ‖w‖⁻¹ • w
  have he_norm : ‖e‖ = 1 := by
    dsimp only [e]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hwn), inv_mul_cancel₀ hwn.ne']
  have heu : inner ℝ e u = 0 := by
    dsimp only [e]
    rw [real_inner_smul_left, hwu, mul_zero]
  change ‖(p.ofLp 0) • e + (p.ofLp 1) • u‖ ^ 2 = ‖p‖ ^ 2
  rw [norm_add_sq_real, norm_smul (p.ofLp 0) e, norm_smul (p.ofLp 1) u,
    Real.norm_eq_abs, Real.norm_eq_abs, he_norm, hu, mul_one, mul_one, sq_abs, sq_abs,
    real_inner_smul_left, real_inner_smul_right, heu]
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
  simp only [Real.norm_eq_abs, sq_abs]
  ring

theorem principalPlane_inner_eq {w u : E} (hw : w ≠ 0) (hwu : inner ℝ w u = 0)
    (p : EuclideanSpace ℝ (Fin 2)) :
    inner ℝ w (principalPlane w u p) = inner ℝ (principalPlaneWeight w) p := by
  have hwn : ‖w‖ ≠ 0 := norm_ne_zero_iff.mpr hw
  unfold principalPlane principalPlaneWeight
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, hwu, mul_zero, add_zero,
    real_inner_smul_left, EuclideanSpace.inner_single_left]
  simp only [starRingEnd_apply, star_one]
  field_simp [hwn]

/-- **Exact Principal-Plane Pre-Norm Readout Identity:**
Evaluating the ambient `d`-dimensional Pre-Norm readout `NormalizedRegionLift.read D eps w b`
on the 2-D principal plane `span{w, u}` equals the 2-D Pre-Norm readout with weight `(‖w‖, 0)`
**identically at every point `p ∈ ℝ²`**! -/
theorem principalPlane_prenormRead_eq (D eps b : ℝ) {w u : E}
    (hw : w ≠ 0) (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0) (p : EuclideanSpace ℝ (Fin 2)) :
    NormalizedRegionLift.read D eps w b (principalPlane w u p) =
      NormalizedRegionLift.read D eps (principalPlaneWeight w) b p := by
  unfold NormalizedRegionLift.read NormalizedRegionLift.scale
  rw [principalPlane_inner_eq hw hwu p, principalPlane_norm_sq hw hu hwu p]

/-- **Exact Principal-Plane Hyperboloid Invariant Match (`QuadraticHyperboloidCurvature` Bridge):**
The 2-D principal plane `span{w, u}` preserves `apexRadius`, `vertexCurvature`, `asymptoticCosine`,
`apexPoint`, and every meridian curve `sheetPoint` of the ambient `d`-dimensional Pre-Norm
hyperboloid **identically**! -/
theorem principalPlane_hyperboloid_invariants_exact_match (D eps b : ℝ) {w u : E}
    (hw : w ≠ 0) (s : ℝ) :
    apexRadius D eps (principalPlaneWeight w) b = apexRadius D eps w b ∧
    vertexCurvature D eps (principalPlaneWeight w) b = vertexCurvature D eps w b ∧
    asymptoticCosine D (principalPlaneWeight w) b = asymptoticCosine D w b ∧
    principalPlane w u (apexPoint D eps (principalPlaneWeight w) b) = apexPoint D eps w b ∧
    principalPlane w u (sheetPoint D eps (principalPlaneWeight w) b (EuclideanSpace.single 1 1) s) =
      sheetPoint D eps w b u s := by
  have hwn : ‖w‖ ≠ 0 := norm_ne_zero_iff.mpr hw
  have hwn_eq : ‖principalPlaneWeight w‖ = ‖w‖ := principalPlaneWeight_norm w
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold apexRadius; rw [hwn_eq]
  · unfold vertexCurvature; rw [hwn_eq]
  · unfold asymptoticCosine; rw [hwn_eq]
  · unfold apexPoint
    rw [hwn_eq]
    unfold principalPlane principalPlaneWeight
    have h0 : ((-(b * Real.sqrt (eps * D) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) •
        (‖w‖ • EuclideanSpace.single (0 : Fin 2) (1 : ℝ))).ofLp 0 =
        -(b * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) := by
      simp [EuclideanSpace.single]
      field_simp [hwn]
    have h1 : ((-(b * Real.sqrt (eps * D) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) •
        (‖w‖ • EuclideanSpace.single (0 : Fin 2) (1 : ℝ))).ofLp 1 = 0 := by
      simp [EuclideanSpace.single]
    rw [h0, h1, zero_smul, add_zero, smul_smul]
    congr 1
    field_simp [hwn]
  · unfold sheetPoint
    rw [hwn_eq]
    unfold principalPlane principalPlaneWeight
    have h0 : ((-(b * Real.sqrt (D * eps + s ^ 2) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) •
        (‖w‖ • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)) +
        s • EuclideanSpace.single (1 : Fin 2) (1 : ℝ)).ofLp 0 =
        -(b * Real.sqrt (D * eps + s ^ 2) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) := by
      simp [EuclideanSpace.single]
      field_simp [hwn]
    have h1 : ((-(b * Real.sqrt (D * eps + s ^ 2) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) •
        (‖w‖ • EuclideanSpace.single (0 : Fin 2) (1 : ℝ)) +
        s • EuclideanSpace.single (1 : Fin 2) (1 : ℝ)).ofLp 1 = s := by
      simp [EuclideanSpace.single]
    rw [h0, h1, smul_smul]
    congr 2
    field_simp [hwn]

end PrincipalPlane

end SliceLifting

/-! ## Section 2: Sharp Converse — Concrete 3-D Parabolic Arch Disconnection Non-Lifting Counterexample -/

section ArchCounterexample

/-- Canonical `z = 0` plane embedding `ℝ² ↪ ℝ³`: `(x, y) ↦ (x, y, 0)`. -/
noncomputable def sliceXY (p : EuclideanSpace ℝ (Fin 2)) : EuclideanSpace ℝ (Fin 3) :=
  WithLp.toLp 2 (fun i : Fin 3 =>
    if i = 0 then p.ofLp 0 else if i = 1 then p.ofLp 1 else 0)

/-- Concrete 3-D parabolic-arch classifier on `ℝ³`: `true` iff `x² + z > 1 / 2`.
In the `z = 0` slice this splits into two disconnected islands `x < -1/√2` and `x > +1/√2`,
while in ambient `ℝ³` the region arches continuously over `z > 1/2`! -/
noncomputable def archClassifier (x : EuclideanSpace ℝ (Fin 3)) : Bool :=
  decide (0 < (x.ofLp 0) ^ 2 + x.ofLp 2 - (1 : ℝ) / 2)

/-- Left witness `(-1, 0) ∈ ℝ²` on the `z = 0` slice. -/
noncomputable def archSliceLeft : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 (fun i : Fin 2 => if i = 0 then (-1 : ℝ) else 0)

/-- Right witness `(+1, 0) ∈ ℝ²` on the `z = 0` slice. -/
noncomputable def archSliceRight : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0)

/-- In the `z = 0` 2-D slice, `archSliceLeft` and `archSliceRight` BOTH lie in the positive cell
YET are strictly disconnected across the wall `x = 0` (via `separation_wall_disconnection`). -/
theorem arch_slice_disconnected :
    archSliceLeft ∈ DecisionCell (archClassifier ∘ sliceXY) true ∧
    archSliceRight ∈ DecisionCell (archClassifier ∘ sliceXY) true ∧
    ¬ CellJoined (archClassifier ∘ sliceXY) true archSliceLeft archSliceRight ∧
    ¬ IsPathConnected (DecisionCell (archClassifier ∘ sliceXY) true) := by
  have hL : archSliceLeft ∈ DecisionCell (archClassifier ∘ sliceXY) true := by
    simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq, archClassifier, sliceXY,
      archSliceLeft, WithLp.ofLp_toLp, ↓reduceIte, Fin.isValue, Fin.reduceEq, decide_eq_true_eq]
    norm_num
  have hR : archSliceRight ∈ DecisionCell (archClassifier ∘ sliceXY) true := by
    simp only [DecisionCell, Function.comp_apply, Set.mem_setOf_eq, archClassifier, sliceXY,
      archSliceRight, WithLp.ofLp_toLp, ↓reduceIte, Fin.isValue, Fin.reduceEq, decide_eq_true_eq]
    norm_num
  have hdisc : ¬ CellJoined (archClassifier ∘ sliceXY) true archSliceLeft archSliceRight := by
    refine separation_wall_disconnection (archClassifier ∘ sliceXY) true
      (fun p : EuclideanSpace ℝ (Fin 2) => p.ofLp 0)
      (PiLp.continuous_apply 2 (fun _ : Fin 2 => ℝ) 0) 0 ?_ ?_ ?_
    · simp [archSliceLeft]
    · simp [archSliceRight]
    · intro p hp0
      simp only [Function.comp_apply, archClassifier, sliceXY, WithLp.ofLp_toLp, ↓reduceIte,
        Fin.isValue, Fin.reduceEq, hp0, ne_eq, decide_eq_true_eq, not_lt]
      norm_num
  exact ⟨hL, hR, hdisc, (not_convex_cell_of_disconnected hL hR hdisc).1⟩

/-- In ambient `ℝ³`, the explicit parabolic arch `γ(s) = (2s - 1, 0, 4s(1 - s))` satisfies
`(2s - 1)² + 4s(1 - s) = 1` identically and joins `sliceXY archSliceLeft` to `sliceXY archSliceRight`
entirely inside `DecisionCell archClassifier true`! -/
theorem arch_ambient_connected :
    CellJoined archClassifier true (sliceXY archSliceLeft) (sliceXY archSliceRight) := by
  let γFun : unitInterval → EuclideanSpace ℝ (Fin 3) := fun s =>
    WithLp.toLp 2 (fun i : Fin 3 =>
      if i = 0 then 2 * (s : ℝ) - 1 else if i = 1 then 0 else 4 * (s : ℝ) * (1 - (s : ℝ)))
  have hcont : Continuous γFun := by
    refine (PiLp.continuous_toLp 2 (fun _ : Fin 3 => ℝ)).comp (continuous_pi fun i => ?_)
    fin_cases i
    · exact (continuous_const.mul continuous_subtype_val).sub continuous_const
    · exact continuous_const
    · exact (continuous_const.mul continuous_subtype_val).mul
        (continuous_const.sub continuous_subtype_val)
  refine ⟨{
    toFun := γFun
    continuous_toFun := hcont
    source' := by
      ext i
      fin_cases i <;> simp [γFun, sliceXY, archSliceLeft]
    target' := by
      ext i
      fin_cases i <;> simp [γFun, sliceXY, archSliceRight]
      norm_num }, fun s => ?_⟩
  change archClassifier (γFun s) = true
  simp only [archClassifier, γFun, ↓reduceIte, Fin.isValue, Fin.reduceEq, decide_eq_true_eq]
  have hid : (2 * (s : ℝ) - 1) ^ 2 + 4 * (s : ℝ) * (1 - (s : ℝ)) - (1 : ℝ) / 2 = (1 : ℝ) / 2 := by
    ring
  linarith

/-- **Sharp Converse — Slice Disconnection Does NOT Lift to Ambient Space (`slice_disconnection_does_not_lift`):**
Even though `DecisionCell (archClassifier ∘ sliceXY) true` is strictly disconnected in the `z = 0`
slice, the ambient 3-D cell `DecisionCell archClassifier true` IS path-connected at the exact same
pair `(sliceXY archSliceLeft, sliceXY archSliceRight)` (and in fact globally path-connected in `ℝ³`)! -/
theorem slice_disconnection_does_not_lift :
    archSliceLeft ∈ DecisionCell (archClassifier ∘ sliceXY) true ∧
    archSliceRight ∈ DecisionCell (archClassifier ∘ sliceXY) true ∧
    ¬ CellJoined (archClassifier ∘ sliceXY) true archSliceLeft archSliceRight ∧
    CellJoined archClassifier true (sliceXY archSliceLeft) (sliceXY archSliceRight) ∧
    IsPathConnected (DecisionCell archClassifier true) := by
  have hslice := arch_slice_disconnected
  have hamb := arch_ambient_connected
  have hpc : IsPathConnected (DecisionCell archClassifier true) := by
    let base : EuclideanSpace ℝ (Fin 3) :=
      WithLp.toLp 2 (fun i : Fin 3 => if i = 2 then (1 : ℝ) else 0)
    have hbase : base ∈ DecisionCell archClassifier true := by
      simp only [DecisionCell, Set.mem_setOf_eq, archClassifier, base,
        Fin.isValue, Fin.reduceEq, ↓reduceIte, decide_eq_true_eq]
      norm_num
    refine ⟨base, hbase, fun x hx => ?_⟩
    -- Lift `x` vertically by `+1` along `+z` (strictly preserves `x₀² + z > 1/2`), then linearly
    -- to `(0, 0, max 1 (x₂ + 1))`, then vertically down to `base = (0, 0, 1)`!
    let zHi : ℝ := max 1 (x.ofLp 2) + 1
    let xHi : EuclideanSpace ℝ (Fin 3) :=
      WithLp.toLp 2 (fun i : Fin 3 => if i = 0 then x.ofLp 0 else if i = 1 then x.ofLp 1 else zHi)
    have hx_ineq : (1 : ℝ) / 2 < (x.ofLp 0) ^ 2 + x.ofLp 2 := by
      simp only [DecisionCell, Set.mem_setOf_eq, archClassifier, decide_eq_true_eq] at hx
      linarith
    have hzHi_ge_x : x.ofLp 2 ≤ zHi := by
      dsimp only [zHi]
      linarith [le_max_right (1 : ℝ) (x.ofLp 2)]
    have hzHi_gt1 : (1 : ℝ) < zHi := by
      dsimp only [zHi]
      linarith [le_max_left (1 : ℝ) (x.ofLp 2)]
    -- Segment 1: `base` straight to `xHi` (`z` stays `≥ 1 > 1/2` along entire segment!)
    have hj1 : JoinedIn (DecisionCell archClassifier true) base xHi := by
      refine ⟨{
        toFun := fun s => (1 - (s : ℝ)) • base + (s : ℝ) • xHi
        continuous_toFun := ((continuous_const.sub continuous_subtype_val).smul continuous_const).add
          (continuous_subtype_val.smul continuous_const)
        source' := by simp
        target' := by simp }, fun s => ?_⟩
      change archClassifier ((1 - (s : ℝ)) • base + (s : ℝ) • xHi) = true
      simp only [archClassifier, decide_eq_true_eq]
      have hz_val : ((1 - (s : ℝ)) • base + (s : ℝ) • xHi).ofLp 2 =
          (1 - (s : ℝ)) * 1 + (s : ℝ) * zHi := by
        simp [base, xHi]
      rw [hz_val]
      have hz_ge1 : (1 : ℝ) ≤ (1 - (s : ℝ)) * 1 + (s : ℝ) * zHi := by
        nlinarith [s.2.1, s.2.2, hzHi_gt1]
      nlinarith [sq_nonneg (((1 - (s : ℝ)) • base + (s : ℝ) • xHi).ofLp 0)]
    -- Segment 2: `xHi` vertically down to `x` (`x₀` fixed, `z` stays `≥ x₂` along entire segment!)
    have hj2 : JoinedIn (DecisionCell archClassifier true) xHi x := by
      refine ⟨{
        toFun := fun s => (1 - (s : ℝ)) • xHi + (s : ℝ) • x
        continuous_toFun := ((continuous_const.sub continuous_subtype_val).smul continuous_const).add
          (continuous_subtype_val.smul continuous_const)
        source' := by simp
        target' := by simp }, fun s => ?_⟩
      change archClassifier ((1 - (s : ℝ)) • xHi + (s : ℝ) • x) = true
      simp only [archClassifier, decide_eq_true_eq]
      have hx0_val : ((1 - (s : ℝ)) • xHi + (s : ℝ) • x).ofLp 0 = x.ofLp 0 := by
        simp [xHi]
        ring
      have hz_val : ((1 - (s : ℝ)) • xHi + (s : ℝ) • x).ofLp 2 =
          (1 - (s : ℝ)) * zHi + (s : ℝ) * x.ofLp 2 := by
        simp [xHi]
      rw [hx0_val, hz_val]
      have hz_ge : x.ofLp 2 ≤ (1 - (s : ℝ)) * zHi + (s : ℝ) * x.ofLp 2 := by
        nlinarith [s.2.1, s.2.2, hzHi_ge_x]
      linarith
    exact hj1.trans hj2
  exact ⟨hslice.1, hslice.2.1, hslice.2.2.1, hamb, hpc⟩

end ArchCounterexample

/-! ## Section 3: Cover-Nerve `H⁰`/`H¹` Datasheet Sheaf Gluing Unification -/

section CoverNerveSheafGluing

variable {E Y I O : Type*} [NormedAddCommGroup E]

/-- **Certified Cover Overlap Nerve (`CoverOverlapNerve C S O`):**
Bundles a finite index set `O` of certified same-label overlaps on a `CertifiedCoverNerve.BallCover`
`C` over ball collection `S : Finset I`, where every edge `o : O` connects two certified balls
`left o, right o ∈ S` witnessing `OverlapAdj C S (left o).1 (right o).1`. -/
structure CoverOverlapNerve (C : BallCover E Y I) (S : Finset I) (O : Type*) where
  left : O → {i : I // i ∈ S}
  right : O → {i : I // i ∈ S}
  adj : ∀ o : O, OverlapAdj C S (left o).1 (right o).1

/-- Directed overlap graph `coverGraph nerve : DirGraph {i // i ∈ S} O` of a certified ball cover. -/
def coverGraph {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O) :
    DirGraph {i : I // i ∈ S} O :=
  overlapGraph nerve.left nerve.right

/-- **Global Consistent Datasheet Sections = `H⁰(coverGraph; F)`:**
A family of local datasheets `φ : C0 F` over the certified balls `S` agrees across EVERY overlap
edge `o : O` **if and only if** `φ ∈ H0 F`. -/
theorem coverSheaf_H0_iff_global_consistent [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (F : CellularSheaf (coverGraph nerve)) (φ : C0 F) :
    φ ∈ H0 F ↔
      ∀ o : O, F.resTgt o (stalkAt F φ (nerve.right o)) = F.resSrc o (stalkAt F φ (nerve.left o)) :=
  mem_H0_iff_agree F φ

/-- **Zero Gluing Obstruction `dim H¹ = 0 ↔` Every Overlap Mismatch Glues Globally:**
A cellular sheaf `F` of local datasheets on `coverGraph nerve` has vanishing first cohomology
`Module.finrank ℝ (H1 F) = 0` **if and only if** EVERY overlap mismatch 1-cochain `ω : C1 F`
is exact (`∃ φ : C0 F, δ0 F φ = ω`). -/
theorem coverSheaf_H1_zero_iff_all_gluing_exact [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (F : CellularSheaf (coverGraph nerve)) :
    Module.finrank ℝ (H1 F) = 0 ↔ ∀ ω : C1 F, ∃ φ : C0 F, δ0 F φ = ω := by
  constructor
  · intro h0 ω
    have hsub : Subsingleton (H1 F) := Module.finrank_zero_iff.mp h0
    have hmk : (Submodule.Quotient.mk ω : H1 F) = 0 := Subsingleton.elim _ 0
    rw [Submodule.Quotient.mk_eq_zero] at hmk
    exact hmk
  · intro hall
    have htop : LinearMap.range (δ0 F) = ⊤ := by
      rw [Submodule.eq_top_iff']
      exact hall
    have htop_dim : Module.finrank ℝ (LinearMap.range (δ0 F)) = Module.finrank ℝ (C1 F) := by
      rw [htop, finrank_top]
    have hq := Submodule.finrank_quotient_add_finrank (LinearMap.range (δ0 F))
    rw [htop_dim] at hq
    change Module.finrank ℝ (C1 F ⧸ LinearMap.range (δ0 F)) = 0
    omega

/-- **Nonzero `H¹` Forces Strictly Positive Irreducible `L²` Harmonic Datasheet Energy Floor:**
Whenever an overlap mismatch `ω : C1 F` represents a nonzero cohomology class `[ω] ≠ 0 ∈ H¹`,
its Hodge decomposition `ω = δ₀ φ* + h` (`h ∈ Harmonic1 F`) has strictly positive harmonic energy
`0 < ‖h‖²` that lower-bounds EVERY global datasheet assignment `φ : C0 F` (`‖h‖² ≤ ‖ω - δ₀ φ‖²`)! -/
theorem coverSheaf_nonzero_H1_harmonic_energy_floor [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (F : CellularSheaf (coverGraph nerve)) {ω : C1 F}
    (hne : (Submodule.Quotient.mk ω : H1 F) ≠ 0) :
    ∃ (φstar : C0 F) (h : C1 F),
      ω = δ0 F φstar + h ∧
      h ∈ Harmonic1 F ∧
      0 < ‖h‖ ^ 2 ∧
      ∀ φ : C0 F, ‖h‖ ^ 2 ≤ ‖ω - δ0 F φ‖ ^ 2 := by
  obtain ⟨φstar, h, hdecomp, hh, _, _⟩ := sheaf_hodge_decomposition F ω
  have hh_ne : h ≠ 0 := by
    intro h0
    apply hne
    rw [Submodule.Quotient.mk_eq_zero]
    exact ⟨φstar, by rw [hdecomp, h0, add_zero]⟩
  have hpos : 0 < ‖h‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hh_ne)
  exact ⟨φstar, h, hdecomp, hh, hpos, fun φ => (sheaf_hodge_min_l2 F hdecomp hh φ).2.1⟩

/-- **Abelian Overlap-Nerve Gluing `iff` (`GluingObstructionSpine` Bridge):**
Scalar overlap mismatches `c : O → ℝ` on a certified cover nerve glue globally
(`∃ s, ∀ o, c o = s (right o) - s (left o)`) iff every closed overlap cycle has zero residue
iff `c` is orthogonal to the overlap cycle space `ker B`. -/
theorem coverSheaf_abelian_gluing_iff [DecidableEq I] [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O) (c : O → ℝ) :
    ((∃ s : {i : I // i ∈ S} → ℝ, ∀ o : O, c o = s (nerve.right o) - s (nerve.left o)) ↔
      (∀ (i : {i : I // i ∈ S}) (γ : List (O × Bool)),
        IsWalk (coverGraph nerve) i i γ → walkSum c γ = 0)) ∧
    ((∃ s : {i : I // i ∈ S} → ℝ, ∀ o : O, c o = s (nerve.right o) - s (nerve.left o)) ↔
      (∀ z : O → ℝ, boundary (coverGraph nerve) z = 0 → (∑ o : O, c o * z o) = 0)) :=
  cech_1cocycle_gluing_iff nerve.left nerve.right c

/-- **Coupled `L²` + `L∞` Cycle-Residue Obstruction Floors on Certified Cover Overlaps:**
Any nonempty closed overlap cycle `γ` carrying residue `R = walkSum c γ` forces EVERY global
scalar datasheet assignment `s` to pay BOTH the weighted `L²` resistance bound AND the `L∞`
worst-overlap floor `|R| / |γ|`. -/
theorem coverSheaf_abelian_cycle_l2_linf_floors [DecidableEq I] [DecidableEq O] [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (W : O → ℝ) (hW : ∀ o, 0 < W o) (c : O → ℝ) (s : {i : I // i ∈ S} → ℝ)
    {i : {i : I // i ∈ S}} {γ : List (O × Bool)}
    (hγ : IsWalk (coverGraph nerve) i i γ) (hne : γ ≠ []) :
    (walkSum c γ) ^ 2 ≤
      cycleResistance W γ * energy W (c - d0 (coverGraph nerve) s) ∧
    (∃ e ∈ γ, |walkSum c γ| / (γ.length : ℝ) ≤ |c e.1 - (s (nerve.right e.1) - s (nerve.left e.1))|) :=
  cech_1cocycle_obstruction_bounds nerve.left nerve.right W hW c s hγ hne

/-- **Volk Low-Rank Edit Obstruction Survival on Certified Cover Nerves (`CellularSheafObstruction` Bridge):**
Any restriction-map edit `F → F'` on `coverGraph nerve` with `rank (δ₀(F') - δ₀(F)) < dim H¹(F)`
CANNOT eliminate the datasheet gluing obstruction (`0 < dim H¹(F')`)! -/
theorem coverSheaf_obstruction_survives_low_rank_edit [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (F : CellularSheaf (coverGraph nerve))
    (resSrc' : ∀ o : O, (Fin (F.vDim (nerve.left o)) → ℝ) →ₗ[ℝ] (Fin (F.eDim o) → ℝ))
    (resTgt' : ∀ o : O, (Fin (F.vDim (nerve.right o)) → ℝ) →ₗ[ℝ] (Fin (F.eDim o) → ℝ))
    (hlt : Module.finrank ℝ (LinearMap.range (δ0 (editedSheaf F resSrc' resTgt') - δ0 F)) <
      Module.finrank ℝ (H1 F)) :
    let F' := editedSheaf F resSrc' resTgt'
    0 < Module.finrank ℝ (H1 F') ∧
      Module.finrank ℝ (H1 F) - Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) ≤
        Module.finrank ℝ (H1 F') :=
  obstruction_survives_low_rank_edit F resSrc' resTgt' hlt

/-- Exact Euler–Poincaré topological budget of a datasheet sheaf on a certified cover nerve:
`dim C⁰ + dim H¹ = dim C¹ + dim H⁰`. -/
theorem coverSheaf_euler_poincare [Fintype O]
    {C : BallCover E Y I} {S : Finset I} (nerve : CoverOverlapNerve C S O)
    (F : CellularSheaf (coverGraph nerve)) :
    Module.finrank ℝ (C0 F) + Module.finrank ℝ (H1 F) =
      Module.finrank ℝ (C1 F) + Module.finrank ℝ (H0 F) :=
  sheaf_euler_poincare F

end CoverNerveSheafGluing

end AtlasWhitebox.Descent.SliceRDTLiftingAndSheafGluing
