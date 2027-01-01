import Mathlib
import AtlasWhitebox.Crystallization.MibAlgebra
import AtlasWhitebox.Crystallization.MibTrack2Laws
import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.PearceOperatorAndMatrix
import AtlasWhitebox.SwiGLU.SwiGLUCubicTensorIdentifiability.BalancedSignature
import AtlasWhitebox.Editing.IndefiniteNullConeControl.SignatureDichotomy

/-!
# Pearce–Grassmann Sylvester Bridge & Trace–Frobenius Indefiniteness Certificate

Unifies the symmetric outer-product Grassmann sensitivity operator `MibAlgebra.symmOuterGrad`
with SwiGLU's symmetric Pearce bilinear operator `PearceOperatorAndMatrix.pearceMatrix` /
`pearceOp`, discharging the pairwise-orthogonality (`horth`) restriction of `BalancedSignature`
across both sparse (`m < finrank S`) and dense (`m ≥ finrank S`) regimes:

1. **Exact Operator & Trace Bridge (`PearceGrassmannIdentity`):**
   - `pearceMatrix_eq_sum_symmOuterGrad`: exact identity expressing `pearceMatrix Wg Wu Wd v` as
     the signed sum `∑ i, (vᵀ Wd)_i • symmOuterGrad (Wg i) (Wu i)`.
   - `symmOuterGrad_trace` and `pearceMatrix_trace`: `tr(H_v) = ∑ i, c_i ⟨w_i, u_i⟩`.
   - `symmOuterGrad_signed_polarization_decomp` and `pearceMatrix_signed_polarization_decomp`:
     arbitrary-sign rank-1 difference-of-squares polarization generalizing
     `MibTrack2Laws.symmOuterGrad_polarization_decomp` from `w_i ≥ 0` to arbitrary `c_i ∈ ℝ`.
   - `symmOuterGrad_signed_posSubspace_finrank_le` and
     `symmOuterGrad_signed_negSubspace_finrank_le`: two-sided matrix-level Sylvester inertia caps.

2. **Arbitrary-Sign `m`-Neuron Sylvester Inertia Without `horth` (`ArbitrarySignSylvesterInertia`):**
   - `pearceOp_signed_polarization_quad`: exact difference-of-squares quadratic form on any real
     inner-product space `E`.
   - `pearceOp_posDef_finrank_le` and `pearceOp_negDef_finrank_le`: every `m`-neuron SwiGLU Pearce
     operator satisfies BOTH `finrank ℝ V_+ ≤ m` AND `finrank ℝ V_- ≤ m` with zero orthogonality
     hypotheses.
   - `pearceOp_not_strictDefinite_of_card_lt_finrank`,
     `pearceOp_nonzero_quadNullCone_of_card_lt_finrank`,
     `pearceOp_nonzero_zeroSecondOrderCone_of_card_lt_finrank`, and
     `pearceOp_glu_even_zero_collateral_of_card_lt_finrank`: whenever `m < finrank ℝ S`, an
     all-`α` nonzero zero-collateral steerer is unconditionally guaranteed (even when `ker H = ⊥`).
   - Explicit `m = 2`, `d = 4` invertible witness (`invertibleTwoNeuronPearceOp`) with
     `LinearMap.ker = ⊥`, `2 < finrank S = 3`, and nonzero all-`α` null-cone steerer.

3. **Polynomial-Time Trace–Frobenius Indefiniteness Certificate (`TraceFrobeniusIndefiniteness`):**
   - `symm_psd_frobSq_le_trace_sq` and `symm_nsd_frobSq_le_trace_sq`: every symmetric PSD or NSD
     matrix obeys `‖M‖_F² ≤ (tr M)²`.
   - `trace_frob_certifies_indefinite_top`, `trace_frob_certifies_indefinite_on_subspace`, and
     `trace_frob_certifies_pearceMatrix_null_cone`: `(tr (Qᵀ H Q))² < ‖Qᵀ H Q‖_F²` certifies
     `IsIndefiniteOn H.toEuclideanLin S` and nonzero all-`α` null-cone steering without `O(d³)`
     eigendecomposition.
   - `symmOuterGrad_frobSq_sub_trace_sq`, `single_neuron_trace_frob_iff_strict_cauchy_schwarz`,
     and `single_neuron_trace_frob_iff_balanced_signature_gap`: exact `m = 1` equivalence
     `(tr H)² < ‖H‖_F² ↔ |⟨w, u⟩| < ‖w‖ ‖u‖`, recovering `single_neuron_balanced_signature`.
   - Explicit `m = 2`, `d = 2` definite counterexample `3 I₂` built from two non-collinear SwiGLU
     neurons (`(tr)² = 36 ≥ 18 = ‖·‖_F²`), plus explicit sufficiency-not-necessity boundary
     `diag(4, 2, -1)` (`IsIndefiniteOn` yet `(tr)² = 25 ≥ 21 = ‖·‖_F²`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.SwiGLU.PearceGrassmannSylvesterBridge

open scoped BigOperators Matrix
open Finset
open AtlasWhitebox.Crystallization.MibAlgebra
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open VerificationKernel.Foundations.Editing.IndefiniteNullConeControl
open AtlasWhitebox.Editing.IndefiniteNullConeControl

noncomputable section

/-!
## 1. Exact Pearce–Grassmann Operator Identity, Trace, and Signed Polarization
-/

section PearceGrassmannIdentity

/-- **Exact Pearce–Grassmann Operator Identity:** `pearceMatrix Wg Wu Wd v` is identically the
signed sum of `MibAlgebra.symmOuterGrad` rank-2 symmetric outer-product sensitivity operators
weighted by `c_i = (vᵀ W_d)_i`. -/
theorem pearceMatrix_eq_sum_symmOuterGrad {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix Wg Wu Wd v =
      ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) • symmOuterGrad (Wg i) (Wu i) := by
  ext a b
  simp only [pearceMatrix, Matrix.of_apply, Matrix.sum_apply, Matrix.smul_apply,
    symmOuterGrad, smul_eq_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Exact trace of a single symmetric outer-product sensitivity operator:
`tr(symmOuterGrad u v) = u ⬝ᵥ v`. -/
theorem symmOuterGrad_trace {n : Type*} [Fintype n] [DecidableEq n] (u v : n → ℝ) :
    (symmOuterGrad u v).trace = u ⬝ᵥ v := by
  simp only [Matrix.trace, Matrix.diag, symmOuterGrad, Matrix.smul_apply, Matrix.of_apply,
    smul_eq_mul, dotProduct]
  refine Finset.sum_congr rfl fun i _ => by ring

/-- **Exact Pearce Matrix Trace Identity:** `tr(H_v) = ∑_i (vᵀ W_d)_i ⟨w_i, u_i⟩`. -/
theorem pearceMatrix_trace {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    (pearceMatrix Wg Wu Wd v).trace =
      ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) * (Wg i ⬝ᵥ Wu i) := by
  rw [pearceMatrix_eq_sum_symmOuterGrad, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.trace_smul, smul_eq_mul, symmOuterGrad_trace]

/-- Positive rank-1 polarization factor for an arbitrary-sign weight `c : ℝ`.
Flipping the sign of `c` swaps `u + v` and `u - v`. -/
def signedPosFactor {n : Type*} (u v : n → ℝ) (c : ℝ) : n → ℝ :=
  fun k => (Real.sqrt |c| / 2) * (if 0 ≤ c then u k + v k else u k - v k)

/-- Negative rank-1 polarization factor for an arbitrary-sign weight `c : ℝ`. -/
def signedNegFactor {n : Type*} (u v : n → ℝ) (c : ℝ) : n → ℝ :=
  fun k => (Real.sqrt |c| / 2) * (if 0 ≤ c then u k - v k else u k + v k)

/-- **Arbitrary-Sign Polarization Decomposition of `symmOuterGrad` Sums:**
generalizes `MibTrack2Laws.symmOuterGrad_polarization_decomp` from `w_i ≥ 0` to arbitrary signed
weights `c : ι → ℝ` by swapping the positive and negative bisectors whenever `c_i < 0`. -/
theorem symmOuterGrad_signed_polarization_decomp {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (c : ι → ℝ) :
    (∑ i : ι, c i • symmOuterGrad (u i) (v i)) =
      (∑ i : ι, Matrix.vecMulVec (signedPosFactor (u i) (v i) (c i))
        (signedPosFactor (u i) (v i) (c i))) -
      (∑ i : ι, Matrix.vecMulVec (signedNegFactor (u i) (v i) (c i))
        (signedNegFactor (u i) (v i) (c i))) := by
  ext a b
  simp only [Matrix.sub_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul,
    symmOuterGrad, Matrix.of_apply, Matrix.vecMulVec_apply, signedPosFactor, signedNegFactor]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsq : Real.sqrt |c i| * Real.sqrt |c i| = |c i| := Real.mul_self_sqrt (abs_nonneg (c i))
  split_ifs with hci
  · have habs : |c i| = c i := abs_of_nonneg hci
    calc
      c i * (1 / 2 * (u i a * v i b + v i a * u i b))
        = (Real.sqrt |c i| * Real.sqrt |c i|) * (1 / 2 * (u i a * v i b + v i a * u i b)) := by
            rw [hsq, habs]
      _ = (Real.sqrt |c i| / 2 * (u i a + v i a)) * (Real.sqrt |c i| / 2 * (u i b + v i b)) -
          (Real.sqrt |c i| / 2 * (u i a - v i a)) * (Real.sqrt |c i| / 2 * (u i b - v i b)) := by
            ring
  · have habs : |c i| = -c i := abs_of_neg (not_le.mp hci)
    calc
      c i * (1 / 2 * (u i a * v i b + v i a * u i b))
        = -(Real.sqrt |c i| * Real.sqrt |c i|) * (1 / 2 * (u i a * v i b + v i a * u i b)) := by
            rw [hsq, habs, neg_neg]
      _ = (Real.sqrt |c i| / 2 * (u i a - v i a)) * (Real.sqrt |c i| / 2 * (u i b - v i b)) -
          (Real.sqrt |c i| / 2 * (u i a + v i a)) * (Real.sqrt |c i| / 2 * (u i b + v i b)) := by
            ring

/-- **Arbitrary-Sign Polarization Decomposition of `pearceMatrix`:**
every `m`-neuron SwiGLU Pearce matrix is a difference of two rank-`≤ m` PSD Gram sums. -/
theorem pearceMatrix_signed_polarization_decomp {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix Wg Wu Wd v =
      (∑ i : Fin m, Matrix.vecMulVec
        (signedPosFactor (Wg i) (Wu i) (∑ r : Fin p, v r * Wd r i))
        (signedPosFactor (Wg i) (Wu i) (∑ r : Fin p, v r * Wd r i))) -
      (∑ i : Fin m, Matrix.vecMulVec
        (signedNegFactor (Wg i) (Wu i) (∑ r : Fin p, v r * Wd r i))
        (signedNegFactor (Wg i) (Wu i) (∑ r : Fin p, v r * Wd r i))) := by
  rw [pearceMatrix_eq_sum_symmOuterGrad]
  exact symmOuterGrad_signed_polarization_decomp (fun i => Wg i) (fun i => Wu i)
    (fun i => ∑ r : Fin p, v r * Wd r i)

private lemma dotProduct_vecMulVec_mulVec {n : Type*} [Fintype n] (a x : n → ℝ) :
    x ⬝ᵥ (Matrix.vecMulVec a a).mulVec x = (a ⬝ᵥ x) ^ 2 := by
  simp only [dotProduct, Matrix.mulVec, Matrix.vecMulVec_apply, sq]
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => by ring

private lemma dotProduct_sum_mulVec {ι n : Type*} [Fintype n]
    (s : Finset ι) (f : ι → Matrix n n ℝ) (x : n → ℝ) :
    x ⬝ᵥ (∑ i ∈ s, f i).mulVec x = ∑ i ∈ s, x ⬝ᵥ (f i).mulVec x := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, Matrix.add_mulVec, dotProduct_add, ih]

/-- Exact signed quadratic form of `∑ i, c i • symmOuterGrad (u i) (v i)`. -/
theorem symmOuterGrad_signed_quadForm {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (c : ι → ℝ) (x : n → ℝ) :
    x ⬝ᵥ (∑ i : ι, c i • symmOuterGrad (u i) (v i)).mulVec x =
      (∑ i : ι, (signedPosFactor (u i) (v i) (c i) ⬝ᵥ x) ^ 2) -
      (∑ i : ι, (signedNegFactor (u i) (v i) (c i) ⬝ᵥ x) ^ 2) := by
  rw [symmOuterGrad_signed_polarization_decomp, Matrix.sub_mulVec, dotProduct_sub,
    dotProduct_sum_mulVec, dotProduct_sum_mulVec]
  congr 1 <;> exact Finset.sum_congr rfl fun i _ => dotProduct_vecMulVec_mulVec _ x

/-- **Matrix-Level Arbitrary-Sign Sylvester Positive Inertia Cap:**
any subspace `V ⊆ ℝⁿ` on which `∑ i : ι, c i • symmOuterGrad (u i) (v i)` is strictly positive
definite satisfies `finrank ℝ V ≤ Fintype.card ι` (removing `hw : ∀ i, 0 ≤ w i` from
`MibTrack2Laws.symmOuterGrad_positive_subspace_dim_le`). -/
theorem symmOuterGrad_signed_posSubspace_finrank_le {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (c : ι → ℝ) (V : Submodule ℝ (n → ℝ))
    (hpos : ∀ x ∈ V, x ≠ 0 → 0 < x ⬝ᵥ (∑ i : ι, c i • symmOuterGrad (u i) (v i)).mulVec x) :
    Module.finrank ℝ V ≤ Fintype.card ι := by
  let L : V →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => signedPosFactor (u i) (v i) (c i) ⬝ᵥ x.1
      map_add' := fun x y => by ext i; exact dotProduct_add _ x.1 y.1
      map_smul' := fun r x => by ext i; exact dotProduct_smul r _ x.1 }
  have hinj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    by_contra hxne
    have hq := symmOuterGrad_signed_quadForm u v c x.1
    have hp0 : (∑ i : ι, (signedPosFactor (u i) (v i) (c i) ⬝ᵥ x.1) ^ 2) = 0 :=
      Finset.sum_eq_zero fun i _ => by
        have hxi : signedPosFactor (u i) (v i) (c i) ⬝ᵥ x.1 = 0 := congr_fun hx i
        rw [hxi]; norm_num
    have hnn : 0 ≤ ∑ i : ι, (signedNegFactor (u i) (v i) (c i) ⬝ᵥ x.1) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hlt := hpos x.1 x.2 (fun h => hxne (Subtype.ext h))
    linarith
  simpa [Module.finrank_fintype_fun_eq_card] using LinearMap.finrank_le_finrank_of_injective hinj

/-- **Matrix-Level Arbitrary-Sign Sylvester Negative Inertia Cap:**
any subspace `V ⊆ ℝⁿ` on which `∑ i : ι, c i • symmOuterGrad (u i) (v i)` is strictly negative
definite satisfies `finrank ℝ V ≤ Fintype.card ι`. -/
theorem symmOuterGrad_signed_negSubspace_finrank_le {ι n : Type*} [Fintype ι] [Fintype n]
    (u v : ι → n → ℝ) (c : ι → ℝ) (V : Submodule ℝ (n → ℝ))
    (hneg : ∀ x ∈ V, x ≠ 0 → x ⬝ᵥ (∑ i : ι, c i • symmOuterGrad (u i) (v i)).mulVec x < 0) :
    Module.finrank ℝ V ≤ Fintype.card ι := by
  let L : V →ₗ[ℝ] (ι → ℝ) :=
    { toFun := fun x i => signedNegFactor (u i) (v i) (c i) ⬝ᵥ x.1
      map_add' := fun x y => by ext i; exact dotProduct_add _ x.1 y.1
      map_smul' := fun r x => by ext i; exact dotProduct_smul r _ x.1 }
  have hinj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    by_contra hxne
    have hq := symmOuterGrad_signed_quadForm u v c x.1
    have hn0 : (∑ i : ι, (signedNegFactor (u i) (v i) (c i) ⬝ᵥ x.1) ^ 2) = 0 :=
      Finset.sum_eq_zero fun i _ => by
        have hxi : signedNegFactor (u i) (v i) (c i) ⬝ᵥ x.1 = 0 := congr_fun hx i
        rw [hxi]; norm_num
    have hnn : 0 ≤ ∑ i : ι, (signedPosFactor (u i) (v i) (c i) ⬝ᵥ x.1) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hlt := hneg x.1 x.2 (fun h => hxne (Subtype.ext h))
    linarith
  simpa [Module.finrank_fintype_fun_eq_card] using LinearMap.finrank_le_finrank_of_injective hinj

end PearceGrassmannIdentity

/-!
## 2. Arbitrary-Sign `m`-Neuron Sylvester Inertia on `pearceOp` (No `horth`!)
-/

section ArbitrarySignSylvesterInertia

variable {J E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Positive rank-1 polarization bisector in any real inner-product space `E` for arbitrary weight
sign `c : ℝ`. -/
def pearcePosBisector (w u : E) (c : ℝ) : E :=
  (Real.sqrt |c| / 2) • (if 0 ≤ c then w + u else w - u)

/-- Negative rank-1 polarization bisector in any real inner-product space `E` for arbitrary weight
sign `c : ℝ`. -/
def pearceNegBisector (w u : E) (c : ℝ) : E :=
  (Real.sqrt |c| / 2) • (if 0 ≤ c then w - u else w + u)

/-- **Exact Arbitrary-Sign Polarization of `pearceOp` Quadratic Form:**
for any finite set `s` of SwiGLU neurons with arbitrary readout weights `c_j = ⟨v, d_j⟩ ∈ ℝ`,
`⟨x, H_v x⟩ = ∑_{j ∈ s} ⟨p_j, x⟩² - ∑_{j ∈ s} ⟨q_j, x⟩²`. -/
theorem pearceOp_signed_polarization_quad (s : Finset J) (w u d : J → E) (v x : E) :
    inner ℝ x (pearceOp s w u d v x) =
      (∑ j ∈ s, (inner ℝ (pearcePosBisector (w j) (u j) (inner ℝ v (d j))) x) ^ 2) -
      (∑ j ∈ s, (inner ℝ (pearceNegBisector (w j) (u j) (inner ℝ v (d j))) x) ^ 2) := by
  rw [pearceOp_apply, inner_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  set c := inner ℝ v (d j)
  have hsq : Real.sqrt |c| * Real.sqrt |c| = |c| := Real.mul_self_sqrt (abs_nonneg c)
  have hlhs : inner ℝ x ((c / 2) • (inner ℝ (w j) x • u j + inner ℝ (u j) x • w j)) =
      c * (inner ℝ (w j) x * inner ℝ (u j) x) := by
    rw [real_inner_smul_right, inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_comm x (u j), real_inner_comm x (w j)]
    ring
  rw [hlhs]
  unfold pearcePosBisector pearceNegBisector
  split_ifs with hc
  · have habs : |c| = c := abs_of_nonneg hc
    rw [real_inner_smul_left, real_inner_smul_left, inner_add_left, inner_sub_left]
    calc
      c * (inner ℝ (w j) x * inner ℝ (u j) x)
        = (Real.sqrt |c| * Real.sqrt |c|) * (inner ℝ (w j) x * inner ℝ (u j) x) := by
            rw [hsq, habs]
      _ = (Real.sqrt |c| / 2 * (inner ℝ (w j) x + inner ℝ (u j) x)) ^ 2 -
          (Real.sqrt |c| / 2 * (inner ℝ (w j) x - inner ℝ (u j) x)) ^ 2 := by ring
  · have habs : |c| = -c := abs_of_neg (not_le.mp hc)
    rw [real_inner_smul_left, real_inner_smul_left, inner_add_left, inner_sub_left]
    calc
      c * (inner ℝ (w j) x * inner ℝ (u j) x)
        = -(Real.sqrt |c| * Real.sqrt |c|) * (inner ℝ (w j) x * inner ℝ (u j) x) := by
            rw [hsq, habs, neg_neg]
      _ = (Real.sqrt |c| / 2 * (inner ℝ (w j) x - inner ℝ (u j) x)) ^ 2 -
          (Real.sqrt |c| / 2 * (inner ℝ (w j) x + inner ℝ (u j) x)) ^ 2 := by ring

/-- **Arbitrary-Sign `m`-Neuron Sylvester Positive Inertia Bound (NO `horth`):**
every `m`-neuron SwiGLU Pearce operator obeys `finrank ℝ V_+ ≤ m` on any strictly positive-definite
subspace `V_+`, with zero orthogonality hypotheses. -/
theorem pearceOp_posDef_finrank_le (s : Finset J) (w u d : J → E) (v : E)
    (V : Submodule ℝ E) [FiniteDimensional ℝ V]
    (hpos : IsPosDefOn (pearceOp s w u d v) V) :
    Module.finrank ℝ V ≤ s.card := by
  let L : V →ₗ[ℝ] (s → ℝ) :=
    { toFun := fun x j => inner ℝ (pearcePosBisector (w j.1) (u j.1) (inner ℝ v (d j.1))) x.1
      map_add' := fun x y => by ext j; exact inner_add_right _ x.1 y.1
      map_smul' := fun r x => by ext j; exact real_inner_smul_right _ x.1 r }
  have hinj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    by_contra hxne
    have hq := pearceOp_signed_polarization_quad s w u d v x.1
    have hp0 : (∑ j ∈ s, (inner ℝ (pearcePosBisector (w j) (u j) (inner ℝ v (d j))) x.1) ^ 2) = 0 :=
      Finset.sum_eq_zero fun j hj => by
        have hxj : inner ℝ (pearcePosBisector (w j) (u j) (inner ℝ v (d j))) x.1 = 0 :=
          congr_fun hx ⟨j, hj⟩
        rw [hxj]; norm_num
    have hnn : 0 ≤ ∑ j ∈ s, (inner ℝ (pearceNegBisector (w j) (u j) (inner ℝ v (d j))) x.1) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hlt := hpos x.1 x.2 (fun h => hxne (Subtype.ext h))
    linarith
  simpa [Module.finrank_fintype_fun_eq_card, Fintype.card_coe] using
    LinearMap.finrank_le_finrank_of_injective hinj

/-- **Arbitrary-Sign `m`-Neuron Sylvester Negative Inertia Bound (NO `horth`):**
every `m`-neuron SwiGLU Pearce operator obeys `finrank ℝ V_- ≤ m` on any strictly negative-definite
subspace `V_-`, with zero orthogonality hypotheses. -/
theorem pearceOp_negDef_finrank_le (s : Finset J) (w u d : J → E) (v : E)
    (V : Submodule ℝ E) [FiniteDimensional ℝ V]
    (hneg : IsNegDefOn (pearceOp s w u d v) V) :
    Module.finrank ℝ V ≤ s.card := by
  let L : V →ₗ[ℝ] (s → ℝ) :=
    { toFun := fun x j => inner ℝ (pearceNegBisector (w j.1) (u j.1) (inner ℝ v (d j.1))) x.1
      map_add' := fun x y => by ext j; exact inner_add_right _ x.1 y.1
      map_smul' := fun r x => by ext j; exact real_inner_smul_right _ x.1 r }
  have hinj : Function.Injective L := by
    rw [injective_iff_map_eq_zero]
    intro x hx
    by_contra hxne
    have hq := pearceOp_signed_polarization_quad s w u d v x.1
    have hn0 : (∑ j ∈ s, (inner ℝ (pearceNegBisector (w j) (u j) (inner ℝ v (d j))) x.1) ^ 2) = 0 :=
      Finset.sum_eq_zero fun j hj => by
        have hxj : inner ℝ (pearceNegBisector (w j) (u j) (inner ℝ v (d j))) x.1 = 0 :=
          congr_fun hx ⟨j, hj⟩
        rw [hxj]; norm_num
    have hnn : 0 ≤ ∑ j ∈ s, (inner ℝ (pearcePosBisector (w j) (u j) (inner ℝ v (d j))) x.1) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hlt := hneg x.1 x.2 (fun h => hxne (Subtype.ext h))
    linarith
  simpa [Module.finrank_fintype_fun_eq_card, Fintype.card_coe] using
    LinearMap.finrank_le_finrank_of_injective hinj

/-- Whenever the neuron count satisfies `s.card < finrank ℝ S`, no `m`-neuron SwiGLU Pearce
operator can be strictly definite (positive or negative) on `S`. -/
theorem pearceOp_not_strictDefinite_of_card_lt_finrank (s : Finset J) (w u d : J → E) (v : E)
    (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hdim : s.card < Module.finrank ℝ S) :
    ¬ IsStrictDefiniteOn (pearceOp s w u d v) S := by
  rintro (hpos | hneg)
  · exact not_le_of_gt hdim (pearceOp_posDef_finrank_le s w u d v S hpos)
  · exact not_le_of_gt hdim (pearceOp_negDef_finrank_le s w u d v S hneg)

/-- **Unconditional Sparse Null-Cone Existence (`m < finrank S`, NO `horth`):**
whenever `s.card < Module.finrank ℝ S`, there exists a nonzero vector `z ∈ S` lying in
`quadNullCone (pearceOp s w u d v)` — even when `LinearMap.ker (pearceOp s w u d v) = ⊥`. -/
theorem pearceOp_nonzero_quadNullCone_of_card_lt_finrank (s : Finset J) (w u d : J → E) (v : E)
    (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hdim : s.card < Module.finrank ℝ S) :
    ∃ z ∈ S, z ≠ 0 ∧ z ∈ quadNullCone (pearceOp s w u d v) := by
  have hnotPos : ¬ IsPosDefOn (pearceOp s w u d v) S := fun h =>
    not_le_of_gt hdim (pearceOp_posDef_finrank_le s w u d v S h)
  have hnotNeg : ¬ IsNegDefOn (pearceOp s w u d v) S := fun h =>
    not_le_of_gt hdim (pearceOp_negDef_finrank_le s w u d v S h)
  unfold IsPosDefOn at hnotPos
  unfold IsNegDefOn at hnotNeg
  push Not at hnotPos hnotNeg
  rcases hnotPos with ⟨u_le, hu_leS, hu_le_ne, hle⟩
  rcases hnotNeg with ⟨u_ge, hu_geS, hu_ge_ne, hge⟩
  rcases eq_or_lt_of_le hle with h0 | hneg
  · exact ⟨u_le, hu_leS, hu_le_ne, h0⟩
  · rcases eq_or_lt_of_le hge with h0 | hpos
    · exact ⟨u_ge, hu_geS, hu_ge_ne, h0.symm⟩
    · have hSym := pearceOp_isSymmetric s w u d v
      rcases (quadratic_line_intersection_closed_form hSym u_ge u_le
        (mul_nonpos_of_nonneg_of_nonpos hpos.le hneg.le) hneg.ne).2.2.2.2 with ⟨t, _, hquad0, _⟩
      exact ⟨u_ge + t • u_le, S.add_mem hu_geS (S.smul_mem t hu_leS),
        (indefinite_pair_linearly_independent hpos hneg).2 t, hquad0⟩

/-- **Unconditional Sparse All-`α` Zero-Collateral Steerer (`m < finrank S`, NO `horth`):**
whenever `s.card < finrank ℝ (linearAndCrossSubspace W_prot H_v x)`, there exists a nonzero vector
`z ∈ linearAndCrossSubspace W_prot H_v x` inside `zeroSecondOrderCone H_v x` (eliminating 100% of
linear collateral on `W_prot` and 100% of Pearce quadratic collateral for all `α : ℝ`). -/
theorem pearceOp_nonzero_zeroSecondOrderCone_of_card_lt_finrank
    (W_prot : Submodule ℝ E) (s : Finset J) (w u d : J → E) (v x : E)
    [FiniteDimensional ℝ (linearAndCrossSubspace W_prot (pearceOp s w u d v) x)]
    (hdim : s.card < Module.finrank ℝ (linearAndCrossSubspace W_prot (pearceOp s w u d v) x)) :
    ∃ z ∈ linearAndCrossSubspace W_prot (pearceOp s w u d v) x,
      z ≠ 0 ∧ z ∈ zeroSecondOrderCone (pearceOp s w u d v) x := by
  rcases pearceOp_nonzero_quadNullCone_of_card_lt_finrank s w u d v
      (linearAndCrossSubspace W_prot (pearceOp s w u d v) x) hdim with ⟨z, hzS, hzne, hzquad⟩
  have hcross : inner ℝ x (pearceOp s w u d v z) = 0 :=
    ((mem_linearAndCrossSubspace_iff W_prot (pearceOp_isSymmetric s w u d v) x z).mp hzS).2
  exact ⟨z, hzS, hzne, hcross, hzquad⟩

/-- **Unconditional Sparse All-`α` Zero `UnitSumGate` GLU Collateral (`m < finrank S`):**
direct bridge to `SwiGLU` / `GeGLU` / `ReGLU` antipodal even parts without any orthogonality
hypothesis `horth`. -/
theorem pearceOp_glu_even_zero_collateral_of_card_lt_finrank
    (W_prot : Submodule ℝ E) (s : Finset J) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (w u d : J → E) (v x : E)
    [FiniteDimensional ℝ (linearAndCrossSubspace W_prot (pearceOp s w u d v) x)]
    (hdim : s.card < Module.finrank ℝ (linearAndCrossSubspace W_prot (pearceOp s w u d v) x)) :
    ∃ z ∈ linearAndCrossSubspace W_prot (pearceOp s w u d v) x,
      z ≠ 0 ∧
      ∀ α : ℝ,
        inner ℝ v (gluMLP s (gatedAct ψ) w u d (x + α • z) +
            gluMLP s (gatedAct ψ) w u d (-(x + α • z))) =
          inner ℝ v (gluMLP s (gatedAct ψ) w u d x + gluMLP s (gatedAct ψ) w u d (-x)) := by
  rcases pearceOp_nonzero_zeroSecondOrderCone_of_card_lt_finrank W_prot s w u d v x hdim with
    ⟨z, hzS, hzne, hzcone⟩
  exact ⟨z, hzS, hzne,
    (zeroSecondOrderCone_iff_glu_even_zero_collateral s hψ w u d v x z).mp hzcone⟩

/-- Concrete `m = 2` SwiGLU Pearce operator on `ℝ⁴` with `H = diag(1, -1, 1, -1)`:
invertible (`ker H = ⊥`), yet `m = 2 < 3 = finrank (span {e₀}ᗮ)` guarantees a nonzero all-`α`
zero-collateral steerer. -/
def invertibleTwoNeuronW : Fin 2 → EuclideanSpace ℝ (Fin 4) :=
  ![WithLp.toLp 2 ![1, 1, 0, 0], WithLp.toLp 2 ![0, 0, 1, 1]]

def invertibleTwoNeuronU : Fin 2 → EuclideanSpace ℝ (Fin 4) :=
  ![WithLp.toLp 2 ![1, -1, 0, 0], WithLp.toLp 2 ![0, 0, 1, -1]]

def invertibleTwoNeuronD : Fin 2 → EuclideanSpace ℝ (Fin 4) :=
  ![WithLp.toLp 2 ![1, 0, 0, 0], WithLp.toLp 2 ![1, 0, 0, 0]]

def invertibleTwoNeuronPearceOp :
    EuclideanSpace ℝ (Fin 4) →ₗ[ℝ] EuclideanSpace ℝ (Fin 4) :=
  pearceOp (Finset.univ : Finset (Fin 2)) invertibleTwoNeuronW invertibleTwoNeuronU
    invertibleTwoNeuronD (WithLp.toLp 2 ![1, 0, 0, 0])

private lemma invertibleTwoNeuronPearceOp_eq_diag :
    invertibleTwoNeuronPearceOp = diagOp ![(1 : ℝ), -1, 1, -1] := by
  ext x i
  simp only [invertibleTwoNeuronPearceOp, pearceOp_apply, diagOp, LinearMap.coe_mk, AddHom.coe_mk,
    Fin.sum_univ_two, PiLp.inner_apply, invertibleTwoNeuronW, invertibleTwoNeuronU,
    invertibleTwoNeuronD, Matrix.cons_val_zero, Matrix.cons_val_one,
    Fin.sum_univ_four]
  fin_cases i <;>
    simp [Matrix.cons_val_zero, Matrix.cons_val_one] <;> ring

/-- The `m = 2, d = 4` SwiGLU Pearce operator has trivial linear kernel (`ker H = ⊥`). -/
theorem invertibleTwoNeuronPearceOp_ker_bot :
    LinearMap.ker invertibleTwoNeuronPearceOp = ⊥ := by
  rw [invertibleTwoNeuronPearceOp_eq_diag, Submodule.eq_bot_iff]
  intro y hy
  ext i
  have hi := congrFun (congrArg WithLp.ofLp (LinearMap.mem_ker.mp hy)) i
  fin_cases i <;> simp [diagOp] at hi ⊢ <;> linarith

/-- Despite `ker H = ⊥`, the protected orthogonal complement `S = linearAndCrossSubspace (span {e₀}) H 0`
has `finrank ℝ S = 3 > 2 = m`. -/
theorem invertibleTwoNeuronPearceOp_card_lt_finrank :
    (Finset.univ : Finset (Fin 2)).card <
      Module.finrank ℝ (linearAndCrossSubspace
        (Submodule.span ℝ {WithLp.toLp 2 ![(1 : ℝ), 0, 0, 0]}) invertibleTwoNeuronPearceOp 0) := by
  let W : Submodule ℝ (EuclideanSpace ℝ (Fin 4)) :=
    Submodule.span ℝ {WithLp.toLp 2 ![(1 : ℝ), 0, 0, 0]}
  change (Finset.univ : Finset (Fin 2)).card <
    Module.finrank ℝ (linearAndCrossSubspace W invertibleTwoNeuronPearceOp 0)
  have hS : linearAndCrossSubspace W invertibleTwoNeuronPearceOp 0 = Wᗮ := by
    unfold linearAndCrossSubspace
    simp
  rw [hS, Finset.card_univ, Fintype.card_fin]
  have hadd : Module.finrank ℝ W + Module.finrank ℝ Wᗮ =
      Module.finrank ℝ (EuclideanSpace ℝ (Fin 4)) := Submodule.finrank_add_finrank_orthogonal W
  have hE : Module.finrank ℝ (EuclideanSpace ℝ (Fin 4)) = 4 := by simp
  have hW : Module.finrank ℝ W ≤ 1 := by
    simpa [W] using finrank_span_le_card ({WithLp.toLp 2 ![(1 : ℝ), 0, 0, 0]} : Set (EuclideanSpace ℝ (Fin 4)))
  rw [hE] at hadd
  omega

/-- Therefore `pearceOp_nonzero_zeroSecondOrderCone_of_card_lt_finrank` produces a nonzero
all-`α` zero-collateral steerer inside `S = (span {e₀})ᗮ` even though `ker H = ⊥`. -/
theorem invertibleTwoNeuronPearceOp_has_nonzero_steerer :
    ∃ z ∈ linearAndCrossSubspace
        (Submodule.span ℝ {WithLp.toLp 2 ![(1 : ℝ), 0, 0, 0]}) invertibleTwoNeuronPearceOp 0,
      z ≠ 0 ∧ z ∈ zeroSecondOrderCone invertibleTwoNeuronPearceOp 0 :=
  pearceOp_nonzero_zeroSecondOrderCone_of_card_lt_finrank
    (Submodule.span ℝ {WithLp.toLp 2 ![(1 : ℝ), 0, 0, 0]})
    Finset.univ invertibleTwoNeuronW invertibleTwoNeuronU invertibleTwoNeuronD
    (WithLp.toLp 2 ![1, 0, 0, 0]) 0 invertibleTwoNeuronPearceOp_card_lt_finrank

end ArbitrarySignSylvesterInertia

/-!
## 3. Polynomial-Time Trace–Frobenius Indefiniteness Certificate (`m ≥ dim S`)
-/

section TraceFrobeniusIndefiniteness

/-- Squared Frobenius norm `‖M‖_F² = ∑_{i, j} M_{ij}²` of a real square matrix. -/
def frobSq {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) : ℝ :=
  ∑ i : Fin r, ∑ j : Fin r, (M i j) ^ 2

/-- For any symmetric matrix `M = Mᵀ`, `‖M‖_F² = tr(M * M)`. -/
theorem symm_frobSq_eq_trace_mul_self {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (hM : M.IsSymm) :
    frobSq M = (M * M).trace := by
  have hsym : ∀ i j : Fin r, M j i = M i j := fun i j => by
    simpa [Matrix.transpose_apply] using congrFun (congrFun hM.eq i) j
  simp only [frobSq, Matrix.trace, Matrix.diag, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [hsym i j, sq]

private lemma toEuclideanLin_inner_eq_dotProduct {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ)
    (x y : EuclideanSpace ℝ (Fin r)) :
    inner ℝ x (M.toEuclideanLin y) = x.ofLp ⬝ᵥ M.mulVec y.ofLp := by
  rw [PiLp.inner_apply]
  change ∑ i : Fin r, inner ℝ (x.ofLp i) ((Matrix.toLpLin 2 2 M y).ofLp i) = x.ofLp ⬝ᵥ M.mulVec y.ofLp
  simp [Matrix.toLpLin_apply, dotProduct, mul_comm]

private lemma isSymm_toEuclideanLin_isSymmetric {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ)
    (hM : M.IsSymm) : M.toEuclideanLin.IsSymmetric := fun x y => by
  rw [real_inner_comm y (M.toEuclideanLin x), toEuclideanLin_inner_eq_dotProduct,
    toEuclideanLin_inner_eq_dotProduct]
  calc
    y.ofLp ⬝ᵥ M.mulVec x.ofLp = (Mᵀ.mulVec y.ofLp) ⬝ᵥ x.ofLp := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    _ = x.ofLp ⬝ᵥ M.mulVec y.ofLp := by rw [hM.eq, dotProduct_comm]

private lemma spectral_trace_and_frobSq {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (hM : M.IsSymm) :
    let hH : M.IsHermitian := hM
    let lam : Fin r → ℝ := hH.eigenvalues
    let U : Matrix (Fin r) (Fin r) ℝ := (hH.eigenvectorUnitary : Matrix (Fin r) (Fin r) ℝ)
    M.trace = ∑ i : Fin r, lam i ∧
      frobSq M = ∑ i : Fin r, (lam i) ^ 2 ∧
      ∀ i : Fin r, (U.mulVec (Pi.single i 1)) ⬝ᵥ M.mulVec (U.mulVec (Pi.single i 1)) = lam i := by
  intro hH lam U
  have hspec : M = U * Matrix.diagonal lam * Uᵀ := by
    have h := hH.spectral_theorem
    simpa [U, lam, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have hUtU : Uᵀ * U = 1 := by
    have h := (Matrix.mem_unitaryGroup_iff'.mp hH.eigenvectorUnitary.2)
    simpa [U, Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial] using h
  have htr : M.trace = ∑ i : Fin r, lam i := by
    calc
      M.trace = (U * Matrix.diagonal lam * Uᵀ).trace := by rw [hspec]
      _ = (Uᵀ * (U * Matrix.diagonal lam)).trace := Matrix.trace_mul_comm _ _
      _ = ((Uᵀ * U) * Matrix.diagonal lam).trace := by rw [Matrix.mul_assoc]
      _ = (Matrix.diagonal lam).trace := by rw [hUtU, Matrix.one_mul]
      _ = ∑ i : Fin r, lam i := Matrix.trace_diagonal lam
  have hfrob : frobSq M = ∑ i : Fin r, (lam i) ^ 2 := by
    rw [symm_frobSq_eq_trace_mul_self M hM]
    have hM2 : M * M = U * (Matrix.diagonal lam * Matrix.diagonal lam) * Uᵀ := by
      calc
        M * M = (U * Matrix.diagonal lam * Uᵀ) * (U * Matrix.diagonal lam * Uᵀ) := by rw [hspec]
        _ = U * Matrix.diagonal lam * (Uᵀ * U) * Matrix.diagonal lam * Uᵀ := by
            simp only [Matrix.mul_assoc]
        _ = U * (Matrix.diagonal lam * Matrix.diagonal lam) * Uᵀ := by
            rw [hUtU, Matrix.mul_one]
            simp only [Matrix.mul_assoc]
    calc
      (M * M).trace = (U * (Matrix.diagonal lam * Matrix.diagonal lam) * Uᵀ).trace := by rw [hM2]
      _ = (Uᵀ * (U * (Matrix.diagonal lam * Matrix.diagonal lam))).trace := Matrix.trace_mul_comm _ _
      _ = ((Uᵀ * U) * (Matrix.diagonal lam * Matrix.diagonal lam)).trace := by rw [Matrix.mul_assoc]
      _ = (Matrix.diagonal lam * Matrix.diagonal lam).trace := by rw [hUtU, Matrix.one_mul]
      _ = (Matrix.diagonal (fun i => (lam i) ^ 2)).trace := by
          rw [Matrix.diagonal_mul_diagonal]
          congr 1; ext i; ring
      _ = ∑ i : Fin r, (lam i) ^ 2 := Matrix.trace_diagonal _
  have hquad : ∀ i : Fin r,
      (U.mulVec (Pi.single i 1)) ⬝ᵥ M.mulVec (U.mulVec (Pi.single i 1)) = lam i := by
    intro i
    have hMU : M.mulVec (U.mulVec (Pi.single i 1)) =
        U.mulVec ((Matrix.diagonal lam).mulVec (Pi.single i 1)) := by
      rw [Matrix.mulVec_mulVec, hspec, Matrix.mul_assoc, Matrix.mul_assoc, hUtU, Matrix.mul_one,
        ← Matrix.mulVec_mulVec]
    rw [hMU, Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.vecMul_vecMul, hUtU,
      Matrix.vecMul_one]
    simp [Matrix.mulVec_diagonal, dotProduct, Pi.single_apply]
  exact ⟨htr, hfrob, hquad⟩

private lemma sum_sq_le_sq_sum_of_same_sign {r : ℕ} (lam : Fin r → ℝ)
    (hsame : ∀ i j : Fin r, 0 ≤ lam i * lam j) :
    ∑ i : Fin r, (lam i) ^ 2 ≤ (∑ i : Fin r, lam i) ^ 2 := by
  have hexp : (∑ i : Fin r, lam i) ^ 2 = ∑ i : Fin r, ∑ j : Fin r, lam i * lam j := by
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
  rw [hexp]
  refine Finset.sum_le_sum fun i _ => ?_
  have hsplit : ∑ j : Fin r, lam i * lam j =
      lam i * lam i + ∑ j ∈ Finset.univ.erase i, lam i * lam j :=
    (Finset.add_sum_erase Finset.univ (fun j => lam i * lam j) (Finset.mem_univ i)).symm
  rw [hsplit, ← sq]
  have hnn : 0 ≤ ∑ j ∈ Finset.univ.erase i, lam i * lam j :=
    Finset.sum_nonneg fun j _ => hsame i j
  linarith

/-- **PSD Trace–Frobenius Inequality:** every symmetric positive-semidefinite matrix satisfies
`‖M‖_F² ≤ (tr M)²`. -/
theorem symm_psd_frobSq_le_trace_sq {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (hM : M.IsSymm)
    (hpsd : ∀ x : Fin r → ℝ, 0 ≤ x ⬝ᵥ M.mulVec x) :
    frobSq M ≤ M.trace ^ 2 := by
  let hH : M.IsHermitian := hM
  obtain ⟨htr, hfrob, hquad⟩ := spectral_trace_and_frobSq M hM
  rw [htr, hfrob]
  refine sum_sq_le_sq_sum_of_same_sign _ fun i j => ?_
  have hi : 0 ≤ hH.eigenvalues i := by rw [← hquad i]; exact hpsd _
  have hj : 0 ≤ hH.eigenvalues j := by rw [← hquad j]; exact hpsd _
  exact mul_nonneg hi hj

/-- **NSD Trace–Frobenius Inequality:** every symmetric negative-semidefinite matrix satisfies
`‖M‖_F² ≤ (tr M)²`. -/
theorem symm_nsd_frobSq_le_trace_sq {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (hM : M.IsSymm)
    (hnsd : ∀ x : Fin r → ℝ, x ⬝ᵥ M.mulVec x ≤ 0) :
    frobSq M ≤ M.trace ^ 2 := by
  let hH : M.IsHermitian := hM
  obtain ⟨htr, hfrob, hquad⟩ := spectral_trace_and_frobSq M hM
  rw [htr, hfrob]
  refine sum_sq_le_sq_sum_of_same_sign _ fun i j => ?_
  have hi : hH.eigenvalues i ≤ 0 := by rw [← hquad i]; exact hnsd _
  have hj : hH.eigenvalues j ≤ 0 := by rw [← hquad j]; exact hnsd _
  exact mul_nonneg_of_nonpos_of_nonpos hi hj

/-- **Polynomial-Time Trace–Frobenius Indefiniteness Certificate (Global):**
for any symmetric matrix `M ∈ ℝ^{r × r}`, if `(tr M)² < ‖M‖_F²`, then `M` is strictly indefinite
(`IsIndefiniteOn M.toEuclideanLin ⊤`) — certified in `O(r²)` trace/Frobenius arithmetic with zero
eigendecomposition. -/
theorem trace_frob_certifies_indefinite_top {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (hM : M.IsSymm)
    (hcert : M.trace ^ 2 < frobSq M) :
    IsIndefiniteOn M.toEuclideanLin ⊤ := by
  have hex_pos : ∃ x : Fin r → ℝ, 0 < x ⬝ᵥ M.mulVec x := by
    by_contra h
    push Not at h
    exact not_le_of_gt hcert (symm_nsd_frobSq_le_trace_sq M hM h)
  have hex_neg : ∃ x : Fin r → ℝ, x ⬝ᵥ M.mulVec x < 0 := by
    by_contra h
    push Not at h
    exact not_le_of_gt hcert (symm_psd_frobSq_le_trace_sq M hM h)
  rcases hex_pos with ⟨xp, hxp⟩
  rcases hex_neg with ⟨xn, hxn⟩
  refine ⟨⟨WithLp.toLp 2 xp, Submodule.mem_top, ?_⟩, ⟨WithLp.toLp 2 xn, Submodule.mem_top, ?_⟩⟩
  · rwa [toEuclideanLin_inner_eq_dotProduct]
  · rwa [toEuclideanLin_inner_eq_dotProduct]

/-- **Polynomial-Time Trace–Frobenius Subspace Indefiniteness Certificate (`Qᵀ H Q`):**
for any symmetric `H ∈ ℝ^{d × d}` and any frame matrix `Q ∈ ℝ^{d × r}` mapping into `S`,
`(tr(Qᵀ H Q))² < ‖Qᵀ H Q‖_F²` certifies `IsIndefiniteOn H.toEuclideanLin S`. -/
theorem trace_frob_certifies_indefinite_on_subspace {d r : ℕ}
    (H : Matrix (Fin d) (Fin d) ℝ) (hH : H.IsSymm)
    (S : Submodule ℝ (EuclideanSpace ℝ (Fin d)))
    (Q : Matrix (Fin d) (Fin r) ℝ)
    (hQ : ∀ y : EuclideanSpace ℝ (Fin r), Q.toEuclideanLin y ∈ S)
    (hcert : (Qᵀ * H * Q).trace ^ 2 < frobSq (Qᵀ * H * Q)) :
    IsIndefiniteOn H.toEuclideanLin S := by
  have hM : (Qᵀ * H * Q).IsSymm := by
    change (Qᵀ * H * Q)ᵀ = Qᵀ * H * Q
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hH.eq,
      Matrix.mul_assoc]
  rcases trace_frob_certifies_indefinite_top (Qᵀ * H * Q) hM hcert with
    ⟨⟨yp, _, hyp⟩, ⟨yn, _, hyn⟩⟩
  have hpull : ∀ y : EuclideanSpace ℝ (Fin r),
      inner ℝ (Q.toEuclideanLin y) (H.toEuclideanLin (Q.toEuclideanLin y)) =
        inner ℝ y ((Qᵀ * H * Q).toEuclideanLin y) := fun y => by
    rw [toEuclideanLin_inner_eq_dotProduct, toEuclideanLin_inner_eq_dotProduct]
    change (Matrix.toLpLin 2 2 Q y).ofLp ⬝ᵥ H.mulVec (Matrix.toLpLin 2 2 Q y).ofLp =
      y.ofLp ⬝ᵥ (Qᵀ * H * Q).mulVec y.ofLp
    rw [Matrix.toLpLin_apply]
    calc
      (Q.mulVec y.ofLp) ⬝ᵥ H.mulVec (Q.mulVec y.ofLp)
        = (y.ofLp ᵥ* Qᵀ) ⬝ᵥ H.mulVec (Q.mulVec y.ofLp) := by rw [Matrix.vecMul_transpose]
      _ = y.ofLp ⬝ᵥ Qᵀ.mulVec (H.mulVec (Q.mulVec y.ofLp)) := (Matrix.dotProduct_mulVec _ _ _).symm
      _ = y.ofLp ⬝ᵥ (Qᵀ * H * Q).mulVec y.ofLp := by
          rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]
  refine ⟨⟨Q.toEuclideanLin yp, hQ yp, ?_⟩, ⟨Q.toEuclideanLin yn, hQ yn, ?_⟩⟩
  · rwa [hpull]
  · rwa [hpull]

/-- **Dense-Layer Pearce Null-Cone Certification Without Eigendecomposition:**
whenever `(tr(Qᵀ H_v Q))² < ‖Qᵀ H_v Q‖_F²` on a frame `Q` inside
`S = linearAndCrossSubspace W_prot (pearceMatrix Wg Wu Wd v).toEuclideanLin x`, there exists a
nonzero steerer `s ∈ S` eliminating 100% of linear collateral on `W_prot` and 100% of Pearce
quadratic collateral for all `α : ℝ`. -/
theorem trace_frob_certifies_pearceMatrix_null_cone {m d p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin d) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ)
    (W_prot : Submodule ℝ (EuclideanSpace ℝ (Fin d))) (x : EuclideanSpace ℝ (Fin d))
    (Q : Matrix (Fin d) (Fin r) ℝ)
    (hQ : ∀ y : EuclideanSpace ℝ (Fin r),
      Q.toEuclideanLin y ∈ linearAndCrossSubspace W_prot (pearceMatrix Wg Wu Wd v).toEuclideanLin x)
    (hcert : (Qᵀ * pearceMatrix Wg Wu Wd v * Q).trace ^ 2 <
      frobSq (Qᵀ * pearceMatrix Wg Wu Wd v * Q)) :
    ∃ s ∈ linearAndCrossSubspace W_prot (pearceMatrix Wg Wu Wd v).toEuclideanLin x,
      s ≠ 0 ∧ s ∈ zeroSecondOrderCone (pearceMatrix Wg Wu Wd v).toEuclideanLin x := by
  have hSymM := pearceMatrix_isSymm Wg Wu Wd v
  have hSymL := isSymm_toEuclideanLin_isSymmetric (pearceMatrix Wg Wu Wd v) hSymM
  have hind := trace_frob_certifies_indefinite_on_subspace (pearceMatrix Wg Wu Wd v) hSymM
    (linearAndCrossSubspace W_prot (pearceMatrix Wg Wu Wd v).toEuclideanLin x) Q hQ hcert
  rcases indefinite_null_cone_nonzero_exists W_prot hSymL x hind with
    ⟨s, hsS, hsne, _, hall⟩
  exact ⟨s, hsS, hsne, (zeroSecondOrderCone_iff_all_alpha_zero_collateral hSymL x s).mpr hall⟩

/-- **Exact Single-Neuron Trace–Frobenius Gap Identity:**
`‖c • symmOuterGrad w u‖_F² - (tr(c • symmOuterGrad w u))² = (c² / 2) (‖w‖² ‖u‖² - ⟨w, u⟩²)`. -/
theorem symmOuterGrad_frobSq_sub_trace_sq {n : ℕ} (c : ℝ) (w u : Fin n → ℝ) :
    frobSq (c • symmOuterGrad w u) - (c • symmOuterGrad w u).trace ^ 2 =
      (c ^ 2 / 2) * ((w ⬝ᵥ w) * (u ⬝ᵥ u) - (w ⬝ᵥ u) ^ 2) := by
  have htr : (c • symmOuterGrad w u).trace = c * (w ⬝ᵥ u) := by
    rw [Matrix.trace_smul, smul_eq_mul, symmOuterGrad_trace]
  have hfrob : frobSq (c • symmOuterGrad w u) =
      (c ^ 2 / 2) * ((w ⬝ᵥ w) * (u ⬝ᵥ u) + (w ⬝ᵥ u) ^ 2) := by
    unfold frobSq
    have hterm : ∀ i j : Fin n, ((c • symmOuterGrad w u) i j) ^ 2 =
        (c ^ 2 / 4) * ((w i ^ 2) * (u j ^ 2) + 2 * ((w i * u i) * (w j * u j)) +
          (u i ^ 2) * (w j ^ 2)) := fun i j => by
      simp only [Matrix.smul_apply, symmOuterGrad, Matrix.of_apply, smul_eq_mul]
      ring
    simp_rw [hterm, ← Finset.mul_sum, Finset.sum_add_distrib]
    have hprod : ∀ f g : Fin n → ℝ,
        ∑ i : Fin n, ∑ j : Fin n, f i * g j = (∑ i : Fin n, f i) * (∑ j : Fin n, g j) :=
      fun f g => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => (Finset.mul_sum ..).symm
    have hmid : ∑ i : Fin n, ∑ j : Fin n, 2 * (w i * u i * (w j * u j)) =
        2 * (w ⬝ᵥ u) ^ 2 := by
      simp_rw [← Finset.mul_sum]
      rw [← Finset.sum_mul, dotProduct, sq]
    have hww : ∑ i : Fin n, w i ^ 2 = w ⬝ᵥ w := by
      simp only [dotProduct, sq]
    have huu : ∑ i : Fin n, u i ^ 2 = u ⬝ᵥ u := by
      simp only [dotProduct, sq]
    rw [hprod (fun i => w i ^ 2) (fun j => u j ^ 2), hprod (fun i => u i ^ 2) (fun j => w j ^ 2),
      hmid, hww, huu]
    ring
  rw [htr, hfrob]
  ring

/-- **Exact `m = 1` Recovery (`↔`):** for any nonzero readout weight `c ≠ 0`, the Trace–Frobenius
certificate holds **if and only if** `w` and `u` obey strict Cauchy–Schwarz `(w · u)² < (w · w)(u · u)`. -/
theorem single_neuron_trace_frob_iff_strict_cauchy_schwarz {n : ℕ}
    (c : ℝ) (hc : c ≠ 0) (w u : Fin n → ℝ) :
    (c • symmOuterGrad w u).trace ^ 2 < frobSq (c • symmOuterGrad w u) ↔
      (w ⬝ᵥ u) ^ 2 < (w ⬝ᵥ w) * (u ⬝ᵥ u) := by
  have hc2 : 0 < c ^ 2 / 2 := by positivity
  have hdiff := symmOuterGrad_frobSq_sub_trace_sq c w u
  constructor
  · intro hlt
    have hpos : 0 < (c ^ 2 / 2) * ((w ⬝ᵥ w) * (u ⬝ᵥ u) - (w ⬝ᵥ u) ^ 2) := by linarith
    have hsub : 0 < (w ⬝ᵥ w) * (u ⬝ᵥ u) - (w ⬝ᵥ u) ^ 2 := pos_of_mul_pos_right hpos hc2.le
    linarith
  · intro hcs
    have hpos : 0 < (c ^ 2 / 2) * ((w ⬝ᵥ w) * (u ⬝ᵥ u) - (w ⬝ᵥ u) ^ 2) :=
      mul_pos hc2 (by linarith)
    linarith

/-- **Direct Recovery of `BalancedSignature.single_neuron_balanced_signature` Hypothesis:**
in `EuclideanSpace ℝ (Fin n)`, `(tr H)² < ‖H‖_F²` at `m = 1` (`c ≠ 0`) is equivalent to
`|inner ℝ w u| < ‖w‖ * ‖u‖`. -/
theorem single_neuron_trace_frob_iff_balanced_signature_gap {n : ℕ}
    (c : ℝ) (hc : c ≠ 0) (w u : EuclideanSpace ℝ (Fin n)) :
    (c • symmOuterGrad w.ofLp u.ofLp).trace ^ 2 < frobSq (c • symmOuterGrad w.ofLp u.ofLp) ↔
      |inner ℝ w u| < ‖w‖ * ‖u‖ := by
  rw [single_neuron_trace_frob_iff_strict_cauchy_schwarz c hc w.ofLp u.ofLp]
  have hwu : w.ofLp ⬝ᵥ u.ofLp = inner ℝ w u := by
    rw [PiLp.inner_apply]; simp [dotProduct, mul_comm]
  have hww : w.ofLp ⬝ᵥ w.ofLp = ‖w‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]; simp [dotProduct, sq]
  have huu : u.ofLp ⬝ᵥ u.ofLp = ‖u‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]; simp [dotProduct, sq]
  rw [hwu, hww, huu]
  constructor
  · intro hlt
    have hsq : |inner ℝ w u| ^ 2 < (‖w‖ * ‖u‖) ^ 2 := by
      rw [sq_abs, mul_pow]; exact hlt
    nlinarith [abs_nonneg (inner ℝ w u), mul_nonneg (norm_nonneg w) (norm_nonneg u)]
  · intro hlt
    have hsq : |inner ℝ w u| ^ 2 < (‖w‖ * ‖u‖) ^ 2 := by
      nlinarith [abs_nonneg (inner ℝ w u), mul_nonneg (norm_nonneg w) (norm_nonneg u)]
    rw [sq_abs, mul_pow] at hsq
    exact hsq

/-!
### Sharpness Counterexamples (`3 I₂` Definite 2-Neuron Sum & `diag(4, 2, -1)` Sufficiency Boundary)
-/

/-- Gate weight matrix for the explicit 2-neuron `ℝ²` SwiGLU realization of `3 I₂ ≻ 0`. -/
def twoNeuronDefiniteWg : Matrix (Fin 2) (Fin 2) ℝ := ![![3, 1], ![3, -1]]

/-- Up weight matrix for the explicit 2-neuron `ℝ²` SwiGLU realization of `3 I₂ ≻ 0`. -/
def twoNeuronDefiniteWu : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 3], ![1, -3]]

/-- Down weight matrix (`I₂`) for the `3 I₂` counterexample. -/
def twoNeuronDefiniteWd : Matrix (Fin 2) (Fin 2) ℝ := 1

/-- Readout vector `(1/2, 1/2)` for the `3 I₂` counterexample. -/
def twoNeuronDefiniteV : Fin 2 → ℝ := ![1 / 2, 1 / 2]

/-- Two non-collinear indefinite SwiGLU neurons in `ℝ²` (`m = 2 = d`) sum to the strictly
positive-definite Pearce matrix `3 I₂`. -/
theorem twoNeuronDefinite_pearceMatrix_eq_three_id :
    pearceMatrix twoNeuronDefiniteWg twoNeuronDefiniteWu twoNeuronDefiniteWd twoNeuronDefiniteV =
      (3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext a b
  fin_cases a <;> fin_cases b <;>
    simp [pearceMatrix, twoNeuronDefiniteWg, twoNeuronDefiniteWu, twoNeuronDefiniteWd,
      twoNeuronDefiniteV, Fin.sum_univ_two] <;> norm_num

/-- Each individual neuron in the `3 I₂` counterexample is strictly non-collinear
(`(w_i · u_i)² = 36 < 100 = ‖w_i‖² ‖u_i‖²`), hence individually `(1+, 1-)` indefinite. -/
theorem twoNeuronDefinite_neurons_noncollinear (i : Fin 2) :
    (twoNeuronDefiniteWg i ⬝ᵥ twoNeuronDefiniteWu i) ^ 2 <
      (twoNeuronDefiniteWg i ⬝ᵥ twoNeuronDefiniteWg i) *
        (twoNeuronDefiniteWu i ⬝ᵥ twoNeuronDefiniteWu i) := by
  fin_cases i <;>
    simp [twoNeuronDefiniteWg, twoNeuronDefiniteWu, dotProduct, Fin.sum_univ_two] <;> norm_num

/-- `3 I₂` is strictly positive definite on `⊤` (proving `m < finrank S` is sharp). -/
theorem twoNeuronDefinite_isPosDefOn_top :
    IsPosDefOn ((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)).toEuclideanLin ⊤ := by
  intro u _ hune
  rw [toEuclideanLin_inner_eq_dotProduct]
  have hquad : u.ofLp ⬝ᵥ ((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)).mulVec u.ofLp =
      3 * (u.ofLp 0 ^ 2 + u.ofLp 1 ^ 2) := by
    simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two]
    ring
  rw [hquad]
  have hpos : 0 < u.ofLp 0 ^ 2 + u.ofLp 1 ^ 2 := by
    by_contra h
    have h0 : u.ofLp 0 ^ 2 + u.ofLp 1 ^ 2 = 0 := le_antisymm (not_lt.mp h) (by positivity)
    have h00 : u.ofLp 0 = 0 := by nlinarith [sq_nonneg (u.ofLp 0), sq_nonneg (u.ofLp 1)]
    have h01 : u.ofLp 1 = 0 := by nlinarith [sq_nonneg (u.ofLp 0), sq_nonneg (u.ofLp 1)]
    apply hune
    ext i
    fin_cases i
    · exact h00
    · exact h01
  linarith

/-- On `3 I₂`, `(tr(3 I₂))² = 36`. -/
theorem twoNeuronDefinite_trace_sq_eq :
    (((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)).trace) ^ 2 = 36 := by
  simp [Matrix.trace, Matrix.diag]
  norm_num

/-- On `3 I₂`, `‖3 I₂‖_F² = 18`. -/
theorem twoNeuronDefinite_frobSq_eq :
    frobSq ((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)) = 18 := by
  simp [frobSq, Fin.sum_univ_two]
  norm_num

/-- The Trace–Frobenius certificate cleanly rejects `3 I₂` (`‖3 I₂‖_F² = 18 ≤ 36 = (tr(3 I₂))²`). -/
theorem twoNeuronDefinite_trace_sq_ge_frobSq :
    frobSq ((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)) ≤
      (((3 : ℝ) • (1 : Matrix (Fin 2) (Fin 2) ℝ)).trace) ^ 2 := by
  rw [twoNeuronDefinite_frobSq_eq, twoNeuronDefinite_trace_sq_eq]
  norm_num

/-- **Honest Sufficiency Boundary (`diag(4, 2, -1)` is Indefinite):**
for `r ≥ 3`, `diag(4, 2, -1)` is strictly indefinite on `⊤`... -/
theorem trace_frob_not_necessary_indefinite :
    IsIndefiniteOn (Matrix.diagonal ![(4 : ℝ), 2, -1]).toEuclideanLin ⊤ := by
  refine ⟨⟨WithLp.toLp 2 ![1, 0, 0], Submodule.mem_top, ?_⟩,
    ⟨WithLp.toLp 2 ![0, 0, 1], Submodule.mem_top, ?_⟩⟩
  · rw [toEuclideanLin_inner_eq_dotProduct]
    simp [Matrix.mulVec_diagonal, dotProduct, Fin.sum_univ_three]
  · rw [toEuclideanLin_inner_eq_dotProduct]
    simp [Matrix.mulVec_diagonal, dotProduct, Fin.sum_univ_three]

/-- ...yet `‖diag(4, 2, -1)‖_F² = 21 ≤ 25 = (tr diag(4, 2, -1))²`, proving the Trace–Frobenius
inequality is strictly sufficient (not necessary) once `rank ≥ 3`. -/
theorem trace_frob_not_necessary_fails_ineq :
    frobSq (Matrix.diagonal ![(4 : ℝ), 2, -1]) ≤
      (Matrix.diagonal ![(4 : ℝ), 2, -1]).trace ^ 2 := by
  have hf : frobSq (Matrix.diagonal ![(4 : ℝ), 2, -1]) = 21 := by
    simp [frobSq, Fin.sum_univ_three]
    norm_num
  have ht : (Matrix.diagonal ![(4 : ℝ), 2, -1]).trace ^ 2 = 25 := by
    simp [Matrix.trace, Matrix.diag, Fin.sum_univ_three]
    norm_num
  rw [hf, ht]
  norm_num

end TraceFrobeniusIndefiniteness

end

end AtlasWhitebox.SwiGLU.PearceGrassmannSylvesterBridge
