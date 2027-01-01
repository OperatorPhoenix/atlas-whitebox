import VerificationKernel.Kernel.Decisions.EditGauge
import AtlasWhitebox.SwiGLU.SigmoidTailSeparation
import Mathlib.Algebra.Module.Submodule.Union

/-!
# Functional equivalence from the signed gate rows of a SwiGLU write

For a scalar read of one bias-free feedforward layer, group the down-times-up maps
by gate row, including its negative. The entire write vanishes exactly when each
unsigned gate class cancels and the remaining quadratic vanishes. This gives an
elementary real-ray proof of the whole-space criterion in Konda (2026), Prop. B.9.
-/

namespace AtlasWhitebox.SwiGLU.WeightEquivalence

open VerificationKernel.Mechanics.Recovered.EditGauge
open scoped BigOperators

variable {E ι : Type*} [AddCommGroup E] [Module ℝ E] [Fintype ι]

/-- The scalar output after combining rows with gates exactly equal to ±g. -/
noncomputable def signedWrite (g p n : ι → Module.Dual ℝ E) (x : E) : ℝ :=
  ∑ i, (p i x * silu (g i x) + n i x * silu (-(g i x)))

private theorem generic_ray (g : ι → Module.Dual ℝ E) (L : Module.Dual ℝ E)
    (hg : ∀ i, g i ≠ 0) (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j)
    (hL : L ≠ 0) :
    ∃ x, L x ≠ 0 ∧ (∀ i, g i x ≠ 0) ∧ Function.Injective (fun i => |g i x|) := by
  classical
  let sums := Finset.univ.image (fun ij : ι × ι => g ij.1 + g ij.2)
  let diffs := Finset.univ.image (fun ij : ι × ι => g ij.1 - g ij.2)
  let fs := (insert L (Finset.univ.image g ∪ (sums ∪ diffs))).erase 0
  obtain ⟨x, hx⟩ := Module.Dual.exists_forall_ne_zero_of_forall_exists
    (fun f : fs => (f.1 : Module.Dual ℝ E)) (by
      intro f
      by_contra! hz
      exact (Finset.mem_erase.mp f.property).1 (LinearMap.ext hz))
  have avoid (f : Module.Dual ℝ E) (h : f ∈ fs) : f x ≠ 0 := hx ⟨f,h⟩
  refine ⟨x, avoid L (by simp [fs,hL]), fun i => avoid (g i) ?_, ?_⟩
  · exact Finset.mem_erase.mpr ⟨hg i, Finset.mem_insert_of_mem <|
      Finset.mem_union_left _ (Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩)⟩
  · intro i j hij
    by_contra hne
    obtain ⟨hn, hp⟩ := hd i j hne
    rcases abs_eq_abs.mp hij with h | h
    · apply avoid (g i - g j) (Finset.mem_erase.mpr ⟨sub_ne_zero.mpr hn,
        Finset.mem_insert_of_mem <| Finset.mem_union_right _ <| Finset.mem_union_right _ <|
          Finset.mem_image.mpr ⟨(i,j), Finset.mem_univ _, rfl⟩⟩)
      exact sub_eq_zero.mpr h
    · apply avoid (g i + g j) (Finset.mem_erase.mpr ⟨fun h0 => hp (eq_neg_of_add_eq_zero_left h0),
        Finset.mem_insert_of_mem <| Finset.mem_union_right _ <| Finset.mem_union_left _ <|
          Finset.mem_image.mpr ⟨(i,j), Finset.mem_univ _, rfl⟩⟩)
      exact eq_neg_iff_add_eq_zero.mp h

private theorem silu_sub_neg (z : ℝ) : silu z - silu (-z) = z := by
  simp only [silu, neg_neg, Real.exp_neg]
  have he := Real.exp_pos z
  field_simp
  ring

private theorem drop_gate_pairs (g p n : ι → Module.Dual ℝ E)
    (h : ∀ i, p i + n i = 0) (x : E) :
    signedWrite g p n x = ∑ i, p i x * g i x := by
  apply Finset.sum_congr rfl
  intro i _
  have hzero : p i x + n i x = 0 := LinearMap.congr_fun (h i) x
  have hid := silu_sub_neg (g i x)
  linear_combination (silu (-(g i x))) * hzero + (p i x) * hid

/-- The unsigned linear maps and the residual quadratic classify a scalar SwiGLU write. -/
theorem signedWrite_eq_zero_iff
    (g p n : ι → Module.Dual ℝ E) (hg : ∀ i, g i ≠ 0)
    (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j) :
    (∀ x, signedWrite g p n x = 0) ↔
      (∀ i, p i + n i = 0) ∧ (∀ x, ∑ i, p i x * g i x = 0) := by
  constructor
  · intro hw
    have hc (j : ι) : p j + n j = 0 := by
      by_contra hne
      obtain ⟨x, htest, hx, hdist⟩ := generic_ray g (p j + n j) hg hd hne
      apply htest
      apply SigmoidTailSeparation.signed_ray_coefficients (fun i => g i x) (fun i => p i x) (fun i => n i x) hx hdist _ j
      intro t ht
      apply (mul_eq_zero.mp (_ : t^2 * _ = 0)).resolve_left (pow_ne_zero 2 ht.ne')
      rw [Finset.mul_sum]
      convert hw (t • x) using 1
      unfold signedWrite
      apply Finset.sum_congr rfl
      intro i _
      simp only [map_smul, smul_eq_mul, silu, neg_neg, mul_comm t (g i x)]
      ring
    exact ⟨hc, fun x => (drop_gate_pairs g p n hc x).symm.trans (hw x)⟩
  · rintro ⟨hc,hq⟩ x
    exact (drop_gate_pairs g p n hc x).trans (hq x)

/-- Test equality of whole writes from their stored coefficient maps. The common
roster may include gates absent on either side by taking their coefficients to be zero.
For a vector write this criterion applies to each output coordinate. -/
theorem signedWrite_eq_iff (g p n p' n' : ι → Module.Dual ℝ E)
    (hg : ∀ i, g i ≠ 0) (hd : ∀ i j, i ≠ j → g i ≠ g j ∧ g i ≠ -g j) :
    (∀ x, signedWrite g p n x = signedWrite g p' n' x) ↔
      (∀ i, p i + n i = p' i + n' i) ∧
      (∀ x, ∑ i, p i x * g i x = ∑ i, p' i x * g i x) := by
  let dp := fun i => p i - p' i
  let dn := fun i => n i - n' i
  have coeff (i : ι) : dp i + dn i = (p i + n i) - (p' i + n' i) := by
    dsimp [dp, dn]
    abel
  have hw (x : E) : signedWrite g dp dn x = signedWrite g p n x - signedWrite g p' n' x := by
    unfold signedWrite
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [dp, dn, LinearMap.sub_apply]
    ring
  have hq (x : E) : ∑ i, dp i x * g i x =
      (∑ i, p i x * g i x) - ∑ i, p' i x * g i x := by
    simp only [dp, LinearMap.sub_apply, sub_mul, Finset.sum_sub_distrib]
  constructor
  · intro h
    obtain ⟨hc, hr⟩ := (signedWrite_eq_zero_iff g dp dn hg hd).mp
      (fun x => (hw x).trans (sub_eq_zero.mpr (h x)))
    refine ⟨fun i => ?_, fun x => sub_eq_zero.mp ((hq x).symm.trans (hr x))⟩
    exact sub_eq_zero.mp ((coeff i).symm.trans (hc i))
  · rintro ⟨hc, hr⟩ x
    apply sub_eq_zero.mp
    rw [← hw]
    apply (signedWrite_eq_zero_iff g dp dn hg hd).mpr _ x
    refine ⟨fun i => ?_, fun y => (hq y).trans (sub_eq_zero.mpr (hr y))⟩
    exact (coeff i).trans (sub_eq_zero.mpr (hc i))

end AtlasWhitebox.SwiGLU.WeightEquivalence

