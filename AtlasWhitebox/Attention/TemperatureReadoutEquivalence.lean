import VerificationKernel.Kernel.Discovery.QueriedMemory.ExponentialAndAccessibleMemory
import AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge.LogSumExpAndMass

/-!
# Finite certificates for an attention readout as inverse temperature varies

Two independent finite heads may have different logits, values and lengths. Their scalar
readouts agree at every real inverse temperature exactly when the signed value difference
sums to zero on each fiber of the pairwise logit-sum map. Equally spaced probes can test
this condition, even with coincident logits and an arbitrary starting temperature.
-/
namespace AtlasWhitebox.Attention.TemperatureReadoutEquivalence

open scoped BigOperators
open Finset AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
noncomputable section

variable {I J : Type*} [Fintype I] [Fintype J]

/-- Scalar value returned by an unmasked finite softmax head. -/
def readout (β : ℝ) (s v : I → ℝ) : ℝ := ∑ i, softmax β s i * v i

/-- All pairwise sums of logits, with repetitions removed. -/
def spectrum (s : I → ℝ) (t : J → ℝ) : Finset ℝ :=
  univ.image (fun p : I × J => s p.1 + t p.2)

/-- The signed value carried by one sum of logits after clearing the normalizers. -/
def imbalance (s v : I → ℝ) (t w : J → ℝ) (z : ℝ) : ℝ :=
  ∑ p ∈ univ.filter (fun p : I × J => s p.1 + t p.2 = z), (v p.1 - w p.2)

private theorem readout_ratio (β : ℝ) (s v : I → ℝ) :
    readout β s v = (∑ i, Real.exp (β * s i) * v i) / ∑ i, Real.exp (β * s i) := by
  unfold readout softmax
  rw [Finset.sum_div]
  exact sum_congr rfl fun _ _ => by ring

private theorem cross_product (β : ℝ) (s v : I → ℝ) (t w : J → ℝ) :
    (∑ p : I × J, (v p.1 - w p.2) * Real.exp (β * (s p.1 + t p.2))) =
    (∑ i, Real.exp (β * s i) * v i) * (∑ j, Real.exp (β * t j)) -
      (∑ i, Real.exp (β * s i)) * (∑ j, Real.exp (β * t j) * w j) := by
  rw [Fintype.sum_prod_type]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [← sum_sub_distrib]
  exact sum_congr rfl fun j _ => by rw [mul_add, Real.exp_add]; ring

private theorem grouped (β : ℝ) (s v : I → ℝ) (t w : J → ℝ) :
    ∑ z ∈ spectrum s t, imbalance s v t w z * Real.exp (β * z) =
    ∑ p : I × J, (v p.1 - w p.2) * Real.exp (β * (s p.1 + t p.2)) := by
  classical
  let f (p : I × J) := s p.1 + t p.2
  rw [← sum_fiberwise_of_maps_to (s := (univ : Finset (I × J))) (t := spectrum s t)
    (g := f) (fun _ hp => mem_image_of_mem _ hp) (fun p => (v p.1 - w p.2) * Real.exp (β * f p))]
  apply sum_congr rfl
  intro z _
  unfold imbalance
  rw [sum_mul]
  exact sum_congr rfl fun p hp => by rw [show f p = z from (mem_filter.mp hp).2]

variable [Nonempty I] [Nonempty J]

/-- The denominators are positive, so a single readout comparison is a linear test of fiber masses. -/
theorem readout_eq_iff_sum (β : ℝ) (s v : I → ℝ) (t w : J → ℝ) :
    readout β s v = readout β t w ↔
      ∑ z ∈ spectrum s t, imbalance s v t w z * Real.exp (β * z) = 0 := by
  rw [grouped, cross_product, sub_eq_zero, readout_ratio, readout_ratio,
    div_eq_div_iff (softmax_denom_pos β s).ne' (softmax_denom_pos β t).ne']
  rw [mul_comm (∑ j, Real.exp (β * t j) * w j)]

private theorem eq_zero_of_grid (S : Finset ℝ) (c : ℝ → ℝ) (a h : ℝ) (hh : h ≠ 0)
    (hm : ∀ j : ℕ, j < S.card → ∑ z ∈ S, c z * Real.exp ((a + j * h) * z) = 0) :
    ∀ z ∈ S, c z = 0 := by
  classical
  let e := S.equivFin.symm
  let node (i : Fin S.card) := Real.exp (h * (e i : ℝ))
  let scale (i : Fin S.card) := Real.exp (a * (e i : ℝ))
  have hinj : Function.Injective node := by
    intro i j hij
    apply e.injective
    apply Subtype.ext
    exact mul_left_cancel₀ hh (Real.exp_injective hij)
  have hz := Matrix.eq_zero_of_forall_pow_sum_mul_pow_eq_zero (v := fun i => c (e i) * scale i)
    hinj (fun (j : Fin S.card) => by
      calc
        ∑ i, c (e i) * scale i * node i ^ j.val =
            ∑ i, c (e i) * Real.exp ((a + j.val * h) * (e i : ℝ)) := by
              apply sum_congr rfl
              intro i _
              rw [add_mul, Real.exp_add, mul_assoc (j.val : ℝ) h, Real.exp_nat_mul]
              dsimp [scale, node]
              ring
        _ = ∑ z : S, c z * Real.exp ((a + j.val * h) * z) :=
          e.sum_comp (fun z : S => c z * Real.exp ((a + j.val * h) * z))
        _ = ∑ z ∈ S, c z * Real.exp ((a + j.val * h) * z) :=
          Finset.sum_coe_sort S (fun z => c z * Real.exp ((a + j.val * h) * z))
        _ = 0 := hm j.val j.isLt)
  intro z hzS
  have hz' := congrFun hz (S.equivFin ⟨z, hzS⟩)
  have := (mul_eq_zero.mp hz').resolve_right (Real.exp_ne_zero _)
  simpa [e] using this

/-- Agreement on as many evenly spaced probes as there are distinct logit sums certifies the
whole temperature curve. The spacing can have either sign and must be nonzero. -/
theorem grid_iff_all (s v : I → ℝ) (t w : J → ℝ) (a h : ℝ) (hh : h ≠ 0) :
    (∀ j : ℕ, j < (spectrum s t).card →
      readout (a + j * h) s v = readout (a + j * h) t w) ↔
    ∀ β : ℝ, readout β s v = readout β t w := by
  refine ⟨fun H => ?_, fun H j _ => H _⟩
  have hz := eq_zero_of_grid (spectrum s t) (imbalance s v t w) a h hh
    (fun j hj => (readout_eq_iff_sum _ s v t w).mp (H j hj))
  intro β
  apply (readout_eq_iff_sum _ s v t w).mpr
  exact sum_eq_zero fun z hmem => by rw [hz z hmem, zero_mul]

/-- Complete algebraic obstruction, including repeated scores, different key sets and ties. -/
theorem all_iff_fibers (s v : I → ℝ) (t w : J → ℝ) :
    (∀ β : ℝ, readout β s v = readout β t w) ↔ ∀ z : ℝ, imbalance s v t w z = 0 := by
  constructor
  · intro hall z
    by_cases hmem : z ∈ spectrum s t
    · exact eq_zero_of_grid (spectrum s t) (imbalance s v t w) 0 1 one_ne_zero
        (fun j _ => (readout_eq_iff_sum _ s v t w).mp (hall _)) z hmem
    · unfold imbalance
      have he : univ.filter (fun p : I × J => s p.1 + t p.2 = z) = ∅ := by
        apply eq_empty_iff_forall_notMem.mpr
        intro p hp
        exact hmem (mem_image.mpr ⟨p, mem_univ _, (mem_filter.mp hp).2⟩)
      rw [he, sum_empty]
  · intro hz β
    apply (readout_eq_iff_sum _ s v t w).mpr
    simp [hz]

end
end AtlasWhitebox.Attention.TemperatureReadoutEquivalence
