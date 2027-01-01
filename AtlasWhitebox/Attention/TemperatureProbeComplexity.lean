import AtlasWhitebox.Attention.TemperatureReadoutEquivalence
import SequenceOptim.Attention.SoftmaxQueryRank

/-!
# Comparing two softmax response curves at arbitrary inverse temperatures

Exponentials with distinct real rates form a Chebyshev system. Applying the package's
single-head separation result to the cross-products of two independently normalized heads
allows arbitrary distinct probe locations.
-/
namespace AtlasWhitebox.Attention.TemperatureProbeComplexity
open SequenceOptim.Attention

open scoped BigOperators
open Finset AtlasWhitebox.Attention.TemperatureReadoutEquivalence

variable {I J : Type*} [Fintype I] [Fintype J] [Nonempty I] [Nonempty J]

/-- Any distinct locations work once their number reaches the number of distinct pair sums.
Both heads can have repeated logits, unrelated values, and different numbers of keys. -/
theorem all_of_arbitrary_probes (s v : I → ℝ) (t w : J → ℝ) (P : Finset ℝ)
    (hcard : (spectrum s t).card ≤ P.card)
    (he : ∀ β ∈ P, readout β s v = readout β t w) :
    ∀ β, readout β s v = readout β t w := by
  classical
  let S := spectrum s t
  let e := S.equivFin.symm
  let k (j : Fin S.card) : ℝ := e j
  let c := imbalance s v t w
  obtain ⟨Q, hQP, hQ⟩ := Finset.exists_subset_card_eq hcard
  let q := Q.orderEmbOfFin hQ
  have hz (i : Fin S.card) : ∑ j, c (k j) * Real.exp (k j * q i) = 0 := by
    calc
      ∑ j, c (k j) * Real.exp (k j * q i) =
          ∑ j, c (k j) * Real.exp (q i * k j) := by simp_rw [mul_comm (q i)]
      _ = ∑ z : S, c z * Real.exp (q i * z) :=
        e.sum_comp (fun z : S => c z * Real.exp (q i * z))
      _ = ∑ z ∈ S, c z * Real.exp (q i * z) :=
        S.sum_coe_sort (fun z => c z * Real.exp (q i * z))
      _ = 0 := (readout_eq_iff_sum _ s v t w).mp (he _ (hQP (Q.orderEmbOfFin_mem hQ i)))
  have hc := SoftmaxQueryRank.exponential_coefficients_zero q k (fun j => c (k j))
    q.strictMono (Subtype.val_injective.comp e.injective) hz
  intro β
  apply (readout_eq_iff_sum _ s v t w).mpr
  apply sum_eq_zero
  intro z hmem
  have hc' : c z = 0 := by simpa [k, e] using hc (S.equivFin ⟨z, hmem⟩)
  exact mul_eq_zero_of_left hc' _

end AtlasWhitebox.Attention.TemperatureProbeComplexity
