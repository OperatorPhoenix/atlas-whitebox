import EconomicNetworks.Hodge.FiniteAffineAlternative
import Mathlib

/-!
# Detecting a compulsory change of effective attention conductance

The cross-read is independent of the choice of representing edge conductances.
Its bilinear identity is a finite weighted-graph analogue of Alessandrini's
conductivity identity. Original finite-affine Farkas supplies the converse
for compatibility with all nonnegative shared conductances in row error bands.
-/

namespace AtlasWhitebox.DecisionContracts.AttentionReciprocity

open scoped BigOperators
open EconomicNetworks.Hodge.FiniteAffineAlternative

noncomputable section

variable {n m : ℕ}

def gap (B : Fin n → Fin m → ℝ) (d : Fin n → ℝ) (j : Fin m) := ∑ i, B i j * d i

def flow (B : Fin n → Fin m → ℝ) (c : Fin m → ℝ) (d : Fin n → ℝ) (i : Fin n) :=
  ∑ j, B i j * c j * gap B d j

private theorem transfer (B : Fin n → Fin m → ℝ) (c : Fin m → ℝ) (d e : Fin n → ℝ) :
    (∑ i, d i * flow B c e i) = ∑ j, c j * gap B d j * gap B e j := by
  unfold flow
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  calc
    _ = ∑ i, (B i j * d i) * (c j * gap B e j) := Finset.sum_congr rfl fun i _ => by ring
    _ = _ := by rw [← Finset.sum_mul]; unfold gap; ring

theorem reciprocity (B : Fin n → Fin m → ℝ) (c k : Fin m → ℝ) (d e : Fin n → ℝ) :
    (∑ i, d i*flow B k e i) - (∑ i, e i*flow B c d i) =
      ∑ j, (k j-c j)*gap B d j*gap B e j := by
  rw [transfer, transfer, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- Any edge allocation admitting the two observed responses pays the bound. -/
theorem compulsory_change_bound (B : Fin n → Fin m → ℝ) (c k : Fin m → ℝ) (d e : Fin n → ℝ)
    (M : ℝ) (h : ∀ j, |k j-c j| ≤ M) :
    |(∑ i, d i*flow B k e i) - (∑ i, e i*flow B c d i)| ≤
      M * ∑ j, |gap B d j*gap B e j| := by
  rw [reciprocity, Finset.mul_sum]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  refine Finset.sum_le_sum fun j _ => ?_
  rw [mul_assoc, abs_mul]
  exact mul_le_mul_of_nonneg_right (h j) (abs_nonneg _)

private theorem band_read (r x y eps : Fin n → ℝ) (h : ∀ i, |x i-y i| ≤ eps i) :
    |(∑ i, r i*x i) - (∑ i, r i*y i)| ≤ ∑ i, |r i| * eps i := by
  rw [← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)

/-- A measured cross-read pays both independent bands and the largest possible
change between any two representing conductance arrays. -/
theorem charged_reciprocity (B : Fin n → Fin m → ℝ) (c k : Fin m → ℝ) (d e u v eps0 eps1 : Fin n → ℝ)
    (M : ℝ) (hc : ∀ j, |k j-c j| ≤ M) (hu : ∀ i, |u i-flow B c d i| ≤ eps0 i)
    (hv : ∀ i, |v i-flow B k e i| ≤ eps1 i) :
    |(∑ i, d i*v i) - (∑ i, e i*u i)| ≤ M*(∑ j, |gap B d j*gap B e j|) +
      (∑ i, |d i| * eps1 i) + ∑ i, |e i| * eps0 i := by
  let a := ∑ i, d i*flow B k e i
  let b := ∑ i, e i*flow B c d i
  let x := ∑ i, d i*v i
  let y := ∑ i, e i*u i
  change |x-y| ≤ _
  rw [show x-y=(a-b+(x-a))+(b-y) by ring]
  have h0 : |b-y| ≤ ∑ i, |e i| * eps0 i := by rw [abs_sub_comm]; exact band_read e _ _ _ hu
  exact (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add
    (compulsory_change_bound B c k d e M hc) (band_read d _ _ _ hv))) h0)

private theorem transpose_sum (A : Fin n → Fin m → ℝ) (r : Fin n → ℝ) (c : Fin m → ℝ) :
    (∑ i, r i * ∑ j, A i j*c j) = ∑ j, (∑ i, r i*A i j)*c j := by
  simp only [Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

/-- Necessary and sufficient separation over all nonnegative edge variables.
Rows may stack different contexts, measurement coordinates and error bands. -/
theorem uncertain_cone_farkas (A : Fin n → Fin m → ℝ) (h eps : Fin n → ℝ) (hr : ∀ i, 0 ≤ eps i) :
    (∃ c : Fin m → ℝ, (∀ j, 0 ≤ c j) ∧ ∀ i, |(∑ j, A i j*c j)-h i| ≤ eps i) ↔
    ∀ r : Fin n → ℝ, (∀ j, (∑ i, r i*A i j) ≤ 0) → (∑ i, r i*h i) ≤ ∑ i, |r i| * eps i := by
  classical
  constructor
  · rintro ⟨c,hc,he⟩ r hA
    have hsum : (∑ i, r i*(∑ j, A i j*c j)) ≤ 0 := by
      rw [transpose_sum]
      exact Finset.sum_nonpos fun j _ => mul_nonpos_of_nonpos_of_nonneg (hA j) (hc j)
    have hd i : r i*h i - r i*(∑ j, A i j*c j) ≤ |r i| * eps i := by
      rw [← mul_sub]
      apply (le_abs_self _).trans
      rw [abs_mul, abs_sub_comm]
      exact mul_le_mul_of_nonneg_left (he i) (abs_nonneg _)
    have total := Finset.sum_le_sum (s := Finset.univ) fun i _ => hd i
    rw [Finset.sum_sub_distrib] at total
    linarith
  · intro valid
    let negUnit := fun (k j : Fin m) => if j = k then (-1:ℝ) else 0
    let rows : (Fin n ⊕ Fin n) ⊕ Fin m → Fin m → ℝ :=
      Sum.elim (Sum.elim A (fun i j => -A i j)) negUnit
    let rhs : (Fin n ⊕ Fin n) ⊕ Fin m → ℝ :=
      Sum.elim (Sum.elim (fun i => h i+eps i) (fun i => -h i+eps i)) (fun _ => 0)
    have ok (p : (Fin n ⊕ Fin n) ⊕ Fin m → ℝ) (hp : ∀ i, 0 ≤ p i)
        (hz : ∀ j, (∑ i, p i*rows i j) = 0) : 0 ≤ ∑ i, p i*rhs i := by
      let a := fun i => p (.inl (.inl i))
      let b := fun i => p (.inl (.inr i))
      let r := fun i => b i-a i
      have col j : (∑ i, r i*A i j) ≤ 0 := by
        have H := hz j
        simp only [Fintype.sum_sum_type, rows, Sum.elim_inl, Sum.elim_inr, mul_neg,
          Finset.sum_neg_distrib, negUnit, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
          Finset.mem_univ, if_true] at H
        change (∑ i, (b i-a i)*A i j) ≤ 0
        simp only [sub_mul, Finset.sum_sub_distrib]
        change (∑ i, a i*A i j) + -(∑ i, b i*A i j) + -p (.inr j) = 0 at H
        linarith [hp (.inr j)]
      have ve := valid r col
      have bound i : |r i| * eps i ≤ (b i+a i)*eps i := by
        apply mul_le_mul_of_nonneg_right _ (hr i)
        change |b i-a i| ≤ b i+a i
        exact abs_le.mpr ⟨by dsimp [b,a]; linarith [hp (.inl (.inr i))],
          by dsimp [b,a]; linarith [hp (.inl (.inl i))]⟩
      have vb := ve.trans (Finset.sum_le_sum fun i _ => bound i)
      simp only [Fintype.sum_sum_type, rhs, Sum.elim_inl, Sum.elim_inr, mul_zero, Finset.sum_const_zero, add_zero]
      change 0 ≤ (∑ i, a i*(h i+eps i)) + ∑ i, b i*(-h i+eps i)
      simp only [mul_add, mul_neg, Finset.sum_add_distrib, Finset.sum_neg_distrib]
      simp only [r, sub_mul, add_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib] at vb
      linarith
    obtain ⟨c,hc⟩ := (affine_farkas m rows rhs).mpr ok
    refine ⟨c, ?_, ?_⟩
    · intro j
      have hc' := hc (.inr j)
      simpa [rows,rhs,negUnit,ite_mul] using hc'
    · intro i
      have u := hc (.inl (.inl i))
      have v := hc (.inl (.inr i))
      simp only [rows,rhs,Sum.elim_inl,Sum.elim_inr,neg_mul,Finset.sum_neg_distrib] at u v
      exact abs_le.mpr ⟨by linarith,by linarith⟩

/-- An arbitrary finite roster can name the same key in several contexts or
only some keys in each context. One conductance vector must fit every row. -/
theorem shared_conductance_iff {t : ℕ} (B : Fin n → Fin m → ℝ) (site : Fin t → Fin n)
    (d : Fin t → Fin n → ℝ) (h eps : Fin t → ℝ) (hr : ∀ i, 0 ≤ eps i) :
    (∃ c : Fin m → ℝ, (∀ j, 0 ≤ c j) ∧ ∀ i, |flow B c (d i) (site i)-h i| ≤ eps i) ↔
      ∀ r : Fin t → ℝ, (∀ j, (∑ i, r i*(B (site i) j * gap B (d i) j)) ≤ 0) →
        (∑ i, r i*h i) ≤ ∑ i, |r i| * eps i := by
  simpa only [flow, mul_assoc, mul_comm, mul_left_comm] using
    uncertain_cone_farkas (fun i j => B (site i) j * gap B (d i) j) h eps hr

end
end AtlasWhitebox.DecisionContracts.AttentionReciprocity
