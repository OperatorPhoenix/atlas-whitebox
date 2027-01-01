import AtlasWhitebox.Attention.ProjectedValuePooling

/-! Recovering all labeled head probabilities from a single residual write
with a fixed linear output projection and fixed value vectors. -/

namespace AtlasWhitebox.Attention.AggregateAttentionWrite

open scoped BigOperators

theorem fixed_value_aggregate_iff {h k : ℕ} [NeZero k] {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (V : Fin h → Fin k → E) (O : (Fin h → E) →ₗ[ℝ] F) (hO : Function.Injective O)
    (hV : ∀ i, AffineIndependent ℝ (V i)) (p p' : Fin h → Fin k → ℝ)
    (hs : ∀ i, ∑ j, p i j = 1) (hs' : ∀ i, ∑ j, p' i j = 1) :
    O (fun i => ∑ j, p i j • V i j) = O (fun i => ∑ j, p' i j • V i j) ↔ p = p' := by
  constructor
  · intro he
    have he' := hO he
    funext i j
    have hu := (hV i).affineCombination_eq_iff_eq (hs i) (hs' i)
    apply hu.mp _ j (Finset.mem_univ _)
    rw [Finset.affineCombination_eq_linear_combination _ _ _ (hs i),
      Finset.affineCombination_eq_linear_combination _ _ _ (hs' i)]
    exact congrFun he' i
  · rintro rfl
    rfl

private def aggregate {h k : ℕ} {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (V : Fin h → Fin k → E) (O : (Fin h → E) →ₗ[ℝ] F) : (Fin h → Fin k → ℝ) →ₗ[ℝ] F where
  toFun p := O (fun i => ∑ j, p i j • V i j)
  map_add' p p' := by
    rw [← map_add]
    apply congrArg O
    funext i
    simp [add_smul, Finset.sum_add_distrib]
  map_smul' c p := by
    rw [RingHom.id_apply, ← map_smul]
    apply congrArg O
    funext i
    simp [Finset.smul_sum, smul_smul]

/-- Injectivity even on strictly positive probability vectors is equivalent
to the linear map having trivial kernel on all row-mass-zero directions.
Neither injectivity of the full output projection nor positive definiteness
of an ambient Gram matrix is required for this criterion. -/
theorem positive_probabilities_iff_zero_mass_kernel {h k : ℕ} [NeZero k] {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (V : Fin h → Fin k → E) (O : (Fin h → E) →ₗ[ℝ] F) :
    (∀ p p' : Fin h → Fin k → ℝ, (∀ i j, 0 < p i j) → (∀ i j, 0 < p' i j) →
      (∀ i, ∑ j, p i j = 1) → (∀ i, ∑ j, p' i j = 1) →
      O (fun i => ∑ j, p i j • V i j) = O (fun i => ∑ j, p' i j • V i j) → p = p') ↔
    ∀ δ : Fin h → Fin k → ℝ, (∀ i, ∑ j, δ i j = 0) →
      O (fun i => ∑ j, δ i j • V i j) = 0 → δ = 0 := by
  let T := aggregate V O
  constructor
  · intro hinj δ hsum hδ
    let big := ∑ i, ∑ j, |δ i j|
    have hbig : 0 ≤ big := Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => abs_nonneg _))
    have habs (i j) : |δ i j| ≤ big := by
      apply (Finset.single_le_sum (fun a _ => abs_nonneg (δ i a)) (Finset.mem_univ j)).trans
      exact Finset.single_le_sum (fun a _ => Finset.sum_nonneg (fun b _ => abs_nonneg (δ a b))) (Finset.mem_univ i)
    let a : ℝ := (k : ℝ)⁻¹
    let c := a / (big+1)
    have hk : 0 < k := Nat.pos_of_ne_zero (NeZero.ne k)
    have ha : 0 < a := inv_pos.mpr (by exact_mod_cast hk)
    have hc : 0 < c := div_pos ha (by linarith)
    have hca : c * (big+1) = a := by
      unfold c
      exact div_mul_cancel₀ _ (by linarith)
    let uniform : Fin h → Fin k → ℝ := fun _ _ => a
    have hunif (i) : ∑ j, uniform i j = 1 := by simp [uniform, a, NeZero.ne k]
    have hp (i j) : 0 < (uniform + c • δ) i j := by
      change 0 < a + c * δ i j
      have hl := neg_abs_le (δ i j)
      have hj := habs i j
      nlinarith [mul_le_mul_of_nonneg_left (show -big ≤ δ i j by linarith) hc.le]
    have hs (i) : ∑ j, (uniform + c • δ) i j = 1 := by
      change (∑ j, (uniform i j + c * δ i j)) = 1
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsum i, hunif i, mul_zero, add_zero]
    have ht : T (uniform+c • δ) = T uniform := by
      change T δ = 0 at hδ
      rw [map_add, map_smul, hδ, smul_zero, add_zero]
    have he := hinj (uniform+c • δ) uniform hp (fun _ _ => ha) hs hunif ht
    funext i j
    have hv := congrFun (congrFun he i) j
    change a + c * δ i j = a at hv
    exact (mul_eq_zero.mp (show c * δ i j = 0 by linarith)).resolve_left hc.ne'
  · intro hker p p' _ _ hs hs' he
    apply sub_eq_zero.mp
    apply hker (p-p')
    · intro i
      simp only [Pi.sub_apply, Finset.sum_sub_distrib, hs, hs', sub_self]
    · change T p = T p' at he
      change T (p-p') = 0
      rw [map_sub, he, sub_self]

/-- The zero-mass directions have one free coefficient for each nonreference
key in each head. Triviality of their aggregate kernel is joint linear
independence of the corresponding projected value differences. -/
theorem aggregate_kernel_iff_contrast_independent {h k : ℕ} {E : Type*}
    [AddCommGroup E] [Module ℝ E] (V : Fin h → Fin (k+1) → E) :
    (∀ δ : Fin h → Fin (k+1) → ℝ, (∀ i, ∑ j, δ i j = 0) →
      (∑ i, ∑ j, δ i j • V i j) = 0 → δ = 0) ↔
      LinearIndependent ℝ (fun p : Fin h × Fin k => V p.1 p.2.succ - V p.1 0) := by
  let expand (g : Fin h × Fin k → ℝ) (i : Fin h) : Fin (k+1) → ℝ :=
    Fin.cons (-∑ j, g (i,j)) (fun j => g (i,j))
  have hmass (g) (i) : ∑ j, expand g i j = 0 := by
    rw [Fin.sum_univ_succ]
    simp [expand]
  have hwrite (g) : (∑ i, ∑ j, expand g i j • V i j) =
      ∑ p : Fin h × Fin k, g p • (V p.1 p.2.succ - V p.1 0) := by
    rw [Fintype.sum_prod_type]
    apply Finset.sum_congr rfl
    intro i _
    rw [Fin.sum_univ_succ]
    simp only [expand, Fin.cons_zero, Fin.cons_succ, neg_smul, Finset.sum_smul, smul_sub,
      Finset.sum_sub_distrib]
    abel
  rw [Fintype.linearIndependent_iff]
  constructor
  · intro hker g hg ij
    have he := hker (expand g) (hmass g) ((hwrite g).trans hg)
    exact congrFun (congrFun he ij.1) ij.2.succ
  · intro hind δ hs hz
    let g (p : Fin h × Fin k) := δ p.1 p.2.succ
    have he : expand g = δ := by
      funext i j
      refine Fin.cases ?_ (fun _ => rfl) j
      have hsum := hs i
      rw [Fin.sum_univ_succ] at hsum
      change -(∑ j : Fin k, δ i j.succ) = δ i 0
      linarith
    have hg := hind g (by rw [← hwrite, he, hz])
    rw [← he]
    funext i j
    refine Fin.cases ?_ (fun t => hg (i,t)) j
    simp only [expand, Fin.cons_zero, hg, Finset.sum_const_zero, neg_zero, Pi.zero_apply]

/-- A single finite list of linear observations on the aggregate determines
all strictly positive normalized rows exactly when the measured value
contrasts, taken jointly over heads, are independent. -/
theorem positive_probabilities_iff_contrast_independent {h k : ℕ} {E : Type*}
    [AddCommGroup E] [Module ℝ E] (V : Fin h → Fin (k+1) → E) :
    (∀ p p' : Fin h → Fin (k+1) → ℝ, (∀ i j, 0 < p i j) → (∀ i j, 0 < p' i j) →
      (∀ i, ∑ j, p i j = 1) → (∀ i, ∑ j, p' i j = 1) →
      (∑ i, ∑ j, p i j • V i j) = (∑ i, ∑ j, p' i j • V i j) → p = p') ↔
      LinearIndependent ℝ (fun p : Fin h × Fin k => V p.1 p.2.succ - V p.1 0) := by
  let S : (Fin h → E) →ₗ[ℝ] E := ∑ i, LinearMap.proj i
  have hS (f : Fin h → E) : S f = ∑ i, f i := by
    simp [S, LinearMap.sum_apply, LinearMap.proj_apply]
  have hk := positive_probabilities_iff_zero_mass_kernel V S
  simp only [hS] at hk
  exact hk.trans (aggregate_kernel_iff_contrast_independent V)

/-- Each nonreference key in each head needs one scalar observation for
unrestricted positive-row identification at a single fixed prompt. -/
theorem minimum_observable_coordinates {h k m : ℕ} (V : Fin h → Fin (k+1) → Fin m → ℝ)
    (hdet : ∀ δ : Fin h → Fin (k+1) → ℝ, (∀ i, ∑ j, δ i j = 0) →
      (∑ i, ∑ j, δ i j • V i j) = 0 → δ = 0) : h * k ≤ m := by
  simpa using ((aggregate_kernel_iff_contrast_independent V).mp hdet).fintype_card_le_finrank

end AtlasWhitebox.Attention.AggregateAttentionWrite
