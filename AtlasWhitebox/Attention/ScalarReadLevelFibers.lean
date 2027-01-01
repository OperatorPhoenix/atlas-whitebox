import SequenceOptim.Attention.SoftmaxQueryRank

/-! # Sharp cardinality and prescribed fibers of native scalar attention readouts

Distinct one-dimensional key rates form the existing exponential Chebyshev system.
Arbitrary fixed address biases amount to an invertible column rescaling.
-/

namespace AtlasWhitebox.Attention.ScalarReadLevelFibers

open scoped BigOperators
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention
open SequenceOptim.Attention.SoftmaxQueryRank

/-- A level seen at n distinct queries of an n-address head is the value at every
address. A nonconstant read therefore has at most n−1 distinct queries at a level. -/
theorem level_at_n_queries_forces_constant {n : ℕ} [NeZero n] (s v b : Fin n → ℝ)
    (hs : Function.Injective s) (q : Fin n → ℝ) (hq : Function.Injective q) (a : ℝ) :
    let A := rowSoftmax (fun (t : ℝ) j => b j+t*s j)
    (∀ i, (∑ j, A (q i) j * v j) = a) → ∀ j, v j = a := by
  classical
  intro A h
  let c := fun j => Real.exp (b j)*(v j-a)
  have raw (i : Fin n) : ∑ j, c j * Real.exp (s j*q i) = 0 := by
    let L := fun (t : ℝ) (j : Fin n) => b j+t*s j
    let z := ∑ j, Real.exp (L (q i) j)
    have pos : 0 < z := rowSoftmax_denom_pos L (q i)
    have ha : ∑ j, A (q i) j * (v j-a) = 0 := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h i,
        show ∑ j, A (q i) j = 1 from rowSoftmax_sum_one L _, one_mul, sub_self]
    calc
      _ = ∑ j, z * (A (q i) j * (v j-a)) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        change Real.exp (b j)*(v j-a)*Real.exp (s j*q i) =
          z*(Real.exp (b j+q i*s j)/z*(v j-a))
        rw [Real.exp_add, mul_comm (s j) (q i)]
        field_simp
      _ = z * (∑ j, A (q i) j * (v j-a)) := (Finset.mul_sum ..).symm
      _ = 0 := by rw [ha, mul_zero]
  let points := Finset.univ.image q
  have card : points.card = n := by simp [points, Finset.card_image_of_injective _ hq]
  let ordered := points.orderEmbOfFin card
  have roots (i : Fin n) : ∑ j, c j * Real.exp (s j*ordered i) = 0 := by
    obtain ⟨t, _, ht⟩ := Finset.mem_image.mp (points.orderEmbOfFin_mem card i)
    change (∑ j, c j * Real.exp (s j*points.orderEmbOfFin card i)) = 0
    rw [← ht]
    exact raw t
  have zero := exponential_coefficients_zero ordered s c ordered.strictMono hs roots
  intro j
  exact sub_eq_zero.mp ((mul_eq_zero.mp (zero j)).resolve_left (Real.exp_pos _).ne')

/-- Prescribe n query locations in a head with n+1 distinct key rates and arbitrary
fixed bias. A nonzero value assignment has exactly the prescribed zero set. -/
theorem every_maximal_fiber_realized (n : ℕ) (s b : Fin (n+1) → ℝ) (hs : Function.Injective s)
    (q : Fin n → ℝ) (hq : Function.Injective q) :
    let A := rowSoftmax (fun (t : ℝ) j => b j+t*s j)
    ∃ v : Fin (n+1) → ℝ, v ≠ 0 ∧ ∀ t : ℝ, (∑ j, A t j * v j) = 0 ↔ ∃ i, q i = t := by
  classical
  intro A
  obtain ⟨r, hr⟩ := (Set.finite_range q).exists_notMem
  let samples := Fin.cons (α := fun _ : Fin (n+1) => ℝ) r q
  have hinj : Function.Injective samples := Fin.cons_injective_iff.mpr ⟨hr, hq⟩
  let T : (Fin (n+1) → ℝ) →ₗ[ℝ] (Fin (n+1) → ℝ) :=
    Matrix.mulVecLin (Matrix.of fun i j => A (samples i) j)
  have eval (w : Fin (n+1) → ℝ) (i : Fin (n+1)) :
      T w i = ∑ j, A (samples i) j * w j := rfl
  have ti : Function.Injective T := by
    apply LinearMap.ker_eq_bot.mp
    apply LinearMap.ker_eq_bot'.mpr
    intro w hw
    have zero := level_at_n_queries_forces_constant s w b hs samples hinj 0
      (fun i => (eval w i).symm.trans (congrFun hw i))
    exact funext zero
  let target := Fin.cons (α := fun _ : Fin (n+1) => ℝ) (1 : ℝ) (fun _ : Fin n => 0)
  obtain ⟨v, hv⟩ := (LinearMap.injective_iff_surjective.mp ti) target
  have nonzero : v ≠ 0 := by
    intro he
    have hh := congrFun hv 0
    simp [he, target] at hh
  have hits (i : Fin n) : ∑ j, A (q i) j * v j = 0 := by
    have h := (eval v i.succ).symm.trans (congrFun hv i.succ)
    simpa [samples, target] using h
  refine ⟨v, nonzero, fun t => ⟨fun ht => ?_, ?_⟩⟩
  · by_contra hn
    have i' : Function.Injective (Fin.cons (α := fun _ : Fin (n+1) => ℝ) t q) := Fin.cons_injective_iff.mpr ⟨hn, hq⟩
    have allzero (i : Fin (n+1)) : ∑ j, A (Fin.cons (α := fun _ : Fin (n+1) => ℝ) t q i) j * v j = 0 := by
      refine Fin.cases ?_ (fun k => ?_) i
      · exact ht
      · exact hits k
    exact nonzero (funext (level_at_n_queries_forces_constant s v b hs _ i' 0 allzero))
  · rintro ⟨i, rfl⟩
    exact hits i

/-- The extremal fiber is realizable by an affine functional of the *fixed* output
vectors if the value family is affinely independent. -/
theorem compiled_affine_read_has_prescribed_fiber {E : Type*} [AddCommGroup E] [Module ℝ E]
    (n : ℕ) (s b : Fin (n+1) → ℝ) (hs : Function.Injective s) (V : Fin (n+1) → E)
    (hV : AffineIndependent ℝ V) (q : Fin n → ℝ) (hq : Function.Injective q) :
    let A := rowSoftmax (fun (t : ℝ) j => b j+t*s j)
    ∃ L : ℝ × E →ₗ[ℝ] ℝ, ∀ t : ℝ, L (1, ∑ j, A t j • V j) = 0 ↔ ∃ i, q i = t := by
  classical
  intro A
  obtain ⟨v, _, roots⟩ := every_maximal_fiber_realized n s b hs q hq
  let T : (Fin (n+1) → ℝ) →ₗ[ℝ] (ℝ × E) :=
    { toFun := fun w => (∑ j, w j, ∑ j, w j • V j)
      map_add' := by intro w w'; simp [add_smul, Finset.sum_add_distrib]
      map_smul' := by intro c w; simp [Finset.mul_sum, Finset.smul_sum, mul_smul] }
  have zero : LinearMap.ker T = ⊥ := by
    apply LinearMap.ker_eq_bot'.mpr
    intro w hw
    have hm : ∑ j, w j = 0 := congrArg Prod.fst hw
    have hv : ∑ j, w j • V j = 0 := congrArg Prod.snd hw
    apply funext
    apply (affineIndependent_iff_of_fintype ℝ V).mp hV w hm
    rwa [Finset.weightedVSub_eq_linear_combination _ hm]
  obtain ⟨inv, recon⟩ := T.exists_leftInverse_of_injective zero
  let value : (Fin (n+1) → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun w => ∑ j, w j * v j
      map_add' := by intro w w'; simp [add_mul, Finset.sum_add_distrib]
      map_smul' := by intro c w; simp [Finset.mul_sum, mul_assoc] }
  refine ⟨value.comp inv, fun t => ?_⟩
  have row : T (A t) = (1, ∑ j, A t j • V j) := by
    apply Prod.ext
    · change (∑ j, A t j) = 1
      exact rowSoftmax_sum_one (fun (u : ℝ) j => b j+u*s j) t
    · rfl
  have hrec := LinearMap.congr_fun recon (A t)
  change inv (T (A t)) = A t at hrec
  rw [← row, LinearMap.comp_apply, hrec]
  exact roots t

end AtlasWhitebox.Attention.ScalarReadLevelFibers
