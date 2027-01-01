import EconomicNetworks.Emergence.SeparatingScoreRecovery

/-! # A preset binary decision menu can miss an irreversible merge

For any prescribed finite collection of two-action gains, a full-support, two-state
experiment with three outputs passes every test after the same fixed two-output merge
although its fine channel cannot be reconstructed.
-/

namespace AtlasWhitebox.Emergence.FixedBinaryMenuObstruction

open scoped BigOperators
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open EconomicNetworks.Emergence.BinaryGarblingRecovery
open EconomicNetworks.Emergence.SeparatingScoreRecovery

theorem no_fixed_finite_binary_menu (n : ℕ) (menu : Fin n → Bool → Bool → ℝ) :
    let μ := fun _ : Bool => (1 : ℝ) / 2
    let G := detGarbling (fun y : Fin 3 => decide (y.val = 2))
    ∃ K : Bool → Fin 3 → ℝ, IsStochasticChannel K ∧ (∀ x y, 0 < K x y) ∧
      (∀ k, postGVuln μ (channelComp K G) (menu k) = postGVuln μ K (menu k)) ∧
      ¬ ∃ R : Bool → Fin 3 → ℝ, IsStochasticChannel R ∧ channelComp (channelComp K G) R = K := by
  classical
  let μ := fun _ : Bool => (1 : ℝ) / 2
  let π := fun y : Fin 3 => decide (y.val = 2)
  let G := detGarbling π
  let u := fun (t : ℝ) (k : Fin n) (b : Bool) => t * menu k b true + (1-t) * menu k b false
  let best := fun (t : ℝ) (k : Fin n) => decide (u t k false ≤ u t k true)
  have opt (t : ℝ) (k : Fin n) (b : Bool) : u t k b ≤ u t k (best t k) := by
    by_cases h : u t k false ≤ u t k true
    · cases b <;> simp [best, h]
    · cases b <;> simp [best, h, le_of_not_ge h]
  letI : Infinite (Set.Ioo (0 : ℝ) 1) := Set.Ioo.infinite zero_lt_one
  obtain ⟨p, q, hpq, hmenu⟩ := Finite.exists_ne_map_eq_of_infinite
    (fun t : Set.Ioo (0 : ℝ) 1 => best t.val)
  have p0 := p.property.1
  have p1 := p.property.2
  have q0 := q.property.1
  have q1 := q.property.2
  let v : Fin 3 → ℝ := ![p.val, q.val, 1-(p.val+q.val)/2]
  let m : Fin 3 → ℝ := ![1/4, 1/4, 1/2]
  let K := fun (x : Bool) (y : Fin 3) => 2 * m y * (if x then v y else 1-v y)
  have hm (y : Fin 3) : 0 < m y := by fin_cases y <;> norm_num [m]
  have hv (y : Fin 3) : 0 < v y ∧ v y < 1 := by
    fin_cases y <;> simp [v] <;> constructor <;> linarith
  have hpos (x : Bool) (y : Fin 3) : 0 < K x y := by
    cases x
    · exact mul_pos (mul_pos (by norm_num) (hm y)) (sub_pos.mpr (hv y).2)
    · exact mul_pos (mul_pos (by norm_num) (hm y)) (hv y).1
  have hK : IsStochasticChannel K := by
    intro x
    refine ⟨fun y => (hpos x y).le, ?_⟩
    cases x <;> simp [K, m, v, Fin.sum_univ_three] <;> ring
  have hmass (y : Fin 3) : outputMass μ K y = m y := by
    simp [outputMass, μ, K]
    ring
  have hraw (y : Fin 3) (b : Bool) (k : Fin n) :
      ∑ i, μ i * K i y * menu k b i = m y * u (v y) k b := by
    simp [μ, K, u]
    ring
  refine ⟨K, hK, hpos, ?_, ?_⟩
  · intro k
    apply (postGVuln_garbling_eq_iff_common_action μ K (detGarbling_isStochasticChannel π) _).mpr
    intro z
    cases z with
    | false =>
      refine ⟨best p.val k, fun y hy b => ?_⟩
      rw [hraw, hraw]
      apply mul_le_mul_of_nonneg_left _ (hm y).le
      fin_cases y
      · exact opt p.val k b
      · rw [show best p.val k = best q.val k from congrFun hmenu k]
        exact opt q.val k b
      · simp [detGarbling, π] at hy
    | true =>
      refine ⟨best (v 2) k, fun y hy b => ?_⟩
      rw [hraw, hraw]
      apply mul_le_mul_of_nonneg_left _ (hm y).le
      fin_cases y <;> first | exact opt _ _ _ | simp [detGarbling, π] at hy
  · intro hr
    have hp := (reverse_iff_common_posteriors μ (fun _ => by norm_num [μ]) hK
      (detGarbling_isStochasticChannel π)).mp hr false 0 1 (by norm_num [detGarbling, π])
      (by norm_num [detGarbling, π]) (by rw [hmass]; exact hm _) (by rw [hmass]; exact hm _) true
    rw [hmass, hmass] at hp
    apply hpq
    apply Subtype.ext
    norm_num [μ, K, m, v] at hp
    linarith

end AtlasWhitebox.Emergence.FixedBinaryMenuObstruction
