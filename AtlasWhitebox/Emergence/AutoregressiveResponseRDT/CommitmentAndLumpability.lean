import Mathlib
import AtlasWhitebox.RDT.CertifiedCoverNerve
import AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
import AtlasWhitebox.Crystallization.MibAlgebra
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.PrefixTreePullback
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.TrajectoryTVCoupling

/-!
# Autoregressive Response-Pattern RDT — Commitment-Fork Safety, Tropical Log-Odds & Lumpability

Section 3 of `AutoregressiveResponseRDT`: deterministic trajectory commitment-fork safety radius,
bottleneck fork radius, exact tropical log-odds sandwich for coarse response patterns, probabilistic
dynamical lumpability factorization and TV loss floor, and the `DynamicRDTQuotientEquivalence` /
`MibAlgebra` bridges.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open AtlasWhitebox.RDT.DecisionTopologyNerve
open AtlasWhitebox.RDT.CertifiedCoverNerve
open AtlasWhitebox.RDT.CompositionalRDTAlgebra
open AtlasWhitebox.RDT.DynamicRDTQuotientEquivalence
open AtlasWhitebox.Crystallization.CausalAbstractionCrystallization
open AtlasWhitebox.Crystallization.MibAlgebra

section CommitmentAndLumpability

/-- **Deterministic Trajectory Commitment-Fork Safety Radius:**
If every step `t < T` obeys `L_M t * L_Φ t * r < M t (arState step D t x₀)`, then every input in
`closedBall x₀ r` generates the exact same full `T`-step trajectory. -/
theorem trajectory_commitment_safety_radius {X V : Type*} [NormedAddCommGroup X]
    (step : X → V → X) (D : ℕ → X → V) (T : ℕ) (x₀ : X)
    (M : Fin T → X → ℝ) (L_M L_Φ : Fin T → ℝ)
    (hLM : ∀ t : Fin T, 0 ≤ L_M t) (hLΦ : ∀ t : Fin T, 0 ≤ L_Φ t)
    (hD : ∀ (t : Fin T) (s : X), 0 < M t s → D t.val s = arRollout step D T x₀ t)
    (hLipM : ∀ (t : Fin T) (s₁ s₂ : X), |M t s₁ - M t s₂| ≤ L_M t * ‖s₁ - s₂‖)
    (hLipΦ : ∀ (t : Fin T) (x : X),
      ‖prefixMap step t.val (fun i => arRollout step D T x₀ ⟨i.val, lt_trans i.isLt t.isLt⟩) x -
       prefixMap step t.val (fun i => arRollout step D T x₀ ⟨i.val, lt_trans i.isLt t.isLt⟩) x₀‖ ≤
        L_Φ t * ‖x - x₀‖)
    {r : ℝ}
    (hr : ∀ t : Fin T, L_M t * L_Φ t * r < M t (arState step D t.val x₀)) :
    Metric.closedBall x₀ r ⊆ DecisionCell (arRollout step D T) (arRollout step D T x₀) := by
  intro x hx
  rw [decisionCell_arRollout_eq_trajectoryCell]
  simp only [TrajectoryCell, DecisionCell, pullbackDecision, Function.comp_apply,
    Set.mem_iInter, Set.mem_setOf_eq]
  intro t
  let Φt := prefixMap step t.val (fun i => arRollout step D T x₀ ⟨i.val, lt_trans i.isLt t.isLt⟩)
  have hst0 : arState step D t.val x₀ = Φt x₀ :=
    arState_eq_prefixMap_of_agree step D x₀ t.val _ (fun _ => rfl)
  rw [Metric.mem_closedBall, dist_eq_norm] at hx
  have hdev : |M t (Φt x) - M t (Φt x₀)| ≤ L_M t * L_Φ t * r :=
    (hLipM t (Φt x) (Φt x₀)).trans <|
      (mul_le_mul_of_nonneg_left ((hLipΦ t x).trans (mul_le_mul_of_nonneg_left hx (hLΦ t)))
        (hLM t)).trans_eq (by ring)
  have hlo := (abs_le.mp hdev).1
  have hrt := hr t; rw [hst0] at hrt
  exact hD t (Φt x) (by linarith)

/-- **Bottleneck Commitment-Fork Radius:**
Every radius strictly below `min_{t < T} M_t(s_t) / (L_{M,t} · L_{Φ,t})` preserves the entire
`T`-step trajectory. -/
theorem trajectory_bottleneck_fork_radius {X V : Type*} [NormedAddCommGroup X]
    (step : X → V → X) (D : ℕ → X → V) {T : ℕ} (hT : 0 < T) (x₀ : X)
    (M : Fin T → X → ℝ) (L_M L_Φ : Fin T → ℝ)
    (hLM : ∀ t : Fin T, 0 ≤ L_M t) (hLΦ : ∀ t : Fin T, 0 ≤ L_Φ t)
    (hprod_pos : ∀ t : Fin T, 0 < L_M t * L_Φ t)
    (hD : ∀ (t : Fin T) (s : X), 0 < M t s → D t.val s = arRollout step D T x₀ t)
    (hLipM : ∀ (t : Fin T) (s₁ s₂ : X), |M t s₁ - M t s₂| ≤ L_M t * ‖s₁ - s₂‖)
    (hLipΦ : ∀ (t : Fin T) (x : X),
      ‖prefixMap step t.val (fun i => arRollout step D T x₀ ⟨i.val, lt_trans i.isLt t.isLt⟩) x -
       prefixMap step t.val (fun i => arRollout step D T x₀ ⟨i.val, lt_trans i.isLt t.isLt⟩) x₀‖ ≤
        L_Φ t * ‖x - x₀‖)
    {r : ℝ}
    (hr : r < (Finset.univ : Finset (Fin T)).inf' ⟨⟨0, hT⟩, Finset.mem_univ _⟩
      (fun t => M t (arState step D t.val x₀) / (L_M t * L_Φ t))) :
    Metric.closedBall x₀ r ⊆ DecisionCell (arRollout step D T) (arRollout step D T x₀) :=
  trajectory_commitment_safety_radius step D T x₀ M L_M L_Φ hLM hLΦ hD hLipM hLipΦ fun t => by
    have hmul := (lt_div_iff₀ (hprod_pos t)).mp (lt_of_lt_of_le hr (Finset.inf'_le _ (Finset.mem_univ t)))
    linarith

/-- **Exact Tropical Log-Odds Sandwich for Coarse Response Patterns:**
`max_{y ∈ B} log w(y) ≤ log (∑_{y ∈ B} w(y)) ≤ max_{y ∈ B} log w(y) + log |B|`. -/
theorem coarse_pattern_tropical_log_sandwich {α : Type*} (B : Finset α) (hB : B.Nonempty)
    (w : α → ℝ) (hw : ∀ a ∈ B, 0 < w a) :
    B.sup' hB (fun a => Real.log (w a)) ≤ Real.log (∑ a ∈ B, w a) ∧
    Real.log (∑ a ∈ B, w a) ≤ B.sup' hB (fun a => Real.log (w a)) + Real.log (B.card : ℝ) := by
  let m : ℝ := B.sup' hB (fun a => Real.log (w a))
  obtain ⟨aStar, haStar, hmax_eq⟩ := Finset.exists_mem_eq_sup' hB (fun a => Real.log (w a))
  have hsum_pos := Finset.sum_pos hw hB
  refine ⟨?_, ?_⟩
  · have hlog := Real.log_le_log (hw aStar haStar)
      (Finset.single_le_sum (fun a ha => (hw a ha).le) haStar)
    linarith
  · have hsum_le : ∑ a ∈ B, w a ≤ (B.card : ℝ) * Real.exp m :=
      (Finset.sum_le_sum fun a ha => (Real.exp_log (hw a ha)).symm.trans_le
        (Real.exp_le_exp.mpr (Finset.le_sup' (fun b => Real.log (w b)) ha))).trans_eq
        (by rw [Finset.sum_const, nsmul_eq_mul])
    have hcard_pos : (0 : ℝ) < (B.card : ℝ) := by exact_mod_cast hB.card_pos
    have hlog := Real.log_le_log hsum_pos hsum_le
    rw [Real.log_mul hcard_pos.ne' (Real.exp_pos m).ne', Real.log_exp] at hlog
    linarith

/-- Probabilistic **Dynamical Lumpability** predicate: continuation distributions are constant on
every fiber of `π : S → Q`. -/
def IsProbLumpable {S Q V : Type*} (π : S → Q) (K : S → V → ℝ) : Prop :=
  ∀ s₁ s₂ : S, π s₁ = π s₂ → ∀ v : V, K s₁ v = K s₂ v

/-- **Exact Probabilistic Lumpability Factorization:** `IsProbLumpable π K ↔ ∃ Kbar, K = Kbar ∘ π`. -/
theorem lumpable_iff_continuation_factors {S Q V : Type*} (π : S → Q) (K : S → V → ℝ) :
    IsProbLumpable π K ↔ ∃ Kbar : Q → V → ℝ, ∀ (s : S) (v : V), K s v = Kbar (π s) v := by
  refine ⟨fun hlump => ?_, fun ⟨Kbar, hfac⟩ s₁ s₂ hfib v => by rw [hfac, hfac, hfib]⟩
  classical
  refine ⟨fun q v => if h : ∃ s : S, π s = q then K (Classical.choose h) v else 0, fun s v => ?_⟩
  have hex : ∃ s' : S, π s' = π s := ⟨s, rfl⟩
  simp only [hex, ↓reduceDIte]
  exact hlump s (Classical.choose hex) (Classical.choose_spec hex).symm v

/-- **Irreversible TV Loss Floor Under Non-Lumpable Pattern Quotient:**
Every quotient-level predictor `Kbar` suffers worst-case TV error `≥ (1/2) TV(K s₁, K s₂)` on any
fiber pair `π s₁ = π s₂`. -/
theorem non_lumpable_forces_positive_tv_loss {S Q V : Type*} [Fintype V]
    (π : S → Q) (K : S → V → ℝ) (Kbar : Q → V → ℝ)
    {s₁ s₂ : S} (hfib : π s₁ = π s₂) :
    (1 / 2 : ℝ) * tvDist (K s₁) (K s₂) ≤
      max (tvDist (K s₁) (Kbar (π s₁))) (tvDist (K s₂) (Kbar (π s₂))) := by
  have htri := tvDist_triangle (K s₁) (Kbar (π s₁)) (K s₂)
  rw [hfib] at htri ⊢
  rw [tvDist_symm (Kbar (π s₂)) (K s₂)] at htri
  linarith [le_max_left (tvDist (K s₁) (Kbar (π s₂))) (tvDist (K s₂) (Kbar (π s₂))),
    le_max_right (tvDist (K s₁) (Kbar (π s₂))) (tvDist (K s₂) (Kbar (π s₂)))]

section DynamicRDTBridge

universe uSem uS uQ

/-- **Dynamical Lumpability Bridge to `DynamicRDTQuotientEquivalence` & `MibAlgebra`.** -/
theorem lumpable_pattern_quotient_sameDynamicRDT_and_zero_cmd
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    (Q : D.Color → Type uQ)
    (π : (c : D.Color) → X.State c → Q c)
    (hsurj : ∀ c, Function.Surjective (π c))
    (hlump : IsSoundFutureCongruence X (fun c x y => π c x = π c y)) :
    (∃ (Y : DeterministicSystem.{uSem, uQ, uSem} D G O),
      Y.State = Q ∧
      SameDynamicRDT X Y ∧
      (∀ c : D.Color, Set.range (completeSignature X c) = Set.range (completeSignature Y c)) ∧
      (∃ h : (c : D.Color) → Q c → CrystalState X c,
        ∀ c x, h c (π c x) = crystalQuotient X c x)) ∧
    (∀ {n : ℕ} (grid : Fin (n + 1) → ℝ),
      cpr grid (fun _ => (1 : ℝ)) = gridWidth grid ∧
      cmd grid (fun _ => (1 : ℝ)) = 0) :=
  ⟨benign_compression_preserves_crystal_and_rdt X Q π hsurj hlump,
    fun grid => benign_compression_optimal_cpr_cmd grid⟩

/-- **Converse: Non-Lumpable Pattern Fiber Collisions Block Faithful Macro Dynamics & Decoders.** -/
theorem non_lumpable_pattern_quotient_blocks_faithful_dynamics
    {D : OutcomeDoctrine.{uSem}} {G : GeneratorRoster D} {O : ObservationDoctrine.{uSem, uSem} D}
    (X : DeterministicSystem.{uSem, uS, uSem} D G O)
    {Q : D.Color → Type uQ}
    (π : (c : D.Color) → X.State c → Q c)
    {c : D.Color} {x₁ x₂ : X.State c}
    (hfib : π c x₁ = π c x₂) (hnotfe : ¬ FutureEquivalent X c x₁ x₂) :
    (¬ ∃ h : (c' : D.Color) → Q c' → CrystalState X c',
      ∀ c' x, h c' (π c' x) = crystalQuotient X c' x) ∧
    (¬ ∃ (Y : DeterministicSystem.{uSem, uQ, uSem} D G O) (hS : Y.State = Q),
      ∃ τ : CausalAbstraction X Y, ∀ c' x, hS ▸ τ.align c' x = π c' x) :=
  ⟨destructive_collapse_blocks_all_decoders X π hfib hnotfe,
    destructive_collapse_blocks_causal_dynamics X π hfib hnotfe⟩

end DynamicRDTBridge

end CommitmentAndLumpability

end AtlasWhitebox.Emergence.AutoregressiveResponseRDT
