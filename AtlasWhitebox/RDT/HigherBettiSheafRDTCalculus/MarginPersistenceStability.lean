import AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus.HollowSimplexObstruction
import SequenceOptim.Training.TrainingRDTBifurcationBarriers
import AtlasWhitebox.RDT.CertifiedCoverNerve

/-!
# White-Box Margin Persistence Stability for Combinatorial Nerve Invariants

Sub-module 3 of `AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus`.
Wires `decisionRestrictedCover` into `TrainingRDTBifurcationBarriers`, proving persistence of
combinatorial simplicial nerve invariants (`nerveSimplices`, `nerveFVec`, `nerveEulerChar`,
`IsHollowSimplexNerve`, `IsHollowCycleNerve`) across the Lipschitz margin ball
`dist θ θ₀ < η₀ / (2 L_θ)`, compact-basin stability, the contrapositive parameter-edit floor, and
a `k = 2` (`χ = 2`) shell-nerve witness. Note: all preserved invariants are combinatorial nerve
face counts, Euler characteristics, and nerve predicates (no homology groups are defined here).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus

open scoped BigOperators
open Finset Metric
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open AtlasWhitebox.RDT.HigherHomologyRDTBettiWall
open SequenceOptim.Training.TrainingRDTBifurcationBarriers
open AtlasWhitebox.RDT.CertifiedCoverNerve

noncomputable section

section WhiteBoxMarginPersistenceStability

/-- Cover restricted to the strict winner cell of class `c` on domain `K` at parameter `θ`:
`i ↦ K ∩ strictWinnerSet f θ c ∩ U i`. -/
def decisionRestrictedCover {Θ X ι : Type*} {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ : Θ) (K : Set X) (c : Fin C) (U : ι → Set X) : ι → Set X :=
  fun i => K ∩ strictWinnerSet f θ c ∩ U i

/-- Exact bridge between `HigherHomologyRDTBettiWall.CechSimplex` on `decisionRestrictedCover` and
`TrainingRDTBifurcationBarriers.CechDecisionSimplex` for every nonempty simplex `S`. -/
theorem cechSimplex_decisionRestrictedCover_iff {Θ X ι : Type*} {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ : Θ) (K : Set X) (c : Fin C) (U : ι → Set X)
    {S : Finset ι} (hS : S.Nonempty) :
    CechSimplex (decisionRestrictedCover f θ K c U) S ↔ CechDecisionSimplex f θ K U c S := by
  unfold CechSimplex CechDecisionSimplex decisionRestrictedCover
  constructor
  · rintro ⟨x, hx⟩
    simp only [Set.mem_iInter, Set.mem_inter_iff] at hx
    obtain ⟨i₀, hi₀⟩ := hS
    exact ⟨x, (hx i₀ hi₀).1, Set.mem_iInter₂.mpr fun i hi => (hx i hi).2⟩
  · rintro ⟨x, hxKc, hxU⟩
    exact ⟨x, Set.mem_iInter₂.mpr fun i hi => ⟨hxKc, Set.mem_iInter₂.mp hxU i hi⟩⟩

/-- **General nerve-equivalence persistence transfer (`nerve_invariants_eq_of_simplex_iff`):**
whenever two covers `U₁, U₂ : ι → Set X` realize the same nonempty simplices, their combinatorial
simplicial nerve invariants (`nerveSimplices`, `nerveFVec`, `nerveEulerChar`) are identical. -/
theorem nerve_invariants_eq_of_simplex_iff {X ι : Type*} [Fintype ι] [DecidableEq ι]
    (U₁ U₂ : ι → Set X)
    (hiff : ∀ S : Finset ι, S.Nonempty → (CechSimplex U₁ S ↔ CechSimplex U₂ S)) :
    (∀ k : ℕ, nerveSimplices U₁ k = nerveSimplices U₂ k) ∧
    (∀ k : ℕ, nerveFVec U₁ k = nerveFVec U₂ k) ∧
    nerveEulerChar U₁ = nerveEulerChar U₂ := by
  classical
  have hsimps : ∀ k : ℕ, nerveSimplices U₁ k = nerveSimplices U₂ k := fun k => by
    unfold nerveSimplices; ext S
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun ⟨hc, h1⟩ => ⟨hc, (hiff S (Finset.card_pos.mp (by omega))).mp h1⟩,
      fun ⟨hc, h2⟩ => ⟨hc, (hiff S (Finset.card_pos.mp (by omega))).mpr h2⟩⟩
  have hfvec : ∀ k : ℕ, nerveFVec U₁ k = nerveFVec U₂ k := fun k => by unfold nerveFVec; rw [hsimps k]
  exact ⟨hsimps, hfvec, Finset.sum_congr rfl fun k _ => by rw [hfvec k]⟩

private theorem decisionRestrictedCover_eq_of_cell_eq {Θ X α : Type*} {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {θ θ₀ : Θ} {K : Set X} {c : Fin C}
    (hcell : K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c) (U : α → Set X) :
    decisionRestrictedCover f θ K c U = decisionRestrictedCover f θ₀ K c U :=
  funext fun _ => by unfold decisionRestrictedCover; rw [hcell]

/-- **White-box Lipschitz margin persistence stability
(`whitebox_lipschitz_margin_persistence_stability`):**
Wired to `TrainingRDTBifurcationBarriers.lipschitz_parameter_basin_nerve_constancy` and
`ZaslavskyTopologicalCapacityWall.nerveEulerChar`:
for an `L_θ`-Lipschitz score family `f : Θ → X → Fin C → ℝ` (`0 < L_θ`) with uniform positive
margin `HasUniformMarginOn f θ₀ K η₀` (`0 < η₀`), every perturbed parameter `θ` inside the ball
`dist θ θ₀ < η₀ / (2 * L_θ)` preserves identically:
1. Every strict decision cell `K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c`,
2. Every `CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ`,
3. Every `f`-vector entry `nerveFVec (decisionRestrictedCover f θ K c U) k`,
4. The simplicial Euler characteristic `nerveEulerChar (decisionRestrictedCover f θ K c U)`,
5. Arbitrary-`m` hollow-simplex `IsHollowSimplexNerve` status (`∂Δ^{m+1}`), and
6. Arbitrary-`n` hollow-cycle `IsHollowCycleNerve` status (`C_n`). -/
theorem whitebox_lipschitz_margin_persistence_stability {Θ X ι : Type*}
    [PseudoMetricSpace Θ] [Fintype ι] [DecidableEq ι] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ) (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ : Θ, ∀ x ∈ K, ∀ c : Fin C, |f θ x c - f θ₀ x c| ≤ L_θ * dist θ θ₀)
    (θ : Θ) (hθ : dist θ θ₀ < η₀ / (2 * L_θ)) :
    (∀ c : Fin C, K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c) ∧
    (∀ (U : ι → Set X) (c : Fin C) (σ : Finset ι),
      CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ) ∧
    (∀ (U : ι → Set X) (c : Fin C) (k : ℕ),
      nerveFVec (decisionRestrictedCover f θ K c U) k =
        nerveFVec (decisionRestrictedCover f θ₀ K c U) k) ∧
    (∀ (U : ι → Set X) (c : Fin C),
      nerveEulerChar (decisionRestrictedCover f θ K c U) =
        nerveEulerChar (decisionRestrictedCover f θ₀ K c U)) ∧
    (∀ (m : ℕ) (U : Fin (m + 2) → Set X) (c : Fin C),
      IsHollowSimplexNerve (decisionRestrictedCover f θ K c U) ↔
        IsHollowSimplexNerve (decisionRestrictedCover f θ₀ K c U)) ∧
    (∀ (n : ℕ) (hn : 0 < n) (U : Fin n → Set X) (c : Fin C),
      IsHollowCycleNerve hn (decisionRestrictedCover f θ K c U) ↔
        IsHollowCycleNerve hn (decisionRestrictedCover f θ₀ K c U)) := by
  have hconst := lipschitz_parameter_basin_nerve_constancy (I := ι) f θ₀ hη hL hm hLip θ
    (Metric.mem_ball.mpr hθ)
  exact ⟨hconst.1, hconst.2,
    fun U c k => by rw [decisionRestrictedCover_eq_of_cell_eq f (hconst.1 c) U],
    fun U c => by rw [decisionRestrictedCover_eq_of_cell_eq f (hconst.1 c) U],
    fun _ U c => by rw [decisionRestrictedCover_eq_of_cell_eq f (hconst.1 c) U],
    fun _ _ U c => by rw [decisionRestrictedCover_eq_of_cell_eq f (hconst.1 c) U]⟩

/-- **Compact-domain tube-lemma persistence stability (`whitebox_compact_basin_persistence_stability`):**
wired to `TrainingRDTBifurcationBarriers.local_nerve_constancy_on_positive_margin_basin`
for any jointly continuous score family `f` on any compact domain `K` (no global Lipschitz constant
required). -/
theorem whitebox_compact_basin_persistence_stability {Θ X ι : Type*}
    [PseudoMetricSpace Θ] [TopologicalSpace X] [Fintype ι] [DecidableEq ι] {C : ℕ}
    (f : Θ → X → Fin C → ℝ)
    (hf : ∀ c : Fin C, Continuous (fun p : Θ × X => f p.1 p.2 c))
    {K : Set X} (hK : IsCompact K) (θ₀ : Θ) {η₀ : ℝ}
    (hη : 0 < η₀) (hm : HasUniformMarginOn f θ₀ K η₀) :
    ∃ ρ : ℝ, 0 < ρ ∧
      ∀ θ ∈ Metric.ball θ₀ ρ,
        (∀ (U : ι → Set X) (c : Fin C) (k : ℕ),
          nerveFVec (decisionRestrictedCover f θ K c U) k =
            nerveFVec (decisionRestrictedCover f θ₀ K c U) k) ∧
        (∀ (U : ι → Set X) (c : Fin C),
          nerveEulerChar (decisionRestrictedCover f θ K c U) =
            nerveEulerChar (decisionRestrictedCover f θ₀ K c U)) ∧
        (∀ (m : ℕ) (U : Fin (m + 2) → Set X) (c : Fin C),
          IsHollowSimplexNerve (decisionRestrictedCover f θ K c U) ↔
            IsHollowSimplexNerve (decisionRestrictedCover f θ₀ K c U)) := by
  obtain ⟨ρ, hρ, hloc⟩ :=
    local_nerve_constancy_on_positive_margin_basin (I := ι) f hf hK θ₀ hη hm
  refine ⟨ρ, hρ, fun θ hθ => ?_⟩
  have hcell := (hloc θ hθ).1
  exact ⟨fun U c k => by rw [decisionRestrictedCover_eq_of_cell_eq f (hcell c) U],
    fun U c => by rw [decisionRestrictedCover_eq_of_cell_eq f (hcell c) U],
    fun _ U c => by rw [decisionRestrictedCover_eq_of_cell_eq f (hcell c) U]⟩

/-- **Quantitative persistence-change lower bound (`persistence_stability_contrapositive_margin_collapse`):**
any parameter edit `θ₀ → θ` that alters any `f`-vector entry, changes `nerveEulerChar`, or breaks /
creates a hollow `∂Δ^{m+1}` simplex-nerve obstruction on `K` must move by at least `η₀ / (2 L_θ)`. -/
theorem persistence_stability_contrapositive_margin_collapse {Θ X ι : Type*}
    [PseudoMetricSpace Θ] [Fintype ι] [DecidableEq ι] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ θ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ) (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ' : Θ, ∀ x ∈ K, ∀ c : Fin C, |f θ' x c - f θ₀ x c| ≤ L_θ * dist θ' θ₀)
    (hchange :
      (∃ (U : ι → Set X) (c : Fin C) (k : ℕ),
        nerveFVec (decisionRestrictedCover f θ K c U) k ≠
          nerveFVec (decisionRestrictedCover f θ₀ K c U) k) ∨
      (∃ (U : ι → Set X) (c : Fin C),
        nerveEulerChar (decisionRestrictedCover f θ K c U) ≠
          nerveEulerChar (decisionRestrictedCover f θ₀ K c U)) ∨
      (∃ (m : ℕ) (U : Fin (m + 2) → Set X) (c : Fin C),
        ¬ (IsHollowSimplexNerve (decisionRestrictedCover f θ K c U) ↔
            IsHollowSimplexNerve (decisionRestrictedCover f θ₀ K c U)))) :
    η₀ / (2 * L_θ) ≤ dist θ θ₀ := by
  by_contra hlt; push Not at hlt
  have hstab := whitebox_lipschitz_margin_persistence_stability (ι := ι) f θ₀ hη hL hm hLip θ hlt
  rcases hchange with ⟨U, c, k, hne⟩ | ⟨U, c, hne⟩ | ⟨m, U, c, hne⟩
  · exact hne (hstab.2.2.1 U c k)
  · exact hne (hstab.2.2.2.1 U c)
  · exact hne (hstab.2.2.2.2.1 m U c)

private theorem hollowSphereChart2_shell_nerve :
    IsHollowSimplexNerve (fun i => {x : Fin 3 → ℝ | 1 ≤ ‖x‖ ∧ ‖x‖ ≤ 4} ∩ hollowSphereChart 2 i) := by
  let K : Set (Fin 3 → ℝ) := {x : Fin 3 → ℝ | 1 ≤ ‖x‖ ∧ ‖x‖ ≤ 4}
  constructor
  · intro S _ hne_univ
    have ⟨i₀, hi₀⟩ : ∃ i₀ : Fin 4, i₀ ∉ S := by_contra fun hall => by
      push Not at hall; exact hne_univ (Finset.eq_univ_iff_forall.mpr hall)
    by_cases hlt0 : i₀.val < 3
    · let j₀ : Fin 3 := ⟨i₀.val, hlt0⟩
      let x : Fin 3 → ℝ := fun j => if j = j₀ then -4 else 1
      have hxK : x ∈ K := by
        have hnorm : ‖x‖ = 4 := by
          rw [Pi.norm_def]
          have hle : (Finset.univ.sup fun j : Fin 3 => ‖x j‖₊) = (4 : NNReal) :=
            le_antisymm (Finset.sup_le fun j _ => by by_cases hj : j = j₀ <;> simp [x, hj])
              (by simpa [x] using Finset.le_sup (f := fun j : Fin 3 => ‖x j‖₊) (Finset.mem_univ j₀))
          rw [hle]; norm_cast
        exact ⟨by rw [hnorm]; norm_num, by rw [hnorm]⟩
      refine ⟨x, Set.mem_iInter₂.mpr fun i hiS => ⟨hxK, ?_⟩⟩
      have hne : i ≠ i₀ := fun h => hi₀ (h ▸ hiS)
      unfold hollowSphereChart
      split_ifs with hlt
      · change 0 < x ⟨i.val, hlt⟩
        have hjne : (⟨i.val, hlt⟩ : Fin 3) ≠ j₀ := fun h => by
          have hv := congrArg Fin.val h; exact hne (Fin.ext hv)
        simp [x, hjne]
      · change ∑ j : Fin 3, x j < 0
        rw [Fin.sum_univ_three]
        have hj0_cases : j₀ = 0 ∨ j₀ = 1 ∨ j₀ = 2 := by
          have hlt3 := j₀.isLt
          by_cases h0 : j₀.val = 0
          · exact Or.inl (Fin.ext h0)
          · by_cases h1 : j₀.val = 1
            · exact Or.inr (Or.inl (Fin.ext h1))
            · exact Or.inr (Or.inr (Fin.ext (by omega)))
        rcases hj0_cases with h | h | h <;> (simp [x, h]; norm_num)
    · let x : Fin 3 → ℝ := fun _ => 1
      have hxK : x ∈ K := by
        have hnorm : ‖x‖ = 1 := by
          rw [Pi.norm_def]
          have hle : (Finset.univ.sup fun j : Fin 3 => ‖x j‖₊) = (1 : NNReal) :=
            le_antisymm (Finset.sup_le fun _ _ => by simp [x])
              (by have := Finset.le_sup (f := fun j : Fin 3 => ‖x j‖₊) (Finset.mem_univ (0 : Fin 3)); simp [x])
          rw [hle]; norm_cast
        exact ⟨by rw [hnorm], by rw [hnorm]; norm_num⟩
      refine ⟨x, Set.mem_iInter₂.mpr fun i hiS => ⟨hxK, ?_⟩⟩
      have hne : i ≠ i₀ := fun h => hi₀ (h ▸ hiS)
      have hlt : i.val < 3 := by have := i.isLt; by_contra hge; exact hne (Fin.ext (by omega))
      unfold hollowSphereChart; simp only [hlt, ↓reduceDIte, Set.mem_setOf_eq, x]; norm_num
  · ext x; simp only [Set.mem_iInter, Set.mem_empty_iff_false, iff_false]
    intro hall
    exact Set.notMem_empty x
      ((hollowSphereChart_isHollowSimplexNerve 2).2 ▸ Set.mem_iInter.mpr fun i => (hall i).2)

/-- **Non-vacuous 3-D (`k = 2`, `χ = 2`) decision-shell nerve persistence witness:**
Constructs a concrete 2-class parameterized score family `f θ x = ![θ + 1, 0]` on the compact 3-D
annular shell `K = {x : Fin 3 → ℝ | 1 ≤ ‖x‖ ∧ ‖x‖ ≤ 4}` (`η₀ = 1`, `L_θ = 1`) covered by the
4-chart convex open cover `hollowSphereChart 2`:
1. `HasUniformMarginOn f 0 K 1` and `1`-Lipschitz parameter drift;
2. At `θ = 0`, `decisionRestrictedCover f 0 K 0 (hollowSphereChart 2)` satisfies
   `IsHollowSimplexNerve` with `f = (4, 6, 4, 0)` and `χ = 2`;
3. For every perturbed parameter `θ : ℝ` with `|θ| < 1 / 2`, the perturbed decision cover
   preserves `IsHollowSimplexNerve`, `f = (4, 6, 4, 0)`, and `nerveEulerChar = 2`. -/
theorem whitebox_persistence_stability_nonvacuous_witness :
    let K : Set (Fin 3 → ℝ) := {x : Fin 3 → ℝ | 1 ≤ ‖x‖ ∧ ‖x‖ ≤ 4}
    let f : ℝ → (Fin 3 → ℝ) → Fin 2 → ℝ := fun θ _ c => if c = 0 then θ + 1 else 0
    HasUniformMarginOn f 0 K 1 ∧
    (∀ θ : ℝ, ∀ x ∈ K, ∀ c : Fin 2, |f θ x c - f 0 x c| ≤ 1 * dist θ 0) ∧
    IsHollowSimplexNerve (decisionRestrictedCover f 0 K 0 (hollowSphereChart 2)) ∧
    nerveEulerChar (decisionRestrictedCover f 0 K 0 (hollowSphereChart 2)) = 2 ∧
    ∀ θ : ℝ, |θ| < (1 : ℝ) / 2 →
      IsHollowSimplexNerve (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) ∧
      nerveFVec (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) 0 = 4 ∧
      nerveFVec (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) 1 = 6 ∧
      nerveFVec (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) 2 = 4 ∧
      nerveFVec (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) 3 = 0 ∧
      nerveEulerChar (decisionRestrictedCover f θ K 0 (hollowSphereChart 2)) = 2 := by
  intro K f
  have hm : HasUniformMarginOn f 0 K 1 := fun _ _ => ⟨0, fun j hj => by
    fin_cases j
    · exact absurd rfl hj
    · simp [f]⟩
  have hLip : ∀ θ : ℝ, ∀ x ∈ K, ∀ c : Fin 2, |f θ x c - f 0 x c| ≤ 1 * dist θ 0 := fun _ _ _ c => by
    fin_cases c <;> simp [f]
  have hwin0 : K ∩ strictWinnerSet f 0 0 = K := Set.ext fun _ => by
    simp only [Set.mem_inter_iff, and_iff_left_iff_imp]
    intro _ j hj; fin_cases j
    · exact absurd rfl hj
    · simp [f]
  have hnerve0 : IsHollowSimplexNerve (decisionRestrictedCover f 0 K 0 (hollowSphereChart 2)) := by
    have hcov : decisionRestrictedCover f 0 K 0 (hollowSphereChart 2) =
        fun i => K ∩ hollowSphereChart 2 i := funext fun i => by unfold decisionRestrictedCover; rw [hwin0]
    rw [hcov]; exact hollowSphereChart2_shell_nerve
  have hchi0 : nerveEulerChar (decisionRestrictedCover f 0 K 0 (hollowSphereChart 2)) = 2 :=
    hollowSimplexNerve_eulerChar_even (m := 1) hnerve0
  refine ⟨hm, hLip, hnerve0, hchi0, fun θ hθ => ?_⟩
  have hdist : dist θ 0 < 1 / (2 * 1) := by rw [Real.dist_eq, sub_zero]; linarith
  have hstab := whitebox_lipschitz_margin_persistence_stability (ι := Fin 4) f 0 zero_lt_one
    zero_lt_one hm hLip θ hdist
  have hnerveθ := (hstab.2.2.2.2.1 2 (hollowSphereChart 2) 0).mpr hnerve0
  exact ⟨hnerveθ,
    by rw [hollowSimplexNerve_fVec_le hnerveθ (j := 0) (by omega)]; decide,
    by rw [hollowSimplexNerve_fVec_le hnerveθ (j := 1) (by omega)]; decide,
    by rw [hollowSimplexNerve_fVec_le hnerveθ (j := 2) (by omega)]; decide,
    hollowSimplexNerve_fVec_gt hnerveθ (j := 3) (by omega),
    by rw [hstab.2.2.2.1 (hollowSphereChart 2) 0, hchi0]⟩

end WhiteBoxMarginPersistenceStability

end

end AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
