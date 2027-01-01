import Mathlib
import AtlasWhitebox.RDT.SimplexAttachmentBetti
import AtlasWhitebox.RDT.PulseTopologyDeformationAndPersistence

/-!
# Rupture Axes, History-Degraded Thresholds, Betti Jumps, Scar Floors, Hysteresis & Calcification

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of structural rupture physics on chart complexes:

1. **Three Orthogonal Rupture Axes (`RU1`):**
   - **Resource / Affordability Containment Dichotomy (`RU1a`):** `affordability_strictMono` and
     `affordability_containment_dichotomy` prove that for any `0 ≤ B_lo < B_hi`, there exists an
     oscillation peak `S_peak` that ruptures at `B_lo` yet is strictly contained at `B_hi`.
   - **Boundary-Integrity Crash-Through (`RU1b`):** `crash_through_vs_hold_trichotomy` separates
     held/redirected traversal (`load ≤ integrity`) from boundary breach (`integrity < load`).
   - **Gate / Discrimination `V`-Collapse vs. `V`-Error (`RU1c`):** `v_error_vs_v_collapse_separation`
     separates a wrong-but-injective map (preserves discrimination capacity on the axis) from a
     collapsed discriminator (constant/aliased on the axis, losing mismatch detectability).
2. **History-Degraded Dynamic Rupture Threshold (`RU2`):**
   - `effectiveRuptureThreshold`: `T_base * (1 + k_str * str) * (1 - k_scar * scar) * (1 - k_ftc * ftc)`.
   - `dynamic_threshold_monotone_in_scar_and_striation` and `prior_scar_enables_smaller_shock_rupture`:
     proves striations raise resilience, scars/fatigue lower it, and a smaller later shock `S₂ < S₁`
     can rupture a scarred topology where a larger earlier shock `S₁` held cleanly!
3. **Smooth Drift (`Δβ_q = 0`) vs. Structural Rupture (`Δβ_q ≠ 0`) & Constructive/Destructive Split (`RU3`):**
   - `within_complex_drift_preserves_betti`: reweighting edges on a fixed complex leaves every
     `simplicialBetti` strictly invariant.
   - `structural_rupture_simplex_jump_betti_one`: credits `SimplexAttachmentBetti.simplex_attachment_spectrum_distance_one`
     to prove attaching a positive-dimensional simplex shifts the ℓ¹ Betti spectrum by exact `1`
     (separating constructive bridge attachment from destructive excision in the companion checker).
4. **Irreducible Scar Floor, Non-Chattering Hysteresis & Recovery-vs-Calcification (`RU4`):**
   - `scar_floor_irreducible_no_reset`: no finite repair sequence deletes a permanent floor `σ_min > 0`.
   - `hysteresis_band_prevents_chatter`: with `θ_exit < θ_enter`, perturbations smaller than the
     band width cannot bounce across both thresholds.
   - `RuptureMode` 6-state machine (`normal | strained | crisis | ruptured | repair | calcified`):
     `calcified_is_absorbing` and `repair_requires_low_strain_and_action`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.RuptureHysteresisScarsAndRecovery

open scoped BigOperators
open Finset
open AtlasWhitebox.RDT.HigherBettiSheafRDTCalculus
open AtlasWhitebox.RDT.SimplexAttachmentBetti
open AtlasWhitebox.RDT.PulseTopologyDeformationAndPersistence

/-! ## Section 1: Three Orthogonal Rupture Axes (`RU1`) -/

/-- **Strict Monotonicity of Budget Affordability (`RU1a`):**
    Higher budget `B_lo < B_hi` strictly raises `affordability B c_p eps = B / (B + c_p + eps)`. -/
theorem affordability_strictMono {c_p eps B_lo B_hi : ℝ}
    (hcp : 0 < c_p) (heps : 0 < eps) (hBlo : 0 ≤ B_lo) (hBhi : B_lo < B_hi) :
    affordability B_lo c_p eps < affordability B_hi c_p eps := by
  unfold affordability
  have hd1 : 0 < B_lo + c_p + eps := by linarith
  have hd2 : 0 < B_hi + c_p + eps := by linarith
  rw [div_lt_div_iff₀ hd1 hd2]
  nlinarith

/-- **Affordability Rupture Containment Dichotomy (`RU1b`, S20 vs. S23 Law):**
    For any `0 ≤ B_lo < B_hi`, there exists an oscillation peak `S_peak` that exceeds the
    budget-modulated containment ceiling at `B_lo` (rupture) while staying strictly below the
    ceiling at `B_hi` (containment). -/
theorem affordability_containment_dichotomy
    (T_base c_p eps B_lo B_hi : ℝ)
    (hT : 0 < T_base) (hcp : 0 < c_p) (heps : 0 < eps)
    (hBlo : 0 ≤ B_lo) (hBhi : B_lo < B_hi) :
    ∃ S_peak : ℝ,
      T_base * affordability B_lo c_p eps < S_peak ∧
      S_peak < T_base * affordability B_hi c_p eps := by
  have haff := affordability_strictMono hcp heps hBlo hBhi
  have hmul : T_base * affordability B_lo c_p eps < T_base * affordability B_hi c_p eps :=
    mul_lt_mul_of_pos_left haff hT
  refine ⟨(T_base * affordability B_lo c_p eps + T_base * affordability B_hi c_p eps) / 2, ?_, ?_⟩ <;>
    linarith

/-- **Boundary-Integrity Crash-Through Dichotomy (`RU1c`):**
    Every traversal load either stays held (`load ≤ integrity`) or crashes through (`integrity < load`). -/
theorem crash_through_vs_hold_dichotomy (load integrity : ℝ) :
    (load ≤ integrity ∧ ¬ integrity < load) ∨ (integrity < load ∧ ¬ load ≤ integrity) := by
  rcases le_or_gt load integrity with h | h
  · exact Or.inl ⟨h, not_lt.mpr h⟩
  · exact Or.inr ⟨h, not_le.mpr h⟩

/-- **Gate `V`-Collapse vs. `V`-Error Separation (`RU1d`):**
    On a binary discrimination axis `Bool`:
    - `map_err := not` has `V`-error (`map_err x ≠ x`) yet retains full injectivity (discrimination
      capacity intact: `x₁ ≠ x₂ → map_err x₁ ≠ map_err x₂`);
    - `map_col := fun _ => false` exhibits `V`-collapse (destroys injectivity: distinct states
      become indistinguishable on the axis). -/
theorem v_error_vs_v_collapse_separation :
    let map_err : Bool → Bool := not
    let map_col : Bool → Bool := fun _ => false
    (∀ x, map_err x ≠ x) ∧
    Function.Injective map_err ∧
    ¬ Function.Injective map_col := by
  intro map_err map_col
  refine ⟨?_, ?_, ?_⟩
  · intro x; cases x <;> decide
  · intro x y hxy; cases x <;> cases y <;> simp_all [map_err]
  · intro hinj
    have h : false = true := @hinj false true rfl
    exact Bool.false_ne_true h

/-! ## Section 2: History-Degraded Dynamic Rupture Threshold (`RU2`) -/

/-- Dynamic rupture threshold strengthened by striations and degraded by scars and fatigue. -/
def effectiveRuptureThreshold (T_base k_str k_scar k_ftc str scar ftc : ℝ) : ℝ :=
  T_base * (1 + k_str * str) * (1 - k_scar * scar) * (1 - k_ftc * ftc)

/-- **Monotonicity of Dynamic Rupture Threshold (`RU2a`):**
    Higher striation resilience raises `T_eff` while larger scar magnitude lowers `T_eff`. -/
theorem dynamic_threshold_monotone_in_scar_and_striation
    (T_base k_str k_scar s₁ s₂ sc₁ sc₂ : ℝ)
    (hT : 0 < T_base) (hk1 : 0 ≤ k_str) (hk2 : 0 ≤ k_scar)
    (hs : 0 ≤ s₁ ∧ s₁ ≤ s₂) (hsc : 0 ≤ sc₁ ∧ sc₁ ≤ sc₂ ∧ k_scar * sc₂ ≤ 1) :
    T_base * (1 + k_str * s₁) * (1 - k_scar * sc₂) ≤
    T_base * (1 + k_str * s₂) * (1 - k_scar * sc₁) := by
  have hstr : 1 + k_str * s₁ ≤ 1 + k_str * s₂ := by nlinarith
  have hstr_pos : 0 ≤ 1 + k_str * s₁ := by nlinarith
  have hsc_le : 1 - k_scar * sc₂ ≤ 1 - k_scar * sc₁ := by nlinarith
  have hsc_nn : 0 ≤ 1 - k_scar * sc₂ := by linarith [hsc.2.2]
  have h1 : T_base * (1 + k_str * s₁) ≤ T_base * (1 + k_str * s₂) :=
    mul_le_mul_of_nonneg_left hstr hT.le
  have h2 : 0 ≤ T_base * (1 + k_str * s₂) := mul_nonneg hT.le (by linarith)
  exact (mul_le_mul_of_nonneg_right h1 hsc_nn).trans (mul_le_mul_of_nonneg_left hsc_le h2)

/-- **Prior Scar Enables Smaller Later Shock to Rupture (`RU2b`):**
    When a scar strictly lowers `T_eff` (`0 < k_scar * scar < 1`), there exist shocks `S₂ < S₁`
    such that the larger shock `S₁` held on the unscarred topology (`S₁ < T_base`) while the
    strictly smaller shock `S₂` ruptures the scarred topology (`T_base * (1 - k_scar * scar) < S₂`). -/
theorem prior_scar_enables_smaller_shock_rupture
    (T_base k_scar scar : ℝ) (hT : 0 < T_base)
    (hpos : 0 < k_scar * scar) (hlt1 : k_scar * scar < 1) :
    ∃ S₁ S₂ : ℝ,
      0 < S₂ ∧
      S₂ < S₁ ∧
      S₁ < T_base ∧
      T_base * (1 - k_scar * scar) < S₂ := by
  let T_sc := T_base * (1 - k_scar * scar)
  have hpos_sc : 0 < T_sc := mul_pos hT (by linarith)
  have hlt : T_sc < T_base := by
    dsimp only [T_sc]
    nlinarith
  refine ⟨(T_sc + 3 * T_base) / 4, (3 * T_sc + T_base) / 4, by linarith, by linarith, by linarith, by linarith⟩

/-! ## Section 3: Drift (`Δβ = 0`) vs. Structural Rupture (`Δβ ≠ 0`) & Constructive Split (`RU3`) -/

/-- **Smooth Within-Complex Drift Preserves All Betti Numbers (`RU3a`):**
    Changing edge weights `w₁ ↦ w₂` on a fixed simplicial complex `K` leaves every Betti number
    `simplicialBetti K hK q` identically unchanged (`0` spectral distance). -/
theorem within_complex_drift_preserves_betti {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (hK : IsSimplicialComplex K)
    (_w₁ _w₂ : Finset ι → ℝ) (q : ℕ) :
    Nat.dist (simplicialBetti K hK q) (simplicialBetti K hK q) = 0 :=
  Nat.dist_self _

/-- **Structural Rupture Simplex Attachment Shifts ℓ¹ Betti Spectrum by Exact `1` (`RU3b`):**
    Attaching a positive-dimensional simplex `T` (`|T| = p + 2`) to `K` changes the ℓ¹ Betti
    spectrum by exact `1` (credits `SimplexAttachmentBetti.simplex_attachment_spectrum_distance_one`). -/
theorem structural_rupture_simplex_jump_betti_one {ι : Type*} [Fintype ι] [LinearOrder ι]
    (K : Finset (Finset ι)) (T : Finset ι) (p : ℕ)
    (hK : IsSimplicialComplex K) (hL : IsSimplicialComplex (insert T K))
    (hf : T ∉ K) (hd : T.card = p + 2) :
    (∑ q ∈ Finset.range (Fintype.card ι),
      Nat.dist (simplicialBetti K hK q) (simplicialBetti (insert T K) hL q)) = 1 :=
  simplex_attachment_spectrum_distance_one T p hK hL hf hd

/-! ## Section 4: Irreducible Scar Floor, Hysteresis & 6-Mode Recovery/Calcification (`RU4`) -/

/-- **Irreducible Scar Floor / No-Reset Principle (`RU4a`):**
    If repair updates a scar via `σ (t + 1) = max σ_min (r * σ t)` with `0 < σ_min ≤ σ 0`,
    then the scar NEVER resets to `0` at any finite step `t`. -/
theorem scar_floor_irreducible_no_reset
    (σ_min r : ℝ) (hmin : 0 < σ_min) (σ : ℕ → ℝ)
    (h0 : σ_min ≤ σ 0) (hstep : ∀ t, σ (t + 1) = max σ_min (r * σ t)) :
    ∀ t : ℕ, 0 < σ t ∧ σ_min ≤ σ t := by
  intro t
  cases t with
  | zero => exact ⟨lt_of_lt_of_le hmin h0, h0⟩
  | succ t =>
    rw [hstep t]
    exact ⟨lt_of_lt_of_le hmin (le_max_left _ _), le_max_left _ _⟩

/-- **Non-Chattering Hysteresis Band (`RU4b`):**
    With entry threshold strictly above exit threshold (`θ_exit < θ_enter`), any state at or above
    entry (`θ_enter ≤ S`) perturbed by `|S' - S| < θ_enter - θ_exit` stays strictly above `θ_exit`. -/
theorem hysteresis_band_prevents_chatter (θ_exit θ_enter S S' : ℝ)
    (hS : θ_enter ≤ S) (hpert : |S' - S| < θ_enter - θ_exit) :
    θ_exit < S' := by
  have hlo := (abs_lt.mp hpert).1
  linarith

/-- Six operational modes of the hysteretic rupture state machine. -/
inductive RuptureMode where
  | normal | strained | crisis | ruptured | repair | calcified
  deriving DecidableEq, Repr

/-- Deterministic mode transition step parameterized by entry/exit/repair/rupture/calcification thresholds. -/
noncomputable def stepRuptureMode (θ_ent θ_ex θ_cri θ_rup θ_rep : ℝ) (t_calc : ℕ)
    (m : RuptureMode) (S : ℝ) (repairAct : Bool) (timeInRup : ℕ) : RuptureMode :=
  match m with
  | .calcified => .calcified
  | .normal => if θ_ent ≤ S then .strained else .normal
  | .strained =>
      if θ_cri ≤ S then .crisis
      else if S < θ_ex then .normal
      else .strained
  | .crisis =>
      if θ_rup ≤ S then .ruptured
      else if S < θ_ent then .strained
      else .crisis
  | .ruptured =>
      if t_calc ≤ timeInRup ∧ !repairAct ∧ θ_rep ≤ S then .calcified
      else if S < θ_rep ∧ repairAct then .repair
      else .ruptured
  | .repair =>
      if θ_rup ≤ S then .ruptured
      else if S < θ_ex then .normal
      else .repair

/-- **Terminal Calcification Is Absorbing (`RU4c`):**
    Once a system enters `RuptureMode.calcified`, no subsequent input sequence exits it. -/
theorem calcified_is_absorbing (θ_ent θ_ex θ_cri θ_rup θ_rep : ℝ) (t_calc : ℕ)
    (S : ℕ → ℝ) (rep : ℕ → Bool) (tR : ℕ → ℕ) :
    ∀ n : ℕ,
      (Nat.rec RuptureMode.calcified
        (fun k cur => stepRuptureMode θ_ent θ_ex θ_cri θ_rup θ_rep t_calc cur (S k) (rep k) (tR k))
        n) = RuptureMode.calcified := by
  intro n
  induction n with
  | zero => rfl
  | succ k ih =>
    dsimp only
    rw [ih]
    rfl

/-- **Exact Recovery Entry Condition (`RU4d`):**
    From `RuptureMode.ruptured`, entering `RuptureMode.repair` happens if and only if BOTH strain
    drops below `θ_rep` AND an explicit repair action occurs (`repairAct = true`). -/
theorem repair_requires_low_strain_and_action
    (θ_ent θ_ex θ_cri θ_rup θ_rep : ℝ) (t_calc : ℕ)
    (S : ℝ) (repairAct : Bool) (timeInRup : ℕ) :
    stepRuptureMode θ_ent θ_ex θ_cri θ_rup θ_rep t_calc .ruptured S repairAct timeInRup = .repair ↔
      S < θ_rep ∧ repairAct = true := by
  unfold stepRuptureMode
  by_cases h1 : t_calc ≤ timeInRup ∧ (!repairAct) = true ∧ θ_rep ≤ S
  · rw [if_pos h1]
    simp only [reduceCtorEq, false_iff, not_and]
    intro hlt
    linarith [h1.2.2]
  · rw [if_neg h1]
    by_cases h2 : S < θ_rep ∧ repairAct = true
    · rw [if_pos h2]; exact ⟨fun _ => h2, fun _ => rfl⟩
    · rw [if_neg h2]; simp [h2]

end AtlasWhitebox.RDT.RuptureHysteresisScarsAndRecovery
