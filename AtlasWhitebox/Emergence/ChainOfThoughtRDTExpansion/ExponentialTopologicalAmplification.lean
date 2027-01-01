import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.RDT.RDTRealizabilityHierarchy
import AtlasWhitebox.RDT.DecisionTopologyNerve

/-!
# Chain-of-Thought RDT Expansion: Exponential `CLASS_0` Topological Amplification

1-bit dyadic bisection CoT (`dyadicCoTStep`, `dyadicCoTPolicy`, `dyadicMid`, `bitsToNat`,
`natToBits`) where every per-step decision cell and every fine `T`-step `TrajectoryCell` is
convex (`CLASS_0`), universal `T`-bit Boolean realizability, `2^{T-1}` IVT-certified
disconnected coarse pattern islands, and the exponential 1-layer ReLU width lower bound
`2^T - 1 ≤ m + 1` via `RDTRealizabilityHierarchy.alternating_islands_relu_width_lower_bound`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
open AtlasWhitebox.RDT

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.RDT.RDTRealizabilityHierarchy
open AtlasWhitebox.RDT.DecisionTopologyNerve

section ExponentialCoTTopologicalAmplification

/-- Affine 1-bit dyadic bisection transition: `z ↦ 2z - 1` if `b = true`, `z ↦ 2z` if `b = false`. -/
def dyadicCoTStep (z : ℝ) (b : Bool) : ℝ :=
  if b then 2 * z - 1 else 2 * z

/-- Purely linear/convex (`CLASS_0`) single-threshold 1-bit CoT policy `decide (1 / 2 ≤ z)`. -/
noncomputable def dyadicCoTPolicy (_t : ℕ) (z : ℝ) : Bool :=
  decide (1 / 2 ≤ z)

/-- The `k`-th dyadic midpoint `(2k + 1) / 2^(T + 1) ∈ (0, 1)` at depth `T`. -/
noncomputable def dyadicMid (T k : ℕ) : ℝ :=
  ((2 * k + 1 : ℕ) : ℝ) / (2 ^ (T + 1) : ℝ)

/-- MSB-first conversion from a `T`-bit CoT trace `y : Fin T → Bool` to its natural number in
`[0, 2^T)`. -/
def bitsToNat : {T : ℕ} → (Fin T → Bool) → ℕ
  | 0, _ => 0
  | T + 1, y => (if y 0 then 2 ^ T else 0) + bitsToNat (fun i : Fin T => y i.succ)

/-- MSB-first `T`-bit binary encoding of `k : ℕ`. -/
def natToBits : (T : ℕ) → ℕ → (Fin T → Bool)
  | 0, _ => Fin.elim0
  | T + 1, k => Fin.cons (decide (2 ^ T ≤ k % 2 ^ (T + 1))) (natToBits T (k % 2 ^ T))

theorem bitsToNat_lt : ∀ {T : ℕ} (y : Fin T → Bool), bitsToNat y < 2 ^ T
  | 0, _ => by simp [bitsToNat]
  | T + 1, y => by
    have ih := bitsToNat_lt (fun i : Fin T => y i.succ)
    dsimp only [bitsToNat]
    cases y 0 <;> simp only [Bool.false_eq_true, ↓reduceIte, zero_add] <;> rw [pow_succ'] <;> omega

theorem bitsToNat_natToBits : ∀ (T k : ℕ), k < 2 ^ T → bitsToNat (natToBits T k) = k
  | 0, k, hk => by simp only [pow_zero] at hk; simp only [bitsToNat]; omega
  | T + 1, k, hk => by
    dsimp only [natToBits, bitsToNat]
    have hcons0 : (Fin.cons (decide (2 ^ T ≤ k % 2 ^ (T + 1))) (natToBits T (k % 2 ^ T)) :
        Fin (T + 1) → Bool) 0 = decide (2 ^ T ≤ k) := by simp [Nat.mod_eq_of_lt hk]
    have hconsS : (fun i : Fin T =>
        (Fin.cons (decide (2 ^ T ≤ k % 2 ^ (T + 1))) (natToBits T (k % 2 ^ T)) :
          Fin (T + 1) → Bool) i.succ) = natToBits T (k % 2 ^ T) := funext fun _ => by simp
    rw [hcons0, hconsS, bitsToNat_natToBits T (k % 2 ^ T) (Nat.mod_lt k (by positivity))]
    by_cases hge : 2 ^ T ≤ k
    · simp only [hge, decide_true, ↓reduceIte]
      have hsub : k % 2 ^ T = k - 2 ^ T := by
        have hlt2 : k - 2 ^ T < 2 ^ T := by rw [pow_succ'] at hk; omega
        conv_lhs => rw [show k = 2 ^ T + (k - 2 ^ T) by omega, Nat.add_mod_left]
        exact Nat.mod_eq_of_lt hlt2
      omega
    · simp only [hge, decide_false, Bool.false_eq_true, ↓reduceIte, zero_add]
      exact Nat.mod_eq_of_lt (Nat.lt_of_not_ge hge)

theorem natToBits_last_eq_parity : ∀ (m k : ℕ),
    natToBits (m + 1) k (Fin.last m) = decide (k % 2 = 1)
  | 0, k => by
    dsimp only [natToBits]
    rw [show (Fin.last 0 : Fin 1) = 0 from rfl, Fin.cons_zero]
    simp only [pow_zero]
    have hlt2 : k % 2 < 2 := Nat.mod_lt k (by omega)
    by_cases h : k % 2 = 1
    · simp [h]
    · simp [h]; omega
  | m + 1, k => by
    change ((Fin.cons (decide (2 ^ (m + 1) ≤ k % 2 ^ (m + 2)))
      (natToBits (m + 1) (k % 2 ^ (m + 1))) : Fin (m + 2) → Bool) (Fin.last m).succ) =
      decide (k % 2 = 1)
    rw [Fin.cons_succ, natToBits_last_eq_parity m (k % 2 ^ (m + 1)),
      Nat.mod_mod_of_dvd k (dvd_pow_self 2 (Nat.succ_ne_zero m))]

theorem dyadicMid_mem_Icc {T k : ℕ} (hk : k < 2 ^ T) :
    dyadicMid T k ∈ Set.Icc (0 : ℝ) 1 := by
  unfold dyadicMid
  have hden : (0 : ℝ) < (2 ^ (T + 1) : ℝ) := by positivity
  refine ⟨div_nonneg (by positivity) hden.le, (div_le_one hden).mpr ?_⟩
  exact_mod_cast (show 2 * k + 1 ≤ 2 ^ (T + 1) by rw [pow_succ']; omega)

theorem dyadicMid_strictMono (T : ℕ) : StrictMono (dyadicMid T) := fun k₁ k₂ hlt => by
  unfold dyadicMid
  refine div_lt_div_of_pos_right ?_ (by positivity)
  exact_mod_cast (show 2 * k₁ + 1 < 2 * k₂ + 1 by omega)

/-- Time-homogeneous `arState` shift law: advancing 1 step from `x` then `t` steps equals `t + 1`
steps from `x`. -/
private theorem arState_homog_succ {X V : Type*} (step : X → V → X) (D₀ : X → V) :
    ∀ (t : ℕ) (x : X),
      arState step (fun _ => D₀) (t + 1) x = arState step (fun _ => D₀) t (step x (D₀ x))
  | 0, _ => rfl
  | t + 1, x => by
    change step (arState step (fun _ => D₀) (t + 1) x) (D₀ (arState step (fun _ => D₀) (t + 1) x)) =
      step (arState step (fun _ => D₀) t (step x (D₀ x)))
        (D₀ (arState step (fun _ => D₀) t (step x (D₀ x))))
    rw [arState_homog_succ step D₀ t x]

/-- **Exact Dyadic CoT Bit Extraction:**
For EVERY horizon `T` and EVERY target `T`-bit trace `y : Fin T → Bool`, running the purely
`CLASS_0` dyadic CoT from midpoint `dyadicMid T (bitsToNat y)` emits the **exact bitstring `y`**! -/
theorem dyadicCoT_mid_rollout_eq :
    ∀ (T : ℕ) (y : Fin T → Bool),
      arRollout dyadicCoTStep dyadicCoTPolicy T (dyadicMid T (bitsToNat y)) = y
  | 0, _ => funext fun i => i.elim0
  | T + 1, y => by
    let y' : Fin T → Bool := fun i => y i.succ
    let k' : ℕ := bitsToNat y'
    have hk' : k' < 2 ^ T := bitsToNat_lt y'
    have hden_pos : (0 : ℝ) < (2 ^ (T + 1) : ℝ) := by positivity
    have hden2_pos : (0 : ℝ) < (2 ^ (T + 2) : ℝ) := by positivity
    have hstep0_pol : dyadicCoTPolicy 0 (dyadicMid (T + 1) (bitsToNat y)) = y 0 := by
      unfold dyadicCoTPolicy dyadicMid; dsimp only [bitsToNat]
      change decide (1 / 2 ≤ ((2 * ((if y 0 then 2 ^ T else 0) + k') + 1 : ℕ) : ℝ) /
        (2 ^ (T + 2) : ℝ)) = y 0
      cases hy0 : y 0
      · simp only [Bool.false_eq_true, ↓reduceIte, zero_add, decide_eq_false_iff_not, not_le]
        rw [div_lt_div_iff₀ hden2_pos (by norm_num : (0 : ℝ) < 2)]
        have h : (((2 * k' + 1) * 2 : ℕ) : ℝ) < ((2 ^ (T + 2) : ℕ) : ℝ) := by
          exact_mod_cast (show (2 * k' + 1) * 2 < 2 ^ (T + 2) by rw [pow_succ', pow_succ']; omega)
        push_cast at h ⊢; linarith
      · simp only [↓reduceIte, decide_eq_true_eq]
        rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hden2_pos]
        have h : ((2 ^ (T + 2) : ℕ) : ℝ) ≤ (((2 * (2 ^ T + k') + 1) * 2 : ℕ) : ℝ) := by
          exact_mod_cast (show 2 ^ (T + 2) ≤ (2 * (2 ^ T + k') + 1) * 2 by
            rw [pow_succ', pow_succ']; omega)
        push_cast at h ⊢; linarith
    have hstep0_state : dyadicCoTStep (dyadicMid (T + 1) (bitsToNat y)) (y 0) = dyadicMid T k' := by
      unfold dyadicCoTStep dyadicMid; dsimp only [bitsToNat]
      change (if y 0 then
          2 * (((2 * ((if y 0 then 2 ^ T else 0) + k') + 1 : ℕ) : ℝ) / (2 ^ (T + 2) : ℝ)) - 1
        else
          2 * (((2 * ((if y 0 then 2 ^ T else 0) + k') + 1 : ℕ) : ℝ) / (2 ^ (T + 2) : ℝ))) =
        ((2 * k' + 1 : ℕ) : ℝ) / (2 ^ (T + 1) : ℝ)
      cases hy0 : y 0
      · simp only [Bool.false_eq_true, ↓reduceIte, zero_add]
        rw [show (2 ^ (T + 2) : ℝ) = 2 * (2 ^ (T + 1) : ℝ) by rw [pow_succ']]; field_simp [hden_pos.ne']
      · simp only [↓reduceIte]
        rw [show (2 ^ (T + 2) : ℝ) = 2 * (2 ^ (T + 1) : ℝ) by rw [pow_succ']]
        push_cast; field_simp [hden_pos.ne']
        rw [show (2 ^ (T + 1) : ℝ) = 2 * (2 ^ T : ℝ) by rw [pow_succ']]; ring
    funext i
    refine Fin.cases hstep0_pol (fun j => ?_) i
    have hhom : arState dyadicCoTStep dyadicCoTPolicy (j.val + 1) (dyadicMid (T + 1) (bitsToNat y)) =
        arState dyadicCoTStep dyadicCoTPolicy j.val
          (dyadicCoTStep (dyadicMid (T + 1) (bitsToNat y))
            (dyadicCoTPolicy 0 (dyadicMid (T + 1) (bitsToNat y)))) :=
      arState_homog_succ dyadicCoTStep (dyadicCoTPolicy 0) j.val _
    change dyadicCoTPolicy (j.val + 1)
      (arState dyadicCoTStep dyadicCoTPolicy (j.val + 1) (dyadicMid (T + 1) (bitsToNat y))) = y j.succ
    rw [hhom, hstep0_pol, hstep0_state]
    exact congrFun (dyadicCoT_mid_rollout_eq T y') j

/-- **Every Single-Step CoT Cell Is `CLASS_0` (Convex & Path-Connected):**
For EVERY step `t : ℕ` and EVERY token `b : Bool`, `DecisionCell (dyadicCoTPolicy t) b` is a
convex halfspace (`(-∞, 1/2)` or `[1/2, +∞)`) and strictly `IsPathConnected`! -/
theorem dyadicCoTPolicy_cells_convex (t : ℕ) (b : Bool) :
    Convex ℝ (DecisionCell (dyadicCoTPolicy t) b) ∧
    IsPathConnected (DecisionCell (dyadicCoTPolicy t) b) := by
  cases b
  · rw [show DecisionCell (dyadicCoTPolicy t) false = Set.Iio (1 / 2 : ℝ) by
      ext z; simp [DecisionCell, dyadicCoTPolicy]]
    exact ⟨convex_Iio _, (convex_Iio _).isPathConnected ⟨0, by norm_num⟩⟩
  · rw [show DecisionCell (dyadicCoTPolicy t) true = Set.Ici (1 / 2 : ℝ) by
      ext z; simp [DecisionCell, dyadicCoTPolicy]]
    exact ⟨convex_Ici _, (convex_Ici _).isPathConnected ⟨1, by norm_num⟩⟩

/-- Every prefix-conditioned state map `prefixMap dyadicCoTStep t y` is exact affine on `ℝ`. -/
private theorem prefixMap_dyadicCoTStep_affine :
    ∀ (t : ℕ) (y : Fin t → Bool),
      ∃ a b : ℝ, ∀ x : ℝ, prefixMap dyadicCoTStep t y x = a * x + b
  | 0, _ => ⟨1, 0, fun x => by simp [prefixMap]⟩
  | t + 1, y => by
    obtain ⟨a, b, hab⟩ := prefixMap_dyadicCoTStep_affine t (fun i => y i.castSucc)
    dsimp only [prefixMap, dyadicCoTStep]
    cases y (Fin.last t)
    · exact ⟨2 * a, 2 * b, fun x => by simp only [Bool.false_eq_true, ↓reduceIte, hab x]; ring⟩
    · exact ⟨2 * a, 2 * b - 1, fun x => by simp only [↓reduceIte, hab x]; ring⟩

/-- **Every Fine `T`-Step Trajectory Cell Is ALSO `CLASS_0` Convex:**
Even across `T` steps, every individual `TrajectoryCell (prefixMap dyadicCoTStep) dyadicCoTPolicy T y`
is convex (finite intersection of affine pullbacks of convex halfspaces)! -/
theorem dyadicCoT_trajectoryCell_convex (T : ℕ) (y : Fin T → Bool) :
    Convex ℝ (TrajectoryCell (prefixMap dyadicCoTStep) dyadicCoTPolicy T y) := by
  unfold TrajectoryCell
  refine convex_iInter fun t => ?_
  obtain ⟨a, b, hab⟩ := prefixMap_dyadicCoTStep_affine t.val
    (fun i : Fin t.val => y ⟨i.val, lt_trans i.isLt t.isLt⟩)
  intro x₁ hx₁ x₂ hx₂ u v hu hv huv
  simp only [DecisionCell, CompositionalRDTAlgebra.pullbackDecision, Function.comp_apply,
    Set.mem_setOf_eq] at hx₁ hx₂ ⊢
  have haff : prefixMap dyadicCoTStep t.val
      (fun i : Fin t.val => y ⟨i.val, lt_trans i.isLt t.isLt⟩) (u • x₁ + v • x₂) =
      u • prefixMap dyadicCoTStep t.val
        (fun i : Fin t.val => y ⟨i.val, lt_trans i.isLt t.isLt⟩) x₁ +
      v • prefixMap dyadicCoTStep t.val
        (fun i : Fin t.val => y ⟨i.val, lt_trans i.isLt t.isLt⟩) x₂ := by
    rw [hab, hab, hab]; simp only [smul_eq_mul]
    linarith [show u * b + v * b = b by rw [← add_mul, huv, one_mul]]
  rw [haff]
  exact (dyadicCoTPolicy_cells_convex t.val (y t)).1 hx₁ hx₂ hu hv huv

/-- **Universal `T`-Bit Boolean Realizability From Purely `CLASS_0` CoT Steps:**
For EVERY horizon `T` and EVERY Boolean function `f : (Fin T → Bool) → Bool`, the `CLASS_0` dyadic
CoT realizes `f` at the coarse final-answer grain on all `2^T` traces inside `[0, 1]`! -/
theorem dyadicCoT_universal_boolean_realizability (T : ℕ) (f : (Fin T → Bool) → Bool) :
    (∀ t b, Convex ℝ (DecisionCell (dyadicCoTPolicy t) b)) ∧
    (∀ y : Fin T → Bool,
      ∃ x ∈ Set.Icc (0 : ℝ) 1,
        arRollout dyadicCoTStep dyadicCoTPolicy T x = y ∧
        (f ∘ arRollout dyadicCoTStep dyadicCoTPolicy T) x = f y) :=
  ⟨fun t b => (dyadicCoTPolicy_cells_convex t b).1, fun y =>
    ⟨dyadicMid T (bitsToNat y), dyadicMid_mem_Icc (bitsToNat_lt y),
      dyadicCoT_mid_rollout_eq T y, by simp only [Function.comp_apply, dyadicCoT_mid_rollout_eq T y]⟩⟩

private lemma dyadicCoT_mid_last_bit (m k : ℕ) (hk : k < 2 ^ (m + 1)) :
    arRollout dyadicCoTStep dyadicCoTPolicy (m + 1) (dyadicMid (m + 1) k) ⟨m + 1 - 1, by omega⟩ =
      decide (k % 2 = 1) := by
  have hroll := dyadicCoT_mid_rollout_eq (m + 1) (natToBits (m + 1) k)
  rw [bitsToNat_natToBits (m + 1) k hk] at hroll
  rw [hroll, show (⟨m + 1 - 1, by omega⟩ : Fin (m + 1)) = Fin.last m from Fin.ext (by simp)]
  exact natToBits_last_eq_parity m k

/-- **Exponential CoT Topological Amplification (`CLASS_0` Steps → `2^{T-1}` Disconnected Islands):**
For EVERY horizon `T ≥ 1`, `T` steps of purely `CLASS_0` convex 1-bit CoT (`dyadicCoTPolicy`) with
coarse final-answer readout `π(y) = y (T - 1)` generate **`2^{T-1}` pairwise-separated disconnected
pattern-grain islands inside `[0, 1]`** (certified by `DecisionTopologyNerve.separation_wall_disconnection`),
even though EVERY single-token decision cell AND EVERY fine trajectory cell is convex! -/
theorem cot_exponential_pattern_islands {T : ℕ} (hT : 1 ≤ T) :
    let π : (Fin T → Bool) → Bool := fun y => y ⟨T - 1, by omega⟩
    let pts : Fin (2 ^ (T - 1)) → ℝ := fun j => dyadicMid T (2 * j.val + 1)
    (∀ t b, Convex ℝ (DecisionCell (dyadicCoTPolicy t) b)) ∧
    (∀ y : Fin T → Bool,
      Convex ℝ (TrajectoryCell (prefixMap dyadicCoTStep) dyadicCoTPolicy T y)) ∧
    (∀ j : Fin (2 ^ (T - 1)), pts j ∈ Set.Icc (0 : ℝ) 1) ∧
    (∀ j : Fin (2 ^ (T - 1)), pts j ∈ PatternCell (arRollout dyadicCoTStep dyadicCoTPolicy T) π true) ∧
    (∀ j₁ j₂ : Fin (2 ^ (T - 1)), j₁ ≠ j₂ →
      ¬ CellJoined (π ∘ arRollout dyadicCoTStep dyadicCoTPolicy T) true (pts j₁) (pts j₂)) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : T ≠ 0)
  intro π pts
  have hj_lt : ∀ j : Fin (2 ^ (m + 1 - 1)), 2 * j.val + 1 < 2 ^ (m + 1) := fun j => by
    have hjm : j.val < 2 ^ m := j.isLt; rw [pow_succ']; omega
  refine ⟨fun t b => (dyadicCoTPolicy_cells_convex t b).1,
    fun y => dyadicCoT_trajectoryCell_convex (m + 1) y,
    fun j => dyadicMid_mem_Icc (hj_lt j),
    fun j => by
      change (π ∘ arRollout dyadicCoTStep dyadicCoTPolicy (m + 1)) (pts j) = true
      dsimp only [Function.comp_apply, π, pts]
      rw [dyadicCoT_mid_last_bit m (2 * j.val + 1) (hj_lt j)]; simp [Nat.add_mod],
    fun j₁ j₂ hne => ?_⟩
  have hsep_lt : ∀ a b : Fin (2 ^ (m + 1 - 1)), a.val < b.val →
      ¬ CellJoined (π ∘ arRollout dyadicCoTStep dyadicCoTPolicy (m + 1)) true (pts a) (pts b) :=
    fun a b hlt => by
      have hw_lt : 2 * a.val + 2 < 2 ^ (m + 1) := by
        have hbm : b.val < 2 ^ m := b.isLt; rw [pow_succ']; omega
      refine separation_wall_disconnection (π ∘ arRollout dyadicCoTStep dyadicCoTPolicy (m + 1))
        true id continuous_id (dyadicMid (m + 1) (2 * a.val + 2))
        (dyadicMid_strictMono (m + 1) (by omega)) (dyadicMid_strictMono (m + 1) (by omega)) ?_
      rintro x rfl; dsimp only [Function.comp_apply, π]
      rw [dyadicCoT_mid_last_bit m (2 * a.val + 2) hw_lt]
      simp [show (2 * a.val + 2) % 2 = 0 by omega]
  rcases lt_or_gt_of_ne (fun hv => hne (Fin.ext hv)) with hlt | hgt
  · exact hsep_lt j₁ j₂ hlt
  · exact fun hjoin => hsep_lt j₂ j₁ hgt (cellJoined_symm hjoin)

/-- **Exponential 1-Layer ReLU Width Separation Against `T`-Step `CLASS_0` CoT
(`RDTRealizabilityHierarchy` Bridge):**
For EVERY horizon `T ≥ 1`, any 1-hidden-layer ReLU MLP `relu1DSkip c u a w b` (width `m`, even with
an arbitrary linear skip `u * x`!) matching the sign of our `T`-step `CLASS_0` CoT coarse readout
`π ∘ arRollout` across the `2^T` dyadic midpoints `dyadicMid T k` MUST satisfy `2^T - 1 ≤ m + 1`
(exponential width `m ≥ 2^T - 2`)! -/
theorem cot_exponential_relu_width_separation {T m : ℕ} (hT : 1 ≤ T)
    (c u : ℝ) (a w b : Fin m → ℝ)
    (hmatch : ∀ k : Fin (2 ^ T),
      let out := (arRollout dyadicCoTStep dyadicCoTPolicy T (dyadicMid T k.val)) ⟨T - 1, by omega⟩
      (out = true → 0 < relu1DSkip c u a w b (dyadicMid T k.val)) ∧
      (out = false → relu1DSkip c u a w b (dyadicMid T k.val) < 0)) :
    2 ^ T - 1 ≤ m + 1 := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : T ≠ 0)
  have hpow_pos : 1 ≤ 2 ^ (r + 1) := Nat.one_le_pow (r + 1) 2 (by omega)
  let N : ℕ := 2 ^ (r + 1) - 1
  have hN1 : N + 1 = 2 ^ (r + 1) := Nat.sub_add_cancel hpow_pos
  let t : Fin (N + 1) → ℝ := fun k => dyadicMid (r + 1) k.val
  have halt : ∀ k : Fin N,
      relu1DSkip c u a w b (t k.castSucc) * relu1DSkip c u a w b (t k.succ) < 0 := fun k => by
    have hk0 : k.val < 2 ^ (r + 1) := by omega
    have hk1 : k.val + 1 < 2 ^ (r + 1) := by omega
    have hm0 := hmatch ⟨k.val, hk0⟩
    have hm1 := hmatch ⟨k.val + 1, hk1⟩
    dsimp only at hm0 hm1
    rw [dyadicCoT_mid_last_bit r k.val hk0] at hm0
    rw [dyadicCoT_mid_last_bit r (k.val + 1) hk1] at hm1
    dsimp only [t, Fin.val_castSucc, Fin.val_succ]
    rcases Nat.mod_two_eq_zero_or_one k.val with heven | hodd
    · exact mul_neg_of_neg_of_pos (hm0.2 (by simp [heven])) (hm1.1 (by simp [show (k.val + 1) % 2 = 1 by omega]))
    · exact mul_neg_of_pos_of_neg (hm0.1 (by simp [hodd])) (hm1.2 (by simp [show (k.val + 1) % 2 = 0 by omega]))
  exact alternating_islands_relu_width_lower_bound c u a w b t (fun _ _ h => dyadicMid_strictMono (r + 1) h) halt

end ExponentialCoTTopologicalAmplification

end AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
