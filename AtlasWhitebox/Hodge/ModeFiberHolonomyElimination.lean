import Mathlib

/-!
# Reversible `ZMod 2` Mode-Fiber Holonomy Elimination vs. Single-Sheet Convex Refresh

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent — zero organism imports) formalization of reversible mode-switched
passability maps `(P₀, P₁)` indexed by `ZMod 2`:

1. **Section 1 — `ZMod 2` Mode Parity & Reversible Mode-Switched Passability Maps:**
   - `flipMode (m : ZMod 2) := 1 - m`: exact involution (`flipMode_involutive`, `flipMode_ne_self`).
   - `ModePassability Pos`: reversible passability map pair `(P₀, P₁)` with `active` readout.
2. **Section 2 — Single-Sheet Convex Refresh Obstruction (`P' = α P + (1 - α) · 1`):**
   - `convexRefresh`, `convexRefresh_sub_self`, `convexRefresh_twice`: exact closed forms.
   - `single_sheet_roundtrip_wall_error_ge`: for `0 < α < 1`, any Mode-0 wall `p_wall = P₀ x < 1`,
     and ANY non-decreasing Mode-1 state `P_mid x ≥ p_wall`, the `0 → 1 → 0` return sheet
     `P_ret = convexRefresh α P_mid` incurs strictly positive wall-retention error
     `P_ret x - p_wall ≥ (1 - α) * (1 - p_wall) > 0`!
   - `single_sheet_two_refresh_exact_error`: exact error `(1 - α²) * (1 - p_wall) > (1 - α) * (1 - p_wall)`
     when `x` is untouched during Mode 1.
   - `single_sheet_false_block_bleed_error`: any Mode-1 wall `p_wall₁ < 1` at a Mode-0 open cell
     (`P₀ y = 1`) bleeds into Mode 0 with exact false-block error `α * (1 - p_wall₁) > 0`.
   - `single_sheet_simultaneous_error_lower_bound`: any static single sheet `S` incurs combined
     error `|S x - P₀ x| + |S x - P₁ x| ≥ |P₀ x - P₁ x| > 0` whenever `P₀ x ≠ P₁ x`.
3. **Section 3 — 2-Fiber Mode-Indexed State `(M₀, M₁)` & Exact Zero Round-Trip Holonomy:**
   - `TwoFiberState Pos`, `readActive`, `toggleMode` (`mode := 1 - mode`), `updateActive`.
   - `twoFiber_roundtrip_zero_holonomy`: across ANY `0 → 1 → 0` cycle with arbitrary Mode-1
     updates `M₁'`, Mode-0 wall retention error is identically `0` AND Mode-1 updates are
     preserved with `0` error upon toggling back!
   - `twoFiber_even_cycle_zero_holonomy`: exact zero holonomy across arbitrary `2n`-toggle cycles.
   - `softFiberBlend_roundtrip_zero_holonomy`: exact zero round-trip error for continuous soft
     fiber interpolation `(1 - m_id) M₀ + m_id M₁` under `m_id ↦ 1 - m_id`.
4. **Section 4 — Concrete `norm_num` Reversible Switch-Door Corridor Witness (`Fin 8`):**
   - `switch_door_holonomy_witness`: `α = 1/2`, `p_wall = 1/8` on `Fin 8`, certifying single-sheet
     wall-retention error `21 / 32 ≥ 7 / 16 > 0` and false-block error `7 / 16 > 0` vs. exact `0`
     round-trip holonomy error for the 2-fiber state!

Extent: pure `NO DATA` / `law` (arbitrary spatial domains `Pos`, refresh rates `α ∈ (0, 1)`,
passability maps `P₀, P₁`, and cycle counts `n`; zero stored weights or empirical fixtures).
-/

namespace AtlasWhitebox.Hodge.ModeFiberHolonomyElimination

set_option autoImplicit false

/-! ## Section 1: `ZMod 2` Mode Parity & Reversible Mode-Switched Passability Maps -/

section ModeParity

/-- Reversible parity flip `mode_id ↦ 1 - mode_id` on `ZMod 2`. -/
def flipMode (m : ZMod 2) : ZMod 2 :=
  1 - m

theorem flipMode_involutive (m : ZMod 2) : flipMode (flipMode m) = m := by
  unfold flipMode
  ring

theorem flipMode_zero : flipMode 0 = 1 := by
  decide

theorem flipMode_one : flipMode 1 = 0 := by
  decide

theorem flipMode_ne_self (m : ZMod 2) : flipMode m ≠ m := by
  fin_cases m <;> decide

theorem zmod2_eq_zero_or_one (m : ZMod 2) : m = 0 ∨ m = 1 := by
  fin_cases m
  · exact Or.inl rfl
  · exact Or.inr rfl

/-- Reversible `ZMod 2`-switched passability environment `(P₀, P₁)` on spatial sites `Pos`. -/
structure ModePassability (Pos : Type*) where
  P0 : Pos → ℝ
  P1 : Pos → ℝ

/-- Active passability map in mode `m : ZMod 2`. -/
def ModePassability.active {Pos : Type*} (mp : ModePassability Pos) (m : ZMod 2) : Pos → ℝ :=
  if m = 0 then mp.P0 else mp.P1

theorem ModePassability.active_zero {Pos : Type*} (mp : ModePassability Pos) :
    mp.active 0 = mp.P0 := by
  simp [ModePassability.active]

theorem ModePassability.active_one {Pos : Type*} (mp : ModePassability Pos) :
    mp.active 1 = mp.P1 := by
  simp [ModePassability.active]

theorem ModePassability.active_roundtrip {Pos : Type*} (mp : ModePassability Pos) (m : ZMod 2) :
    mp.active (flipMode (flipMode m)) = mp.active m := by
  rw [flipMode_involutive]

end ModeParity

/-! ## Section 2: Single-Sheet Convex Refresh Obstruction (`P' = α P + (1 - α) · 1`) -/

section SingleSheetObstruction

/-- Single-sheet convex passability refresh toward open (`1`):
`P'(x) = α * P(x) + (1 - α) * 1`. -/
def convexRefresh {Pos : Type*} (α : ℝ) (P : Pos → ℝ) : Pos → ℝ :=
  fun x => α * P x + (1 - α) * 1

theorem convexRefresh_sub_self {Pos : Type*} (α : ℝ) (P : Pos → ℝ) (x : Pos) :
    convexRefresh α P x - P x = (1 - α) * (1 - P x) := by
  unfold convexRefresh
  ring

theorem convexRefresh_twice {Pos : Type*} (α : ℝ) (P : Pos → ℝ) (x : Pos) :
    convexRefresh α (convexRefresh α P) x = α ^ 2 * P x + (1 - α ^ 2) := by
  unfold convexRefresh
  ring

theorem convexRefresh_twice_sub_self {Pos : Type*} (α : ℝ) (P : Pos → ℝ) (x : Pos) :
    convexRefresh α (convexRefresh α P) x - P x = (1 - α ^ 2) * (1 - P x) := by
  rw [convexRefresh_twice]
  ring

/-- **Single-Sheet Round-Trip Wall-Retention Error Floor (`0 → 1 → 0` Cycle):**
For ANY refresh rate `0 < α < 1`, ANY Mode-0 wall value `p_wall = P₀ x < 1`, and ANY intermediate
Mode-1 sheet `P_mid` that does not further block `x` below `p_wall` (`p_wall ≤ P_mid x`, e.g. when
`x` is open or untouched in Mode 1), the returned single sheet `P_ret = convexRefresh α P_mid`
incurs strictly positive round-trip wall-retention error:
`(1 - α) * (1 - p_wall) ≤ |P_ret x - p_wall|` and `0 < (1 - α) * (1 - p_wall)`. -/
theorem single_sheet_roundtrip_wall_error_ge {Pos : Type*} {α p_wall : ℝ}
    (hα0 : 0 < α) (hα1 : α < 1) (hwall : p_wall < 1)
    {P_mid : Pos → ℝ} {x : Pos} (hmid : p_wall ≤ P_mid x) :
    let P_ret := convexRefresh α P_mid
    0 < (1 - α) * (1 - p_wall) ∧
    (1 - α) * (1 - p_wall) ≤ P_ret x - p_wall ∧
    (1 - α) * (1 - p_wall) ≤ |P_ret x - p_wall| := by
  dsimp only
  have hpos : 0 < (1 - α) * (1 - p_wall) := mul_pos (by linarith) (by linarith)
  have hdiff : (1 - α) * (1 - p_wall) ≤ convexRefresh α P_mid x - p_wall := by
    unfold convexRefresh
    have hmul : α * p_wall ≤ α * P_mid x := mul_le_mul_of_nonneg_left hmid hα0.le
    linarith
  have habs : convexRefresh α P_mid x - p_wall ≤ |convexRefresh α P_mid x - p_wall| :=
    le_abs_self _
  exact ⟨hpos, hdiff, le_trans hdiff habs⟩

/-- **Exact Two-Refresh Wall-Retention Error (Untouched Wall Across `0 → 1 → 0`):**
When a Mode-0 wall `P₀ x = p_wall < 1` undergoes two convex refreshes (`0 → 1` and `1 → 0`)
without intervening writes at `x`, its exact round-trip error is
`(1 - α²) * (1 - p_wall) = (1 + α) * (1 - α) * (1 - p_wall) > (1 - α) * (1 - p_wall) > 0`. -/
theorem single_sheet_two_refresh_exact_error {Pos : Type*} {α : ℝ}
    (hα0 : 0 < α) (hα1 : α < 1) {P₀ : Pos → ℝ} {x : Pos} (hwall : P₀ x < 1) :
    let P_ret := convexRefresh α (convexRefresh α P₀)
    |P_ret x - P₀ x| = (1 - α ^ 2) * (1 - P₀ x) ∧
    (1 - α) * (1 - P₀ x) < |P_ret x - P₀ x| ∧
    0 < (1 - α) * (1 - P₀ x) := by
  dsimp only
  have h1a : 0 < 1 - α := by linarith
  have h1p : 0 < 1 - P₀ x := by linarith
  have h1a2 : 0 < 1 - α ^ 2 := by nlinarith
  have hdiff : convexRefresh α (convexRefresh α P₀) x - P₀ x = (1 - α ^ 2) * (1 - P₀ x) :=
    convexRefresh_twice_sub_self α P₀ x
  have hnn : 0 ≤ convexRefresh α (convexRefresh α P₀) x - P₀ x := by
    rw [hdiff]; exact mul_nonneg h1a2.le h1p.le
  have habs : |convexRefresh α (convexRefresh α P₀) x - P₀ x| = (1 - α ^ 2) * (1 - P₀ x) := by
    rw [abs_of_nonneg hnn, hdiff]
  have hstrict : (1 - α) * (1 - P₀ x) < (1 - α ^ 2) * (1 - P₀ x) := by
    have hlt : 1 - α < 1 - α ^ 2 := by nlinarith
    exact mul_lt_mul_of_pos_right hlt h1p
  exact ⟨habs, by rw [habs]; exact hstrict, mul_pos h1a h1p⟩

/-- **Single-Sheet False-Block Bleed Error (`1 → 0` Return):**
If cell `y` is open in Mode 0 (`P₀ y = 1`) but blocked in Mode 1 (`P_m1 y = p_wall₁ < 1`),
returning via `convexRefresh α` falsely suppresses Mode-0 passability with exact error
`|P_ret y - 1| = α * (1 - p_wall₁) > 0`. -/
theorem single_sheet_false_block_bleed_error {Pos : Type*} {α : ℝ}
    (hα0 : 0 < α) {P_m1 : Pos → ℝ} {y : Pos} (hwall1 : P_m1 y < 1) :
    |convexRefresh α P_m1 y - 1| = α * (1 - P_m1 y) ∧
    0 < |convexRefresh α P_m1 y - 1| := by
  have hdiff : convexRefresh α P_m1 y - 1 = -(α * (1 - P_m1 y)) := by
    unfold convexRefresh; ring
  have hpos : 0 < α * (1 - P_m1 y) := mul_pos hα0 (by linarith)
  have habs : |convexRefresh α P_m1 y - 1| = α * (1 - P_m1 y) := by
    rw [hdiff, abs_neg, abs_of_pos hpos]
  exact ⟨habs, by rw [habs]; exact hpos⟩

/-- **Static Single-Sheet Impossibility on Divergent Modes (`P₀ x ≠ P₁ x`):**
NO single scalar sheet `S : Pos → ℝ` can simultaneously match both modes at any switched cell
`x` (`P₀ x ≠ P₁ x`): the sum of errors across both modes is strictly bounded below by
`|P₀ x - P₁ x| > 0`. -/
theorem single_sheet_simultaneous_error_lower_bound {Pos : Type*}
    {mp : ModePassability Pos} {x : Pos} (hne : mp.P0 x ≠ mp.P1 x) (S : Pos → ℝ) :
    0 < |mp.P0 x - mp.P1 x| ∧
    |mp.P0 x - mp.P1 x| ≤ |S x - mp.P0 x| + |S x - mp.P1 x| := by
  have hpos : 0 < |mp.P0 x - mp.P1 x| := abs_pos.mpr (sub_ne_zero.mpr hne)
  have htri : |mp.P0 x - mp.P1 x| ≤ |mp.P0 x - S x| + |S x - mp.P1 x| :=
    abs_sub_le (mp.P0 x) (S x) (mp.P1 x)
  rw [abs_sub_comm (mp.P0 x) (S x)] at htri
  exact ⟨hpos, htri⟩

end SingleSheetObstruction

/-! ## Section 3: 2-Fiber Mode-Indexed State `(M₀, M₁)` & Exact Zero Round-Trip Holonomy -/

section TwoFiberElimination

/-- 2-fiber mode-indexed belief state `(mode, M₀, M₁)` with `mode : ZMod 2`. -/
structure TwoFiberState (Pos : Type*) where
  mode : ZMod 2
  M0 : Pos → ℝ
  M1 : Pos → ℝ

/-- Active passability sheet selected by `st.mode`. -/
def TwoFiberState.readActive {Pos : Type*} (st : TwoFiberState Pos) : Pos → ℝ :=
  if st.mode = 0 then st.M0 else st.M1

/-- Reversible mode switch `mode_id := 1 - mode_id` leaving both fibers `(M₀, M₁)` intact. -/
def TwoFiberState.toggleMode {Pos : Type*} (st : TwoFiberState Pos) : TwoFiberState Pos :=
  { st with mode := flipMode st.mode }

/-- Mode-local update modifying ONLY the currently active fiber `st.mode`. -/
def TwoFiberState.updateActive {Pos : Type*} (st : TwoFiberState Pos) (newSheet : Pos → ℝ) :
    TwoFiberState Pos :=
  if st.mode = 0 then { st with M0 := newSheet } else { st with M1 := newSheet }

theorem twoFiber_toggle_involutive {Pos : Type*} (st : TwoFiberState Pos) :
    st.toggleMode.toggleMode = st := by
  cases st with
  | mk mode M0 M1 =>
      simp [TwoFiberState.toggleMode, flipMode_involutive]

/-- **Exact Zero Round-Trip Holonomy Error for the 2-Fiber Mode-Indexed State (`0 → 1 → 0`):**
Starting in Mode `0` (`st.mode = 0`), toggling to Mode `1`, writing ANY Mode-1 passability map
`M₁'` to the active Mode-1 fiber, and toggling back to Mode `0` via `mode := 1 - mode`:
1. Restores `mode = 0` and preserves `M₀` identically (`0` round-trip error at EVERY cell `x`);
2. Retains the learned Mode-1 sheet `M₁'` with `0` error upon re-entering Mode `1`! -/
theorem twoFiber_roundtrip_zero_holonomy {Pos : Type*} (st : TwoFiberState Pos)
    (hmode0 : st.mode = 0) (M1' : Pos → ℝ) :
    let st_m1 := st.toggleMode.updateActive M1'
    let st_ret := st_m1.toggleMode
    st_ret.mode = 0 ∧
    st_ret.readActive = st.M0 ∧
    (∀ x : Pos, |st_ret.readActive x - st.readActive x| = 0) ∧
    st_ret.toggleMode.readActive = M1' ∧
    (∀ x : Pos, |st_ret.toggleMode.readActive x - M1' x| = 0) := by
  cases st with
  | mk mode M0 M1 =>
      dsimp only at hmode0
      subst hmode0
      have h10 : flipMode (0 : ZMod 2) ≠ 0 := by rw [flipMode_zero]; decide
      have hff : flipMode (flipMode (0 : ZMod 2)) = 0 := flipMode_involutive 0
      dsimp only [TwoFiberState.toggleMode, TwoFiberState.updateActive, TwoFiberState.readActive]
      simp [h10, hff]

/-- **Exact Zero Holonomy Across Arbitrary `2n`-Toggle Cycles:** -/
theorem twoFiber_even_cycle_zero_holonomy {Pos : Type*} (st : TwoFiberState Pos) (n : ℕ) :
    (TwoFiberState.toggleMode^[2 * n] st) = st ∧
    ∀ x : Pos, |(TwoFiberState.toggleMode^[2 * n] st).readActive x - st.readActive x| = 0 := by
  have hiter : TwoFiberState.toggleMode^[2 * n] st = st := by
    induction n with
    | zero => rfl
    | succ k ih =>
        have hstep : 2 * (k + 1) = 2 + 2 * k := by ring
        rw [hstep, Function.iterate_add_apply, ih]
        exact twoFiber_toggle_involutive st
  refine ⟨hiter, fun x => ?_⟩
  rw [hiter, sub_self, abs_zero]

/-- Differentiable soft 2-fiber blend `(1 - m_id) M₀ + m_id M₁`. -/
def softFiberBlend {Pos : Type*} (m_id : ℝ) (M0 M1 : Pos → ℝ) : Pos → ℝ :=
  fun x => (1 - m_id) * M0 x + m_id * M1 x

/-- **Exact Zero Round-Trip Holonomy for Soft Fiber Interpolation (`m_id ↦ 1 - m_id`):** -/
theorem softFiberBlend_roundtrip_zero_holonomy {Pos : Type*} (m_id : ℝ) (M0 M1 : Pos → ℝ) :
    softFiberBlend (1 - (1 - m_id)) M0 M1 = softFiberBlend m_id M0 M1 ∧
    softFiberBlend 0 M0 M1 = M0 ∧
    softFiberBlend 1 M0 M1 = M1 := by
  refine ⟨?_, ?_, ?_⟩
  · funext x; unfold softFiberBlend; ring
  · funext x; unfold softFiberBlend; ring
  · funext x; unfold softFiberBlend; ring

end TwoFiberElimination

/-! ## Section 4: Concrete `norm_num` Reversible Switch-Door Corridor Witness (`Fin 8`) -/

section SwitchDoorWitness

/-- Mode-0 passability on an 8-cell corridor: door at `x = 4` blocked (`1/8`), all others open (`1`). -/
noncomputable def corridorP0 : Fin 8 → ℝ :=
  fun x => if x = 4 then 1 / 8 else 1

/-- Mode-1 passability on an 8-cell corridor: door at `x = 1` blocked (`1/8`), `x = 4` open (`1`). -/
noncomputable def corridorP1 : Fin 8 → ℝ :=
  fun x => if x = 1 then 1 / 8 else 1

/-- **Concrete Switch-Door Holonomy Elimination Witness (`norm_num`):**
With `α = 1/2`, `p_wall = 1/8` on `Fin 8`:
1. Modes genuinely differ at both doors (`corridorP0 4 ≠ corridorP1 4`, `corridorP0 1 ≠ corridorP1 1`);
2. Single-sheet convex refresh across `0 → 1 → 0` (learning Mode-1 wall `1/8` at `x = 1` while
   leaving `x = 4` refreshed) incurs exact wall-retention error `21 / 32 ≥ 7 / 16 > 0` at `x = 4`
   AND exact false-block error `7 / 16 > 0` at `x = 1`;
3. The 2-fiber state `(M₀ = corridorP0, M₁ = 1)` toggled by `mode := 1 - mode` in `ZMod 2` and
   updated to `corridorP1` in Mode 1 achieves exact `0` error at BOTH `x = 4` and `x = 1` in
   Mode 0 AND exact `0` error across all cells upon re-entering Mode 1! -/
theorem switch_door_holonomy_witness :
    corridorP0 4 ≠ corridorP1 4 ∧
    corridorP0 1 ≠ corridorP1 1 ∧
    (let P_m1_raw := convexRefresh (1 / 2) corridorP0
     let P_m1 : Fin 8 → ℝ := fun x => if x = 1 then 1 / 8 else P_m1_raw x
     let P_ret := convexRefresh (1 / 2) P_m1
     |P_ret 4 - corridorP0 4| = 21 / 32 ∧
     (1 - (1 : ℝ) / 2) * (1 - corridorP0 4) ≤ |P_ret 4 - corridorP0 4| ∧
     |P_ret 1 - corridorP0 1| = 7 / 16) ∧
    (let st0 : TwoFiberState (Fin 8) := ⟨0, corridorP0, fun _ => 1⟩
     let st_ret := (st0.toggleMode.updateActive corridorP1).toggleMode
     |st_ret.readActive 4 - corridorP0 4| = 0 ∧
     |st_ret.readActive 1 - corridorP0 1| = 0 ∧
     |st_ret.toggleMode.readActive 1 - corridorP1 1| = 0) := by
  have h41 : (4 : Fin 8) ≠ 1 := by decide
  have hne4 : corridorP0 4 ≠ corridorP1 4 := by
    simp [corridorP0, corridorP1, h41]
  have hne1 : corridorP0 1 ≠ corridorP1 1 := by
    simp [corridorP0, corridorP1, h41.symm]
  refine ⟨hne4, hne1, ?_, ?_⟩
  · dsimp only
    have h4 : |convexRefresh (1 / 2) (fun x : Fin 8 => if x = 1 then (1 : ℝ) / 8 else
        convexRefresh (1 / 2) corridorP0 x) 4 - corridorP0 4| = 21 / 32 := by
      simp [convexRefresh, corridorP0, h41]
      norm_num
    have h1 : |convexRefresh (1 / 2) (fun x : Fin 8 => if x = 1 then (1 : ℝ) / 8 else
        convexRefresh (1 / 2) corridorP0 x) 1 - corridorP0 1| = 7 / 16 := by
      simp [convexRefresh, corridorP0, h41.symm]
      norm_num
    refine ⟨h4, ?_, h1⟩
    rw [h4]
    simp [corridorP0]
    norm_num
  · dsimp only
    have hrt := twoFiber_roundtrip_zero_holonomy (⟨0, corridorP0, fun _ => 1⟩ : TwoFiberState (Fin 8))
      rfl corridorP1
    dsimp only at hrt
    refine ⟨?_, ?_, hrt.2.2.2.2 1⟩
    · simpa [TwoFiberState.readActive] using hrt.2.2.1 4
    · simpa [TwoFiberState.readActive] using hrt.2.2.1 1

end SwitchDoorWitness

end AtlasWhitebox.Hodge.ModeFiberHolonomyElimination
