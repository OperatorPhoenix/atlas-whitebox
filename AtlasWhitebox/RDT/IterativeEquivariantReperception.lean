import Mathlib

set_option linter.all false

/-!
# Iterative `S_k`-Equivariant Canvas Re-Perception: Zero-Perturbation Lift, Arbitrary-Depth Equivariance & Strict Depth-1 / Depth-2 / Depth-3 Separation

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent — zero organism imports) formalization of sequential `Equiv.Perm`
(`S_k`)-equivariant canvas updates `Z_{ℓ} = clip(Z_{ℓ-1} + T(Z_{ℓ-1}) W_ℓ, 0, 1)`:
1. **(a) Zero-Perturbation Witness Lift (`M5 = 0`):** `reperceptStep_zero_weight`,
   `reperceptStep_zero_weight_of_in_unit`, `reperceptStack_append_zero_exact_lift`.
2. **(b) Arbitrary-Depth `S_k` Equivariance:** `reperceptStep_equivariant`,
   `reperceptStack_equivariant` (by induction on depth `d = Ws.length`), and
   `univReperceptOp_equivariant`.
3. **(c) Strict Depth-1 ⊊ Depth-2 ⊊ Depth-3 Separation (`witnessGrid` on `Fin 6 × Fin 6`):**
   `depth1_cannot_separate_true_from_distractor_ray`, `depth2_solves_denoised_ray`,
   `depth2_cannot_solve_three_stage_bridge`, `depth3_solves_three_stage_bridge`,
   `iterative_reperception_depth_hierarchy`.

Extent: pure `NO DATA` / `law`.
-/

namespace AtlasWhitebox.RDT.IterativeEquivariantReperception

set_option autoImplicit false

open scoped BigOperators Classical
open Finset

/-! ## Section 1: Unit-Interval Clip, `S_k` Action & Sequential Re-Perception Stack -/

section CanvasStack

abbrev Canvas (Pos : Type*) (k : ℕ) := Pos → Fin k → ℝ
abbrev FeatBank (Pos : Type*) (k F : ℕ) := Pos → Fin k → Fin F → ℝ

noncomputable def clip01 (x : ℝ) : ℝ := min 1 (max 0 x)
noncomputable def clipCanvas {Pos : Type*} {k : ℕ} (Z : Canvas Pos k) : Canvas Pos k :=
  fun p c => clip01 (Z p c)
def permCanvas {Pos : Type*} {k : ℕ} (σ : Equiv.Perm (Fin k)) (Z : Canvas Pos k) : Canvas Pos k :=
  fun p c => Z p (σ.symm c)
def permFeat {Pos : Type*} {k F : ℕ} (σ : Equiv.Perm (Fin k)) (Φ : FeatBank Pos k F) :
    FeatBank Pos k F := fun p c f => Φ p (σ.symm c) f
def CanvasEquivariant {Pos : Type*} {k : ℕ} (op : Canvas Pos k → Canvas Pos k) : Prop :=
  ∀ (σ : Equiv.Perm (Fin k)) (Z : Canvas Pos k), op (permCanvas σ Z) = permCanvas σ (op Z)
def FeatEquivariant {Pos : Type*} {k F : ℕ} (T : Canvas Pos k → FeatBank Pos k F) : Prop :=
  ∀ (σ : Equiv.Perm (Fin k)) (Z : Canvas Pos k), T (permCanvas σ Z) = permFeat σ (T Z)
def applyReadout {Pos : Type*} {k F : ℕ} (Φ : FeatBank Pos k F) (W : Fin F → ℝ) : Canvas Pos k :=
  fun p c => ∑ f : Fin F, Φ p c f * W f
noncomputable def reperceptStep {Pos : Type*} {k F : ℕ} (T : Canvas Pos k → FeatBank Pos k F)
    (W : Fin F → ℝ) (Z : Canvas Pos k) : Canvas Pos k :=
  fun p c => clip01 (Z p c + applyReadout (T Z) W p c)
noncomputable def reperceptStack {Pos : Type*} {k F : ℕ} (T : Canvas Pos k → FeatBank Pos k F) :
    List (Fin F → ℝ) → Canvas Pos k → Canvas Pos k
  | [], Z => Z
  | W :: rest, Z => reperceptStack T rest (reperceptStep T W Z)

theorem clip01_mem_Icc (x : ℝ) : 0 ≤ clip01 x ∧ clip01 x ≤ 1 :=
  ⟨le_min (by norm_num) (le_max_left 0 x), min_le_left 1 _⟩
theorem clip01_eq_self {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : clip01 x = x := by
  unfold clip01; rw [max_eq_right h0, min_eq_right h1]
theorem clip01_eq_zero_iff {x : ℝ} : clip01 x = 0 ↔ x ≤ 0 := by
  unfold clip01; constructor
  · intro h; by_contra hlt; push Not at hlt
    have hpos : 0 < min 1 (max 0 x) := lt_min (by norm_num) (lt_max_of_lt_right hlt); linarith
  · intro hx; rw [max_eq_left hx, min_eq_right (by norm_num)]
theorem clip01_lt_one_of_lt {x : ℝ} (hx : x < 1) : clip01 x < 1 :=
  lt_of_le_of_lt (min_le_right 1 _) (max_lt (by norm_num) hx)
theorem permCanvas_one {Pos : Type*} {k : ℕ} (Z : Canvas Pos k) :
    permCanvas (1 : Equiv.Perm (Fin k)) Z = Z := rfl
theorem permCanvas_mul {Pos : Type*} {k : ℕ} (σ τ : Equiv.Perm (Fin k)) (Z : Canvas Pos k) :
    permCanvas (σ * τ) Z = permCanvas σ (permCanvas τ Z) := rfl
theorem reperceptStack_append {Pos : Type*} {k F : ℕ} (T : Canvas Pos k → FeatBank Pos k F)
    (Ws₁ Ws₂ : List (Fin F → ℝ)) (Z : Canvas Pos k) :
    reperceptStack T (Ws₁ ++ Ws₂) Z = reperceptStack T Ws₂ (reperceptStack T Ws₁ Z) := by
  induction Ws₁ generalizing Z with
  | nil => rfl
  | cons W rest ih => simp only [List.cons_append, reperceptStack]; exact ih (reperceptStep T W Z)
end CanvasStack

/-! ## Section 2: Zero-Perturbation Witness Lift (`M5 = 0`) & Arbitrary-Depth `S_k` Equivariance -/

section LiftAndEquivariance
/-- **(a) Exact Zero-Perturbation Step Lift:** `W = 0 ⇒ Z_ℓ = clip(Z_{ℓ-1}, 0, 1)`. -/
theorem reperceptStep_zero_weight {Pos : Type*} {k F : ℕ}
    (T : Canvas Pos k → FeatBank Pos k F) (Z : Canvas Pos k) :
    reperceptStep T 0 Z = clipCanvas Z := by
  funext p c; simp [reperceptStep, applyReadout, clipCanvas]
theorem reperceptStep_zero_weight_of_in_unit {Pos : Type*} {k F : ℕ}
    (T : Canvas Pos k → FeatBank Pos k F) {Z : Canvas Pos k}
    (hunit : ∀ p c, 0 ≤ Z p c ∧ Z p c ≤ 1) : reperceptStep T 0 Z = Z := by
  rw [reperceptStep_zero_weight]; funext p c; exact clip01_eq_self (hunit p c).1 (hunit p c).2
theorem reperceptStack_mem_Icc_of_nonempty {Pos : Type*} {k F : ℕ}
    (T : Canvas Pos k → FeatBank Pos k F) {Ws : List (Fin F → ℝ)} (hne : Ws ≠ [])
    (Z : Canvas Pos k) (p : Pos) (c : Fin k) :
    0 ≤ reperceptStack T Ws Z p c ∧ reperceptStack T Ws Z p c ≤ 1 := by
  induction Ws generalizing Z with
  | nil => exact absurd rfl hne
  | cons W rest ih =>
      cases rest with
      | nil => exact clip01_mem_Icc _
      | cons W' rest' => exact ih (List.cons_ne_nil W' rest') (reperceptStep T W Z)
/-- **Exact `M5 = 0` Layer-Addition Witness Lift:** appending a zero layer to ANY nonempty stack
leaves the canvas identically unchanged. -/
theorem reperceptStack_append_zero_exact_lift {Pos : Type*} {k F : ℕ}
    (T : Canvas Pos k → FeatBank Pos k F) {Ws : List (Fin F → ℝ)} (hne : Ws ≠ [])
    (Z : Canvas Pos k) : reperceptStack T (Ws ++ [0]) Z = reperceptStack T Ws Z := by
  rw [reperceptStack_append]; simp only [reperceptStack]
  exact reperceptStep_zero_weight_of_in_unit T (reperceptStack_mem_Icc_of_nonempty T hne Z)
theorem reperceptStep_equivariant {Pos : Type*} {k F : ℕ}
    {T : Canvas Pos k → FeatBank Pos k F} (hT : FeatEquivariant T) (W : Fin F → ℝ) :
    CanvasEquivariant (reperceptStep T W) := by
  intro σ Z; funext p c; simp only [reperceptStep, permCanvas, applyReadout, hT σ Z, permFeat]
/-- **(b) Arbitrary-Depth `S_k` Equivariance Preservation (by Induction on Depth `d`):** -/
theorem reperceptStack_equivariant {Pos : Type*} {k F : ℕ}
    {T : Canvas Pos k → FeatBank Pos k F} (hT : FeatEquivariant T) (Ws : List (Fin F → ℝ)) :
    CanvasEquivariant (reperceptStack T Ws) := by
  induction Ws with
  | nil => intro σ Z; rfl
  | cons W rest ih =>
      intro σ Z; simp only [reperceptStack]
      rw [reperceptStep_equivariant hT W σ Z, ih σ (reperceptStep T W Z)]
end LiftAndEquivariance

/-! ## Section 3: Universal `S_k`-Equivariant Discrete Relational Operator -/

section UniversalGridOperator
def IsAdj4 {H W : ℕ} (p q : Fin H × Fin W) : Prop :=
  (p.1 = q.1 ∧ (p.2.1 + 1 = q.2.1 ∨ q.2.1 + 1 = p.2.1)) ∨
  (p.2 = q.2 ∧ (p.1.1 + 1 = q.1.1 ∨ q.1.1 + 1 = p.1.1))
def IsActive {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) (p : Fin H × Fin W) (c : Fin k) : Prop :=
  (1 : ℝ) / 2 < Z p c
def IsBackground {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) (p : Fin H × Fin W) : Prop :=
  ∀ c : Fin k, Z p c ≤ (1 : ℝ) / 2
def HasNbr4 {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) (p : Fin H × Fin W) (c : Fin k) : Prop :=
  ∃ q : Fin H × Fin W, IsAdj4 p q ∧ IsActive Z q c
def HasCollinearPair {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) (p : Fin H × Fin W)
    (c : Fin k) : Prop :=
  (∃ r₁ r₂ : Fin H, r₁ < p.1 ∧ p.1 < r₂ ∧ IsActive Z (r₁, p.2) c ∧ IsActive Z (r₂, p.2) c) ∨
  (∃ c₁ c₂ : Fin W, c₁ < p.2 ∧ p.2 < c₂ ∧ IsActive Z (p.1, c₁) c ∧ IsActive Z (p.1, c₂) c)
/-- Universal 3-channel `S_k`-equivariant feature bank `[presence, nonIso, rayFill]`. -/
noncomputable def univReperceptOp {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) :
    FeatBank (Fin H × Fin W) k 3 :=
  fun p c f => match f with
    | ⟨0, _⟩ => if IsActive Z p c then 1 else 0
    | ⟨1, _⟩ => if IsActive Z p c ∧ HasNbr4 Z p c then 1 else 0
    | ⟨2, _⟩ => if IsBackground Z p ∧ HasCollinearPair Z p c then 1 else 0
lemma isBackground_permCanvas_iff {H W k : ℕ} (σ : Equiv.Perm (Fin k))
    (Z : Canvas (Fin H × Fin W) k) (p : Fin H × Fin W) :
    IsBackground (permCanvas σ Z) p ↔ IsBackground Z p :=
  ⟨fun h c => by simpa [permCanvas] using h (σ c), fun h c => h (σ.symm c)⟩
theorem univReperceptOp_equivariant {H W k : ℕ} :
    FeatEquivariant (univReperceptOp (H := H) (W := W) (k := k)) := by
  intro σ Z; funext p c f; fin_cases f
  · simp [univReperceptOp, permFeat, permCanvas, IsActive]
  · simp [univReperceptOp, permFeat, permCanvas, IsActive, HasNbr4]
  · simp [univReperceptOp, permFeat, permCanvas, IsActive, HasCollinearPair,
      isBackground_permCanvas_iff]
private lemma applyReadout_univ {H W k : ℕ} (Z : Canvas (Fin H × Fin W) k) (w : Fin 3 → ℝ)
    (p : Fin H × Fin W) (c : Fin k) :
    applyReadout (univReperceptOp Z) w p c =
      (if IsActive Z p c then w 0 else 0) +
      (if IsActive Z p c ∧ HasNbr4 Z p c then w 1 else 0) +
      (if IsBackground Z p ∧ HasCollinearPair Z p c then w 2 else 0) := by
  unfold applyReadout; rw [Fin.sum_univ_three]; simp [univReperceptOp]
end UniversalGridOperator

/-! ## Section 4: Explicit `6 × 6` Strict Depth-1 ⊊ Depth-2 ⊊ Depth-3 Separation Witness -/

section StrictDepthSeparation

def isWitnessCore (p : Fin 6 × Fin 6) : Bool :=
  ((p.1 == 0 || p.1 == 3) && (p.2 == 0 || p.2 == 1 || p.2 == 3 || p.2 == 4))
def isWitnessSpeck (p : Fin 6 × Fin 6) : Bool := p.1 == 5 && p.2 == 4
noncomputable def witnessGrid : Canvas (Fin 6 × Fin 6) 2 :=
  fun p c => if c = 0 ∧ (isWitnessCore p || isWitnessSpeck p) then 1 else 0
def wDenoise : Fin 3 → ℝ | ⟨0, _⟩ => -1 | ⟨1, _⟩ => 1 | ⟨2, _⟩ => 0
def wRay : Fin 3 → ℝ | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 0 | ⟨2, _⟩ => 1

private lemma witness_isActive_iff (p : Fin 6 × Fin 6) (c : Fin 2) :
    IsActive witnessGrid p c ↔ c = 0 ∧ (isWitnessCore p = true ∨ isWitnessSpeck p = true) := by
  unfold IsActive witnessGrid
  by_cases h : c = 0 ∧ (isWitnessCore p || isWitnessSpeck p) = true
  · rw [if_pos h]
    simp only [Bool.or_eq_true] at h
    exact ⟨fun _ => h, fun _ => by norm_num⟩
  · rw [if_neg h]
    simp only [Bool.or_eq_true] at h
    exact ⟨fun h0 => by norm_num at h0, fun h1 => absurd h1 h⟩

private lemma witness_hasNbr4_of_core {p : Fin 6 × Fin 6} (hp : isWitnessCore p = true) :
    HasNbr4 witnessGrid p 0 := by
  rcases p with ⟨r, col⟩
  have hsplit : (r = 0 ∨ r = 3) ∧ (((col = 0 ∨ col = 1) ∨ col = 3) ∨ col = 4) := by
    simpa [isWitnessCore, Bool.and_eq_true, Bool.or_eq_true] using hp
  rcases hsplit with ⟨hr | hr, ((hc | hc) | hc) | hc⟩ <;> subst hr <;> subst hc <;>
    first
    | exact ⟨(0, 1), Or.inl ⟨rfl, Or.inl rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(0, 0), Or.inl ⟨rfl, Or.inr rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(0, 4), Or.inl ⟨rfl, Or.inl rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(0, 3), Or.inl ⟨rfl, Or.inr rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(3, 1), Or.inl ⟨rfl, Or.inl rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(3, 0), Or.inl ⟨rfl, Or.inr rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(3, 4), Or.inl ⟨rfl, Or.inl rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩
    | exact ⟨(3, 3), Or.inl ⟨rfl, Or.inr rfl⟩, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩

private lemma witness_not_hasNbr4_speck : ¬ HasNbr4 witnessGrid (5, 4) 0 := by
  rintro ⟨⟨r, col⟩, hadj, hact⟩; rw [witness_isActive_iff] at hact
  fin_cases r <;> fin_cases col <;> simp [IsAdj4, isWitnessCore, isWitnessSpeck] at hadj hact

private lemma witness_step1_denoise (p : Fin 6 × Fin 6) (c : Fin 2) :
    reperceptStep univReperceptOp wDenoise witnessGrid p c =
      if c = 0 ∧ isWitnessCore p = true then 1 else 0 := by
  unfold reperceptStep; rw [applyReadout_univ]
  by_cases hc : c = 0
  · subst hc; by_cases hcore : isWitnessCore p = true
    · have hact := (witness_isActive_iff p 0).mpr ⟨rfl, Or.inl hcore⟩
      have hnbr := witness_hasNbr4_of_core hcore
      simp [wDenoise, witnessGrid, hact, hnbr, hcore, clip01]
    · by_cases hsp : isWitnessSpeck p = true
      · have hp : p = (5, 4) := by
          rcases p with ⟨r, col⟩; have h1 : r = 5 ∧ col = 4 := by simpa [isWitnessSpeck] using hsp
          exact Prod.ext h1.1 h1.2
        subst hp; have hact := (witness_isActive_iff (5, 4) 0).mpr ⟨rfl, Or.inr rfl⟩
        simp [wDenoise, witnessGrid, isWitnessSpeck, hact, witness_not_hasNbr4_speck, hcore, clip01]
      · have hna : ¬ IsActive witnessGrid p 0 := by rw [witness_isActive_iff]; simp [hcore, hsp]
        simp [wDenoise, witnessGrid, hna, hcore, hsp, clip01]
  · have hna : ¬ IsActive witnessGrid p c := by rw [witness_isActive_iff]; simp [hc]
    simp [wDenoise, witnessGrid, hna, hc, clip01]

private lemma witness_bg_of_empty {p : Fin 6 × Fin 6}
    (hc : isWitnessCore p = false) (hs : isWitnessSpeck p = false) : IsBackground witnessGrid p := by
  intro c; simp [witnessGrid, hc, hs]

private lemma witness_col02 : HasCollinearPair witnessGrid (0, 2) 0 :=
  Or.inr ⟨1, 3, by decide, by decide, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩,
    (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩⟩

private lemma witness_col44 : HasCollinearPair witnessGrid (4, 4) 0 :=
  Or.inl ⟨3, 5, by decide, by decide, (witness_isActive_iff _ _).mpr ⟨rfl, Or.inl rfl⟩,
    (witness_isActive_iff _ _).mpr ⟨rfl, Or.inr rfl⟩⟩

/-- **Depth-1 Impossibility Under Same-Color Distractor Speck:** -/
theorem depth1_cannot_separate_true_from_distractor_ray (W₁ : Fin 3 → ℝ) :
    reperceptStep univReperceptOp W₁ witnessGrid (0, 2) 0 =
      reperceptStep univReperceptOp W₁ witnessGrid (4, 4) 0 := by
  unfold reperceptStep; rw [applyReadout_univ, applyReadout_univ]
  have hna02 : ¬ IsActive witnessGrid (0, 2) 0 := by rw [witness_isActive_iff]; simp [isWitnessCore, isWitnessSpeck]
  have hna44 : ¬ IsActive witnessGrid (4, 4) 0 := by rw [witness_isActive_iff]; simp [isWitnessCore, isWitnessSpeck]
  have hbg02 : IsBackground witnessGrid (0, 2) := witness_bg_of_empty (p := (0, 2)) rfl rfl
  have hbg44 : IsBackground witnessGrid (4, 4) := witness_bg_of_empty (p := (4, 4)) rfl rfl
  simp [witnessGrid, isWitnessCore, isWitnessSpeck, hna02, hna44, hbg02, hbg44,
    witness_col02, witness_col44]

/-- **Depth-2 Realizability of Denoised Horizontal Ray:** -/
theorem depth2_solves_denoised_ray :
    let Z₂ := reperceptStack univReperceptOp [wDenoise, wRay] witnessGrid
    Z₂ (0, 2) 0 = 1 ∧ Z₂ (3, 2) 0 = 1 ∧ Z₂ (0, 0) 0 = 1 ∧
    Z₂ (4, 4) 0 = 0 ∧ Z₂ (5, 4) 0 = 0 ∧ Z₂ (1, 2) 0 = 0 := by
  dsimp only [reperceptStack]; set Z₁ := reperceptStep univReperceptOp wDenoise witnessGrid
  have hZ₁ : ∀ p c, Z₁ p c = if c = 0 ∧ isWitnessCore p = true then 1 else 0 := witness_step1_denoise
  have hact1 : ∀ p c, IsActive Z₁ p c ↔ c = 0 ∧ isWitnessCore p = true := fun p c => by
    unfold IsActive; rw [hZ₁]; split_ifs with h <;> norm_num [h]
  have hbg1 : ∀ p, IsBackground Z₁ p ↔ isWitnessCore p = false := fun p =>
    ⟨fun h => by have h0 := h 0; rw [hZ₁] at h0; cases hc : isWitnessCore p <;> [rfl; (simp [hc] at h0; linarith)],
     fun hf c => by rw [hZ₁]; simp [hf]⟩
  have hstep2 : ∀ p, reperceptStep univReperceptOp wRay Z₁ p 0 =
      clip01 (Z₁ p 0 + if IsBackground Z₁ p ∧ HasCollinearPair Z₁ p 0 then 1 else 0) := fun p => by
    unfold reperceptStep; rw [applyReadout_univ]; simp [wRay]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hstep2, hZ₁]; have hc : HasCollinearPair Z₁ (0, 2) 0 :=
      Or.inr ⟨1, 3, by decide, by decide, (hact1 _ _).mpr ⟨rfl, rfl⟩, (hact1 _ _).mpr ⟨rfl, rfl⟩⟩
    simp [isWitnessCore, (hbg1 (0, 2)).mpr rfl, hc, clip01]
  · rw [hstep2, hZ₁]; have hc : HasCollinearPair Z₁ (3, 2) 0 :=
      Or.inr ⟨1, 3, by decide, by decide, (hact1 _ _).mpr ⟨rfl, rfl⟩, (hact1 _ _).mpr ⟨rfl, rfl⟩⟩
    simp [isWitnessCore, (hbg1 (3, 2)).mpr rfl, hc, clip01]
  · rw [hstep2, hZ₁]; have hnbg : ¬ IsBackground Z₁ (0, 0) := by rw [hbg1]; simp [isWitnessCore]
    simp [isWitnessCore, hnbg, clip01]
  · rw [hstep2, hZ₁]
    have hnc : ¬ HasCollinearPair Z₁ (4, 4) 0 := by
      rintro (⟨_, r₂, _, h2, _, ha⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · rw [hact1] at ha; fin_cases r₂ <;> simp [isWitnessCore] at h2 ha
      · rw [hact1] at ha; fin_cases c₁ <;> simp [isWitnessCore] at ha
    simp [isWitnessCore, hnc, clip01]
  · rw [hstep2, hZ₁]
    have hnc : ¬ HasCollinearPair Z₁ (5, 4) 0 := by
      rintro (⟨_, r₂, _, h2, _, _⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · fin_cases r₂ <;> simp at h2
      · rw [hact1] at ha; fin_cases c₁ <;> simp [isWitnessCore] at ha
    simp [isWitnessCore, hnc, clip01]
  · rw [hstep2, hZ₁]
    have hnc : ¬ HasCollinearPair Z₁ (1, 2) 0 := by
      rintro (⟨r₁, _, _, _, ha, _⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · rw [hact1] at ha; fin_cases r₁ <;> simp [isWitnessCore] at ha
      · rw [hact1] at ha; fin_cases c₁ <;> simp [isWitnessCore] at ha
    simp [isWitnessCore, hnc, clip01]

/-- **Depth-2 Impossibility on the 3-Stage Vertical Bridge (`denoise → H-ray → V-bridge`):** -/
theorem depth2_cannot_solve_three_stage_bridge (W₁ W₂ : Fin 3 → ℝ) :
    let Z₂ := reperceptStack univReperceptOp [W₁, W₂] witnessGrid
    ¬ (Z₂ (1, 2) 0 = 1 ∧ Z₂ (0, 0) 0 = 1 ∧ Z₂ (4, 4) 0 = 0) := by
  dsimp only [reperceptStack]; rintro ⟨h12, h00, h44⟩
  set Z₁ := reperceptStep univReperceptOp W₁ witnessGrid
  set u : ℝ := clip01 (1 + W₁ 0 + W₁ 1); set v : ℝ := clip01 (W₁ 2)
  have hZ₁_core : ∀ {p : Fin 6 × Fin 6}, isWitnessCore p = true → Z₁ p 0 = u := fun {p} hp => by
    have hact := (witness_isActive_iff p 0).mpr ⟨rfl, Or.inl hp⟩
    have hnbr := witness_hasNbr4_of_core hp
    have hnbg : ¬ IsBackground witnessGrid p := fun h => by have h0 := h 0; simp [witnessGrid, hp] at h0; linarith
    simp only [Z₁, reperceptStep, applyReadout_univ, witnessGrid, hp, hact, hnbr, hnbg, u]; simp [add_assoc]
  have hZ₁_44 : Z₁ (4, 4) 0 = v := by
    have hna : ¬ IsActive witnessGrid (4, 4) 0 := by rw [witness_isActive_iff]; simp [isWitnessCore, isWitnessSpeck]
    have hbg44 : IsBackground witnessGrid (4, 4) := witness_bg_of_empty (p := (4, 4)) rfl rfl
    simp [Z₁, reperceptStep, applyReadout_univ, witnessGrid, isWitnessCore, isWitnessSpeck,
      hna, hbg44, witness_col44, v]
  have hZ₁_empty : ∀ {p : Fin 6 × Fin 6},
      isWitnessCore p = false → isWitnessSpeck p = false → Z₁ p 0 = 0 ∨ Z₁ p 0 = v := fun {p} hc hs => by
    have hna : ¬ IsActive witnessGrid p 0 := by rw [witness_isActive_iff]; simp [hc, hs]
    by_cases hbc : IsBackground witnessGrid p ∧ HasCollinearPair witnessGrid p 0
    · right; simp [Z₁, reperceptStep, applyReadout_univ, witnessGrid, hc, hs, hna, hbc, v]
    · left; simp [Z₁, reperceptStep, applyReadout_univ, witnessGrid, hc, hs, hna, hbc, clip01]
  rcases le_or_gt v ((1 : ℝ) / 2) with hv_le | hv_gt
  · have hZ₁_12 : Z₁ (1, 2) 0 = 0 := by
      have hna : ¬ IsActive witnessGrid (1, 2) 0 := by rw [witness_isActive_iff]; simp [isWitnessCore, isWitnessSpeck]
      have hnc : ¬ HasCollinearPair witnessGrid (1, 2) 0 := by
        rintro (⟨r₁, _, _, _, ha, _⟩ | ⟨c₁, _, _, _, ha, _⟩)
        · rw [witness_isActive_iff] at ha; fin_cases r₁ <;> simp [isWitnessCore, isWitnessSpeck] at ha
        · rw [witness_isActive_iff] at ha; fin_cases c₁ <;> simp [isWitnessCore, isWitnessSpeck] at ha
      simp [Z₁, reperceptStep, applyReadout_univ, witnessGrid, isWitnessCore, isWitnessSpeck, hna, hnc, clip01]
    have hrow1_col2 : ∀ p : Fin 6 × Fin 6, (p.1 = 1 ∨ p.2 = 2) → ¬ IsActive Z₁ p 0 := fun ⟨r, col⟩ hp hact => by
      have hc : isWitnessCore (r, col) = false := by fin_cases r <;> fin_cases col <;> simp [isWitnessCore] at hp ⊢
      have hs : isWitnessSpeck (r, col) = false := by fin_cases r <;> fin_cases col <;> simp [isWitnessSpeck] at hp ⊢
      rcases hZ₁_empty hc hs with h0 | hv <;> (unfold IsActive at hact; linarith)
    have hna12 := hrow1_col2 (1, 2) (Or.inl rfl)
    have hnc12 : ¬ HasCollinearPair Z₁ (1, 2) 0 := by
      rintro (⟨r₁, _, _, _, ha, _⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · exact hrow1_col2 (r₁, 2) (Or.inr rfl) ha
      · exact hrow1_col2 (1, c₁) (Or.inl rfl) ha
    have hval : reperceptStep univReperceptOp W₂ Z₁ (1, 2) 0 = 0 := by
      simp [reperceptStep, applyReadout_univ, hZ₁_12, hna12, hnc12, clip01]
    rw [hval] at h12; norm_num at h12
  · have hZ₁_00 : Z₁ (0, 0) 0 = u := hZ₁_core rfl
    rcases le_or_gt u ((1 : ℝ) / 2) with hu_le | hu_gt
    · have hna00 : ¬ IsActive Z₁ (0, 0) 0 := by unfold IsActive; linarith
      have hnc00 : ¬ HasCollinearPair Z₁ (0, 0) 0 := by
        rintro (⟨r₁, _, hlt, _, _, _⟩ | ⟨c₁, _, hlt, _, _, _⟩)
        · fin_cases r₁ <;> simp at hlt
        · fin_cases c₁ <;> simp at hlt
      have hlt1 : reperceptStep univReperceptOp W₂ Z₁ (0, 0) 0 < 1 := by
        simp only [reperceptStep, applyReadout_univ, hZ₁_00, hna00, hnc00]
        simpa using clip01_lt_one_of_lt (by linarith : u < 1)
      linarith
    · have hact00 : IsActive Z₁ (0, 0) 0 := by unfold IsActive; linarith
      have hact44 : IsActive Z₁ (4, 4) 0 := by unfold IsActive; linarith
      have hnbr00 : HasNbr4 Z₁ (0, 0) 0 :=
        ⟨(0, 1), Or.inl ⟨rfl, Or.inl rfl⟩, by unfold IsActive; rw [hZ₁_core rfl]; exact hu_gt⟩
      have hnbr44 : HasNbr4 Z₁ (4, 4) 0 :=
        ⟨(3, 4), Or.inr ⟨rfl, Or.inr rfl⟩, by unfold IsActive; rw [hZ₁_core rfl]; exact hu_gt⟩
      have hnbg00 : ¬ IsBackground Z₁ (0, 0) := fun h => by have := h 0; linarith
      have hnbg44 : ¬ IsBackground Z₁ (4, 4) := fun h => by have := h 0; linarith
      have h44' : clip01 (v + (W₂ 0 + W₂ 1)) = 0 := by
        simpa [reperceptStep, applyReadout_univ, hZ₁_44, hact44, hnbr44, hnbg44] using h44
      have hvΔ : v + (W₂ 0 + W₂ 1) ≤ 0 := clip01_eq_zero_iff.mp h44'
      have hu_le1 : u ≤ 1 := (clip01_mem_Icc _).2
      have h00_lt : reperceptStep univReperceptOp W₂ Z₁ (0, 0) 0 < 1 := by
        simpa [reperceptStep, applyReadout_univ, hZ₁_00, hact00, hnbr00, hnbg00] using
          clip01_lt_one_of_lt (by linarith : u + (W₂ 0 + W₂ 1) < 1)
      linarith

/-- **Depth-3 Realizability of `denoise → H-ray → V-bridge`:** -/
theorem depth3_solves_three_stage_bridge :
    let Z₃ := reperceptStack univReperceptOp [wDenoise, wRay, wRay] witnessGrid
    Z₃ (1, 2) 0 = 1 ∧ Z₃ (0, 0) 0 = 1 ∧ Z₃ (0, 2) 0 = 1 ∧
    Z₃ (4, 4) 0 = 0 ∧ Z₃ (5, 4) 0 = 0 := by
  dsimp only [reperceptStack]
  set Z₁ := reperceptStep univReperceptOp wDenoise witnessGrid
  set Z₂ := reperceptStep univReperceptOp wRay Z₁
  have hZ₂_pts : Z₂ (0, 2) 0 = 1 ∧ Z₂ (3, 2) 0 = 1 ∧ Z₂ (0, 0) 0 = 1 ∧
      Z₂ (4, 4) 0 = 0 ∧ Z₂ (5, 4) 0 = 0 ∧ Z₂ (1, 2) 0 = 0 := depth2_solves_denoised_ray
  have hZ₁ : ∀ p c, Z₁ p c = if c = 0 ∧ isWitnessCore p = true then 1 else 0 := witness_step1_denoise
  have hZ₂_c1 : ∀ p : Fin 6 × Fin 6, Z₂ p 1 = 0 := fun p => by
    have hnc : ¬ HasCollinearPair Z₁ p 1 := by
      rintro (⟨_, _, _, _, ha, _⟩ | ⟨_, _, _, _, ha, _⟩) <;> (unfold IsActive at ha; simp [hZ₁] at ha; linarith)
    simp [Z₂, reperceptStep, applyReadout_univ, wRay, hZ₁, hnc, clip01]
  have hZ₂_row45 : ∀ p : Fin 6 × Fin 6, 4 ≤ p.1.1 → Z₂ p 0 = 0 := fun ⟨r, col⟩ hr => by
    have hcf : isWitnessCore (r, col) = false := by fin_cases r <;> fin_cases col <;> simp [isWitnessCore] at hr ⊢
    have hnc : ¬ HasCollinearPair Z₁ (r, col) 0 := by
      rintro (⟨_, r₂, _, hlt, _, ha⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · unfold IsActive at ha; rw [hZ₁] at ha; fin_cases r <;> fin_cases r₂ <;> (simp [isWitnessCore] at hr hlt ha; try norm_num at ha)
      · unfold IsActive at ha; rw [hZ₁] at ha; fin_cases r <;> fin_cases c₁ <;> (simp [isWitnessCore] at hr ha; try norm_num at ha)
    simp [Z₂, reperceptStep, applyReadout_univ, wRay, hZ₁, hcf, hnc, clip01]
  have hstep3 : ∀ p, reperceptStep univReperceptOp wRay Z₂ p 0 =
      clip01 (Z₂ p 0 + if IsBackground Z₂ p ∧ HasCollinearPair Z₂ p 0 then 1 else 0) := fun p => by
    unfold reperceptStep; rw [applyReadout_univ]; simp [wRay]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [hstep3, hZ₂_pts.2.2.2.2.2]
    have hbg : IsBackground Z₂ (1, 2) := fun c => by
      fin_cases c
      · change Z₂ (1, 2) 0 ≤ 1 / 2; rw [hZ₂_pts.2.2.2.2.2]; norm_num
      · change Z₂ (1, 2) 1 ≤ 1 / 2; rw [hZ₂_c1]; norm_num
    have hcol : HasCollinearPair Z₂ (1, 2) 0 :=
      Or.inl ⟨0, 3, by decide, by decide, by unfold IsActive; rw [hZ₂_pts.1]; norm_num,
        by unfold IsActive; rw [hZ₂_pts.2.1]; norm_num⟩
    simp [hbg, hcol, clip01]
  · rw [hstep3, hZ₂_pts.2.2.1]
    have hnbg : ¬ IsBackground Z₂ (0, 0) := fun h => by have := h 0; rw [hZ₂_pts.2.2.1] at this; linarith
    simp [hnbg, clip01]
  · rw [hstep3, hZ₂_pts.1]
    have hnbg : ¬ IsBackground Z₂ (0, 2) := fun h => by have := h 0; rw [hZ₂_pts.1] at this; linarith
    simp [hnbg, clip01]
  · rw [hstep3, hZ₂_pts.2.2.2.1]
    have hnc : ¬ HasCollinearPair Z₂ (4, 4) 0 := by
      rintro (⟨_, r₂, _, hlt, _, ha⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · unfold IsActive at ha; have h0 := hZ₂_row45 (r₂, 4) (by fin_cases r₂ <;> simp at hlt ⊢); linarith
      · unfold IsActive at ha; have h0 := hZ₂_row45 (4, c₁) (by norm_num); linarith
    simp [hnc, clip01]
  · rw [hstep3, hZ₂_pts.2.2.2.2.1]
    have hnc : ¬ HasCollinearPair Z₂ (5, 4) 0 := by
      rintro (⟨_, r₂, _, hlt, _, _⟩ | ⟨c₁, _, _, _, ha, _⟩)
      · fin_cases r₂ <;> simp at hlt
      · unfold IsActive at ha; have h0 := hZ₂_row45 (5, c₁) (by norm_num); linarith
    simp [hnc, clip01]

/-- **Master Iterative Equivariant Re-Perception Theorem:** -/
theorem iterative_reperception_depth_hierarchy :
    (∀ Ws : List (Fin 3 → ℝ),
      CanvasEquivariant (reperceptStack (univReperceptOp (H := 6) (W := 6) (k := 2)) Ws)) ∧
    (∀ (Ws : List (Fin 3 → ℝ)), Ws ≠ [] →
      reperceptStack univReperceptOp (Ws ++ [0]) witnessGrid =
        reperceptStack univReperceptOp Ws witnessGrid) ∧
    (∀ W₁ : Fin 3 → ℝ,
      reperceptStep univReperceptOp W₁ witnessGrid (0, 2) 0 =
        reperceptStep univReperceptOp W₁ witnessGrid (4, 4) 0) ∧
    (reperceptStack univReperceptOp [wDenoise, wRay] witnessGrid (0, 2) 0 = 1 ∧
      reperceptStack univReperceptOp [wDenoise, wRay] witnessGrid (4, 4) 0 = 0) ∧
    (∀ W₁ W₂ : Fin 3 → ℝ,
      ¬ (reperceptStack univReperceptOp [W₁, W₂] witnessGrid (1, 2) 0 = 1 ∧
         reperceptStack univReperceptOp [W₁, W₂] witnessGrid (0, 0) 0 = 1 ∧
         reperceptStack univReperceptOp [W₁, W₂] witnessGrid (4, 4) 0 = 0)) ∧
    (reperceptStack univReperceptOp [wDenoise, wRay, wRay] witnessGrid (1, 2) 0 = 1 ∧
      reperceptStack univReperceptOp [wDenoise, wRay, wRay] witnessGrid (0, 0) 0 = 1 ∧
      reperceptStack univReperceptOp [wDenoise, wRay, wRay] witnessGrid (4, 4) 0 = 0) :=
  ⟨fun Ws => reperceptStack_equivariant univReperceptOp_equivariant Ws,
   fun Ws hne => reperceptStack_append_zero_exact_lift univReperceptOp hne witnessGrid,
   depth1_cannot_separate_true_from_distractor_ray,
   ⟨depth2_solves_denoised_ray.1, depth2_solves_denoised_ray.2.2.2.1⟩,
   depth2_cannot_solve_three_stage_bridge,
   ⟨depth3_solves_three_stage_bridge.1, depth3_solves_three_stage_bridge.2.1,
    depth3_solves_three_stage_bridge.2.2.2.1⟩⟩

end StrictDepthSeparation

end AtlasWhitebox.RDT.IterativeEquivariantReperception
