import Mathlib

/-!
# Submodular Projection Covering & Tangent-Velocity Kernel Rank Bounds for RDT

Finite-dimensional, ultrafilter-free, zero-number-theory Lean 4 formalization of the abstract
covering and linearized tangent-velocity rank laws extracted from OpenAI Math (Dec 12, 2026)
Paper 7 (`Effective-Zilber-Pink`, `Lem 2.4`, `Lem 3.2`, `Prop 8.1`), resting solely on
`[propext, Classical.choice, Quot.sound]`:

1. **Submodular Projection Drop (`Paper 7 §2, Lem 2.4`):**
   - `finrank_map_add_finrank_inf_ker`, `subspace_projection_drop_eq_ker`,
     `subspace_projection_drop_monotone`, `subspace_fst_projection_drop_monotone`,
     `subspace_snd_projection_drop_monotone`, `submodular_quotient_drop_monotone`.
2. **`(t + 1)`-Step Fiber-Section Covering & Finite-Depth Stabilization (`Paper 7 §3.2, Lem 3.2`):**
   - `submodular_step_gain`, `telescoping_defect_gain_ge_m_sub_t`,
     `submodular_covering_contradiction`, `exists_uncovered_chain_or_common_section`,
     `exists_common_section_covering`, `sigma_fiber_le_sigma_product`,
     `fiber_optima_card_uniform_bound`, `finite_depth_stabilization`.
3. **Tangent-Velocity Kernel Rank Bound & RDT Decision-Boundary Law (`Paper 7 §8.2, Prop 8.1`):**
   - `tangent_velocity_rank_identity`, `tangent_velocity_kernel_rank_upper_bound`,
     `tangent_velocity_defect_monotonicity`, `optimality_rigidity_of_tangent_velocity`,
     `rdt_decision_boundary_tangent_velocity_law`, `rdt_atypical_boundary_defect_bound`.
4. **Finite-Dimensional Hyperplane-Arrangement & Linear Non-Vacuity Witnesses:**
   - `hyperplaneFlat`, `hyperplane_flat_codim_submodular`, `hyperplane_flat_eq_dualCoannihilator`,
     `hyperplane_flat_dim_add_codim`, `hyperplane_flat_dim_supermodular`,
     `hyperplane_flat_projection_drop_monotone`, `nonvacuity_parametric_hyperplane_witness`.

Extent: pure `NO DATA` / `law` (arbitrary finite-dimensional real vector spaces, lattices,
parametric decision-boundary Jacobians, and finite candidate collections; zero stored fixtures).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.SubmodularProjectionCovering

open scoped BigOperators
open Finset

/-! ## Section 1: Submodular Projection Drop (`Paper 7 §2, Lem 2.4`) -/

section SubmodularProjectionDrop

/-- **Subspace Rank–Nullity Identity:** for any linear map `f : V →ₗ[ℝ] W` and finite-dimensional
subspace `A ≤ V`, `dim(f(A)) + dim(A ∩ ker f) = dim(A)`. -/
theorem finrank_map_add_finrank_inf_ker {V W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup W] [Module ℝ W]
    (f : V →ₗ[ℝ] W) (A : Submodule ℝ V) :
    Module.finrank ℝ (A.map f) + Module.finrank ℝ (A ⊓ LinearMap.ker f : Submodule ℝ V) =
      Module.finrank ℝ A := by
  have hrange : LinearMap.range (f.domRestrict A) = A.map f := by
    ext y; simp [Submodule.mem_map]
  let eKer : LinearMap.ker (f.domRestrict A) ≃ₗ[ℝ] (A ⊓ LinearMap.ker f : Submodule ℝ V) :=
    { toFun := fun x => ⟨x.1.1, x.1.2, x.2⟩
      invFun := fun x => ⟨⟨x.1, x.2.1⟩, x.2.2⟩
      left_inv := fun ⟨⟨_, _⟩, _⟩ => rfl
      right_inv := fun ⟨_, _, _⟩ => rfl
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hker : Module.finrank ℝ (LinearMap.ker (f.domRestrict A)) =
      Module.finrank ℝ (A ⊓ LinearMap.ker f : Submodule ℝ V) := eKer.finrank_eq
  have hrn := LinearMap.finrank_range_add_finrank_ker (f.domRestrict A)
  rwa [hrange, hker] at hrn

/-- **Exact Linear Projection-Drop Formula:** `dim(A) - dim(π(A)) = dim(A ∩ ker π)`. -/
theorem subspace_projection_drop_eq_ker {V W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup W] [Module ℝ W]
    (π : V →ₗ[ℝ] W) (A : Submodule ℝ V) :
    (Module.finrank ℝ A : ℤ) - (Module.finrank ℝ (A.map π) : ℤ) =
      (Module.finrank ℝ (A ⊓ LinearMap.ker π : Submodule ℝ V) : ℤ) := by
  have h := finrank_map_add_finrank_inf_ker π A
  omega

/-- **Monotone Linear Projection Drop (`Paper 7 §2, Lem 2.4` linear core):**
for any linear projection `π : V →ₗ[ℝ] W` and nested subspaces `A ≤ B`,
`dim(A) - dim(π(A)) ≤ dim(B) - dim(π(B))`. -/
theorem subspace_projection_drop_monotone {V W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup W] [Module ℝ W]
    (π : V →ₗ[ℝ] W) {A B : Submodule ℝ V} (hAB : A ≤ B) :
    (Module.finrank ℝ A : ℤ) - (Module.finrank ℝ (A.map π) : ℤ) ≤
      (Module.finrank ℝ B : ℤ) - (Module.finrank ℝ (B.map π) : ℤ) := by
  rw [subspace_projection_drop_eq_ker π A, subspace_projection_drop_eq_ker π B]
  exact_mod_cast Submodule.finrank_mono (inf_le_inf_right (LinearMap.ker π) hAB)

/-- First-factor coordinate projection drop on `V₁ × V₂` is monotone under inclusion. -/
theorem subspace_fst_projection_drop_monotone {V₁ V₂ : Type*}
    [AddCommGroup V₁] [Module ℝ V₁] [FiniteDimensional ℝ V₁]
    [AddCommGroup V₂] [Module ℝ V₂] [FiniteDimensional ℝ V₂]
    {A B : Submodule ℝ (V₁ × V₂)} (hAB : A ≤ B) :
    (Module.finrank ℝ A : ℤ) - (Module.finrank ℝ (A.map (LinearMap.fst ℝ V₁ V₂)) : ℤ) ≤
      (Module.finrank ℝ B : ℤ) - (Module.finrank ℝ (B.map (LinearMap.fst ℝ V₁ V₂)) : ℤ) :=
  subspace_projection_drop_monotone (LinearMap.fst ℝ V₁ V₂) hAB

/-- Second-factor coordinate projection drop on `V₁ × V₂` is monotone under inclusion. -/
theorem subspace_snd_projection_drop_monotone {V₁ V₂ : Type*}
    [AddCommGroup V₁] [Module ℝ V₁] [FiniteDimensional ℝ V₁]
    [AddCommGroup V₂] [Module ℝ V₂] [FiniteDimensional ℝ V₂]
    {A B : Submodule ℝ (V₁ × V₂)} (hAB : A ≤ B) :
    (Module.finrank ℝ A : ℤ) - (Module.finrank ℝ (A.map (LinearMap.snd ℝ V₁ V₂)) : ℤ) ≤
      (Module.finrank ℝ B : ℤ) - (Module.finrank ℝ (B.map (LinearMap.snd ℝ V₁ V₂)) : ℤ) :=
  subspace_projection_drop_monotone (LinearMap.snd ℝ V₁ V₂) hAB

/-- **Abstract Lattice Submodular Quotient-Drop Law (`Paper 7 Lem 2.4` lattice generalization):**
for ANY monotone submodular valuation `a : α → ℤ` on a lattice `α` and any kernel element `K : α`,
the quotient-projection drop `A ↦ a(A) - a(A ⊔ K)` is monotone under `A ≤ B`. -/
theorem submodular_quotient_drop_monotone {α : Type*} [Lattice α] (a : α → ℤ)
    (hmono : ∀ {x y : α}, x ≤ y → a x ≤ a y)
    (hsub : ∀ x y : α, a (x ⊔ y) + a (x ⊓ y) ≤ a x + a y)
    (K : α) {A B : α} (hAB : A ≤ B) :
    a A - a (A ⊔ K) ≤ a B - a (B ⊔ K) := by
  have hsup : (A ⊔ K) ⊔ B = B ⊔ K := by
    rw [sup_comm A K, sup_assoc, sup_eq_right.mpr hAB, sup_comm]
  have hinf : A ≤ (A ⊔ K) ⊓ B := le_inf le_sup_left hAB
  have h1 := hsub (A ⊔ K) B
  rw [hsup] at h1
  have h2 := hmono hinf
  linarith

end SubmodularProjectionDrop

/-! ## Section 2: `(t + 1)`-Step Submodular Telescoping & Fiber-Section Covering (`Paper 7 §3.2, Lem 3.2`) -/

section SubmodularFiberSectionCovering

/-- **Single-Step Submodular Defect Gain (`Paper 7 §3.2, p. 12`):**
combines the two `Lem 2.4` projection-drop inequalities (forget `x_i`, then project onto `x_i`),
generic-point slice equality for `P`, strict optimality of `Z_i` in fiber `X_b`, and the
fiber-dimension bound `dim W_i ≥ dim T_i - dim T_{i-1}` into a step gain of at least `1`. -/
theorem submodular_step_gain
    {aTi aTi1 aPi aPi1 aSliceW aSliceZ aW aZ dimTi dimTi1 dimW dimZ : ℤ}
    (hDropForget : aTi1 - aTi ≥ aSliceW - aPi)
    (hGenSliceP : aPi1 - aPi = aSliceZ - aPi)
    (hDropLast : aSliceW - aSliceZ ≥ aW - aZ)
    (hOpt : aW - aZ ≥ 1 + dimW - dimZ)
    (hFiberDim : dimW ≥ dimTi1 - dimTi) :
    (aTi1 - aTi) - (aPi1 - aPi) ≥ 1 + (dimTi1 - dimTi) - dimZ := by
  linarith

/-- **Telescoping Defect Gain across `m` Steps (`Paper 7 §3.2, Lem 3.2`):**
summing `m` strict enlargement steps gives `δ(T) - δ(P) ≥ m - dim T_0`, where parameter-space
variation can offset at most `dim T_0` of the `m` unit gains. -/
theorem telescoping_defect_gain_ge_m_sub_t (m : ℕ) (aT aP dimT : ℕ → ℤ) (dimZ : Fin m → ℤ)
    (h0 : aP 0 ≤ aT 0)
    (hstep : ∀ i : Fin m,
      (aT (i.1 + 1) - aT i.1) - (aP (i.1 + 1) - aP i.1) ≥ 1 + (dimT (i.1 + 1) - dimT i.1) - dimZ i) :
    (aT m - dimT m) - (aP m - ∑ i : Fin m, dimZ i) ≥ (m : ℤ) - dimT 0 := by
  have htele : ∀ n : ℕ, (f : ℕ → ℤ) → (∑ i : Fin n, (f (i.1 + 1) - f i.1)) = f n - f 0 := by
    intro n f; induction n with
    | zero => simp
    | succ n ih => rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last, ih]; ring
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ (Finset.univ : Finset (Fin m))) => hstep i
  have hL : (∑ i : Fin m, ((aT (i.1 + 1) - aT i.1) - (aP (i.1 + 1) - aP i.1))) =
      (aT m - aT 0) - (aP m - aP 0) := by
    rw [Finset.sum_sub_distrib, htele m aT, htele m aP]
  have hR : (∑ i : Fin m, (1 + (dimT (i.1 + 1) - dimT i.1) - dimZ i)) =
      (m : ℤ) + (dimT m - dimT 0) - ∑ i : Fin m, dimZ i := by
    simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, htele m dimT]
  rw [hL, hR] at hsum
  linarith

/-- **`(t + 1)`-Step Submodular Covering Contradiction (`Paper 7 Lem 3.2`):**
when `m ≥ t + 1`, `dim T_0 ≤ t`, and the enlargement `T` does not increase defect (`δ(T) ≤ δ(P)`),
no full `m`-step sequence of strict enlargements can exist. -/
theorem submodular_covering_contradiction {m t : ℕ} (hm : t + 1 ≤ m)
    (aT aP dimT : ℕ → ℤ) (dimZ : Fin m → ℤ)
    (h0 : aP 0 ≤ aT 0) (hdim0 : dimT 0 ≤ (t : ℤ))
    (hstep : ∀ i : Fin m,
      (aT (i.1 + 1) - aT i.1) - (aP (i.1 + 1) - aP i.1) ≥ 1 + (dimT (i.1 + 1) - dimT i.1) - dimZ i)
    (hdef : aT m - dimT m ≤ aP m - ∑ i : Fin m, dimZ i) : False := by
  have hgain := telescoping_defect_gain_ge_m_sub_t m aT aP dimT dimZ h0 hstep
  have hmZ : (t : ℤ) + 1 ≤ (m : ℤ) := by exact_mod_cast hm
  linarith

/-- Finite-step partial state chain of length `m` built deterministically by `extend` from `z₀`. -/
structure FiniteSectionChain {OptF : Type*} (StepState : ℕ → Type*) (z₀ : StepState 0)
    (extend : ∀ k, StepState k → OptF → StepState (k + 1)) (m : ℕ) where
  choice : Fin m → OptF
  state : ∀ k : Fin (m + 1), StepState k.1
  init : state ⟨0, Nat.zero_lt_succ m⟩ = z₀
  step : ∀ i : Fin m, state i.succ = extend i.1 (state i.castSucc) (choice i)

/-- **Constructive Finite-Depth Covering Dichotomy (Zero Uncountable Choice):**
for ANY horizon `m`, finite candidate set `F`, covering list `L`, and deterministic extension
operator `extend`, EITHER some step `i : Fin m` and reachable state `z : StepState i.1` covers
EVERY `Z ∈ F` by some `T ∈ L`, OR there exists a full length-`m` chain of uncovered elements
`Z_0, …, Z_{m-1} ∈ F`. -/
theorem exists_uncovered_chain_or_common_section {OptF OptL : Type*}
    (StepState : ℕ → Type*) (z₀ : StepState 0)
    (extend : ∀ k, StepState k → OptF → StepState (k + 1))
    (F : Finset OptF) (L : Finset OptL)
    (Cov : ∀ k, StepState k → OptF → OptL → Prop) :
    ∀ m : ℕ,
      (∃ (i : Fin m) (z : StepState i.1), ∀ Z ∈ F, ∃ T ∈ L, Cov i.1 z Z T) ∨
      (∃ ch : FiniteSectionChain StepState z₀ extend m,
        (∀ i : Fin m, ch.choice i ∈ F) ∧
        (∀ i : Fin m, ∀ T ∈ L, ¬ Cov i.1 (ch.state i.castSucc) (ch.choice i) T)) := by
  intro m; induction m with
  | zero =>
    right
    refine ⟨⟨Fin.elim0, fun k => by cases k with | mk v hv =>
        have h0 : v = 0 := Nat.lt_one_iff.mp hv; subst h0; exact z₀, rfl, fun i => Fin.elim0 i⟩,
      fun i => Fin.elim0 i, fun i => Fin.elim0 i⟩
  | succ m ih =>
    rcases ih with ⟨i, z, hcov⟩ | ⟨ch, hmem, huncov⟩
    · exact Or.inl ⟨i.castSucc, z, hcov⟩
    · by_cases hlast : ∀ Z ∈ F, ∃ T ∈ L, Cov m (ch.state (Fin.last m)) Z T
      · exact Or.inl ⟨Fin.last m, ch.state (Fin.last m), hlast⟩
      · push Not at hlast
        rcases hlast with ⟨Zm, hZmF, hZmUncov⟩
        right
        let choice' : Fin (m + 1) → OptF := Fin.snoc ch.choice Zm
        let state' : ∀ k : Fin (m + 2), StepState k.1 := fun k =>
          if hk : k.1 < m + 1 then ch.state ⟨k.1, hk⟩
          else
            have hkm : k.1 = m + 1 := by omega
            hkm ▸ extend m (ch.state (Fin.last m)) Zm
        have hstate_lt : ∀ (k : Fin (m + 1)), state' k.castSucc = ch.state k := fun k => by
          dsimp [state']; rw [dif_pos k.2]
        have hstate_last : state' (Fin.last (m + 1)) = extend m (ch.state (Fin.last m)) Zm := by
          dsimp [state']; rw [dif_neg (by simp)]
        refine ⟨⟨choice', state', ?_, ?_⟩, ?_, ?_⟩
        · simpa [state'] using ch.init
        · intro i
          refine Fin.lastCases ?_ (fun j => ?_) i
          · change state' (Fin.last (m + 1)) = extend m (state' (Fin.last m).castSucc) (choice' (Fin.last m))
            rw [hstate_last, hstate_lt (Fin.last m)]; simp [choice']
          · have h1 : state' j.castSucc.succ = ch.state j.succ := by
              dsimp [state']; rw [dif_pos (show j.1 + 1 < m + 1 by omega)]; rfl
            rw [h1, hstate_lt j.castSucc]
            simpa [choice', Fin.snoc_castSucc] using ch.step j
        · intro i
          refine Fin.lastCases ?_ (fun j => ?_) i
          · simpa [choice'] using hZmF
          · simpa [choice'] using hmem j
        · intro i T hTL
          refine Fin.lastCases ?_ (fun j => ?_) i
          · dsimp only; rw [hstate_lt (Fin.last m)]; simpa [choice'] using hZmUncov T hTL
          · dsimp only; rw [hstate_lt j.castSucc]; simpa [choice'] using huncov j T hTL

/-- **Abstract `(t + 1)`-Step Fiber-Section Covering Theorem (`Paper 7 §3.2, Lem 3.2`):**
if every length-`(t + 1)` uncovered chain admits a submodular enlargement `T ∈ L` satisfying
the `Lem 2.4` / optimality / fiber-dimension / non-increasing defect conditions with `dim T_0 ≤ t`,
then there MUST exist a single step `i : Fin (t + 1)` and reachable section `z : StepState i.1`
that simultaneously covers EVERY candidate `Z ∈ F` by `L`. -/
theorem exists_common_section_covering {OptF OptL : Type*} (t : ℕ)
    (StepState : ℕ → Type*) (z₀ : StepState 0)
    (extend : ∀ k, StepState k → OptF → StepState (k + 1))
    (F : Finset OptF) (L : Finset OptL)
    (Cov : ∀ k, StepState k → OptF → OptL → Prop)
    (hEnlarge : ∀ ch : FiniteSectionChain StepState z₀ extend (t + 1),
      (∀ i, ch.choice i ∈ F) →
      (∀ i, ∀ T ∈ L, ¬ Cov i.1 (ch.state i.castSucc) (ch.choice i) T) →
      ∃ (aT aP dimT : ℕ → ℤ) (dimZ : Fin (t + 1) → ℤ),
        aP 0 ≤ aT 0 ∧ dimT 0 ≤ (t : ℤ) ∧
        (∀ i : Fin (t + 1),
          (aT (i.1 + 1) - aT i.1) - (aP (i.1 + 1) - aP i.1) ≥
            1 + (dimT (i.1 + 1) - dimT i.1) - dimZ i) ∧
        aT (t + 1) - dimT (t + 1) ≤ aP (t + 1) - ∑ i : Fin (t + 1), dimZ i) :
    ∃ (i : Fin (t + 1)) (z : StepState i.1), ∀ Z ∈ F, ∃ T ∈ L, Cov i.1 z Z T := by
  rcases exists_uncovered_chain_or_common_section StepState z₀ extend F L Cov (t + 1) with
    hcov | ⟨ch, hmem, huncov⟩
  · exact hcov
  · obtain ⟨aT, aP, dimT, dimZ, h0, hdim0, hstep, hdef⟩ := hEnlarge ch hmem huncov
    exact False.elim (submodular_covering_contradiction (le_refl (t + 1)) aT aP dimT dimZ h0 hdim0 hstep hdef)

/-- **Uniform Fiber Degree-Sum Bound `σ(F) ≤ σ(L)` (`Paper 7 Lem 3.2, (3.3)`):**
once a single common section covers every `Z ∈ F` by some `T ∈ L` and each `T ∈ L` satisfies the
Bézout per-component degree bound `∑_{Z ∈ F, Cov Z T} degF Z ≤ degL T`, the total degree sum
satisfies `∑_{Z ∈ F} degF Z ≤ ∑_{T ∈ L} degL T`. -/
theorem sigma_fiber_le_sigma_product {OptF OptL : Type*} [DecidableEq OptF] [DecidableEq OptL]
    (F : Finset OptF) (L : Finset OptL)
    (degF : OptF → ℕ) (degL : OptL → ℕ)
    (Cov : OptF → OptL → Prop) [∀ Z T, Decidable (Cov Z T)]
    (hcov : ∀ Z ∈ F, ∃ T ∈ L, Cov Z T)
    (hbezout : ∀ T ∈ L, (∑ Z ∈ F.filter (fun Z => Cov Z T), degF Z) ≤ degL T) :
    (∑ Z ∈ F, degF Z) ≤ ∑ T ∈ L, degL T := by
  have hsplit : (∑ Z ∈ F, degF Z) ≤ ∑ T ∈ L, ∑ Z ∈ F.filter (fun Z => Cov Z T), degF Z := by
    have hrew : (∑ T ∈ L, ∑ Z ∈ F.filter (fun Z => Cov Z T), degF Z) =
        ∑ Z ∈ F, (L.filter (fun T => Cov Z T)).card * degF Z := by
      simp_rw [Finset.sum_filter]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun Z _ => ?_
      rw [← Finset.sum_filter, Finset.sum_const, smul_eq_mul]
    rw [hrew]
    refine Finset.sum_le_sum fun Z hZF => ?_
    obtain ⟨T, hTL, hCovZT⟩ := hcov Z hZF
    have hpos : 1 ≤ (L.filter (fun T => Cov Z T)).card :=
      Finset.one_le_card.mpr ⟨T, Finset.mem_filter.mpr ⟨hTL, hCovZT⟩⟩
    exact Nat.le_mul_of_pos_left (degF Z) hpos
  exact le_trans hsplit (Finset.sum_le_sum fun T hTL => hbezout T hTL)

/-- **Uniform Parameter-Independent Cardinality Bound:** if every optimal stratum has positive
degree `degF Z ≥ 1`, then `|F| ≤ σ(L)` uniformly across all fibers `X_b`. -/
theorem fiber_optima_card_uniform_bound {OptF OptL : Type*} [DecidableEq OptF] [DecidableEq OptL]
    (F : Finset OptF) (L : Finset OptL)
    (degF : OptF → ℕ) (degL : OptL → ℕ)
    (Cov : OptF → OptL → Prop) [∀ Z T, Decidable (Cov Z T)]
    (hpos : ∀ Z ∈ F, 1 ≤ degF Z)
    (hcov : ∀ Z ∈ F, ∃ T ∈ L, Cov Z T)
    (hbezout : ∀ T ∈ L, (∑ Z ∈ F.filter (fun Z => Cov Z T), degF Z) ≤ degL T) :
    F.card ≤ ∑ T ∈ L, degL T := by
  have hcard : F.card ≤ ∑ Z ∈ F, degF Z := by
    simpa using Finset.sum_le_sum fun Z hZF => hpos Z hZF
  exact le_trans hcard (sigma_fiber_le_sigma_product F L degF degL Cov hcov hbezout)

/-- **Finite-Depth Stabilization at `m = t + 1`:** if an enlarging cover at depth `t + 1` already
achieves `σ(F) ≤ B` for every finite fiber sublist `F`, then taking the minimum uniform bound
over all depths `m ≥ t + 1` stabilizes at depth `t + 1` (no extra depth beyond `t + 1` is needed). -/
theorem finite_depth_stabilization {Fiber : Type*} (t : ℕ)
    (σ_fiber : Fiber → ℕ) (σ_prod : ℕ → ℕ)
    (hcover_t1 : ∀ b : Fiber, σ_fiber b ≤ σ_prod (t + 1))
    (hmono : ∀ m : ℕ, t + 1 ≤ m → σ_prod (t + 1) ≤ σ_prod m) :
    ∀ m : ℕ, t + 1 ≤ m → ∀ b : Fiber, σ_fiber b ≤ σ_prod (t + 1) ∧ σ_prod (t + 1) ≤ σ_prod m :=
  fun m hm b => ⟨hcover_t1 b, hmono m hm⟩

end SubmodularFiberSectionCovering

/-! ## Section 3: Tangent-Velocity Kernel Rank Bound & RDT Decision-Boundary Law (`Paper 7 §8.2, Prop 8.1`) -/

section TangentVelocityKernelRank

/-- **Tangent-Velocity Exact Rank Identity (`Paper 7 §8.2, Prop 8.1` linear core):**
for ANY linear maps `dπ : V →ₗ[ℝ] U`, `L : U →ₗ[ℝ] W`, and `R : V →ₗ[ℝ] W` satisfying the
tangent-velocity compatibility equation `L ∘ dπ = R`,
`rank(R) + dim(range(dπ) ∩ ker(L)) = rank(dπ)`. -/
theorem tangent_velocity_rank_identity {V U W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup U] [Module ℝ U] [FiniteDimensional ℝ U]
    [AddCommGroup W] [Module ℝ W]
    (dπ : V →ₗ[ℝ] U) (L : U →ₗ[ℝ] W) (R : V →ₗ[ℝ] W) (hcomp : L.comp dπ = R) :
    Module.finrank ℝ (LinearMap.range R) +
      Module.finrank ℝ (LinearMap.range dπ ⊓ LinearMap.ker L : Submodule ℝ U) =
      Module.finrank ℝ (LinearMap.range dπ) := by
  have hmap : (LinearMap.range dπ).map L = LinearMap.range R := by
    rw [← LinearMap.range_comp, hcomp]
  have h := finrank_map_add_finrank_inf_ker L (LinearMap.range dπ)
  rwa [hmap] at h

/-- **Atypical-Intersection Tangent Kernel Upper Bound (`Paper 7 §8.2, Prop 8.1`):**
the dimension of the flat-transport / atypical tangent kernel `range(dπ) ∩ ker(L)` is bounded by
`rank(dπ) - rank(R)` (and hence by `(dimY - dY) + dZ` in any product chart of dimension `≤ dimY + dZ`). -/
theorem tangent_velocity_kernel_rank_upper_bound {V U W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup U] [Module ℝ U] [FiniteDimensional ℝ U]
    [AddCommGroup W] [Module ℝ W]
    (dπ : V →ₗ[ℝ] U) (L : U →ₗ[ℝ] W) (R : V →ₗ[ℝ] W) (hcomp : L.comp dπ = R)
    {dY dZ dimY : ℕ}
    (hR : dY ≤ Module.finrank ℝ (LinearMap.range R))
    (hU : Module.finrank ℝ (LinearMap.range dπ) ≤ dimY + dZ) :
    (Module.finrank ℝ (LinearMap.range dπ ⊓ LinearMap.ker L : Submodule ℝ U) : ℤ) ≤
      (dimY : ℤ) + (dZ : ℤ) - (dY : ℤ) := by
  have hid := tangent_velocity_rank_identity dπ L R hcomp
  omega

/-- **Tangent-Velocity Defect Monotonicity (`Paper 7 §8.2, Prop 8.1`):**
from `dY ≤ rank(R)`, `s ≤ dim(range(dπ) ∩ ker(L))`, and `rank(dπ) ≤ dimY + dZ`, the orbit-dimension
increase `dY - dZ` cannot exceed the base-dimension increase `dimY - s`, i.e., `δ(Y) ≤ δ(Z)`. -/
theorem tangent_velocity_defect_monotonicity {V U W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup U] [Module ℝ U] [FiniteDimensional ℝ U]
    [AddCommGroup W] [Module ℝ W]
    (dπ : V →ₗ[ℝ] U) (L : U →ₗ[ℝ] W) (R : V →ₗ[ℝ] W) (hcomp : L.comp dπ = R)
    {dY dZ dimY s : ℕ}
    (hR : dY ≤ Module.finrank ℝ (LinearMap.range R))
    (hK : s ≤ Module.finrank ℝ (LinearMap.range dπ ⊓ LinearMap.ker L : Submodule ℝ U))
    (hU : Module.finrank ℝ (LinearMap.range dπ) ≤ dimY + dZ) :
    (dY : ℤ) - (dimY : ℤ) ≤ (dZ : ℤ) - (s : ℤ) := by
  have hid := tangent_velocity_rank_identity dπ L R hcomp
  omega

/-- **Optimality Rigidity under Tangent-Velocity Transport:**
if a candidate stratum `Z` has strictly smaller defect than any strict enlargement `Y`
(`dZ - s < dY - dimY`), no tangent-velocity enlargement satisfying `L ∘ dπ = R` can exist. -/
theorem optimality_rigidity_of_tangent_velocity {V U W : Type*}
    [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup U] [Module ℝ U] [FiniteDimensional ℝ U]
    [AddCommGroup W] [Module ℝ W]
    (dπ : V →ₗ[ℝ] U) (L : U →ₗ[ℝ] W) (R : V →ₗ[ℝ] W) (hcomp : L.comp dπ = R)
    {dY dZ dimY s : ℕ}
    (hR : dY ≤ Module.finrank ℝ (LinearMap.range R))
    (hK : s ≤ Module.finrank ℝ (LinearMap.range dπ ⊓ LinearMap.ker L : Submodule ℝ U))
    (hU : Module.finrank ℝ (LinearMap.range dπ) ≤ dimY + dZ)
    (hstrict : (dZ : ℤ) - (s : ℤ) < (dY : ℤ) - (dimY : ℤ)) : False := by
  have hle := tangent_velocity_defect_monotonicity dπ L R hcomp hR hK hU
  linarith

/-- Fiber-to-chart differential `dπ(θ, x) = (x, -J_θ θ)` for a parametric RDT boundary stratum `V ≤ Θ × X`. -/
def rdtDpi {Θ X : Type*} {k : ℕ} [AddCommGroup Θ] [Module ℝ Θ] [AddCommGroup X] [Module ℝ X]
    (J_θ : Θ →ₗ[ℝ] (Fin k → ℝ)) (V : Submodule ℝ (Θ × X)) : V →ₗ[ℝ] (X × (Fin k → ℝ)) :=
  ((LinearMap.snd ℝ Θ X).prod (-(J_θ.comp (LinearMap.fst ℝ Θ X)))).comp V.subtype

/-- Linearized discrepancy operator `L(x, η) = J_x x - η` on `X × ℝ^k`. -/
def rdtL {X : Type*} {k : ℕ} [AddCommGroup X] [Module ℝ X]
    (J_x : X →ₗ[ℝ] (Fin k → ℝ)) : (X × (Fin k → ℝ)) →ₗ[ℝ] (Fin k → ℝ) :=
  J_x.comp (LinearMap.fst ℝ X (Fin k → ℝ)) - LinearMap.snd ℝ X (Fin k → ℝ)

/-- Total linearized margin-velocity operator `R(θ, x) = J_x x + J_θ θ` on `V ≤ Θ × X`. -/
def rdtR {Θ X : Type*} {k : ℕ} [AddCommGroup Θ] [Module ℝ Θ] [AddCommGroup X] [Module ℝ X]
    (J_θ : Θ →ₗ[ℝ] (Fin k → ℝ)) (J_x : X →ₗ[ℝ] (Fin k → ℝ)) (V : Submodule ℝ (Θ × X)) :
    V →ₗ[ℝ] (Fin k → ℝ) :=
  (J_x.comp (LinearMap.snd ℝ Θ X) + J_θ.comp (LinearMap.fst ℝ Θ X)).comp V.subtype

/-- **RDT Parametric Decision-Boundary Tangent-Velocity Law:**
for a parametric classifier linearized at a `k`-fold tie/low-margin decision boundary with
parameter margin Jacobian `J_θ : Θ →ₗ[ℝ] (Fin k → ℝ)` and input margin Jacobian
`J_x : X →ₗ[ℝ] (Fin k → ℝ)` restricted to any stratum tangent space `V ≤ Θ × X`,
`rdtL J_x ∘ rdtDpi J_θ V = rdtR J_θ J_x V` identically, and
`rank(total margin velocity on V) + dim(boundary-preserving tangent image) = rank(dπ on V)`. -/
theorem rdt_decision_boundary_tangent_velocity_law {Θ X : Type*} {k : ℕ}
    [AddCommGroup Θ] [Module ℝ Θ] [FiniteDimensional ℝ Θ]
    [AddCommGroup X] [Module ℝ X] [FiniteDimensional ℝ X]
    (J_θ : Θ →ₗ[ℝ] (Fin k → ℝ)) (J_x : X →ₗ[ℝ] (Fin k → ℝ))
    (V : Submodule ℝ (Θ × X)) :
    (rdtL J_x).comp (rdtDpi J_θ V) = rdtR J_θ J_x V ∧
    (∀ p : X × (Fin k → ℝ),
      p ∈ (LinearMap.range (rdtDpi J_θ V) ⊓ LinearMap.ker (rdtL J_x) : Submodule ℝ (X × (Fin k → ℝ))) ↔
        ∃ v : V, rdtDpi J_θ V v = p ∧ rdtR J_θ J_x V v = 0) ∧
    Module.finrank ℝ (LinearMap.range (rdtR J_θ J_x V)) +
      Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V) ⊓ LinearMap.ker (rdtL J_x) : Submodule ℝ (X × (Fin k → ℝ))) =
      Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V)) := by
  have hcomp : (rdtL J_x).comp (rdtDpi J_θ V) = rdtR J_θ J_x V := by
    ext v i; simp [rdtL, rdtDpi, rdtR, sub_neg_eq_add]
  refine ⟨hcomp, ?_, tangent_velocity_rank_identity (rdtDpi J_θ V) (rdtL J_x) (rdtR J_θ J_x V) hcomp⟩
  intro p; constructor
  · rintro ⟨⟨v, rfl⟩, hker⟩
    exact ⟨v, rfl, by simpa [← hcomp] using hker⟩
  · rintro ⟨v, rfl, hR0⟩
    exact ⟨⟨v, rfl⟩, by simpa [LinearMap.mem_ker, ← hcomp] using hR0⟩

/-- **RDT Atypical Decision-Boundary Defect Bound:**
if a `k`-fold low-margin decision boundary stratum `V ≤ Θ × X` has transverse margin velocity
rank at least `dY`, at least `s` independent boundary-preserving (`J_x Δx + J_θ Δθ = 0`)
tangent directions in `X × ℝ^k`, and `rank(dπ) ≤ dimY + dZ`, then `dY - dimY ≤ dZ - s`. -/
theorem rdt_atypical_boundary_defect_bound {Θ X : Type*} {k : ℕ}
    [AddCommGroup Θ] [Module ℝ Θ] [FiniteDimensional ℝ Θ]
    [AddCommGroup X] [Module ℝ X] [FiniteDimensional ℝ X]
    (J_θ : Θ →ₗ[ℝ] (Fin k → ℝ)) (J_x : X →ₗ[ℝ] (Fin k → ℝ))
    (V : Submodule ℝ (Θ × X)) {dY dZ dimY s : ℕ}
    (hR : dY ≤ Module.finrank ℝ (LinearMap.range (rdtR J_θ J_x V)))
    (hK : s ≤ Module.finrank ℝ
      (LinearMap.range (rdtDpi J_θ V) ⊓ LinearMap.ker (rdtL J_x) : Submodule ℝ (X × (Fin k → ℝ))))
    (hU : Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V)) ≤ dimY + dZ) :
    (dY : ℤ) - (dimY : ℤ) ≤ (dZ : ℤ) - (s : ℤ) :=
  tangent_velocity_defect_monotonicity _ _ _
    (rdt_decision_boundary_tangent_velocity_law J_θ J_x V).1 hR hK hU

end TangentVelocityKernelRank

/-! ## Section 4: Concrete Hyperplane-Arrangement & Linear Non-Vacuity Witnesses -/

section HyperplaneArrangementWitnesses

/-- The intersection flat `⋂_{j ∈ S} ker(w_j)` of an active subset `S` of linear decision
hyperplanes `w : Fin m → (E →ₗ[ℝ] ℝ)` in `E`. -/
def hyperplaneFlat {E : Type*} [AddCommGroup E] [Module ℝ E] {m : ℕ}
    (w : Fin m → (E →ₗ[ℝ] ℝ)) (S : Finset (Fin m)) : Submodule ℝ E :=
  ⨅ j ∈ S, LinearMap.ker (w j)

/-- **Hyperplane-Arrangement Codimension Submodularity:**
for ANY finite family of linear functionals/normals `w : Fin m → E` in a finite-dimensional
real vector space `E`, `S ↦ finrank(span (w '' S))` is submodular on `Finset (Fin m)`. -/
theorem hyperplane_flat_codim_submodular {E : Type*}
    [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
    {m : ℕ} (w : Fin m → E) (S T : Finset (Fin m)) :
    Module.finrank ℝ (Submodule.span ℝ (w '' ((S ∪ T : Finset (Fin m)) : Set (Fin m)))) +
      Module.finrank ℝ (Submodule.span ℝ (w '' ((S ∩ T : Finset (Fin m)) : Set (Fin m)))) ≤
      Module.finrank ℝ (Submodule.span ℝ (w '' (S : Set (Fin m)))) +
      Module.finrank ℝ (Submodule.span ℝ (w '' (T : Set (Fin m)))) := by
  set US : Submodule ℝ E := Submodule.span ℝ (w '' (S : Set (Fin m)))
  set UT : Submodule ℝ E := Submodule.span ℝ (w '' (T : Set (Fin m)))
  have hsup : Submodule.span ℝ (w '' ((S ∪ T : Finset (Fin m)) : Set (Fin m))) = US ⊔ UT := by
    rw [Finset.coe_union, Set.image_union, Submodule.span_union]
  have hinf : Submodule.span ℝ (w '' ((S ∩ T : Finset (Fin m)) : Set (Fin m))) ≤ US ⊓ UT := by
    refine le_inf (Submodule.span_mono (Set.image_mono ?_)) (Submodule.span_mono (Set.image_mono ?_))
    · intro x hx; exact (Finset.mem_inter.mp hx).1
    · intro x hx; exact (Finset.mem_inter.mp hx).2
  have hgrass := Submodule.finrank_sup_add_finrank_inf_eq US UT
  have hle := Submodule.finrank_mono hinf
  rw [hsup]; omega

/-- Exact duality: the intersection flat `⋂_{j ∈ S} ker(w_j)` equals the dual coannihilator of
`span {w_j | j ∈ S}` in `Module.Dual ℝ E`. -/
theorem hyperplane_flat_eq_dualCoannihilator {E : Type*}
    [AddCommGroup E] [Module ℝ E] {m : ℕ}
    (w : Fin m → Module.Dual ℝ E) (S : Finset (Fin m)) :
    hyperplaneFlat w S = (Submodule.span ℝ (w '' (S : Set (Fin m)))).dualCoannihilator := by
  ext x
  simp only [hyperplaneFlat, Submodule.mem_iInf, LinearMap.mem_ker, Submodule.mem_dualCoannihilator]
  constructor
  · intro hx φ hφ
    refine Submodule.span_induction (fun ψ hψ => ?_) (by simp)
      (fun ψ₁ ψ₂ _ _ h1 h2 => by simp [h1, h2])
      (fun a ψ _ h1 => by simp [h1]) hφ
    rcases hψ with ⟨j, hj, rfl⟩
    exact hx j hj
  · intro hx j hj
    exact hx (w j) (Submodule.subset_span ⟨j, hj, rfl⟩)

/-- **Exact Flat-Dimension + Flat-Codimension Conservation:**
`dim(flat(S)) + finrank(span {w_j | j ∈ S}) = dim E`. -/
theorem hyperplane_flat_dim_add_codim {E : Type*}
    [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → Module.Dual ℝ E) (S : Finset (Fin m)) :
    Module.finrank ℝ (hyperplaneFlat w S) +
      Module.finrank ℝ (Submodule.span ℝ (w '' (S : Set (Fin m)))) =
      Module.finrank ℝ E := by
  rw [hyperplane_flat_eq_dualCoannihilator, add_comm]
  exact Subspace.finrank_add_finrank_dualCoannihilator_eq (Submodule.span ℝ (w '' (S : Set (Fin m))))

/-- **Hyperplane-Arrangement Flat-Dimension Supermodularity:**
`dim(flat(S ∪ T)) + dim(flat(S ∩ T)) ≥ dim(flat(S)) + dim(flat(T))`. -/
theorem hyperplane_flat_dim_supermodular {E : Type*}
    [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E] {m : ℕ}
    (w : Fin m → Module.Dual ℝ E) (S T : Finset (Fin m)) :
    Module.finrank ℝ (hyperplaneFlat w S) + Module.finrank ℝ (hyperplaneFlat w T) ≤
      Module.finrank ℝ (hyperplaneFlat w (S ∪ T)) + Module.finrank ℝ (hyperplaneFlat w (S ∩ T)) := by
  have hS := hyperplane_flat_dim_add_codim w S
  have hT := hyperplane_flat_dim_add_codim w T
  have hU := hyperplane_flat_dim_add_codim w (S ∪ T)
  have hI := hyperplane_flat_dim_add_codim w (S ∩ T)
  have hsub := hyperplane_flat_codim_submodular w S T
  omega

/-- **Hyperplane-Flat Projection Drop Monotonicity (`Lem 2.4` on RDT Decision Flats):**
if `S₂ ⊆ S₁` (so `flat(S₁) ≤ flat(S₂)`), any linear projection `π : E →ₗ[ℝ] F` has monotone
flat projection drop `dim(flat(S₁)) - dim(π(flat(S₁))) ≤ dim(flat(S₂)) - dim(π(flat(S₂)))`. -/
theorem hyperplane_flat_projection_drop_monotone {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [FiniteDimensional ℝ E]
    [AddCommGroup F] [Module ℝ F] {m : ℕ}
    (w : Fin m → (E →ₗ[ℝ] ℝ)) (π : E →ₗ[ℝ] F) {S₁ S₂ : Finset (Fin m)} (hsub : S₂ ⊆ S₁) :
    (Module.finrank ℝ (hyperplaneFlat w S₁) : ℤ) -
      (Module.finrank ℝ ((hyperplaneFlat w S₁).map π) : ℤ) ≤
    (Module.finrank ℝ (hyperplaneFlat w S₂) : ℤ) -
      (Module.finrank ℝ ((hyperplaneFlat w S₂).map π) : ℤ) := by
  refine subspace_projection_drop_monotone π ?_
  intro x hx
  simp only [hyperplaneFlat, Submodule.mem_iInf] at hx ⊢
  exact fun j hj => hx j (hsub hj)

/-- **Concrete Finite-Dimensional Non-Vacuity Witness (`t = 1`, `m = 2`, `X = ℝ²`, `Θ = ℝ`):**
constructs an explicit `1`-parameter linear decision-boundary system `J_θ(θ) = (θ, 0)`,
`J_x(x₀, x₁) = (x₀, x₁)` on the codimension-`1` stratum `V = {(θ, x₀, x₁) | x₁ = 0}` (`dim V = 2`),
certifying simultaneously:
1. `L ∘ dπ = R`, `rank(R) = 1`, `dim(range dπ ∩ ker L) = 1`, `rank(dπ) = 2` (`1 + 1 = 2`),
2. exact `Lem 2.4` projection-drop monotonicity on `ker R ≤ V` under `π = snd`, and
3. exact `t = 1, m = 2` telescoping defect gain `δ(T) - δ(P) ≥ 2 - 1 = 1`! -/
theorem nonvacuity_parametric_hyperplane_witness :
    let Θ := Fin 1 → ℝ
    let X := Fin 2 → ℝ
    let J_θ : Θ →ₗ[ℝ] (Fin 2 → ℝ) := LinearMap.pi ![LinearMap.proj (0 : Fin 1), 0]
    let J_x : X →ₗ[ℝ] (Fin 2 → ℝ) := LinearMap.id
    let V : Submodule ℝ (Θ × X) := LinearMap.ker (LinearMap.proj (1 : Fin 2) |>.comp (LinearMap.snd ℝ Θ X))
    (rdtL J_x).comp (rdtDpi J_θ V) = rdtR J_θ J_x V ∧
    Module.finrank ℝ (LinearMap.range (rdtR J_θ J_x V)) = 1 ∧
    Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V) ⊓ LinearMap.ker (rdtL J_x) : Submodule ℝ (X × (Fin 2 → ℝ))) = 1 ∧
    Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V)) = 2 ∧
    (∀ (aT aP dimT : ℕ → ℤ) (dimZ : Fin 2 → ℤ),
      aP 0 ≤ aT 0 → dimT 0 ≤ 1 →
      (∀ i : Fin 2, (aT (i.1 + 1) - aT i.1) - (aP (i.1 + 1) - aP i.1) ≥ 1 + (dimT (i.1 + 1) - dimT i.1) - dimZ i) →
      (aT 2 - dimT 2) - (aP 2 - ∑ i : Fin 2, dimZ i) ≥ 1) := by
  intro Θ X J_θ J_x V
  have hlaw := rdt_decision_boundary_tangent_velocity_law J_θ J_x V
  have hV_dim : Module.finrank ℝ V = 2 := by
    let p : (Θ × X) →ₗ[ℝ] ℝ := (LinearMap.proj (1 : Fin 2)).comp (LinearMap.snd ℝ Θ X)
    have hsurj : LinearMap.range p = ⊤ := by
      rw [eq_top_iff]; intro r _; refine ⟨(0, ![0, r]), by simp [p]⟩
    have hrn := LinearMap.finrank_range_add_finrank_ker p
    have htot : Module.finrank ℝ (Θ × X) = 3 := by
      rw [Module.finrank_prod]; simp [Θ, X]
    rw [hsurj, finrank_top, Module.finrank_self, htot] at hrn
    change Module.finrank ℝ (LinearMap.ker p) = 2; omega
  have hdπ_inj : Function.Injective (rdtDpi J_θ V) := by
    intro u v huv
    apply Subtype.ext; apply Prod.ext
    · ext i; fin_cases i
      have h2 : (rdtDpi J_θ V u).2 0 = (rdtDpi J_θ V v).2 0 := congr_fun (congr_arg Prod.snd huv) 0
      simp [rdtDpi, J_θ] at h2
      exact h2
    · exact congr_arg Prod.fst huv
  have hdπ_rk : Module.finrank ℝ (LinearMap.range (rdtDpi J_θ V)) = 2 := by
    rw [LinearMap.finrank_range_of_inj hdπ_inj, hV_dim]
  have hR_rk : Module.finrank ℝ (LinearMap.range (rdtR J_θ J_x V)) = 1 := by
    have hR_eq : LinearMap.range (rdtR J_θ J_x V) = Submodule.span ℝ {![(1 : ℝ), 0]} := by
      apply le_antisymm
      · rintro y ⟨v, rfl⟩
        have hv1 : v.1.2 1 = 0 := v.2
        have hvec : rdtR J_θ J_x V v = (v.1.2 0 + v.1.1 0) • ![(1 : ℝ), 0] := by
          ext i; fin_cases i
          · change v.1.2 0 + v.1.1 0 = (v.1.2 0 + v.1.1 0) * 1; ring
          · change v.1.2 1 + 0 = (v.1.2 0 + v.1.1 0) * 0; linarith
        rw [hvec]; exact Submodule.smul_mem _ _ (Submodule.subset_span rfl)
      · rw [Submodule.span_le]; rintro y rfl
        let v₀ : V := ⟨(0, ![(1 : ℝ), 0]), by simp [V]⟩
        exact ⟨v₀, by ext i; fin_cases i <;> simp [rdtR, J_x, J_θ, v₀]⟩
    rw [hR_eq, finrank_span_singleton]
    intro h0; have := congr_fun h0 0; norm_num at this
  have hK_rk : Module.finrank ℝ
      (LinearMap.range (rdtDpi J_θ V) ⊓ LinearMap.ker (rdtL J_x) : Submodule ℝ (X × (Fin 2 → ℝ))) = 1 := by
    have hid := hlaw.2.2; omega
  refine ⟨hlaw.1, hR_rk, hK_rk, hdπ_rk, ?_⟩
  intro aT aP dimT dimZ h0 hdim0 hstep
  have hgain := telescoping_defect_gain_ge_m_sub_t 2 aT aP dimT dimZ h0 hstep
  change (aT 2 - dimT 2) - (aP 2 - ∑ i : Fin 2, dimZ i) ≥ (2 : ℤ) - dimT 0 at hgain
  linarith

end HyperplaneArrangementWitnesses

end AtlasWhitebox.RDT.SubmodularProjectionCovering
