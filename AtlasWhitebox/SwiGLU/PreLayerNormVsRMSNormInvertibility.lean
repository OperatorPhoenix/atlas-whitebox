import Mathlib
import AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
import AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility
import AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-!
# Pre-LayerNorm vs. Pre-RMSNorm Residual Invertibility Dichotomy

Machine-checked, `0 sorry` formalization of the structural invertibility split between
Pre-LayerNorm residual blocks `F_LN(x) = x + g(ν(C_h x))` and Pre-RMSNorm residual blocks
`F_RMS(x) = x + g(ν(x))`, bridging:
- `AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit` (`centerProj`, `CenteredSubspace`,
  `centerProjToSubspace`),
- `AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility` (`prenormResBlock`,
  `prenormResBlock_global_bijective_of_ball_lip`, `prenormResBlock_shell_bilipschitz`,
  `prenormResBlock_shell_injective`), and
- `AtlasWhitebox.DecisionContracts.ReadoutConvexity` (`normScale`, `normVec`).

## Main Theorems (`0 sorry`, pure `NO DATA` general-law extent, 3 standard axioms, zero bundled `A ∧ B`)

1. **Triangular Block Decomposition (Section 1):**
   - `centerProjToSubspace_preLayerNormResBlock`, `inner_mean_preLayerNormResBlock`,
     `preLayerNormResBlock_mean_shift_equivariant`: Pre-LayerNorm factors lower-triangularly into
     an autonomous centered block `centeredResBlock` on `CenteredSubspace h = (span{h})ᗮ` plus a
     pure shift along `h` depending only on the centered state.
   - `preLayerNormResBlock_injective_iff`, `preLayerNormResBlock_surjective_iff`,
     `preLayerNormResBlock_bijective_iff`: `preLayerNormResBlock` is injective / surjective /
     bijective on `E` **if and only if** `centeredResBlock` is injective / surjective / bijective
     on `CenteredSubspace h`.
2. **Unbounded Mean-Gain Bijectivity vs. Pre-RMSNorm 3-to-1 Collapse (Section 2):**
   - `preLayerNormResBlock_global_injective_of_perp_ball_lip` &
     `preLayerNormResBlock_global_bijective_of_perp_ball_lip`: Under `M_perp < √ε` on the centered
     image ball `{a ∈ h⊥ | ‖a‖ ≤ √D}`, `preLayerNormResBlock` is globally injective (on any
     inner-product space) and globally bijective (on any complete inner-product space), regardless
     of how large, nonlinear, or discontinuous the parallel mean write `z ↦ ⟪h, g z⟫` is.
   - `preLayerNormResBlock_arbitrary_mean_write_bijective` &
     `preLayerNormResBlock_meanChannel_bijective`: Pure mean-channel writes `z ↦ φ(z) • h` (for
     arbitrary `φ : E → ℝ`) and `g_par(z) = -(M_par * ⟪h, z⟫) • h` are always globally bijective
     under Pre-LayerNorm.
   - `collapseRadius_pos`, `prenormResBlock_meanChannel_collapse_pos`,
     `prenormResBlock_meanChannel_collapse_neg`, `prenormResBlock_meanChannel_collapse_zero`,
     `prenormResBlock_meanChannel_not_injective`: For the exact same rank-1 mean channel `g_par`
     whenever `M_par > √ε`, Pre-RMSNorm suffers an exact 3-to-1 collapse sending `δ* • h`,
     `-(δ* • h)`, and `0` (`δ* = √(D (M_par² - ε)) > 0`) all to `0`.
3. **Outer-Shell Collision Tube vs. Centered-Cylinder Injectivity Rescue (Section 3):**
   - `preLayerNorm_shell_tube_ne`, `preLayerNorm_shell_tube_pos_norm_gt`,
     `preLayerNorm_shell_tube_neg_norm_gt`, `preLayerNorm_shell_tube_collapse_pos`,
     `preLayerNorm_shell_tube_collapse_neg`, `preLayerNorm_shell_tube_collapse_axis`,
     `preLayerNorm_exterior_shell_not_injective`: Unlike Pre-RMSNorm (which becomes injective on
     `{x | R ≤ ‖x‖}` as soon as `M < √(ε + R² / D)`), Pre-LayerNorm fails injectivity on EVERY
     exterior ball `{x | R < ‖x‖}` (`R ≥ 0`) whenever `M > √ε`, via the tubular collision pair
     `R • h ± δ* • e ↦ R • h` (`e ⊥ h`).
   - `preLayerNormResBlock_centered_cylinder_perp_lower_bound`,
     `preLayerNormResBlock_centered_cylinder_perp_upper_bound`,
     `preLayerNormResBlock_centered_cylinder_injective`: Replacing the total-norm shell
     `R ≤ ‖x‖` by the centered-cylinder exterior `R_perp ≤ ‖centerProj h x‖` rescues exact
     injectivity whenever `M_perp < √(ε + R_perp² / D)` — again with completely unconstrained
     parallel mean channel `z ↦ ⟪h, g z⟫`.
-/

namespace AtlasWhitebox.SwiGLU.PreLayerNormVsRMSNormInvertibility

open AtlasWhitebox.SwiGLU.LayerNormVsRMSNormQuotientSplit
open AtlasWhitebox.SwiGLU.ResidualBiLipschitzInvertibility
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-! ## Section 1: Pre-LayerNorm Residual Block & Triangular Invertibility Equivalences -/

section TriangularDecomposition

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Pre-LayerNorm residual block `F(x) = x + g(normVec D eps (centerProj h x))`, projecting out
the unit mean direction `h` before normalization. -/
noncomputable def preLayerNormResBlock (D eps : ℝ) (h : E) (g : E → E) (x : E) : E :=
  x + g (normVec D eps (centerProj h x))

/-- Autonomous residual block induced on the codimension-1 centered hyperplane
`CenteredSubspace h = (span{h})ᗮ`. -/
noncomputable def centeredResBlock (D eps : ℝ) (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (u : CenteredSubspace h) : CenteredSubspace h :=
  u + centerProjToSubspace h hh (g (normVec D eps (u : E)))

/-- Semi-conjugacy: projecting `preLayerNormResBlock` onto `CenteredSubspace h` factors strictly
through `centeredResBlock` (independent of the mean coordinate `⟪h, x⟫`). -/
theorem centerProjToSubspace_preLayerNormResBlock (D eps : ℝ) (h : E) (hh : ‖h‖ = 1)
    (g : E → E) (x : E) :
    centerProjToSubspace h hh (preLayerNormResBlock D eps h g x) =
      centeredResBlock D eps h hh g (centerProjToSubspace h hh x) := by
  unfold preLayerNormResBlock centeredResBlock
  rw [map_add]
  rfl

/-- Mean-axis evolution of `preLayerNormResBlock`: pure translation of `⟪h, x⟫` by a shift
depending only on `centerProj h x`. -/
theorem inner_mean_preLayerNormResBlock (D eps : ℝ) (h : E) (g : E → E) (x : E) :
    inner ℝ h (preLayerNormResBlock D eps h g x) =
      inner ℝ h x + inner ℝ h (g (normVec D eps (centerProj h x))) := by
  unfold preLayerNormResBlock
  rw [inner_add_right]

/-- Mean-shift equivariance: shifting the input by `α • h` shifts the Pre-LayerNorm residual output
by the exact same `α • h`. -/
theorem preLayerNormResBlock_mean_shift_equivariant (D eps : ℝ) (h : E) (hh : ‖h‖ = 1)
    (g : E → E) (x : E) (α : ℝ) :
    preLayerNormResBlock D eps h g (x + α • h) =
      preLayerNormResBlock D eps h g x + α • h := by
  unfold preLayerNormResBlock
  rw [centerProj_add_smul_self h x hh α]
  abel

/-- On `CenteredSubspace h`, `centeredResBlock` coincides literally with `prenormResBlock` applied
to the centered sublayer `a ↦ centerProjToSubspace h hh (g a)`. -/
theorem centeredResBlock_eq_prenormResBlock (D eps : ℝ) (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (u : CenteredSubspace h) :
    centeredResBlock D eps h hh g u =
      prenormResBlock D eps
        (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E))) u :=
  rfl

/-- **Triangular Injectivity Equivalence (`↔`):**
`preLayerNormResBlock` is injective on `E` if and only if `centeredResBlock` is injective on
`CenteredSubspace h`, completely independent of the parallel component `z ↦ ⟪h, g z⟫`. -/
theorem preLayerNormResBlock_injective_iff (D eps : ℝ) (h : E) (hh : ‖h‖ = 1) (g : E → E) :
    Function.Injective (preLayerNormResBlock D eps h g) ↔
      Function.Injective (centeredResBlock D eps h hh g) := by
  constructor
  · intro hinj u₁ u₂ hu
    let m₁ : ℝ := inner ℝ h (g (normVec D eps (u₁ : E)))
    let m₂ : ℝ := inner ℝ h (g (normVec D eps (u₂ : E)))
    let x₁ : E := (u₁ : E)
    let x₂ : E := (u₂ : E) + (m₁ - m₂) • h
    have hu₁ : centerProj h (u₁ : E) = (u₁ : E) :=
      centerProj_eq_self_of_inner_zero h (u₁ : E) ((mem_centeredSubspace_iff h (u₁ : E)).mp u₁.2)
    have hu₂ : centerProj h (u₂ : E) = (u₂ : E) :=
      centerProj_eq_self_of_inner_zero h (u₂ : E) ((mem_centeredSubspace_iff h (u₂ : E)).mp u₂.2)
    have hcx₁ : centerProj h x₁ = (u₁ : E) := hu₁
    have hcx₂ : centerProj h x₂ = (u₂ : E) := by
      dsimp only [x₂]
      rw [centerProj_add_smul_self h (u₂ : E) hh (m₁ - m₂), hu₂]
    have hcp_eq : centerProj h (preLayerNormResBlock D eps h g x₁) =
        centerProj h (preLayerNormResBlock D eps h g x₂) := by
      have h1 := congrArg Subtype.val (centerProjToSubspace_preLayerNormResBlock D eps h hh g x₁)
      have h2 := congrArg Subtype.val (centerProjToSubspace_preLayerNormResBlock D eps h hh g x₂)
      have hs1 : centerProjToSubspace h hh x₁ = u₁ := Subtype.ext hcx₁
      have hs2 : centerProjToSubspace h hh x₂ = u₂ := Subtype.ext hcx₂
      rw [hs1] at h1
      rw [hs2] at h2
      exact h1.trans ((congrArg Subtype.val hu).trans h2.symm)
    have hmean_eq : inner ℝ h (preLayerNormResBlock D eps h g x₁) =
        inner ℝ h (preLayerNormResBlock D eps h g x₂) := by
      rw [inner_mean_preLayerNormResBlock, inner_mean_preLayerNormResBlock, hcx₁, hcx₂]
      have hi1 : inner ℝ h x₁ = 0 := (mem_centeredSubspace_iff h (u₁ : E)).mp u₁.2
      have hi2 : inner ℝ h x₂ = m₁ - m₂ := by
        dsimp only [x₂]
        rw [inner_add_right, (mem_centeredSubspace_iff h (u₂ : E)).mp u₂.2, zero_add,
          real_inner_smul_right, real_inner_self_eq_norm_sq, hh, one_pow, mul_one]
      rw [hi1, hi2]
      dsimp only [m₁, m₂]
      ring
    have hFx_eq : preLayerNormResBlock D eps h g x₁ = preLayerNormResBlock D eps h g x₂ := by
      rw [← centerProj_add_mean_eq h (preLayerNormResBlock D eps h g x₁),
        ← centerProj_add_mean_eq h (preLayerNormResBlock D eps h g x₂), hmean_eq, hcp_eq]
    have hx_eq : x₁ = x₂ := hinj hFx_eq
    apply Subtype.ext
    calc (u₁ : E) = centerProj h x₁ := hcx₁.symm
      _ = centerProj h x₂ := congrArg (centerProj h) hx_eq
      _ = (u₂ : E) := hcx₂
  · intro hinj x y hxy
    have hperp : centeredResBlock D eps h hh g (centerProjToSubspace h hh x) =
        centeredResBlock D eps h hh g (centerProjToSubspace h hh y) := by
      rw [← centerProjToSubspace_preLayerNormResBlock, ← centerProjToSubspace_preLayerNormResBlock,
        hxy]
    have hcx : centerProj h x = centerProj h y := congrArg Subtype.val (hinj hperp)
    unfold preLayerNormResBlock at hxy
    rw [hcx] at hxy
    exact add_right_cancel hxy

/-- **Triangular Surjectivity Equivalence (`↔`):**
`preLayerNormResBlock` is surjective on `E` if and only if `centeredResBlock` is surjective on
`CenteredSubspace h`. -/
theorem preLayerNormResBlock_surjective_iff (D eps : ℝ) (h : E) (hh : ‖h‖ = 1) (g : E → E) :
    Function.Surjective (preLayerNormResBlock D eps h g) ↔
      Function.Surjective (centeredResBlock D eps h hh g) := by
  constructor
  · intro hsurj v
    obtain ⟨x, hx⟩ := hsurj (v : E)
    refine ⟨centerProjToSubspace h hh x, ?_⟩
    rw [← centerProjToSubspace_preLayerNormResBlock, hx]
    exact Subtype.ext (centerProj_eq_self_of_inner_zero h (v : E)
      ((mem_centeredSubspace_iff h (v : E)).mp v.2))
  · intro hsurj y
    obtain ⟨u, hu⟩ := hsurj (centerProjToSubspace h hh y)
    let m : ℝ := inner ℝ h y - inner ℝ h (g (normVec D eps (u : E)))
    let x : E := (u : E) + m • h
    have hcx : centerProj h x = (u : E) := by
      dsimp only [x]
      rw [centerProj_add_smul_self h (u : E) hh m]
      exact centerProj_eq_self_of_inner_zero h (u : E) ((mem_centeredSubspace_iff h (u : E)).mp u.2)
    refine ⟨x, ?_⟩
    have hcp : centerProj h (preLayerNormResBlock D eps h g x) = centerProj h y := by
      have h1 := congrArg Subtype.val (centerProjToSubspace_preLayerNormResBlock D eps h hh g x)
      have hs : centerProjToSubspace h hh x = u := Subtype.ext hcx
      rw [hs, hu] at h1
      exact h1
    have hmean : inner ℝ h (preLayerNormResBlock D eps h g x) = inner ℝ h y := by
      rw [inner_mean_preLayerNormResBlock, hcx]
      have hi : inner ℝ h x = m := by
        dsimp only [x]
        rw [inner_add_right, (mem_centeredSubspace_iff h (u : E)).mp u.2, zero_add,
          real_inner_smul_right, real_inner_self_eq_norm_sq, hh, one_pow, mul_one]
      rw [hi]
      dsimp only [m]
      ring
    rw [← centerProj_add_mean_eq h (preLayerNormResBlock D eps h g x),
      ← centerProj_add_mean_eq h y, hmean, hcp]

/-- **Triangular Bijectivity Equivalence (`↔`):**
`preLayerNormResBlock` is bijective on `E` if and only if `centeredResBlock` is bijective on
`CenteredSubspace h`. -/
theorem preLayerNormResBlock_bijective_iff (D eps : ℝ) (h : E) (hh : ‖h‖ = 1) (g : E → E) :
    Function.Bijective (preLayerNormResBlock D eps h g) ↔
      Function.Bijective (centeredResBlock D eps h hh g) :=
  and_congr (preLayerNormResBlock_injective_iff D eps h hh g)
    (preLayerNormResBlock_surjective_iff D eps h hh g)

end TriangularDecomposition

/-! ## Section 2: Unbounded Mean-Gain Bijectivity vs. Pre-RMSNorm 3-to-1 Collapse -/

section UnboundedMeanGainVsRMSNormCollapse

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Unbounded Mean-Gain Global Injectivity (`M_perp < √ε`):**
whenever the centered component `C_h ∘ g` is `M_perp`-Lipschitz (`M_perp < √ε`) on the centered
image ball `{a ∈ h⊥ | ‖a‖ ≤ √D}`, `preLayerNormResBlock` is globally injective on `E` — even if
the parallel mean component `z ↦ ⟪h, g z⟫` is unbounded or discontinuous. -/
theorem preLayerNormResBlock_global_injective_of_perp_ball_lip
    {D eps M_perp : ℝ} (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M_perp)
    (hM_lt : M_perp < Real.sqrt eps) (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (hLip_perp : ∀ a b : CenteredSubspace h, ‖(a : E)‖ ≤ Real.sqrt D → ‖(b : E)‖ ≤ Real.sqrt D →
      ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖a - b‖) :
    Function.Injective (preLayerNormResBlock D eps h g) := by
  rw [preLayerNormResBlock_injective_iff D eps h hh g]
  have hfun : centeredResBlock D eps h hh g =
      prenormResBlock (E := CenteredSubspace h) D eps
        (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E))) :=
    funext (centeredResBlock_eq_prenormResBlock D eps h hh g)
  rw [hfun]
  have hlt : M_perp / Real.sqrt eps < 1 := (div_lt_one (Real.sqrt_pos.mpr heps)).mpr hM_lt
  exact resBlock_injective (E := CenteredSubspace h) hlt
    (prenorm_sublayer_global_lipschitz_of_ball_lip (E := CenteredSubspace h)
      (h := fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E))) hD heps hM0
      (fun a b ha hb => by
        change ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖a - b‖
        exact hLip_perp a b ha hb))

/-- **Unbounded Mean-Gain Global Bijectivity (`M_perp < √ε`, complete Hilbert space):**
on any complete inner-product space `E`, `M_perp < √ε` on the centered image ball certifies global
bijectivity of `preLayerNormResBlock` with completely arbitrary (possibly unbounded or
discontinuous) parallel component `z ↦ ⟪h, g z⟫`. -/
theorem preLayerNormResBlock_global_bijective_of_perp_ball_lip [CompleteSpace E]
    {D eps M_perp : ℝ} (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M_perp)
    (hM_lt : M_perp < Real.sqrt eps) (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (hLip_perp : ∀ a b : CenteredSubspace h, ‖(a : E)‖ ≤ Real.sqrt D → ‖(b : E)‖ ≤ Real.sqrt D →
      ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖a - b‖) :
    Function.Bijective (preLayerNormResBlock D eps h g) := by
  rw [preLayerNormResBlock_bijective_iff D eps h hh g]
  have hfun : centeredResBlock D eps h hh g =
      prenormResBlock (E := CenteredSubspace h) D eps
        (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E))) :=
    funext (centeredResBlock_eq_prenormResBlock D eps h hh g)
  rw [hfun]
  haveI : CompleteSpace (CenteredSubspace h) :=
    (Submodule.isClosed_orthogonal (Submodule.span ℝ ({h} : Set E))).completeSpace_coe
  exact prenormResBlock_global_bijective_of_ball_lip (E := CenteredSubspace h) hD heps hM0 hM_lt
    (fun a b ha hb => by
      change ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖a - b‖
      exact hLip_perp a b ha hb)

/-- **Arbitrary Pure Mean-Write Global Bijectivity (no completeness or continuity required):**
for ANY scalar function `φ : E → ℝ` (even unbounded or discontinuous), `preLayerNormResBlock` with
pure mean-axis write `g(z) = φ(z) • h` is globally bijective on every inner-product space `E`. -/
theorem preLayerNormResBlock_arbitrary_mean_write_bijective (D eps : ℝ) (h : E) (hh : ‖h‖ = 1)
    (φ : E → ℝ) :
    Function.Bijective (preLayerNormResBlock D eps h (fun z => φ z • h)) := by
  rw [preLayerNormResBlock_bijective_iff D eps h hh]
  have hid : centeredResBlock D eps h hh (fun z => φ z • h) = id := by
    funext u
    apply Subtype.ext
    change (u : E) + centerProj h (φ (normVec D eps (u : E)) • h) = (u : E)
    rw [centerProj_smul_self h hh, add_zero]
  rw [hid]
  exact Function.bijective_id

/-- **Rank-1 Mean-Channel Pre-LayerNorm Bijectivity (unbounded `M_par`):**
for ANY gain `M_par : ℝ` (including `M_par > √ε`), the rank-1 mean channel
`g_par(z) = -(M_par * ⟪h, z⟫) • h` yields a globally bijective Pre-LayerNorm residual block. -/
theorem preLayerNormResBlock_meanChannel_bijective (D eps M_par : ℝ) (h : E) (hh : ‖h‖ = 1) :
    Function.Bijective (preLayerNormResBlock D eps h (fun z => -(M_par * inner ℝ h z) • h)) :=
  preLayerNormResBlock_arbitrary_mean_write_bijective D eps h hh (fun z => -(M_par * inner ℝ h z))

/-- Strict positivity of the collapse radius `δ* = √(D (M² - ε))` whenever `M > √ε`. -/
theorem collapseRadius_pos {D eps M : ℝ} (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M) :
    0 < Real.sqrt (D * (M ^ 2 - eps)) := by
  have hsq : eps < M ^ 2 := by
    nlinarith [Real.sq_sqrt heps.le, Real.sqrt_nonneg eps]
  exact Real.sqrt_pos.mpr (mul_pos hD (sub_pos.mpr hsq))

private theorem normScale_smul_unit_of_sq_eq {D eps M s : ℝ} {v : E}
    (hD : 0 < D) (hM_gt : Real.sqrt eps < M) (hv : ‖v‖ = 1)
    (hs : s ^ 2 = D * (M ^ 2 - eps)) :
    normScale D eps (s • v) = M := by
  have hM_pos : 0 < M := lt_of_le_of_lt (Real.sqrt_nonneg eps) hM_gt
  have hnorm_sq : ‖s • v‖ ^ 2 = D * (M ^ 2 - eps) := by
    rw [norm_smul, Real.norm_eq_abs, hv, mul_one, sq_abs, hs]
  unfold normScale
  rw [hnorm_sq, mul_div_cancel_left₀ _ hD.ne', show eps + (M ^ 2 - eps) = M ^ 2 by ring,
    Real.sqrt_sq hM_pos.le]

/-- **Pre-RMSNorm Mean-Channel Collapse (Positive Witness `+δ* • h ↦ 0`):**
for `M_par > √ε`, `prenormResBlock` with `g_par(z) = -(M_par * ⟪h, z⟫) • h` collapses
`+√(D (M_par² - ε)) • h` identically to `0`. -/
theorem prenormResBlock_meanChannel_collapse_pos {D eps M_par : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M_par) (h : E) (hh : ‖h‖ = 1) :
    prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h)
        (Real.sqrt (D * (M_par ^ 2 - eps)) • h) = 0 := by
  set δ := Real.sqrt (D * (M_par ^ 2 - eps))
  have hM_pos : 0 < M_par := lt_of_le_of_lt (Real.sqrt_nonneg eps) hM_gt
  have hsq : eps < M_par ^ 2 := by nlinarith [Real.sq_sqrt heps.le, Real.sqrt_nonneg eps]
  have hδ2 : δ ^ 2 = D * (M_par ^ 2 - eps) := Real.sq_sqrt (mul_pos hD (sub_pos.mpr hsq)).le
  have hsc : normScale D eps (δ • h) = M_par :=
    normScale_smul_unit_of_sq_eq hD hM_gt hh hδ2
  unfold prenormResBlock resBlock normVec
  dsimp only
  rw [hsc, smul_smul, real_inner_smul_right, real_inner_self_eq_norm_sq, hh, one_pow, mul_one,
    show M_par * (M_par⁻¹ * δ) = δ by field_simp [hM_pos.ne']]
  rw [neg_smul, add_neg_cancel]

/-- **Pre-RMSNorm Mean-Channel Collapse (Negative Witness `-δ* • h ↦ 0`):**
for `M_par > √ε`, `prenormResBlock` with `g_par(z) = -(M_par * ⟪h, z⟫) • h` collapses
`-√(D (M_par² - ε)) • h` identically to `0`. -/
theorem prenormResBlock_meanChannel_collapse_neg {D eps M_par : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M_par) (h : E) (hh : ‖h‖ = 1) :
    prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h)
        (-(Real.sqrt (D * (M_par ^ 2 - eps)) • h)) = 0 := by
  set δ := Real.sqrt (D * (M_par ^ 2 - eps))
  have hM_pos : 0 < M_par := lt_of_le_of_lt (Real.sqrt_nonneg eps) hM_gt
  have hsq : eps < M_par ^ 2 := by nlinarith [Real.sq_sqrt heps.le, Real.sqrt_nonneg eps]
  have hδ2 : (-δ) ^ 2 = D * (M_par ^ 2 - eps) := by
    rw [neg_sq]
    exact Real.sq_sqrt (mul_pos hD (sub_pos.mpr hsq)).le
  have hsc : normScale D eps ((-δ) • h) = M_par :=
    normScale_smul_unit_of_sq_eq hD hM_gt hh hδ2
  rw [← neg_smul]
  unfold prenormResBlock resBlock normVec
  dsimp only
  rw [hsc, smul_smul, real_inner_smul_right, real_inner_self_eq_norm_sq, hh, one_pow, mul_one,
    show -(M_par * (M_par⁻¹ * -δ)) = δ by field_simp [hM_pos.ne'], neg_smul, neg_add_cancel]

/-- **Pre-RMSNorm Mean-Channel Collapse (Origin Witness `0 ↦ 0`):**
`prenormResBlock` with `g_par(z) = -(M_par * ⟪h, z⟫) • h` fixes `0`. -/
theorem prenormResBlock_meanChannel_collapse_zero (D eps M_par : ℝ) (h : E) :
    prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h) (0 : E) = 0 := by
  unfold prenormResBlock resBlock normVec
  simp

/-- **Pre-RMSNorm Non-Injectivity on Rank-1 Mean Channel (`M_par > √ε`):**
contrasting directly with `preLayerNormResBlock_meanChannel_bijective`, Pre-RMSNorm fails
injectivity on `g_par` for every `M_par > √ε` (collapsing `{±δ* • h, 0}` 3-to-1 to `0`). -/
theorem prenormResBlock_meanChannel_not_injective {D eps M_par : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M_par) (h : E) (hh : ‖h‖ = 1) :
    ¬ Function.Injective (prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h)) := by
  intro hinj
  have h0 : prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h)
      (Real.sqrt (D * (M_par ^ 2 - eps)) • h) =
      prenormResBlock D eps (fun z => -(M_par * inner ℝ h z) • h) 0 := by
    rw [prenormResBlock_meanChannel_collapse_pos hD heps hM_gt h hh,
      prenormResBlock_meanChannel_collapse_zero]
  have heq : Real.sqrt (D * (M_par ^ 2 - eps)) • h = 0 := hinj h0
  rcases smul_eq_zero.mp heq with hδ0 | hh0
  · exact (collapseRadius_pos hD heps hM_gt).ne' hδ0
  · rw [hh0, norm_zero] at hh
    norm_num at hh

end UnboundedMeanGainVsRMSNormCollapse

/-! ## Section 3: Outer-Shell Collision Tube vs. Centered-Cylinder Injectivity Rescue -/

section ShellTubeVsCenteredCylinder

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Distinctness of the Pre-LayerNorm tubular collision pair `x_pos = R • h + δ* • e` and
`x_neg = R • h - δ* • e` for `M > √ε` and unit `e`. -/
theorem preLayerNorm_shell_tube_ne {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M)
    (h e : E) (he : ‖e‖ = 1) :
    R • h + Real.sqrt (D * (M ^ 2 - eps)) • e ≠
      R • h - Real.sqrt (D * (M ^ 2 - eps)) • e := by
  intro heq
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have h2 : (2 * δ) • e = 0 := by
    have hsub : (R • h + δ • e) - (R • h - δ • e) = 0 := sub_eq_zero.mpr heq
    have hrew : (R • h + δ • e) - (R • h - δ • e) = (2 * δ) • e := by
      rw [two_mul, add_smul]
      abel
    rwa [hrew] at hsub
  rcases smul_eq_zero.mp h2 with hδ0 | he0
  · linarith [collapseRadius_pos hD heps hM_gt]
  · rw [he0, norm_zero] at he
    norm_num at he

/-- The positive tubular point `R • h + δ* • e` lies strictly outside the closed ball of radius `R`
(`R < ‖x_pos‖`) for every `R ≥ 0`. -/
theorem preLayerNorm_shell_tube_pos_norm_gt {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M) (hR : 0 ≤ R)
    (h e : E) (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0) :
    R < ‖R • h + Real.sqrt (D * (M ^ 2 - eps)) • e‖ := by
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have hδ : 0 < δ := collapseRadius_pos hD heps hM_gt
  have hsq : ‖R • h + δ • e‖ ^ 2 = R ^ 2 + δ ^ 2 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      hh, he, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, hhe]
    ring
  nlinarith [norm_nonneg (R • h + δ • e), sq_pos_of_pos hδ]

/-- The negative tubular point `R • h - δ* • e` lies strictly outside the closed ball of radius `R`
(`R < ‖x_neg‖`) for every `R ≥ 0`. -/
theorem preLayerNorm_shell_tube_neg_norm_gt {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M) (hR : 0 ≤ R)
    (h e : E) (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0) :
    R < ‖R • h - Real.sqrt (D * (M ^ 2 - eps)) • e‖ := by
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have hδ : 0 < δ := collapseRadius_pos hD heps hM_gt
  have hsq : ‖R • h - δ • e‖ ^ 2 = R ^ 2 + δ ^ 2 := by
    rw [norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      hh, he, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, hhe]
    ring
  nlinarith [norm_nonneg (R • h - δ • e), sq_pos_of_pos hδ]

/-- **Pre-LayerNorm Outer-Shell Tube Collapse (Positive Branch `R • h + δ* • e ↦ R • h`):**
for `g(z) = -(M • z)` with `M > √ε`, Pre-LayerNorm maps `R • h + δ* • e` identically onto `R • h`
at EVERY mean height `R : ℝ`. -/
theorem preLayerNorm_shell_tube_collapse_pos {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M)
    (h e : E) (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0) :
    preLayerNormResBlock D eps h (fun z => -(M • z))
        (R • h + Real.sqrt (D * (M ^ 2 - eps)) • e) = R • h := by
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have hM_pos : 0 < M := lt_of_le_of_lt (Real.sqrt_nonneg eps) hM_gt
  have hsq : eps < M ^ 2 := by nlinarith [Real.sq_sqrt heps.le, Real.sqrt_nonneg eps]
  have hδ2 : δ ^ 2 = D * (M ^ 2 - eps) := Real.sq_sqrt (mul_pos hD (sub_pos.mpr hsq)).le
  have hcp : centerProj h (R • h + δ • e) = δ • e := by
    rw [map_add, centerProj_smul_self h hh R, zero_add,
      centerProj_eq_self_of_inner_zero h (δ • e) (by rw [real_inner_smul_right, hhe, mul_zero])]
  have hsc : normScale D eps (δ • e) = M :=
    normScale_smul_unit_of_sq_eq hD hM_gt he hδ2
  unfold preLayerNormResBlock normVec
  dsimp only
  rw [hcp, hsc, smul_smul, smul_smul,
    show M * M⁻¹ * δ = δ by field_simp [hM_pos.ne']]
  abel

/-- **Pre-LayerNorm Outer-Shell Tube Collapse (Negative Branch `R • h - δ* • e ↦ R • h`):**
for `g(z) = -(M • z)` with `M > √ε`, Pre-LayerNorm maps `R • h - δ* • e` identically onto `R • h`
at EVERY mean height `R : ℝ`. -/
theorem preLayerNorm_shell_tube_collapse_neg {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M)
    (h e : E) (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0) :
    preLayerNormResBlock D eps h (fun z => -(M • z))
        (R • h - Real.sqrt (D * (M ^ 2 - eps)) • e) = R • h := by
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have hM_pos : 0 < M := lt_of_le_of_lt (Real.sqrt_nonneg eps) hM_gt
  have hsq : eps < M ^ 2 := by nlinarith [Real.sq_sqrt heps.le, Real.sqrt_nonneg eps]
  have hδ2 : (-δ) ^ 2 = D * (M ^ 2 - eps) := by
    rw [neg_sq]
    exact Real.sq_sqrt (mul_pos hD (sub_pos.mpr hsq)).le
  have hcp : centerProj h (R • h - δ • e) = (-δ) • e := by
    rw [sub_eq_add_neg, ← neg_smul, map_add, centerProj_smul_self h hh R, zero_add,
      centerProj_eq_self_of_inner_zero h ((-δ) • e)
        (by rw [real_inner_smul_right, hhe, mul_zero])]
  have hsc : normScale D eps ((-δ) • e) = M :=
    normScale_smul_unit_of_sq_eq hD hM_gt he hδ2
  unfold preLayerNormResBlock normVec
  dsimp only
  rw [hcp, hsc, smul_smul, smul_smul,
    show M * M⁻¹ * -δ = -δ by field_simp [hM_pos.ne'], neg_smul, neg_neg]
  abel

/-- On the mean axis itself, `preLayerNormResBlock` with `g(z) = -(M • z)` fixes `R • h`,
completing the 3-to-1 tubular slice collapse `{R • h, R • h ± δ* • e} ↦ R • h`. -/
theorem preLayerNorm_shell_tube_collapse_axis (D eps M R : ℝ) (h : E) (hh : ‖h‖ = 1) :
    preLayerNormResBlock D eps h (fun z => -(M • z)) (R • h) = R • h := by
  unfold preLayerNormResBlock normVec
  dsimp only
  rw [centerProj_smul_self h hh R, smul_zero, smul_zero, neg_zero, add_zero]

/-- **Exterior-Shell Injectivity Failure for Pre-LayerNorm (all `R ≥ 0`):**
contrasting directly with `ResidualBiLipschitzInvertibility.prenormResBlock_shell_injective`,
Pre-LayerNorm is NOT injective on the strict exterior `{x : E | R < ‖x‖}` for ANY radius `R ≥ 0`
whenever `M > √ε` and `dim E ≥ 2` (`e ⊥ h`). -/
theorem preLayerNorm_exterior_shell_not_injective {D eps M R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hM_gt : Real.sqrt eps < M) (hR : 0 ≤ R)
    (h e : E) (hh : ‖h‖ = 1) (he : ‖e‖ = 1) (hhe : inner ℝ h e = 0) :
    ¬ Set.InjOn (preLayerNormResBlock D eps h (fun z => -(M • z))) {x : E | R < ‖x‖} := by
  intro hinj
  set δ := Real.sqrt (D * (M ^ 2 - eps))
  have hpos_mem : R • h + δ • e ∈ {x : E | R < ‖x‖} :=
    preLayerNorm_shell_tube_pos_norm_gt hD heps hM_gt hR h e hh he hhe
  have hneg_mem : R • h - δ • e ∈ {x : E | R < ‖x‖} :=
    preLayerNorm_shell_tube_neg_norm_gt hD heps hM_gt hR h e hh he hhe
  have heq : preLayerNormResBlock D eps h (fun z => -(M • z)) (R • h + δ • e) =
      preLayerNormResBlock D eps h (fun z => -(M • z)) (R • h - δ • e) := by
    rw [preLayerNorm_shell_tube_collapse_pos hD heps hM_gt h e hh he hhe,
      preLayerNorm_shell_tube_collapse_neg hD heps hM_gt h e hh he hhe]
  exact preLayerNorm_shell_tube_ne hD heps hM_gt h e he (hinj hpos_mem hneg_mem heq)

/-- **Centered-Cylinder Lower Bi-Lipschitz Bound (`R_perp ≤ ‖centerProj h x‖`):**
on the centered cylinder `{x | R_perp ≤ ‖C_h x‖}`, the centered output separation satisfies
`(1 - M_perp / √(ε + R_perp² / D)) * ‖C_h x - C_h y‖ ≤ ‖C_h(F x) - C_h(F y)‖`. -/
theorem preLayerNormResBlock_centered_cylinder_perp_lower_bound {D eps R_perp M_perp : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hRp : 0 ≤ R_perp) (hMp0 : 0 ≤ M_perp)
    (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (hLip_perp : ∀ a b : E, ‖centerProj h (g a) - centerProj h (g b)‖ ≤ M_perp * ‖a - b‖)
    {x y : E} (hx : R_perp ≤ ‖centerProj h x‖) (hy : R_perp ≤ ‖centerProj h y‖) :
    (1 - M_perp / Real.sqrt (eps + R_perp ^ 2 / D)) * ‖centerProj h x - centerProj h y‖ ≤
      ‖centerProj h (preLayerNormResBlock D eps h g x) -
        centerProj h (preLayerNormResBlock D eps h g y)‖ := by
  let ux : CenteredSubspace h := centerProjToSubspace h hh x
  let uy : CenteredSubspace h := centerProjToSubspace h hh y
  have hlo := (prenormResBlock_shell_bilipschitz
    (E := CenteredSubspace h)
    (h := fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
    hD heps hRp hMp0
    (fun a b => by
      change ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖(a : E) - (b : E)‖
      exact hLip_perp (a : E) (b : E))
    (x := ux) (y := uy) hx hy).1
  have hfx : centerProjToSubspace h hh (preLayerNormResBlock D eps h g x) =
      prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
        ux :=
    centerProjToSubspace_preLayerNormResBlock D eps h hh g x
  have hfy : centerProjToSubspace h hh (preLayerNormResBlock D eps h g y) =
      prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
        uy :=
    centerProjToSubspace_preLayerNormResBlock D eps h hh g y
  rw [← hfx, ← hfy] at hlo
  exact hlo

/-- **Centered-Cylinder Upper Bi-Lipschitz Bound (`R_perp ≤ ‖centerProj h x‖`):**
on the centered cylinder `{x | R_perp ≤ ‖C_h x‖}`, the centered output separation satisfies
`‖C_h(F x) - C_h(F y)‖ ≤ (1 + M_perp / √(ε + R_perp² / D)) * ‖C_h x - C_h y‖`. -/
theorem preLayerNormResBlock_centered_cylinder_perp_upper_bound {D eps R_perp M_perp : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hRp : 0 ≤ R_perp) (hMp0 : 0 ≤ M_perp)
    (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (hLip_perp : ∀ a b : E, ‖centerProj h (g a) - centerProj h (g b)‖ ≤ M_perp * ‖a - b‖)
    {x y : E} (hx : R_perp ≤ ‖centerProj h x‖) (hy : R_perp ≤ ‖centerProj h y‖) :
    ‖centerProj h (preLayerNormResBlock D eps h g x) -
        centerProj h (preLayerNormResBlock D eps h g y)‖ ≤
      (1 + M_perp / Real.sqrt (eps + R_perp ^ 2 / D)) * ‖centerProj h x - centerProj h y‖ := by
  let ux : CenteredSubspace h := centerProjToSubspace h hh x
  let uy : CenteredSubspace h := centerProjToSubspace h hh y
  have hhi := (prenormResBlock_shell_bilipschitz
    (E := CenteredSubspace h)
    (h := fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
    hD heps hRp hMp0
    (fun a b => by
      change ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖(a : E) - (b : E)‖
      exact hLip_perp (a : E) (b : E))
    (x := ux) (y := uy) hx hy).2
  have hfx : centerProjToSubspace h hh (preLayerNormResBlock D eps h g x) =
      prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
        ux :=
    centerProjToSubspace_preLayerNormResBlock D eps h hh g x
  have hfy : centerProjToSubspace h hh (preLayerNormResBlock D eps h g y) =
      prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
        uy :=
    centerProjToSubspace_preLayerNormResBlock D eps h hh g y
  rw [← hfx, ← hfy] at hhi
  exact hhi

/-- **Centered-Cylinder Injectivity Rescue (`M_perp < √(ε + R_perp² / D)`):**
on the centered cylinder `{x : E | R_perp ≤ ‖centerProj h x‖}`, `preLayerNormResBlock` is strictly
injective whenever `M_perp < √(ε + R_perp² / D)` (even when `M_perp ≥ √ε` near the mean axis and
with arbitrary unconstrained parallel component `z ↦ ⟪h, g z⟫`). -/
theorem preLayerNormResBlock_centered_cylinder_injective {D eps R_perp M_perp : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hRp : 0 ≤ R_perp) (hMp0 : 0 ≤ M_perp)
    (hMp_lt : M_perp < Real.sqrt (eps + R_perp ^ 2 / D))
    (h : E) (hh : ‖h‖ = 1) (g : E → E)
    (hLip_perp : ∀ a b : E, ‖centerProj h (g a) - centerProj h (g b)‖ ≤ M_perp * ‖a - b‖)
    {x y : E} (hx : R_perp ≤ ‖centerProj h x‖) (hy : R_perp ≤ ‖centerProj h y‖)
    (heq : preLayerNormResBlock D eps h g x = preLayerNormResBlock D eps h g y) :
    x = y := by
  let ux : CenteredSubspace h := centerProjToSubspace h hh x
  let uy : CenteredSubspace h := centerProjToSubspace h hh y
  have hperp_eq :
      prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
          ux =
        prenormResBlock D eps (fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
          uy := by
    rw [← centeredResBlock_eq_prenormResBlock, ← centeredResBlock_eq_prenormResBlock,
      ← centerProjToSubspace_preLayerNormResBlock, ← centerProjToSubspace_preLayerNormResBlock,
      heq]
  have hu_eq : ux = uy := prenormResBlock_shell_injective
    (E := CenteredSubspace h)
    (h := fun a : CenteredSubspace h => centerProjToSubspace h hh (g (a : E)))
    hD heps hRp hMp0 hMp_lt
    (fun a b => by
      change ‖centerProj h (g (a : E)) - centerProj h (g (b : E))‖ ≤ M_perp * ‖(a : E) - (b : E)‖
      exact hLip_perp (a : E) (b : E))
    hx hy hperp_eq
  have hcx : centerProj h x = centerProj h y := congrArg Subtype.val hu_eq
  unfold preLayerNormResBlock at heq
  rw [hcx] at heq
  exact add_right_cancel heq

end ShellTubeVsCenteredCylinder

end AtlasWhitebox.SwiGLU.PreLayerNormVsRMSNormInvertibility
