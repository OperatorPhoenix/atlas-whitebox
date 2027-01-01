import Mathlib
import AtlasWhitebox.Superposition.TopKRouterPolytope.ConeAndWallBall

/-!
# Exact Router-Mask Gauge Group `(ℝ_{>0} × O(V)) ⋉ V`

Defines the positive-scaling, uniform-shift, and orthogonal-rotation generators (`scaleRouter`,
`shiftRouter`, `rotateRouter`), bundles them into the semidirect-product gauge group
`RouterGauge V`, proves exact cone and wall-distance invariance under the full group action, and
records the explicit finite-dimensional orthogonal matrix corollaries.
-/

namespace AtlasWhitebox.Superposition.TopKRouterPolytope

open scoped BigOperators Matrix
open Finset

section RouterGaugeGroup

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*}

/-- Positive global scaling of router weights: `W_i ↦ α • W_i`. -/
def scaleRouter (α : ℝ) (W : ι → V) : ι → V :=
  fun i => α • W i

/-- Uniform per-input logit shift across all experts: `W_i ↦ W_i + c` (adds `⟨c, x⟩` to every
expert logit). -/
def shiftRouter (c : V) (W : ι → V) : ι → V :=
  fun i => W i + c

/-- Orthogonal transport of router rows: `W_i ↦ Q (W_i)` for `Q ∈ O(V)`. -/
def rotateRouter (Q : V ≃ₗᵢ[ℝ] V) (W : ι → V) : ι → V :=
  fun i => Q (W i)

theorem topKCone_scaleRouter (W : ι → V) (S : Finset ι) {α : ℝ} (hα : 0 < α) :
    TopKCone (scaleRouter α W) S = TopKCone W S := by
  ext x
  simp only [TopKCone, scaleRouter, Set.mem_setOf_eq, ← smul_sub, real_inner_smul_left]
  exact ⟨fun h i hi j hj => (mul_pos_iff_of_pos_left hα).mp (h i hi j hj),
    fun h i hi j hj => mul_pos hα (h i hi j hj)⟩

theorem wallDist_scaleRouter (W : ι → V) {α : ℝ} (hα : 0 < α) (x : V) (p : ι × ι) :
    wallDist (scaleRouter α W) x p = wallDist W x p := by
  simp only [wallDist, scaleRouter, ← smul_sub, real_inner_smul_left, norm_smul,
    Real.norm_eq_abs, abs_of_pos hα]
  exact mul_div_mul_left _ _ hα.ne'

theorem topKRadius_scaleRouter [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) {α : ℝ} (hα : 0 < α) (x : V) :
    topKRadius (scaleRouter α W) S hwall x = topKRadius W S hwall x :=
  Finset.inf'_congr hwall rfl fun p _ => wallDist_scaleRouter W hα x p

theorem topKCone_shiftRouter (W : ι → V) (S : Finset ι) (c : V) :
    TopKCone (shiftRouter c W) S = TopKCone W S := by
  ext x; simp only [TopKCone, shiftRouter, Set.mem_setOf_eq, add_sub_add_right_eq_sub]

theorem wallDist_shiftRouter (W : ι → V) (c x : V) (p : ι × ι) :
    wallDist (shiftRouter c W) x p = wallDist W x p := by
  simp only [wallDist, shiftRouter, add_sub_add_right_eq_sub]

theorem topKRadius_shiftRouter [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) (c x : V) :
    topKRadius (shiftRouter c W) S hwall x = topKRadius W S hwall x :=
  Finset.inf'_congr hwall rfl fun p _ => wallDist_shiftRouter W c x p

theorem mem_topKCone_rotateRouter_iff (W : ι → V) (S : Finset ι) (Q : V ≃ₗᵢ[ℝ] V) (x : V) :
    Q x ∈ TopKCone (rotateRouter Q W) S ↔ x ∈ TopKCone W S := by
  simp only [TopKCone, rotateRouter, Set.mem_setOf_eq, ← map_sub, Q.inner_map_map]

theorem topKCone_rotateRouter (W : ι → V) (S : Finset ι) (Q : V ≃ₗᵢ[ℝ] V) :
    TopKCone (rotateRouter Q W) S = Q '' TopKCone W S := by
  ext y
  exact ⟨fun hy => ⟨Q.symm y, by rwa [← mem_topKCone_rotateRouter_iff W S Q (Q.symm y), Q.apply_symm_apply],
      Q.apply_symm_apply y⟩,
    fun ⟨x, hx, hxy⟩ => hxy ▸ (mem_topKCone_rotateRouter_iff W S Q x).mpr hx⟩

theorem wallDist_rotateRouter (W : ι → V) (Q : V ≃ₗᵢ[ℝ] V) (x : V) (p : ι × ι) :
    wallDist (rotateRouter Q W) (Q x) p = wallDist W x p := by
  simp only [wallDist, rotateRouter, ← map_sub, Q.inner_map_map, Q.norm_map]

theorem topKRadius_rotateRouter [Fintype ι] [DecidableEq ι] (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) (Q : V ≃ₗᵢ[ℝ] V) (x : V) :
    topKRadius (rotateRouter Q W) S hwall (Q x) = topKRadius W S hwall x :=
  Finset.inf'_congr hwall rfl fun p _ => wallDist_rotateRouter W Q x p

/-- The exact router-mask gauge group `(ℝ_{>0} × O(V)) ⋉ V`: an element `g = (α, c, Q)` acts on
router rows by `W_i ↦ α • Q (W_i) + c` and simultaneously on inputs by `x ↦ Q x`. -/
structure RouterGauge (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V] where
  scale : ℝ
  scale_pos : 0 < scale
  shift : V
  orth : V ≃ₗᵢ[ℝ] V

namespace RouterGauge

@[ext]
theorem ext {g₁ g₂ : RouterGauge V} (hs : g₁.scale = g₂.scale) (hc : g₁.shift = g₂.shift)
    (ho : g₁.orth = g₂.orth) : g₁ = g₂ := by
  cases g₁; cases g₂; cases hs; cases hc; cases ho; rfl

/-- Gauge action on router rows: `(α, c, Q) · W := fun i => α • Q (W i) + c`. -/
def actW (g : RouterGauge V) (W : ι → V) : ι → V :=
  fun i => g.scale • g.orth (W i) + g.shift

/-- Simultaneous gauge action on inputs: `(α, c, Q) · x := Q x`. -/
def actX (g : RouterGauge V) (x : V) : V :=
  g.orth x

noncomputable instance : Group (RouterGauge V) where
  one := ⟨1, zero_lt_one, 0, LinearIsometryEquiv.refl ℝ V⟩
  mul g₁ g₂ :=
    ⟨g₁.scale * g₂.scale, mul_pos g₁.scale_pos g₂.scale_pos,
      g₁.scale • g₁.orth g₂.shift + g₁.shift, g₂.orth.trans g₁.orth⟩
  inv g :=
    ⟨g.scale⁻¹, inv_pos.mpr g.scale_pos, -(g.scale⁻¹ • g.orth.symm g.shift), g.orth.symm⟩
  mul_assoc g₁ g₂ g₃ := RouterGauge.ext (mul_assoc _ _ _) (by
    change (g₁.scale * g₂.scale) • g₁.orth (g₂.orth g₃.shift) +
        (g₁.scale • g₁.orth g₂.shift + g₁.shift) =
      g₁.scale • g₁.orth (g₂.scale • g₂.orth g₃.shift + g₂.shift) + g₁.shift
    simp only [map_add, map_smul, smul_add, smul_smul, add_assoc]) (by ext _; rfl)
  one_mul g := RouterGauge.ext (one_mul _) (by
    change (1 : ℝ) • (LinearIsometryEquiv.refl ℝ V) g.shift + 0 = g.shift; simp) (by ext _; rfl)
  mul_one g := RouterGauge.ext (mul_one _) (by
    change g.scale • g.orth 0 + g.shift = g.shift; simp) (by ext _; rfl)
  inv_mul_cancel g := RouterGauge.ext (inv_mul_cancel₀ g.scale_pos.ne') (by
    change g.scale⁻¹ • g.orth.symm g.shift + -(g.scale⁻¹ • g.orth.symm g.shift) = 0; simp)
    (by ext v; change g.orth.symm (g.orth v) = v; simp)

theorem actW_one (W : ι → V) : (1 : RouterGauge V).actW W = W := by
  ext i; change (1 : ℝ) • (LinearIsometryEquiv.refl ℝ V) (W i) + 0 = W i; simp

theorem actW_mul (g₁ g₂ : RouterGauge V) (W : ι → V) :
    (g₁ * g₂).actW W = g₁.actW (g₂.actW W) := by
  ext i
  change (g₁.scale * g₂.scale) • g₁.orth (g₂.orth (W i)) +
      (g₁.scale • g₁.orth g₂.shift + g₁.shift) =
    g₁.scale • g₁.orth (g₂.scale • g₂.orth (W i) + g₂.shift) + g₁.shift
  simp only [map_add, map_smul, smul_add, smul_smul, add_assoc]

theorem actX_one (x : V) : (1 : RouterGauge V).actX x = x := rfl

theorem actX_mul (g₁ g₂ : RouterGauge V) (x : V) :
    (g₁ * g₂).actX x = g₁.actX (g₂.actX x) := rfl

theorem actW_eq_comp (g : RouterGauge V) (W : ι → V) :
    g.actW W = shiftRouter g.shift (scaleRouter g.scale (rotateRouter g.orth W)) :=
  rfl

/-- **Full Router Gauge Invariance of Top-`k` Cones:** Simultaneous `(α > 0, shift c, orthogonal Q)`
gauge transport preserves strict Top-`k` routing membership identically. -/
theorem mem_topKCone_iff (g : RouterGauge V) (W : ι → V) (S : Finset ι) (x : V) :
    g.actX x ∈ TopKCone (g.actW W) S ↔ x ∈ TopKCone W S := by
  rw [actW_eq_comp, topKCone_shiftRouter, topKCone_scaleRouter _ _ g.scale_pos,
    actX, mem_topKCone_rotateRouter_iff]

/-- **Full Router Gauge Invariance of the Exact Wall-Distance Radius:** Even the Euclidean margin
ball radius `r*(x, S)` is strictly invariant under the entire gauge group `(α > 0, c, Q)`. -/
theorem topKRadius_eq [Fintype ι] [DecidableEq ι] (g : RouterGauge V) (W : ι → V) (S : Finset ι)
    (hwall : (wallPairs S).Nonempty) (x : V) :
    topKRadius (g.actW W) S hwall (g.actX x) = topKRadius W S hwall x := by
  rw [actW_eq_comp, topKRadius_shiftRouter, topKRadius_scaleRouter _ _ hwall g.scale_pos,
    actX, topKRadius_rotateRouter]

end RouterGauge

/-- Explicit finite-dimensional matrix form of simultaneous orthogonal transport: if `Qᵀ * Q = 1`
(so `Q ∈ O(d)`), then `(W * Qᵀ) *ᵥ (Q *ᵥ x) = W *ᵥ x`, leaving every router logit and Top-`k` cone
identically unchanged. -/
theorem matrix_orthogonal_router_invariant {E d : ℕ} (W : Matrix (Fin E) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    (W * Qᵀ).mulVec (Q.mulVec x) = W.mulVec x := by
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]

/-- Companion matrix form `(W * Q) *ᵥ (Qᵀ *ᵥ x) = W *ᵥ x` when `Q * Qᵀ = 1`. -/
theorem matrix_orthogonal_router_invariant_right {E d : ℕ} (W : Matrix (Fin E) (Fin d) ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Q * Qᵀ = 1) (x : Fin d → ℝ) :
    (W * Q).mulVec (Qᵀ.mulVec x) = W.mulVec x := by
  rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]

end RouterGaugeGroup

end AtlasWhitebox.Superposition.TopKRouterPolytope
