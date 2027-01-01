import Mathlib
import AtlasWhitebox.DecisionContracts.ReadoutConvexity
import AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
import AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

/-!
# Exact Conic-Section & Two-Sheeted Hyperboloid Classification of Pre-Norm Decision Boundaries

Machine-checked, `0 sorry` exact geometric classification of Pre-Norm linear readout boundaries
`NormalizedRegionLift.read D eps w b x = b + ⟨w, x⟩ / √(ε + ‖x‖² / D) = 0` and multi-class
Pre-Norm router/classifier pairwise walls `r_i(x) = r_j(x)` on arbitrary real inner-product
spaces `E`, bridging `VerificationKernel.Mechanics.Recovered.NormalizedRegionLift`,
`AtlasWhitebox.DecisionContracts.ReadoutConvexity`, `AtlasWhitebox.SwiGLU.PreNormBlockExactComposition`,
and `AtlasWhitebox.Descent.NormalizedMechanicsInhabitant`:

1. **Exact Quadric Lifting & Canonical Hyperboloid Equation (Section 1):**
   - `prenormRead_zero_iff_quadric`:
     `NormalizedRegionLift.read D eps w b x = 0 ↔ 0 ≤ -(b * ⟨w, x⟩) ∧ ⟨w, x⟩² = b² (ε + ‖x‖² / D)`.
   - `prenormRead_zero_canonical_hyperbola`: in axial–orthogonal coordinates `(t, x_⊥)` along
     `e = ‖w‖⁻¹ • w`, the boundary satisfies `(D ‖w‖² - b²) t² - b² ‖x_⊥‖² = D ε b²`.
   - `prenormRead_zero_iff_hyperplane_of_bias_zero` & `prenormRead_boundary_eq_hyperplane_iff`:
     the boundary equals the flat hyperplane `{x | ⟨w, x⟩ = 0}` **if and only if** `b = 0`.
   - `prenormRead_ne_zero_of_saturated`: when `b ≠ 0` and `‖w‖ √D ≤ |b|`, the boundary is empty (`∅`).
2. **Active Two-Sheeted Hyperboloid Sheet (`0 < |b| < ‖w‖ √D`, Section 2):**
   - **Exact Apex / Unique Minimum-Norm Boundary Point:**
     `apexRadius D eps w b = |b| √(ε D) / √(D ‖w‖² - b²)` (bridged identically to
     `NormalizedMechanicsInhabitant.critRadius D eps ‖w‖ b 0 0` via `apexRadius_eq_critRadius_zero`),
     `apexPoint_mem_boundary`, `apexPoint_norm_eq`, `apexRadius_le_norm_of_boundary`, and
     `apexPoint_unique_min_norm` (`‖x‖ = apexRadius ↔ x = apexPoint`).
   - **Exact Asymptotic Cone Half-Angle:**
     `asymptoticCosine D w b = |b| / (‖w‖ √D)`: strictly lower-bounds `|⟨w, x⟩| / (‖w‖ ‖x‖)` on
     the entire sheet (`boundary_cosine_gt_asymptotic_cone`), and is approached asymptotically along
     every meridian curve `sheetPoint` as `s → ∞` (`boundary_cosine_tendsto_asymptotic_cone`).
   - **Exact Vertex Normal Curvature & Osculating Paraboloid Envelope:**
     `vertexCurvature D eps w b = |b| / √(ε D (D ‖w‖² - b²))`, with exact deflection identity
     `sheetPoint_axial_deflection_eq`, global paraboloid bound `sheetPoint_osculating_paraboloid_le`,
     and exact second-order limit `sheetPoint_vertex_curvature_tendsto`.
   - **Strict Monotonicity in `|b|`:** `apexRadius`, `vertexCurvature`, and `asymptoticCosine` all
     increase strictly with `|b|` (`hyperboloid_invariants_strictMono_abs_bias`).
3. **Complete 3-Regime Boundary Trichotomy (Section 3):**
   - `prenormRead_boundary_trichotomy`: partitions all `b ∈ ℝ` (for `w ≠ 0`) into flat hyperplane
     (`b = 0`), curved single hyperboloid sheet (`0 < |b| < ‖w‖ √D`), and empty saturated boundary
     (`‖w‖ √D ≤ |b|`).
4. **Multi-Class Pre-Norm Pairwise Router Boundary Curvature (`PreNormBlockExactComposition`, Section 4):**
   - `normRouterBoundary_eq_prenormRead_zero`, `normRouterBoundary_flat_iff` (flat `↔ b_i = b_j`),
     `normRouterBoundary_hyperboloid_apex`, `normRouterBoundary_empty_of_bias_capture`, and
     `normRouterBoundary_curvature_strictMono_in_bias_gap`, quantifying the exact geometric
     curvature induced by auxiliary-loss-free load-balancing (ALF-LB) router biases
     (DeepSeek-V3 `arXiv:2408.15664`; cf. Gupta et al. `arXiv:2409.12951`, Han & Zhong `arXiv:2512.03915`).

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary expert/class
index types `ι`, symbolic parameters `D, ε, w, b`; zero stored weights or empirical fixtures).
-/

namespace AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts AtlasWhitebox.Descent

open VerificationKernel.Mechanics.Recovered
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition
open AtlasWhitebox.Descent.NormalizedMechanicsInhabitant

noncomputable section

/-! ## Section 1: Exact Quadric Lifting & Canonical Hyperboloid Equation -/

section QuadricLifting

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- `NormalizedRegionLift.scale` is definitionally identical to `ReadoutConvexity.normScale`. -/
theorem regionLift_scale_eq_normScale (D eps : ℝ) (x : E) :
    NormalizedRegionLift.scale D eps x = normScale D eps x :=
  rfl

/-- Bridge from `NormalizedRegionLift.read` to `NormalizedReadBall.read` when `w ≠ 0`
(`A = ‖w‖`, unit direction `e = ‖w‖⁻¹ • w`). -/
theorem prenormRead_eq_normalizedReadBall (D eps : ℝ) {w : E} (hw : w ≠ 0) (b : ℝ) (x : E) :
    NormalizedRegionLift.read D eps w b x =
      NormalizedReadBall.read D eps ‖w‖ b (‖w‖⁻¹ • w) x := by
  have hwn : ‖w‖ ≠ 0 := norm_ne_zero_iff.mpr hw
  rw [ReadoutConvexity.read_eq_logit_normVec, smul_smul, mul_inv_cancel₀ hwn, one_smul]
  unfold NormalizedRegionLift.read NormalizedRegionLift.scale
    ReadoutConvexity.normVec ReadoutConvexity.normScale
  rw [real_inner_smul_right, div_eq_mul_inv, mul_comm]

/-- **Exact Quadric Lifting Identity:**
`b + ⟨w, x⟩ / σ(x) = 0` holds **if and only if** `⟨w, x⟩` opposes the sign of `b`
(`0 ≤ -(b * ⟨w, x⟩)`) AND satisfies the quadratic hypersurface equation
`⟨w, x⟩² = b² (ε + ‖x‖² / D)`. -/
theorem prenormRead_zero_iff_quadric {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (w : E) (b : ℝ) (x : E) :
    NormalizedRegionLift.read D eps w b x = 0 ↔
      0 ≤ -(b * inner ℝ w x) ∧ (inner ℝ w x) ^ 2 = b ^ 2 * (eps + ‖x‖ ^ 2 / D) := by
  have hσ : 0 < normScale D eps x := normScale_pos hD heps x
  have hσ2 : (normScale D eps x) ^ 2 = eps + ‖x‖ ^ 2 / D := normScale_sq hD heps.le x
  change b + inner ℝ w x / normScale D eps x = 0 ↔ _
  constructor
  · intro h0
    have hmul : inner ℝ w x = -(b * normScale D eps x) := by
      have h1 : inner ℝ w x / normScale D eps x = -b := by linarith
      have h2 := (div_eq_iff hσ.ne').mp h1
      linarith
    refine ⟨?_, ?_⟩
    · rw [hmul]
      have : -(b * -(b * normScale D eps x)) = b ^ 2 * normScale D eps x := by ring
      rw [this]
      exact mul_nonneg (sq_nonneg b) hσ.le
    · rw [hmul]
      calc (-(b * normScale D eps x)) ^ 2 = b ^ 2 * (normScale D eps x) ^ 2 := by ring
        _ = b ^ 2 * (eps + ‖x‖ ^ 2 / D) := by rw [hσ2]
  · rintro ⟨hsign, hsq⟩
    have hsq' : (inner ℝ w x) ^ 2 = (-(b * normScale D eps x)) ^ 2 := by
      rw [hsq, ← hσ2]; ring
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq' with hpos | hneg
    · rw [hpos]
      have : -(b * normScale D eps x) / normScale D eps x = -b := by
        field_simp [hσ.ne']
      linarith
    · have hinner : inner ℝ w x = b * normScale D eps x := by linarith
      rw [hinner] at hsign
      have hb0 : b = 0 := by
        have hbn : b ^ 2 * normScale D eps x ≤ 0 := by linarith
        have hb2 : b ^ 2 ≤ 0 := nonpos_of_mul_nonpos_left hbn hσ
        exact sq_eq_zero_iff.mp (le_antisymm hb2 (sq_nonneg b))
      rw [hinner, hb0]
      simp

/-- **Canonical Hyperboloid Equation in Axial–Orthogonal Coordinates:**
writing `e = ‖w‖⁻¹ • w`, `t = ⟨e, x⟩`, and `x_⊥ = x - t • e`, every boundary point satisfies
`(D ‖w‖² - b²) t² - b² ‖x_⊥‖² = D ε b²`. -/
theorem prenormRead_zero_canonical_hyperbola {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {w : E} (hw : w ≠ 0) (b : ℝ) (x : E)
    (hx : NormalizedRegionLift.read D eps w b x = 0) :
    let e := ‖w‖⁻¹ • w
    let t := inner ℝ e x
    let x_perp := x - t • e
    (D * ‖w‖ ^ 2 - b ^ 2) * t ^ 2 - b ^ 2 * ‖x_perp‖ ^ 2 = D * eps * b ^ 2 := by
  intro e t x_perp
  have hwn : 0 < ‖w‖ := norm_pos_iff.mpr hw
  have he_norm : ‖e‖ = 1 := by
    dsimp only [e]
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hwn), inv_mul_cancel₀ hwn.ne']
  have he_inner : inner ℝ e e = 1 := by
    rw [real_inner_self_eq_norm_sq, he_norm, one_pow]
  have horth : inner ℝ e x_perp = 0 := by
    dsimp only [x_perp]
    rw [inner_sub_right, real_inner_smul_right, he_inner, mul_one, sub_self]
  have hpyth : ‖x‖ ^ 2 = t ^ 2 + ‖x_perp‖ ^ 2 := by
    have hdecomp : x = t • e + x_perp := by dsimp only [x_perp]; abel
    conv_lhs => rw [hdecomp]
    rw [norm_add_sq_real, norm_smul, Real.norm_eq_abs, he_norm, mul_one, sq_abs,
      real_inner_smul_left, horth]
    ring
  have hwx : inner ℝ w x = ‖w‖ * t := by
    dsimp only [t, e]
    rw [real_inner_smul_left, ← mul_assoc, mul_inv_cancel₀ hwn.ne', one_mul]
  have hsq := ((prenormRead_zero_iff_quadric hD heps w b x).mp hx).2
  rw [hwx, hpyth] at hsq
  have hmul : D * (‖w‖ * t) ^ 2 = D * (b ^ 2 * (eps + (t ^ 2 + ‖x_perp‖ ^ 2) / D)) :=
    congrArg (D * ·) hsq
  have hclean : D * (b ^ 2 * (eps + (t ^ 2 + ‖x_perp‖ ^ 2) / D)) =
      D * eps * b ^ 2 + b ^ 2 * (t ^ 2 + ‖x_perp‖ ^ 2) := by
    field_simp [hD.ne']
  rw [hclean] at hmul
  linarith

/-- **Regime 1 (Unbiased Flat Hyperplane):** when `b = 0`, the boundary is identically `{x | ⟨w, x⟩ = 0}`. -/
theorem prenormRead_zero_iff_hyperplane_of_bias_zero {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (w : E) (x : E) :
    NormalizedRegionLift.read D eps w 0 x = 0 ↔ inner ℝ w x = 0 := by
  have hσ : 0 < normScale D eps x := normScale_pos hD heps x
  change 0 + inner ℝ w x / normScale D eps x = 0 ↔ inner ℝ w x = 0
  rw [zero_add, div_eq_zero_iff]
  exact ⟨fun h => h.resolve_right hσ.ne', Or.inl⟩

/-- The origin `0` lies on the Pre-Norm boundary **if and only if** `b = 0`. -/
theorem zero_mem_prenormBoundary_iff (D eps : ℝ) (w : E) (b : ℝ) :
    NormalizedRegionLift.read D eps w b 0 = 0 ↔ b = 0 := by
  unfold NormalizedRegionLift.read
  simp

/-- **Exact Flat-Hyperplane Characterization (`↔ b = 0`):**
the Pre-Norm decision boundary equals the flat hyperplane `{x | ⟨w, x⟩ = 0}` **if and only if** `b = 0`. -/
theorem prenormRead_boundary_eq_hyperplane_iff {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (w : E) (b : ℝ) :
    {x : E | NormalizedRegionLift.read D eps w b x = 0} = {x : E | inner ℝ w x = 0} ↔ b = 0 := by
  constructor
  · intro heq
    have h0 : (0 : E) ∈ {x : E | NormalizedRegionLift.read D eps w b x = 0} := by
      rw [heq]; simp
    exact (zero_mem_prenormBoundary_iff D eps w b).mp h0
  · rintro rfl
    ext x
    exact prenormRead_zero_iff_hyperplane_of_bias_zero hD heps w x

/-- **Regime 3 (Total Saturation / Empty Boundary):**
whenever `b ≠ 0` and `‖w‖ * √D ≤ |b|`, the readout never vanishes (`∀ x, read D eps w b x ≠ 0`). -/
theorem prenormRead_ne_zero_of_saturated {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : b ≠ 0) (hsat : ‖w‖ * Real.sqrt D ≤ |b|) (x : E) :
    NormalizedRegionLift.read D eps w b x ≠ 0 := by
  have hσ : 0 < normScale D eps x := normScale_pos hD heps x
  have hσ2 : (normScale D eps x) ^ 2 = eps + ‖x‖ ^ 2 / D := normScale_sq hD heps.le x
  have hbp : 0 < b ^ 2 := sq_pos_of_ne_zero hb0
  have hstrict : |inner ℝ w x| < |b| * normScale D eps x := by
    have hcs : |inner ℝ w x| ≤ ‖w‖ * ‖x‖ := abs_real_inner_le_norm w x
    have hlt_sq : (‖w‖ * ‖x‖) ^ 2 < (|b| * normScale D eps x) ^ 2 := by
      have hb2 : ‖w‖ ^ 2 * D ≤ b ^ 2 := by
        have h1 : (‖w‖ * Real.sqrt D) ^ 2 ≤ |b| ^ 2 :=
          pow_le_pow_left₀ (by positivity) hsat 2
        rw [mul_pow, Real.sq_sqrt hD.le, sq_abs] at h1
        exact h1
      rw [mul_pow, mul_pow, sq_abs, hσ2]
      have hdiv : ‖w‖ ^ 2 * ‖x‖ ^ 2 ≤ b ^ 2 * (‖x‖ ^ 2 / D) := by
        rw [mul_div_assoc', le_div_iff₀ hD]
        have : ‖w‖ ^ 2 * ‖x‖ ^ 2 * D = (‖w‖ ^ 2 * D) * ‖x‖ ^ 2 := by ring
        rw [this]
        exact mul_le_mul_of_nonneg_right hb2 (sq_nonneg ‖x‖)
      nlinarith [mul_pos hbp heps]
    have hlt : ‖w‖ * ‖x‖ < |b| * normScale D eps x := by
      nlinarith [mul_nonneg (norm_nonneg w) (norm_nonneg x),
        mul_nonneg (abs_nonneg b) hσ.le,
        sq_nonneg (|b| * normScale D eps x - ‖w‖ * ‖x‖)]
    exact lt_of_le_of_lt hcs hlt
  intro h0
  have hmul : inner ℝ w x = -(b * normScale D eps x) := by
    change b + inner ℝ w x / normScale D eps x = 0 at h0
    have h1 : inner ℝ w x / normScale D eps x = -b := by linarith
    have h2 := (div_eq_iff hσ.ne').mp h1
    linarith
  have habs : |inner ℝ w x| = |b| * normScale D eps x := by
    rw [hmul, abs_neg, abs_mul, abs_of_pos hσ]
  linarith

end QuadricLifting

/-! ## Section 2: Active Hyperboloid Sheet (`0 < |b| < ‖w‖ √D`) — Apex, Cone & Vertex Curvature -/

section ActiveHyperboloid

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exact minimum-norm apex radius `r_min = |b| √(ε D) / √(D ‖w‖² - b²)` of the hyperboloid sheet. -/
def apexRadius (D eps : ℝ) (w : E) (b : ℝ) : ℝ :=
  |b| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)

/-- Exact unique minimum-norm apex point `x_min = -(b √(ε D) / (‖w‖ √(D ‖w‖² - b²))) • w`. -/
def apexPoint (D eps : ℝ) (w : E) (b : ℝ) : E :=
  (-(b * Real.sqrt (eps * D) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) • w

/-- Exact asymptotic cone half-angle cosine `cos θ = |b| / (‖w‖ √D)`. -/
def asymptoticCosine (D : ℝ) (w : E) (b : ℝ) : ℝ :=
  |b| / (‖w‖ * Real.sqrt D)

/-- Exact principal normal curvature at the vertex: `κ_vertex = |b| / √(ε D (D ‖w‖² - b²))`. -/
def vertexCurvature (D eps : ℝ) (w : E) (b : ℝ) : ℝ :=
  |b| / Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b ^ 2))

/-- Explicit meridian hyperbola parameterization along unit orthogonal direction `u ⊥ w`:
`sheetPoint D eps w b u s = -(b √(D ε + s²) / (‖w‖ √(D ‖w‖² - b²))) • w + s • u`. -/
def sheetPoint (D eps : ℝ) (w : E) (b : ℝ) (u : E) (s : ℝ) : E :=
  (-(b * Real.sqrt (D * eps + s ^ 2) / (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) • w + s • u

omit [InnerProductSpace ℝ E] in
private theorem denom_pos_of_active {D b : ℝ} {w : E}
    (hD : 0 < D) (hact : |b| < ‖w‖ * Real.sqrt D) :
    0 < D * ‖w‖ ^ 2 - b ^ 2 := by
  have h1 : |b| ^ 2 < (‖w‖ * Real.sqrt D) ^ 2 :=
    sq_lt_sq' (by linarith [abs_nonneg b]) hact
  rw [sq_abs, mul_pow, Real.sq_sqrt hD.le] at h1
  linarith

omit [InnerProductSpace ℝ E] in
private theorem norm_pos_of_active {D b : ℝ} {w : E}
    (hD : 0 < D) (hact : |b| < ‖w‖ * Real.sqrt D) :
    0 < ‖w‖ := by
  have hmul : 0 < ‖w‖ * Real.sqrt D := lt_of_le_of_lt (abs_nonneg b) hact
  exact pos_of_mul_pos_left hmul (Real.sqrt_pos.mpr hD).le

omit [InnerProductSpace ℝ E] in
/-- **Bridge to `NormalizedMechanicsInhabitant.critRadius`:**
in the active biased regime `0 < |b| < ‖w‖ √D`, `apexRadius D eps w b` equals
`NormalizedMechanicsInhabitant.critRadius D eps ‖w‖ b 0 0` identically! -/
theorem apexRadius_eq_critRadius_zero {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : b ≠ 0) (hact : |b| < ‖w‖ * Real.sqrt D) :
    apexRadius D eps w b =
      NormalizedMechanicsInhabitant.critRadius D eps ‖w‖ b 0 0 := by
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb0
  unfold apexRadius NormalizedMechanicsInhabitant.critRadius NormalizedMechanicsInhabitant.kappa
  have hinner : (D * eps + 0 ^ 2) / (‖w‖ ^ 2 * D / (0 - b) ^ 2 - 1) =
      (b ^ 2 * (eps * D)) / (D * ‖w‖ ^ 2 - b ^ 2) := by
    have h0b : (0 - b) ^ 2 = b ^ 2 := by ring
    rw [h0b]
    field_simp [hb2.ne', hden.ne']
    ring
  rw [hinner, Real.sqrt_div (by positivity), Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq_eq_abs]

omit [InnerProductSpace ℝ E] in
theorem apexRadius_pos {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : b ≠ 0) (hact : |b| < ‖w‖ * Real.sqrt D) :
    0 < apexRadius D eps w b := by
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  unfold apexRadius
  exact div_pos (mul_pos (abs_pos.mpr hb0) (Real.sqrt_pos.mpr (mul_pos heps hD)))
    (Real.sqrt_pos.mpr hden)

theorem apexPoint_norm_eq {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D) :
    ‖apexPoint D eps w b‖ = apexRadius D eps w b := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hsq1 : 0 < Real.sqrt (eps * D) := Real.sqrt_pos.mpr (mul_pos heps hD)
  have hsq2 : 0 < Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2) := Real.sqrt_pos.mpr hden
  unfold apexPoint apexRadius
  rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_div, abs_mul, abs_mul,
    abs_of_pos hsq1, abs_of_pos hw, abs_of_pos hsq2]
  field_simp [hw.ne', hsq2.ne']

/-- Exact meridian-curve membership: `NormalizedRegionLift.read D eps w b (sheetPoint ... s) = 0`
for every `s : ℝ`. -/
theorem sheetPoint_mem_boundary {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0) (s : ℝ) :
    NormalizedRegionLift.read D eps w b (sheetPoint D eps w b u s) = 0 := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hnum : 0 < D * eps + s ^ 2 := by positivity
  set R := Real.sqrt (D * eps + s ^ 2)
  set Q := Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)
  have hR : 0 < R := Real.sqrt_pos.mpr hnum
  have hQ : 0 < Q := Real.sqrt_pos.mpr hden
  have hR2 : R ^ 2 = D * eps + s ^ 2 := Real.sq_sqrt hnum.le
  have hQ2 : Q ^ 2 = D * ‖w‖ ^ 2 - b ^ 2 := Real.sq_sqrt hden.le
  set c := -(b * R / (‖w‖ * Q))
  have hnorm_sq : ‖sheetPoint D eps w b u s‖ ^ 2 =
      (b ^ 2 * (D * eps + s ^ 2)) / (D * ‖w‖ ^ 2 - b ^ 2) + s ^ 2 := by
    change ‖c • w + s • u‖ ^ 2 = _
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      hu, mul_one, mul_pow, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, hwu]
    dsimp only [c]
    have hc2 : (-(b * R / (‖w‖ * Q))) ^ 2 * ‖w‖ ^ 2 = b ^ 2 * R ^ 2 / Q ^ 2 := by
      field_simp [hw.ne', hQ.ne']
    rw [hc2, hR2, hQ2]
    ring
  have hscale : normScale D eps (sheetPoint D eps w b u s) = ‖w‖ * R / Q := by
    unfold normScale
    have hrad : eps + ‖sheetPoint D eps w b u s‖ ^ 2 / D = (‖w‖ * R / Q) ^ 2 := by
      rw [hnorm_sq, div_pow, mul_pow, hR2, hQ2]
      field_simp [hD.ne', hden.ne']
      ring
    rw [hrad, Real.sqrt_sq (by positivity)]
  have hinner : inner ℝ w (sheetPoint D eps w b u s) = -(b * ‖w‖ * R / Q) := by
    change inner ℝ w (c • w + s • u) = _
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, hwu, mul_zero, add_zero]
    dsimp only [c]
    field_simp [hw.ne', hQ.ne']
  change b + inner ℝ w (sheetPoint D eps w b u s) / normScale D eps (sheetPoint D eps w b u s) = 0
  rw [hinner, hscale]
  field_simp [hw.ne', hR.ne', hQ.ne']
  ring

/-- **Apex Membership:** `apexPoint D eps w b` lies identically on the boundary `read = 0`. -/
theorem apexPoint_mem_boundary {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D) :
    NormalizedRegionLift.read D eps w b (apexPoint D eps w b) = 0 := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  set R := Real.sqrt (eps * D)
  set Q := Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)
  have hR : 0 < R := Real.sqrt_pos.mpr (mul_pos heps hD)
  have hQ : 0 < Q := Real.sqrt_pos.mpr hden
  have hR2 : R ^ 2 = eps * D := Real.sq_sqrt (mul_pos heps hD).le
  have hQ2 : Q ^ 2 = D * ‖w‖ ^ 2 - b ^ 2 := Real.sq_sqrt hden.le
  have hnorm_sq : ‖apexPoint D eps w b‖ ^ 2 = b ^ 2 * (eps * D) / (D * ‖w‖ ^ 2 - b ^ 2) := by
    rw [apexPoint_norm_eq hD heps hact]
    unfold apexRadius
    rw [div_pow, mul_pow, sq_abs, hR2, hQ2]
  have hscale : normScale D eps (apexPoint D eps w b) = ‖w‖ * R / Q := by
    unfold normScale
    have hrad : eps + ‖apexPoint D eps w b‖ ^ 2 / D = (‖w‖ * R / Q) ^ 2 := by
      rw [hnorm_sq, div_pow, mul_pow, hR2, hQ2]
      field_simp [hD.ne', hden.ne']
      ring
    rw [hrad, Real.sqrt_sq (by positivity)]
  have hinner : inner ℝ w (apexPoint D eps w b) = -(b * ‖w‖ * R / Q) := by
    unfold apexPoint
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    dsimp only [R, Q]
    field_simp [hw.ne', (Real.sqrt_pos.mpr hden).ne']
  change b + inner ℝ w (apexPoint D eps w b) / normScale D eps (apexPoint D eps w b) = 0
  rw [hinner, hscale]
  field_simp [hw.ne', hR.ne', hQ.ne']
  ring

/-- **Global Minimum-Norm Vertex Bound:**
every point `x` on the active hyperboloid sheet satisfies `apexRadius D eps w b ≤ ‖x‖`. -/
theorem apexRadius_le_norm_of_boundary {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    {x : E} (hx : NormalizedRegionLift.read D eps w b x = 0) :
    apexRadius D eps w b ≤ ‖x‖ := by
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hsq := ((prenormRead_zero_iff_quadric hD heps w b x).mp hx).2
  have hcs : (inner ℝ w x) ^ 2 ≤ ‖w‖ ^ 2 * ‖x‖ ^ 2 := by
    have h1 := abs_real_inner_le_norm w x
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    rwa [sq_abs, mul_pow] at h2
  have hineq : b ^ 2 * (eps + ‖x‖ ^ 2 / D) ≤ ‖w‖ ^ 2 * ‖x‖ ^ 2 := by linarith
  have hmul : b ^ 2 * (eps * D) ≤ (D * ‖w‖ ^ 2 - b ^ 2) * ‖x‖ ^ 2 := by
    have hD_ineq := mul_le_mul_of_nonneg_left hineq hD.le
    have hlhs : D * (b ^ 2 * (eps + ‖x‖ ^ 2 / D)) = b ^ 2 * (eps * D) + b ^ 2 * ‖x‖ ^ 2 := by
      field_simp [hD.ne']
    linarith
  have hrad_sq : (apexRadius D eps w b) ^ 2 ≤ ‖x‖ ^ 2 := by
    unfold apexRadius
    rw [div_pow, mul_pow, sq_abs, Real.sq_sqrt (mul_pos heps hD).le, Real.sq_sqrt hden.le]
    exact (div_le_iff₀ hden).mpr (by linarith)
  have hrnn : 0 ≤ apexRadius D eps w b := by
    unfold apexRadius
    exact div_nonneg (mul_nonneg (abs_nonneg b) (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)
  nlinarith [norm_nonneg x, sq_nonneg (‖x‖ - apexRadius D eps w b)]

/-- **Unique Minimum-Norm Boundary Point Theorem:**
on the active hyperboloid sheet (`0 < |b| < ‖w‖ √D`), `x` achieves the minimum norm
`‖x‖ = apexRadius D eps w b` **if and only if** `x = apexPoint D eps w b`! -/
theorem apexPoint_unique_min_norm {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    {x : E} (hx : NormalizedRegionLift.read D eps w b x = 0) :
    ‖x‖ = apexRadius D eps w b ↔ x = apexPoint D eps w b := by
  constructor
  · intro hnorm
    have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
    have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
    set R := Real.sqrt (eps * D)
    set Q := Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)
    have hR : 0 < R := Real.sqrt_pos.mpr (mul_pos heps hD)
    have hQ : 0 < Q := Real.sqrt_pos.mpr hden
    have hR2 : R ^ 2 = eps * D := Real.sq_sqrt (mul_pos heps hD).le
    have hQ2 : Q ^ 2 = D * ‖w‖ ^ 2 - b ^ 2 := Real.sq_sqrt hden.le
    have hx_sq : ‖x‖ ^ 2 = b ^ 2 * (eps * D) / (D * ‖w‖ ^ 2 - b ^ 2) := by
      rw [hnorm]
      unfold apexRadius
      rw [div_pow, mul_pow, sq_abs, hR2, hQ2]
    have hscale : normScale D eps x = ‖w‖ * R / Q := by
      unfold normScale
      have hrad : eps + ‖x‖ ^ 2 / D = (‖w‖ * R / Q) ^ 2 := by
        rw [hx_sq, div_pow, mul_pow, hR2, hQ2]
        field_simp [hD.ne', hden.ne']
        ring
      rw [hrad, Real.sqrt_sq (by positivity)]
    have hσ : 0 < normScale D eps x := normScale_pos hD heps x
    have hinner : inner ℝ w x = -(b * ‖w‖ * R / Q) := by
      change b + inner ℝ w x / normScale D eps x = 0 at hx
      have h1 : inner ℝ w x / normScale D eps x = -b := by linarith
      have h2 := (div_eq_iff hσ.ne').mp h1
      rw [hscale] at h2
      rw [h2]
      ring
    have hdiff_sq : ‖x - apexPoint D eps w b‖ ^ 2 = 0 := by
      rw [norm_sub_sq_real, apexPoint_norm_eq hD heps hact]
      have hap_sq : (apexRadius D eps w b) ^ 2 = b ^ 2 * (eps * D) / (D * ‖w‖ ^ 2 - b ^ 2) := by
        unfold apexRadius
        rw [div_pow, mul_pow, sq_abs, hR2, hQ2]
      have hcross : inner ℝ x (apexPoint D eps w b) =
          b ^ 2 * (eps * D) / (D * ‖w‖ ^ 2 - b ^ 2) := by
        unfold apexPoint
        rw [real_inner_smul_right, real_inner_comm, hinner]
        have : -(b * R / (‖w‖ * Q)) * -(b * ‖w‖ * R / Q) = b ^ 2 * R ^ 2 / Q ^ 2 := by
          field_simp [hw.ne', hQ.ne']
        rw [this, hR2, hQ2]
      rw [hx_sq, hap_sq, hcross]
      ring
    exact sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hdiff_sq))
  · rintro rfl
    exact apexPoint_norm_eq hD heps hact

/-- **Strict Asymptotic Cone Enclosure (`cos θ = |b| / (‖w‖ √D)`):**
every point `x` on the active hyperboloid sheet (`0 < |b| < ‖w‖ √D`) is nonzero and lies
strictly inside the asymptotic cone: `|b| / (‖w‖ √D) < |⟨w, x⟩| / (‖w‖ ‖x‖)`. -/
theorem boundary_cosine_gt_asymptotic_cone {D eps b : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps) (hb0 : b ≠ 0) (hact : |b| < ‖w‖ * Real.sqrt D)
    {x : E} (hx : NormalizedRegionLift.read D eps w b x = 0) :
    0 < ‖x‖ ∧ asymptoticCosine D w b < |inner ℝ w x| / (‖w‖ * ‖x‖) := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hnorm_pos : 0 < ‖x‖ :=
    lt_of_lt_of_le (apexRadius_pos hD heps hb0 hact) (apexRadius_le_norm_of_boundary hD heps hact hx)
  refine ⟨hnorm_pos, ?_⟩
  have hsq := ((prenormRead_zero_iff_quadric hD heps w b x).mp hx).2
  have hlt_sq : (asymptoticCosine D w b) ^ 2 < (|inner ℝ w x| / (‖w‖ * ‖x‖)) ^ 2 := by
    unfold asymptoticCosine
    rw [div_pow, div_pow, mul_pow, mul_pow, sq_abs, sq_abs, Real.sq_sqrt hD.le, hsq]
    have hden1 : 0 < ‖w‖ ^ 2 * D := by positivity
    have hden2 : 0 < ‖w‖ ^ 2 * ‖x‖ ^ 2 := by positivity
    rw [div_lt_div_iff₀ hden1 hden2]
    have hlhs : b ^ 2 * (eps + ‖x‖ ^ 2 / D) * (‖w‖ ^ 2 * D) =
        b ^ 2 * eps * ‖w‖ ^ 2 * D + b ^ 2 * (‖w‖ ^ 2 * ‖x‖ ^ 2) := by
      field_simp [hD.ne']
    have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb0
    nlinarith [mul_pos (mul_pos (mul_pos hb2 heps) (pow_pos hw 2)) hD]
  have hnn1 : 0 ≤ asymptoticCosine D w b := by
    unfold asymptoticCosine
    positivity
  have hnn2 : 0 ≤ |inner ℝ w x| / (‖w‖ * ‖x‖) := by positivity
  nlinarith [sq_nonneg (|inner ℝ w x| / (‖w‖ * ‖x‖) - asymptoticCosine D w b)]

/-- **Exact Asymptotic Cone Limit (`s → ∞`):**
along any meridian curve `sheetPoint D eps w b u s` (`u ⊥ w, ‖u‖ = 1`), the directional cosine
`|⟨w, sheetPoint s⟩| / (‖w‖ ‖sheetPoint s‖)` converges to `asymptoticCosine D w b = |b| / (‖w‖ √D)`. -/
theorem boundary_cosine_tendsto_asymptotic_cone {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    (hu : ‖u‖ = 1) (hwu : inner ℝ w u = 0) :
    Filter.Tendsto
      (fun s : ℝ => |inner ℝ w (sheetPoint D eps w b u s)| /
        (‖w‖ * ‖sheetPoint D eps w b u s‖))
      Filter.atTop (nhds (asymptoticCosine D w b)) := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hsq_eq : ∀ s : ℝ, 0 < s →
      (|inner ℝ w (sheetPoint D eps w b u s)| / (‖w‖ * ‖sheetPoint D eps w b u s‖)) ^ 2 =
        (b ^ 2 * (D * eps * (s ^ 2)⁻¹ + 1)) / (b ^ 2 * D * eps * (s ^ 2)⁻¹ + D * ‖w‖ ^ 2) := by
    intro s hs
    have hmem := sheetPoint_mem_boundary hD heps hact hu hwu s
    have hq := ((prenormRead_zero_iff_quadric hD heps w b (sheetPoint D eps w b u s)).mp hmem).2
    have hnorm_sq : ‖sheetPoint D eps w b u s‖ ^ 2 =
        (b ^ 2 * D * eps + D * ‖w‖ ^ 2 * s ^ 2) / (D * ‖w‖ ^ 2 - b ^ 2) := by
      unfold sheetPoint
      rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        hu, mul_one, mul_pow, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, hwu]
      have hnum : 0 ≤ D * eps + s ^ 2 := by positivity
      have h1 : (-(b * Real.sqrt (D * eps + s ^ 2) /
            (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)))) ^ 2 * ‖w‖ ^ 2 =
          b ^ 2 * (D * eps + s ^ 2) / (D * ‖w‖ ^ 2 - b ^ 2) := by
        rw [neg_sq, div_pow, mul_pow, mul_pow,
          Real.sq_sqrt hnum, Real.sq_sqrt hden.le]
        field_simp [hw.ne', hden.ne']
      rw [h1]
      field_simp [hden.ne']
      ring
    have hinner_sq : (inner ℝ w (sheetPoint D eps w b u s)) ^ 2 =
        b ^ 2 * ‖w‖ ^ 2 * (D * eps + s ^ 2) / (D * ‖w‖ ^ 2 - b ^ 2) := by
      rw [hq, hnorm_sq]
      field_simp [hD.ne', hden.ne']
      ring
    have hs2 : s ^ 2 ≠ 0 := (pow_pos hs 2).ne'
    have hnorm_pos : 0 < b ^ 2 * D * eps + D * ‖w‖ ^ 2 * s ^ 2 := by positivity
    rw [div_pow, mul_pow, sq_abs, hinner_sq, hnorm_sq]
    have hstep1 :
        (b ^ 2 * ‖w‖ ^ 2 * (D * eps + s ^ 2) / (D * ‖w‖ ^ 2 - b ^ 2)) /
          (‖w‖ ^ 2 * ((b ^ 2 * D * eps + D * ‖w‖ ^ 2 * s ^ 2) / (D * ‖w‖ ^ 2 - b ^ 2))) =
        (b ^ 2 * (D * eps + s ^ 2)) / (b ^ 2 * D * eps + D * ‖w‖ ^ 2 * s ^ 2) := by
      have hden' : ‖w‖ ^ 2 * D - b ^ 2 ≠ 0 := by linarith
      field_simp [hw.ne', hden.ne', hden', hnorm_pos.ne']
    rw [hstep1]
    field_simp [hs2, hnorm_pos.ne']
  have hlim_inv : Filter.Tendsto (fun s : ℝ => (s ^ 2)⁻¹) Filter.atTop (nhds 0) :=
    Filter.Tendsto.inv_tendsto_atTop (Filter.tendsto_pow_atTop (by norm_num : 2 ≠ 0))
  have hlim_sq : Filter.Tendsto
      (fun s : ℝ => (b ^ 2 * (D * eps * (s ^ 2)⁻¹ + 1)) /
        (b ^ 2 * D * eps * (s ^ 2)⁻¹ + D * ‖w‖ ^ 2))
      Filter.atTop (nhds (b ^ 2 / (D * ‖w‖ ^ 2))) := by
    have hnum : Filter.Tendsto (fun s : ℝ => b ^ 2 * (D * eps * (s ^ 2)⁻¹ + 1))
        Filter.atTop (nhds (b ^ 2 * (D * eps * 0 + 1))) :=
      Filter.Tendsto.const_mul (b ^ 2)
        ((Filter.Tendsto.const_mul (D * eps) hlim_inv).add tendsto_const_nhds)
    have hden_lim : Filter.Tendsto (fun s : ℝ => b ^ 2 * D * eps * (s ^ 2)⁻¹ + D * ‖w‖ ^ 2)
        Filter.atTop (nhds (b ^ 2 * D * eps * 0 + D * ‖w‖ ^ 2)) :=
      (Filter.Tendsto.const_mul (b ^ 2 * D * eps) hlim_inv).add tendsto_const_nhds
    have hdiv := hnum.div hden_lim (by
      have : 0 < D * ‖w‖ ^ 2 := mul_pos hD (pow_pos hw 2)
      linarith)
    have hdiv' : Filter.Tendsto
        (fun s : ℝ => (b ^ 2 * (D * eps * (s ^ 2)⁻¹ + 1)) /
          (b ^ 2 * D * eps * (s ^ 2)⁻¹ + D * ‖w‖ ^ 2))
        Filter.atTop (nhds ((b ^ 2 * (D * eps * 0 + 1)) / (b ^ 2 * D * eps * 0 + D * ‖w‖ ^ 2))) :=
      hdiv
    simpa only [mul_zero, zero_add, mul_one] using hdiv'
  have hlim_sqrt : Filter.Tendsto
      (fun s : ℝ => Real.sqrt ((b ^ 2 * (D * eps * (s ^ 2)⁻¹ + 1)) /
        (b ^ 2 * D * eps * (s ^ 2)⁻¹ + D * ‖w‖ ^ 2)))
      Filter.atTop (nhds (asymptoticCosine D w b)) := by
    have hgoal : Real.sqrt (b ^ 2 / (D * ‖w‖ ^ 2)) = asymptoticCosine D w b := by
      unfold asymptoticCosine
      rw [Real.sqrt_div (sq_nonneg b), Real.sqrt_sq_eq_abs,
        Real.sqrt_mul hD.le, Real.sqrt_sq hw.le, mul_comm (Real.sqrt D) ‖w‖]
    rw [← hgoal]
    exact (Real.continuous_sqrt.tendsto _).comp hlim_sq
  refine Filter.Tendsto.congr' ?_ hlim_sqrt
  filter_upwards [Filter.eventually_gt_atTop (0 : ℝ)] with s hs
  rw [← hsq_eq s hs, Real.sqrt_sq (by positivity)]

/-- **Exact Axial Deflection Identity & Vertex Normal Curvature:**
along any meridian curve `sheetPoint D eps w b u s`, the axial deflection past the apex satisfies
`|⟨‖w‖⁻¹ • w, sheetPoint s⟩| - apexRadius = (vertexCurvature / (1 + √(1 + s² / (D ε)))) * s²`,
yielding the global osculating-paraboloid upper bound `≤ (vertexCurvature / 2) * s²`. -/
theorem sheetPoint_axial_deflection_eq {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    (hwu : inner ℝ w u = 0) (s : ℝ) :
    |inner ℝ (‖w‖⁻¹ • w) (sheetPoint D eps w b u s)| - apexRadius D eps w b =
      (vertexCurvature D eps w b / (1 + Real.sqrt (1 + s ^ 2 / (D * eps)))) * s ^ 2 := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact
  have hden : 0 < D * ‖w‖ ^ 2 - b ^ 2 := denom_pos_of_active hD hact
  have hDe : 0 < D * eps := mul_pos hD heps
  have heD : 0 < eps * D := mul_pos heps hD
  have hrad : 0 < D * eps + s ^ 2 := by positivity
  have h1s : 0 < 1 + s ^ 2 / (D * eps) := by positivity
  have hsqrt_rel : Real.sqrt (D * eps + s ^ 2) =
      Real.sqrt (eps * D) * Real.sqrt (1 + s ^ 2 / (D * eps)) := by
    rw [← Real.sqrt_mul heD.le]
    congr 1
    field_simp [hD.ne', heps.ne']
  have hax : |inner ℝ (‖w‖⁻¹ • w) (sheetPoint D eps w b u s)| =
      |b| * Real.sqrt (D * eps + s ^ 2) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2) := by
    unfold sheetPoint
    rw [inner_add_right, real_inner_smul_left, real_inner_smul_left,
      real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hwu,
      mul_zero, mul_zero, add_zero]
    have hsimpl : ‖w‖⁻¹ * (-(b * Real.sqrt (D * eps + s ^ 2) /
          (‖w‖ * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2))) * ‖w‖ ^ 2) =
        -(b * Real.sqrt (D * eps + s ^ 2) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) := by
      field_simp [hw.ne', (Real.sqrt_pos.mpr hden).ne']
    rw [hsimpl, abs_neg, abs_div, abs_mul,
      abs_of_pos (Real.sqrt_pos.mpr hrad), abs_of_pos (Real.sqrt_pos.mpr hden)]
  rw [hax, hsqrt_rel]
  unfold apexRadius vertexCurvature
  have hden1 : 0 < 1 + Real.sqrt (1 + s ^ 2 / (D * eps)) := by positivity
  have hconj : (Real.sqrt (1 + s ^ 2 / (D * eps)) - 1) * (1 + Real.sqrt (1 + s ^ 2 / (D * eps))) =
      s ^ 2 / (D * eps) := by
    have : (Real.sqrt (1 + s ^ 2 / (D * eps)) - 1) * (1 + Real.sqrt (1 + s ^ 2 / (D * eps))) =
        (Real.sqrt (1 + s ^ 2 / (D * eps))) ^ 2 - 1 := by ring
    rw [this, Real.sq_sqrt h1s.le]
    ring
  have hcurv : Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b ^ 2)) =
      Real.sqrt (eps * D) * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2) :=
    Real.sqrt_mul heD.le _
  rw [hcurv]
  have hQ : Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2) ≠ 0 := (Real.sqrt_pos.mpr hden).ne'
  have hR : Real.sqrt (eps * D) ≠ 0 := (Real.sqrt_pos.mpr heD).ne'
  have hR2 : (Real.sqrt (eps * D)) ^ 2 = eps * D := Real.sq_sqrt heD.le
  have hdiff : Real.sqrt (1 + s ^ 2 / (D * eps)) - 1 =
      (s ^ 2 / (D * eps)) / (1 + Real.sqrt (1 + s ^ 2 / (D * eps))) :=
    eq_div_of_mul_eq hden1.ne' hconj
  calc |b| * (Real.sqrt (eps * D) * Real.sqrt (1 + s ^ 2 / (D * eps))) /
          Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2) -
        |b| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)
      = (|b| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) *
          (Real.sqrt (1 + s ^ 2 / (D * eps)) - 1) := by ring
    _ = (|b| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) *
          ((s ^ 2 / (D * eps)) / (1 + Real.sqrt (1 + s ^ 2 / (D * eps)))) := by rw [hdiff]
    _ = (|b| / (Real.sqrt (eps * D) * Real.sqrt (D * ‖w‖ ^ 2 - b ^ 2)) /
          (1 + Real.sqrt (1 + s ^ 2 / (D * eps)))) * s ^ 2 := by
        field_simp [hQ, hR, hden1.ne', hD.ne', heps.ne']
        rw [hR2]
        ring

/-- Global osculating-paraboloid upper bound at the hyperboloid vertex:
`0 ≤ |⟨e, sheetPoint s⟩| - apexRadius ≤ (vertexCurvature / 2) * s²`. -/
theorem sheetPoint_osculating_paraboloid_le {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    (hwu : inner ℝ w u = 0) (s : ℝ) :
    0 ≤ |inner ℝ (‖w‖⁻¹ • w) (sheetPoint D eps w b u s)| - apexRadius D eps w b ∧
      |inner ℝ (‖w‖⁻¹ • w) (sheetPoint D eps w b u s)| - apexRadius D eps w b ≤
        (vertexCurvature D eps w b / 2) * s ^ 2 := by
  rw [sheetPoint_axial_deflection_eq hD heps hact hwu s]
  have hcurv_nn : 0 ≤ vertexCurvature D eps w b := by
    unfold vertexCurvature; positivity
  have hge1 : 1 ≤ Real.sqrt (1 + s ^ 2 / (D * eps)) := by
    calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ ≤ Real.sqrt (1 + s ^ 2 / (D * eps)) :=
        Real.sqrt_le_sqrt (le_add_of_nonneg_right (div_nonneg (sq_nonneg s) (mul_pos hD heps).le))
  have hge2 : (2 : ℝ) ≤ 1 + Real.sqrt (1 + s ^ 2 / (D * eps)) := by linarith
  constructor
  · positivity
  · exact mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_left hcurv_nn (by norm_num) hge2) (sq_nonneg s)

/-- Exact second-order vertex normal curvature limit as `s → 0`:
`(|⟨e, sheetPoint s⟩| - apexRadius) / s² → vertexCurvature / 2`. -/
theorem sheetPoint_vertex_curvature_tendsto {D eps b : ℝ} {w u : E}
    (hD : 0 < D) (heps : 0 < eps) (hact : |b| < ‖w‖ * Real.sqrt D)
    (hwu : inner ℝ w u = 0) :
    Filter.Tendsto
      (fun s : ℝ => (|inner ℝ (‖w‖⁻¹ • w) (sheetPoint D eps w b u s)| - apexRadius D eps w b) / s ^ 2)
      (nhdsWithin 0 {0}ᶜ) (nhds (vertexCurvature D eps w b / 2)) := by
  have hcont : Filter.Tendsto
      (fun s : ℝ => vertexCurvature D eps w b / (1 + Real.sqrt (1 + s ^ 2 / (D * eps))))
      (nhds 0) (nhds (vertexCurvature D eps w b / 2)) := by
    have hinner : Filter.Tendsto (fun s : ℝ => 1 + s ^ 2 / (D * eps)) (nhds 0) (nhds 1) := by
      have h0 : Filter.Tendsto (fun s : ℝ => 1 + s ^ 2 / (D * eps)) (nhds 0)
          (nhds (1 + (0 : ℝ) ^ 2 / (D * eps))) :=
        (tendsto_const_nhds (x := (1 : ℝ))).add
          (((continuous_pow 2 : Continuous fun x : ℝ => x ^ 2).tendsto 0).div_const (D * eps))
      simpa using h0
    have hsqrt : Filter.Tendsto (fun s : ℝ => 1 + Real.sqrt (1 + s ^ 2 / (D * eps)))
        (nhds 0) (nhds 2) := by
      have h1 : Filter.Tendsto (fun s : ℝ => 1 + Real.sqrt (1 + s ^ 2 / (D * eps)))
          (nhds 0) (nhds (1 + Real.sqrt 1)) :=
        (tendsto_const_nhds (x := (1 : ℝ))).add ((Real.continuous_sqrt.tendsto 1).comp hinner)
      simpa [Real.sqrt_one, one_add_one_eq_two] using h1
    exact tendsto_const_nhds.div hsqrt (by norm_num)
  refine Filter.Tendsto.congr' ?_ (hcont.mono_left nhdsWithin_le_nhds)
  filter_upwards [self_mem_nhdsWithin] with s hs
  have hs0 : s ≠ 0 := Set.mem_compl_singleton_iff.mp hs
  rw [sheetPoint_axial_deflection_eq hD heps hact hwu s,
    mul_div_cancel_right₀ _ (pow_ne_zero 2 hs0)]

omit [InnerProductSpace ℝ E] in
/-- **Strict Monotonicity of All Hyperboloid Invariants in `|b|`:**
for `0 < |b₁| < |b₂| < ‖w‖ √D`, increasing bias magnitude strictly increases:
(i) apex retreat radius `apexRadius`, (ii) vertex normal curvature `vertexCurvature`, and
(iii) asymptotic cone cosine `asymptoticCosine`. -/
theorem hyperboloid_invariants_strictMono_abs_bias {D eps b₁ b₂ : ℝ} {w : E}
    (hD : 0 < D) (heps : 0 < eps)
    (hb1 : b₁ ≠ 0) (hlt : |b₁| < |b₂|) (hact2 : |b₂| < ‖w‖ * Real.sqrt D) :
    apexRadius D eps w b₁ < apexRadius D eps w b₂ ∧
      vertexCurvature D eps w b₁ < vertexCurvature D eps w b₂ ∧
      asymptoticCosine D w b₁ < asymptoticCosine D w b₂ := by
  have hw : 0 < ‖w‖ := norm_pos_of_active hD hact2
  have hact1 : |b₁| < ‖w‖ * Real.sqrt D := lt_trans hlt hact2
  have hden2 : 0 < D * ‖w‖ ^ 2 - b₂ ^ 2 := denom_pos_of_active hD hact2
  have hden1 : 0 < D * ‖w‖ ^ 2 - b₁ ^ 2 := denom_pos_of_active hD hact1
  have hb_sq : b₁ ^ 2 < b₂ ^ 2 := by
    have h1 : |b₁| ^ 2 < |b₂| ^ 2 := sq_lt_sq' (by linarith [abs_nonneg b₁]) hlt
    rwa [sq_abs, sq_abs] at h1
  have hden_lt : D * ‖w‖ ^ 2 - b₂ ^ 2 < D * ‖w‖ ^ 2 - b₁ ^ 2 := by linarith
  have hsqrt_den : Real.sqrt (D * ‖w‖ ^ 2 - b₂ ^ 2) < Real.sqrt (D * ‖w‖ ^ 2 - b₁ ^ 2) :=
    Real.sqrt_lt_sqrt hden2.le hden_lt
  have hR : 0 < Real.sqrt (eps * D) := Real.sqrt_pos.mpr (mul_pos heps hD)
  refine ⟨?_, ?_, ?_⟩
  · unfold apexRadius
    have hnum_lt : |b₁| * Real.sqrt (eps * D) < |b₂| * Real.sqrt (eps * D) :=
      mul_lt_mul_of_pos_right hlt hR
    calc |b₁| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b₁ ^ 2)
        < |b₂| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b₁ ^ 2) :=
          div_lt_div_of_pos_right hnum_lt (Real.sqrt_pos.mpr hden1)
      _ < |b₂| * Real.sqrt (eps * D) / Real.sqrt (D * ‖w‖ ^ 2 - b₂ ^ 2) :=
          div_lt_div_of_pos_left (mul_pos (lt_trans (abs_pos.mpr hb1) hlt) hR)
            (Real.sqrt_pos.mpr hden2) hsqrt_den
  · unfold vertexCurvature
    have hcurv_den : Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b₂ ^ 2)) <
        Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b₁ ^ 2)) :=
      Real.sqrt_lt_sqrt (by positivity) (mul_lt_mul_of_pos_left hden_lt (mul_pos heps hD))
    calc |b₁| / Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b₁ ^ 2))
        < |b₂| / Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b₁ ^ 2)) :=
          div_lt_div_of_pos_right hlt (Real.sqrt_pos.mpr (by positivity))
      _ < |b₂| / Real.sqrt (eps * D * (D * ‖w‖ ^ 2 - b₂ ^ 2)) :=
          div_lt_div_of_pos_left (lt_trans (abs_pos.mpr hb1) hlt)
            (Real.sqrt_pos.mpr (by positivity)) hcurv_den
  · unfold asymptoticCosine
    exact div_lt_div_of_pos_right hlt (mul_pos hw (Real.sqrt_pos.mpr hD))

end ActiveHyperboloid

/-! ## Section 3: Complete 3-Regime Boundary Classification Trichotomy -/

section Trichotomy

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Complete 3-Regime Conic Classification Trichotomy:**
for any `D > 0`, `ε > 0`, `w ≠ 0`, and bias `b : ℝ`, the Pre-Norm boundary
`B = {x : E | NormalizedRegionLift.read D eps w b x = 0}` falls into exactly one of three regimes:
1. **Flat Hyperplane (`b = 0`):** `B = {x | ⟨w, x⟩ = 0}` (contains `0`);
2. **Curved Hyperboloid Sheet (`0 < |b| < ‖w‖ √D`):** `B` is nonempty, avoids `0`, has unique
   minimum-norm apex `apexPoint` at radius `apexRadius > 0`, and lies strictly inside the
   asymptotic cone `cos θ = |b| / (‖w‖ √D)`;
3. **Total Saturation (`‖w‖ √D ≤ |b|`):** `B = ∅`. -/
theorem prenormRead_boundary_trichotomy {D eps : ℝ} (w : E)
    (hD : 0 < D) (heps : 0 < eps) (b : ℝ) :
    (b = 0 ∧ {x : E | NormalizedRegionLift.read D eps w b x = 0} = {x : E | inner ℝ w x = 0}) ∨
    (b ≠ 0 ∧ |b| < ‖w‖ * Real.sqrt D ∧
      NormalizedRegionLift.read D eps w b (apexPoint D eps w b) = 0 ∧
      0 < apexRadius D eps w b ∧
      ∀ x : E, NormalizedRegionLift.read D eps w b x = 0 →
        apexRadius D eps w b ≤ ‖x‖ ∧
        (‖x‖ = apexRadius D eps w b ↔ x = apexPoint D eps w b) ∧
        asymptoticCosine D w b < |inner ℝ w x| / (‖w‖ * ‖x‖)) ∨
    (b ≠ 0 ∧ ‖w‖ * Real.sqrt D ≤ |b| ∧
      {x : E | NormalizedRegionLift.read D eps w b x = 0} = ∅) := by
  by_cases hb0 : b = 0
  · left
    exact ⟨hb0, (prenormRead_boundary_eq_hyperplane_iff hD heps w b).mpr hb0⟩
  · by_cases hact : |b| < ‖w‖ * Real.sqrt D
    · right; left
      refine ⟨hb0, hact, apexPoint_mem_boundary hD heps hact,
        apexRadius_pos hD heps hb0 hact, fun x hx => ?_⟩
      exact ⟨apexRadius_le_norm_of_boundary hD heps hact hx,
        apexPoint_unique_min_norm hD heps hact hx,
        (boundary_cosine_gt_asymptotic_cone hD heps hb0 hact hx).2⟩
    · right; right
      have hsat : ‖w‖ * Real.sqrt D ≤ |b| := not_lt.mp hact
      refine ⟨hb0, hsat, ?_⟩
      ext x
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
      exact prenormRead_ne_zero_of_saturated hD heps hb0 hsat x

end Trichotomy

/-! ## Section 4: Multi-Class Pre-Norm Pairwise Router Boundary Curvature -/

section MultiClassRouterBoundaries

variable {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Pairwise decision boundary `{x | r_i(x) = r_j(x)}` of a Pre-Norm router/classifier
`PreNormBlockExactComposition.normRouterScore`. -/
def NormRouterBoundary (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i j : ι) : Set E :=
  {x : E | normRouterScore D eps W b i x = normRouterScore D eps W b j x}

/-- Exact reduction of any pairwise Pre-Norm router boundary to `NormalizedRegionLift.read = 0` on
`(W i - W j, b i - b j)`. -/
theorem normRouterBoundary_eq_prenormRead_zero (D eps : ℝ) (W : ι → E) (b : ι → ℝ) (i j : ι) :
    NormRouterBoundary D eps W b i j =
      {x : E | NormalizedRegionLift.read D eps (W i - W j) (b i - b j) x = 0} := by
  ext x
  simp only [NormRouterBoundary, Set.mem_setOf_eq, normRouterScore,
    NormalizedRegionLift.read, NormalizedRegionLift.scale,
    ReadoutConvexity.normVec, ReadoutConvexity.normScale,
    inner_sub_left, real_inner_smul_right, div_eq_mul_inv]
  constructor <;> intro h <;> linarith

/-- **Multi-Class Flat-Wall Characterization (`↔ b i = b j`):**
a pairwise Pre-Norm router/classifier separator is a flat hyperplane `{x | ⟨W i - W j, x⟩ = 0}`
**if and only if** the two experts/classes share identical bias `b i = b j`. -/
theorem normRouterBoundary_flat_iff {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) (i j : ι) :
    NormRouterBoundary D eps W b i j = {x : E | inner ℝ (W i - W j) x = 0} ↔ b i = b j := by
  rw [normRouterBoundary_eq_prenormRead_zero,
    prenormRead_boundary_eq_hyperplane_iff hD heps (W i - W j) (b i - b j), sub_eq_zero]

/-- **Multi-Class Hyperboloid Separator Apex & Cone Theorem (ALF-LB Router Bias Geometry):**
whenever two distinct experts/classes have active bias gap `0 < |b i - b j| < ‖W i - W j‖ √D`,
their pairwise separator `NormRouterBoundary D eps W b i j` is a curved hyperboloid sheet with
exact minimum-norm apex `apexPoint D eps (W i - W j) (b i - b j)` at radius
`apexRadius D eps (W i - W j) (b i - b j) = |b i - b j| √(ε D) / √(D ‖W i - W j‖² - (b i - b j)²)`
and strict asymptotic cone cosine `|b i - b j| / (‖W i - W j‖ √D)`. -/
theorem normRouterBoundary_hyperboloid_apex {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι}
    (hb : b i ≠ b j) (hact : |b i - b j| < ‖W i - W j‖ * Real.sqrt D) :
    apexPoint D eps (W i - W j) (b i - b j) ∈ NormRouterBoundary D eps W b i j ∧
      0 < apexRadius D eps (W i - W j) (b i - b j) ∧
      ∀ x ∈ NormRouterBoundary D eps W b i j,
        apexRadius D eps (W i - W j) (b i - b j) ≤ ‖x‖ ∧
        (‖x‖ = apexRadius D eps (W i - W j) (b i - b j) ↔
          x = apexPoint D eps (W i - W j) (b i - b j)) ∧
        asymptoticCosine D (W i - W j) (b i - b j) <
          |inner ℝ (W i - W j) x| / (‖W i - W j‖ * ‖x‖) := by
  have hb0 : b i - b j ≠ 0 := sub_ne_zero.mpr hb
  rw [normRouterBoundary_eq_prenormRead_zero]
  refine ⟨apexPoint_mem_boundary hD heps hact, apexRadius_pos hD heps hb0 hact, fun x hx => ?_⟩
  exact ⟨apexRadius_le_norm_of_boundary hD heps hact hx,
    apexPoint_unique_min_norm hD heps hact hx,
    (boundary_cosine_gt_asymptotic_cone hD heps hb0 hact hx).2⟩

/-- **Bias-Capture Boundary Elimination:**
whenever `b i ≠ b j` and `‖W i - W j‖ * √D ≤ |b i - b j|`, the pairwise router boundary between
`i` and `j` is empty (`∅`) — the higher-bias expert captures every pre-norm state. -/
theorem normRouterBoundary_empty_of_bias_capture {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b : ι → ℝ) {i j : ι}
    (hb : b i ≠ b j) (hsat : ‖W i - W j‖ * Real.sqrt D ≤ |b i - b j|) :
    NormRouterBoundary D eps W b i j = ∅ := by
  rw [normRouterBoundary_eq_prenormRead_zero]
  ext x
  simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
  exact prenormRead_ne_zero_of_saturated hD heps (sub_ne_zero.mpr hb) hsat x

omit [InnerProductSpace ℝ E] in
/-- **Monotone Router Curvature Under Load-Balancing Bias Updates:**
widening the pairwise ALF-LB bias gap `0 < |b₁ i - b₁ j| < |b₂ i - b₂ j| < ‖W i - W j‖ √D`
strictly increases the apex retreat distance, vertex normal curvature, and asymptotic cone cosine
of the pairwise router wall. -/
theorem normRouterBoundary_curvature_strictMono_in_bias_gap {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (W : ι → E) (b₁ b₂ : ι → ℝ) {i j : ι}
    (hb1 : b₁ i ≠ b₁ j)
    (hlt : |b₁ i - b₁ j| < |b₂ i - b₂ j|)
    (hact2 : |b₂ i - b₂ j| < ‖W i - W j‖ * Real.sqrt D) :
    apexRadius D eps (W i - W j) (b₁ i - b₁ j) < apexRadius D eps (W i - W j) (b₂ i - b₂ j) ∧
      vertexCurvature D eps (W i - W j) (b₁ i - b₁ j) <
        vertexCurvature D eps (W i - W j) (b₂ i - b₂ j) ∧
      asymptoticCosine D (W i - W j) (b₁ i - b₁ j) <
        asymptoticCosine D (W i - W j) (b₂ i - b₂ j) :=
  hyperboloid_invariants_strictMono_abs_bias hD heps (sub_ne_zero.mpr hb1) hlt hact2

end MultiClassRouterBoundaries

end

end AtlasWhitebox.SwiGLU.QuadraticHyperboloidCurvature
