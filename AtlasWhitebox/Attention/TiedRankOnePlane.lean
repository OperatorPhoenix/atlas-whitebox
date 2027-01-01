import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic

/-! Sharp planar tied-weight comparisons under a rank-one perturbation. -/

namespace AtlasWhitebox.Attention.TiedRankOnePlane

noncomputable section

/-- Signed column energies of a diagonal map after a normalized outer-product edit. -/
def score (a b x y u v h k : ℝ) : ℝ :=
  a*((x+u*h)^2+(v*h)^2)-b*((u*k)^2+(y+v*k)^2)

/-- The variable z allocates the squared edit budget to the first input axis. -/
def boundary (a b x y r z : ℝ) : ℝ :=
  a*x^2-b*y^2-b*r^2+(a+b)*z-2*Real.sqrt (a^2*x^2*z+b^2*y^2*(r^2-z))

private theorem expanded (a b x y u v h k : ℝ) (hu : u^2+v^2=1) :
    score a b x y u v h k =
      a*x^2-b*y^2+a*h^2-b*k^2+2*(u*(a*x*h)+v*(-b*y*k)) := by
  dsimp [score]
  linear_combination (a*h^2-b*k^2)*hu

private theorem support_bound (u v p n : ℝ) (hu : u^2+v^2=1) :
    -Real.sqrt (p^2+n^2) ≤ u*p+v*n := by
  have hid : (u*p+v*n)^2+(v*p-u*n)^2 = p^2+n^2 := by
    linear_combination (p^2+n^2)*hu
  have h := Real.sq_sqrt (show 0 ≤ p^2+n^2 by positivity)
  have hb : |u*p+v*n| ≤ Real.sqrt (p^2+n^2) := by
    apply (sq_le_sq₀ (abs_nonneg _) (Real.sqrt_nonneg _)).mp
    rw [sq_abs,h]
    linarith [sq_nonneg (v*p-u*n)]
  linarith [neg_abs_le (u*p+v*n)]

private theorem supports (p n : ℝ) : ∃ u v : ℝ, u^2+v^2=1 ∧ u*p+v*n = -Real.sqrt (p^2+n^2) := by
  let R := Real.sqrt (p^2+n^2)
  have hR : R^2 = p^2+n^2 := Real.sq_sqrt (by positivity)
  by_cases hz : R=0
  · have hp : p=0 := by nlinarith [sq_nonneg n]
    have hn : n=0 := by nlinarith [sq_nonneg p]
    exact ⟨1,0,by norm_num,by simp [hp,hn]⟩
  refine ⟨-p/R,-n/R,?_,?_⟩
  · field_simp [hz]
    linarith only [hR]
  · change _ = -R
    field_simp [hz]
    linarith only [hR]

private theorem supported_score (a b x y h k : ℝ) :
    ∃ u v : ℝ, u^2+v^2=1 ∧ score a b x y u v h k =
      a*x^2-b*y^2+a*h^2-b*k^2-2*Real.sqrt (a^2*x^2*h^2+b^2*y^2*k^2) := by
  obtain ⟨u,v,hu,hs⟩ := supports (a*x*h) (-b*y*k)
  refine ⟨u,v,hu,?_⟩
  rw [expanded _ _ _ _ _ _ _ _ hu, hs]
  ring_nf

private theorem at_least_boundary (a b x y r u v h k : ℝ) (hb : 0 ≤ b)
    (hu : u^2+v^2=1) (hk : h^2+k^2≤r^2) :
    boundary a b x y r (h^2) ≤ score a b x y u v h k := by
  have hcs := support_bound u v (a*x*h) (-b*y*k) hu
  have hrad : (a*x*h)^2+(-b*y*k)^2 ≤ a^2*x^2*h^2+b^2*y^2*(r^2-h^2) := by
    nlinarith only [mul_le_mul_of_nonneg_left hk (show 0≤b^2*y^2 by positivity)]
  have hs := Real.sqrt_le_sqrt hrad
  rw [expanded _ _ _ _ _ _ _ _ hu]
  dsimp only [boundary]
  linarith only [hcs, hs, mul_le_mul_of_nonneg_left hk hb]

/-- Every permitted rank-one edit clears a threshold exactly when one scalar
function clears it on the entire squared-budget interval. Every boundary
value is attained by an edit of norm r. -/
theorem rank_one_threshold_iff (a b x y r L : ℝ) (hb : 0 ≤ b) :
    (∀ u v h k : ℝ, u^2+v^2=1 → h^2+k^2≤r^2 → L ≤ score a b x y u v h k) ↔
      ∀ z ∈ Set.Icc (0:ℝ) (r^2), L ≤ boundary a b x y r z := by
  constructor
  · intro all z hz
    let h := Real.sqrt z
    let k := Real.sqrt (r^2-z)
    have hh : h^2=z := Real.sq_sqrt hz.1
    have hk : k^2=r^2-z := Real.sq_sqrt (sub_nonneg.mpr hz.2)
    obtain ⟨u,v,hu,hs⟩ := supported_score a b x y h k
    have hl := all u v h k hu (by rw [hh,hk]; linarith)
    rw [hs,hh,hk] at hl
    dsimp only [boundary]
    linarith only [hl]
  · intro all u v h k hu hk
    exact (all (h^2) ⟨sq_nonneg _, by linarith [sq_nonneg k]⟩).trans
      (at_least_boundary a b x y r u v h k hb hu hk)

/-- On the same diagonal map whose unrestricted first tie costs 2/5,
the first rank-one tie costs exactly 1/2. -/
theorem planted_rank_one_radius (r : ℝ) (hr : 0 ≤ r) :
    (∀ u v h k : ℝ, u^2+v^2=1 → h^2+k^2≤r^2 → 0 < score 9 16 2 1 u v h k) ↔ r<1/2 := by
  constructor
  · intro hall
    by_contra! hb
    have h := hall 0 1 0 (1/2) (by norm_num) (by nlinarith [mul_self_le_mul_self (by norm_num : (0:ℝ) ≤ 1/2) hb])
    norm_num [score] at h
  · intro hlt u v h k hu hk
    have hR : r^2 < (1/2:ℝ)^2 := (sq_lt_sq₀ hr (by norm_num)).mpr hlt
    have hbound := at_least_boundary 9 16 2 1 r u v h k (by norm_num) hu hk
    have hrad : 0 ≤ 9^2*2^2*h^2+16^2*1^2*(r^2-h^2) := by nlinarith [sq_nonneg h,sq_nonneg r]
    have hs : Real.sqrt (9^2*2^2*h^2+16^2*1^2*(r^2-h^2)) ≤ 8+(17/4)*h^2 := by
      apply (sq_le_sq₀ (Real.sqrt_nonneg _) (by positivity)).mp
      rw [Real.sq_sqrt hrad]
      nlinarith only [hR, sq_nonneg (h^2)]
    dsimp only [boundary] at hbound
    norm_num at hR hs hbound
    calc
      0 < 4-16*r^2 := by linarith only [hR]
      _ ≤ 20-16*r^2+25*h^2-2*Real.sqrt (324*h^2+256*(r^2-h^2)) := by
        linarith only [hs,sq_nonneg h]
      _ ≤ score 9 16 2 1 u v h k := by linarith only [hbound]

end
end AtlasWhitebox.Attention.TiedRankOnePlane
