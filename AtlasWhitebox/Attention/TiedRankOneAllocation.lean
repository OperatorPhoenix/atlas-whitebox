import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic

/-! A nonzero cross-Gram term forces a unique interior allocation of a rank-one edit. -/

namespace AtlasWhitebox.Attention.TiedRankOneAllocation

noncomputable section

private def arc (l x : ℝ) := Real.sqrt (x*(l-x))
private def rad (l p q k x : ℝ) := p*x+q*(l-x)+k*arc l x

/-- Scalar lower boundary after removing the constant part of the score. -/
def floorAt (l p q d k x : ℝ) := d*x-2*Real.sqrt (rad l p q k x)

private theorem arc_sq (l x : ℝ) (hx : x ∈ Set.Icc (0:ℝ) l) :
    (arc l x)^2=x*(l-x) := Real.sq_sqrt (mul_nonneg hx.1 (sub_nonneg.mpr hx.2))

private theorem rad_nonneg (l p q k x : ℝ) (hp : 0≤p) (hq : 0≤q) (hk : 0≤k)
    (hx : x ∈ Set.Icc (0:ℝ) l) : 0≤rad l p q k x :=
  add_nonneg (add_nonneg (mul_nonneg hp hx.1) (mul_nonneg hq (sub_nonneg.mpr hx.2)))
    (mul_nonneg hk (Real.sqrt_nonneg _))

private theorem strict_mid (l p q d k x y : ℝ) (hp : 0≤p) (hq : 0≤q) (hk : 0<k)
    (hx : x ∈ Set.Icc (0:ℝ) l) (hy : y ∈ Set.Icc (0:ℝ) l) (ne : x≠y) :
    2*floorAt l p q d k ((x+y)/2)<floorAt l p q d k x+floorAt l p q d k y := by
  let m := (x+y)/2
  have hm : m ∈ Set.Icc (0:ℝ) l := ⟨by dsimp [m]; linarith [hx.1,hy.1],
    by dsimp [m]; linarith [hx.2,hy.2]⟩
  have M := arc_sq l m hm
  have X := arc_sq l x hx
  have Y := arc_sq l y hy
  have semi : arc l x+arc l y<2*arc l m := by
    apply (sq_lt_sq₀ (show 0 ≤ arc l x+arc l y from add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      (show 0≤2*arc l m by exact mul_nonneg (by norm_num) (Real.sqrt_nonneg _))).mp
    dsimp only [m] at M ⊢
    nlinarith only [M,X,Y,sq_pos_of_ne_zero (sub_ne_zero.mpr ne),sq_nonneg (arc l x-arc l y)]
  have radGap : rad l p q k x+rad l p q k y<2*rad l p q k m := by
    have prod := mul_lt_mul_of_pos_left semi hk
    dsimp only [rad,m] at *
    linarith
  have Sx := Real.sq_sqrt (rad_nonneg l p q k x hp hq hk.le hx)
  have Sy := Real.sq_sqrt (rad_nonneg l p q k y hp hq hk.le hy)
  have Sm := Real.sq_sqrt (rad_nonneg l p q k m hp hq hk.le hm)
  have support : Real.sqrt (rad l p q k x)+Real.sqrt (rad l p q k y) <
      2*Real.sqrt (rad l p q k m) := by
    apply (sq_lt_sq₀ (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
      (by positivity)).mp
    nlinarith only [Sx,Sy,Sm,radGap,sq_nonneg (Real.sqrt (rad l p q k x)-Real.sqrt (rad l p q k y))]
  dsimp only [floorAt]
  dsimp only [m] at support
  linarith

private theorem left_improves (l p q d k : ℝ) (hl : 0<l) (hp : 0≤p) (hq : 0≤q) (hk : 0<k) :
    ∃ x ∈ Set.Ioo (0:ℝ) l, floorAt l p q d k x < floorAt l p q d k 0 := by
  by_contra! contrary
  let n := Real.sqrt (q*l)
  let C := max 0 (4*d*n-4*(p-q)+d^2*l)
  let den := 16*k^2+C^2
  let x := l*(8*k^2)/den
  have hden : 0<den := by dsimp only [den]; positivity
  have hx : 0<x := div_pos (by positivity) hden
  have xl : x<l := by
    apply (div_lt_iff₀ hden).mpr
    have H : 8*k^2<den := by dsimp only [den]; nlinarith [sq_pos_of_pos hk,sq_nonneg C]
    exact mul_lt_mul_of_pos_left H hl
  have hxl : x ∈ Set.Icc (0:ℝ) l := ⟨hx.le,xl.le⟩
  have bad := contrary x ⟨hx,xl⟩
  have Z : floorAt l p q d k 0 = -2*n := by simp [floorAt,rad,arc,n]
  rw [Z] at bad
  have S := Real.sq_sqrt (rad_nonneg l p q k x hp hq hk.le hxl)
  have N : n^2=q*l := Real.sq_sqrt (mul_nonneg hq hl.le)
  have non : 0 ≤ 2*Real.sqrt (rad l p q k x) := by positivity
  have B : 2*Real.sqrt (rad l p q k x) ≤ d*x+2*n := by dsimp only [floorAt] at bad; linarith
  have b2 := (sq_le_sq₀ non (non.trans B)).mpr B
  have first : 4*k*arc l x ≤ x*(4*d*n-4*(p-q)+d^2*x) := by
    change (Real.sqrt (rad l p q k x))^2 = p*x+q*(l-x)+k*arc l x at S
    nlinarith only [b2,S,N]
  have cap : 4*d*n-4*(p-q)+d^2*x ≤ C := by
    apply le_trans _ (le_max_right _ _)
    linarith only [mul_le_mul_of_nonneg_left xl.le (sq_nonneg d)]
  have bound := first.trans (mul_le_mul_of_nonneg_left cap hx.le)
  have nonneg : 0≤4*k*arc l x := mul_nonneg (by positivity) (Real.sqrt_nonneg _)
  have b3 := (sq_le_sq₀ nonneg (nonneg.trans bound)).mpr bound
  rw [mul_pow,mul_pow,arc_sq l x hxl] at b3
  have cancel : 16*k^2*(l-x) ≤ x*C^2 := by
    apply (mul_le_mul_iff_of_pos_right hx).mp
    nlinarith only [b3]
  have exactX : x*den=l*(8*k^2) := div_mul_cancel₀ _ hden.ne'
  dsimp only [den] at exactX
  nlinarith only [cancel,exactX,mul_pos hl (sq_pos_of_pos hk)]

private theorem reflection (l p q d k x : ℝ) :
    floorAt l p q d k (l-x) = d*l+floorAt l q p (-d) k x := by
  have a : arc l (l-x)=arc l x := by simp [arc,mul_comm]
  have r : rad l p q k (l-x)=rad l q p k x := by simp only [rad,a,sub_sub_cancel]; ring
  simp only [floorAt,r]
  ring

private theorem attained (l p q d k : ℝ) (hl : 0≤l) :
    ∃ z ∈ Set.Icc (0:ℝ) l, ∀ t ∈ Set.Icc (0:ℝ) l, floorAt l p q d k z ≤ floorAt l p q d k t := by
  have cont : ContinuousOn (floorAt l p q d k) (Set.Icc 0 l) := by
    unfold floorAt rad arc
    fun_prop
  obtain ⟨z,hz,hmin⟩ := isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr hl) cont
  exact ⟨z,hz,isMinOn_iff.mp hmin⟩

/-- Positive coupling gives exactly one worst feasible allocation, with both axes used. -/
theorem unique_interior_allocation (l p q d k : ℝ) (hl : 0<l) (hp : 0≤p) (hq : 0≤q) (hk : 0<k) :
    ∃ z ∈ Set.Ioo (0:ℝ) l, ∀ t ∈ Set.Icc (0:ℝ) l, t≠z →
      floorAt l p q d k z < floorAt l p q d k t := by
  obtain ⟨z,hz,hmin⟩ := attained l p q d k hl.le
  have notLeft : z≠0 := by
    rintro rfl
    obtain ⟨x,hx,better⟩ := left_improves l p q d k hl hp hq hk
    exact better.not_ge (hmin x ⟨hx.1.le,hx.2.le⟩)
  have notRight : z≠l := by
    rintro rfl
    obtain ⟨x,hx,better⟩ := left_improves z q p (-d) k hl hq hp hk
    have compare := hmin (z-x) ⟨by linarith [hx.2],by linarith [hx.1]⟩
    have left := reflection z p q d k 0
    rw [sub_zero] at left
    rw [left,reflection] at compare
    linarith
  refine ⟨z,⟨lt_of_le_of_ne hz.1 notLeft.symm,lt_of_le_of_ne hz.2 notRight⟩,?_⟩
  intro t ht ne
  have strict := strict_mid l p q d k t z hp hq hk ht hz ne
  have base := hmin ((t+z)/2) ⟨by linarith [ht.1,hz.1],by linarith [ht.2,hz.2]⟩
  linarith

/-- Increasing the cross-Gram magnitude strictly lowers the overall minimum, including
when every allocation or an endpoint could minimize the zero-coupling boundary. -/
theorem strict_cross_gram_floor (l p q d k₁ k₂ : ℝ) (hl : 0<l) (hp : 0≤p) (hq : 0≤q)
    (hk : 0≤k₁) (hmore : k₁<k₂) : ∃ z ∈ Set.Ioo (0:ℝ) l, ∀ t ∈ Set.Icc (0:ℝ) l,
      floorAt l p q d k₂ z < floorAt l p q d k₁ t := by
  obtain ⟨z,hz,unique⟩ := unique_interior_allocation l p q d k₂ hl hp hq (hk.trans_lt hmore)
  refine ⟨z,hz,?_⟩
  intro t ht
  have hArc : 0≤arc l t := Real.sqrt_nonneg _
  have relation : rad l p q k₁ t≤rad l p q k₂ t := by
    unfold rad
    linarith only [mul_le_mul_of_nonneg_right hmore.le hArc]
  by_cases ne : t=z
  · subst t
    have pos : 0<arc l z := Real.sqrt_pos.mpr (mul_pos hz.1 (sub_pos.mpr hz.2))
    have gt : rad l p q k₁ z<rad l p q k₂ z := by
      unfold rad
      linarith only [mul_lt_mul_of_pos_right hmore pos]
    have strict := Real.sqrt_lt_sqrt (rad_nonneg l p q k₁ z hp hq hk ht) gt
    unfold floorAt
    linarith
  · have U := unique t ht ne
    have le := Real.sqrt_le_sqrt relation
    unfold floorAt at U ⊢
    linarith

#print axioms unique_interior_allocation
#print axioms strict_cross_gram_floor

end
end AtlasWhitebox.Attention.TiedRankOneAllocation
