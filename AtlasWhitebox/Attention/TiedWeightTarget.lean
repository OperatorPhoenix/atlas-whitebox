import AtlasWhitebox.Attention.TiedWeightRadius

/-! Least Frobenius displacement to prescribe the score of two tied linear reads. -/

namespace AtlasWhitebox.Attention.TiedWeightTarget

noncomputable section
open TiedWeightRadius
open scoped BigOperators

/-- For positive axis weights and nominal radii, the secular equation for
a prescribed score has exactly one solution between its two poles. -/
theorem unique_multiplier (A B U V c : ℝ) (hA : 0 < A) (hB : 0 < B)
    (hU : 0 < U) (hV : 0 < V) :
    ∃! t : ℝ, 0 < 1+t*A ∧ 0 < 1-t*B ∧ (U/(1+t*A))^2-(V/(1-t*B))^2=4*c := by
  let lo := -(1/A)
  let hi := 1/B
  let p := fun t : ℝ => U^2*(1-t*B)^2-V^2*(1+t*A)^2-4*c*(1+t*A)^2*(1-t*B)^2
  have hlo : 1+lo*A=0 := by dsimp [lo]; field_simp; ring
  have hhi : 1-hi*B=0 := by dsimp [hi]; field_simp; ring
  have hlo0 : lo < 0 := neg_lt_zero.mpr (one_div_pos.mpr hA)
  have hhi0 : 0 < hi := one_div_pos.mpr hB
  have hpl : 0 < p lo := by
    dsimp only [p]; rw [hlo]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
      zero_pow, mul_zero, sub_zero, zero_mul]
    exact mul_pos (sq_pos_of_pos hU) (sq_pos_of_pos (by nlinarith [mul_neg_of_neg_of_pos hlo0 hB]))
  have hph : p hi < 0 := by
    dsimp only [p]; rw [hhi]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
      zero_pow, mul_zero, zero_sub, sub_zero, neg_lt_zero]
    exact mul_pos (sq_pos_of_pos hV) (sq_pos_of_pos (by positivity))
  have continuous : Continuous p := by dsimp only [p]; fun_prop
  obtain ⟨t, ht, hp⟩ := intermediate_value_Icc' (hlo0.le.trans hhi0.le)
    continuous.continuousOn (show 0 ∈ Set.Icc (p hi) (p lo) from ⟨hph.le,hpl.le⟩)
  have hlt : lo < t := lt_of_le_of_ne ht.1 (by rintro rfl; linarith)
  have hth : t < hi := lt_of_le_of_ne ht.2 (by rintro rfl; linarith)
  have hta : 0 < 1+t*A := by linarith [mul_lt_mul_of_pos_right hlt hA]
  have htb : 0 < 1-t*B := by linarith [mul_lt_mul_of_pos_right hth hB]
  have htroot : (U/(1+t*A))^2-(V/(1-t*B))^2=4*c := by
    dsimp only [p] at hp
    field_simp [hta.ne',htb.ne']
    linarith only [hp]
  refine ⟨t, ⟨hta,htb,htroot⟩, ?_⟩
  rintro s ⟨hsa,hsb,hs⟩
  have decrease (x y : ℝ) (hxy : x<y) (xa : 0<1+x*A) (xb : 0<1-x*B)
      (ya : 0<1+y*A) (yb : 0<1-y*B) :
      (U/(1+y*A))^2-(V/(1-y*B))^2 < (U/(1+x*A))^2-(V/(1-x*B))^2 := by
    have hu := div_lt_div_of_pos_left hU xa
      (show 1+x*A < 1+y*A by linarith [mul_lt_mul_of_pos_right hxy hA])
    have hv := div_lt_div_of_pos_left hV yb
      (show 1-y*B < 1-x*B by linarith [mul_lt_mul_of_pos_right hxy hB])
    exact sub_lt_sub ((sq_lt_sq₀ (div_pos hU ya).le (div_pos hU xa).le).mpr hu)
      ((sq_lt_sq₀ (div_pos hV xb).le (div_pos hV yb).le).mpr hv)
  rcases lt_trichotomy s t with h | h | h
  · linarith [decrease s t h hsa hsb hta htb]
  · exact h
  · linarith [decrease t s h hta htb hsa hsb]

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {m : ℕ}

private theorem square_read (M : Fin m → E) (a : E) :
    ‖read M a‖^2 = ∑ i, (inner ℝ (M i) a)^2 := EuclideanSpace.real_norm_sq_eq _

private theorem score_axes (M : Fin m → E) (q d : E) :
    ‖read M (q+d)‖^2-‖read M (q-d)‖^2 = 4*inner ℝ (read M q) (read M d) := by
  have hp : read M (q+d) = read M q+read M d := by ext i; exact inner_add_right _ _ _
  have hn : read M (q-d) = read M q-read M d := by ext i; exact inner_sub_right _ _ _
  rw [hp,hn,norm_add_sq_real,norm_sub_sq_real]
  ring

private theorem regular_quadratic (h a b : E) (t : ℝ)
    (hp : 0 < 1+t*‖a‖^2) (hn : 0 < 1-t*‖b‖^2) :
    0 ≤ ‖h‖^2+t*((inner ℝ h a)^2-(inner ℝ h b)^2) := by
  have cs (z : E) : (inner ℝ h z)^2 ≤ ‖h‖^2*‖z‖^2 := by
    simpa [mul_pow] using
      (sq_le_sq₀ (abs_nonneg (inner ℝ h z)) (mul_nonneg (norm_nonneg h) (norm_nonneg z))).mpr
        (abs_real_inner_le_norm h z)
  rcases le_total 0 t with hpos | hneg
  · nlinarith only [mul_le_mul_of_nonneg_left (cs b) hpos,
      mul_nonneg hpos (sq_nonneg (inner ℝ h a)), mul_nonneg hn.le (sq_nonneg ‖h‖)]
  · nlinarith only [mul_le_mul_of_nonpos_left (cs a) hneg,
      mul_nonpos_of_nonpos_of_nonneg hneg (sq_nonneg (inner ℝ h b)),
      mul_nonneg hp.le (sq_nonneg ‖h‖)]

private theorem least_from_stationarity (M W Z : Fin m → E) (a b : E) (t : ℝ)
    (hp : 0 < 1+t*‖a‖^2) (hn : 0 < 1-t*‖b‖^2)
    (hs : ∀ i, W i-M i = -t • ((inner ℝ (W i) a) • a-(inner ℝ (W i) b) • b))
    (hlevel : ‖read Z a‖^2-‖read Z b‖^2=‖read W a‖^2-‖read W b‖^2) :
    ∑ i, ‖W i-M i‖^2 ≤ ∑ i, ‖Z i-M i‖^2 := by
  let H := fun i => Z i-W i
  have surplus (i : Fin m) :
      0 ≤ ‖Z i-M i‖^2-‖W i-M i‖^2 +
        t*((inner ℝ (Z i) a)^2-(inner ℝ (Z i) b)^2-(inner ℝ (W i) a)^2+(inner ℝ (W i) b)^2) := by
    have hrow : Z i-M i = (W i-M i)+H i := by dsimp [H]; abel
    have hz (x : E) : inner ℝ (Z i) x = inner ℝ (W i) x+inner ℝ (H i) x := by
      dsimp [H]; rw [inner_sub_left]; ring
    have dot : inner ℝ (W i-M i) (H i) = -t*
        ((inner ℝ (W i) a)*(inner ℝ (H i) a)-(inner ℝ (W i) b)*(inner ℝ (H i) b)) := by
      rw [hs i, real_inner_smul_left, inner_sub_left, real_inner_smul_left, real_inner_smul_left,
        real_inner_comm (H i) a, real_inner_comm (H i) b]
    rw [hrow, norm_add_sq_real, dot, hz a, hz b]
    linarith only [regular_quadratic (H i) a b t hp hn]
  have hsum := Finset.sum_nonneg (s := Finset.univ) (fun i _ => surplus i)
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum] at hsum
  simp only [square_read] at hlevel
  linarith only [hsum, congrArg (fun z : ℝ => t*z) hlevel]

/-- Exact squared cost to attain a specified tied score. Both image axes
are assumed nonzero, so the secular multiplier is strictly between its poles. -/
theorem target_distance (M : Fin m → E) (q d : E) (hq : ‖q‖=1) (hd : ‖d‖=1) (c : ℝ) :
    let a := q+d
    let b := q-d
    let A := ‖a‖^2
    let B := ‖b‖^2
    let U := ‖read M a‖
    let V := ‖read M b‖
    0 < A → 0 < B → 0 < U → 0 < V →
    ∃ t : ℝ, 0 < 1+t*A ∧ 0 < 1-t*B ∧ (U/(1+t*A))^2-(V/(1-t*B))^2=4*c ∧
      IsLeast {s : ℝ | ∃ W : Fin m → E, (∑ i, ‖W i-M i‖^2)=s ∧ inner ℝ (read W q) (read W d)=c}
        ((U/(1+t*A)-U)^2/A+(V/(1-t*B)-V)^2/B) := by
  intro a b A B U V hA hB hU hV
  obtain ⟨t, ⟨hp,hn,hr⟩, _⟩ := unique_multiplier A B U V c hA hB hU hV
  refine ⟨t,hp,hn,hr,?_⟩
  let p := 1+t*A
  let n := 1-t*B
  have hab : inner ℝ a b=0 := by
    dsimp only [a,b]
    rw [inner_add_left,inner_sub_right,inner_sub_right,real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq,real_inner_comm d q,hq,hd]
    ring
  have hba := (real_inner_comm a b).trans hab
  let u := fun i => inner ℝ (M i) a/p
  let v := fun i => inner ℝ (M i) b/n
  let W := fun i => M i+(-t) • (u i • a-v i • b)
  have hp' : p ≠ 0 := hp.ne'
  have hn' : n ≠ 0 := hn.ne'
  have waz (i : Fin m) : inner ℝ (W i) a = u i := by
    dsimp only [W]
    rw [inner_add_left,real_inner_smul_left,inner_sub_left,real_inner_smul_left,
      real_inner_smul_left,real_inner_self_eq_norm_sq,hba,mul_zero,sub_zero]
    change inner ℝ (M i) a + -t*(inner ℝ (M i) a/p*A) = inner ℝ (M i) a/p
    field_simp [hp']
    dsimp only [p]; ring
  have wbz (i : Fin m) : inner ℝ (W i) b = v i := by
    dsimp only [W]
    rw [inner_add_left,real_inner_smul_left,inner_sub_left,real_inner_smul_left,
      real_inner_smul_left,real_inner_self_eq_norm_sq,hab,mul_zero,zero_sub]
    change inner ℝ (M i) b + -t*(-(inner ℝ (M i) b/n*B)) = inner ℝ (M i) b/n
    field_simp [hn']
    dsimp only [n]; ring
  have hu : (∑ i, (u i)^2) = (U/p)^2 := by
    simp only [u,U,div_pow,square_read,Finset.sum_div]
  have hv : (∑ i, (v i)^2) = (V/n)^2 := by
    simp only [v,V,div_pow,square_read,Finset.sum_div]
  have htie : inner ℝ (read W q) (read W d)=c := by
    have pol := score_axes W q d
    change ‖read W a‖^2-‖read W b‖^2 = _ at pol
    simp only [square_read,waz,wbz,hu,hv] at pol
    linarith only [pol,hr]
  have hs (i : Fin m) : W i - M i = -t • (u i • a-v i • b) := by dsimp only [W]; abel
  have he (i : Fin m) : ‖W i - M i‖^2=t^2*((u i)^2*A+(v i)^2*B) := by
    rw [hs,norm_smul,mul_pow,Real.norm_eq_abs,sq_abs,norm_sub_sq_real,real_inner_smul_left,
      real_inner_smul_right,hab,mul_zero,mul_zero,mul_zero,sub_zero,norm_smul,norm_smul,
      mul_pow,mul_pow,Real.norm_eq_abs,Real.norm_eq_abs,sq_abs,sq_abs]
    dsimp only [A,B]; ring
  have cost : (∑ i, ‖W i - M i‖^2) = (U/p-U)^2/A+(V/n-V)^2/B := by
    simp only [he,← Finset.mul_sum,Finset.sum_add_distrib,← Finset.sum_mul,hu,hv]
    field_simp [hp',hn',hA.ne',hB.ne']
    dsimp only [p,n]; ring
  refine ⟨⟨W,cost,htie⟩,?_⟩
  rintro s ⟨Z,rfl,hz⟩
  rw [← cost]
  apply least_from_stationarity M W Z a b t hp hn
  · simpa only [waz,wbz] using hs
  · change ‖read Z (q+d)‖^2-‖read Z (q-d)‖^2 = ‖read W (q+d)‖^2-‖read W (q-d)‖^2
    rw [score_axes,score_axes,hz,htie]

end
end AtlasWhitebox.Attention.TiedWeightTarget
