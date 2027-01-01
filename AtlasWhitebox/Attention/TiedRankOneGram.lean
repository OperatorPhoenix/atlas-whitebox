import AtlasWhitebox.Attention.TiedWeightRadius

/-! A quartic criterion for a single shared rank-one change to a real weight matrix. -/

namespace AtlasWhitebox.Attention.TiedRankOneGram

noncomputable section
open scoped BigOperators

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

private def liftPair (a b : E) (s t : ℝ) : E :=
  (s/‖a‖^2) • a + (t/‖b‖^2) • b

private theorem lifted (a b : E) (hab : inner ℝ a b = 0) (ha : a ≠ 0) (hb : b ≠ 0)
    (s t : ℝ) :
    inner ℝ (liftPair a b s t) a = s ∧ inner ℝ (liftPair a b s t) b = t ∧
    ‖liftPair a b s t‖^2 = s^2/‖a‖^2 + t^2/‖b‖^2 := by
  have A := (norm_ne_zero_iff.mpr ha)
  have B := (norm_ne_zero_iff.mpr hb)
  have hba : inner ℝ b a = 0 := (real_inner_comm a b).trans hab
  simp only [liftPair, inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq,
    hba, hab, mul_zero, zero_add, add_zero, norm_add_sq_real, real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  constructor
  · field_simp
  constructor <;> field_simp

private theorem input_budget (a b h : E) (hab : inner ℝ a b=0) (ha : a≠0) (hb : b≠0) :
    (inner ℝ h a)^2/‖a‖^2 + (inner ℝ h b)^2/‖b‖^2 ≤ ‖h‖^2 := by
  let s := inner ℝ h a
  let t := inner ℝ h b
  let v := liftPair a b s t
  have V : ‖v‖^2 = s^2/‖a‖^2 + t^2/‖b‖^2 := (lifted a b hab ha hb s t).2.2
  have I : inner ℝ h v = s^2/‖a‖^2 + t^2/‖b‖^2 := by
    dsimp only [v,liftPair]
    rw [inner_add_right,real_inner_smul_right,real_inner_smul_right]
    change _*s+_*t = _
    ring
  have D := sq_nonneg ‖h-v‖
  rw [norm_sub_sq_real,I,V] at D
  change s^2/‖a‖^2 + t^2/‖b‖^2 ≤ ‖h‖^2
  linarith

private theorem norm_sq_pair (p n : F) (s t : ℝ) :
    ‖s • p - t • n‖^2 = s^2*‖p‖^2 + t^2*‖n‖^2 - 2*s*t*inner ℝ p n := by
  simp only [norm_sub_sq_real,real_inner_smul_left,real_inner_smul_right,norm_smul,
    Real.norm_eq_abs,mul_pow,sq_abs]
  ring

private theorem inner_minimizer (w : F) (unit : ∃ u : F, ‖u‖=1) :
    ∃ u : F, ‖u‖=1 ∧ inner ℝ w u = -‖w‖ := by
  obtain ⟨u,hu⟩ := unit
  by_cases zero : w=0
  · exact ⟨u,hu,by simp [zero]⟩
  have hw := norm_pos_iff.mpr zero
  refine ⟨-(‖w‖⁻¹ • w), ?_, ?_⟩
  · rw [norm_neg,norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hw),inv_mul_cancel₀ hw.ne']
  · rw [inner_neg_right,real_inner_smul_right,real_inner_self_eq_norm_sq]
    field_simp

private theorem expanded (p n u : F) (s t : ℝ) (hu : ‖u‖=1) :
    ‖p+s • u‖^2-‖n+t • u‖^2 =
      ‖p‖^2-‖n‖^2+s^2-t^2+2*inner ℝ (s • p-t • n) u := by
  simp only [norm_add_sq_real,inner_sub_left,real_inner_smul_left,real_inner_smul_right,
    norm_smul,Real.norm_eq_abs,mul_pow,sq_abs,hu]
  ring

private theorem support_iff (p n : F) (s t c : ℝ) (unit : ∃ u : F, ‖u‖=1) :
    (∀ u : F, ‖u‖=1 → c ≤ ‖p+s • u‖^2-‖n+t • u‖^2) ↔
      2*‖s • p-t • n‖ ≤ ‖p‖^2-‖n‖^2+s^2-t^2-c := by
  constructor
  · intro h
    obtain ⟨u,hu,hw⟩ := inner_minimizer (s • p-t • n) unit
    have h' := h u hu
    rw [expanded p n u s t hu,hw] at h'
    linarith
  · intro h u hu
    have C := real_inner_le_norm (-(s • p-t • n)) u
    rw [inner_neg_left,norm_neg,hu,mul_one] at C
    rw [expanded p n u s t hu]
    linarith

private theorem signed_quartic (l base cross : ℝ) (hb : 0≤base) (hc : 0≤cross) :
    2*Real.sqrt (base+cross) ≤ l ↔
    0≤l ∧ 0≤l^2-4*base ∧ (4*cross)^2 ≤ (l^2-4*base)^2 := by
  have hrad : 0≤base+cross := add_nonneg hb hc
  have hs := Real.sq_sqrt hrad
  have hnon : 0≤2*Real.sqrt (base+cross) := by positivity
  have N : 0 ≤ 4*cross := by positivity
  constructor
  · intro h
    have hl := hnon.trans h
    have h2 := (sq_le_sq₀ hnon hl).mpr h
    have R : 4*cross ≤ l^2-4*base := by nlinarith only [h2,hs]
    exact ⟨hl,N.trans R,(sq_le_sq₀ N (N.trans R)).mpr R⟩
  · rintro ⟨hl,hr,h⟩
    have R := (sq_le_sq₀ N hr).mp h
    apply (sq_le_sq₀ hnon hl).mp
    nlinarith only [R,hs]

private def worst (p n : F) (x y : ℝ) : ℝ :=
  Real.sqrt (x^2*‖p‖^2+y^2*‖n‖^2+2*x*y*|inner ℝ p n|)

private theorem worst_sq (p n : F) (x y : ℝ) (hx : 0≤x) (hy : 0≤y) :
    (worst p n x y)^2=x^2*‖p‖^2+y^2*‖n‖^2+2*x*y*|inner ℝ p n| := by
  apply Real.sq_sqrt
  positivity

private theorem worst_attained (p n : F) (x y : ℝ) (hx : 0≤x) (hy : 0≤y) :
    ∃ t : ℝ, t^2=y^2 ∧ ‖x • p-t • n‖=worst p n x y := by
  have W := worst_sq p n x y hx hy
  have N : 0≤worst p n x y := Real.sqrt_nonneg _
  by_cases hg : 0 ≤ inner ℝ p n
  · refine ⟨-y,by ring,?_⟩
    apply (sq_eq_sq₀ (norm_nonneg _) N).mp
    rw [norm_sq_pair,W,abs_of_nonneg hg]
    ring
  · refine ⟨y,rfl,?_⟩
    apply (sq_eq_sq₀ (norm_nonneg _) N).mp
    rw [norm_sq_pair,W,abs_of_nonpos (le_of_not_ge hg)]
    ring

private theorem worst_bound (p n : F) (s t y : ℝ) (ht : |t|≤y) :
    ‖s • p-t • n‖ ≤ worst p n |s| y := by
  have hy := (abs_nonneg t).trans ht
  have T := (sq_le_sq₀ (abs_nonneg t) hy).mpr ht
  rw [sq_abs] at T
  have sy := mul_le_mul_of_nonneg_left ht (abs_nonneg s)
  have cross := (neg_le_abs (s*t*inner ℝ p n)).trans
    (show |s*t*inner ℝ p n| ≤ |s| * y * |inner ℝ p n| by
      simpa only [abs_mul] using mul_le_mul_of_nonneg_right sy (abs_nonneg (inner ℝ p n)))
  have nonneg : 0≤worst p n |s| y := Real.sqrt_nonneg _
  apply (sq_le_sq₀ (norm_nonneg _) nonneg).mp
  rw [norm_sq_pair,worst_sq p n |s| y (abs_nonneg s) hy,sq_abs]
  linarith only [mul_le_mul_of_nonneg_right T (sq_nonneg ‖n‖),cross]

private def criterion (A B U V G r c z : ℝ) : Prop :=
  let l := U-V-B*r^2+(A+B)*z-c
  let rem := l^2-4*(A*U*z+B*V*(r^2-z))
  0≤l ∧ 0≤rem ∧ 64*A*B*G^2*z*(r^2-z)≤rem^2

private theorem criterion_iff (p n : F) (A B r c z x y : ℝ) (hx : 0≤x) (hy : 0≤y)
    (X : x^2=A*z) (Y : y^2=B*(r^2-z)) :
    criterion A B (‖p‖^2) (‖n‖^2) (inner ℝ p n) r c z ↔
      2*worst p n x y ≤ ‖p‖^2-‖n‖^2+x^2-y^2-c := by
  let l := ‖p‖^2-‖n‖^2+x^2-y^2-c
  let base := x^2*‖p‖^2+y^2*‖n‖^2
  let cross := 2*x*y*|inner ℝ p n|
  have S := signed_quartic l base cross (by dsimp [base]; positivity) (by dsimp [cross]; positivity)
  change _ ↔ 2*Real.sqrt (base+cross) ≤ l
  rw [S]
  have L : l = ‖p‖^2-‖n‖^2-B*r^2+(A+B)*z-c := by dsimp [l]; rw [X,Y]; ring
  have Q : base = A*‖p‖^2*z+B*‖n‖^2*(r^2-z) := by dsimp [base]; rw [X,Y]; ring
  have C : (4*cross)^2 = 64*A*B*(inner ℝ p n)^2*z*(r^2-z) := by
    dsimp only [cross]
    simp only [mul_pow,sq_abs,X,Y]
    ring
  rw [L,Q,C]
  rfl

/-- One scalar budget allocation and three guarded polynomial inequalities characterize
every allowed edit. The centers may have either sign of their mutual inner product. -/
theorem rank_one_quartic_gram (a b : E) (p n : F) (hab : inner ℝ a b=0)
    (ha : a≠0) (hb : b≠0) (unit : ∃ u : F, ‖u‖=1) (r c : ℝ) (hr : 0≤r) :
    let A := ‖a‖^2
    let B := ‖b‖^2
    let U := ‖p‖^2
    let V := ‖n‖^2
    let G := inner ℝ p n
    let L := fun z : ℝ => U-V-B*r^2+(A+B)*z-c
    let R := fun z : ℝ => (L z)^2-4*(A*U*z+B*V*(r^2-z))
    (∀ (h : E) (u : F), ‖h‖≤r → ‖u‖=1 →
      c ≤ ‖p+(inner ℝ h a) • u‖^2-‖n+(inner ℝ h b) • u‖^2) ↔
    ∀ z ∈ Set.Icc (0:ℝ) (r^2), 0≤L z ∧ 0≤R z ∧ 64*A*B*G^2*z*(r^2-z)≤(R z)^2 := by
  change (∀ (h : E) (u : F), ‖h‖≤r → ‖u‖=1 → _) ↔ ∀ z ∈ Set.Icc (0:ℝ) (r^2),
    criterion (‖a‖^2) (‖b‖^2) (‖p‖^2) (‖n‖^2) (inner ℝ p n) r c z
  let A := ‖a‖^2
  let B := ‖b‖^2
  have hA : 0<A := sq_pos_of_pos (norm_pos_iff.mpr ha)
  have hB : 0<B := sq_pos_of_pos (norm_pos_iff.mpr hb)
  constructor
  · intro safe z hz
    let x := Real.sqrt (A*z)
    let y := Real.sqrt (B*(r^2-z))
    have hx : 0≤x := Real.sqrt_nonneg _
    have hy : 0≤y := Real.sqrt_nonneg _
    have X : x^2=A*z := Real.sq_sqrt (mul_nonneg hA.le hz.1)
    have Y : y^2=B*(r^2-z) := Real.sq_sqrt (mul_nonneg hB.le (sub_nonneg.mpr hz.2))
    obtain ⟨t,T,N⟩ := worst_attained p n x y hx hy
    let h := liftPair a b x t
    obtain ⟨hs,ht,hv⟩ := lifted a b hab ha hb x t
    have fit : ‖h‖≤r := by
      apply (sq_le_sq₀ (norm_nonneg _) hr).mp
      change ‖liftPair a b x t‖^2 ≤ _
      rw [hv]
      change x^2/A+t^2/B ≤ _
      rw [T,X,Y]
      field_simp
      linarith
    have allu (u : F) (hu : ‖u‖=1) := safe h u fit hu
    have H := (support_iff p n x t c unit).mp (by
      intro u hu
      simpa only [h,hs,ht] using allu u hu)
    rw [N,T] at H
    exact (criterion_iff p n A B r c z x y hx hy X Y).mpr H
  · intro good h u hh hu
    let s := inner ℝ h a
    let t := inner ℝ h b
    let z := s^2/A
    have hz : 0≤z := div_nonneg (sq_nonneg _) hA.le
    have hbudget : z+t^2/B ≤ r^2 :=
      (input_budget a b h hab ha hb).trans ((sq_le_sq₀ (norm_nonneg _) hr).mpr hh)
    have up : z≤r^2 := by linarith [div_nonneg (sq_nonneg t) hB.le]
    let y := Real.sqrt (B*(r^2-z))
    have hy : 0≤y := Real.sqrt_nonneg _
    have Y : y^2=B*(r^2-z) := Real.sq_sqrt (mul_nonneg hB.le (sub_nonneg.mpr up))
    have X : |s|^2=A*z := by dsimp [z]; rw [sq_abs]; field_simp
    have T : t^2≤y^2 := by
      rw [Y,mul_comm]
      apply (div_le_iff₀ hB).mp
      linarith
    have small : |t|≤y := (sq_le_sq₀ (abs_nonneg _) hy).mp (by simpa only [sq_abs] using T)
    have H := (criterion_iff p n A B r c z |s| y (abs_nonneg s) hy X Y).mp (good z ⟨hz,up⟩)
    rw [sq_abs] at H
    apply (support_iff p n s t c unit).mpr _ u hu
    linarith [worst_bound p n s t y small]

#print axioms rank_one_quartic_gram

open TiedWeightRadius (read Output)

private theorem edits_score {m : ℕ} (M : Fin m → E) (q d h : E) (v : Output m) :
    4*inner ℝ (read (fun i => M i+v i • h) q) (read (fun i => M i+v i • h) d) =
      ‖read M (q+d)+(inner ℝ h (q+d)) • v‖^2-
      ‖read M (q-d)+(inner ℝ h (q-d)) • v‖^2 := by
  let W := fun i => M i+v i • h
  have edited (y : E) : read W y = read M y + (inner ℝ h y) • v := by
    ext i
    change inner ℝ (M i+v i • h) y = inner ℝ (M i) y+inner ℝ h y*v i
    rw [inner_add_left,real_inner_smul_left,mul_comm (v i)]
  have add : read W (q+d) = read W q + read W d := by ext i; exact inner_add_right _ _ _
  have sub : read W (q-d) = read W q - read W d := by ext i; exact inner_sub_right _ _ _
  rw [← edited,← edited,add,sub,norm_add_sq_real,norm_sub_sq_real]
  change 4*inner ℝ (read W q) (read W d) = _
  ring

private theorem edit_energy {m : ℕ} (h : E) (v : Output m) :
    ∑ i, ‖v i • h‖^2 = ‖v‖^2*‖h‖^2 := by
  rw [EuclideanSpace.real_norm_sq_eq,Finset.sum_mul]
  simp only [norm_smul,Real.norm_eq_abs,mul_pow,sq_abs]

private theorem output_direction {m : ℕ} (v : Output (m+1)) :
    ∃ u : Output (m+1), ‖u‖=1 ∧ ‖v‖ • u=v := by
  by_cases hz : v=0
  · exact ⟨EuclideanSpace.single 0 (1:ℝ),by simp,by simp [hz]⟩
  have hp := norm_pos_iff.mpr hz
  refine ⟨‖v‖⁻¹ • v,?_,?_⟩
  · rw [norm_smul,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hp),inv_mul_cancel₀ hp.ne']
  · rw [smul_smul,mul_inv_cancel₀ hp.ne',one_smul]

/-- All row factorizations of a rank-one weight change satisfy the score floor exactly
when the corresponding three polynomials are nonnegative on the squared budget interval. -/
theorem operator_rank_one_score {m : ℕ} (M : Fin (m+1) → E) (q d : E)
    (hq : ‖q‖=1) (hd : ‖d‖=1) (ha : q+d≠0) (hb : q-d≠0) (r c : ℝ) (hr : 0≤r) :
    let a := q+d
    let b := q-d
    let A := ‖a‖^2
    let B := ‖b‖^2
    let U := ‖read M a‖^2
    let V := ‖read M b‖^2
    let G := inner ℝ (read M a) (read M b)
    let L := fun z : ℝ => U-V-B*r^2+(A+B)*z-4*c
    let R := fun z : ℝ => (L z)^2-4*(A*U*z+B*V*(r^2-z))
    (∀ (h : E) (g : Fin (m+1) → ℝ), (∑ i, ‖g i • h‖^2)≤r^2 →
      let W := fun i => M i+g i • h
      c ≤ inner ℝ (read W q) (read W d)) ↔
    ∀ z ∈ Set.Icc (0:ℝ) (r^2), 0≤L z ∧ 0≤R z ∧ 64*A*B*G^2*z*(r^2-z)≤(R z)^2 := by
  dsimp only
  have orth : inner ℝ (q+d) (q-d) = 0 := by
    rw [inner_add_left,inner_sub_right,inner_sub_right,real_inner_self_eq_norm_sq,
      real_inner_self_eq_norm_sq,real_inner_comm d q,hq,hd]
    ring
  have unit : ∃ u : Output (m+1), ‖u‖=1 := ⟨EuclideanSpace.single 0 (1:ℝ),by simp⟩
  have gram := rank_one_quartic_gram (q+d) (q-d) (read M (q+d)) (read M (q-d))
    orth ha hb unit r (4*c) hr
  dsimp only at gram
  rw [← gram]
  constructor
  · intro raw h u hh hu
    have energy := edit_energy h u
    rw [hu,one_pow,one_mul] at energy
    have safe := raw h (fun i => u i) (energy.le.trans ((sq_le_sq₀ (norm_nonneg _) hr).mpr hh))
    have four := edits_score M q d h u
    dsimp only at safe
    linarith only [safe,four]
  · intro normalized h g energy
    let v : Output (m+1) := WithLp.toLp 2 g
    obtain ⟨u,hu,radial⟩ := output_direction v
    have fit : ‖‖v‖ • h‖ ≤ r := by
      apply (sq_le_sq₀ (norm_nonneg _) hr).mp
      rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg (norm_nonneg _),mul_pow,← edit_energy]
      exact energy
    have same (x : E) : (inner ℝ (‖v‖ • h) x) • u = (inner ℝ h x) • v := by
      rw [real_inner_smul_left,mul_comm,← smul_smul,radial]
    have safe := normalized (‖v‖ • h) u fit hu
    rw [same,same,← edits_score] at safe
    change c ≤ inner ℝ (read (fun i => M i+v i • h) q) (read (fun i => M i+v i • h) d)
    linarith only [safe]

#print axioms operator_rank_one_score

end
end AtlasWhitebox.Attention.TiedRankOneGram
