import AtlasWhitebox.SwiGLU.SubspaceAdaptivePhase

/-! # Stable adaptive phase retrieval with a finite predetermined menu

The first s squared probes are fixed. A final probe chosen from a finite menu using
the reported noisy prefix resolves the sign/support candidates. The decoder has a global
square-root error bound on the real model union in the sign-quotient sup norm.
-/

namespace AtlasWhitebox.SwiGLU.RobustSubspacePhase

open Matrix AtlasWhitebox.SwiGLU.SubspaceAdaptivePhase
open scoped Topology
noncomputable section
variable {n s : ℕ} {ι κ : Type*} [Fintype ι] [Fintype κ]

private theorem positive_floor {α : Type*} (F : Finset α) (f : α → ℝ)
    (hf : ∀ i ∈ F, 0 < f i) : ∃ c > 0, ∀ i ∈ F, c < f i := by
  classical
  by_cases h : F.Nonempty
  · obtain ⟨i,hi,hmin⟩ := F.exists_min_image f h
    exact ⟨f i / 2, half_pos (hf i hi), fun j hj => lt_of_lt_of_le (half_lt_self (hf i hi)) (hmin j hj)⟩
  · exact ⟨1,zero_lt_one,fun i hi => False.elim (h ⟨i,hi⟩)⟩

/-- For every fixed tuple length, a finite unit-bounded menu contains a probe
with a uniform positive angular margin against every nonzero member of any tuple. -/
theorem uniform_menu (hn : 0 < n) (κ : Type*) [Fintype κ] :
    ∃ (F : Finset (Vec n)) (c : ℝ), 0 < c ∧ (∀ a ∈ F, ‖a‖ ≤ 1) ∧
      ∀ z : κ → Vec n, ∃ a ∈ F, ∀ i, c * ‖z i‖ ≤ |dotProduct a (z i)| := by
  classical
  let S := Metric.sphere (0 : Vec n) 1
  let X := κ → S
  have localChoice (x : X) : ∃ (a : Vec n) (d : ℝ),
      ‖a‖ ≤ 1 ∧ 0 < d ∧ ∀ i, d < |dotProduct a (x i).val| := by
    let T := insert 0 (Finset.univ.image (fun i => (x i).val))
    obtain ⟨a, ha, hsep⟩ := finite_sign_separation T
    have hp (i : κ) : 0 < |dotProduct a (x i).val| := by
      apply abs_pos.mpr
      intro h
      have hzero := hsep _ (Finset.mem_insert_of_mem (Finset.mem_image.mpr ⟨i,Finset.mem_univ _,rfl⟩))
        0 (Finset.mem_insert_self _ _) (by simp [h])
      have hnorm : ‖(x i).val‖ = 1 := by simpa only [S, Metric.mem_sphere, dist_zero_right] using (x i).property
      rcases hzero with he | he <;> simp [he] at hnorm
    obtain ⟨d,hd,hsmall⟩ := positive_floor Finset.univ _ (fun i _ => hp i)
    exact ⟨a,d,ha,hd,fun i => hsmall i (Finset.mem_univ _)⟩
  choose probe margin hprobe hpos hsmall using localChoice
  let U (x : X) : Set X := {y | ∀ i, margin x < |dotProduct (probe x) (y i).val|}
  have hopen (x : X) : IsOpen (U x) := by
    change IsOpen {y : X | ∀ i, margin x < |dotProduct (probe x) (y i).val|}
    rw [Set.setOf_forall]
    apply isOpen_iInter_of_finite
    intro i
    apply isOpen_lt continuous_const
    apply Continuous.abs
    exact continuous_const.dotProduct (continuous_subtype_val.comp (continuous_apply i))
  obtain ⟨T,cover⟩ := CompactSpace.elim_nhds_subcover U (fun x => (hopen x).mem_nhds (hsmall x))
  obtain ⟨c,hc,hcsmall⟩ := positive_floor T margin (fun i _ => hpos i)
  refine ⟨T.image probe,c,hc,fun a ha => ?_, fun z => ?_⟩
  · obtain ⟨i,_,rfl⟩ := Finset.mem_image.mp ha
    exact hprobe i
  · let fallback : S := ⟨Pi.single (⟨0,hn⟩ : Fin n) 1, by simp [S, Pi.norm_single]⟩
    let x (i : κ) : S := if h : z i = 0 then fallback else
      ⟨‖z i‖⁻¹ • z i, by simp [S,norm_smul,norm_ne_zero_iff.mpr h]⟩
    have hcov : x ∈ ⋃ t ∈ T, U t := by rw [cover]; trivial
    obtain ⟨t,ht,hx⟩ := Set.mem_iUnion₂.mp hcov
    refine ⟨probe t, Finset.mem_image.mpr ⟨t,ht,rfl⟩,fun i => ?_⟩
    by_cases hz : z i = 0
    · simp [hz]
    · have hh := (hcsmall t ht).trans (hx i)
      have hnorm := norm_pos_iff.mpr hz
      simp only [x, dif_neg hz, dotProduct_smul, smul_eq_mul, inv_mul_eq_div, abs_div, abs_of_pos hnorm] at hh
      exact ((lt_div_iff₀ hnorm).mp hh).le

/-- Worst-case error between two nonnegative amplitudes is bounded by the square root
of their absolute intensity difference, including a negative reported intensity. -/
theorem intensity_sqrt_error (t d ε : ℝ) (hε : 0 ≤ ε) (h : |t^2 - d| ≤ ε) :
    abs (|t| - Real.sqrt d) ≤ Real.sqrt ε := by
  have hδ := Real.sqrt_nonneg d
  have he := Real.sqrt_nonneg ε
  have hesq := Real.sq_sqrt hε
  have hd := (Real.sq_sqrt' : (Real.sqrt d)^2 = max d 0)
  have ha := abs_nonneg t
  have hs : |t|^2 = t^2 := sq_abs t
  have hlo := (abs_le.mp h).1
  have hhi := (abs_le.mp h).2
  apply abs_le.mpr
  rcases le_total 0 d with hd0 | hd0
  · rw [max_eq_left hd0] at hd
    constructor
    · by_contra! hh
      nlinarith [mul_pos (by linarith : 0 < Real.sqrt d - |t| - Real.sqrt ε)
        (by linarith : 0 < Real.sqrt d + |t| + Real.sqrt ε), mul_nonneg ha he]
    · by_contra! hh
      nlinarith [mul_pos (by linarith : 0 < |t| - Real.sqrt d - Real.sqrt ε)
        (by linarith : 0 < |t| + Real.sqrt d + Real.sqrt ε), mul_nonneg hδ he]
  · rw [Real.sqrt_eq_zero_of_nonpos hd0]
    constructor
    · linarith
    · by_contra! hh
      nlinarith [mul_pos (by linarith : 0 < |t| - Real.sqrt ε) (by linarith : 0 < |t| + Real.sqrt ε)]


/-- Distance of real weight vectors modulo a simultaneous sign change. -/
def orbitDist (x y : Vec n) : ℝ := min ‖x-y‖ ‖x+y‖

private theorem orbit_triangle (x y z : Vec n) :
    orbitDist x z ≤ ‖x-y‖ + orbitDist y z := by
  unfold orbitDist
  rcases le_total ‖y-z‖ ‖y+z‖ with h | h
  · rw [min_eq_left h]
    exact (min_le_left _ _).trans (by simpa [sub_add_sub_cancel] using norm_add_le (x-y) (y-z))
  · rw [min_eq_right h]
    exact (min_le_right _ _).trans (by simpa only [show x-y+(y+z) = x+z by abel] using norm_add_le (x-y) (y+z))

private theorem projected_orbits (a x y : Vec n) {c : ℝ} (hc : 0 ≤ c)
    (hsub : c * ‖x-y‖ ≤ |dotProduct a (x-y)|)
    (hadd : c * ‖x+y‖ ≤ |dotProduct a (x+y)|) :
    c * orbitDist x y ≤ abs (|dotProduct a x| - |dotProduct a y|) := by
  rw [dotProduct_sub] at hsub
  rw [dotProduct_add] at hadd
  have hs := (mul_le_mul_of_nonneg_left (min_le_left ‖x-y‖ ‖x+y‖) hc).trans hsub
  have hp := (mul_le_mul_of_nonneg_left (min_le_right ‖x-y‖ ‖x+y‖) hc).trans hadd
  unfold orbitDist
  rcases le_total 0 (dotProduct a x) with hx | hx <;>
    rcases le_total 0 (dotProduct a y) with hy | hy
  · simpa [abs_of_nonneg hx, abs_of_nonneg hy] using hs
  · simpa [abs_of_nonneg hx, abs_of_nonpos hy] using hp
  · rw [abs_of_nonpos hx,abs_of_nonneg hy, ← neg_add', abs_neg]
    exact hp
  · rw [abs_of_nonpos hx,abs_of_nonpos hy,neg_sub_neg,abs_sub_comm]
    exact hs

private def rows (a : Fin s → Vec n) : Vec n →ₗ[ℝ] Vec s :=
  LinearMap.pi (fun i => dotProductEquiv ℝ (Fin n) (a i))

/-- A fixed signed read map injective on each plane admits linear extensions of its
inverse, with a uniform operator-norm bound over the finite model family. -/
private theorem inverses (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n)
    (hinj : ∀ j (x : Vec n), x ∈ V j → (∀ i, dotProduct (a i) x = 0) → x = 0) :
    ∃ (g : ι → Vec s →L[ℝ] Vec n) (B : ℝ), 0 ≤ B ∧ (∀ j, ‖g j‖ ≤ B) ∧
      ∀ j (x : Vec n), x ∈ V j → g j (rows a x) = x := by
  classical
  let L (j : ι) := (rows a).comp (V j).subtype
  have hL (j : ι) : LinearMap.ker (L j) = ⊥ := by
    rw [Submodule.eq_bot_iff]
    intro x hx
    apply Subtype.ext
    exact hinj j x.val x.property (fun i => congrFun (show L j x = 0 from hx) i)
  let g (j : ι) := ((V j).subtype.comp (L j).leftInverse).toContinuousLinearMap
  refine ⟨g, ∑ j, ‖g j‖, Finset.sum_nonneg (fun _ _ => norm_nonneg _),
    fun j => Finset.single_le_sum (fun i _ => norm_nonneg (g i)) (Finset.mem_univ j), ?_⟩
  intro j x hx
  exact congrArg Subtype.val (LinearMap.leftInverse_apply_of_inj (hL j) (⟨x,hx⟩ : V j))

private def signedLift (d : Vec s) (sign : Fin s → Bool) : Vec s := fun i =>
  if sign i then -Real.sqrt (d i) else Real.sqrt (d i)

private theorem signedLift_close (a : Fin s → Vec n) (x : Vec n) (d : Vec s) {ε : ℝ} (hε : 0 ≤ ε)
    (h : ∀ i, |(dotProduct (a i) x)^2 - d i| ≤ ε) :
    ∃ sign, ‖rows a x - signedLift d sign‖ ≤ Real.sqrt ε := by
  classical
  refine ⟨fun i => decide (dotProduct (a i) x < 0), (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr ?_⟩
  intro i
  have he := intensity_sqrt_error _ _ _ hε (h i)
  change |dotProduct (a i) x - (if decide (dotProduct (a i) x < 0) then -Real.sqrt (d i) else Real.sqrt (d i))| ≤ _
  by_cases hi : dotProduct (a i) x < 0
  · simp only [hi, decide_true, if_true, sub_neg_eq_add]
    rwa [abs_of_neg hi, ← neg_add', abs_neg] at he
  · simpa [hi,abs_of_nonneg (le_of_not_gt hi)] using he


private def functional (a : Vec n) := ((dotProductEquiv ℝ (Fin n)) a).toContinuousLinearMap

private theorem abs_read_lipschitz (a x y : Vec n) :
    abs (|dotProduct a x| - |dotProduct a y|) ≤ ‖functional a‖ * ‖x-y‖ := by
  apply (abs_abs_sub_abs_le_abs_sub _ _).trans
  rw [← dotProduct_sub]
  exact (functional a).le_opNorm _

private theorem abs_read_triangle (u v w : ℝ) : |u-w| ≤ |u-v| + |v-w| := by
  simpa only [Real.dist_eq] using dist_triangle u v w

/-- All first-stage and final probes have sup norm at most one. The same deterministic
selector and decoder work for every error level and every amplitude on the model union. -/
theorem stable_union (hn : 0 < n) (V : ι → Submodule ℝ (Vec n))
    (hd : ∀ j, Module.finrank ℝ (V j) ≤ s) :
    ∃ (a : Fin s → Vec n) (F : Finset (Vec n)) (last : Vec s → Vec n)
      (decode : Vec s → ℝ → Vec n) (C : ℝ), 0 < C ∧
      (∀ i, ‖a i‖ ≤ 1) ∧ (∀ b ∈ F, ‖b‖ ≤ 1) ∧ (∀ d, last d ∈ F) ∧
      ∀ j (x : Vec n), x ∈ V j → ∀ (d : Vec s) (r ε : ℝ), 0 ≤ ε →
        (∀ i, |(dotProduct (a i) x)^2 - d i| ≤ ε) →
        |(dotProduct (last d) x)^2 - r| ≤ ε →
        orbitDist x (decode d r) ≤ C * Real.sqrt ε := by
  classical
  cases isEmpty_or_nonempty ι with
  | inl empty =>
    exact ⟨0,{0},fun _ => 0,fun _ _ => 0,1,zero_lt_one,by simp,by simp,by simp,fun j => isEmptyElim j⟩
  | inr nonempty =>
    let K := ι × (Fin s → Bool)
    obtain ⟨a,ha,hinj⟩ := simultaneous_reads V hd
    obtain ⟨g,B,hB,hg,hleft⟩ := inverses V a hinj
    let candidates (d : Vec s) (i : K) := g i.1 (signedLift d i.2)
    obtain ⟨F,c,hc,hF,angular⟩ := uniform_menu hn (K × K × Bool)
    let directions (d : Vec s) (q : K × K × Bool) :=
      if q.2.2 then candidates d q.1 + candidates d q.2.1
      else candidates d q.1 - candidates d q.2.1
    choose last hmenu hmargin using fun d => angular (directions d)
    let H := ∑ b ∈ F, ‖functional b‖
    have hH : 0 ≤ H := Finset.sum_nonneg (fun _ _ => norm_nonneg _)
    have hfun (d : Vec s) : ‖functional (last d)‖ ≤ H :=
      Finset.single_le_sum (fun (b : Vec n) _ => norm_nonneg (functional b)) (hmenu d)
    let residual (d : Vec s) (r : ℝ) (i : K) :=
      abs (|dotProduct (last d) (candidates d i)| - Real.sqrt r)
    have best (d : Vec s) (r : ℝ) : ∃ i : K, ∀ j, residual d r i ≤ residual d r j := by
      obtain ⟨i,_,hi⟩ := Finset.univ.exists_min_image (residual d r) Finset.univ_nonempty
      exact ⟨i,fun j => hi j (Finset.mem_univ _)⟩
    choose select hbest using best
    let decode := fun d r => candidates d (select d r)
    let C := B + (2*(H*B+1))/c
    refine ⟨a,F,last,decode,C,by dsimp [C]; positivity,ha,hF,hmenu,?_⟩
    intro j x hx d r ε he hprefix hfinal
    obtain ⟨sign,hsg⟩ := signedLift_close a x d he hprefix
    let i : K := (j,sign)
    let y := candidates d i
    let z := decode d r
    let E := Real.sqrt ε
    have hE : 0 ≤ E := Real.sqrt_nonneg _
    have hxy : ‖x-y‖ ≤ B*E := by
      calc
        ‖x-y‖ = ‖g j (rows a x - signedLift d sign)‖ := by rw [map_sub,hleft j x hx]
        _ ≤ ‖g j‖ * ‖rows a x - signedLift d sign‖ := (g j).le_opNorm _
        _ ≤ B*E := mul_le_mul (hg j) hsg (norm_nonneg _) hB
    have hmxy := (abs_read_lipschitz (last d) y x).trans
      (mul_le_mul (hfun d) ((norm_sub_rev y x) ▸ hxy) (norm_nonneg _) hH)
    have hexact := intensity_sqrt_error _ _ _ he hfinal
    have herr : residual d r i ≤ (H*B+1)*E := by
      have htr := abs_read_triangle |dotProduct (last d) y| |dotProduct (last d) x| (Real.sqrt r)
      change abs (|dotProduct (last d) y| - Real.sqrt r) ≤ _
      linarith [show abs (|dotProduct (last d) x| - Real.sqrt r) ≤ E from hexact,
        show abs (|dotProduct (last d) y| - |dotProduct (last d) x|) ≤ (H*B)*E from
          hmxy.trans_eq (mul_assoc H B E).symm]
    have hresz := (hbest d r i).trans herr
    have hgap : abs (|dotProduct (last d) y| - |dotProduct (last d) z|) ≤ 2*(H*B+1)*E := by
      have htr := abs_read_triangle |dotProduct (last d) y| (Real.sqrt r) |dotProduct (last d) z|
      rw [abs_sub_comm (Real.sqrt r)] at htr
      change abs (|dotProduct (last d) z| - Real.sqrt r) ≤ _ at hresz
      change abs (|dotProduct (last d) y| - Real.sqrt r) ≤ _ at herr
      linarith
    have horiz := projected_orbits (last d) y z hc.le
      (hmargin d (i,select d r,false)) (hmargin d (i,select d r,true))
    have hδ : orbitDist y z ≤ 2*(H*B+1)*E/c := (le_div_iff₀ hc).mpr
      (by rw [mul_comm]; exact horiz.trans hgap)
    calc orbitDist x z ≤ ‖x-y‖ + orbitDist y z := orbit_triangle x y z
         _ ≤ B*E + 2*(H*B+1)*E/c := add_le_add hxy hδ
         _ = C*E := by dsimp [C]; ring


open AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.SwiGLU.AdaptiveRankOnePhase

/-- The stable two-stage observations can be supplied by actual tied real GLU evaluations. -/
theorem stable_tied_glu (hn : 0 < n) (V : ι → Submodule ℝ (Vec n))
    (hd : ∀ j, Module.finrank ℝ (V j) ≤ s) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    ∃ (a : Fin s → Vec n) (F : Finset (Vec n)) (last : Vec s → Vec n)
      (decode : Vec s → ℝ → Vec n) (C : ℝ), 0 < C ∧
      (∀ i, ‖a i‖ ≤ 1) ∧ (∀ b ∈ F, ‖b‖ ≤ 1) ∧ (∀ d, last d ∈ F) ∧
      ∀ j (x : Vec n), x ∈ V j → ∀ (d : Vec s) (r ε : ℝ), 0 ≤ ε →
        (∀ i, |tiedRead ψ x (a i) - d i| ≤ ε) → |tiedRead ψ x (last d) - r| ≤ ε →
        orbitDist x (decode d r) ≤ C * Real.sqrt ε := by
  simpa only [tied_read_eq_square hψ] using stable_union hn V hd

/-- Transcript compatibility under adversarial additive intensity error at every round. -/
def Compatible (p : Policy n) (x : Vec n) (h : Fin k → ℝ) (ε : ℝ) : Prop :=
  ∀ i : Fin k, |(dotProduct (p i.val (fun j => h ⟨j.val,lt_trans j.isLt i.isLt⟩)) x)^2 - h i| ≤ ε

/-- Any bounded adaptive protocol, with any number of calls, admits indistinguishable
zero and coordinate-axis signals at error t². One estimate incurs sign-orbit error ≥t/2. -/
theorem bounded_policy_noise_floor {k : ℕ} (p : Policy n) (hp : ∀ k h, ‖p k h‖ ≤ 1)
    (i : Fin n) (t : ℝ) (ht : 0 ≤ t) (estimate : (Fin k → ℝ) → Vec n) :
    let x := Pi.single i t
    Compatible p 0 (0 : Fin k → ℝ) (t^2) ∧ Compatible p x (0 : Fin k → ℝ) (t^2) ∧
      t/2 ≤ max (orbitDist 0 (estimate 0)) (orbitDist x (estimate 0)) := by
  let x : Vec n := Pi.single i t
  have hnorm : ‖x‖ = t := by simp [x,Pi.norm_single,Real.norm_eq_abs,abs_of_nonneg ht]
  refine ⟨fun j => by simpa using sq_nonneg t, fun j => ?_, ?_⟩
  · let a := p j.val (fun _ => 0)
    have ha : |a i| ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).mp (hp _ _) i
    change |(dotProduct a (Pi.single i t))^2 - 0| ≤ t^2
    rw [dotProduct_single,sub_zero,abs_of_nonneg (sq_nonneg _),mul_pow]
    have hsq : (a i)^2 ≤ 1 := (sq_le_one_iff_abs_le_one _).mpr ha
    simpa only [one_mul] using mul_le_mul_of_nonneg_right hsq (sq_nonneg t)
  · let z := estimate 0
    have h1 := norm_sub_norm_le x z
    have h2 := norm_sub_norm_le x (-z)
    rw [norm_neg,sub_neg_eq_add] at h2
    have hdist : t-‖z‖ ≤ orbitDist x z := le_min (hnorm ▸ h1) (hnorm ▸ h2)
    have hz : orbitDist (0 : Vec n) z = ‖z‖ := by simp [orbitDist]
    change t/2 ≤ max (orbitDist 0 z) (orbitDist x z)
    rw [hz]
    exact le_max_iff.mpr (by by_cases hl : t/2 ≤ ‖z‖; exact Or.inl hl; exact Or.inr (by linarith))
/-- On any direction u, errors t²‖u‖₁² conceal t·u on the all-zero path of every
unit-bounded deterministic policy. This applies to each nonzero plane in a model union. -/
theorem direction_noise_floor {k : ℕ} (p : Policy n) (hp : ∀ k h, ‖p k h‖ ≤ 1)
    (u : Vec n) (t : ℝ) (ht : 0 ≤ t) (estimate : (Fin k → ℝ) → Vec n) :
    let ε := (t * ∑ i, |u i|)^2
    Compatible p 0 (0 : Fin k → ℝ) ε ∧ Compatible p (t • u) (0 : Fin k → ℝ) ε ∧
      t*‖u‖/2 ≤ max (orbitDist 0 (estimate 0)) (orbitDist (t • u) (estimate 0)) := by
  let S := ∑ i, |u i|
  let x := t • u
  have hS : 0 ≤ S := Finset.sum_nonneg (fun i _ => abs_nonneg _)
  have hnorm : ‖x‖ = t * ‖u‖ := by simp [x,norm_smul,abs_of_nonneg ht]
  refine ⟨fun j => by simpa only [dotProduct_zero, Pi.zero_apply, sub_zero, zero_pow (by decide : 2 ≠ 0), abs_zero] using sq_nonneg (t*S),fun j => ?_,?_⟩
  · let a := p j.val (fun _ => 0)
    have ha : ∀ i, |a i| ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).mp (hp _ _)
    have bound : |dotProduct a u| ≤ S := by
      apply (Finset.abs_sum_le_sum_abs _ _).trans
      apply Finset.sum_le_sum
      intro i _
      rw [abs_mul]
      exact mul_le_of_le_one_left (abs_nonneg _) (ha i)
    change |(dotProduct a (t • u))^2 - 0| ≤ (t*S)^2
    rw [dotProduct_smul,smul_eq_mul,sub_zero,abs_of_nonneg (sq_nonneg _),sq_le_sq,
      abs_mul,abs_mul,abs_of_nonneg ht,abs_of_nonneg hS]
    exact mul_le_mul_of_nonneg_left bound ht
  · let z := estimate 0
    have h1 := norm_sub_norm_le x z
    have h2 := norm_sub_norm_le x (-z)
    rw [norm_neg,sub_neg_eq_add] at h2
    have hdist : t*‖u‖-‖z‖ ≤ orbitDist x z := le_min (hnorm ▸ h1) (hnorm ▸ h2)
    have hz : orbitDist (0 : Vec n) z = ‖z‖ := by simp [orbitDist]
    change t*‖u‖/2 ≤ max (orbitDist 0 z) (orbitDist x z)
    rw [hz]
    exact le_max_iff.mpr (by by_cases hl : t*‖u‖/2 ≤ ‖z‖; exact Or.inl hl; exact Or.inr (by linarith))

end
end AtlasWhitebox.SwiGLU.RobustSubspacePhase
