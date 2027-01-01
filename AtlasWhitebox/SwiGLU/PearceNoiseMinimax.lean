import AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography

/-!
# Sharp noise amplification of fixed scalar antipodal probes

For linear measurements of an unconstrained real signal, the minimum absolute sum of
coefficients reproducing a target is its exact noise amplification. A maximizing signal
exists and yields a common corrupted observation for two opposite targets. The geometry
applies to a GLU because an antipodal sum is linear in its symmetric Pearce matrix.
-/

namespace AtlasWhitebox.SwiGLU.PearceNoiseMinimax

open scoped BigOperators
open AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography

noncomputable section

variable {m : ℕ} {V : Type*} [AddCommGroup V] [Module ℝ V]

private theorem weighted_abs_bound (c e : Fin m → ℝ) {ε : ℝ} (hε : 0 ≤ ε)
    (he : ‖e‖ ≤ ε) : |∑ i, c i * e i| ≤ ε * ∑ i, |c i| := by
  have he' := (pi_norm_le_iff_of_nonneg hε).mp he
  calc
    _ ≤ ∑ i, |c i * e i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, ε * |c i| := by
      apply Finset.sum_le_sum
      intro i _
      rw [abs_mul, mul_comm ε]
      exact mul_le_mul_of_nonneg_left (he' i) (abs_nonneg _)
    _ = _ := (Finset.mul_sum ..).symm

private theorem dual_coordinates (g : StrongDual ℝ (Fin m → ℝ)) (y : Fin m → ℝ) :
    g y = ∑ i, g (Pi.single i 1) * y i := by
  classical
  have expand : (∑ i, y i • Pi.single i (1 : ℝ)) = y := by
    ext j
    simp [Finset.sum_apply, Pi.single_apply]
  calc
    g y = g (∑ i, y i • Pi.single i (1 : ℝ)) := congrArg g expand.symm
    _ = _ := by simp only [map_sum, map_smul, smul_eq_mul, mul_comm]

private theorem dual_coordinate_mass_le (g : StrongDual ℝ (Fin m → ℝ)) :
    (∑ i : Fin m, |g (Pi.single i 1)|) ≤ ‖g‖ := by
  let sign := fun i : Fin m => if g (Pi.single i 1) < 0 then (-1 : ℝ) else 1
  have hs : ‖sign‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun i => by
    dsimp [sign]
    split <;> simp
  have hread : g sign = ∑ i, |g (Pi.single i 1)| := by
    rw [dual_coordinates g sign]
    refine Finset.sum_congr rfl fun i _ => ?_
    dsimp [sign]
    split <;> rename_i h
    · simp [abs_of_neg h]
    · simp [abs_of_nonneg (le_of_not_gt h)]
  have hb := g.unit_le_opNorm sign hs
  rw [Real.norm_eq_abs, hread, abs_of_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _)] at hb
  exact hb

/-- A real functional on a finite-dimensional measurement range takes its positive norm on
the closed unit ball. This also covers a zero-dimensional range and the zero functional. -/
private theorem range_norm_attained (S : Submodule ℝ (Fin m → ℝ)) (f : StrongDual ℝ S) :
    ∃ u : S, ‖u‖ ≤ 1 ∧ f u = ‖f‖ := by
  let ball := Metric.closedBall (0 : S) 1
  have hm (x : S) : x ∈ ball ↔ ‖x‖ ≤ 1 := by simp [ball]
  obtain ⟨u, hu, hmax⟩ := (isCompact_closedBall (0 : S) 1).exists_isMaxOn
    (show ball.Nonempty from ⟨0, (hm 0).mpr (by simp)⟩) f.continuous.continuousOn
  have hpos : 0 ≤ f u := by simpa using hmax ((hm 0).mpr (by simp))
  refine ⟨u, (hm u).mp hu, le_antisymm ?_ ?_⟩
  · exact (le_abs_self (f u)).trans (f.unit_le_opNorm u ((hm u).mp hu))
  · apply ContinuousLinearMap.opNorm_le_of_unit_norm hpos
    intro y hy
    rw [Real.norm_eq_abs, abs_le]
    have hneg : f (-y) ≤ f u := hmax ((hm (-y)).mpr (by simp [hy]))
    rw [map_neg] at hneg
    exact ⟨by linarith, hmax ((hm y).mpr hy.le)⟩

/-- Matching primal and dual certificates. The coefficient vector reproduces the target;
the normalized signal attains its absolute coefficient sum. -/
theorem optimal_noise_certificate (A : V →ₗ[ℝ] (Fin m → ℝ)) (L : V →ₗ[ℝ] ℝ)
    (h : LinearMap.ker A ≤ LinearMap.ker L) :
    ∃ (c : Fin m → ℝ) (z : V), (∀ x, L x = ∑ i, c i * A x i) ∧
      ‖A z‖ ≤ 1 ∧ L z = ∑ i, |c i| := by
  let f₀ := ((LinearMap.ker A).liftQ L h).comp A.quotKerEquivRange.symm.toLinearMap
  let f : StrongDual ℝ (LinearMap.range A) := f₀.toContinuousLinearMap
  have f_image (x : V) : f ⟨A x, ⟨x, rfl⟩⟩ = L x := by
    change (LinearMap.ker A).liftQ L h (A.quotKerEquivRange.symm ⟨A x, _⟩) = L x
    rw [LinearMap.quotKerEquivRange_symm_apply_image]
    rfl
  obtain ⟨g, hg, hnorm⟩ := exists_extension_norm_eq (LinearMap.range A) f
  let c := fun i : Fin m => g (Pi.single i 1)
  have hrep (x : V) : L x = ∑ i, c i * A x i := by
    rw [← f_image x, ← hg ⟨A x, ⟨x, rfl⟩⟩]
    exact dual_coordinates g (A x)
  obtain ⟨⟨y, ⟨z, rfl⟩⟩, hu, hfu⟩ := range_norm_attained (LinearMap.range A) f
  have hunit : ‖A z‖ ≤ 1 := hu
  have hL : L z = ‖g‖ := (f_image z).symm.trans (hfu.trans hnorm.symm)
  refine ⟨c, z, hrep, hunit, le_antisymm ?_ ?_⟩
  · have hb := weighted_abs_bound c (A z) zero_le_one hunit
    rw [← hrep z, one_mul] at hb
    exact (le_abs_self _).trans hb
  · exact (dual_coordinate_mass_le g).trans hL.ge

/-- Every other exact set of interpolation weights has greater or equal absolute sum. -/
theorem certificate_minimizes_mass (A : V →ₗ[ℝ] (Fin m → ℝ)) (L : V →ₗ[ℝ] ℝ)
    (c b : Fin m → ℝ) (z : V) (hunit : ‖A z‖ ≤ 1) (hatt : L z = ∑ i, |c i|)
    (hb : ∀ x, L x = ∑ i, b i * A x i) : (∑ i, |c i|) ≤ ∑ i, |b i| := by
  have bound := weighted_abs_bound b (A z) zero_le_one hunit
  rw [← hb z, one_mul] at bound
  exact hatt.symm.le.trans ((le_abs_self _).trans bound)

/-- For every noise level and error budget, arbitrary decoders succeed precisely above the
attained minimum coefficient mass times the noise level. -/
theorem all_decoder_minimax (A : V →ₗ[ℝ] (Fin m → ℝ)) (L : V →ₗ[ℝ] ℝ)
    (h : LinearMap.ker A ≤ LinearMap.ker L) :
    ∃ c : Fin m → ℝ, (∀ x, L x = ∑ i, c i * A x i) ∧
      ∀ ε : ℝ, 0 ≤ ε → ∀ B : ℝ,
      (∃ d : (Fin m → ℝ) → ℝ, ∀ (x : V) (e : Fin m → ℝ),
        ‖e‖ ≤ ε → |d (A x + e) - L x| ≤ B) ↔ ε * (∑ i, |c i|) ≤ B := by
  obtain ⟨c, z, hrep, hunit, hatt⟩ := optimal_noise_certificate A L h
  refine ⟨c, hrep, fun ε hε B => ⟨?_, ?_⟩⟩
  · rintro ⟨d, good⟩
    have hnorm : ‖ε • A z‖ ≤ ε := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hε]
      simpa using mul_le_mul_of_nonneg_left hunit hε
    have hp := good (ε • z) (-(ε • A z)) (by simpa using hnorm)
    have hm := good (-(ε • z)) (ε • A z) hnorm
    simp only [map_neg, map_smul, neg_add_cancel, add_neg_cancel, smul_eq_mul, hatt,
      abs_le] at hm hp
    linarith
  · intro hB
    refine ⟨fun y => ∑ i, c i * y i, fun x e he => ?_⟩
    simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib, ← hrep x, add_sub_cancel_left]
    exact (weighted_abs_bound c e hε he).trans hB

/-- When a noiseless fiber changes the target, every decoder has unbounded worst-case error
even at the single observed vector zero. -/
theorem unbounded_error_on_zero_read (A : V →ₗ[ℝ] (Fin m → ℝ)) (L : V →ₗ[ℝ] ℝ)
    (h : ¬ LinearMap.ker A ≤ LinearMap.ker L) (d : (Fin m → ℝ) → ℝ) (M : ℝ) :
    ∃ x, A x = 0 ∧ M < |d 0 - L x| := by
  obtain ⟨z, hz, hz'⟩ := Set.not_subset.mp h
  change A z = 0 at hz
  change L z ≠ 0 at hz'
  let a := (d 0 + |M| + 1) / L z
  refine ⟨a • z, by simp [hz], ?_⟩
  rw [map_smul, smul_eq_mul, show a * L z = d 0 + |M| + 1 by
    exact div_mul_cancel₀ _ hz']
  have hlt := le_abs_self M
  have hsign : d 0 - (d 0 + |M| + 1) ≤ 0 := by linarith [abs_nonneg M]
  rw [abs_of_nonpos hsign]
  linarith

/-- The target has finite noise amplification precisely when a measurement combination
reproduces it. No finiteness assumption on the signal space is needed. -/
theorem readable_iff_coefficients (A : V →ₗ[ℝ] (Fin m → ℝ)) (L : V →ₗ[ℝ] ℝ) :
    LinearMap.ker A ≤ LinearMap.ker L ↔
      ∃ c : Fin m → ℝ, ∀ x, L x = ∑ i, c i * A x i := by
  constructor
  · intro h
    obtain ⟨c, _, hr, _⟩ := optimal_noise_certificate A L h
    exact ⟨c, hr⟩
  · rintro ⟨c, h⟩ x hx
    change A x = 0 at hx
    change L x = 0
    simp [h x, hx]

section GLU

open Matrix AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

variable {n : ℕ}

/-- For a fixed input, the scalar quadratic is linear in the unknown up matrix. -/
def quadraticMeasurement (x : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ →ₗ[ℝ] ℝ where
  toFun W := dotProduct x (W.mulVec x)
  map_add' U V := by rw [Matrix.add_mulVec, dotProduct_add]
  map_smul' r U := by simp only [Matrix.smul_mulVec, dotProduct_smul, RingHom.id_apply]

/-- A width-`n` unit-sum GLU with identity gate weights and a scalar sum as its down map. -/
def gateRead (ψ : ℝ → ℝ) (W : Matrix (Fin n) (Fin n) ℝ) (x : Fin n → ℝ) : ℝ :=
  dotProduct (fun _ : Fin 1 => (1 : ℝ))
    (gluMatrix ψ 1 W (fun _ _ => 1) x + gluMatrix ψ 1 W (fun _ _ => 1) (-x))

/-- Fixed scalar antipodal probes of real GLUs obey the sharp all-decoder minimax law.
The premise says that every up matrix invisible at the probes is invisible at the target. -/
theorem glu_probe_noise_minimax {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (p : Fin m → Fin n → ℝ) (y : Fin n → ℝ)
    (h : ∀ W, (∀ t, gateRead ψ W (p t) = 0) → gateRead ψ W y = 0) :
    ∃ c : Fin m → ℝ, (∀ W, gateRead ψ W y = ∑ i, c i * gateRead ψ W (p i)) ∧
      ∀ ε : ℝ, 0 ≤ ε → ∀ B : ℝ,
      (∃ d : (Fin m → ℝ) → ℝ, ∀ (W : Matrix (Fin n) (Fin n) ℝ) (e : Fin m → ℝ),
        ‖e‖ ≤ ε → |d ((fun i => gateRead ψ W (p i)) + e) - gateRead ψ W y| ≤ B) ↔
        ε * (∑ i, |c i|) ≤ B := by
  let A := LinearMap.pi fun i => quadraticMeasurement (p i)
  let L := quadraticMeasurement y
  have hr (W : Matrix (Fin n) (Fin n) ℝ) (x : Fin n → ℝ) :
      gateRead ψ W x = quadraticMeasurement x W := scalar_glu_even_eq_quadratic hψ W x
  have hker : LinearMap.ker A ≤ LinearMap.ker L := by
    intro W hW
    change A W = 0 at hW
    change quadraticMeasurement y W = 0
    rw [← hr]
    exact h W fun i => (hr W (p i)).trans (congrFun hW i)
  have hA (W : Matrix (Fin n) (Fin n) ℝ) : A W = fun i => quadraticMeasurement (p i) W :=
    funext fun _ => rfl
  simpa only [hr, hA, L] using all_decoder_minimax A L hker

end GLU

section Adaptive

variable {D : Type*}

/-- Each scalar answer lies within the noise budget for the query chosen from precisely
its earlier answers. The history length supplies the query index to the policy. -/
def Admissible (probe : D → V →ₗ[ℝ] ℝ) (next : List ℝ → D) (ε : ℝ)
    (x : V) (s : Fin m → ℝ) : Prop :=
  ∀ i : Fin m, |s i - probe (next ((List.ofFn s).take i.val)) x| ≤ ε

/-- The zero-transcript path of any successful adaptive policy admits fixed interpolation
weights with at most the same worst-case error. The dictionary may be infinite. -/
theorem adaptive_zero_path_dominance (probe : D → V →ₗ[ℝ] ℝ) (next : List ℝ → D)
    (L : V →ₗ[ℝ] ℝ) (d : (Fin m → ℝ) → ℝ) {ε B : ℝ} (he : 0 ≤ ε)
    (hgood : ∀ (x : V) (s : Fin m → ℝ), Admissible probe next ε x s →
      |d s - L x| ≤ B) :
    ∃ c : Fin m → ℝ, (∀ x, L x = ∑ i, c i * probe (next (List.replicate i.val 0)) x) ∧
      ε * (∑ i, |c i|) ≤ B := by
  let A := LinearMap.pi fun i : Fin m => probe (next (List.replicate i.val 0))
  have hzero (x : V) (hx : ‖A x‖ ≤ ε) : |d 0 - L x| ≤ B := by
    apply hgood x 0
    intro i
    have hprefix : (List.ofFn (0 : Fin m → ℝ)).take i.val = List.replicate i.val 0 := by
      change (List.ofFn (fun _ : Fin m => (0 : ℝ))).take i.val = _
      simp [List.ofFn_const]
    rw [hprefix]
    simpa only [A, LinearMap.pi_apply, Pi.zero_apply, zero_sub, abs_neg, Real.norm_eq_abs] using
      (pi_norm_le_iff_of_nonneg he).mp hx i
  have hker : LinearMap.ker A ≤ LinearMap.ker L := by
    by_contra hk
    obtain ⟨z, hz, hbad⟩ := unbounded_error_on_zero_read A L hk d B
    exact (not_lt_of_ge (hzero z (by simpa [hz] using he))) hbad
  obtain ⟨c, z, hr, hunit, hatt⟩ := optimal_noise_certificate A L hker
  refine ⟨c, hr, ?_⟩
  have hn : ‖A (ε • z)‖ ≤ ε := by
    rw [map_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg he]
    simpa using mul_le_mul_of_nonneg_left hunit he
  have hp := hzero (ε • z) hn
  have hm := hzero (-(ε • z)) (by simpa only [map_neg, norm_neg] using hn)
  simp only [map_neg, map_smul, smul_eq_mul, hatt, abs_le] at hm hp
  linarith

/-- Sharp equivalence over all deterministic policies, all decoders, and an arbitrary nonempty
dictionary. A fixed schedule that repeats indices is permitted. -/
theorem adaptive_iff_fixed_dictionary [Nonempty D] (probe : D → V →ₗ[ℝ] ℝ)
    (L : V →ₗ[ℝ] ℝ) {ε B : ℝ} (he : 0 ≤ ε) :
    (∃ (next : List ℝ → D) (d : (Fin m → ℝ) → ℝ), ∀ x s,
      Admissible probe next ε x s → |d s - L x| ≤ B) ↔
      ∃ (p : Fin m → D) (c : Fin m → ℝ), (∀ x, L x = ∑ i, c i * probe (p i) x) ∧
        ε * (∑ i, |c i|) ≤ B := by
  constructor
  · rintro ⟨next, d, good⟩
    exact ⟨fun i => next (List.replicate i.val 0), adaptive_zero_path_dominance probe next L d he good⟩
  · rintro ⟨p, c, hr, hb⟩
    classical
    let next := fun h : List ℝ => if hh : h.length < m then p ⟨h.length, hh⟩ else Classical.arbitrary D
    refine ⟨next, fun s => ∑ i, c i * s i, ?_⟩
    intro x s hadm
    have hs (i : Fin m) : next ((List.ofFn s).take i.val) = p i := by
      have hlen : ((List.ofFn s).take i.val).length = i.val := by
        simp
      simp only [next, hlen, dif_pos i.isLt]
    let e := fun i => s i - probe (p i) x
    have he' : ‖e‖ ≤ ε := (pi_norm_le_iff_of_nonneg he).mpr fun i => by
      simpa only [Real.norm_eq_abs, e, hs i] using hadm i
    calc
      |∑ i, c i * s i - L x| = |∑ i, c i * e i| := by
        rw [hr x]
        simp only [e, mul_sub, Finset.sum_sub_distrib]
      _ ≤ ε * ∑ i, |c i| := weighted_abs_bound c e he he'
      _ ≤ B := hb

end Adaptive

end

end AtlasWhitebox.SwiGLU.PearceNoiseMinimax
