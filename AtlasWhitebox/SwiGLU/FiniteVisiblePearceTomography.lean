import AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness.PearceOperatorAndMatrix

/-!
# Finite antipodal tomography of visible GLU quadratic forms

Each query returns one exact scalar antipodal sum at a chosen vector. Unordered basis
pair sums identify a symmetric matrix. A deterministic query policy using fewer
measurements has an all-zero transcript on some nonzero width-`n` GLU readout.
For a known, possibly singular, normalization map the recoverable bilinear form is its
pullback to the input. A spanning family of visible directions suffices.
-/

namespace AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography

open Matrix AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open scoped BigOperators

noncomputable section

variable {n k : ℕ}

/-- The probe indexed by an unordered pair; a repeated index gives twice its basis vector. -/
def pairProbe : Sym2 (Fin n) → (Fin n → ℝ) :=
  Sym2.lift ⟨fun i j => Pi.single i 1 + Pi.single j 1, fun _ _ => add_comm _ _⟩

private theorem basisPair_read (H : Matrix (Fin n) (Fin n) ℝ) (hH : H.IsSymm)
    (i j : Fin n) :
    dotProduct (pairProbe s(i, j)) (H.mulVec (pairProbe s(i, j))) =
      H i i + 2 * H i j + H j j := by
  simp only [pairProbe, Sym2.lift_mk, Matrix.mulVec_add, add_dotProduct, dotProduct_add]
  have hji : H j i = H i j := congrFun (congrFun hH i) j
  simp [dotProduct, Matrix.mulVec, Pi.single_apply, hji]
  ring

/-- Exact reconstruction on a fixed collection of `choose (n+1) 2` scalar antipodal reads. -/
theorem symmetric_matrix_eq_iff_pair_reads {H K : Matrix (Fin n) (Fin n) ℝ}
    (hH : H.IsSymm) (hK : K.IsSymm) :
    (∀ a : Sym2 (Fin n), dotProduct (pairProbe a) (H.mulVec (pairProbe a)) =
      dotProduct (pairProbe a) (K.mulVec (pairProbe a))) ↔ H = K := by
  constructor
  · intro heq
    have pair (i j : Fin n) := heq s(i, j)
    simp only [basisPair_read H hH, basisPair_read K hK] at pair
    ext i j
    linarith [pair i i, pair j j, pair i j]
  · rintro rfl _
    rfl

/-- Linear observation map on the independent coefficients of a symmetric matrix. -/
private def sampleMap (points : Fin k → Fin n → ℝ) :
    (Sym2 (Fin n) → ℝ) →ₗ[ℝ] (Fin k → ℝ) :=
  LinearMap.pi fun t => ∑ i : Fin n, ∑ j : Fin n,
    (points t i * points t j) • LinearMap.proj (R := ℝ) (φ := fun _ : Sym2 (Fin n) => ℝ) s(i, j)

private def coeffMatrix (a : Sym2 (Fin n) → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => a s(i, j)

private theorem coeffMatrix_symm (a : Sym2 (Fin n) → ℝ) : (coeffMatrix a).IsSymm := by
  ext i j
  exact congrArg a Sym2.eq_swap

private theorem sampleMap_eq (points : Fin k → Fin n → ℝ) (a : Sym2 (Fin n) → ℝ)
    (t : Fin k) :
    sampleMap points a t = dotProduct (points t) ((coeffMatrix a).mulVec (points t)) := by
  simp only [sampleMap, LinearMap.pi_apply, LinearMap.sum_apply, LinearMap.smul_apply,
    LinearMap.proj_apply, smul_eq_mul, dotProduct, Matrix.mulVec, coeffMatrix, Matrix.of_apply,
    Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- A nonzero symmetric matrix can evade any strictly undersized fixed list of scalar reads. -/
theorem exists_invisible_symmetric_matrix (hk : k < (n + 1).choose 2)
    (points : Fin k → Fin n → ℝ) :
    ∃ H : Matrix (Fin n) (Fin n) ℝ, H.IsSymm ∧ H ≠ 0 ∧
      ∀ t, dotProduct (points t) (H.mulVec (points t)) = 0 := by
  have hnot : ¬ Function.Injective (sampleMap points) := by
    intro hinj
    have hd := LinearMap.finrank_le_finrank_of_injective hinj
    simp only [Module.finrank_fintype_fun_eq_card, Sym2.card, Fintype.card_fin] at hd
    omega
  classical
  rw [Function.Injective] at hnot
  push Not at hnot
  obtain ⟨a, b, hab, hne⟩ := hnot
  refine ⟨coeffMatrix (a - b), coeffMatrix_symm _, ?_, fun t => ?_⟩
  · intro hzero
    apply hne
    funext z
    induction z using Sym2.inductionOn with
    | _ i j =>
      exact sub_eq_zero.mp (congrFun (congrFun hzero i) j)
  · rw [← sampleMap_eq, map_sub, hab, sub_self]
    rfl

/-- One output and identity gate weights realize the quadratic read of any up matrix. -/
theorem scalar_glu_even_eq_quadratic {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (W : Matrix (Fin n) (Fin n) ℝ) (x : Fin n → ℝ) :
    dotProduct (fun _ : Fin 1 => (1 : ℝ))
      (gluMatrix ψ 1 W (fun _ _ => 1) x + gluMatrix ψ 1 W (fun _ _ => 1) (-x)) =
      dotProduct x (W.mulVec x) := by
  rw [gluMatrix_even_eq_bilinear hψ]
  simp [bilinearMatrix, Matrix.mulVec, dotProduct]

/-- Adaptive lower bound for the actual GLU scalar oracle. On its all-zero history the policy
chooses a fixed path, and fewer than `choose (n+1) 2` queries leave a nonzero quadratic invisible. -/
theorem adaptive_scalar_glu_lower_bound (hk : k < (n + 1).choose 2)
    (next : List ℝ → Fin n → ℝ) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    ∃ W : Matrix (Fin n) (Fin n) ℝ,
      let read := fun x : Fin n → ℝ => dotProduct (fun _ : Fin 1 => (1 : ℝ))
        (gluMatrix ψ 1 W (fun _ _ => 1) x + gluMatrix ψ 1 W (fun _ _ => 1) (-x))
      (∀ t < k, read (next (List.replicate t 0)) = 0) ∧ ∃ y, read y ≠ 0 := by
  let points := fun t : Fin k => next (List.replicate t.val 0)
  obtain ⟨W, hsym, hnz, hreads⟩ := exists_invisible_symmetric_matrix hk points
  refine ⟨W, ?_⟩
  dsimp only
  simp only [scalar_glu_even_eq_quadratic hψ]
  refine ⟨fun t ht => hreads ⟨t, ht⟩, ?_⟩
  by_contra! h
  apply hnz
  exact symmetric_matrix_unique_of_quadratic_eq hsym (by simp [Matrix.IsSymm])
    (fun x => by simpa using h x)

section VisibleRange

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem quad_add (H : E →ₗ[ℝ] E) (hs : H.IsSymmetric) (u v : E) :
    inner ℝ (u + v) (H (u + v)) =
      inner ℝ u (H u) + 2 * inner ℝ u (H v) + inner ℝ v (H v) := by
  rw [map_add, inner_add_left, inner_add_right, inner_add_right,
    show inner ℝ v (H u) = inner ℝ u (H v) by rw [real_inner_comm (H u) v, hs u v]]
  ring

/-- Finite pair sums recover precisely the visible bilinear pullback, including when the
normalization map is singular. The transformed probes may be linearly dependent. -/
theorem finite_visible_pullback_iff (T : E →ₗ[ℝ] E) (p : Fin n → E)
    (hspan : Submodule.span ℝ (Set.range (fun i => T (p i))) = LinearMap.range T)
    {H K : E →ₗ[ℝ] E} (hH : H.IsSymmetric) (hK : K.IsSymmetric) :
    (∀ i j, let z := T (p i + p j); inner ℝ z (H z) = inner ℝ z (K z)) ↔
      ∀ x y : E, inner ℝ (T x) (H (T y)) = inner ℝ (T x) (K (T y)) := by
  constructor
  · intro hp x y
    simp only [map_add T, quad_add H hH, quad_add K hK] at hp
    have hx : T x ∈ Submodule.span ℝ (Set.range (fun i => T (p i))) := by
      rw [hspan]
      exact ⟨x, rfl⟩
    have hy : T y ∈ Submodule.span ℝ (Set.range (fun i => T (p i))) := by
      rw [hspan]
      exact ⟨y, rfl⟩
    apply Submodule.span_induction₂ (p := fun u v _ _ =>
      inner ℝ u (H v) = inner ℝ u (K v)) _ _ _ _ _ _ _ hx hy
    · rintro _ _ ⟨i, rfl⟩ ⟨j, rfl⟩
      linarith [hp i i, hp j j, hp i j]
    · simp
    · simp
    · intro _ _ _ _ _ _ h₁ h₂
      simp only [inner_add_left, h₁, h₂]
    · intro _ _ _ _ _ _ h₁ h₂
      simp only [map_add, inner_add_right, h₁, h₂]
    · intro _ _ _ _ _ h
      simp only [real_inner_smul_left, h]
    · intro _ _ _ _ _ h
      simp only [map_smul, real_inner_smul_right, h]
  · exact fun h i j => h (p i + p j) (p i + p j)

open AtlasWhitebox.SwiGLU.PreNormBlockExactComposition

/-- A scalar antipodal read of the actual pre-normalized residual block. -/
def prenormRead {J : Type*} (D eps : ℝ) (C Γ : E →ₗ[ℝ] E) (s : Finset J)
    (ψ : ℝ → ℝ) (w u d : J → E) (v x : E) : ℝ :=
  inner ℝ v (prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d x +
    prenormGLUResidual D eps C Γ s (gatedAct ψ) w u d (-x))

/-- Complete characterization for two bias-free pre-normalized GLUs with the same known
normalization. The automatically positive denominator permits recovery from the raw scalar reads. -/
theorem finite_prenorm_reads_iff_visible_pearce {J J' : Type*} {D eps : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (C Γ : E →ₗ[ℝ] E) (p : Fin n → E)
    (hspan : Submodule.span ℝ (Set.range (fun i => Γ (C (p i)))) = LinearMap.range (Γ.comp C))
    (s : Finset J) (s' : Finset J') {ψ ψ' : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (hψ' : UnitSumGate ψ') (w u d : J → E) (w' u' d' : J' → E) (v : E) :
    (∀ i j, prenormRead D eps C Γ s ψ w u d v (p i + p j) =
      prenormRead D eps C Γ s' ψ' w' u' d' v (p i + p j)) ↔
      ∀ x y : E, inner ℝ (Γ (C x)) (pearceOp s w u d v (Γ (C y))) =
        inner ℝ (Γ (C x)) (pearceOp s' w' u' d' v (Γ (C y))) := by
  have equivalence := finite_visible_pullback_iff (Γ.comp C) p hspan
    (pearceOp_isSymmetric s w u d v) (pearceOp_isSymmetric s' w' u' d' v)
  refine Iff.trans ?_ equivalence
  have hpos (z : E) : (eps + ‖C z‖ ^ 2 / D)⁻¹ ≠ 0 := by positivity
  simp only [prenormRead, inner_prenorm_antipodal_eq_pearceOp hD heps.le C Γ s hψ,
    inner_prenorm_antipodal_eq_pearceOp hD heps.le C Γ s' hψ', LinearMap.comp_apply,
    mul_right_inj' (hpos _)]

/-- An orthogonal hidden direction gives a rank-one ambiguity on every input. -/
theorem orthogonal_direction_invisible (T : E →ₗ[ℝ] E) {z : E} (hz : z ≠ 0)
    (horth : ∀ x, inner ℝ z (T x) = 0) :
    ∃ H : E →ₗ[ℝ] E, H.IsSymmetric ∧
      (∀ x y, inner ℝ (T x) (H (T y)) = 0) ∧ inner ℝ z (H z) ≠ 0 := by
  refine ⟨(innerSL ℝ z).toLinearMap.smulRight z, ?_, ?_, ?_⟩
  · intro u v
    simp only [LinearMap.smulRight_apply, ContinuousLinearMap.coe_coe, innerSL_apply_apply,
      real_inner_smul_left, real_inner_smul_right]
    rw [real_inner_comm u z, mul_comm]
  · intro x y
    simp [horth]
  · simp [real_inner_smul_right, hz]

/-- In finite dimension, all-input visible quadratic reads identify every symmetric ambient
operator exactly when the known normalization map is surjective. -/
theorem ambient_identifiability_iff_surjective [FiniteDimensional ℝ E] (T : E →ₗ[ℝ] E) :
    (∀ H K : E →ₗ[ℝ] E, H.IsSymmetric → K.IsSymmetric →
      (∀ x, inner ℝ (T x) (H (T x)) = inner ℝ (T x) (K (T x))) → H = K) ↔
      Function.Surjective T := by
  constructor
  · intro hall
    by_contra h
    have hproper : LinearMap.range T ≠ ⊤ := fun ht => h (LinearMap.range_eq_top.mp ht)
    have horth : (LinearMap.range T)ᗮ ≠ ⊥ := fun hz => hproper (Submodule.orthogonal_eq_bot_iff.mp hz)
    obtain ⟨z, hz, hnz⟩ := (Submodule.ne_bot_iff _).mp horth
    obtain ⟨H, hH, hzero, hsep⟩ := orthogonal_direction_invisible T hnz
      (fun x => by rw [real_inner_comm]; exact hz (T x) ⟨x, rfl⟩)
    have hEq := hall H 0 hH (by intro u v; simp) (fun x => by simpa using hzero x x)
    simp [hEq] at hsep
  · intro hsurj H K hH hK hreads
    apply symmetric_operator_unique_of_quadratic_eq hH hK
    intro y
    obtain ⟨x, rfl⟩ := hsurj y
    exact hreads x

end VisibleRange

end

end AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography
