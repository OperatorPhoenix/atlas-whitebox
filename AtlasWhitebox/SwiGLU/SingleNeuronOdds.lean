import AtlasWhitebox.DecisionContracts.VocabularyOddsObservability
import VerificationKernel.Kernel.Decisions.EditGauge

/-!
# Identifying one final-layer down-column gain from three vocabulary odds

One original scalar activity is frozen at the input token. Editing its output gain
therefore changes the final residual by a scalar multiple of one stored column.
Three token-to-reference log odds give a common positive rescaling of the three
row contrasts. Determinants remove that unknown scale and recover the gain change.
-/

namespace AtlasWhitebox.SwiGLU.SingleNeuronOdds

open VerificationKernel.Mechanics.Recovered.EditGauge
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.VocabularyOddsObservability

/-- Different directions cannot give the same projective observation under the
indicated three-vector separation condition and a nonzero first edit. -/
theorem projective_localization {E I : Type*} [AddCommGroup E] [Module ℝ E]
    (b : E) (v : I → E)
    (h : ∀ i j, i ≠ j → ∀ x y z : ℝ, x • b + y • v i + z • v j = 0 → y = 0)
    {i j : I} {a c t u : ℝ} (ha : a ≠ 0) (ht : t ≠ 0)
    (he : a • (b + t • v i) = c • (b + u • v j)) : i = j := by
  by_contra hij
  apply mul_ne_zero ha ht
  apply h i j hij (a-c) (a*t) (-(c*u))
  calc
    _ = a • (b + t • v i) - c • (b + u • v j) := by module
    _ = 0 := sub_eq_zero.mpr he

/-- Once the direction is known, the independent baseline coefficient fixes
the projective rescaling and then the scalar edit amplitude. -/
theorem projective_amplitude {E : Type*} [AddCommGroup E] [Module ℝ E] (b v : E)
    (h : ∀ x y : ℝ, x • b + y • v = 0 → x = 0 ∧ y = 0)
    {a c t u : ℝ} (ha : a ≠ 0) (he : a • (b + t • v) = c • (b + u • v)) : t = u := by
  obtain ⟨hscale, hamp⟩ := h (a-c) (a*t-c*u) (by
    calc
      _ = a • (b + t • v) - c • (b + u • v) := by module
      _ = 0 := sub_eq_zero.mpr he)
  obtain rfl := sub_eq_zero.mp hscale
  exact mul_left_cancel₀ ha (sub_eq_zero.mp hamp)

/-- Sign-excluding native gate and up intervals certify a nonzero original activity. -/
theorem enclosed_activity_ne_zero (g u lo hi lo' hi' : ℝ) (hg : lo ≤ g ∧ g ≤ hi)
    (hu : lo' ≤ u ∧ u ≤ hi') (h1 : 0 < lo ∨ hi < 0) (h2 : 0 < lo' ∨ hi' < 0) :
    u * (g / (1 + Real.exp (-g))) ≠ 0 := by
  apply mul_ne_zero (by rcases h2 with h | h <;> intro e <;> linarith)
  apply div_ne_zero (by rcases h1 with h | h <;> intro e <;> linarith)
  positivity

abbrev Triple := Fin 3 → ℝ

/-- Oriented determinant of three ordered contrast rows. -/
noncomputable def det3 (b v w : Triple) : ℝ := Matrix.det (Matrix.of ![b, v, w])

private theorem numerator (a t : ℝ) (b v w : Triple) :
    det3 b (a • (b + t • v)) w = a*t*det3 b v w := by
  simp [det3, Matrix.det_fin_three, Pi.smul_apply, Pi.add_apply]
  ring

private theorem denominator (a t : ℝ) (b v w : Triple) :
    det3 (a • (b + t • v)) v w = a*det3 b v w := by
  simp [det3, Matrix.det_fin_three, Pi.smul_apply, Pi.add_apply]
  ring

private theorem det_repeat (b v : Triple) : det3 b v v = 0 := by
  simp [det3, Matrix.det_fin_three]
  ring

variable {E V I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype V] [Nonempty V]

/-- Three unnormalized token-to-reference row contrasts, with terminal gain folded in. -/
noncomputable def contrast (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E) (tokens : Fin 3 → V) (ref : V) :
    E →ₗ[ℝ] Triple := LinearMap.pi fun k => ((U (tokens k)) - U ref).comp G

noncomputable def logOdds (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E) (tokens : Fin 3 → V)
    (ref : V) (D eps : ℝ) (y : E) : Triple := fun k =>
  Real.log (terminalProb U G D eps y (tokens k) / terminalProb U G D eps y ref)

/-- The scale is the actual post-edit RMS scale. -/
theorem edited_log_odds (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E) (tokens : Fin 3 → V)
    (ref : V) (D eps : ℝ) (x d : E) (t : ℝ) :
    logOdds U G tokens ref D eps (x + t • d) =
      (normScale D eps (x + t • d))⁻¹ •
        (contrast U G tokens ref x + t • contrast U G tokens ref d) := by
  ext k
  rw [logOdds, log_odds_eq_contrast]
  simp [normVec, contrast, mul_sub]
  ring

/-- A nonzero gain change makes exactly the edited direction's determinant vanish. -/
theorem zero_minor_iff_edited (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E) (tokens : Fin 3 → V)
    (ref : V) {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x : E) (d : I → E)
    (activity : I → ℝ) (ha : ∀ i, activity i ≠ 0)
    (hd : ∀ i j, i ≠ j → det3 (contrast U G tokens ref x) (contrast U G tokens ref (d i))
      (contrast U G tokens ref (d j)) ≠ 0) (i j : I) {δ : ℝ} (hδ : δ ≠ 0) :
    det3 (contrast U G tokens ref x)
      (logOdds U G tokens ref D eps (x + (δ * activity i) • d i)) (contrast U G tokens ref (d j)) = 0
      ↔ i = j := by
  rw [edited_log_odds, numerator]
  have hscale := (normScale_pos hD heps (x + (δ * activity i) • d i)).ne'
  constructor
  · intro hz
    by_contra hij
    exact mul_ne_zero (mul_ne_zero (inv_ne_zero hscale) (mul_ne_zero hδ (ha i))) (hd i j hij) hz
  · rintro rfl
    simp [det_repeat]

/-- For any second neuron with a separating determinant, the log odds give the
signed gain change explicitly, even if it is zero. -/
theorem recover_gain_from_log_odds (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E) (tokens : Fin 3 → V)
    (ref : V) {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x v w : E) (h δ : ℝ) (hh : h ≠ 0)
    (hd : det3 (contrast U G tokens ref x) (contrast U G tokens ref v) (contrast U G tokens ref w) ≠ 0) :
    let C := contrast U G tokens ref
    let o := logOdds U G tokens ref D eps (x + (δ*h) • v)
    det3 (C x) o (C w) / (h * det3 o (C v) (C w)) = δ := by
  dsimp only
  rw [edited_log_odds, numerator, denominator]
  have hs := (normScale_pos hD heps (x + (δ*h) • v)).ne'
  field_simp

/-- All three observed probability ratios agree exactly for the same gain change on the
same neuron, or when both proposed gain changes are zero. -/
theorem terminal_odds_identify_edit [Nontrivial I] (U : V → E →ₗ[ℝ] ℝ) (G : E →ₗ[ℝ] E)
    (tokens : Fin 3 → V) (ref : V) {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : E) (d : I → E) (activity : I → ℝ) (ha : ∀ i, activity i ≠ 0)
    (hd : ∀ i j, i ≠ j → det3 (contrast U G tokens ref x) (contrast U G tokens ref (d i))
      (contrast U G tokens ref (d j)) ≠ 0) (i j : I) (δ η : ℝ) :
    (∀ k : Fin 3, let p := terminalProb U G D eps (x + (δ * activity i) • d i)
                  let q := terminalProb U G D eps (x + (η * activity j) • d j)
                  p (tokens k) / p ref = q (tokens k) / q ref) ↔
      (δ = 0 ∧ η = 0) ∨ (i = j ∧ δ = η) := by
  constructor
  · intro hp
    have ho : logOdds U G tokens ref D eps (x + (δ * activity i) • d i) =
        logOdds U G tokens ref D eps (x + (η * activity j) • d j) :=
      funext fun k => congrArg Real.log (hp k)
    let C := contrast U G tokens ref
    have hid : i ≠ j → δ = 0 ∧ η = 0 := by
      intro hij
      constructor
      · by_contra hδ
        apply hij
        apply (zero_minor_iff_edited U G tokens ref hD heps x d activity ha hd i j hδ).mp
        rw [ho, edited_log_odds, numerator, det_repeat, mul_zero]
      · by_contra hη
        apply hij.symm
        apply (zero_minor_iff_edited U G tokens ref hD heps x d activity ha hd j i hη).mp
        rw [← ho, edited_log_odds, numerator, det_repeat, mul_zero]
    by_cases hij : i = j
    · subst j
      obtain ⟨k, hk⟩ := exists_ne i
      have recover (t : ℝ) := recover_gain_from_log_odds U G tokens ref hD heps x (d i) (d k)
        (activity i) t (ha i) (hd i k hk.symm)
      exact Or.inr ⟨rfl, (recover δ).symm.trans ((congrArg
        (fun o => det3 (C x) o (C (d k)) / (activity i * det3 o (C (d i)) (C (d k)))) ho).trans (recover η))⟩
    · exact Or.inl (hid hij)
  · rintro (⟨rfl,rfl⟩ | ⟨rfl,rfl⟩) k <;> simp

end AtlasWhitebox.SwiGLU.SingleNeuronOdds
