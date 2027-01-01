import Mathlib
import AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

/-!
# Real Fourier Characters on `ZMod p` & Exact `SwiGLUEvenBilinear` Realization

Defines modular Fourier phases `angle`, real characters `cosChar` / `sinChar`, their algebraic
identities (addition, negation, difference, divisibility), the rank-2 per-frequency bilinear and
`UnitSumGate` GLU circuit realizations (`freqBilinear_eq_rotVec`, `freqGLU_even_eq_rotVec`,
`freqSwiGLU_even_readout_eq_cosChar`), and the weighted logit `fourierLogit`.
-/

namespace AtlasWhitebox.Superposition.GroupFourierExactRead

set_option autoImplicit false

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

section CharactersAndBilinear

/-- Modular Fourier phase `2π k x / p` for frequency `k : ℕ` and residue `x : ZMod p`. -/
noncomputable def angle (p : ℕ) (k : ℕ) (x : ZMod p) : ℝ :=
  2 * Real.pi * (k : ℝ) * (x.val : ℝ) / (p : ℝ)

/-- Real cosine character `c_k(x) = cos(2π k x / p)` on `ZMod p`. -/
noncomputable def cosChar (p : ℕ) (k : ℕ) (x : ZMod p) : ℝ :=
  Real.cos (angle p k x)

/-- Real sine character `s_k(x) = sin(2π k x / p)` on `ZMod p`. -/
noncomputable def sinChar (p : ℕ) (k : ℕ) (x : ZMod p) : ℝ :=
  Real.sin (angle p k x)

theorem angle_zero (p k : ℕ) : angle p k 0 = 0 := by simp [angle]

theorem cosChar_zero (p k : ℕ) : cosChar p k 0 = 1 := by simp [cosChar, angle_zero]

theorem sinChar_zero (p k : ℕ) : sinChar p k 0 = 0 := by simp [sinChar, angle_zero]

theorem cosChar_zero_freq (p : ℕ) (x : ZMod p) : cosChar p 0 x = 1 := by simp [cosChar, angle]

theorem sinChar_zero_freq (p : ℕ) (x : ZMod p) : sinChar p 0 x = 0 := by simp [sinChar, angle]

theorem cosChar_sq_add_sinChar_sq (p k : ℕ) (x : ZMod p) :
    (cosChar p k x) ^ 2 + (sinChar p k x) ^ 2 = 1 :=
  Real.cos_sq_add_sin_sq (angle p k x)

/-- Symmetry between frequency index and argument value on `ZMod p`: `c_{x.val}(y) = c_{y.val}(x)`. -/
theorem cosChar_val_symm (p : ℕ) (x y : ZMod p) :
    cosChar p x.val y = cosChar p y.val x := by
  unfold cosChar angle; congr 1; ring

/-- Helper: adding residues in `ZMod p` shifts `angle` by an integer multiple of `2π`. -/
theorem angle_add_mod {p : ℕ} [NeZero p] (k : ℕ) (a b : ZMod p) :
    ∃ m : ℤ, angle p k a + angle p k b = angle p k (a + b) + (m : ℝ) * (2 * Real.pi) := by
  have hp : (p : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne p)
  have hcast : ((a + b).val : ℝ) + (p : ℝ) * (((a.val + b.val) / p : ℕ) : ℝ) =
      (a.val : ℝ) + (b.val : ℝ) := by
    exact_mod_cast (by rw [ZMod.val_add]; exact Nat.mod_add_div (a.val + b.val) p :
      (a + b).val + p * ((a.val + b.val) / p) = a.val + b.val)
  refine ⟨(k * ((a.val + b.val) / p) : ℕ), ?_⟩
  unfold angle
  rw [Int.cast_natCast, Nat.cast_mul]
  have h1 : 2 * Real.pi * (k : ℝ) * ((a.val : ℝ) + (b.val : ℝ)) / (p : ℝ) =
      2 * Real.pi * (k : ℝ) * ((a + b).val : ℝ) / (p : ℝ) +
        (k : ℝ) * (((a.val + b.val) / p : ℕ) : ℝ) * (2 * Real.pi) := by
    rw [← hcast]; field_simp [hp]
  linarith [show 2 * Real.pi * (k : ℝ) * (a.val : ℝ) / (p : ℝ) +
      2 * Real.pi * (k : ℝ) * (b.val : ℝ) / (p : ℝ) =
      2 * Real.pi * (k : ℝ) * ((a.val : ℝ) + (b.val : ℝ)) / (p : ℝ) by ring]

private theorem angle_neg_mod {p : ℕ} [NeZero p] (k : ℕ) (x : ZMod p) :
    ∃ m : ℤ, angle p k (-x) = -angle p k x + (m : ℝ) * (2 * Real.pi) := by
  rcases angle_add_mod k x (-x) with ⟨m, hm⟩
  rw [add_neg_cancel, angle_zero, zero_add] at hm
  exact ⟨m, by linarith⟩

private theorem angle_of_dvd {p : ℕ} [NeZero p] {k : ℕ} (hk : p ∣ k) (x : ZMod p) :
    ∃ m : ℤ, angle p k x = 0 + (m : ℝ) * (2 * Real.pi) := by
  rcases hk with ⟨m, rfl⟩
  have hp : (p : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne p)
  refine ⟨(m * x.val : ℕ), ?_⟩
  unfold angle; push_cast; field_simp [hp]; ring

/-- Cosine addition law on `ZMod p`: `c_k(a + b) = c_k(a) c_k(b) - s_k(a) s_k(b)`. -/
theorem cosChar_add {p : ℕ} [NeZero p] (k : ℕ) (a b : ZMod p) :
    cosChar p k (a + b) = cosChar p k a * cosChar p k b - sinChar p k a * sinChar p k b := by
  rcases angle_add_mod k a b with ⟨m, hm⟩
  unfold cosChar sinChar
  rw [← Real.cos_add, hm, Real.cos_add_int_mul_two_pi]

/-- Sine addition law on `ZMod p`: `s_k(a + b) = s_k(a) c_k(b) + c_k(a) s_k(b)`. -/
theorem sinChar_add {p : ℕ} [NeZero p] (k : ℕ) (a b : ZMod p) :
    sinChar p k (a + b) = sinChar p k a * cosChar p k b + cosChar p k a * sinChar p k b := by
  rcases angle_add_mod k a b with ⟨m, hm⟩
  unfold cosChar sinChar
  rw [← Real.sin_add, hm, Real.sin_add_int_mul_two_pi]

/-- Evenness of cosine character on `ZMod p`: `c_k(-x) = c_k(x)`. -/
theorem cosChar_neg {p : ℕ} [NeZero p] (k : ℕ) (x : ZMod p) :
    cosChar p k (-x) = cosChar p k x := by
  rcases angle_neg_mod k x with ⟨m, hm⟩
  unfold cosChar; rw [hm, Real.cos_add_int_mul_two_pi, Real.cos_neg]

/-- Oddness of sine character on `ZMod p`: `s_k(-x) = -s_k(x)`. -/
theorem sinChar_neg {p : ℕ} [NeZero p] (k : ℕ) (x : ZMod p) :
    sinChar p k (-x) = -sinChar p k x := by
  rcases angle_neg_mod k x with ⟨m, hm⟩
  unfold sinChar; rw [hm, Real.sin_add_int_mul_two_pi, Real.sin_neg]

/-- Cosine difference law on `ZMod p`: `c_k(a - b) = c_k(a) c_k(b) + s_k(a) s_k(b)`. -/
theorem cosChar_sub {p : ℕ} [NeZero p] (k : ℕ) (a b : ZMod p) :
    cosChar p k (a - b) = cosChar p k a * cosChar p k b + sinChar p k a * sinChar p k b := by
  rw [sub_eq_add_neg, cosChar_add, cosChar_neg, sinChar_neg]; ring

/-- **Exact Modular-Addition Trigonometric Sum-to-Product Identity (Nanda et al. ICLR 2023):**
`c_k(a + b - c) = (c_k(a) c_k(b) - s_k(a) s_k(b)) c_k(c) + (s_k(a) c_k(b) + c_k(a) s_k(b)) s_k(c)`. -/
theorem cosChar_add_sub {p : ℕ} [NeZero p] (k : ℕ) (a b c : ZMod p) :
    cosChar p k (a + b - c) =
      (cosChar p k a * cosChar p k b - sinChar p k a * sinChar p k b) * cosChar p k c +
        (sinChar p k a * cosChar p k b + cosChar p k a * sinChar p k b) * sinChar p k c := by
  rw [cosChar_sub, cosChar_add, sinChar_add]

/-- When `p ∣ k`, `cosChar p k x = 1` for every `x : ZMod p`. -/
theorem cosChar_of_dvd {p : ℕ} [NeZero p] {k : ℕ} (hk : p ∣ k) (x : ZMod p) :
    cosChar p k x = 1 := by
  rcases angle_of_dvd hk x with ⟨m, hm⟩
  unfold cosChar; rw [hm, Real.cos_add_int_mul_two_pi, Real.cos_zero]

/-- When `p ∣ k`, `sinChar p k x = 0` for every `x : ZMod p`. -/
theorem sinChar_of_dvd {p : ℕ} [NeZero p] {k : ℕ} (hk : p ∣ k) (x : ZMod p) :
    sinChar p k x = 0 := by
  rcases angle_of_dvd hk x with ⟨m, hm⟩
  unfold sinChar; rw [hm, Real.sin_add_int_mul_two_pi, Real.sin_zero]

/-! ### Exact Rank-2 Bilinear & `SwiGLUEvenBilinear` Realization per Frequency -/

/-- Standard basis vector in `EuclideanSpace ℝ (Fin n)`. -/
noncomputable def stdBasis {n : ℕ} (i : Fin n) : EuclideanSpace ℝ (Fin n) :=
  (EuclideanSpace.equiv (Fin n) ℝ).symm (Pi.single i (1 : ℝ))

theorem inner_stdBasis {n : ℕ} (i : Fin n) (x : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (stdBasis i) x = x.ofLp i := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp [stdBasis, dotProduct, Pi.single_apply]

/-- Four-coordinate per-frequency token embedding `(c_k(a), s_k(a), c_k(b), s_k(b)) ∈ ℝ⁴`. -/
noncomputable def freqEmbed (p k : ℕ) (a b : ZMod p) : EuclideanSpace ℝ (Fin 4) :=
  (EuclideanSpace.equiv (Fin 4) ℝ).symm
    ![cosChar p k a, sinChar p k a, cosChar p k b, sinChar p k b]

/-- Two-dimensional Fourier rotation feature vector `(c_k(x), s_k(x)) ∈ ℝ²`. -/
noncomputable def rotVec (p k : ℕ) (x : ZMod p) : EuclideanSpace ℝ (Fin 2) :=
  (EuclideanSpace.equiv (Fin 2) ℝ).symm ![cosChar p k x, sinChar p k x]

/-- Gate vectors `w_0, …, w_3 ∈ ℝ⁴` of the exact rank-2 per-frequency bilinear circuit. -/
noncomputable def freqW : Fin 4 → EuclideanSpace ℝ (Fin 4)
  | ⟨0, _⟩ => stdBasis 0
  | ⟨1, _⟩ => stdBasis 1
  | ⟨2, _⟩ => stdBasis 1
  | ⟨3, _⟩ => stdBasis 0

/-- Up-projection vectors `u_0, …, u_3 ∈ ℝ⁴` of the exact rank-2 per-frequency bilinear circuit. -/
noncomputable def freqU : Fin 4 → EuclideanSpace ℝ (Fin 4)
  | ⟨0, _⟩ => stdBasis 2
  | ⟨1, _⟩ => stdBasis 3
  | ⟨2, _⟩ => stdBasis 2
  | ⟨3, _⟩ => stdBasis 3

/-- Down-projection write vectors `d_0, …, d_3 ∈ ℝ²` of the exact rank-2 per-frequency bilinear circuit. -/
noncomputable def freqD : Fin 4 → EuclideanSpace ℝ (Fin 2)
  | ⟨0, _⟩ => stdBasis 0
  | ⟨1, _⟩ => -stdBasis 0
  | ⟨2, _⟩ => stdBasis 1
  | ⟨3, _⟩ => stdBasis 1

/-- **Exact Per-Frequency Rank-2 Bilinear Realization:**
The 4-neuron Pearce bilinear MLP (`SwiGLUEvenBilinear.bilinearMLP`) maps `(c_k(a), s_k(a), c_k(b), s_k(b))`
identically to the 2-D rotation vector `(c_k(a + b), s_k(a + b)) ∈ ℝ²`. -/
theorem freqBilinear_eq_rotVec {p : ℕ} [NeZero p] (k : ℕ) (a b : ZMod p) :
    bilinearMLP Finset.univ freqW freqU freqD (freqEmbed p k a b) = rotVec p k (a + b) := by
  ext r; fin_cases r <;>
    simp only [bilinearMLP, bilinearUnit, Fin.sum_univ_four, freqW, freqU, freqD, inner_stdBasis]
  · simp [freqEmbed, rotVec, stdBasis, cosChar_add]; ring
  · simp [freqEmbed, rotVec, stdBasis, sinChar_add]

/-- **Universal Unit-Sum GLU Exact Fourier Realization (`SwiGLUEvenBilinear` Bridge):**
For EVERY `UnitSumGate ψ` (SwiGLU, GeGLU, ReGLU), the antipodal even part `GLU(x) + GLU(-x)` of the
4-neuron per-frequency GLU block realizes `(c_k(a + b), s_k(a + b))` with ZERO approximation error. -/
theorem freqGLU_even_eq_rotVec {p : ℕ} [NeZero p] {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (k : ℕ) (a b : ZMod p) :
    gluMLP Finset.univ (gatedAct ψ) freqW freqU freqD (freqEmbed p k a b) +
      gluMLP Finset.univ (gatedAct ψ) freqW freqU freqD (-freqEmbed p k a b) =
    rotVec p k (a + b) := by
  rw [glu_even_eq_bilinear Finset.univ hψ freqW freqU freqD (freqEmbed p k a b)]
  exact freqBilinear_eq_rotVec k a b

/-- **SwiGLU Antipodal Readout Recovers Exact `cos(2π k (a + b - c) / p)`:**
Taking the Euclidean inner product of the antipodal SwiGLU sum with the class unembedding
`rotVec p k c = (c_k(c), s_k(c))` yields `cosChar p k (a + b - c)` identically. -/
theorem freqSwiGLU_even_readout_eq_cosChar {p : ℕ} [NeZero p] (k : ℕ) (a b c : ZMod p) :
    inner ℝ (rotVec p k c)
      ((∑ j : Fin 4, VerificationKernel.Mechanics.Recovered.EditGauge.swigluWrite
          (freqW j) (freqU j) (freqD j) (freqEmbed p k a b)) +
       (∑ j : Fin 4, VerificationKernel.Mechanics.Recovered.EditGauge.swigluWrite
          (freqW j) (freqU j) (freqD j) (-freqEmbed p k a b))) =
    cosChar p k (a + b - c) := by
  rw [swiglu_even_eq_bilinear Finset.univ freqW freqU freqD (freqEmbed p k a b),
    freqBilinear_eq_rotVec k a b, EuclideanSpace.inner_eq_star_dotProduct]
  simp [rotVec, dotProduct, Fin.sum_univ_two, cosChar_sub]

/-- Weighted Fourier modular-addition circuit logit:
`S(a, b, c) = ∑_{k ∈ F} w_k cos(2π k (a + b - c) / p)`. -/
noncomputable def fourierLogit (p : ℕ) (F : Finset ℕ) (w : ℕ → ℝ) (a b c : ZMod p) : ℝ :=
  ∑ k ∈ F, w k * cosChar p k (a + b - c)

/-- **Exact `2|F|`-Dimensional Factorization of Any Weighted Fourier Circuit:**
Every `K`-frequency modular-addition logit `S(a, b, c)` factors identically as a sum of `K` rank-2
inner products in `ℝ²` (`2K` total real features) between `(c_k(a + b), s_k(a + b))` and
`w_k • (c_k(c), s_k(c))`. -/
theorem fourierLogit_eq_sum_rotVec_inner {p : ℕ} [NeZero p] (F : Finset ℕ) (w : ℕ → ℝ)
    (a b c : ZMod p) :
    fourierLogit p F w a b c =
      ∑ k ∈ F, inner ℝ (w k • rotVec p k c) (rotVec p k (a + b)) := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [real_inner_smul_left, EuclideanSpace.inner_eq_star_dotProduct]
  simp [rotVec, dotProduct, Fin.sum_univ_two, cosChar_sub]

end CharactersAndBilinear

end AtlasWhitebox.Superposition.GroupFourierExactRead
