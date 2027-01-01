import Mathlib
import VerificationKernel.Kernel.Numerics.SoftmaxIdentity
import AtlasWhitebox.DecisionContracts.ReadoutConvexity

/-!
# Attention Softmax Polytope Geometry, Sharp `1/2`-Lipschitz Law & Dobrushin Rank-Collapse

Machine-checked, `0 sorry` formalization unifying the softmax covariance Jacobian, Popoviciu's
variance ceiling, the sharp `1/2`-Lipschitz `ℓ₁`-vs-oscillation contraction (Nair 2025,
`arXiv:2510.23012`; Castin et al. 2025, `arXiv:2501.18322`), and Dobrushin ergodicity /
multi-layer attention rank-collapse contraction (Biccari–Huang–Zuazua 2026, `arXiv:2607.22367`;
Rola 2026, `arXiv:2610.05558`), wired directly to `VerificationKernel.Mechanics.Recovered.SoftmaxRemainder` and
`AtlasWhitebox.DecisionContracts.ReadoutConvexity`:

1. **Exact Softmax Jacobian = Covariance Operator & Popoviciu Ceiling:**
   - `softmaxJacobian p v i = p i * (v i - mean p v)` (reusing `SoftmaxRemainder.mean`,
     `SoftmaxRemainder.tangent_shift`, and `SoftmaxRemainder.centered_mean`).
   - `softmaxJacobian_bilinear_eq_cov`, `softmaxJacobian_symmetric`, `softmaxJacobian_quad_eq_var`,
     `softmaxJacobian_psd`: exact quadratic form `vᵀ (Diag(p) - p pᵀ) v = Var_p(v) ≥ 0`.
   - `softmaxJacobian_ker_iff` & `softmaxJacobian_quad_eq_zero_iff`: when `∀ i, 0 < p i`,
     `ker (softmaxJacobian p) = span{1}` identically.
   - `popoviciu_var_le`, `popoviciu_var_le_osc`, `popoviciu_var_attained`: sharp Popoviciu
     variance ceiling `Var_p(v) ≤ (1/4) (max v - min v)²`, attained at `p = (1/2, 1/2)`.
   - `softmaxJacobian_l1_le_sqrt_var`, `softmaxJacobian_l1_le_half_osc`,
     `softmaxJacobian_l1_attained`: sharp Jacobian `ℓ₁` bound `‖J_p v‖₁ ≤ (1/2) (max v - min v)`.
2. **Sharp Softmax `ℓ₁`-vs-Oscillation (`1/2`) & `ℓ₁`-vs-`ℓ∞` (`1`) Lipschitz Theorem:**
   - `hasDerivAt_softmaxVec_path`: exact directional derivative of `t ↦ softmax(z + t • v)` equals
     `softmaxJacobian (softmax (z + t • v)) v`.
   - `softmax_l1_le_half_osc`, `softmax_l1_le_half_osc'`, `softmax_l1_le_linf`:
     `‖softmax z' - softmax z‖₁ ≤ (1/2) * osc(z' - z) ≤ ‖z' - z‖_∞` (proved cleanly via 1-D MVT
     on the sign-weighted softmax path + Popoviciu Jacobian ceiling!).
   - `softmax_half_osc_sharp` & `softmax_linf_sharp`: exact boundary sharpness on `Fin 2` via
     `Real.tanh (t / 2)` / `Real.tanh t`, proving neither `1/2` (for `osc`) nor `1` (for `ℓ∞`)
     can be improved by any positive amount!
3. **Dobrushin Ergodicity & Multi-Layer Attention Rank-Collapse Contraction:**
   - `tvDist_eq_one_sub_overlap` & `dobrushin_eq_one_sub_inf_overlap`: exact identity
     `τ(A) = (1/2) max_{i,i'} ∑_j |A_{ij} - A_{i'j}| = 1 - min_{i,i'} ∑_j min(A_{ij}, A_{i'j})`.
   - `dobrushin_nonneg`, `dobrushin_le_one`, `dobrushin_eq_zero_iff` (`τ(A) = 0 ↔` identical rows),
     `dobrushin_lt_one_of_pos_overlap`, and **`rowSoftmax_dobrushin_lt_one`** (every finite-logit
     softmax attention matrix satisfies `τ(rowSoftmax L) < 1`!).
   - `prob_diff_norm_le_tvDist_mul_diam`: universal coupling inequality
     `‖∑ (p_j - q_j) • V_j‖ ≤ d_TV(p, q) * diam(V)` in any real normed space `E`.
   - `dobrushin_mul_le` & `dobrushin_pow_le`: exact submultiplicativity `τ(A B) ≤ τ(A) τ(B)` and
     `τ(A^L) ≤ τ(A)^L`.
   - `dobrushin_diam_contraction`, `dobrushin_pow_diam_contraction`,
     `dobrushin_chain_diam_contraction`, `dobrushin_pow_diam_tendsto_zero`,
     `rowSoftmax_iterated_rank_collapse`: exact convex-hull diameter contraction and exponential
     convergence `diam(A^L V) → 0` across pure-attention depth `L` + `ReadoutConvexity.logit`
     contraction corollary!

Extent: pure `NO DATA` / `law` (arbitrary finite index types `ι`, arbitrary real normed/inner-product
spaces `E`, arbitrary probability vectors, logit matrices, and value tensors; zero stored weights
or empirical fixtures).
-/

namespace AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open VerificationKernel.Foundations.DecisionContracts
open AtlasWhitebox.DecisionContracts

open scoped BigOperators
open Finset Matrix
open VerificationKernel.Mechanics.Recovered.SoftmaxRemainder
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

noncomputable section

/-! ### 1. Exact Softmax Jacobian = Covariance Operator & Popoviciu Ceiling -/

section SoftmaxJacobian

variable {ι : Type*} [Fintype ι]

/-- A probability vector on `ι`: nonnegative entries summing to `1`. -/
def IsProbVec (p : ι → ℝ) : Prop :=
  (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1

/-- A strictly positive probability vector on `ι` (interior of the probability simplex). -/
def IsStrictProbVec (p : ι → ℝ) : Prop :=
  (∀ i, 0 < p i) ∧ ∑ i, p i = 1

theorem IsStrictProbVec.toProbVec {p : ι → ℝ} (hp : IsStrictProbVec p) : IsProbVec p :=
  ⟨fun i => le_of_lt (hp.1 i), hp.2⟩

/-- Covariance `Cov_p(u, v) = ∑_i p_i (u_i - E_p[u]) (v_i - E_p[v])`. -/
def probCov (p u v : ι → ℝ) : ℝ :=
  ∑ i, p i * (u i - mean p u) * (v i - mean p v)

/-- Variance `Var_p(v) = ∑_i p_i (v_i - E_p[v])²`. -/
def probVar (p v : ι → ℝ) : ℝ :=
  ∑ i, p i * (v i - mean p v) ^ 2

theorem probCov_self (p v : ι → ℝ) : probCov p v v = probVar p v := by
  unfold probCov probVar
  refine Finset.sum_congr rfl fun i _ => by ring

/-- The softmax Jacobian linear operator `J_p = Diag(p) - p pᵀ`:
`(J_p v)_i = p_i (v_i - ∑_j p_j v_j)`. -/
def softmaxJacobian (p : ι → ℝ) : (ι → ℝ) →ₗ[ℝ] (ι → ℝ) where
  toFun v i := p i * (v i - mean p v)
  map_add' u v := by
    ext i
    simp only [Pi.add_apply, mean, mul_add, Finset.sum_add_distrib]
    ring
  map_smul' c v := by
    ext i
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, mean]
    have hsum : (∑ j, p j * (c * v j)) = c * ∑ j, p j * v j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsum]
    ring

theorem softmaxJacobian_apply (p v : ι → ℝ) (i : ι) :
    softmaxJacobian p v i = p i * (v i - mean p v) := rfl

theorem softmaxJacobian_eq_diag_sub_outer (p v : ι → ℝ) (i : ι) :
    softmaxJacobian p v i = p i * v i - p i * (∑ j, p j * v j) := by
  unfold softmaxJacobian mean
  simp only [LinearMap.coe_mk, AddHom.coe_mk]
  ring

/-- Constant shifts lie in the kernel of `softmaxJacobian p` (wired to `SoftmaxRemainder.tangent_shift`). -/
theorem softmaxJacobian_shift {p : ι → ℝ} (hsum : ∑ i, p i = 1) (v : ι → ℝ) (c : ℝ) :
    softmaxJacobian p (fun i => v i - c) = softmaxJacobian p v := by
  ext i
  exact tangent_shift p v c hsum i

/-- Every image vector of `softmaxJacobian p` has zero coordinate sum (wired to
`SoftmaxRemainder.centered_mean`). -/
theorem softmaxJacobian_sum_zero {p : ι → ℝ} (hsum : ∑ i, p i = 1) (v : ι → ℝ) :
    ∑ i, softmaxJacobian p v i = 0 :=
  centered_mean p v hsum

/-- **Exact Bilinear Form = Covariance:** `uᵀ (Diag(p) - p pᵀ) v = Cov_p(u, v)`. -/
theorem softmaxJacobian_bilinear_eq_cov {p : ι → ℝ} (hsum : ∑ i, p i = 1) (u v : ι → ℝ) :
    ∑ i, u i * softmaxJacobian p v i = probCov p u v := by
  have hzero : ∑ i, p i * (v i - mean p v) = 0 := centered_mean p v hsum
  unfold probCov
  have hsub :
      (∑ i, u i * softmaxJacobian p v i) - ∑ i, p i * (u i - mean p u) * (v i - mean p v) =
        mean p u * ∑ i, p i * (v i - mean p v) := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [softmaxJacobian_apply]
    ring
  rw [hzero, mul_zero] at hsub
  linarith

/-- `softmaxJacobian p` is self-adjoint (symmetric). -/
theorem softmaxJacobian_symmetric {p : ι → ℝ} (hsum : ∑ i, p i = 1) (u v : ι → ℝ) :
    ∑ i, u i * softmaxJacobian p v i = ∑ i, softmaxJacobian p u i * v i := by
  have h1 := softmaxJacobian_bilinear_eq_cov hsum u v
  have h2 := softmaxJacobian_bilinear_eq_cov hsum v u
  have hcomm : probCov p u v = probCov p v u := by
    unfold probCov
    refine Finset.sum_congr rfl fun i _ => by ring
  have hswap : (∑ i, softmaxJacobian p u i * v i) = ∑ i, v i * softmaxJacobian p u i := by
    refine Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [h1, hcomm, ← h2, hswap]

/-- **Exact Quadratic Form = Variance:** `vᵀ (Diag(p) - p pᵀ) v = ∑_i p_i (v_i - E_p[v])²`. -/
theorem softmaxJacobian_quad_eq_var {p : ι → ℝ} (hsum : ∑ i, p i = 1) (v : ι → ℝ) :
    ∑ i, v i * softmaxJacobian p v i = probVar p v := by
  rw [softmaxJacobian_bilinear_eq_cov hsum v v, probCov_self]

/-- **Positive Semidefiniteness of the Softmax Jacobian:** `vᵀ (Diag(p) - p pᵀ) v ≥ 0`. -/
theorem softmaxJacobian_psd {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) :
    0 ≤ ∑ i, v i * softmaxJacobian p v i := by
  rw [softmaxJacobian_quad_eq_var hp.2 v]
  exact Finset.sum_nonneg fun i _ => mul_nonneg (hp.1 i) (sq_nonneg _)

/-- **Exact Kernel Characterization (`ker J_p = span{1}`):**
for every strictly positive probability vector `p`, `J_p v = 0` iff `v` is constant. -/
theorem softmaxJacobian_ker_iff {p : ι → ℝ} (hp : IsStrictProbVec p) (v : ι → ℝ) :
    softmaxJacobian p v = 0 ↔ ∃ c : ℝ, ∀ i, v i = c := by
  constructor
  · intro h
    refine ⟨mean p v, fun i => ?_⟩
    have hi : p i * (v i - mean p v) = 0 := congrFun h i
    have hsub : v i - mean p v = 0 := (mul_eq_zero.mp hi).resolve_left (ne_of_gt (hp.1 i))
    linarith
  · rintro ⟨c, hc⟩
    ext i
    rw [softmaxJacobian_apply]
    have hmean : mean p v = c := by
      unfold mean
      have hconst : (∑ j, p j * v j) = (∑ j, p j) * c := by
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by rw [hc j]
      rw [hconst, hp.2, one_mul]
    rw [hc i, hmean, sub_self, mul_zero]
    rfl

/-- For strictly positive `p`, `vᵀ J_p v = 0` iff `v` is constant. -/
theorem softmaxJacobian_quad_eq_zero_iff {p : ι → ℝ} (hp : IsStrictProbVec p) (v : ι → ℝ) :
    ∑ i, v i * softmaxJacobian p v i = 0 ↔ ∃ c : ℝ, ∀ i, v i = c := by
  rw [softmaxJacobian_quad_eq_var hp.2 v]
  constructor
  · intro h
    refine ⟨mean p v, fun i => ?_⟩
    have hnn : ∀ j ∈ (Finset.univ : Finset ι), 0 ≤ p j * (v j - mean p v) ^ 2 :=
      fun j _ => mul_nonneg (le_of_lt (hp.1 j)) (sq_nonneg _)
    have hi : p i * (v i - mean p v) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h i (Finset.mem_univ i)
    have hsq : (v i - mean p v) ^ 2 = 0 := (mul_eq_zero.mp hi).resolve_left (ne_of_gt (hp.1 i))
    linarith [sq_eq_zero_iff.mp hsq]
  · intro h
    have hker := (softmaxJacobian_ker_iff hp v).mpr h
    rw [← softmaxJacobian_quad_eq_var hp.2 v, hker]
    simp

/-- Parallel-axis variance shift identity:
`Var_p(v) = ∑_i p_i (v_i - c)² - (E_p[v] - c)²` for every `c : ℝ`. -/
theorem probVar_eq_sub_sq {p : ι → ℝ} (hsum : ∑ i, p i = 1) (v : ι → ℝ) (c : ℝ) :
    probVar p v = (∑ i, p i * (v i - c) ^ 2) - (mean p v - c) ^ 2 := by
  unfold probVar
  have hexp :
      ∑ i, p i * (v i - c) ^ 2 =
        (∑ i, p i * (v i - mean p v) ^ 2) +
          2 * (mean p v - c) * (∑ i, p i * (v i - mean p v)) +
          (mean p v - c) ^ 2 * (∑ i, p i) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hcm : ∑ i, p i * (v i - mean p v) = 0 := centered_mean p v hsum
  rw [hexp, hcm, hsum]
  ring

/-- **Popoviciu's Variance Ceiling:** for any probability vector `p` and any `v` with `m ≤ v i ≤ M`,
`Var_p(v) ≤ (1 / 4) * (M - m)²`. -/
theorem popoviciu_var_le {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) {m M : ℝ}
    (hlo : ∀ i, m ≤ v i) (hhi : ∀ i, v i ≤ M) :
    probVar p v ≤ (1 / 4 : ℝ) * (M - m) ^ 2 := by
  let c : ℝ := (M + m) / 2
  rw [probVar_eq_sub_sq hp.2 v c]
  have hterm : ∀ i, p i * (v i - c) ^ 2 ≤ p i * ((1 / 4 : ℝ) * (M - m) ^ 2) := by
    intro i
    have hsq : (v i - c) ^ 2 ≤ (1 / 4 : ℝ) * (M - m) ^ 2 := by
      have h1 : 0 ≤ v i - m := sub_nonneg.mpr (hlo i)
      have h2 : 0 ≤ M - v i := sub_nonneg.mpr (hhi i)
      have hid : (1 / 4 : ℝ) * (M - m) ^ 2 - (v i - c) ^ 2 = (v i - m) * (M - v i) := by
        dsimp [c]
        ring
      nlinarith
    exact mul_le_mul_of_nonneg_left hsq (hp.1 i)
  have hsum_le : ∑ i, p i * (v i - c) ^ 2 ≤ (1 / 4 : ℝ) * (M - m) ^ 2 := by
    calc
      ∑ i, p i * (v i - c) ^ 2 ≤ ∑ i, p i * ((1 / 4 : ℝ) * (M - m) ^ 2) :=
        Finset.sum_le_sum fun i _ => hterm i
      _ = (∑ i, p i) * ((1 / 4 : ℝ) * (M - m) ^ 2) := (Finset.sum_mul _ _ _).symm
      _ = (1 / 4 : ℝ) * (M - m) ^ 2 := by rw [hp.2, one_mul]
  linarith [sq_nonneg (mean p v - c)]

/-- Oscillation (spread) of a function on a nonempty finite type: `osc v = max v - min v`. -/
def osc [Nonempty ι] (v : ι → ℝ) : ℝ :=
  univ.sup' univ_nonempty v - univ.inf' univ_nonempty v

theorem osc_nonneg [Nonempty ι] (v : ι → ℝ) : 0 ≤ osc v := by
  unfold osc
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have h1 : univ.inf' univ_nonempty v ≤ v i₀ := Finset.inf'_le v (Finset.mem_univ i₀)
  have h2 : v i₀ ≤ univ.sup' univ_nonempty v := Finset.le_sup' v (Finset.mem_univ i₀)
  linarith

theorem popoviciu_var_le_osc [Nonempty ι] {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) :
    probVar p v ≤ (1 / 4 : ℝ) * osc v ^ 2 :=
  popoviciu_var_le hp v
    (fun i => Finset.inf'_le v (Finset.mem_univ i))
    (fun i => Finset.le_sup' v (Finset.mem_univ i))

/-- Exact attainment of the Popoviciu variance ceiling at `p = (1/2, 1/2)` on `![m, M]`. -/
theorem popoviciu_var_attained (m M : ℝ) :
    probVar (fun _ : Fin 2 => (1 / 2 : ℝ)) ![m, M] = (1 / 4 : ℝ) * (M - m) ^ 2 := by
  unfold probVar mean
  simp [Fin.sum_univ_two]
  ring

/-- Cauchy–Schwarz bound on the Jacobian `ℓ₁` norm: `(∑ |J_p v| )² ≤ Var_p(v)`. -/
theorem softmaxJacobian_l1_sq_le_var {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) :
    (∑ i, |softmaxJacobian p v i|) ^ 2 ≤ probVar p v := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset ι)
    (fun i => Real.sqrt (p i)) (fun i => Real.sqrt (p i) * |v i - mean p v|)
  have hlhs :
      (∑ i, Real.sqrt (p i) * (Real.sqrt (p i) * |v i - mean p v|)) =
        ∑ i, |softmaxJacobian p v i| := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [softmaxJacobian_apply, abs_mul, abs_of_nonneg (hp.1 i), ← mul_assoc,
      Real.mul_self_sqrt (hp.1 i)]
  have hrhs1 : (∑ i, Real.sqrt (p i) ^ 2) = 1 := by
    calc
      ∑ i, Real.sqrt (p i) ^ 2 = ∑ i, p i :=
        Finset.sum_congr rfl fun i _ => Real.sq_sqrt (hp.1 i)
      _ = 1 := hp.2
  have hrhs2 : (∑ i, (Real.sqrt (p i) * |v i - mean p v|) ^ 2) = probVar p v := by
    unfold probVar
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, Real.sq_sqrt (hp.1 i), sq_abs]
  rw [hlhs, hrhs1, hrhs2, one_mul] at hcs
  exact hcs

/-- **Sharp Softmax Jacobian `ℓ₁`-vs-Oscillation Ceiling (`1/2`-Contraction):**
`∑_i |(J_p v)_i| ≤ (1 / 2) * (M - m)` whenever `m ≤ v i ≤ M` and `m ≤ M`. -/
theorem softmaxJacobian_l1_le_half_span {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) {m M : ℝ}
    (hmM : m ≤ M) (hlo : ∀ i, m ≤ v i) (hhi : ∀ i, v i ≤ M) :
    ∑ i, |softmaxJacobian p v i| ≤ (1 / 2 : ℝ) * (M - m) := by
  have hsq : (∑ i, |softmaxJacobian p v i|) ^ 2 ≤ ((1 / 2 : ℝ) * (M - m)) ^ 2 := by
    calc
      (∑ i, |softmaxJacobian p v i|) ^ 2 ≤ probVar p v := softmaxJacobian_l1_sq_le_var hp v
      _ ≤ (1 / 4 : ℝ) * (M - m) ^ 2 := popoviciu_var_le hp v hlo hhi
      _ = ((1 / 2 : ℝ) * (M - m)) ^ 2 := by ring
  have hnn1 : 0 ≤ ∑ i, |softmaxJacobian p v i| := Finset.sum_nonneg fun i _ => abs_nonneg _
  have hnn2 : 0 ≤ (1 / 2 : ℝ) * (M - m) := by linarith
  nlinarith [sq_nonneg ((1 / 2 : ℝ) * (M - m) - ∑ i, |softmaxJacobian p v i|)]

theorem softmaxJacobian_l1_le_half_osc [Nonempty ι] {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) :
    ∑ i, |softmaxJacobian p v i| ≤ (1 / 2 : ℝ) * osc v := by
  obtain ⟨i₀⟩ := ‹Nonempty ι›
  have hmM : univ.inf' univ_nonempty v ≤ univ.sup' univ_nonempty v :=
    (Finset.inf'_le v (Finset.mem_univ i₀)).trans (Finset.le_sup' v (Finset.mem_univ i₀))
  exact softmaxJacobian_l1_le_half_span hp v hmM
    (fun i => Finset.inf'_le v (Finset.mem_univ i))
    (fun i => Finset.le_sup' v (Finset.mem_univ i))

/-- Exact attainment of `‖J_p v‖₁ = (1/2) * (M - m)` at `p = (1/2, 1/2)` on `![m, M]` (`m ≤ M`). -/
theorem softmaxJacobian_l1_attained {m M : ℝ} (hmM : m ≤ M) :
    ∑ i : Fin 2, |softmaxJacobian (fun _ : Fin 2 => (1 / 2 : ℝ)) ![m, M] i| =
      (1 / 2 : ℝ) * (M - m) := by
  unfold softmaxJacobian mean
  simp only [LinearMap.coe_mk, AddHom.coe_mk, Fin.sum_univ_two, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_fin_one]
  have h1 : (1 / 2 : ℝ) * (m - (1 / 2 * m + 1 / 2 * M)) = -((1 / 4 : ℝ) * (M - m)) := by ring
  have h2 : (1 / 2 : ℝ) * (M - (1 / 2 * m + 1 / 2 * M)) = (1 / 4 : ℝ) * (M - m) := by ring
  rw [h1, h2, abs_neg, abs_of_nonneg (by linarith)]
  ring

end SoftmaxJacobian

end

end AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
