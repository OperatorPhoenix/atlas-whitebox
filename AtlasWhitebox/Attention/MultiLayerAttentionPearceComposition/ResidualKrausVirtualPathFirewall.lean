import AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition.GaugeBoundsFirewall
import AtlasWhitebox.Crystallization.MibTrack2Laws

/-!
# Residual Kraus Channel & `O(L)`-Certified `4^L` Coherent Virtual-Path Pearce Firewall

Machine-checked, `0 sorry` bridge uniting `MibTrack2Laws` (`krausPullback`, `krausPushforward`,
`krausPullbackChain`, `krausPushforwardChain`, `kraus_lhop_duality`) with
`MultiLayerAttentionPearceComposition` (`pathPearce`, `pathOV`, `stackOut`, `stackPearceReadout`).

## Core Mathematical Results

1. **Exponential-to-Linear Identity (`O(L)` Kraus Chain = `2^L` Diagonal Virtual-Path Sum):**
   Defining the 2-branch residual Kraus channel `resKraus W : Bool → Matrix d d ℝ`
   (`false ↦ 1`, `true ↦ Wᵀ`) and the depth-`L` layer list
   `resKrausChain OV := List.ofFn (fun ℓ : Fin L => resKraus (OV ℓ))`, `krausPullbackChain`
   evaluates right-to-left from top layer `L - 1` down to layer `0` in `O(L)` matrix
   multiplications and equals the **exact sum of all `2^L` diagonal virtual-path Pearce
   operators**:
   `krausPullbackChain (resKrausChain OV) H = ∑ S : Finset (Fin L), pathPearce OV S S H`
   (`resKraus_pullbackChain_eq_sum_diag_pathPearce`).
   Dually, `krausPushforwardChain` evaluates left-to-right from layer `0` up to `L - 1` and equals
   `∑ S : Finset (Fin L), (pathOV OV S)ᵀ * Sig * pathOV OV S`
   (`resKraus_pushforwardChain_eq_sum_pathOV_conj`), linked by `kraus_lhop_duality`.

2. **Single-Scalar `O(L)` Certificate for All `4^L` Coherent Cross-Path Pairs (`↔`):**
   For any PSD factor `H = Bᵀ * B` and symmetric idempotent subspace projector `P` (`P.IsSymm`,
   `P * P = P`), the single scalar `O(L)` Kraus trace satisfies:
   `(P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace`
   `= (krausPushforwardChain (resKrausChain OV) P * (Bᵀ * B)).trace`
   `= ∑ S : Finset (Fin L), frobNormSq (B * (pathOV OV S)ᵀ * P)`
   (`resKraus_trace_eq_sum_frobSq`, `resKraus_pushforward_trace_eq_sum_frobSq`).
   This scalar vanishes **if and only if** `∀ S, B * (pathOV OV S)ᵀ * P = 0`
   (`resKraus_trace_zero_iff_all_paths_annihilated`), **if and only if** ALL `4^L` diagonal and
   off-diagonal cross-path terms vanish: `∀ S₁ S₂, P * pathPearce OV S₁ S₂ (Bᵀ * B) * P = 0`
   (`resKraus_trace_zero_iff_all_four_pow_cross_paths_zero`), and **if and only if** pure
   perturbation readouts vanish across all attention stacks `A` (when `Nonempty N`,
   `resKraus_trace_zero_iff_all_perturbation_readout_zero`). Whenever certified (`trace = 0`),
   every perturbation `X₀ ↦ X₀ + Z * P` induces **exact zero readout drift**
   `stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i = stackPearceReadout A OV (Bᵀ * B) X₀ i`
   for EVERY attention pattern sequence `A`, EVERY input `X₀`, EVERY `Z`, and EVERY query `i`
   (`resKraus_trace_zero_implies_stackPearceReadout_invariant`).

3. **Quantitative `ε`-Leakage `2^L * ε` Bounds (Cauchy–Schwarz) & Exact Tightness:**
   Under `(P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε`, Cauchy–Schwarz over
   the `2^L` virtual paths bounds:
   - the raw `4^L` coherent Frobenius sum `∑ S₁, ∑ S₂, frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) ≤ 2^L * ε`
     (`resKraus_eps_leakage_four_pow_frob_sum_bound`),
   - any `|w S| ≤ 1` weighted `4^L` coherent Frobenius sum by `2^L * ε`
     (`resKraus_eps_leakage_weighted_four_pow_frob_bound`),
   - the coherent `4^L` operator-sum trace `(∑ S₁, ∑ S₂, P * pathPearce OV S₁ S₂ (Bᵀ * B) * P).trace ≤ 2^L * ε`
     (`resKraus_eps_leakage_coherent_trace_bound`),
   - the row-stochastic pure perturbation readout `stackPearceReadout A OV (Bᵀ * B) (Z * P) i ≤ 2^L * R² * ε`
     (`resKraus_eps_leakage_row_stochastic_perturbation_readout_bound`), and
   - the full readout drift `|stackPearceReadout ... (X₀ + Z * P) i - stackPearceReadout ... X₀ i|`
     (`resKraus_eps_leakage_readout_drift_bound`).

4. **Non-Vacuity, Exact `2^L * ε` Saturation & Order-Sensitivity Witnesses:**
   - Arbitrary-depth `L` tightness family (`tightProj2`, `tightOV L`, `tightB c`) saturating
     `= 2^L * ε` identically across all three `ε`-leakage bounds (`tight_kraus_trace_eq`,
     `tight_four_pow_frob_sum_eq`, `tight_coherent_trace_eq`, `tight_perturbation_readout_eq`).
   - Nontrivial exact-firewall witness (`firewallB2`, `firewallOV2 L`) with invertible `OV` and
     nonzero `B, P` certifying exact zero trace and exact readout invariance.
   - Explicit non-commuting `L = 2` order-sensitivity witness (`noncommOV_pullbackChain_ne_reversed`)
     proving layer ordering in `resKrausChain` is mathematically load-bearing (`5 ≠ 2`).

## Prior-Art Positioning & Honest Scope

- **Prior Art:** Kraus completely-positive operators (Kraus 1983), Elhage et al. (2021) virtual-head
  OV path expansion, and Pearce et al. (ICLR 2025, `arXiv:2410.08417`) bilinear Pearce matrices.
- **Honest Scope:** The `O(L)` Kraus certificate governs the OV/value-to-Pearce bilinear channel for
  any fixed or externally supplied attention pattern sequence `A` (including arbitrary row-stochastic
  `A`). If an input perturbation `X₀ ↦ X₀ + Z * P` also alters upstream QK attention logits so that
  `A(X₀ + Z * P) ≠ A(X₀)`, invariance of the full end-to-end attention stack additionally requires
  QK key/query firewalling (e.g., `MibTrack2Laws.rope_invariant_key_zero_leakage_iff`).

Extent: pure `NO DATA` / `law` (arbitrary depth `L : ℕ`, arbitrary finite index types `N, r, d`,
arbitrary matrices `A, OV, B, P, X₀, Z, H, Sig`; zero stored weights or empirical fixtures).
-/

namespace AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open AtlasWhitebox.Crystallization.MibAlgebra
open AtlasWhitebox.Crystallization.MibTrack2Laws

/-! ## 1. Residual 2-Branch Kraus Channel & Exponential-to-Linear Identity -/

section ResidualKrausChannel

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- 2-branch residual Kraus operator for a single attention layer with OV matrix `W`:
`false ↦ 1` (skip branch), `true ↦ Wᵀ` (active OV branch). -/
def resKraus (W : Matrix d d ℝ) : Bool → Matrix d d ℝ
  | false => 1
  | true => Wᵀ

/-- Depth-`L` residual Kraus layer list `[resKraus (OV 0), ..., resKraus (OV (L - 1))]`.
Because `krausPullbackChain` evaluates right-to-left (`M :: rest ↦ Φ_M (Φ_rest E)`), this list
pulls a downstream operator `H` backward from top layer `L - 1` down to layer `0` in `O(L)`
matrix multiplications, while `krausPushforwardChain` pushes an input covariance/projector `Sig`
forward from layer `0` up to layer `L - 1`. -/
def resKrausChain {L : ℕ} (OV : Fin L → Matrix d d ℝ) : List (Bool → Matrix d d ℝ) :=
  List.ofFn (fun ℓ : Fin L => resKraus (OV ℓ))

/-- Single-layer Heisenberg pullback of the 2-branch residual Kraus channel:
`Φ_{resKraus W}(H) = H + W * H * Wᵀ`. -/
theorem krausPullback_resKraus (W H : Matrix d d ℝ) :
    krausPullback (resKraus W) H = H + W * H * Wᵀ := by
  unfold krausPullback resKraus
  rw [Fintype.sum_bool, add_comm]
  simp only [Matrix.transpose_one, Matrix.one_mul, Matrix.mul_one, Matrix.transpose_transpose]

/-- Single-layer Schrödinger pushforward of the 2-branch residual Kraus channel:
`Φ†_{resKraus W}(Sig) = Sig + Wᵀ * Sig * W`. -/
theorem krausPushforward_resKraus (W Sig : Matrix d d ℝ) :
    krausPushforward (resKraus W) Sig = Sig + Wᵀ * Sig * W := by
  unfold krausPushforward resKraus
  rw [Fintype.sum_bool, add_comm]
  simp only [Matrix.transpose_one, Matrix.one_mul, Matrix.mul_one, Matrix.transpose_transpose]

private lemma krausPullbackChain_append {ι n : Type*} [Fintype ι] [Fintype n] :
    ∀ (Ms₁ Ms₂ : List (ι → Matrix n n ℝ)) (E : Matrix n n ℝ),
      krausPullbackChain (Ms₁ ++ Ms₂) E = krausPullbackChain Ms₁ (krausPullbackChain Ms₂ E)
  | [], _, _ => rfl
  | M :: rest, Ms₂, E => by
    simp only [List.cons_append, krausPullbackChain]
    rw [krausPullbackChain_append rest Ms₂ E]

private lemma krausPushforwardChain_append {ι n : Type*} [Fintype ι] [Fintype n] :
    ∀ (Ms₁ Ms₂ : List (ι → Matrix n n ℝ)) (Sig : Matrix n n ℝ),
      krausPushforwardChain (Ms₁ ++ Ms₂) Sig =
        krausPushforwardChain Ms₂ (krausPushforwardChain Ms₁ Sig)
  | [], _, _ => rfl
  | M :: rest, Ms₂, Sig => by
    simp only [List.cons_append, krausPushforwardChain]
    rw [krausPushforwardChain_append rest Ms₂ (krausPushforward M Sig)]

omit [Fintype d] in
private lemma resKrausChain_succ {L : ℕ} (OV : Fin (L + 1) → Matrix d d ℝ) :
    resKrausChain OV =
      resKrausChain (fun i : Fin L => OV i.castSucc) ++ [resKraus (OV (Fin.last L))] := by
  refine List.ext_getElem ?_ ?_
  · simp [resKrausChain]
  · intro i hi₁ hi₂
    have hi : i < L + 1 := by simpa [resKrausChain] using hi₁
    have hlhs : (resKrausChain OV)[i]'hi₁ = resKraus (OV ⟨i, hi⟩) := by
      unfold resKrausChain
      exact List.getElem_ofFn hi₁
    rw [hlhs]
    by_cases hlt : i < L
    · have hlen : i < (resKrausChain (fun k : Fin L => OV k.castSucc)).length := by
        simpa [resKrausChain] using hlt
      rw [List.getElem_append_left hlen]
      unfold resKrausChain
      rw [List.getElem_ofFn hlen]
      rfl
    · have heq : i = L := by omega
      subst i
      have hlen : (resKrausChain (fun k : Fin L => OV k.castSucc)).length ≤ L := by
        simp [resKrausChain]
      rw [List.getElem_append_right hlen]
      simp [resKrausChain, Fin.last]

/-- **MAIN THEOREM 1 — Exponential-to-Linear Pullback Identity (`O(L)` Kraus = `2^L` Diagonal Pearce):**
For EVERY depth `L : ℕ`, EVERY sequence of (generally non-commuting) OV matrices `OV ℓ`, and
EVERY downstream matrix `H`, the `O(L)` Heisenberg Kraus pullback chain equals the exact sum of
all `2^L` diagonal virtual-path Pearce operators `pathPearce OV S S H`. -/
theorem resKraus_pullbackChain_eq_sum_diag_pathPearce :
    ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ) (H : Matrix d d ℝ),
      krausPullbackChain (resKrausChain OV) H = ∑ S : Finset (Fin L), pathPearce OV S S H
  | 0, OV, H => by
    have huniv : (Finset.univ : Finset (Finset (Fin 0))) = {∅} := by
      ext S
      simp [Finset.eq_empty_of_isEmpty]
    rw [huniv, Finset.sum_singleton, pathPearce_empty_empty]
    simp [resKrausChain, krausPullbackChain]
  | L + 1, OV, H => by
    let OV' : Fin L → Matrix d d ℝ := fun i => OV i.castSucc
    rw [resKrausChain_succ, krausPullbackChain_append]
    simp only [krausPullbackChain, krausPullback_resKraus]
    rw [resKraus_pullbackChain_eq_sum_diag_pathPearce OV'
      (H + OV (Fin.last L) * H * (OV (Fin.last L))ᵀ)]
    rw [sum_finset_fin_succ]
    have hsplit :
        (∑ S' : Finset (Fin L),
            pathPearce OV' S' S' (H + OV (Fin.last L) * H * (OV (Fin.last L))ᵀ)) =
          (∑ S' : Finset (Fin L), pathPearce OV' S' S' H) +
            ∑ S' : Finset (Fin L),
              pathPearce OV' S' S' (OV (Fin.last L) * H * (OV (Fin.last L))ᵀ) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun S' _ => ?_
      rw [pathPearce_eq_mul, pathPearce_eq_mul, pathPearce_eq_mul,
        Matrix.mul_add, Matrix.add_mul]
    rw [hsplit]
    congr 1
    · refine Finset.sum_congr rfl fun S' _ => ?_
      rw [pathPearce_eq_mul, pathPearce_eq_mul]
      simp only [pathOV, last_notMem_liftInit, ↓reduceIte, restrictInit_liftInit, OV']
    · refine Finset.sum_congr rfl fun S' _ => ?_
      rw [pathPearce_eq_mul, pathPearce_eq_mul]
      simp only [pathOV, last_mem_liftInitWithLast, ↓reduceIte, restrictInit_liftInitWithLast, OV',
        Matrix.transpose_mul, Matrix.mul_assoc]

/-- **Dual Exponential-to-Linear Pushforward Identity (`O(L)` Schrödinger Kraus = `2^L` Path Sum):**
The `O(L)` forward Schrödinger Kraus pushforward chain equals the exact sum of all `2^L`
forward-conjugated virtual-path operators `∑ S, (pathOV OV S)ᵀ * Sig * pathOV OV S`. -/
theorem resKraus_pushforwardChain_eq_sum_pathOV_conj :
    ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ) (Sig : Matrix d d ℝ),
      krausPushforwardChain (resKrausChain OV) Sig =
        ∑ S : Finset (Fin L), (pathOV OV S)ᵀ * Sig * pathOV OV S
  | 0, OV, Sig => by
    have huniv : (Finset.univ : Finset (Finset (Fin 0))) = {∅} := by
      ext S
      simp [Finset.eq_empty_of_isEmpty]
    rw [huniv, Finset.sum_singleton, pathOV_empty]
    simp [resKrausChain, krausPushforwardChain]
  | L + 1, OV, Sig => by
    let OV' : Fin L → Matrix d d ℝ := fun i => OV i.castSucc
    rw [resKrausChain_succ, krausPushforwardChain_append]
    simp only [krausPushforwardChain, krausPushforward_resKraus]
    rw [resKraus_pushforwardChain_eq_sum_pathOV_conj OV' Sig]
    rw [sum_finset_fin_succ]
    congr 1
    · refine Finset.sum_congr rfl fun S' _ => ?_
      simp only [pathOV, last_notMem_liftInit, ↓reduceIte, restrictInit_liftInit, OV']
    · rw [Matrix.mul_sum, Matrix.sum_mul]
      refine Finset.sum_congr rfl fun S' _ => ?_
      simp only [pathOV, last_mem_liftInitWithLast, ↓reduceIte, restrictInit_liftInitWithLast, OV',
        Matrix.transpose_mul, Matrix.mul_assoc]

end ResidualKrausChannel

/-! ## 2. Single-Scalar `O(L)` Certificate for All `4^L` Coherent Pairs (`↔`) & Zero Readout Drift -/

section FourPowFirewallCertificate

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- Exact Gram factorization of every virtual-path Pearce operator when `H = Bᵀ * B`:
`pathPearce OV S₁ S₂ (Bᵀ * B) = (B * (pathOV OV S₁)ᵀ)ᵀ * (B * (pathOV OV S₂)ᵀ)`. -/
theorem pathPearce_gram_factor {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (S₁ S₂ : Finset (Fin L)) :
    pathPearce OV S₁ S₂ (Bᵀ * B) = (B * (pathOV OV S₁)ᵀ)ᵀ * (B * (pathOV OV S₂)ᵀ) := by
  rw [pathPearce_eq_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

/-- Projected Gram factorization for symmetric `P`:
`P * pathPearce OV S₁ S₂ (Bᵀ * B) * P = (B * (pathOV OV S₁)ᵀ * P)ᵀ * (B * (pathOV OV S₂)ᵀ * P)`. -/
theorem proj_pathPearce_gram_factor {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ) (hPsym : P.IsSymm)
    (S₁ S₂ : Finset (Fin L)) :
    P * pathPearce OV S₁ S₂ (Bᵀ * B) * P =
      (B * (pathOV OV S₁)ᵀ * P)ᵀ * (B * (pathOV OV S₂)ᵀ * P) := by
  rw [pathPearce_gram_factor, Matrix.transpose_mul (B * (pathOV OV S₁)ᵀ) P, hPsym.eq]
  simp only [Matrix.mul_assoc]

/-- **Single-Scalar `O(L)` Trace–Frobenius Identity (Heisenberg Pullback View):**
For `H = Bᵀ * B` and symmetric idempotent projector `P` (`Pᵀ = P`, `P * P = P`),
`tr(P * krausPullbackChain (resKrausChain OV) (Bᵀ * B))` equals the exact sum of all `2^L`
squared Frobenius leakages `∑ S, ‖B * (pathOV OV S)ᵀ * P‖_F²`. -/
theorem resKraus_trace_eq_sum_frobSq {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace =
      ∑ S : Finset (Fin L), frobNormSq (B * (pathOV OV S)ᵀ * P) := by
  rw [resKraus_pullbackChain_eq_sum_diag_pathPearce, Matrix.mul_sum, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [Matrix.trace_mul_comm, pathPearce_gram_factor]
  exact circuit_key_trace_eq_frobSq (B * (pathOV OV S)ᵀ) P hPsym hPidem

/-- **Single-Scalar `O(L)` Trace–Frobenius Identity (Schrödinger Pushforward View via `kraus_lhop_duality`):**
By `L`-hop Schrödinger–Heisenberg duality, pushing `P` forward from layer `0` to `L - 1` produces
the exact same scalar sum `∑ S, ‖B * (pathOV OV S)ᵀ * P‖_F²`. -/
theorem resKraus_pushforward_trace_eq_sum_frobSq {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (krausPushforwardChain (resKrausChain OV) P * (Bᵀ * B)).trace =
      ∑ S : Finset (Fin L), frobNormSq (B * (pathOV OV S)ᵀ * P) := by
  rw [← kraus_lhop_duality (resKrausChain OV) P (Bᵀ * B)]
  exact resKraus_trace_eq_sum_frobSq OV B P hPsym hPidem

/-- Nonnegativity of the `O(L)` residual Kraus firewall trace for any `H = Bᵀ * B` and orthogonal
projector `P`. -/
theorem resKraus_trace_nonneg {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    0 ≤ (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace := by
  rw [resKraus_trace_eq_sum_frobSq OV B P hPsym hPidem]
  exact Finset.sum_nonneg fun S _ => frobNormSq_nonneg _

private lemma frobNormSq_eq_zero_iff {r c : Type*} [Fintype r] [Fintype c] (M : Matrix r c ℝ) :
    frobNormSq M = 0 ↔ M = 0 := by
  unfold frobNormSq
  constructor
  · intro hsum
    have hrow : ∀ a ∈ (Finset.univ : Finset r), ∑ b : c, (M a b) ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
        Finset.sum_nonneg fun b _ => sq_nonneg _).mp hsum
    ext a b
    have hab := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg _).mp
      (hrow a (Finset.mem_univ a)) b (Finset.mem_univ b)
    exact sq_eq_zero_iff.mp hab
  · intro h0
    simp [h0]

/-- **MAIN THEOREM 2a — Single-Scalar `O(L)` Certificate ↔ All `2^L` Virtual Paths Annihilated:**
`tr(P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)) = 0` holds **if and only if**
`B * (pathOV OV S)ᵀ * P = 0` for every active-layer subset `S : Finset (Fin L)`. -/
theorem resKraus_trace_zero_iff_all_paths_annihilated {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0 ↔
      ∀ S : Finset (Fin L), B * (pathOV OV S)ᵀ * P = 0 := by
  rw [resKraus_trace_eq_sum_frobSq OV B P hPsym hPidem]
  rw [Finset.sum_eq_zero_iff_of_nonneg fun S _ => frobNormSq_nonneg _]
  constructor
  · intro h S
    exact (frobNormSq_eq_zero_iff _).mp (h S (Finset.mem_univ S))
  · intro h S _
    exact (frobNormSq_eq_zero_iff _).mpr (h S)

/-- **MAIN THEOREM 2b — Single-Scalar `O(L)` Certificate ↔ All `4^L` Coherent Cross-Path Terms Zero:**
The single `O(L)` scalar trace vanishes **if and only if** EVERY diagonal and off-diagonal
cross-path projected Pearce operator `P * pathPearce OV S₁ S₂ (Bᵀ * B) * P` vanishes across all
`4^L` pairs `(S₁, S₂)`. -/
theorem resKraus_trace_zero_iff_all_four_pow_cross_paths_zero {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0 ↔
      ∀ S₁ S₂ : Finset (Fin L), P * pathPearce OV S₁ S₂ (Bᵀ * B) * P = 0 := by
  rw [resKraus_trace_zero_iff_all_paths_annihilated OV B P hPsym hPidem]
  constructor
  · intro hall S₁ S₂
    rw [proj_pathPearce_gram_factor OV B P hPsym S₁ S₂, hall S₁, hall S₂]
    simp
  · intro hcross S
    have hdiag : (B * (pathOV OV S)ᵀ * P)ᵀ * (B * (pathOV OV S)ᵀ * P) = 0 := by
      rw [← proj_pathPearce_gram_factor OV B P hPsym S S]
      exact hcross S S
    have htr : ((B * (pathOV OV S)ᵀ * P)ᵀ * (B * (pathOV OV S)ᵀ * P)).trace = 0 := by
      rw [hdiag, Matrix.trace_zero]
    have hfrob : frobNormSq (B * (pathOV OV S)ᵀ * P) = 0 := by
      have htr' : ((B * (pathOV OV S)ᵀ * P)ᵀ * (B * (pathOV OV S)ᵀ * P)).trace =
          frobNormSq (B * (pathOV OV S)ᵀ * P) := by
        simp only [frobNormSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun j _ => by ring
      linarith
    exact (frobNormSq_eq_zero_iff _).mp hfrob

/-- Under `trace = 0`, ALL `4^L` right-projected cross-path operators `pathPearce OV S₁ S₂ (Bᵀ * B) * P`
vanish identically (eliminating every `X₀`-to-`Z * P` cross term as well as quadratic terms). -/
theorem resKraus_trace_zero_implies_right_cross_paths_zero {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hcert : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0)
    (S₁ S₂ : Finset (Fin L)) :
    pathPearce OV S₁ S₂ (Bᵀ * B) * P = 0 := by
  have hall := (resKraus_trace_zero_iff_all_paths_annihilated OV B P hPsym hPidem).mp hcert
  rw [pathPearce_gram_factor, Matrix.mul_assoc, hall S₂, Matrix.mul_zero]

/-- Under `trace = 0`, ALL `4^L` left-projected cross-path operators `P * pathPearce OV S₁ S₂ (Bᵀ * B)`
vanish identically. -/
theorem resKraus_trace_zero_implies_left_cross_paths_zero {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hcert : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0)
    (S₁ S₂ : Finset (Fin L)) :
    P * pathPearce OV S₁ S₂ (Bᵀ * B) = 0 := by
  have hall := (resKraus_trace_zero_iff_all_paths_annihilated OV B P hPsym hPidem).mp hcert
  rw [pathPearce_gram_factor, ← Matrix.mul_assoc, ← hPsym.eq, ← Matrix.transpose_mul, hall S₁]
  simp

omit [DecidableEq d] in
/-- Exact linearity of `stackOut A OV` in the input token representation matrix `X₀`. -/
theorem stackOut_add_linear {N : Type*} [Fintype N] [DecidableEq N] :
    ∀ {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ Y : Matrix N d ℝ),
      stackOut A OV (X₀ + Y) = stackOut A OV X₀ + stackOut A OV Y
  | 0, _, _, _, _ => rfl
  | L + 1, A, OV, X₀, Y => by
    change stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) (X₀ + Y) +
        A (Fin.last L) *
          stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) (X₀ + Y) *
          OV (Fin.last L) =
      (stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀ +
        A (Fin.last L) *
          stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀ *
          OV (Fin.last L)) +
      (stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) Y +
        A (Fin.last L) *
          stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) Y *
          OV (Fin.last L))
    rw [stackOut_add_linear (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀ Y,
      Matrix.mul_add, Matrix.add_mul]
    abel

omit [DecidableEq d] in
private lemma mat_mul_row_symm_eq_mulVec {N : Type*} [Fintype N]
    (Z : Matrix N d ℝ) (P : Matrix d d ℝ) (hPsym : P.IsSymm) (j : N) :
    (Z * P) j = P.mulVec (Z j) := by
  funext c
  simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hpk : P k c = P c k := by
    have h := congrFun (congrFun hPsym.eq c) k
    simpa [Matrix.transpose_apply] using h
  rw [hpk, mul_comm]

omit [DecidableEq d] in
private lemma mulVec_finset_sum_rect {ι r : Type*} [Fintype r]
    (M : Matrix r d ℝ) (s : Finset ι) (f : ι → d → ℝ) :
    M.mulVec (∑ k ∈ s, f k) = ∑ k ∈ s, M.mulVec (f k) := by
  funext a
  simp only [Matrix.mulVec, dotProduct, Finset.sum_apply, Finset.mul_sum]
  exact Finset.sum_comm

private lemma factor_stackOut_proj_row {N r : Type*} [Fintype N] [DecidableEq N] [Fintype r]
    {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (B : Matrix r d ℝ) (P : Matrix d d ℝ) (hPsym : P.IsSymm)
    (Z : Matrix N d ℝ) (i : N) :
    B.mulVec (stackOut A OV (Z * P) i) =
      ∑ S : Finset (Fin L), ∑ j : N,
        pathAttn A S i j • ((B * (pathOV OV S)ᵀ * P).mulVec (Z j)) := by
  rw [stackOut_row_eq_sum_pathOutput, mulVec_finset_sum_rect]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [pathOutput_row_eq_sum, mulVec_finset_sum_rect]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Matrix.mulVec_smul, mat_mul_row_symm_eq_mulVec Z P hPsym j,
    Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc]

omit [DecidableEq d] in
private lemma stackPearceReadout_gram_eq_norm_sq {N r : Type*} [Fintype N] [DecidableEq N]
    [Fintype r] {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (B : Matrix r d ℝ) (X : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV (Bᵀ * B) X i =
      ‖WithLp.toLp 2 (B.mulVec (stackOut A OV X i))‖ ^ 2 := by
  unfold stackPearceReadout
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose,
    EuclideanSpace.norm_sq_eq]
  simp only [dotProduct, Real.norm_eq_abs, sq_abs]
  refine Finset.sum_congr rfl fun a _ => (sq _).symm

/-- Under `trace = 0`, the downstream factor `B` annihilates the propagated perturbation
`stackOut A OV (Z * P) i` at EVERY query `i` and EVERY attention stack `A`. -/
theorem resKraus_trace_zero_implies_stackOut_proj_annihilated {N r : Type*}
    [Fintype N] [DecidableEq N] [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hcert : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0)
    (A : Fin L → Matrix N N ℝ) (Z : Matrix N d ℝ) (i : N) :
    B.mulVec (stackOut A OV (Z * P) i) = 0 := by
  have hall := (resKraus_trace_zero_iff_all_paths_annihilated OV B P hPsym hPidem).mp hcert
  rw [factor_stackOut_proj_row A OV B P hPsym Z i]
  exact Finset.sum_eq_zero fun S _ => Finset.sum_eq_zero fun j _ => by simp [hall S]

/-- **MAIN THEOREM 2c — Exact Zero Readout Drift Under `X₀ ↦ X₀ + Z * P` Across All Attention Patterns:**
Whenever the single `O(L)` Kraus scalar vanishes (`tr(P * krausPullbackChain ... (Bᵀ * B)) = 0`),
perturbing the input representation by ANY matrix `Z * P` in the subspace `P` produces **exact
zero readout drift** for EVERY attention pattern sequence `A`, EVERY input `X₀`, and EVERY query `i`:
`stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i = stackPearceReadout A OV (Bᵀ * B) X₀ i`. -/
theorem resKraus_trace_zero_implies_stackPearceReadout_invariant {N r : Type*}
    [Fintype N] [DecidableEq N] [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hcert : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0)
    (A : Fin L → Matrix N N ℝ) (X₀ Z : Matrix N d ℝ) (i : N) :
    stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i =
      stackPearceReadout A OV (Bᵀ * B) X₀ i := by
  rw [stackPearceReadout_gram_eq_norm_sq, stackPearceReadout_gram_eq_norm_sq,
    stackOut_add_linear]
  have hrow : (stackOut A OV X₀ + stackOut A OV (Z * P)) i =
      stackOut A OV X₀ i + stackOut A OV (Z * P) i := rfl
  rw [hrow, Matrix.mulVec_add,
    resKraus_trace_zero_implies_stackOut_proj_annihilated OV B P hPsym hPidem hcert A Z i,
    add_zero]

private def gateAttn {N : Type*} [DecidableEq N] {L : ℕ} (T : Finset (Fin L)) :
    Fin L → Matrix N N ℝ :=
  fun ℓ => if ℓ ∈ T then 1 else 0

private lemma pathAttn_gateAttn {N : Type*} [Fintype N] [DecidableEq N] :
    ∀ {L : ℕ} (T S : Finset (Fin L)),
      pathAttn (gateAttn (N := N) T) S = if S ⊆ T then 1 else 0
  | 0, T, S => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    simp [pathAttn]
  | L + 1, T, S => by
    have hcast :
        (fun i : Fin L => gateAttn (N := N) T i.castSucc) =
          gateAttn (N := N) (restrictInit T) := by
      funext i
      simp [gateAttn, restrictInit]
    unfold pathAttn
    rw [hcast, pathAttn_gateAttn (restrictInit T) (restrictInit S)]
    have hsub_iff : S ⊆ T ↔
        (Fin.last L ∈ S → Fin.last L ∈ T) ∧ restrictInit S ⊆ restrictInit T := by
      constructor
      · intro h
        refine ⟨fun hmem => h hmem, fun i hi => ?_⟩
        rw [mem_restrictInit_iff] at hi ⊢
        exact h hi
      · rintro ⟨hlast, hinit⟩ j hj
        refine Fin.lastCases ?_ (fun i => ?_) j hj
        · exact hlast
        · intro hi
          exact (mem_restrictInit_iff T i).mp (hinit ((mem_restrictInit_iff S i).mpr hi))
    by_cases hS : Fin.last L ∈ S
    · simp only [hS, ↓reduceIte, gateAttn]
      by_cases hT : Fin.last L ∈ T
      · simp only [hT, ↓reduceIte, Matrix.one_mul]
        have hiff : S ⊆ T ↔ restrictInit S ⊆ restrictInit T := by
          rw [hsub_iff]; simp [hT]
        by_cases hr : restrictInit S ⊆ restrictInit T
        · simp [hr, hiff.mpr hr]
        · simp [hr, show ¬ S ⊆ T from fun h => hr (hiff.mp h)]
      · simp only [hT, ↓reduceIte, Matrix.zero_mul]
        have hnot : ¬ S ⊆ T := fun h => hT (h hS)
        simp [hnot]
    · simp only [hS, ↓reduceIte]
      have hiff : S ⊆ T ↔ restrictInit S ⊆ restrictInit T := by
        rw [hsub_iff]; simp [hS]
      by_cases hr : restrictInit S ⊆ restrictInit T
      · simp [hr, hiff.mpr hr]
      · simp [hr, show ¬ S ⊆ T from fun h => hr (hiff.mp h)]

/-- **MAIN THEOREM 2d — Exact Full-Stack Readout Converse (`↔`):**
On any nonempty sequence length `N`, the single `O(L)` Kraus trace vanishes **if and only if**
every attention stack `A` produces zero pure-perturbation readout
`stackPearceReadout A OV (Bᵀ * B) (Z * P) i = 0` for all `Z` and `i`. -/
theorem resKraus_trace_zero_iff_all_perturbation_readout_zero {N r : Type*}
    [Fintype N] [DecidableEq N] [Nonempty N] [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) :
    (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace = 0 ↔
      ∀ (A : Fin L → Matrix N N ℝ) (Z : Matrix N d ℝ) (i : N),
        stackPearceReadout A OV (Bᵀ * B) (Z * P) i = 0 := by
  constructor
  · intro hcert A Z i
    rw [stackPearceReadout_gram_eq_norm_sq,
      resKraus_trace_zero_implies_stackOut_proj_annihilated OV B P hPsym hPidem hcert A Z i]
    simp
  · intro hall
    rw [resKraus_trace_zero_iff_all_paths_annihilated OV B P hPsym hPidem]
    obtain ⟨i₀⟩ := ‹Nonempty N›
    have hgate : ∀ (T : Finset (Fin L)) (v : d → ℝ),
        ∑ S ∈ T.powerset, (B * (pathOV OV S)ᵀ * P).mulVec v = 0 := by
      intro T v
      let Z : Matrix N d ℝ := fun _ c => v c
      have hro := hall (gateAttn T) Z i₀
      rw [stackPearceReadout_gram_eq_norm_sq, sq_eq_zero_iff, norm_eq_zero] at hro
      have hvec : B.mulVec (stackOut (gateAttn T) OV (Z * P) i₀) = 0 :=
        congrArg WithLp.ofLp hro
      rw [factor_stackOut_proj_row (gateAttn T) OV B P hPsym Z i₀] at hvec
      have hsum :
          (∑ S : Finset (Fin L), ∑ j : N,
              pathAttn (gateAttn T) S i₀ j • ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))) =
            ∑ S ∈ T.powerset, (B * (pathOV OV S)ᵀ * P).mulVec v := by
        have hterm : ∀ S : Finset (Fin L),
            (∑ j : N, pathAttn (gateAttn T) S i₀ j • ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))) =
              if S ⊆ T then (B * (pathOV OV S)ᵀ * P).mulVec v else 0 := by
          intro S
          rw [pathAttn_gateAttn T S]
          split_ifs with hsub
          · rw [Finset.sum_eq_single i₀]
            · simp [Z]
            · intro j _ hj; simp [Ne.symm hj]
            · intro h; exact (h (Finset.mem_univ i₀)).elim
          · simp
        simp_rw [hterm]
        rw [← Finset.sum_filter]
        refine Finset.sum_congr ?_ (fun _ _ => rfl)
        ext S
        simp [Finset.mem_powerset]
      rw [hsum] at hvec
      exact hvec
    have hind : ∀ (k : ℕ) (T : Finset (Fin L)), T.card = k →
        ∀ v : d → ℝ, (B * (pathOV OV T)ᵀ * P).mulVec v = 0 := by
      intro k
      induction k using Nat.strong_induction_on with
      | _ k ih =>
        intro T hcard v
        have hsum := hgate T v
        rw [← Finset.add_sum_erase T.powerset (fun S => (B * (pathOV OV S)ᵀ * P).mulVec v)
          (Finset.mem_powerset.mpr (Subset.refl T))] at hsum
        have hrest :
            ∑ S ∈ T.powerset.erase T, (B * (pathOV OV S)ᵀ * P).mulVec v = 0 := by
          refine Finset.sum_eq_zero fun S hS => ?_
          have hne : S ≠ T := (Finset.mem_erase.mp hS).1
          have hsub : S ⊆ T := Finset.mem_powerset.mp (Finset.mem_erase.mp hS).2
          have hlt : S.card < k := hcard ▸ Finset.card_lt_card (Finset.ssubset_iff_subset_ne.mpr ⟨hsub, hne⟩)
          exact ih S.card hlt S rfl v
        rw [hrest, add_zero] at hsum
        exact hsum
    intro S
    ext a j
    have hvec := hind S.card S rfl (Pi.single j (1 : ℝ))
    have ha := congrFun hvec a
    simpa [Matrix.mulVec, dotProduct, Pi.single_apply] using ha

end FourPowFirewallCertificate

/-! ## 3. Quantitative `ε`-Leakage `2^L * ε` Bounds (Cauchy–Schwarz) -/

section EpsilonLeakageBounds

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- Cauchy–Schwarz over all `2^L` virtual paths:
`(∑ S, ‖B * (pathOV OV S)ᵀ * P‖_F)² ≤ 2^L * ε` whenever `tr(P * krausPullbackChain ... (Bᵀ * B)) ≤ ε`. -/
theorem resKraus_eps_leakage_frob_sum_sq_bound {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ) (ε : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε) :
    (∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P)) ^ 2 ≤ (2 : ℝ) ^ L * ε := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Finset (Fin L)))
    (fun _ => (1 : ℝ)) (fun S => frobNorm (B * (pathOV OV S)ᵀ * P))
  have hlhs :
      (∑ S : Finset (Fin L), (1 : ℝ) * frobNorm (B * (pathOV OV S)ᵀ * P)) =
        ∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P) := by
    refine Finset.sum_congr rfl fun _ _ => one_mul _
  have hcard : (∑ _S : Finset (Fin L), (1 : ℝ) ^ 2) = (2 : ℝ) ^ L := by
    simp [Finset.sum_const]
  have hsq :
      (∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P) ^ 2) =
        (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace := by
    rw [resKraus_trace_eq_sum_frobSq OV B P hPsym hPidem]
    refine Finset.sum_congr rfl fun S _ => Real.sq_sqrt (frobNormSq_nonneg _)
  rw [hlhs, hcard, hsq] at hcs
  exact le_trans hcs (mul_le_mul_of_nonneg_left hε (by positivity))

/-- **MAIN THEOREM 3a — Quantitative `ε`-Leakage `2^L * ε` Coherent `4^L` Frobenius Sum Bound:**
Under `tr(P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)) ≤ ε`, the sum of Frobenius norms
across ALL `4^L` diagonal and off-diagonal projected cross-path operators is bounded by `2^L * ε`. -/
theorem resKraus_eps_leakage_four_pow_frob_sum_bound {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ) (ε : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε) :
    ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
      frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) ≤ (2 : ℝ) ^ L * ε := by
  have hterm : ∀ S₁ S₂ : Finset (Fin L),
      frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) ≤
        frobNorm (B * (pathOV OV S₁)ᵀ * P) * frobNorm (B * (pathOV OV S₂)ᵀ * P) := by
    intro S₁ S₂
    rw [proj_pathPearce_gram_factor OV B P hPsym S₁ S₂]
    calc frobNorm ((B * (pathOV OV S₁)ᵀ * P)ᵀ * (B * (pathOV OV S₂)ᵀ * P))
        ≤ frobNorm (B * (pathOV OV S₁)ᵀ * P)ᵀ * frobNorm (B * (pathOV OV S₂)ᵀ * P) :=
          frobNorm_mul_le _ _
      _ = frobNorm (B * (pathOV OV S₁)ᵀ * P) * frobNorm (B * (pathOV OV S₂)ᵀ * P) := by
          rw [frobNorm_transpose]
  calc ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P)
      ≤ ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
          frobNorm (B * (pathOV OV S₁)ᵀ * P) * frobNorm (B * (pathOV OV S₂)ᵀ * P) :=
        Finset.sum_le_sum fun S₁ _ => Finset.sum_le_sum fun S₂ _ => hterm S₁ S₂
    _ = (∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P)) ^ 2 := by
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun S₁ _ => (Finset.mul_sum _ _ _).symm
    _ ≤ (2 : ℝ) ^ L * ε :=
        resKraus_eps_leakage_frob_sum_sq_bound OV B P ε hPsym hPidem hε

/-- **Bounded-Weight Coherent `4^L` Frobenius Bound:**
For ANY path weights `w : Finset (Fin L) → ℝ` with `∀ S, |w S| ≤ 1`, the weighted `4^L`
coherent sum is bounded by `2^L * ε`. -/
theorem resKraus_eps_leakage_weighted_four_pow_frob_bound {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ)
    (w : Finset (Fin L) → ℝ) (ε : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P) (hw : ∀ S, |w S| ≤ 1)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε) :
    ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
      |w S₁ * w S₂| * frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) ≤ (2 : ℝ) ^ L * ε := by
  have hle :
      ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        |w S₁ * w S₂| * frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) ≤
      ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
        frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) := by
    refine Finset.sum_le_sum fun S₁ _ => Finset.sum_le_sum fun S₂ _ => ?_
    have hw12 : |w S₁ * w S₂| ≤ 1 := by
      rw [abs_mul]
      calc |w S₁| * |w S₂| ≤ 1 * 1 := mul_le_mul (hw S₁) (hw S₂) (abs_nonneg _) zero_le_one
        _ = 1 := one_mul 1
    calc |w S₁ * w S₂| * frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P)
        ≤ 1 * frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) :=
          mul_le_mul_of_nonneg_right hw12 (Real.sqrt_nonneg _)
      _ = frobNorm (P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) := one_mul _
  exact le_trans hle (resKraus_eps_leakage_four_pow_frob_sum_bound OV B P ε hPsym hPidem hε)

/-- **MAIN THEOREM 3b — Coherent `4^L` Operator-Sum Trace Bound (`≤ 2^L * ε`):**
The trace of the coherent sum of all `4^L` projected cross-path operators equals
`‖∑ S, B * (pathOV OV S)ᵀ * P‖_F²` and is bounded by `2^L * ε`. -/
theorem resKraus_eps_leakage_coherent_trace_bound {r : Type*} [Fintype r] {L : ℕ}
    (OV : Fin L → Matrix d d ℝ) (B : Matrix r d ℝ) (P : Matrix d d ℝ) (ε : ℝ)
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε) :
    (∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
      P * pathPearce OV S₁ S₂ (Bᵀ * B) * P).trace ≤ (2 : ℝ) ^ L * ε := by
  let Msum : Matrix r d ℝ := ∑ S : Finset (Fin L), B * (pathOV OV S)ᵀ * P
  have hsum_eq :
      (∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L), P * pathPearce OV S₁ S₂ (Bᵀ * B) * P) =
        Msumᵀ * Msum := by
    dsimp only [Msum]
    rw [Matrix.transpose_sum, Matrix.sum_mul]
    refine Finset.sum_congr rfl fun S₁ _ => ?_
    rw [Matrix.mul_sum]
    refine Finset.sum_congr rfl fun S₂ _ => proj_pathPearce_gram_factor OV B P hPsym S₁ S₂
  have htr_eq : (Msumᵀ * Msum).trace = frobNormSq Msum := by
    simp only [frobNormSq, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun j _ => by ring
  rw [hsum_eq, htr_eq]
  have hentry : ∀ a : r, ∀ j : d,
      (Msum a j) ^ 2 ≤ (2 : ℝ) ^ L * ∑ S : Finset (Fin L), ((B * (pathOV OV S)ᵀ * P) a j) ^ 2 := by
    intro a j
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Finset (Fin L)))
      (fun _ => (1 : ℝ)) (fun S => (B * (pathOV OV S)ᵀ * P) a j)
    have hlhs :
        (∑ S : Finset (Fin L), (1 : ℝ) * (B * (pathOV OV S)ᵀ * P) a j) = Msum a j := by
      simp only [Msum, one_mul, Matrix.sum_apply]
    have hcard : (∑ _S : Finset (Fin L), (1 : ℝ) ^ 2) = (2 : ℝ) ^ L := by
      simp [Finset.sum_const]
    rw [hlhs, hcard] at hcs
    exact hcs
  calc frobNormSq Msum
      = ∑ a : r, ∑ j : d, (Msum a j) ^ 2 := rfl
    _ ≤ ∑ a : r, ∑ j : d,
          (2 : ℝ) ^ L * ∑ S : Finset (Fin L), ((B * (pathOV OV S)ᵀ * P) a j) ^ 2 :=
        Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun j _ => hentry a j
    _ = (2 : ℝ) ^ L * ∑ S : Finset (Fin L), frobNormSq (B * (pathOV OV S)ᵀ * P) := by
        simp_rw [← Finset.mul_sum]
        congr 1
        calc ∑ a : r, ∑ j : d, ∑ S : Finset (Fin L), ((B * (pathOV OV S)ᵀ * P) a j) ^ 2
            = ∑ a : r, ∑ S : Finset (Fin L), ∑ j : d, ((B * (pathOV OV S)ᵀ * P) a j) ^ 2 :=
              Finset.sum_congr rfl fun a _ => Finset.sum_comm
          _ = ∑ S : Finset (Fin L), ∑ a : r, ∑ j : d, ((B * (pathOV OV S)ᵀ * P) a j) ^ 2 :=
              Finset.sum_comm
    _ = (2 : ℝ) ^ L * (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace := by
        rw [resKraus_trace_eq_sum_frobSq OV B P hPsym hPidem]
    _ ≤ (2 : ℝ) ^ L * ε := mul_le_mul_of_nonneg_left hε (by positivity)

private lemma mulVec_norm_le_frobNorm {r c : Type*} [Fintype r] [Fintype c]
    (M : Matrix r c ℝ) (u : c → ℝ) :
    ‖WithLp.toLp 2 (M.mulVec u)‖ ≤ frobNorm M * ‖WithLp.toLp 2 u‖ := by
  have hsq :
      ‖WithLp.toLp 2 (M.mulVec u)‖ ^ 2 ≤ frobNormSq M * ‖WithLp.toLp 2 u‖ ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
    simp only [Real.norm_eq_abs, sq_abs]
    unfold frobNormSq
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    simpa only [Matrix.mulVec, dotProduct] using
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun b => M a b) (fun b => u b)
  have hsqrt := Real.sqrt_le_sqrt hsq
  rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul (frobNormSq_nonneg M),
    Real.sqrt_sq (norm_nonneg _)] at hsqrt
  exact hsqrt

private lemma factor_stackOut_proj_norm_le {N r : Type*} [Fintype N] [DecidableEq N] [Fintype r]
    {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (B : Matrix r d ℝ) (P : Matrix d d ℝ) (Z : Matrix N d ℝ) (R : ℝ)
    (hA : ∀ ℓ : Fin L, IsRowStochastic (A ℓ)) (hPsym : P.IsSymm)
    (hZ : ∀ j : N, ‖WithLp.toLp 2 (Z j)‖ ≤ R) (i : N) :
    ‖WithLp.toLp 2 (B.mulVec (stackOut A OV (Z * P) i))‖ ≤
      R * ∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P) := by
  rw [factor_stackOut_proj_row A OV B P hPsym Z i]
  have hvec :
      WithLp.toLp 2 (∑ S : Finset (Fin L), ∑ j : N,
        pathAttn A S i j • ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))) =
      ∑ S : Finset (Fin L), ∑ j : N,
        pathAttn A S i j • WithLp.toLp 2 ((B * (pathOV OV S)ᵀ * P).mulVec (Z j)) := by
    ext a
    simp
  rw [hvec]
  calc ‖∑ S : Finset (Fin L), ∑ j : N,
          pathAttn A S i j • WithLp.toLp 2 ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))‖
      ≤ ∑ S : Finset (Fin L), ‖∑ j : N,
          pathAttn A S i j • WithLp.toLp 2 ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))‖ :=
        norm_sum_le _ _
    _ ≤ ∑ S : Finset (Fin L), ∑ j : N,
          ‖pathAttn A S i j • WithLp.toLp 2 ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))‖ :=
        Finset.sum_le_sum fun S _ => norm_sum_le _ _
    _ ≤ ∑ S : Finset (Fin L), R * frobNorm (B * (pathOV OV S)ᵀ * P) := by
        refine Finset.sum_le_sum fun S _ => ?_
        have hS := pathAttn_isRowStochastic hA S
        calc ∑ j : N, ‖pathAttn A S i j • WithLp.toLp 2 ((B * (pathOV OV S)ᵀ * P).mulVec (Z j))‖
            ≤ ∑ j : N, pathAttn A S i j * (R * frobNorm (B * (pathOV OV S)ᵀ * P)) := by
              refine Finset.sum_le_sum fun j _ => ?_
              rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hS.1 i j)]
              refine mul_le_mul_of_nonneg_left ?_ (hS.1 i j)
              have hmv := mulVec_norm_le_frobNorm (B * (pathOV OV S)ᵀ * P) (Z j)
              have hfn_nn : 0 ≤ frobNorm (B * (pathOV OV S)ᵀ * P) := Real.sqrt_nonneg _
              have hzm := mul_le_mul_of_nonneg_left (hZ j) hfn_nn
              linarith
          _ = (∑ j : N, pathAttn A S i j) * (R * frobNorm (B * (pathOV OV S)ᵀ * P)) :=
              (Finset.sum_mul _ _ _).symm
          _ = R * frobNorm (B * (pathOV OV S)ᵀ * P) := by rw [hS.2 i, one_mul]
    _ = R * ∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P) :=
        (Finset.mul_sum _ _ _).symm

/-- **MAIN THEOREM 3c — Row-Stochastic Pure Perturbation Readout `2^L R² ε` Bound:**
For ANY sequence of row-stochastic attention matrices `A ℓ`, ANY perturbation matrix `Z` with
row norms `‖Z j‖₂ ≤ R`, and `tr(P * krausPullbackChain ... (Bᵀ * B)) ≤ ε`, the pure perturbation
readout at every query `i` satisfies:
`stackPearceReadout A OV (Bᵀ * B) (Z * P) i ≤ 2^L * R² * ε`. -/
theorem resKraus_eps_leakage_row_stochastic_perturbation_readout_bound {N r : Type*}
    [Fintype N] [DecidableEq N] [Fintype r] {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (B : Matrix r d ℝ) (P : Matrix d d ℝ) (Z : Matrix N d ℝ) (ε R : ℝ)
    (hA : ∀ ℓ : Fin L, IsRowStochastic (A ℓ))
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hZ : ∀ j : N, ‖WithLp.toLp 2 (Z j)‖ ≤ R)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε)
    (i : N) :
    stackPearceReadout A OV (Bᵀ * B) (Z * P) i ≤ (2 : ℝ) ^ L * R ^ 2 * ε := by
  rw [stackPearceReadout_gram_eq_norm_sq]
  have hnorm := factor_stackOut_proj_norm_le A OV B P Z R hA hPsym hZ i
  have hsq :
      ‖WithLp.toLp 2 (B.mulVec (stackOut A OV (Z * P) i))‖ ^ 2 ≤
        (R * ∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P)) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hnorm 2
  have hcs := resKraus_eps_leakage_frob_sum_sq_bound OV B P ε hPsym hPidem hε
  calc ‖WithLp.toLp 2 (B.mulVec (stackOut A OV (Z * P) i))‖ ^ 2
      ≤ R ^ 2 * (∑ S : Finset (Fin L), frobNorm (B * (pathOV OV S)ᵀ * P)) ^ 2 := by
        simpa [mul_pow] using hsq
    _ ≤ R ^ 2 * ((2 : ℝ) ^ L * ε) := mul_le_mul_of_nonneg_left hcs (sq_nonneg R)
    _ = (2 : ℝ) ^ L * R ^ 2 * ε := by ring

/-- **Full Row-Stochastic Readout Drift Bound under `X₀ ↦ X₀ + Z * P`:**
Under the hypotheses of `resKraus_eps_leakage_row_stochastic_perturbation_readout_bound`,
`|stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i - stackPearceReadout A OV (Bᵀ * B) X₀ i|`
`≤ 2 * √(stackPearceReadout A OV (Bᵀ * B) X₀ i) * (R * √(2^L * ε)) + 2^L * R² * ε`. -/
theorem resKraus_eps_leakage_readout_drift_bound {N r : Type*}
    [Fintype N] [DecidableEq N] [Fintype r] {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ)
    (B : Matrix r d ℝ) (P : Matrix d d ℝ) (X₀ Z : Matrix N d ℝ) (ε R : ℝ)
    (hA : ∀ ℓ : Fin L, IsRowStochastic (A ℓ))
    (hPsym : P.IsSymm) (hPidem : P * P = P)
    (hR : 0 ≤ R) (hZ : ∀ j : N, ‖WithLp.toLp 2 (Z j)‖ ≤ R)
    (hε : (P * krausPullbackChain (resKrausChain OV) (Bᵀ * B)).trace ≤ ε)
    (i : N) :
    |stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i -
        stackPearceReadout A OV (Bᵀ * B) X₀ i| ≤
      2 * Real.sqrt (stackPearceReadout A OV (Bᵀ * B) X₀ i) *
        (R * Real.sqrt ((2 : ℝ) ^ L * ε)) + (2 : ℝ) ^ L * R ^ 2 * ε := by
  let y₀ : EuclideanSpace ℝ r := WithLp.toLp 2 (B.mulVec (stackOut A OV X₀ i))
  let δ : EuclideanSpace ℝ r := WithLp.toLp 2 (B.mulVec (stackOut A OV (Z * P) i))
  have hro0 : stackPearceReadout A OV (Bᵀ * B) X₀ i = ‖y₀‖ ^ 2 :=
    stackPearceReadout_gram_eq_norm_sq A OV B X₀ i
  have hro1 : stackPearceReadout A OV (Bᵀ * B) (X₀ + Z * P) i = ‖y₀ + δ‖ ^ 2 := by
    rw [stackPearceReadout_gram_eq_norm_sq, stackOut_add_linear]
    have hrow : (stackOut A OV X₀ + stackOut A OV (Z * P)) i =
        stackOut A OV X₀ i + stackOut A OV (Z * P) i := rfl
    rw [hrow, Matrix.mulVec_add]
    rfl
  have hδsq : ‖δ‖ ^ 2 ≤ (2 : ℝ) ^ L * R ^ 2 * ε := by
    rw [← stackPearceReadout_gram_eq_norm_sq A OV B (Z * P) i]
    exact resKraus_eps_leakage_row_stochastic_perturbation_readout_bound
      A OV B P Z ε R hA hPsym hPidem hZ hε i
  have hδ : ‖δ‖ ≤ R * Real.sqrt ((2 : ℝ) ^ L * ε) := by
    have hsqrt := Real.sqrt_le_sqrt hδsq
    rw [Real.sqrt_sq (norm_nonneg δ)] at hsqrt
    have hrhs : Real.sqrt ((2 : ℝ) ^ L * R ^ 2 * ε) = R * Real.sqrt ((2 : ℝ) ^ L * ε) := by
      have hre : (2 : ℝ) ^ L * R ^ 2 * ε = R ^ 2 * ((2 : ℝ) ^ L * ε) := by ring
      rw [hre, Real.sqrt_mul (sq_nonneg R), Real.sqrt_sq hR]
    linarith
  rw [hro1, hro0, Real.sqrt_sq (norm_nonneg y₀)]
  have hexp : ‖y₀ + δ‖ ^ 2 - ‖y₀‖ ^ 2 = 2 * inner ℝ y₀ δ + ‖δ‖ ^ 2 := by
    rw [norm_add_sq_real]
    ring
  rw [hexp]
  have htri : |2 * inner ℝ y₀ δ + ‖δ‖ ^ 2| ≤ 2 * |inner ℝ y₀ δ| + ‖δ‖ ^ 2 := by
    calc |2 * inner ℝ y₀ δ + ‖δ‖ ^ 2|
        ≤ |2 * inner ℝ y₀ δ| + |‖δ‖ ^ 2| := abs_add_le _ _
      _ = 2 * |inner ℝ y₀ δ| + ‖δ‖ ^ 2 := by
          rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2), abs_of_nonneg (sq_nonneg ‖δ‖)]
  have hcs := abs_real_inner_le_norm y₀ δ
  have hlin : 2 * |inner ℝ y₀ δ| ≤ 2 * ‖y₀‖ * (R * Real.sqrt ((2 : ℝ) ^ L * ε)) := by
    have h1 : |inner ℝ y₀ δ| ≤ ‖y₀‖ * (R * Real.sqrt ((2 : ℝ) ^ L * ε)) :=
      le_trans hcs (mul_le_mul_of_nonneg_left hδ (norm_nonneg y₀))
    linarith
  linarith

end EpsilonLeakageBounds

/-! ## 4. Arbitrary-Depth `2^L * ε` Tightness, Exact-Firewall & Order-Sensitivity Witnesses -/

section ConcreteWitnesses

/-- Nontrivial proper rank-1 orthogonal projector `diag(1, 0)` on `ℝ²`. -/
def tightProj2 : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.diagonal ![(1 : ℝ), 0]

/-- Identity OV stack at arbitrary depth `L` on `ℝ²` (constructive interference across all `2^L` paths). -/
def tightOV (L : ℕ) : Fin L → Matrix (Fin 2) (Fin 2) ℝ :=
  fun _ => (1 : Matrix (Fin 2) (Fin 2) ℝ)

/-- Scaled rank-1 readout factor `c • diag(1, 0)` on `ℝ²`. -/
def tightB (c : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  c • tightProj2

theorem tightProj2_isSymm : tightProj2.IsSymm := by
  change (Matrix.diagonal ![(1 : ℝ), 0])ᵀ = Matrix.diagonal ![(1 : ℝ), 0]
  rw [Matrix.diagonal_transpose]

theorem tightProj2_idem : tightProj2 * tightProj2 = tightProj2 := by
  unfold tightProj2
  rw [Matrix.diagonal_mul_diagonal]
  congr 1; ext i; fin_cases i <;> norm_num

theorem tightProj2_ne_zero : tightProj2 ≠ 0 := by
  intro h
  have h00 := congrFun (congrFun h 0) 0
  simp [tightProj2] at h00

theorem tightProj2_ne_one : tightProj2 ≠ 1 := by
  intro h
  have h11 := congrFun (congrFun h 1) 1
  simp [tightProj2] at h11

private lemma pathOV_tightOV :
    ∀ {L : ℕ} (S : Finset (Fin L)), pathOV (tightOV L) S = 1
  | 0, _ => rfl
  | L + 1, S => by
    unfold pathOV
    have hcast : (fun i : Fin L => tightOV (L + 1) i.castSucc) = tightOV L := rfl
    rw [hcast, pathOV_tightOV (restrictInit S)]
    simp [tightOV]

private lemma frobNormSq_smul_tightProj2 (c : ℝ) :
    frobNormSq (c • tightProj2) = c ^ 2 := by
  simp [frobNormSq, tightProj2, Fin.sum_univ_two]

/-- **Arbitrary-Depth Tightness Witness — Exact Kraus Trace (`ε = 2^L * c²`):** -/
theorem tight_kraus_trace_eq (L : ℕ) (c : ℝ) :
    (tightProj2 * krausPullbackChain (resKrausChain (tightOV L)) ((tightB c)ᵀ * tightB c)).trace =
      (2 : ℝ) ^ L * c ^ 2 := by
  rw [resKraus_trace_eq_sum_frobSq (tightOV L) (tightB c) tightProj2 tightProj2_isSymm tightProj2_idem]
  have hterm : ∀ S : Finset (Fin L),
      frobNormSq (tightB c * (pathOV (tightOV L) S)ᵀ * tightProj2) = c ^ 2 := by
    intro S
    rw [pathOV_tightOV S, Matrix.transpose_one, Matrix.mul_one]
    unfold tightB
    rw [Matrix.smul_mul, tightProj2_idem, frobNormSq_smul_tightProj2]
  simp_rw [hterm]
  simp [Finset.sum_const]

/-- **Arbitrary-Depth Tightness Witness — Exact `2^L * ε` Saturation of `4^L` Frobenius Sum:**
For every depth `L : ℕ` and every `c ≥ 0`, the `4^L` Frobenius sum equals `2^L * (2^L * c²) = 2^L * ε`
with ZERO slack. -/
theorem tight_four_pow_frob_sum_eq (L : ℕ) {c : ℝ} (hc : 0 ≤ c) :
    ∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
      frobNorm (tightProj2 * pathPearce (tightOV L) S₁ S₂ ((tightB c)ᵀ * tightB c) * tightProj2) =
      (2 : ℝ) ^ L * ((2 : ℝ) ^ L * c ^ 2) := by
  have hterm : ∀ S₁ S₂ : Finset (Fin L),
      frobNorm (tightProj2 * pathPearce (tightOV L) S₁ S₂ ((tightB c)ᵀ * tightB c) * tightProj2) =
        c ^ 2 := by
    intro S₁ S₂
    rw [proj_pathPearce_gram_factor (tightOV L) (tightB c) tightProj2 tightProj2_isSymm S₁ S₂,
      pathOV_tightOV S₁, pathOV_tightOV S₂, Matrix.transpose_one, Matrix.mul_one]
    unfold tightB
    rw [Matrix.smul_mul, tightProj2_idem, Matrix.transpose_smul, tightProj2_isSymm.eq,
      Matrix.smul_mul, Matrix.mul_smul, tightProj2_idem, smul_smul]
    unfold frobNorm
    rw [frobNormSq_smul_tightProj2 (c * c), Real.sqrt_sq (mul_nonneg hc hc), sq]
  simp_rw [hterm]
  simp only [Finset.sum_const, path_count_eq_two_pow, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]

/-- **Arbitrary-Depth Tightness Witness — Exact `2^L * ε` Saturation of Coherent `4^L` Trace:** -/
theorem tight_coherent_trace_eq (L : ℕ) (c : ℝ) :
    (∑ S₁ : Finset (Fin L), ∑ S₂ : Finset (Fin L),
      tightProj2 * pathPearce (tightOV L) S₁ S₂ ((tightB c)ᵀ * tightB c) * tightProj2).trace =
      (2 : ℝ) ^ L * ((2 : ℝ) ^ L * c ^ 2) := by
  rw [Matrix.trace_sum]
  have hinner : ∀ S₁ : Finset (Fin L),
      (∑ S₂ : Finset (Fin L),
        tightProj2 * pathPearce (tightOV L) S₁ S₂ ((tightB c)ᵀ * tightB c) * tightProj2).trace =
        (2 : ℝ) ^ L * c ^ 2 := by
    intro S₁
    rw [Matrix.trace_sum]
    have hterm : ∀ S₂ : Finset (Fin L),
        (tightProj2 * pathPearce (tightOV L) S₁ S₂ ((tightB c)ᵀ * tightB c) * tightProj2).trace =
          c ^ 2 := by
      intro S₂
      rw [proj_pathPearce_gram_factor (tightOV L) (tightB c) tightProj2 tightProj2_isSymm S₁ S₂,
        pathOV_tightOV S₁, pathOV_tightOV S₂, Matrix.transpose_one, Matrix.mul_one]
      unfold tightB
      rw [Matrix.smul_mul, tightProj2_idem, Matrix.transpose_smul, tightProj2_isSymm.eq,
        Matrix.smul_mul, Matrix.mul_smul, tightProj2_idem, smul_smul, Matrix.trace_smul,
        smul_eq_mul]
      have htr : tightProj2.trace = 1 := by simp [tightProj2, Matrix.trace_diagonal]
      rw [htr]
      ring
    simp_rw [hterm]
    simp only [Finset.sum_const, path_count_eq_two_pow, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]
  simp_rw [hinner]
  simp only [Finset.sum_const, path_count_eq_two_pow, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat]

private lemma pathAttn_const_one_fin1 :
    ∀ {L : ℕ} (S : Finset (Fin L)),
      pathAttn (fun _ : Fin L => (1 : Matrix (Fin 1) (Fin 1) ℝ)) S = 1
  | 0, _ => rfl
  | L + 1, S => by
    unfold pathAttn
    have ih := pathAttn_const_one_fin1 (restrictInit S)
    split_ifs <;> simp [ih]

/-- Unit perturbation row `e₀ᵀ` in `Matrix (Fin 1) (Fin 2) ℝ` for the exact tightness witness. -/
def tightUnitRow : Matrix (Fin 1) (Fin 2) ℝ :=
  fun _ j => if j = 0 then (1 : ℝ) else 0

/-- **Arbitrary-Depth Tightness Witness — Exact `2^L * ε` Saturation of Row-Stochastic Perturbation Readout:**
With row-stochastic `A ℓ = 1` and unit-norm perturbation row `e₀`, `stackPearceReadout` equals
`2^L * (2^L * c²) = 2^L * ε` identically at every depth `L : ℕ`. -/
theorem tight_perturbation_readout_eq (L : ℕ) (c : ℝ) :
    stackPearceReadout
      (fun _ : Fin L => (1 : Matrix (Fin 1) (Fin 1) ℝ))
      (tightOV L) ((tightB c)ᵀ * tightB c)
      (tightUnitRow * tightProj2) 0 =
      (2 : ℝ) ^ L * ((2 : ℝ) ^ L * c ^ 2) := by
  let A1 : Fin L → Matrix (Fin 1) (Fin 1) ℝ := fun _ => 1
  rw [stackPearceReadout_gram_eq_norm_sq, factor_stackOut_proj_row A1 (tightOV L) (tightB c)
    tightProj2 tightProj2_isSymm tightUnitRow 0]
  have hsum :
      (∑ S : Finset (Fin L), ∑ j : Fin 1,
        pathAttn A1 S 0 j •
          ((tightB c * (pathOV (tightOV L) S)ᵀ * tightProj2).mulVec (tightUnitRow j))) =
      fun a : Fin 2 => if a = 0 then (2 : ℝ) ^ L * c else 0 := by
    funext a
    simp only [Finset.sum_apply, Fin.sum_univ_one, A1, pathAttn_const_one_fin1, Matrix.one_apply_eq,
      one_smul, pathOV_tightOV, Matrix.transpose_one, Matrix.mul_one]
    have hterm :
        (tightB c * tightProj2).mulVec (tightUnitRow 0) a = if a = 0 then c else 0 := by
      unfold tightB
      rw [Matrix.smul_mul, tightProj2_idem]
      change ∑ x : Fin 2, (c • tightProj2) a x * (if x = 0 then (1 : ℝ) else 0) =
        if a = 0 then c else 0
      fin_cases a <;> simp [tightProj2]
    rw [Finset.sum_congr rfl (fun _ _ => hterm)]
    fin_cases a <;> simp [Finset.sum_const]
  rw [hsum, EuclideanSpace.norm_sq_eq]
  simp only [Fin.sum_univ_two, Real.norm_eq_abs, sq_abs, ↓reduceIte,
    show (1 : Fin 2) ≠ 0 by decide]
  ring

/-- Orthogonal readout factor `diag(0, 1)` on `ℝ²` for the nontrivial exact-firewall witness. -/
def firewallB2 : Matrix (Fin 2) (Fin 2) ℝ :=
  Matrix.diagonal ![(0 : ℝ), 1]

/-- Invertible diagonal OV stack `diag(1, 2)` at arbitrary depth `L` preserving `im(tightProj2)`. -/
def firewallOV2 (L : ℕ) : Fin L → Matrix (Fin 2) (Fin 2) ℝ :=
  fun _ => Matrix.diagonal ![(1 : ℝ), 2]

theorem firewallB2_ne_zero : firewallB2 ≠ 0 := by
  intro h
  have h11 := congrFun (congrFun h 1) 1
  simp [firewallB2] at h11

private lemma pathOV_firewallOV2_mul_tightProj2 :
    ∀ {L : ℕ} (S : Finset (Fin L)),
      firewallB2 * (pathOV (firewallOV2 L) S)ᵀ * tightProj2 = 0
  | 0, S => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    ext i j
    fin_cases i <;> fin_cases j <;> simp [pathOV, firewallB2, tightProj2, Matrix.mul_apply,
      Fin.sum_univ_two]
  | L + 1, S => by
    unfold pathOV
    have hcast : (fun i : Fin L => firewallOV2 (L + 1) i.castSucc) = firewallOV2 L := rfl
    rw [hcast]
    split_ifs
    · rw [Matrix.transpose_mul, ← Matrix.mul_assoc,
        show (firewallOV2 (L + 1) (Fin.last L))ᵀ = Matrix.diagonal ![(1 : ℝ), 2] by
          simp [firewallOV2, Matrix.diagonal_transpose]]
      have hcomm : firewallB2 * Matrix.diagonal ![(1 : ℝ), 2] = (2 : ℝ) • firewallB2 := by
        ext i j
        fin_cases i <;> fin_cases j <;> simp [firewallB2, Matrix.mul_apply, Fin.sum_univ_two]
      rw [Matrix.mul_assoc firewallB2 (Matrix.diagonal ![(1 : ℝ), 2]), ← Matrix.mul_assoc firewallB2,
        hcomm, Matrix.smul_mul, Matrix.smul_mul, pathOV_firewallOV2_mul_tightProj2 (restrictInit S),
        smul_zero]
    · exact pathOV_firewallOV2_mul_tightProj2 (restrictInit S)

/-- **Nontrivial Exact-Firewall Witness:**
With invertible `OV ℓ = diag(1, 2)`, nonzero `B = diag(0, 1)`, and proper projector `P = diag(1, 0)`,
the `O(L)` Kraus scalar vanishes identically at every depth `L : ℕ`. -/
theorem firewall_witness_trace_eq_zero (L : ℕ) :
    (tightProj2 * krausPullbackChain (resKrausChain (firewallOV2 L))
      (firewallB2ᵀ * firewallB2)).trace = 0 := by
  rw [resKraus_trace_zero_iff_all_paths_annihilated (firewallOV2 L) firewallB2 tightProj2
    tightProj2_isSymm tightProj2_idem]
  exact pathOV_firewallOV2_mul_tightProj2

/-- **Nontrivial Exact-Firewall Readout Invariance Witness:**
Under `firewallOV2 L` and `firewallB2`, every perturbation `X₀ ↦ X₀ + Z * tightProj2` leaves
`stackPearceReadout` identically unchanged across all attention stacks `A`, inputs `X₀`, and `Z`. -/
theorem firewall_witness_readout_invariant {N : Type*} [Fintype N] [DecidableEq N]
    (L : ℕ) (A : Fin L → Matrix N N ℝ) (X₀ Z : Matrix N (Fin 2) ℝ) (i : N) :
    stackPearceReadout A (firewallOV2 L) (firewallB2ᵀ * firewallB2) (X₀ + Z * tightProj2) i =
      stackPearceReadout A (firewallOV2 L) (firewallB2ᵀ * firewallB2) X₀ i :=
  resKraus_trace_zero_implies_stackPearceReadout_invariant (firewallOV2 L) firewallB2 tightProj2
    tightProj2_isSymm tightProj2_idem (firewall_witness_trace_eq_zero L) A X₀ Z i

/-- Explicit non-commuting 2-layer OV stack proving layer order in `resKrausChain` is load-bearing. -/
def noncommOV : Fin 2 → Matrix (Fin 2) (Fin 2) ℝ
  | 0 => ![![0, 1], ![0, 0]]
  | 1 => ![![1, 0], ![0, 2]]

/-- **Non-Commuting Order-Sensitivity Witness:**
On `noncommOV` with `H = diag(0, 1)`, `krausPullbackChain (resKrausChain noncommOV) H` has `(0, 0)`
entry `5` (matching `∑ S, pathPearce noncommOV S S H`), whereas reversing the layer list yields `2 ≠ 5`. -/
theorem noncommOV_pullbackChain_ne_reversed :
    krausPullbackChain (resKrausChain noncommOV) (Matrix.diagonal ![(0 : ℝ), 1]) ≠
      krausPullbackChain (resKrausChain noncommOV).reverse (Matrix.diagonal ![(0 : ℝ), 1]) := by
  intro heq
  have h00 := congrFun (congrFun heq 0) 0
  have hlist : resKrausChain noncommOV = [resKraus (noncommOV 0), resKraus (noncommOV 1)] := by
    simp [resKrausChain, List.ofFn_succ]
  rw [hlist] at h00
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.cons_append,
    krausPullbackChain, krausPullback_resKraus] at h00
  simp [noncommOV, Matrix.mul_apply, Matrix.add_apply, Fin.sum_univ_two] at h00
  norm_num at h00

end ConcreteWitnesses

end AtlasWhitebox.Attention.MultiLayerAttentionPearceComposition
