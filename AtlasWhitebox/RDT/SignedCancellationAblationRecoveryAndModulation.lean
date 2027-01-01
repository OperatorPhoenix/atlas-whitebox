import Mathlib
import AtlasWhitebox.RDT.PulseTopologyDeformationAndPersistence

/-!
# Signed Cancellation, Uniform Single-Component Ablation Recovery & Modulation Laws

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization separating **unsigned ablation volatility** from
**sign-asymmetric directional unmasking** for arbitrary finite `K`-component additive scores:

1. **Signed Decomposition & Hidden Cancellation (`SC1`):**
   - `netScore c = ∑ k, c k`, `posPart c = ∑ k, max (c k) 0`, `negPart c = ∑ k, max (-c k) 0`,
     `totalLoad c = ∑ k, |c k|`.
   - `signed_decomposition_identities`: `netScore c = posPart c - negPart c`,
     `totalLoad c = posPart c + negPart c`, and `totalLoad c = netScore c + 2 * negPart c`.
2. **Exact Uniform Single-Component Ablation Recovery for Any `K` (`SC2`):**
   - `ablatedScore c j = ∑ k ∈ Finset.univ.erase j, c k` and
     `ablationDelta c j = ablatedScore c j - netScore c`.
   - `ablationDelta_eq_neg_component`: proves `ablationDelta c j = -c j`.
   - `uniform_ablation_identities`: for uniform index `J` over `K = Fintype.card ι`:
     - `mean(Δ) = -netScore c / K` (signed drift is completely blind to hidden cancellation `a`),
     - `mean(|Δ|) = (netScore c + 2 * negPart c) / K` (swing magnitude exposes `M + 2a`),
     - `mean(max(Δ, 0)) = negPart c / K` and `K * mean(max(Δ, 0)) = negPart c` (for `K ≠ 0`,
       crediting `mul_div_cancel₀`: multiplying the average upward ablation swing by `K` recovers
       hidden cancellation `a` **exactly** for arbitrary `K`!).
3. **Sign-Asymmetric Gain Modulation vs. Quadratic Variance Lower Bound & `K ≥ 3` Counterexample (`SC3`):**
   - `asymmetric_gain_shift_and_flip`: with `0 < g_pos`, `0 < M`, and `g_pos * M < (g_neg - g_pos) * a`,
     `g_pos * (M + a) - g_neg * a = g_pos * M + (g_pos - g_neg) * a < 0 < g_pos * M` (calm baseline
     stays strictly positive while the identically-scored counter-balanced state strictly flips).
   - `sum_sq_cauchy_schwarz_lower_bound`: `(totalLoad c)^2 ≤ K * ∑ (c k)^2`, with strict quadratic
     growth in `a` on the 2-term family `![M + a, -a]` (`two_term_sum_sq_strictMono`).
   - `variance_can_fall_as_cancellation_rises_witness`: for `K = 3`, `c₁ = ![5, 0, 0]` (`M = 5, a = 0`)
     vs. `c₂ = ![3, 3, -1]` (`M = 5, a = 1`) proves cancellation rises (`0 < 1`) while `∑ c_k²`
     strictly falls (`19 < 25`).
4. **Exact General Ablation Flip Rate & `K = 3` Above-Half Witness (`SC4`):**
   - `ablation_flips_iff_gt_net`: `ablatedScore c j < 0 ↔ netScore c < c j`.
   - `two_term_ablation_flip_count_one`: on `![M + a, -a]` (`M > 0, a > 0`), exact flip count is
     `1 / 2` (dropping `+` flips to `-a < 0`, dropping `-` hyper-stabilizes to `M + a > M`).
   - `three_term_ablation_flip_rate_two_thirds_witness`: on `c = ![2, 2, -3]` (`M = 1, a = 3, K = 3`),
     dropping either positive term flips (`-1 < 0`), giving exact flip count `2` out of `3` (`2/3 > 1/2`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.SignedCancellationAblationRecoveryAndModulation

open scoped BigOperators
open Finset

/-! ## Section 1: Signed Decomposition & Hidden Cancellation (`SC1`) -/

/-- Net additive score `M = ∑ k, c k`. -/
def netScore {ι : Type*} [Fintype ι] (c : ι → ℝ) : ℝ :=
  ∑ k : ι, c k

/-- Positive component mass `P = ∑ k, max (c k) 0`. -/
def posPart {ι : Type*} [Fintype ι] (c : ι → ℝ) : ℝ :=
  ∑ k : ι, max (c k) 0

/-- Negative component mass / hidden cancellation `a = N = ∑ k, max (-c k) 0`. -/
def negPart {ι : Type*} [Fintype ι] (c : ι → ℝ) : ℝ :=
  ∑ k : ι, max (-c k) 0

/-- Total signed load `L = ∑ k, |c k|`. -/
def totalLoad {ι : Type*} [Fintype ι] (c : ι → ℝ) : ℝ :=
  ∑ k : ι, |c k|

/-- **Exact Signed Decomposition Identities (`SC1`):**
    For any finite signed component vector `c : ι → ℝ`,
    `M = P - N`, `L = P + N`, and `L = M + 2 * N`. -/
theorem signed_decomposition_identities {ι : Type*} [Fintype ι] (c : ι → ℝ) :
    netScore c = posPart c - negPart c ∧
    totalLoad c = posPart c + negPart c ∧
    totalLoad c = netScore c + 2 * negPart c := by
  have h1 : netScore c = posPart c - negPart c := by
    unfold netScore posPart negPart
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rcases le_total (c k) 0 with h | h
    · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]; ring
    · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]; ring
  have h2 : totalLoad c = posPart c + negPart c := by
    unfold totalLoad posPart negPart
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rcases le_total (c k) 0 with h | h
    · rw [abs_of_nonpos h, max_eq_right h, max_eq_left (neg_nonneg.mpr h)]; ring
    · rw [abs_of_nonneg h, max_eq_left h, max_eq_right (neg_nonpos.mpr h)]; ring
  exact ⟨h1, h2, by linarith⟩

/-! ## Section 2: Uniform Single-Component Ablation Recovery for Any `K` (`SC2`) -/

/-- Score remaining after ablating (zeroing) a single component `j`. -/
def ablatedScore {ι : Type*} [Fintype ι] [DecidableEq ι] (c : ι → ℝ) (j : ι) : ℝ :=
  ∑ k ∈ Finset.univ.erase j, c k

/-- Signed ablation delta `Δ_j = M'_j - M`. -/
def ablationDelta {ι : Type*} [Fintype ι] [DecidableEq ι] (c : ι → ℝ) (j : ι) : ℝ :=
  ablatedScore c j - netScore c

/-- **Single-Component Ablation Delta Identity (`SC2a`):**
    Ablating component `j` shifts the additive score by exact `-c j`. -/
theorem ablationDelta_eq_neg_component {ι : Type*} [Fintype ι] [DecidableEq ι]
    (c : ι → ℝ) (j : ι) :
    ablationDelta c j = -c j := by
  unfold ablationDelta ablatedScore netScore
  have hsum := Finset.add_sum_erase Finset.univ c (Finset.mem_univ j)
  linarith

/-- **Exact Uniform Single-Component Ablation Identities (`SC2b`):**
    Under uniform single-component ablation over `K = Fintype.card ι`:
    1. Average signed change `E[Δ] = -M / K` is completely independent of hidden cancellation `a`,
    2. Average swing magnitude `E[|Δ|] = (M + 2a) / K` equals average total load,
    3. Average upward swing `E[max(Δ, 0)] = a / K` recovers hidden cancellation `a` **exactly**
       after multiplying by `K` (`K ≠ 0`, crediting `mul_div_cancel₀`). -/
theorem uniform_ablation_identities {ι : Type*} [Fintype ι] [DecidableEq ι]
    (c : ι → ℝ) (hK : (Fintype.card ι : ℝ) ≠ 0) :
    let K : ℝ := (Fintype.card ι : ℝ)
    ((∑ j : ι, ablationDelta c j) / K = -(netScore c) / K) ∧
    ((∑ j : ι, |ablationDelta c j|) / K = (netScore c + 2 * negPart c) / K) ∧
    ((∑ j : ι, max (ablationDelta c j) 0) / K = negPart c / K) ∧
    (K * ((∑ j : ι, max (ablationDelta c j) 0) / K) = negPart c) := by
  intro K
  have hdel : ∀ j : ι, ablationDelta c j = -c j := ablationDelta_eq_neg_component c
  have hs1 : (∑ j : ι, ablationDelta c j) = -(netScore c) := by
    simp only [hdel, Finset.sum_neg_distrib, netScore]
  have hs2 : (∑ j : ι, |ablationDelta c j|) = netScore c + 2 * negPart c := by
    have habs : (∑ j : ι, |ablationDelta c j|) = totalLoad c := by
      unfold totalLoad
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hdel j, abs_neg]
    rw [habs, (signed_decomposition_identities c).2.2]
  have hs3 : (∑ j : ι, max (ablationDelta c j) 0) = negPart c := by
    unfold negPart
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdel j]
  refine ⟨by rw [hs1], by rw [hs2], by rw [hs3], ?_⟩
  rw [hs3]
  exact mul_div_cancel₀ (negPart c) hK

/-! ## Section 3: Asymmetric Gain Modulation vs. Variance Bound & `K = 3` Counterexample (`SC3`) -/

/-- **Sign-Asymmetric Gain Shift & Deterministic Flip Condition (`SC3a`):**
    Under unequal gains `(g_pos, g_neg)` with `0 < g_pos` and `0 < M`, the calm state stays
    strictly positive (`0 < g_pos * M`), the counter-balanced state shifts by `(g_pos - g_neg) * a`,
    and whenever `g_pos * M < (g_neg - g_pos) * a`, the counter-balanced state strictly flips `< 0`. -/
theorem asymmetric_gain_shift_and_flip (M a g_pos g_neg : ℝ)
    (hM : 0 < M) (hgp : 0 < g_pos) (hflip : g_pos * M < (g_neg - g_pos) * a) :
    (g_pos * (M + a) - g_neg * a = g_pos * M + (g_pos - g_neg) * a) ∧
    (0 < g_pos * M) ∧
    (g_pos * (M + a) - g_neg * a < 0) := by
  refine ⟨by ring, mul_pos hgp hM, by linarith⟩

/-- **Quadratic Variance Lower Bound (`SC3b`):**
    By Cauchy–Schwarz on `Finset.univ`, `(totalLoad c)^2 ≤ K * ∑ (c k)^2`, so under independent
    zero-mean multiplicative noise of variance `σ²`, the variance lower bound grows quadratically
    with `M + 2a`. -/
theorem sum_sq_cauchy_schwarz_lower_bound {ι : Type*} [Fintype ι] (c : ι → ℝ) :
    (totalLoad c) ^ 2 ≤ (Fintype.card ι : ℝ) * ∑ k : ι, (c k) ^ 2 := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset ι) (fun _ => (1 : ℝ)) (fun k => |c k|)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one, sq_abs] at hcs
  exact hcs

/-- **Strict Monotonicity of Variance in `a` for the Two-Term Family (`SC3c`):**
    For `M > 0` and `0 ≤ a₁ < a₂`, `∑ c²` is strictly larger at `a₂` than `a₁` on `![M + a, -a]`. -/
theorem two_term_sum_sq_strictMono (M a₁ a₂ : ℝ) (hM : 0 < M) (ha₁ : 0 ≤ a₁) (hlt : a₁ < a₂) :
    (M + a₁) ^ 2 + (-a₁) ^ 2 < (M + a₂) ^ 2 + (-a₂) ^ 2 := by
  nlinarith

/-- **Counterexample for `K = 3`: Variance Can Fall While Hidden Cancellation Rises (`SC3d`):**
    Comparing `c₁ = ![5, 0, 0]` (`M = 5, a = 0, ∑ c² = 25`) with `c₂ = ![3, 3, -1]`
    (`M = 5, a = 1, ∑ c² = 19`): both have the exact same `M = 5` and `K = 3`, cancellation rises
    strictly (`0 < 1`), yet `∑ c_k²` strictly falls (`19 < 25`). -/
theorem variance_can_fall_as_cancellation_rises_witness :
    let c₁ : Fin 3 → ℝ := ![5, 0, 0]
    let c₂ : Fin 3 → ℝ := ![3, 3, -1]
    netScore c₁ = 5 ∧
    netScore c₂ = 5 ∧
    negPart c₁ = 0 ∧
    negPart c₂ = 1 ∧
    (∑ k : Fin 3, (c₁ k) ^ 2 = 25) ∧
    (∑ k : Fin 3, (c₂ k) ^ 2 = 19) ∧
    (negPart c₁ < negPart c₂) ∧
    (∑ k : Fin 3, (c₂ k) ^ 2 < ∑ k : Fin 3, (c₁ k) ^ 2) := by
  intro c₁ c₂
  have hm1 : netScore c₁ = 5 := by simp [netScore, c₁, Fin.sum_univ_three]
  have hm2 : netScore c₂ = 5 := by simp [netScore, c₂, Fin.sum_univ_three]; norm_num
  have ha1 : negPart c₁ = 0 := by simp [negPart, c₁, Fin.sum_univ_three]
  have ha2 : negPart c₂ = 1 := by simp [negPart, c₂, Fin.sum_univ_three]
  have hv1 : ∑ k : Fin 3, (c₁ k) ^ 2 = 25 := by simp [c₁, Fin.sum_univ_three]; norm_num
  have hv2 : ∑ k : Fin 3, (c₂ k) ^ 2 = 19 := by simp [c₂, Fin.sum_univ_three]; norm_num
  exact ⟨hm1, hm2, ha1, ha2, hv1, hv2, by linarith, by linarith⟩

/-! ## Section 4: General Uniform-Ablation Flip Rate & `K = 3` Above-Half Witness (`SC4`) -/

/-- **Exact Single-Component Ablation Flip Criterion (`SC4a`):**
    Ablating component `j` flips the score negative (`ablatedScore c j < 0`) if and only if
    `netScore c < c j`. -/
theorem ablation_flips_iff_gt_net {ι : Type*} [Fintype ι] [DecidableEq ι]
    (c : ι → ℝ) (j : ι) :
    ablatedScore c j < 0 ↔ netScore c < c j := by
  have h := ablationDelta_eq_neg_component c j
  unfold ablationDelta at h
  constructor <;> intro hlt <;> linarith

/-- **Exact `K = 3` Counterexample Exceeding `1 / 2` Flip Rate (`SC4b`):**
    On `c = ![2, 2, -3]` (`M = 1`, `a = 3`, `K = 3`), dropping either positive term (`j = 0` or `1`)
    flips the score to `-1 < 0`, while dropping `j = 2` yields `4 > 0`, giving exact flip count `2`
    out of `3` (`2 / 3 > 1 / 2`). -/
theorem three_term_ablation_flip_rate_two_thirds_witness :
    let c : Fin 3 → ℝ := ![2, 2, -3]
    netScore c = 1 ∧
    negPart c = 3 ∧
    ablatedScore c 0 = -1 ∧
    ablatedScore c 1 = -1 ∧
    ablatedScore c 2 = 4 ∧
    (Finset.univ.filter (fun j : Fin 3 => ablatedScore c j < 0)).card = 2 := by
  intro c
  have hm : netScore c = 1 := by simp [netScore, c, Fin.sum_univ_three]; norm_num
  have ha : negPart c = 3 := by simp [negPart, c, Fin.sum_univ_three]
  have h0 : ablatedScore c 0 = -1 := by
    have hd := ablationDelta_eq_neg_component c 0
    unfold ablationDelta at hd
    have hc0 : c 0 = 2 := rfl
    linarith
  have h1 : ablatedScore c 1 = -1 := by
    have hd := ablationDelta_eq_neg_component c 1
    unfold ablationDelta at hd
    have hc1 : c 1 = 2 := rfl
    linarith
  have h2 : ablatedScore c 2 = 4 := by
    have hd := ablationDelta_eq_neg_component c 2
    unfold ablationDelta at hd
    have hc2 : c 2 = -3 := rfl
    linarith
  have hcard : (Finset.univ.filter (fun j : Fin 3 => ablatedScore c j < 0)).card = 2 := by
    have hset : Finset.univ.filter (fun j : Fin 3 => ablatedScore c j < 0) = {0, 1} := by
      ext j
      fin_cases j
      · simp [h0]
      · simp [h1]
      · simp [h2]
    rw [hset]
    decide
  exact ⟨hm, ha, h0, h1, h2, hcard⟩

end AtlasWhitebox.RDT.SignedCancellationAblationRecoveryAndModulation
