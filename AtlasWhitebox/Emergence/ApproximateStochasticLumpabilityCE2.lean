import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT.CommitmentAndLumpability
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT.DobrushinHodgeCeilingAndMirage
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
import Relic.CausalProvenanceTrustQuotient.QIFOptimalityAndUniqueness

/-!
# Approximate Stochastic Lumpability, Dobrushin–Hodge Rollout Caps & Quantitative CE 2.0 Section-Mirage Law

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` general-law extent, zero bundled top-level `A ∧ B` conjunctions) synthesis bridging
`AutoregressiveResponseRDT.CommitmentAndLumpability`,
`CausalEmergenceMultiscaleRDT.DobrushinHodgeCeilingAndMirage`,
`StochasticQIFResponseQuotient`, and
`CausalProvenanceTrustQuotient.QIFOptimalityAndUniqueness`:

## Main Results
1. **Section 1 — Fiber `lumpabilityDefect` & Simplex Chebyshev-Center Dichotomy (`1/2` vs `1 - 1/m`):**
   - `lumpabilityDefect`, `lumpabilityDefect_eq_zero_iff_isProbLumpable`, `hoelFiberAvg`,
     `hoelFiberAvg_isStochasticChannel`, `hoelFiberAvg_tvDist_le_fiber_factor`,
     `hoelFiberAvg_tvDist_le_defect`.
   - Binary (`Bool` and `Fin 2`) Chebyshev midpoint kernel (`binaryChebyshevKernel`,
     `fin2ChebyshevKernel`) is ALWAYS row-stochastic and achieves worst-case TV error
     `≤ (1/2) * lumpabilityDefect π K`, matching `non_lumpable_forces_positive_tv_loss`'s floor.
   - On `Fin m` (`m ≥ 2`), the contracted simplex-corner fiber (`simplexCornerKernel m ε`) has
     exact defect `ε`, forces EVERY valid stochastic macro distribution `q` to pay average and
     worst-case TV error `≥ (1 - 1/m) * ε` (strictly `> (1/2) * ε` whenever `m ≥ 3` and `ε > 0`),
     and is attained and **uniquely minimized** by Hoel's uniform fiber average!
2. **Section 2 — Dobrushin Channel Contraction & Infinite-Horizon Dobrushin–Hodge Rollout Cap:**
   - `tvDist_pushDist_le_dobrushin` and `tvDist_channelComp_le_dobrushin` upgrade
     `StochasticQIFResponseQuotient.tvDist_channelComp_le` from Lipschitz constant `1` to
     `DobrushinHodgeRankCollapse.dobrushinCoeff`.
   - `macro_rollout_one_step_recurrence`, `macro_rollout_geometric_sum_bound`,
     `macro_rollout_infinite_horizon_cap`, `macro_rollout_pointwise_infinite_horizon_cap`, and
     `macro_rollout_softmax_hodge_infinite_cap` prove `t`-step macro trajectory TV drift stays
     bounded by `δ * ∑_{k=0}^{t-1} ᾱ^k ≤ δ / (1 - ᾱ)` (and `≤ δ / (1 - tanh(β Ω(L) / 4))` for
     softmax macro kernels) uniformly for ALL `t : ℕ`, with exact all-`t` sharpness witness
     `binaryRolloutSharp_tvDist_eq`.
3. **Section 3 — Quantitative CE 2.0 Section-Mirage Law:**
   - `tvDist_meanEffect_le`, `determinism_tv_continuity`, `degeneracy_tv_continuity`, and
     `causalPrimitives_tv_continuity` prove `|CP(T₁) - CP(T₂)| ≤ (8 √(2 |Q|) / log |Q|) √δ`.
   - `ce2_section_mirage_hoel_bound` and `ce2_two_sections_mirage_bound` bound
     `|CP(T_σ) - CP(T̄_Hoel)| ≤ (8 √(2 |Q|) / log |Q|) √ε` across ALL sections `σ`, vanishing
     identically under `IsProbLumpable` (`ce2_section_invariance_of_lumpable`), and evaluating to
     `CP(T̄_Hoel) = 0` vs `CP(T_σ) = 1` on `non_lumpable_emergence_mirage`.
4. **Section 4 — Unified Deterministic/Stochastic QIF & General-Channel Bayes Sufficiency `iff`:**
   - `gVulnerability_eq_postGVuln_detGarbling` and `bayesVulnerability_eq_postGVuln_bayesGain`
     unify `QIFOptimalityAndUniqueness` and `StochasticQIFResponseQuotient` identically, with
     `detGarbling_factor_of_soundDisclosure`.
   - `postGVuln_garbling_eq_iff_common_action`, `postGVuln_bayes_garbling_eq_iff_common_map`, and
     `postGVuln_bayes_detQuotient_eq_iff_common_map` give the exact general-channel & noisy-channel
     Bayes sufficiency `iff` (common MAP secret per fiber/garbling support), accompanied by an
     explicit noisy-channel witness (`noisyMergeChannel`) merging distinct non-proportional
     posteriors with exact `0` Bayes vulnerability loss (`noisyMerge_zero_bayes_loss`) vs strict
     loss when merging distinct MAP secrets (`noisyMerge_bad_strict_bayes_loss`).

Extent: pure `NO DATA` / `law`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.ApproximateStochasticLumpabilityCE2

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open Relic.CausalProvenanceTrustQuotient
open AtlasWhitebox.Hodge
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge

/-! ## Section 1: Fiber `lumpabilityDefect` & Simplex Chebyshev-Center Dichotomy (`1/2` vs `1 - 1/m`) -/

section SimplexChebyshevDichotomy

/-- Fiber-wise probabilistic lumpability defect
`ε(π, K) = max_{π s₁ = π s₂} TV(K s₁, K s₂)`. -/
noncomputable def lumpabilityDefect {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) : ℝ :=
  (Finset.univ : Finset (S × S)).sup' Finset.univ_nonempty
    (fun p => if π p.1 = π p.2 then tvDist (K p.1) (K p.2) else 0)

theorem lumpabilityDefect_nonneg {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) :
    0 ≤ lumpabilityDefect π K := by
  obtain ⟨s₀⟩ := ‹Nonempty S›
  have hle : (if π s₀ = π s₀ then tvDist (K s₀) (K s₀) else 0) ≤ lumpabilityDefect π K :=
    Finset.le_sup'
      (f := fun p : S × S => if π p.1 = π p.2 then tvDist (K p.1) (K p.2) else 0)
      (Finset.mem_univ (s₀, s₀))
  simp only [↓reduceIte, tvDist_self] at hle
  exact hle

theorem tvDist_le_lumpabilityDefect {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) {s₁ s₂ : S} (hfib : π s₁ = π s₂) :
    tvDist (K s₁) (K s₂) ≤ lumpabilityDefect π K := by
  have hle : (if π s₁ = π s₂ then tvDist (K s₁) (K s₂) else 0) ≤ lumpabilityDefect π K :=
    Finset.le_sup'
      (f := fun p : S × S => if π p.1 = π p.2 then tvDist (K p.1) (K p.2) else 0)
      (Finset.mem_univ (s₁, s₂))
  simp only [hfib, ↓reduceIte] at hle
  exact hle

theorem lumpabilityDefect_le_iff {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) {ε : ℝ} (hε : 0 ≤ ε) :
    lumpabilityDefect π K ≤ ε ↔ ∀ s₁ s₂ : S, π s₁ = π s₂ → tvDist (K s₁) (K s₂) ≤ ε := by
  unfold lumpabilityDefect
  rw [Finset.sup'_le_iff]
  constructor
  · intro h s₁ s₂ hfib
    have h1 := h (s₁, s₂) (Finset.mem_univ _)
    simpa [hfib] using h1
  · intro h ⟨s₁, s₂⟩ _
    by_cases hfib : π s₁ = π s₂
    · simpa [hfib] using h s₁ s₂ hfib
    · simpa [hfib] using hε

/-- Exact zero-defect equivalence: `lumpabilityDefect π K = 0 ↔ IsProbLumpable π K`. -/
theorem lumpabilityDefect_eq_zero_iff_isProbLumpable {S Q V : Type*} [Fintype S] [Nonempty S]
    [Fintype V] [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) :
    lumpabilityDefect π K = 0 ↔ IsProbLumpable π K := by
  constructor
  · intro h0 s₁ s₂ hfib v
    have htv0 : tvDist (K s₁) (K s₂) = 0 :=
      le_antisymm (by rw [← h0]; exact tvDist_le_lumpabilityDefect π K hfib) (tvDist_nonneg _ _)
    exact congrFun ((DobrushinHodgeRankCollapse.tvDist_eq_zero_iff (K s₁) (K s₂)).mp htv0) v
  · intro hlump
    refine le_antisymm ?_ (lumpabilityDefect_nonneg π K)
    rw [lumpabilityDefect_le_iff π K le_rfl]
    intro s₁ s₂ hfib
    have heq : K s₁ = K s₂ := funext (hlump s₁ s₂ hfib)
    rw [heq, tvDist_self]

/-- Hoel uniform fiber average of `K : S → V → ℝ` over each `π`-fiber `π⁻¹(q)`. -/
noncomputable def hoelFiberAvg {S Q V : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) (K : S → V → ℝ) (q : Q) (v : V) : ℝ :=
  (1 / ((Finset.univ.filter (fun s : S => π s = q)).card : ℝ)) *
    ∑ s ∈ Finset.univ.filter (fun s : S => π s = q), K s v

theorem hoelFiberAvg_isStochasticChannel {S Q V : Type*} [Fintype S] [Fintype V] [DecidableEq Q]
    {π : S → Q} (hsurj : Function.Surjective π) {K : S → V → ℝ} (hK : IsStochasticChannel K) :
    IsStochasticChannel (hoelFiberAvg π K) := by
  intro q
  obtain ⟨s₀, hs₀⟩ := hsurj q
  let F := Finset.univ.filter (fun s : S => π s = q)
  have hFne : F.Nonempty := ⟨s₀, Finset.mem_filter.mpr ⟨Finset.mem_univ s₀, hs₀⟩⟩
  have hcard_pos : (0 : ℝ) < (F.card : ℝ) := by exact_mod_cast hFne.card_pos
  refine ⟨fun v => mul_nonneg (by positivity) (Finset.sum_nonneg fun s _ => (hK s).1 v), ?_⟩
  unfold hoelFiberAvg
  rw [← Finset.mul_sum, Finset.sum_comm,
    Finset.sum_congr rfl (fun s _ => (hK s).2), Finset.sum_const, nsmul_eq_mul, mul_one]
  change (1 / (F.card : ℝ)) * (F.card : ℝ) = 1
  field_simp [hcard_pos.ne']

/-- **Universal Fiber-Cardinality Error Bound for Hoel's Uniform Fiber Average:**
For ANY finite alphabet `V`, ANY stochastic kernel `K`, and ANY `s : S`,
`TV(K s, hoelFiberAvg π K (π s)) ≤ (1 - 1 / |π⁻¹(π s)|) · lumpabilityDefect π K`. -/
theorem hoelFiberAvg_tvDist_le_fiber_factor {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) (s : S) :
    tvDist (K s) (hoelFiberAvg π K (π s)) ≤
      (1 - 1 / ((Finset.univ.filter (fun s' : S => π s' = π s)).card : ℝ)) *
        lumpabilityDefect π K := by
  classical
  let F := Finset.univ.filter (fun s' : S => π s' = π s)
  have hsF : s ∈ F := Finset.mem_filter.mpr ⟨Finset.mem_univ s, rfl⟩
  have hcard_pos : (0 : ℝ) < (F.card : ℝ) := by
    exact_mod_cast (Finset.nonempty_of_ne_empty (Finset.ne_empty_of_mem hsF)).card_pos
  have hpt : ∀ v : V,
      |K s v - hoelFiberAvg π K (π s) v| ≤
        (1 / (F.card : ℝ)) * ∑ s' ∈ F, |K s v - K s' v| := fun v => by
    have hdiff : K s v - hoelFiberAvg π K (π s) v =
        (1 / (F.card : ℝ)) * ∑ s' ∈ F, (K s v - K s' v) := by
      unfold hoelFiberAvg
      change K s v - (1 / (F.card : ℝ)) * ∑ s' ∈ F, K s' v =
        (1 / (F.card : ℝ)) * ∑ s' ∈ F, (K s v - K s' v)
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
      field_simp [hcard_pos.ne']
    rw [hdiff, abs_mul, abs_of_pos (one_div_pos.mpr hcard_pos)]
    exact mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
  have hsum_tv :
      tvDist (K s) (hoelFiberAvg π K (π s)) ≤
        (1 / (F.card : ℝ)) * ∑ s' ∈ F, tvDist (K s) (K s') := by
    unfold tvDist
    calc (1 / 2 : ℝ) * ∑ v : V, |K s v - hoelFiberAvg π K (π s) v|
        ≤ (1 / 2 : ℝ) * ∑ v : V, (1 / (F.card : ℝ)) * ∑ s' ∈ F, |K s v - K s' v| :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun v _ => hpt v) (by norm_num)
      _ = (1 / (F.card : ℝ)) * ∑ s' ∈ F, ((1 / 2 : ℝ) * ∑ v : V, |K s v - K s' v|) := by
          simp_rw [Finset.mul_sum]
          rw [Finset.sum_comm]
          exact Finset.sum_congr rfl fun s' _ => Finset.sum_congr rfl fun v _ => by ring
  have hsplit : ∑ s' ∈ F, tvDist (K s) (K s') =
      ∑ s' ∈ F.erase s, tvDist (K s) (K s') := by
    rw [← Finset.add_sum_erase F (fun s' => tvDist (K s) (K s')) hsF, tvDist_self, zero_add]
  have herase_le : ∑ s' ∈ F.erase s, tvDist (K s) (K s') ≤
      ((F.card : ℝ) - 1) * lumpabilityDefect π K := by
    have hcard_er : ((F.erase s).card : ℝ) = (F.card : ℝ) - 1 := by
      rw [Finset.card_erase_of_mem hsF, Nat.cast_sub (Finset.card_pos.mpr ⟨s, hsF⟩), Nat.cast_one]
    calc ∑ s' ∈ F.erase s, tvDist (K s) (K s')
        ≤ ∑ _s' ∈ F.erase s, lumpabilityDefect π K :=
          Finset.sum_le_sum fun s' hs' =>
            tvDist_le_lumpabilityDefect π K (Finset.mem_filter.mp (Finset.mem_of_mem_erase hs')).2.symm
      _ = ((F.erase s).card : ℝ) * lumpabilityDefect π K := by
          rw [Finset.sum_const, nsmul_eq_mul]
      _ = ((F.card : ℝ) - 1) * lumpabilityDefect π K := by rw [hcard_er]
  calc tvDist (K s) (hoelFiberAvg π K (π s))
      ≤ (1 / (F.card : ℝ)) * ∑ s' ∈ F, tvDist (K s) (K s') := hsum_tv
    _ = (1 / (F.card : ℝ)) * ∑ s' ∈ F.erase s, tvDist (K s) (K s') := by rw [hsplit]
    _ ≤ (1 / (F.card : ℝ)) * (((F.card : ℝ) - 1) * lumpabilityDefect π K) :=
        mul_le_mul_of_nonneg_left herase_le (by positivity)
    _ = (1 - 1 / (F.card : ℝ)) * lumpabilityDefect π K := by
        field_simp [hcard_pos.ne']

theorem hoelFiberAvg_tvDist_le_defect {S Q V : Type*} [Fintype S] [Nonempty S] [Fintype V]
    [DecidableEq Q] (π : S → Q) (K : S → V → ℝ) (s : S) :
    tvDist (K s) (hoelFiberAvg π K (π s)) ≤ lumpabilityDefect π K := by
  have h1 := hoelFiberAvg_tvDist_le_fiber_factor π K s
  have hfac : 1 - 1 / ((Finset.univ.filter (fun s' : S => π s' = π s)).card : ℝ) ≤ 1 := by
    have hnn : 0 ≤ 1 / ((Finset.univ.filter (fun s' : S => π s' = π s)).card : ℝ) := by positivity
    linarith
  exact h1.trans <|
    (mul_le_mul_of_nonneg_right hfac (lumpabilityDefect_nonneg π K)).trans_eq (one_mul _)

/-- Exact binary TV identity: for probability distributions on `Bool`, `TV(p, q) = |p true - q true|`. -/
theorem tvDist_bool_eq_abs_true {p q : Bool → ℝ} (hp : IsProbDist p) (hq : IsProbDist q) :
    tvDist p q = |p true - q true| := by
  have hp_f : p false = 1 - p true := by
    have hs := hp.2; rw [Fintype.sum_bool] at hs; linarith
  have hq_f : q false = 1 - q true := by
    have hs := hq.2; rw [Fintype.sum_bool] at hs; linarith
  unfold tvDist
  rw [Fintype.sum_bool, hp_f, hq_f,
    show (1 - p true) - (1 - q true) = -(p true - q true) by ring, abs_neg]
  ring

/-- **Binary (`Bool`) Chebyshev-Center Macro Kernel:** on each nonempty `π`-fiber, sets `Kbar q true`
to the exact midpoint `(min_{s ∈ F_q} K s true + max_{s ∈ F_q} K s true) / 2` (and `1/2` on empty
fibers). -/
noncomputable def binaryChebyshevKernel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) (K : S → Bool → ℝ) (q : Q) : Bool → ℝ :=
  if h : (Finset.univ.filter (fun s : S => π s = q)).Nonempty then
    let F := Finset.univ.filter (fun s : S => π s = q)
    let m := (F.inf' h (fun s => K s true) + F.sup' h (fun s => K s true)) / 2
    fun b => if b then m else 1 - m
  else
    fun _ => (1 : ℝ) / 2

theorem binaryChebyshevKernel_isStochasticChannel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) {K : S → Bool → ℝ} (hK : IsStochasticChannel K) :
    IsStochasticChannel (binaryChebyshevKernel π K) := by
  intro q
  unfold binaryChebyshevKernel
  split_ifs with h
  · have hbounds : ∀ s ∈ Finset.univ.filter (fun s : S => π s = q), 0 ≤ K s true ∧ K s true ≤ 1 := by
      intro s _
      have hs := (hK s).2; rw [Fintype.sum_bool] at hs
      exact ⟨(hK s).1 true, by linarith [(hK s).1 false]⟩
    have hinf0 : 0 ≤ (Finset.univ.filter (fun s : S => π s = q)).inf' h (fun s => K s true) :=
      (Finset.le_inf'_iff _ _).mpr fun s hs => (hbounds s hs).1
    have hsup0 : 0 ≤ (Finset.univ.filter (fun s : S => π s = q)).sup' h (fun s => K s true) := by
      obtain ⟨s₀, hs₀⟩ := h
      exact (hbounds s₀ hs₀).1.trans (Finset.le_sup' (fun s => K s true) hs₀)
    have hinf1 : (Finset.univ.filter (fun s : S => π s = q)).inf' h (fun s => K s true) ≤ 1 := by
      obtain ⟨s₀, hs₀⟩ := h
      exact (Finset.inf'_le (fun s => K s true) hs₀).trans (hbounds s₀ hs₀).2
    have hsup1 : (Finset.univ.filter (fun s : S => π s = q)).sup' h (fun s => K s true) ≤ 1 :=
      (Finset.sup'_le_iff _ _).mpr fun s hs => (hbounds s hs).2
    refine ⟨fun b => by cases b <;> simp only [↓reduceIte, Bool.false_eq_true] <;> linarith, ?_⟩
    rw [Fintype.sum_bool]; simp only [↓reduceIte, Bool.false_eq_true]; ring
  · exact ⟨fun _ => by norm_num, by rw [Fintype.sum_bool]; norm_num⟩

/-- **Binary Chebyshev-Center Upper Bound (`≤ (1/2) * ε`):**
On binary macro alphabets (`Bool`), `binaryChebyshevKernel π K` ALWAYS attains worst-case TV error
`≤ (1/2) * lumpabilityDefect π K`, matching the `(1/2) * ε` triangle-inequality floor! -/
theorem binaryChebyshevKernel_tvDist_le {S Q : Type*} [Fintype S] [Nonempty S] [DecidableEq Q]
    (π : S → Q) {K : S → Bool → ℝ} (hK : IsStochasticChannel K) (s : S) :
    tvDist (K s) (binaryChebyshevKernel π K (π s)) ≤ (1 / 2 : ℝ) * lumpabilityDefect π K := by
  let F := Finset.univ.filter (fun s' : S => π s' = π s)
  have hsF : s ∈ F := Finset.mem_filter.mpr ⟨Finset.mem_univ s, rfl⟩
  have hFne : F.Nonempty := ⟨s, hsF⟩
  have hbar_stoch := binaryChebyshevKernel_isStochasticChannel π hK (π s)
  rw [tvDist_bool_eq_abs_true (hK s) hbar_stoch]
  have hbar_true : binaryChebyshevKernel π K (π s) true =
      (F.inf' hFne (fun s' => K s' true) + F.sup' hFne (fun s' => K s' true)) / 2 := by
    unfold binaryChebyshevKernel
    rw [dif_pos hFne]
    simp only [↓reduceIte]
    rfl
  rw [hbar_true]
  obtain ⟨s_min, hs_min, hmin_eq⟩ := Finset.exists_mem_eq_inf' hFne (fun s' => K s' true)
  obtain ⟨s_max, hs_max, hmax_eq⟩ := Finset.exists_mem_eq_sup' hFne (fun s' => K s' true)
  have hlo : F.inf' hFne (fun s' => K s' true) ≤ K s true :=
    Finset.inf'_le (fun s' => K s' true) hsF
  have hhi : K s true ≤ F.sup' hFne (fun s' => K s' true) :=
    Finset.le_sup' (fun s' => K s' true) hsF
  have habs_le : |K s true - (F.inf' hFne (fun s' => K s' true) +
      F.sup' hFne (fun s' => K s' true)) / 2| ≤
      (1 / 2 : ℝ) * (F.sup' hFne (fun s' => K s' true) - F.inf' hFne (fun s' => K s' true)) := by
    rw [abs_le]; constructor <;> linarith
  have hspan_eq : F.sup' hFne (fun s' => K s' true) - F.inf' hFne (fun s' => K s' true) =
      tvDist (K s_max) (K s_min) := by
    rw [hmax_eq, hmin_eq, tvDist_bool_eq_abs_true (hK s_max) (hK s_min),
      abs_of_nonneg (by linarith)]
  have hfib_mm : π s_max = π s_min :=
    (Finset.mem_filter.mp hs_max).2.trans (Finset.mem_filter.mp hs_min).2.symm
  have hdef := tvDist_le_lumpabilityDefect π K hfib_mm
  linarith

/-- Equivalence `Fin 2 ≃ Bool` (`0 ↦ false`, `1 ↦ true`) transferring the binary Chebyshev law to `Fin 2`. -/
def fin2EquivBool : Fin 2 ≃ Bool where
  toFun i := decide (i = 1)
  invFun b := if b then 1 else 0
  left_inv i := by fin_cases i <;> rfl
  right_inv b := by cases b <;> rfl

/-- **`Fin 2` Chebyshev-Center Macro Kernel:** transfer of `binaryChebyshevKernel` via `fin2EquivBool`. -/
noncomputable def fin2ChebyshevKernel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) (K : S → Fin 2 → ℝ) (q : Q) (i : Fin 2) : ℝ :=
  binaryChebyshevKernel π (fun s b => K s (fin2EquivBool.symm b)) q (fin2EquivBool i)

theorem fin2ChebyshevKernel_isStochasticChannel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) {K : S → Fin 2 → ℝ} (hK : IsStochasticChannel K) :
    IsStochasticChannel (fin2ChebyshevKernel π K) := by
  have hK' : IsStochasticChannel (fun s b => K s (fin2EquivBool.symm b)) := fun s =>
    ⟨fun b => (hK s).1 _, by
      rw [Fintype.sum_equiv fin2EquivBool.symm _ (K s) (fun _ => rfl), (hK s).2]⟩
  intro q
  have hb := binaryChebyshevKernel_isStochasticChannel π hK' q
  refine ⟨fun i => hb.1 (fin2EquivBool i), ?_⟩
  unfold fin2ChebyshevKernel
  rw [Fintype.sum_equiv fin2EquivBool _ (binaryChebyshevKernel π (fun s b => K s (fin2EquivBool.symm b)) q)
    (fun _ => rfl), hb.2]

theorem fin2ChebyshevKernel_tvDist_le {S Q : Type*} [Fintype S] [Nonempty S] [DecidableEq Q]
    (π : S → Q) {K : S → Fin 2 → ℝ} (hK : IsStochasticChannel K) (s : S) :
    tvDist (K s) (fin2ChebyshevKernel π K (π s)) ≤ (1 / 2 : ℝ) * lumpabilityDefect π K := by
  let K' : S → Bool → ℝ := fun s' b => K s' (fin2EquivBool.symm b)
  have hK' : IsStochasticChannel K' := fun s' =>
    ⟨fun b => (hK s').1 _, by
      rw [Fintype.sum_equiv fin2EquivBool.symm _ (K s') (fun _ => rfl), (hK s').2]⟩
  have htv_eq : tvDist (K s) (fin2ChebyshevKernel π K (π s)) =
      tvDist (K' s) (binaryChebyshevKernel π K' (π s)) := by
    unfold tvDist fin2ChebyshevKernel K'
    congr 1
    exact Fintype.sum_equiv fin2EquivBool _ _ (fun i => by simp)
  have hdef_eq : lumpabilityDefect π K' = lumpabilityDefect π K := by
    unfold lumpabilityDefect
    congr 1; funext p
    by_cases hfib : π p.1 = π p.2
    · simp only [hfib, ↓reduceIte]
      unfold tvDist K'
      congr 1
      exact Fintype.sum_equiv fin2EquivBool.symm _ _ (fun _ => rfl)
    · simp [hfib]
  rw [htv_eq, ← hdef_eq]
  exact binaryChebyshevKernel_tvDist_le π hK' s

/-- **Contracted Simplex-Corner Fiber Kernel on `Fin m`:**
For any `ε ∈ [0, 1]`, state `i : Fin m` places mass `(1 - ε) / m + ε` on `i` and `(1 - ε) / m`
on every other coordinate `j ≠ i`. -/
noncomputable def simplexCornerKernel (m : ℕ) (ε : ℝ) (i j : Fin m) : ℝ :=
  (1 - ε) / (m : ℝ) + if j = i then ε else 0

theorem simplexCornerKernel_isStochasticChannel {m : ℕ} (hm : 1 ≤ m) {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) :
    IsStochasticChannel (simplexCornerKernel m ε) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  intro i
  refine ⟨fun j => ?_, ?_⟩
  · unfold simplexCornerKernel
    have hbase : 0 ≤ (1 - ε) / (m : ℝ) := div_nonneg (by linarith) hm_pos.le
    split_ifs <;> linarith
  · unfold simplexCornerKernel
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      Finset.sum_ite_eq' Finset.univ i]
    simp only [Finset.mem_univ, ↓reduceIte]
    field_simp [hm_pos.ne']
    ring

theorem simplexCornerKernel_tvDist_of_ne {m : ℕ} {ε : ℝ} (hε0 : 0 ≤ ε)
    {i k : Fin m} (hik : i ≠ k) :
    tvDist (simplexCornerKernel m ε i) (simplexCornerKernel m ε k) = ε := by
  unfold tvDist simplexCornerKernel
  have hsum : ∑ j : Fin m, |((1 - ε) / (m : ℝ) + if j = i then ε else 0) -
      ((1 - ε) / (m : ℝ) + if j = k then ε else 0)| = 2 * ε := by
    have hsimp : ∀ j : Fin m,
        |((1 - ε) / (m : ℝ) + if j = i then ε else 0) -
          ((1 - ε) / (m : ℝ) + if j = k then ε else 0)| =
        if j = i then ε else if j = k then ε else 0 := fun j => by
      by_cases hji : j = i
      · subst hji; simp [hik, abs_of_nonneg hε0]
      · by_cases hjk : j = k
        · subst hjk; simp [Ne.symm hik, abs_of_nonneg hε0]
        · simp [hji, hjk]
    rw [Finset.sum_congr rfl (fun j _ => hsimp j)]
    rw [← Finset.sum_subset (Finset.subset_univ ({i, k} : Finset (Fin m))) (fun j _ hj => by
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
      simp [hj.1, hj.2])]
    rw [Finset.sum_pair hik]
    simp [Ne.symm hik]
    ring
  rw [hsum]; ring

theorem simplexCornerKernel_lumpabilityDefect {m : ℕ} [NeZero m] (hm : 2 ≤ m) {ε : ℝ}
    (hε0 : 0 ≤ ε) :
    lumpabilityDefect (fun _ : Fin m => ()) (simplexCornerKernel m ε) = ε := by
  refine le_antisymm ?_ ?_
  · rw [lumpabilityDefect_le_iff _ _ hε0]
    intro i k _
    by_cases hik : i = k
    · subst hik; rw [tvDist_self]; exact hε0
    · rw [simplexCornerKernel_tvDist_of_ne hε0 hik]
  · let i0 : Fin m := ⟨0, by omega⟩
    let i1 : Fin m := ⟨1, by omega⟩
    have hne : i0 ≠ i1 := fun h => by have := congrArg Fin.val h; simp [i0, i1] at this
    have h1 := tvDist_le_lumpabilityDefect (fun _ : Fin m => ()) (simplexCornerKernel m ε)
      (s₁ := i0) (s₂ := i1) rfl
    rw [simplexCornerKernel_tvDist_of_ne hε0 hne] at h1
    exact h1

theorem simplexCornerKernel_hoelFiberAvg_eq_uniform {m : ℕ} (hm : 1 ≤ m) (ε : ℝ) :
    hoelFiberAvg (fun _ : Fin m => ()) (simplexCornerKernel m ε) () =
      fun _ : Fin m => (1 : ℝ) / (m : ℝ) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  funext j
  unfold hoelFiberAvg simplexCornerKernel
  simp only [Finset.filter_true, Finset.card_univ, Fintype.card_fin]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Finset.sum_ite_eq Finset.univ j]
  simp only [Finset.mem_univ, ↓reduceIte]
  field_simp [hm_pos.ne']
  ring

/-- **Hoel's Uniform Fiber Average Attains Exact `(1 - 1/m) * ε` at Every Simplex Corner:** -/
theorem simplexCornerKernel_hoel_tvDist_eq {m : ℕ} (hm : 1 ≤ m) {ε : ℝ} (hε0 : 0 ≤ ε)
    (i : Fin m) :
    tvDist (simplexCornerKernel m ε i)
      (hoelFiberAvg (fun _ : Fin m => ()) (simplexCornerKernel m ε) ()) =
      (1 - 1 / (m : ℝ)) * ε := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  rw [simplexCornerKernel_hoelFiberAvg_eq_uniform hm ε]
  unfold tvDist simplexCornerKernel
  have hpt : ∀ j : Fin m,
      |((1 - ε) / (m : ℝ) + if j = i then ε else 0) - 1 / (m : ℝ)| =
      if j = i then (1 - 1 / (m : ℝ)) * ε else ε / (m : ℝ) := fun j => by
    by_cases hji : j = i
    · rw [if_pos hji, if_pos hji]
      have hrew : (1 - ε) / (m : ℝ) + ε - 1 / (m : ℝ) = (1 - 1 / (m : ℝ)) * ε := by
        field_simp [hm_pos.ne']; ring
      have hfac_nn : 0 ≤ 1 - 1 / (m : ℝ) := by
        have h1m : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
        have := (div_le_one hm_pos).mpr h1m
        linarith
      rw [hrew, abs_of_nonneg (mul_nonneg hfac_nn hε0)]
    · rw [if_neg hji, if_neg hji]
      have hrew : (1 - ε) / (m : ℝ) + 0 - 1 / (m : ℝ) = -(ε / (m : ℝ)) := by
        field_simp [hm_pos.ne']; ring
      rw [hrew, abs_neg, abs_of_nonneg (div_nonneg hε0 hm_pos.le)]
  rw [Finset.sum_congr rfl (fun j _ => hpt j)]
  rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i)]
  simp only [↓reduceIte]
  have herase : ∑ j ∈ Finset.univ.erase i, (if j = i then (1 - 1 / (m : ℝ)) * ε else ε / (m : ℝ)) =
      ((m : ℝ) - 1) * (ε / (m : ℝ)) := by
    rw [Finset.sum_congr rfl (fun j hj => by rw [if_neg (Finset.ne_of_mem_erase hj)])]
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hm, Nat.cast_one]
  rw [herase]
  field_simp [hm_pos.ne']
  ring

/-- **Average-Case TV Lower Bound on `Fin m` Simplex Corners (`≥ (1 - 1/m) * ε`):**
EVERY valid probability distribution `q : Fin m → ℝ` suffers average TV error `≥ (1 - 1/m) * ε`. -/
theorem simplexCornerKernel_avg_tvDist_lower_bound {m : ℕ} (hm : 1 ≤ m) {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) {q : Fin m → ℝ} (hq : IsProbDist q) :
    (1 - 1 / (m : ℝ)) * ε ≤
      (1 / (m : ℝ)) * ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hK := simplexCornerKernel_isStochasticChannel hm hε0 hε1
  have hdiag : ∀ i : Fin m, simplexCornerKernel m ε i i - q i ≤
      tvDist (simplexCornerKernel m ε i) q := fun i => by
    have hev := abs_event_prob_sub_le_tvDist (hK i) hq ({i} : Finset (Fin m))
    simp only [Finset.sum_singleton] at hev
    exact (le_abs_self _).trans hev
  have hsum_lb : ((m : ℝ) - 1) * ε ≤ ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q := by
    have h1 : ∑ i : Fin m, (simplexCornerKernel m ε i i - q i) ≤
        ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q :=
      Finset.sum_le_sum fun i _ => hdiag i
    have hdiag_sum : ∑ i : Fin m, (simplexCornerKernel m ε i i - q i) = ((m : ℝ) - 1) * ε := by
      rw [Finset.sum_sub_distrib, hq.2]
      have hKsum : ∑ i : Fin m, simplexCornerKernel m ε i i = (1 - ε) + (m : ℝ) * ε := by
        unfold simplexCornerKernel
        simp only [↓reduceIte]
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp [hm_pos.ne']
      rw [hKsum]; ring
    linarith
  have hmul := mul_le_mul_of_nonneg_left hsum_lb (by positivity : (0 : ℝ) ≤ 1 / (m : ℝ))
  have hrew : (1 / (m : ℝ)) * (((m : ℝ) - 1) * ε) = (1 - 1 / (m : ℝ)) * ε := by
    field_simp [hm_pos.ne']
  linarith

/-- **Worst-Case Simplex-Corner Chebyshev Lower Bound (`≥ (1 - 1/m) * ε`):**
On `Fin m` (`m ≥ 1`), EVERY valid stochastic macro distribution `q` pays worst-case TV error
`≥ (1 - 1/m) * ε`. -/
theorem simplexCornerKernel_worst_tvDist_lower_bound {m : ℕ} (hm : 1 ≤ m) {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) {q : Fin m → ℝ} (hq : IsProbDist q) :
    (1 - 1 / (m : ℝ)) * ε ≤
      (Finset.univ : Finset (Fin m)).sup'
        (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega)))
        (fun i : Fin m => tvDist (simplexCornerKernel m ε i) q) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hne : (Finset.univ : Finset (Fin m)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  set M := (Finset.univ : Finset (Fin m)).sup' hne
    (fun i : Fin m => tvDist (simplexCornerKernel m ε i) q)
  have havg := simplexCornerKernel_avg_tvDist_lower_bound hm hε0 hε1 hq
  have hsum_le : ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q ≤ (m : ℝ) * M := by
    calc ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q
        ≤ ∑ _i : Fin m, M := Finset.sum_le_sum fun i _ =>
          Finset.le_sup' (f := fun i : Fin m => tvDist (simplexCornerKernel m ε i) q)
            (Finset.mem_univ i)
      _ = (m : ℝ) * M := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have havg_le : (1 / (m : ℝ)) * ∑ i : Fin m, tvDist (simplexCornerKernel m ε i) q ≤ M := by
    have hmul := mul_le_mul_of_nonneg_left hsum_le (by positivity : (0 : ℝ) ≤ 1 / (m : ℝ))
    have hcancel : (1 / (m : ℝ)) * ((m : ℝ) * M) = M := by field_simp [hm_pos.ne']
    linarith
  exact havg.trans havg_le

/-- **Strict Binary-vs-Ternary+ Chebyshev Dichotomy (`m ≥ 3`):**
For EVERY `m ≥ 3` and `ε ∈ (0, 1]`, EVERY valid stochastic macro distribution `q : Fin m → ℝ`
strictly exceeds the binary Chebyshev radius `(1/2) * ε` on the `m`-state simplex-corner fiber! -/
theorem simplexCornerKernel_strictly_exceeds_half_defect {m : ℕ} (hm : 3 ≤ m) {ε : ℝ}
    (hε0 : 0 < ε) (hε1 : ε ≤ 1) {q : Fin m → ℝ} (hq : IsProbDist q) :
    (1 / 2 : ℝ) * ε <
      (Finset.univ : Finset (Fin m)).sup'
        (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega)))
        (fun i : Fin m => tvDist (simplexCornerKernel m ε i) q) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have hm3 : (3 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
  have hgap : (1 / 2 : ℝ) < 1 - 1 / (m : ℝ) := by
    have hdiv : 1 / (m : ℝ) ≤ 1 / 3 := by
      rw [one_div, one_div]
      exact inv_anti₀ (by norm_num) hm3
    linarith
  have hstrict : (1 / 2 : ℝ) * ε < (1 - 1 / (m : ℝ)) * ε :=
    mul_lt_mul_of_pos_right hgap hε0
  exact lt_of_lt_of_le hstrict
    (simplexCornerKernel_worst_tvDist_lower_bound (by omega) hε0.le hε1 hq)

/-- **Strict Uniqueness of Hoel's Uniform Fiber Average as the Simplex Chebyshev Center:**
For ANY `m ≥ 1` and `ε ∈ [0, 1]`, any probability distribution `q : Fin m → ℝ` achieving
`∀ i, TV(K_i, q) ≤ (1 - 1/m) * ε` MUST equal `hoelFiberAvg (fun _ => ()) (simplexCornerKernel m ε) ()`
(`= fun _ => 1 / m`) identically! -/
theorem simplexCornerKernel_hoel_unique_chebyshev_center {m : ℕ} (hm : 1 ≤ m) {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) {q : Fin m → ℝ} (hq : IsProbDist q)
    (hopt : ∀ i : Fin m, tvDist (simplexCornerKernel m ε i) q ≤ (1 - 1 / (m : ℝ)) * ε) :
    q = hoelFiberAvg (fun _ : Fin m => ()) (simplexCornerKernel m ε) () := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hK := simplexCornerKernel_isStochasticChannel hm hε0 hε1
  rw [simplexCornerKernel_hoelFiberAvg_eq_uniform hm ε]
  have hge : ∀ i : Fin m, (1 : ℝ) / (m : ℝ) ≤ q i := fun i => by
    have hev := abs_event_prob_sub_le_tvDist (hK i) hq ({i} : Finset (Fin m))
    simp only [Finset.sum_singleton] at hev
    have hdiag_le : simplexCornerKernel m ε i i - q i ≤ (1 - 1 / (m : ℝ)) * ε :=
      ((le_abs_self _).trans hev).trans (hopt i)
    have hdiag_eq : simplexCornerKernel m ε i i = 1 / (m : ℝ) + (1 - 1 / (m : ℝ)) * ε := by
      unfold simplexCornerKernel
      simp only [↓reduceIte]
      field_simp [hm_pos.ne']
      ring
    linarith
  have hsum0 : ∑ i : Fin m, (q i - 1 / (m : ℝ)) = 0 := by
    rw [Finset.sum_sub_distrib, hq.2, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    field_simp [hm_pos.ne']; ring
  have hall0 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sub_nonneg.mpr (hge i)).mp hsum0
  funext i
  exact sub_eq_zero.mp (hall0 i (Finset.mem_univ i))

end SimplexChebyshevDichotomy

/-! ## Section 2: Dobrushin Channel Contraction & Infinite-Horizon Dobrushin–Hodge Rollout Cap -/

section DobrushinRolloutCap

/-- Pushforward of a distribution `μ : X → ℝ` through a channel `G : X → Y → ℝ`:
`(pushDist μ G) y = ∑_x μ(x) G(x, y)`. -/
def pushDist {X Y : Type*} [Fintype X] (μ : X → ℝ) (G : X → Y → ℝ) (y : Y) : ℝ :=
  ∑ x : X, μ x * G x y

/-- `t`-step Markov state-distribution rollout `rolloutDist μ T t` (`T^t` acting on the right of `μ`). -/
def rolloutDist {X : Type*} [Fintype X] (μ : X → ℝ) (T : X → X → ℝ) : ℕ → (X → ℝ)
  | 0 => μ
  | t + 1 => pushDist (rolloutDist μ T t) T

/-- `t`-step iterated Markov channel `channelPow T t` (`T^0 = I`, `T^{t+1} = T^t * T`). -/
def channelPow {X : Type*} [Fintype X] [DecidableEq X] (T : X → X → ℝ) : ℕ → (X → X → ℝ)
  | 0 => fun x y => if x = y then 1 else 0
  | t + 1 => channelComp (channelPow T t) T

theorem pushDist_isProbDist {X Y : Type*} [Fintype X] [Fintype Y]
    {μ : X → ℝ} (hμ : IsProbDist μ) {G : X → Y → ℝ} (hG : IsStochasticChannel G) :
    IsProbDist (pushDist μ G) := by
  refine ⟨fun y => Finset.sum_nonneg fun x _ => mul_nonneg (hμ.1 x) ((hG x).1 y), ?_⟩
  unfold pushDist
  rw [Finset.sum_comm]
  have hinner : ∀ x : X, ∑ y : Y, μ x * G x y = μ x := fun x => by
    rw [← Finset.mul_sum, (hG x).2, mul_one]
  rw [Finset.sum_congr rfl (fun x _ => hinner x), hμ.2]

theorem rolloutDist_isProbDist {X : Type*} [Fintype X]
    {μ : X → ℝ} (hμ : IsProbDist μ) {T : X → X → ℝ} (hT : IsStochasticChannel T) :
    ∀ t : ℕ, IsProbDist (rolloutDist μ T t)
  | 0 => hμ
  | t + 1 => pushDist_isProbDist (rolloutDist_isProbDist hμ hT t) hT

theorem pushDist_pushDist_eq_channelComp {X Y Z : Type*} [Fintype X] [Fintype Y]
    (μ : X → ℝ) (K : X → Y → ℝ) (G : Y → Z → ℝ) :
    pushDist (pushDist μ K) G = pushDist μ (channelComp K G) := by
  funext z
  unfold pushDist channelComp
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring

theorem pushDist_detGarbling_pushDist {S Q R : Type*} [Fintype S] [Fintype Q] [DecidableEq Q]
    (μ : S → ℝ) (π : S → Q) (T : Q → R → ℝ) (r : R) :
    pushDist (pushDist μ (detGarbling π)) T r = ∑ s : S, μ s * T (π s) r := by
  rw [pushDist_pushDist_eq_channelComp]
  unfold pushDist channelComp detGarbling
  refine Finset.sum_congr rfl fun s _ => ?_
  congr 1
  simp

theorem rolloutDist_dirac_eq_channelPow {X : Type*} [Fintype X] [DecidableEq X]
    (T : X → X → ℝ) (x₀ : X) :
    ∀ t : ℕ, rolloutDist (fun x => if x = x₀ then 1 else 0) T t = channelPow T t x₀
  | 0 => by
    funext y
    simp only [rolloutDist, channelPow]
    by_cases h : x₀ = y
    · subst h; simp
    · simp [h, Ne.symm h]
  | t + 1 => by
    funext y
    simp only [rolloutDist, channelPow, pushDist, channelComp]
    rw [rolloutDist_dirac_eq_channelPow T x₀ t]

/-- **Dobrushin TV Contraction for Measure Pushforwards (`tvDist_pushDist_le_dobrushin`):**
For ANY two equal-sum vectors `μ, ν : Q → ℝ` (`∑ μ = ∑ ν`) and ANY kernel `G : Q → R → ℝ`,
`TV(μ G, ν G) ≤ TV(μ, ν) · τ(G)`. -/
theorem tvDist_pushDist_le_dobrushin {Q R : Type*} [Fintype Q] [Nonempty Q] [Fintype R]
    {μ ν : Q → ℝ} (heq : ∑ q : Q, μ q = ∑ q : Q, ν q) (G : Q → R → ℝ) :
    tvDist (pushDist μ G) (pushDist ν G) ≤
      tvDist μ ν * DobrushinHodgeRankCollapse.dobrushinCoeff G := by
  set T := tvDist μ ν
  have hT0 : 0 ≤ T := tvDist_nonneg μ ν
  rcases eq_or_lt_of_le hT0 with hTzero | hTpos
  · have hμν : μ = ν := (DobrushinHodgeRankCollapse.tvDist_eq_zero_iff μ ν).mp hTzero.symm
    rw [hμν, tvDist_self, ← hTzero, zero_mul]
  · let dp : Q → ℝ := fun q => max (μ q - ν q) 0
    let dm : Q → ℝ := fun q => max (ν q - μ q) 0
    have hdp_nn : ∀ q, 0 ≤ dp q := fun q => le_max_right _ _
    have hdm_nn : ∀ q, 0 ≤ dm q := fun q => le_max_right _ _
    have hdp_sum : ∑ q : Q, dp q = T :=
      (DobrushinHodgeRankCollapse.tvDist_eq_sum_posPart μ ν heq).1.symm
    have hdm_sum : ∑ q : Q, dm q = T :=
      (DobrushinHodgeRankCollapse.tvDist_eq_sum_posPart μ ν heq).2.symm
    have hsplit : ∀ q, μ q - ν q = dp q - dm q := fun q => by
      dsimp [dp, dm]
      rcases le_total (ν q) (μ q) with h | h
      · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h), sub_zero]
      · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]; ring
    have hdiff_id : ∀ r : R,
        pushDist μ G r - pushDist ν G r =
          T⁻¹ * ∑ q : Q, ∑ q' : Q, (dp q * dm q') * (G q r - G q' r) := fun r => by
      have h1 : pushDist μ G r - pushDist ν G r =
          ∑ q : Q, dp q * G q r - ∑ q' : Q, dm q' * G q' r := by
        unfold pushDist
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun q _ => by rw [← sub_mul, hsplit q, sub_mul]
      have h2 : ∑ q : Q, ∑ q' : Q, (dp q * dm q') * (G q r - G q' r) =
          T * (∑ q : Q, dp q * G q r - ∑ q' : Q, dm q' * G q' r) := by
        have hsub : ∀ q q' : Q,
            (dp q * dm q') * (G q r - G q' r) =
              dp q * G q r * dm q' - dm q' * G q' r * dp q := fun _ _ => by ring
        simp_rw [hsub, Finset.sum_sub_distrib]
        have hleft : ∑ q : Q, ∑ q' : Q, dp q * G q r * dm q' = T * ∑ q : Q, dp q * G q r := by
          simp_rw [← Finset.mul_sum, hdm_sum, ← Finset.sum_mul]; ring
        have hright : ∑ q : Q, ∑ q' : Q, dm q' * G q' r * dp q = T * ∑ q' : Q, dm q' * G q' r := by
          rw [Finset.sum_comm]
          simp_rw [← Finset.mul_sum, hdp_sum, ← Finset.sum_mul]; ring
        rw [hleft, hright]; ring
      rw [h1, h2, inv_mul_cancel_left₀ hTpos.ne']
    have habs_r : ∀ r : R,
        |pushDist μ G r - pushDist ν G r| ≤
          T⁻¹ * ∑ q : Q, ∑ q' : Q, (dp q * dm q') * |G q r - G q' r| := fun r => by
      rw [hdiff_id r, abs_mul, abs_of_pos (inv_pos.mpr hTpos)]
      refine mul_le_mul_of_nonneg_left ?_ (inv_pos.mpr hTpos).le
      calc |∑ q : Q, ∑ q' : Q, (dp q * dm q') * (G q r - G q' r)|
          ≤ ∑ q : Q, |∑ q' : Q, (dp q * dm q') * (G q r - G q' r)| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ q : Q, ∑ q' : Q, |(dp q * dm q') * (G q r - G q' r)| :=
            Finset.sum_le_sum fun q _ => Finset.abs_sum_le_sum_abs _ _
        _ = ∑ q : Q, ∑ q' : Q, (dp q * dm q') * |G q r - G q' r| := by
            refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun q' _ => ?_
            rw [abs_mul, abs_of_nonneg (mul_nonneg (hdp_nn q) (hdm_nn q'))]
    have htv_step : tvDist (pushDist μ G) (pushDist ν G) ≤
        T⁻¹ * ∑ q : Q, ∑ q' : Q, (dp q * dm q') * tvDist (G q) (G q') := by
      unfold tvDist
      calc (1 / 2 : ℝ) * ∑ r : R, |pushDist μ G r - pushDist ν G r|
          ≤ (1 / 2 : ℝ) * ∑ r : R,
              T⁻¹ * ∑ q : Q, ∑ q' : Q, (dp q * dm q') * |G q r - G q' r| :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun r _ => habs_r r) (by norm_num)
        _ = T⁻¹ * ∑ q : Q, ∑ q' : Q,
              (dp q * dm q') * ((1 / 2 : ℝ) * ∑ r : R, |G q r - G q' r|) := by
            rw [← Finset.mul_sum, Finset.sum_comm]
            have hswap : ∑ q : Q, ∑ r : R, ∑ q' : Q, (dp q * dm q') * |G q r - G q' r| =
                ∑ q : Q, ∑ q' : Q, (dp q * dm q') * ∑ r : R, |G q r - G q' r| :=
              Finset.sum_congr rfl fun q _ => by
                rw [Finset.sum_comm]
                exact Finset.sum_congr rfl fun q' _ => (Finset.mul_sum _ _ _).symm
            rw [hswap]
            rw [← mul_assoc, mul_comm (1 / 2 : ℝ) T⁻¹, mul_assoc, Finset.mul_sum]
            congr 1
            refine Finset.sum_congr rfl fun q _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun q' _ => by ring
    have hsum_τ : ∑ q : Q, ∑ q' : Q, (dp q * dm q') * tvDist (G q) (G q') ≤
        T * T * DobrushinHodgeRankCollapse.dobrushinCoeff G := by
      calc ∑ q : Q, ∑ q' : Q, (dp q * dm q') * tvDist (G q) (G q')
          ≤ ∑ q : Q, ∑ q' : Q, (dp q * dm q') * DobrushinHodgeRankCollapse.dobrushinCoeff G :=
            Finset.sum_le_sum fun q _ => Finset.sum_le_sum fun q' _ =>
              mul_le_mul_of_nonneg_left (DobrushinHodgeRankCollapse.tvDist_le_dobrushinCoeff G q q')
                (mul_nonneg (hdp_nn q) (hdm_nn q'))
        _ = T * T * DobrushinHodgeRankCollapse.dobrushinCoeff G := by
            simp_rw [← Finset.sum_mul, ← Finset.mul_sum, hdm_sum, ← Finset.sum_mul, hdp_sum]
    calc tvDist (pushDist μ G) (pushDist ν G)
        ≤ T⁻¹ * ∑ q : Q, ∑ q' : Q, (dp q * dm q') * tvDist (G q) (G q') := htv_step
      _ ≤ T⁻¹ * (T * T * DobrushinHodgeRankCollapse.dobrushinCoeff G) :=
          mul_le_mul_of_nonneg_left hsum_τ (inv_pos.mpr hTpos).le
      _ = T * DobrushinHodgeRankCollapse.dobrushinCoeff G := by field_simp [hTpos.ne']

/-- **Upgraded Channel Composition TV Contraction (`tvDist_channelComp_le_dobrushin`):**
Upgrades `StochasticQIFResponseQuotient.tvDist_channelComp_le` from Lipschitz constant `1` to the
exact Dobrushin contraction factor `dobrushinCoeff G`! -/
theorem tvDist_channelComp_le_dobrushin {X Y Z : Type*} [Fintype Y] [Nonempty Y] [Fintype Z]
    {K₁ K₂ : X → Y → ℝ} (hK₁ : IsStochasticChannel K₁) (hK₂ : IsStochasticChannel K₂)
    (G : Y → Z → ℝ) (x : X) :
    tvDist (channelComp K₁ G x) (channelComp K₂ G x) ≤
      tvDist (K₁ x) (K₂ x) * DobrushinHodgeRankCollapse.dobrushinCoeff G :=
  tvDist_pushDist_le_dobrushin ((hK₁ x).2.trans (hK₂ x).2.symm) G

/-- One-step macro-rollout TV error recurrence: `d_{t+1} ≤ δ + τ(T_bar) · d_t`. -/
theorem macro_rollout_one_step_recurrence {S Q : Type*} [Fintype S] [Fintype Q] [Nonempty Q]
    [DecidableEq Q] (π : S → Q)
    {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    {T_bar : Q → Q → ℝ} (hTb : IsStochasticChannel T_bar)
    {δ : ℝ} (hδ : ∀ s : S, tvDist (channelComp T_micro (detGarbling π) s) (T_bar (π s)) ≤ δ)
    {μ₀ : S → ℝ} (hμ₀ : IsProbDist μ₀) (t : ℕ) :
    tvDist (pushDist (rolloutDist μ₀ T_micro (t + 1)) (detGarbling π))
        (rolloutDist (pushDist μ₀ (detGarbling π)) T_bar (t + 1)) ≤
      δ + DobrushinHodgeRankCollapse.dobrushinCoeff T_bar *
        tvDist (pushDist (rolloutDist μ₀ T_micro t) (detGarbling π))
          (rolloutDist (pushDist μ₀ (detGarbling π)) T_bar t) := by
  let μt := rolloutDist μ₀ T_micro t
  let πμt := pushDist μt (detGarbling π)
  let νt := rolloutDist (pushDist μ₀ (detGarbling π)) T_bar t
  have hμt : IsProbDist μt := rolloutDist_isProbDist hμ₀ hTm t
  have hπμt : IsProbDist πμt := pushDist_isProbDist hμt (detGarbling_isStochasticChannel π)
  have hνt : IsProbDist νt :=
    rolloutDist_isProbDist (pushDist_isProbDist hμ₀ (detGarbling_isStochasticChannel π)) hTb t
  change tvDist (pushDist (pushDist μt T_micro) (detGarbling π)) (pushDist νt T_bar) ≤
    δ + DobrushinHodgeRankCollapse.dobrushinCoeff T_bar * tvDist πμt νt
  have htri := tvDist_triangle
    (pushDist (pushDist μt T_micro) (detGarbling π)) (pushDist πμt T_bar) (pushDist νt T_bar)
  have hstep1 : tvDist (pushDist (pushDist μt T_micro) (detGarbling π)) (pushDist πμt T_bar) ≤ δ := by
    rw [pushDist_pushDist_eq_channelComp]
    have hpt : ∀ q : Q,
        |pushDist μt (channelComp T_micro (detGarbling π)) q - pushDist πμt T_bar q| ≤
          ∑ s : S, μt s * |channelComp T_micro (detGarbling π) s q - T_bar (π s) q| := fun q => by
      rw [pushDist_detGarbling_pushDist μt π T_bar q]
      unfold pushDist
      rw [← Finset.sum_sub_distrib]
      calc |∑ s : S, (μt s * channelComp T_micro (detGarbling π) s q - μt s * T_bar (π s) q)|
          ≤ ∑ s : S, |μt s * channelComp T_micro (detGarbling π) s q - μt s * T_bar (π s) q| :=
            Finset.abs_sum_le_sum_abs _ _
        _ = ∑ s : S, μt s * |channelComp T_micro (detGarbling π) s q - T_bar (π s) q| := by
            refine Finset.sum_congr rfl fun s _ => ?_
            rw [← mul_sub, abs_mul, abs_of_nonneg (hμt.1 s)]
    unfold tvDist
    calc (1 / 2 : ℝ) * ∑ q : Q,
            |pushDist μt (channelComp T_micro (detGarbling π)) q - pushDist πμt T_bar q|
        ≤ (1 / 2 : ℝ) * ∑ q : Q, ∑ s : S,
            μt s * |channelComp T_micro (detGarbling π) s q - T_bar (π s) q| :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun q _ => hpt q) (by norm_num)
      _ = ∑ s : S, μt s * tvDist (channelComp T_micro (detGarbling π) s) (T_bar (π s)) := by
          rw [Finset.sum_comm, Finset.mul_sum]
          refine Finset.sum_congr rfl fun s _ => ?_
          unfold tvDist
          rw [← Finset.mul_sum]; ring
      _ ≤ ∑ s : S, μt s * δ :=
          Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (hδ s) (hμt.1 s)
      _ = δ := by rw [← Finset.sum_mul, hμt.2, one_mul]
  have hstep2 : tvDist (pushDist πμt T_bar) (pushDist νt T_bar) ≤
      DobrushinHodgeRankCollapse.dobrushinCoeff T_bar * tvDist πμt νt := by
    rw [mul_comm]
    exact tvDist_pushDist_le_dobrushin (hπμt.2.trans hνt.2.symm) T_bar
  linarith

/-- **Finite-Horizon Geometric-Sum Macro Rollout TV Drift Bound:**
For ALL `t : ℕ` (including `τ(T_bar) = 1`, where the bound recovers linear `δ * t`),
`TV(π_* (μ₀ T_micro^t), (π_* μ₀) T_bar^t) ≤ δ * ∑_{k=0}^{t-1} τ(T_bar)^k`. -/
theorem macro_rollout_geometric_sum_bound {S Q : Type*} [Fintype S] [Fintype Q] [Nonempty Q]
    [DecidableEq Q] (π : S → Q)
    {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    {T_bar : Q → Q → ℝ} (hTb : IsStochasticChannel T_bar)
    {δ : ℝ} (hδ : ∀ s : S, tvDist (channelComp T_micro (detGarbling π) s) (T_bar (π s)) ≤ δ)
    {μ₀ : S → ℝ} (hμ₀ : IsProbDist μ₀) :
    ∀ t : ℕ,
      tvDist (pushDist (rolloutDist μ₀ T_micro t) (detGarbling π))
          (rolloutDist (pushDist μ₀ (detGarbling π)) T_bar t) ≤
        δ * ∑ k ∈ Finset.range t, (DobrushinHodgeRankCollapse.dobrushinCoeff T_bar) ^ k
  | 0 => by simp [rolloutDist, tvDist_self]
  | t + 1 => by
    set α := DobrushinHodgeRankCollapse.dobrushinCoeff T_bar
    have hα0 : 0 ≤ α := DobrushinHodgeRankCollapse.dobrushinCoeff_nonneg T_bar
    have hrec := macro_rollout_one_step_recurrence π hTm hTb hδ hμ₀ t
    have ih := macro_rollout_geometric_sum_bound π hTm hTb hδ hμ₀ t
    have hgeom : δ + α * (δ * ∑ k ∈ Finset.range t, α ^ k) =
        δ * ∑ k ∈ Finset.range (t + 1), α ^ k := by
      have hshift : α * (δ * ∑ k ∈ Finset.range t, α ^ k) =
          ∑ k ∈ Finset.range t, δ * α ^ (k + 1) := by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun k _ => by rw [pow_succ']; ring
      rw [hshift, Finset.sum_range_succ', pow_zero, mul_add, mul_one, Finset.mul_sum]; ring
    have hmul := mul_le_mul_of_nonneg_left ih hα0
    linarith

/-- **Uniform Infinite-Horizon Dobrushin Rollout Cap:**
Whenever `ᾱ := dobrushinCoeff T_bar < 1`, `t`-step macro trajectory TV drift stays uniformly
bounded by `δ / (1 - ᾱ)` for EVERY horizon `t : ℕ`! -/
theorem macro_rollout_infinite_horizon_cap {S Q : Type*} [Fintype S] [Fintype Q] [Nonempty Q]
    [DecidableEq Q] (π : S → Q)
    {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    {T_bar : Q → Q → ℝ} (hTb : IsStochasticChannel T_bar)
    {δ : ℝ} (hδ0 : 0 ≤ δ)
    (hδ : ∀ s : S, tvDist (channelComp T_micro (detGarbling π) s) (T_bar (π s)) ≤ δ)
    (hα : DobrushinHodgeRankCollapse.dobrushinCoeff T_bar < 1)
    {μ₀ : S → ℝ} (hμ₀ : IsProbDist μ₀) (t : ℕ) :
    tvDist (pushDist (rolloutDist μ₀ T_micro t) (detGarbling π))
        (rolloutDist (pushDist μ₀ (detGarbling π)) T_bar t) ≤
      δ / (1 - DobrushinHodgeRankCollapse.dobrushinCoeff T_bar) := by
  set α := DobrushinHodgeRankCollapse.dobrushinCoeff T_bar
  have hα0 : 0 ≤ α := DobrushinHodgeRankCollapse.dobrushinCoeff_nonneg T_bar
  have h1α : 0 < 1 - α := sub_pos.mpr hα
  have hgeom_le : ∑ k ∈ Finset.range t, α ^ k ≤ 1 / (1 - α) := by
    have hid : (∑ k ∈ Finset.range t, α ^ k) * (1 - α) = 1 - α ^ t := by
      have h := mul_geom_sum α t
      linarith
    have hpow0 : 0 ≤ α ^ t := pow_nonneg hα0 t
    exact (le_div_iff₀ h1α).mpr (by linarith)
  calc tvDist (pushDist (rolloutDist μ₀ T_micro t) (detGarbling π))
          (rolloutDist (pushDist μ₀ (detGarbling π)) T_bar t)
      ≤ δ * ∑ k ∈ Finset.range t, α ^ k :=
        macro_rollout_geometric_sum_bound π hTm hTb hδ hμ₀ t
    _ ≤ δ * (1 / (1 - α)) := mul_le_mul_of_nonneg_left hgeom_le hδ0
    _ = δ / (1 - α) := by ring

/-- Pointwise (`channelPow`) infinite-horizon Dobrushin rollout cap from any starting micro state `s₀`. -/
theorem macro_rollout_pointwise_infinite_horizon_cap {S Q : Type*} [Fintype S] [DecidableEq S]
    [Fintype Q] [Nonempty Q] [DecidableEq Q] (π : S → Q)
    {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    {T_bar : Q → Q → ℝ} (hTb : IsStochasticChannel T_bar)
    {δ : ℝ} (hδ0 : 0 ≤ δ)
    (hδ : ∀ s : S, tvDist (channelComp T_micro (detGarbling π) s) (T_bar (π s)) ≤ δ)
    (hα : DobrushinHodgeRankCollapse.dobrushinCoeff T_bar < 1) (s₀ : S) (t : ℕ) :
    tvDist (channelComp (channelPow T_micro t) (detGarbling π) s₀) (channelPow T_bar t (π s₀)) ≤
      δ / (1 - DobrushinHodgeRankCollapse.dobrushinCoeff T_bar) := by
  let diracS : S → ℝ := fun s => if s = s₀ then 1 else 0
  have hdirS : IsProbDist diracS :=
    ⟨fun s => by dsimp only [diracS]; split_ifs <;> norm_num, by simp [diracS]⟩
  have hpush_dir : pushDist diracS (detGarbling π) = fun q => if q = π s₀ then 1 else 0 := by
    funext q
    unfold pushDist diracS detGarbling
    simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    by_cases h : π s₀ = q
    · subst h; simp
    · simp [h, Ne.symm h]
  have hcap := macro_rollout_infinite_horizon_cap π hTm hTb hδ0 hδ hα hdirS t
  rw [rolloutDist_dirac_eq_channelPow T_micro s₀ t, hpush_dir,
    rolloutDist_dirac_eq_channelPow T_bar (π s₀) t] at hcap
  exact hcap

/-- **Infinite-Horizon Dobrushin–Hodge Softmax Rollout Cap:**
When the macro kernel is `T_bar = rowSoftmaxTemp β L` (`β ≥ 0`, any logit matrix `L : Q → Q → ℝ`),
`DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge` automatically yields
`TV(π_* (μ₀ T_micro^t), (π_* μ₀) T_bar^t) ≤ δ / (1 - Real.tanh (β * Ω(L) / 4))` uniformly for
ALL horizons `t : ℕ`! -/
theorem macro_rollout_softmax_hodge_infinite_cap {S Q : Type*} [Fintype S] [Fintype Q] [Nonempty Q]
    [DecidableEq Q] (π : S → Q)
    {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    {β : ℝ} (hβ : 0 ≤ β) (L : Q → Q → ℝ)
    {δ : ℝ} (hδ0 : 0 ≤ δ)
    (hδ : ∀ s : S,
      tvDist (channelComp T_micro (detGarbling π) s) (rowSoftmaxTemp β L (π s)) ≤ δ)
    {μ₀ : S → ℝ} (hμ₀ : IsProbDist μ₀) (t : ℕ) :
    tvDist (pushDist (rolloutDist μ₀ T_micro t) (detGarbling π))
        (rolloutDist (pushDist μ₀ (detGarbling π)) (rowSoftmaxTemp β L) t) ≤
      δ / (1 - Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation L / 4)) := by
  have hTb : IsStochasticChannel (rowSoftmaxTemp β L) := fun q =>
    ⟨fun q' => (AtlasWhitebox.Attention.AttentionIntrinsicGauge.rowSoftmax_pos
        (fun i k => β * L i k) q q').le,
     AtlasWhitebox.Attention.AttentionIntrinsicGauge.rowSoftmax_sum_one (fun i k => β * L i k) q⟩
  have hdh := DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ L
  have hcap := macro_rollout_infinite_horizon_cap π hTm hTb hδ0 hδ hdh.2 hμ₀ t
  have hden_pos : 0 < 1 - Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation L / 4) :=
    sub_pos.mpr (DobrushinHodgeRankCollapse.tanh_lt_one _)
  have hden_le : 1 - Real.tanh (β * DobrushinHodgeRankCollapse.hodgeOscillation L / 4) ≤
      1 - DobrushinHodgeRankCollapse.dobrushinCoeff (rowSoftmaxTemp β L) := by linarith [hdh.1]
  exact hcap.trans (div_le_div_of_nonneg_left hδ0 hden_pos hden_le)

/-- Symmetric binary macro kernel `T_bar(α)` with exact Dobrushin coefficient `α`. -/
noncomputable def binarySymKernel (α : ℝ) (b₁ b₂ : Bool) : ℝ :=
  if b₁ = b₂ then (1 + α) / 2 else (1 - α) / 2

/-- Perturbed binary micro kernel `T_micro(α, δ)` shifting `true`-probability by `+δ` on every row. -/
noncomputable def binaryShiftKernel (α δ : ℝ) (b₁ b₂ : Bool) : ℝ :=
  if b₂ then binarySymKernel α b₁ true + δ else binarySymKernel α b₁ false - δ

theorem binarySymKernel_isStochasticChannel {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    IsStochasticChannel (binarySymKernel α) := fun b =>
  ⟨fun b' => by cases b <;> cases b' <;> dsimp only [binarySymKernel] <;> split_ifs <;> linarith,
   by cases b <;> rw [Fintype.sum_bool] <;> simp [binarySymKernel] <;> ring⟩

theorem binaryShiftKernel_isStochasticChannel {α δ : ℝ} (hα0 : 0 ≤ α) (hδ0 : 0 ≤ δ)
    (hsum : α + 2 * δ ≤ 1) :
    IsStochasticChannel (binaryShiftKernel α δ) := fun b =>
  ⟨fun b' => by
    cases b <;> cases b' <;> dsimp only [binaryShiftKernel, binarySymKernel] <;>
      split_ifs <;> linarith,
   by cases b <;> rw [Fintype.sum_bool] <;> simp [binaryShiftKernel, binarySymKernel] <;> ring⟩

theorem binarySymKernel_dobrushinCoeff {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    DobrushinHodgeRankCollapse.dobrushinCoeff (binarySymKernel α) = α := by
  have hS := binarySymKernel_isStochasticChannel hα0 hα1
  have htf : tvDist (binarySymKernel α true) (binarySymKernel α false) = α := by
    rw [tvDist_bool_eq_abs_true (hS true) (hS false)]
    simp only [binarySymKernel, ↓reduceIte, Bool.false_eq_true]
    rw [show (1 + α) / 2 - (1 - α) / 2 = α by ring, abs_of_nonneg hα0]
  refine le_antisymm ?_ ?_
  · rw [DobrushinHodgeRankCollapse.dobrushinCoeff_le_iff]
    intro b₁ b₂
    cases b₁ <;> cases b₂
    · rw [DobrushinHodgeRankCollapse.tvDist_self]; exact hα0
    · rw [DobrushinHodgeRankCollapse.tvDist_symm]; exact htf.le
    · exact htf.le
    · rw [DobrushinHodgeRankCollapse.tvDist_self]; exact hα0
  · have h1 := DobrushinHodgeRankCollapse.tvDist_le_dobrushinCoeff (binarySymKernel α) true false
    change tvDist (binarySymKernel α true) (binarySymKernel α false) ≤
      DobrushinHodgeRankCollapse.dobrushinCoeff (binarySymKernel α) at h1
    linarith

/-- **Exact All-Horizon Sharpness Witness for the Geometric Dobrushin Rollout Bound:**
For every `α ≥ 0`, `δ ≥ 0` with `α + 2 δ ≤ 1`, every starting distribution `μ₀ : Bool → ℝ`, and
EVERY horizon `t : ℕ`, `TV(μ₀ T_micro^t, μ₀ T_bar^t) = δ * ∑_{k=0}^{t-1} α^k` with zero slack! -/
theorem binaryRolloutSharp_tvDist_eq {α δ : ℝ} (hα0 : 0 ≤ α) (hδ0 : 0 ≤ δ)
    (hsum : α + 2 * δ ≤ 1) {μ₀ : Bool → ℝ} (hμ₀ : IsProbDist μ₀) (t : ℕ) :
    tvDist (rolloutDist μ₀ (binaryShiftKernel α δ) t) (rolloutDist μ₀ (binarySymKernel α) t) =
      δ * ∑ k ∈ Finset.range t, α ^ k := by
  have hα1 : α ≤ 1 := by linarith
  have hTb := binarySymKernel_isStochasticChannel hα0 hα1
  have hTm := binaryShiftKernel_isStochasticChannel hα0 hδ0 hsum
  have hdiff : ∀ n : ℕ,
      rolloutDist μ₀ (binaryShiftKernel α δ) n true - rolloutDist μ₀ (binarySymKernel α) n true =
        δ * ∑ k ∈ Finset.range n, α ^ k := by
    intro n
    induction n with
    | zero => simp [rolloutDist]
    | succ k ih =>
      have hμk := rolloutDist_isProbDist hμ₀ hTm k
      have hνk := rolloutDist_isProbDist hμ₀ hTb k
      have hμk_f : rolloutDist μ₀ (binaryShiftKernel α δ) k false =
          1 - rolloutDist μ₀ (binaryShiftKernel α δ) k true := by
        have hs := hμk.2; rw [Fintype.sum_bool] at hs; linarith
      have hνk_f : rolloutDist μ₀ (binarySymKernel α) k false =
          1 - rolloutDist μ₀ (binarySymKernel α) k true := by
        have hs := hνk.2; rw [Fintype.sum_bool] at hs; linarith
      have hstep_m : rolloutDist μ₀ (binaryShiftKernel α δ) (k + 1) true =
          (1 - α) / 2 + δ + α * rolloutDist μ₀ (binaryShiftKernel α δ) k true := by
        simp only [rolloutDist, pushDist, Fintype.sum_bool, binaryShiftKernel, binarySymKernel,
          ↓reduceIte, Bool.false_eq_true]
        rw [hμk_f]; ring
      have hstep_b : rolloutDist μ₀ (binarySymKernel α) (k + 1) true =
          (1 - α) / 2 + α * rolloutDist μ₀ (binarySymKernel α) k true := by
        simp only [rolloutDist, pushDist, Fintype.sum_bool, binarySymKernel,
          ↓reduceIte, Bool.false_eq_true]
        rw [hνk_f]; ring
      rw [hstep_m, hstep_b]
      have hrec : ((1 - α) / 2 + δ + α * rolloutDist μ₀ (binaryShiftKernel α δ) k true) -
          ((1 - α) / 2 + α * rolloutDist μ₀ (binarySymKernel α) k true) =
          δ + α * (rolloutDist μ₀ (binaryShiftKernel α δ) k true -
            rolloutDist μ₀ (binarySymKernel α) k true) := by ring
      have hshift : α * (δ * ∑ i ∈ Finset.range k, α ^ i) =
          ∑ i ∈ Finset.range k, δ * α ^ (i + 1) := by
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by rw [pow_succ']; ring
      rw [hrec, ih, hshift, Finset.sum_range_succ', pow_zero, mul_add, mul_one, Finset.mul_sum]
      ring
  rw [tvDist_bool_eq_abs_true (rolloutDist_isProbDist hμ₀ hTm t) (rolloutDist_isProbDist hμ₀ hTb t),
    hdiff t, abs_of_nonneg (mul_nonneg hδ0 (Finset.sum_nonneg fun _ _ => pow_nonneg hα0 _))]

end DobrushinRolloutCap

/-! ## Section 3: Quantitative CE 2.0 Section-Mirage Law -/

section QuantitativeCE2SectionMirage

/-- Mean-effect TV stability: if every row satisfies `TV(T₁ q, T₂ q) ≤ δ`, then
`TV(meanEffect T₁, meanEffect T₂) ≤ δ`. -/
theorem tvDist_meanEffect_le {Q : Type*} [Fintype Q] (hn : 1 ≤ Fintype.card Q)
    (T₁ T₂ : Q → Q → ℝ) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    tvDist (meanEffect T₁) (meanEffect T₂) ≤ δ := by
  have hn_pos : (0 : ℝ) < (Fintype.card Q : ℝ) := by exact_mod_cast hn
  have hpt : ∀ y : Q,
      |meanEffect T₁ y - meanEffect T₂ y| ≤
        (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, |T₁ q y - T₂ q y| := fun y => by
    have hdiff : meanEffect T₁ y - meanEffect T₂ y =
        (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, (T₁ q y - T₂ q y) := by
      unfold meanEffect; rw [← mul_sub, ← Finset.sum_sub_distrib]
    rw [hdiff, abs_mul, abs_of_pos (one_div_pos.mpr hn_pos)]
    exact mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
  unfold tvDist
  calc (1 / 2 : ℝ) * ∑ y : Q, |meanEffect T₁ y - meanEffect T₂ y|
      ≤ (1 / 2 : ℝ) * ∑ y : Q, (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, |T₁ q y - T₂ q y| :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun y _ => hpt y) (by norm_num)
    _ = (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, tvDist (T₁ q) (T₂ q) := by
        unfold tvDist
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun y _ => by ring
    _ ≤ (1 / (Fintype.card Q : ℝ)) * ∑ _q : Q, δ :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun q _ => hδ q) (by positivity)
    _ = δ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']

/-- Quantitative TV continuity of CE 2.0 `determinism`. -/
theorem determinism_tv_continuity {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |determinism T₁ - determinism T₂| ≤
      (4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) *
        Real.sqrt δ := by
  have hn1 : 1 ≤ Fintype.card Q := by omega
  have hn_pos : (0 : ℝ) < (Fintype.card Q : ℝ) := by exact_mod_cast hn1
  have hlog_pos : 0 < Real.log (Fintype.card Q : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card Q by omega))
  have hmre : |meanRowEnt T₁ - meanRowEnt T₂| ≤
      4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) * Real.sqrt δ := by
    have hdiff : meanRowEnt T₁ - meanRowEnt T₂ =
        (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, (shannonEnt (T₁ q) - shannonEnt (T₂ q)) := by
      unfold meanRowEnt; rw [← mul_sub, ← Finset.sum_sub_distrib]
    rw [hdiff, abs_mul, abs_of_pos (one_div_pos.mpr hn_pos)]
    calc (1 / (Fintype.card Q : ℝ)) * |∑ q : Q, (shannonEnt (T₁ q) - shannonEnt (T₂ q))|
        ≤ (1 / (Fintype.card Q : ℝ)) * ∑ q : Q, |shannonEnt (T₁ q) - shannonEnt (T₂ q)| :=
          mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by positivity)
      _ ≤ (1 / (Fintype.card Q : ℝ)) * ∑ _q : Q,
            (4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) * Real.sqrt δ) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun q _ =>
            (shannonEnt_continuity_tv (hT₁ q) (hT₂ q)).trans
              (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (hδ q)) (by positivity)))
            (by positivity)
      _ = 4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) * Real.sqrt δ := by
          rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']
  unfold determinism
  rw [show (1 - meanRowEnt T₁ / Real.log (Fintype.card Q : ℝ)) -
        (1 - meanRowEnt T₂ / Real.log (Fintype.card Q : ℝ)) =
      -(meanRowEnt T₁ - meanRowEnt T₂) / Real.log (Fintype.card Q : ℝ) by ring,
    abs_div, abs_neg, abs_of_pos hlog_pos, div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right hmre hlog_pos.le

/-- Quantitative TV continuity of CE 2.0 `degeneracy`. -/
theorem degeneracy_tv_continuity {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |degeneracy T₁ - degeneracy T₂| ≤
      (4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) *
        Real.sqrt δ := by
  have hn1 : 1 ≤ Fintype.card Q := by omega
  have hlog_pos : 0 < Real.log (Fintype.card Q : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card Q by omega))
  have hme_ent : |shannonEnt (meanEffect T₁) - shannonEnt (meanEffect T₂)| ≤
      4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) * Real.sqrt δ :=
    (shannonEnt_continuity_tv (meanEffect_isProbDist hT₁ hn1) (meanEffect_isProbDist hT₂ hn1)).trans
      (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (tvDist_meanEffect_le hn1 T₁ T₂ hδ))
        (by positivity))
  unfold degeneracy
  rw [show (1 - shannonEnt (meanEffect T₁) / Real.log (Fintype.card Q : ℝ)) -
        (1 - shannonEnt (meanEffect T₂) / Real.log (Fintype.card Q : ℝ)) =
      -(shannonEnt (meanEffect T₁) - shannonEnt (meanEffect T₂)) / Real.log (Fintype.card Q : ℝ) by ring,
    abs_div, abs_neg, abs_of_pos hlog_pos, div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right hme_ent hlog_pos.le

/-- **Quantitative TV Continuity of CE 2.0 `causalPrimitives`:**
For ANY two stochastic channels `T₁, T₂ : Q → Q → ℝ` (`|Q| ≥ 2`) with row TV divergence `≤ δ`,
`|CP(T₁) - CP(T₂)| ≤ (8 √(2 |Q|) / log |Q|) · √δ`! -/
theorem causalPrimitives_tv_continuity {Q : Type*} [Fintype Q]
    {T₁ T₂ : Q → Q → ℝ} (hT₁ : IsStochasticChannel T₁) (hT₂ : IsStochasticChannel T₂)
    (hn : 2 ≤ Fintype.card Q) {δ : ℝ} (hδ : ∀ q : Q, tvDist (T₁ q) (T₂ q) ≤ δ) :
    |causalPrimitives T₁ - causalPrimitives T₂| ≤
      (8 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) *
        Real.sqrt δ := by
  have hdet := determinism_tv_continuity hT₁ hT₂ hn hδ
  have hdeg := degeneracy_tv_continuity hT₁ hT₂ hn hδ
  unfold causalPrimitives
  have htri : |(determinism T₁ - degeneracy T₁) - (determinism T₂ - degeneracy T₂)| ≤
      |determinism T₁ - determinism T₂| + |degeneracy T₁ - degeneracy T₂| := by
    rw [show (determinism T₁ - degeneracy T₁) - (determinism T₂ - degeneracy T₂) =
        (determinism T₁ - determinism T₂) + (-(degeneracy T₁ - degeneracy T₂)) by ring]
    exact (abs_add_le _ _).trans_eq (by rw [abs_neg])
  have hsum :
      (4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) * Real.sqrt δ +
      (4 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) * Real.sqrt δ =
      (8 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) * Real.sqrt δ := by
    ring
  linarith

/-- Representative-section macro kernel `T_σ(q, q') = (T_micro * detGarbling π)(σ q, q')`. -/
def sectionKernel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) (T_micro : S → S → ℝ) (σ : Q → S) : Q → Q → ℝ :=
  fun q => channelComp T_micro (detGarbling π) (σ q)

/-- Hoel uniform fiber-averaged macro kernel `T̄_Hoel = hoelFiberAvg π (T_micro * detGarbling π)`. -/
noncomputable def hoelMacroKernel {S Q : Type*} [Fintype S] [DecidableEq Q]
    (π : S → Q) (T_micro : S → S → ℝ) : Q → Q → ℝ :=
  hoelFiberAvg π (channelComp T_micro (detGarbling π))

theorem sectionKernel_isStochasticChannel {S Q : Type*} [Fintype S] [Fintype Q] [DecidableEq Q]
    (π : S → Q) {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro) (σ : Q → S) :
    IsStochasticChannel (sectionKernel π T_micro σ) := fun q =>
  channelComp_isStochasticChannel hTm (detGarbling_isStochasticChannel π) (σ q)

theorem hoelMacroKernel_isStochasticChannel {S Q : Type*} [Fintype S] [Fintype Q] [DecidableEq Q]
    {π : S → Q} (hsurj : Function.Surjective π) {T_micro : S → S → ℝ}
    (hTm : IsStochasticChannel T_micro) :
    IsStochasticChannel (hoelMacroKernel π T_micro) :=
  hoelFiberAvg_isStochasticChannel hsurj
    (channelComp_isStochasticChannel hTm (detGarbling_isStochasticChannel π))

/-- **Quantitative CE 2.0 Section-Mirage Law (`ce2_section_mirage_hoel_bound`):**
For EVERY micro Markov kernel `T_micro : S → S → ℝ`, EVERY coarse-graining `π : S → Q` (`|Q| ≥ 2`),
and EVERY section `σ : Q → S` (`∀ q, π (σ q) = q`),
`|CP(T_σ) - CP(T̄_Hoel)| ≤ (8 √(2 |Q|) / log |Q|) · √(lumpabilityDefect π K_macro)`! -/
theorem ce2_section_mirage_hoel_bound {S Q : Type*} [Fintype S] [Nonempty S] [Fintype Q]
    [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    (σ : Q → S) (hσ : ∀ q : Q, π (σ q) = q) (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ) -
      causalPrimitives (hoelMacroKernel π T_micro)| ≤
      (8 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) *
        Real.sqrt (lumpabilityDefect π (channelComp T_micro (detGarbling π))) := by
  have hsurj : Function.Surjective π := fun q => ⟨σ q, hσ q⟩
  have hsec := sectionKernel_isStochasticChannel π hTm σ
  have hhoel := hoelMacroKernel_isStochasticChannel hsurj hTm
  refine causalPrimitives_tv_continuity hsec hhoel hn fun q => ?_
  have hle := hoelFiberAvg_tvDist_le_defect π (channelComp T_micro (detGarbling π)) (σ q)
  rw [hσ q] at hle
  exact hle

/-- **Quantitative Two-Section CE 2.0 Sensitivity Law (`ce2_two_sections_mirage_bound`):**
Any two sections `σ₁, σ₂ : Q → S` of `π` differ in CE 2.0 causal primitives by at most
`(8 √(2 |Q|) / log |Q|) · √(lumpabilityDefect π K_macro)`. -/
theorem ce2_two_sections_mirage_bound {S Q : Type*} [Fintype S] [Nonempty S] [Fintype Q]
    [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    (σ₁ σ₂ : Q → S) (hσ₁ : ∀ q : Q, π (σ₁ q) = q) (hσ₂ : ∀ q : Q, π (σ₂ q) = q)
    (hn : 2 ≤ Fintype.card Q) :
    |causalPrimitives (sectionKernel π T_micro σ₁) -
      causalPrimitives (sectionKernel π T_micro σ₂)| ≤
      (8 * Real.sqrt (2 * (Fintype.card Q : ℝ)) / Real.log (Fintype.card Q : ℝ)) *
        Real.sqrt (lumpabilityDefect π (channelComp T_micro (detGarbling π))) :=
  causalPrimitives_tv_continuity (sectionKernel_isStochasticChannel π hTm σ₁)
    (sectionKernel_isStochasticChannel π hTm σ₂) hn fun q =>
    tvDist_le_lumpabilityDefect π (channelComp T_micro (detGarbling π)) ((hσ₁ q).trans (hσ₂ q).symm)

/-- **Exact Section Invariance Under Probabilistic Lumpability:**
When `IsProbLumpable π (channelComp T_micro (detGarbling π))`, EVERY section `σ` yields the exact
same CE 2.0 `causalPrimitives` as Hoel's uniform average (`mirage gap = 0`). -/
theorem ce2_section_invariance_of_lumpable {S Q : Type*} [Fintype S] [Nonempty S] [Fintype Q]
    [DecidableEq Q] (π : S → Q) {T_micro : S → S → ℝ} (hTm : IsStochasticChannel T_micro)
    (σ : Q → S) (hσ : ∀ q : Q, π (σ q) = q) (hn : 2 ≤ Fintype.card Q)
    (hlump : IsProbLumpable π (channelComp T_micro (detGarbling π))) :
    causalPrimitives (sectionKernel π T_micro σ) = causalPrimitives (hoelMacroKernel π T_micro) := by
  have hbound := ce2_section_mirage_hoel_bound π hTm σ hσ hn
  have hdef0 := (lumpabilityDefect_eq_zero_iff_isProbLumpable π
    (channelComp T_micro (detGarbling π))).mpr hlump
  rw [hdef0, Real.sqrt_zero, mul_zero] at hbound
  exact sub_eq_zero.mp (abs_nonpos_iff.mp hbound)

/-- **4-State Mirage Witness Hoel Baseline:**
On `DobrushinHodgeCeilingAndMirage.non_lumpable_emergence_mirage`'s 4-state chain (`T_micro`, `π`),
Hoel's uniform average `hoelMacroKernel π T_micro` has constant `(1/2, 1/2)` rows and exact
`causalPrimitives = 0`, contrasting with the representative-section mirage `CP(T_σ) = 1`! -/
theorem non_lumpable_mirage_hoel_cp_eq_zero :
    let T_micro : Fin 4 → Fin 4 → ℝ := fun x y =>
      if x = 0 ∨ x = 3 then (if y = 0 then 1 else 0) else (if y = 2 then 1 else 0)
    let π : Fin 4 → Bool := fun x => decide (2 ≤ x.val)
    causalPrimitives (hoelMacroKernel π T_micro) = 0 := by
  intro T_micro π
  have hconst : hoelMacroKernel π T_micro = fun _ _ : Bool => (1 : ℝ) / 2 := by
    funext q b
    unfold hoelMacroKernel hoelFiberAvg channelComp detGarbling
    cases q <;> cases b
    · have hcard : ((Finset.univ.filter (fun s : Fin 4 => π s = false)).card : ℝ) = 2 := by
        have : (Finset.univ.filter (fun s : Fin 4 => π s = false)).card = 2 := by decide
        exact_mod_cast this
      rw [hcard, Finset.sum_filter, Fin.sum_univ_four]
      simp [π, T_micro, Fin.sum_univ_four]
    · have hcard : ((Finset.univ.filter (fun s : Fin 4 => π s = false)).card : ℝ) = 2 := by
        have : (Finset.univ.filter (fun s : Fin 4 => π s = false)).card = 2 := by decide
        exact_mod_cast this
      rw [hcard, Finset.sum_filter, Fin.sum_univ_four]
      simp [π, T_micro, Fin.sum_univ_four]
    · have hcard : ((Finset.univ.filter (fun s : Fin 4 => π s = true)).card : ℝ) = 2 := by
        have : (Finset.univ.filter (fun s : Fin 4 => π s = true)).card = 2 := by decide
        exact_mod_cast this
      rw [hcard, Finset.sum_filter, Fin.sum_univ_four]
      simp [π, T_micro, Fin.sum_univ_four]
    · have hcard : ((Finset.univ.filter (fun s : Fin 4 => π s = true)).card : ℝ) = 2 := by
        have : (Finset.univ.filter (fun s : Fin 4 => π s = true)).card = 2 := by decide
        exact_mod_cast this
      rw [hcard, Finset.sum_filter, Fin.sum_univ_four]
      simp [π, T_micro, Fin.sum_univ_four]
  rw [hconst]
  exact causalPrimitives_eq_zero_of_const_rows (fun _ : Bool => (1 : ℝ) / 2) (by simp)

end QuantitativeCE2SectionMirage

/-! ## Section 4: Unified Deterministic/Stochastic QIF & General-Channel Bayes Sufficiency `iff` -/

section UnifiedQIFAndNoisyBayesIff

/-- **Exact Unification of `QIFOptimalityAndUniqueness` and `StochasticQIFResponseQuotient`:**
`gVulnerability w g π = postGVuln w (detGarbling π) g` unconditionally (no surjectivity or sign
assumption required)! -/
theorem gVulnerability_eq_postGVuln_detGarbling
    {H T A : Type*} [Fintype H] [Fintype T] [DecidableEq T] [Fintype A] [Nonempty A]
    (w : H → ℝ) (g : A → H → ℝ) (π : H → T) :
    gVulnerability w g π = postGVuln w (detGarbling π) g := by
  unfold gVulnerability postGVuln
  have hinner : ∀ (t : T) (a : A),
      (∑ h ∈ Finset.univ.filter (fun h' => π h' = t), w h * g a h) =
        ∑ h : H, w h * detGarbling π h t * g a h := fun t a => by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun h _ => ?_
    unfold detGarbling; split_ifs <;> ring
  have hzero_out : ∀ t : T, t ∉ Finset.univ.image π →
      Finset.univ.sup' Finset.univ_nonempty
        (fun a : A => ∑ h : H, w h * detGarbling π h t * g a h) = 0 := fun t ht => by
    have hfun : (fun a : A => ∑ h : H, w h * detGarbling π h t * g a h) = fun _ => 0 := by
      funext a
      refine Finset.sum_eq_zero fun h _ => ?_
      have hne : π h ≠ t := fun heq => ht (Finset.mem_image.mpr ⟨h, Finset.mem_univ h, heq⟩)
      simp [detGarbling, hne]
    rw [hfun]
    exact le_antisymm (Finset.sup'_le _ _ fun _ _ => le_rfl)
      (Finset.le_sup' (fun _ : A => (0 : ℝ)) (Finset.mem_univ (Classical.arbitrary A)))
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.image π)) (fun t _ ht => hzero_out t ht)]
  refine Finset.sum_congr rfl fun t _ => ?_
  congr 1; funext a; exact hinner t a

/-- Exact Bayes-vulnerability unification corollary: `bayesVulnerability w π = postGVuln w (detGarbling π) bayesGain`. -/
theorem bayesVulnerability_eq_postGVuln_bayesGain
    {H T : Type*} [Fintype H] [DecidableEq H] [Nonempty H] [Fintype T] [DecidableEq T]
    (w : H → ℝ) (π : H → T) :
    bayesVulnerability w π = postGVuln w (detGarbling π) bayesGain :=
  gVulnerability_eq_postGVuln_detGarbling w bayesGain π

/-- Every sound disclosure `IsSoundDisclosure R π` factors `detGarbling R` as a deterministic
garbling of `detGarbling π`, realizing `trustSig_minimizes_g_vulnerability` as a direct instance of
`blackwell_qif_data_processing`. -/
theorem detGarbling_factor_of_soundDisclosure
    {H T V : Type*} [Fintype T] [DecidableEq T] [DecidableEq V] [Nonempty V]
    {R : H → V} {π : H → T} (hsound : IsSoundDisclosure R π) :
    ∃ f : T → V, detGarbling R = channelComp (detGarbling π) (detGarbling f) := by
  classical
  refine ⟨fun t => if h : ∃ h₀ : H, π h₀ = t then R (Classical.choose h) else Classical.arbitrary V, ?_⟩
  funext h v
  unfold channelComp detGarbling
  have hsum : (∑ t : T, (if π h = t then (1 : ℝ) else 0) *
      (if (if ht : ∃ h₀ : H, π h₀ = t then R (Classical.choose ht) else Classical.arbitrary V) = v
        then 1 else 0)) =
      if (if ht : ∃ h₀ : H, π h₀ = π h then R (Classical.choose ht) else Classical.arbitrary V) = v
        then 1 else 0 := by
    simp only [ite_mul, one_mul, zero_mul]
    rw [Finset.sum_eq_single (π h)]
    · simp
    · intro t _ hne; simp [Ne.symm hne]
    · intro hnot; exact absurd (Finset.mem_univ (π h)) hnot
  rw [hsum]
  have hex : ∃ h₀ : H, π h₀ = π h := ⟨h, rfl⟩
  simp only [hex, ↓reduceDIte]
  rw [hsound h (Classical.choose hex) (Classical.choose_spec hex).symm]

/-- **General-Channel QIF Garbling Sufficiency (`↔`):**
For ANY prior `μ`, ANY channel `K : X → Y → ℝ`, ANY stochastic garbling `G : Y → Z → ℝ`, and ANY
gain matrix `g : W → X → ℝ`, post-processing by `G` incurs zero `g`-vulnerability loss
(`V_g(μ, K * G) = V_g(μ, K)`) **if and only if** every garbled output `z : Z` admits a single
action `w* : W` simultaneously maximizing posterior expected gain across all `y` in `z`'s support
`{y | 0 < G y z}`! -/
theorem postGVuln_garbling_eq_iff_common_action
    {X Y Z W : Type*} [Fintype X] [Fintype Y] [Fintype Z] [Fintype W] [Nonempty W]
    (μ : X → ℝ) (K : X → Y → ℝ) {G : Y → Z → ℝ} (hG : IsStochasticChannel G) (g : W → X → ℝ) :
    postGVuln μ (channelComp K G) g = postGVuln μ K g ↔
      ∀ z : Z, ∃ wStar : W, ∀ y : Y, 0 < G y z → ∀ w : W,
        ∑ x : X, μ x * K x y * g w x ≤ ∑ x : X, μ x * K x y * g wStar x := by
  let S : W → Y → ℝ := fun w y => ∑ x : X, μ x * K x y * g w x
  let M : Y → ℝ := fun y => (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => S w y)
  have hscore_rew : ∀ (z : Z) (w : W),
      (∑ x : X, μ x * channelComp K G x z * g w x) = ∑ y : Y, G y z * S w y := fun z w => by
    unfold channelComp
    have h1 : ∀ x : X, μ x * (∑ y : Y, K x y * G y z) * g w x =
        ∑ y : Y, G y z * (μ x * K x y * g w x) := fun x => by
      rw [Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun y _ => by ring
    rw [Finset.sum_congr rfl (fun x _ => h1 x), Finset.sum_comm]
    exact Finset.sum_congr rfl fun y _ => (Finset.mul_sum _ _ _).symm
  have hpost_rhs : postGVuln μ K g = ∑ z : Z, ∑ y : Y, G y z * M y := by
    unfold postGVuln
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [← Finset.sum_mul, (hG y).2, one_mul]
  have hz_le : ∀ z : Z,
      (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ y : Y, G y z * S w y) ≤
        ∑ y : Y, G y z * M y := fun z =>
    (Finset.sup'_le_iff _ _).mpr fun w _ => Finset.sum_le_sum fun y _ =>
      mul_le_mul_of_nonneg_left (Finset.le_sup' (fun w' => S w' y) (Finset.mem_univ w)) ((hG y).1 z)
  have hpost_lhs : postGVuln μ (channelComp K G) g =
      ∑ z : Z, (Finset.univ : Finset W).sup' Finset.univ_nonempty
        (fun w => ∑ y : Y, G y z * S w y) := by
    unfold postGVuln
    refine Finset.sum_congr rfl fun z _ => ?_
    congr 1; funext w; exact hscore_rew z w
  constructor
  · intro hEq z
    rw [hpost_lhs, hpost_rhs] at hEq
    have hsum0 : ∑ z' : Z, (∑ y : Y, G y z' * M y -
        (Finset.univ : Finset W).sup' Finset.univ_nonempty (fun w => ∑ y : Y, G y z' * S w y)) = 0 := by
      rw [Finset.sum_sub_distrib, hEq, sub_self]
    have hall_z := (Finset.sum_eq_zero_iff_of_nonneg fun z' _ => sub_nonneg.mpr (hz_le z')).mp hsum0
    have hz_eq : (Finset.univ : Finset W).sup' Finset.univ_nonempty
        (fun w => ∑ y : Y, G y z * S w y) = ∑ y : Y, G y z * M y :=
      (sub_eq_zero.mp (hall_z z (Finset.mem_univ z))).symm
    obtain ⟨wStar, _, hwStar⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
      (fun w : W => ∑ y : Y, G y z * S w y)
    refine ⟨wStar, fun y hy_pos w => ?_⟩
    have hterm_le : ∀ y' : Y, G y' z * S wStar y' ≤ G y' z * M y' := fun y' =>
      mul_le_mul_of_nonneg_left (Finset.le_sup' (fun w' => S w' y') (Finset.mem_univ wStar))
        ((hG y').1 z)
    have hy_sum0 : ∑ y' : Y, (G y' z * M y' - G y' z * S wStar y') = 0 := by
      rw [Finset.sum_sub_distrib, ← hz_eq, hwStar, sub_self]
    have hall_y := (Finset.sum_eq_zero_iff_of_nonneg fun y' _ => sub_nonneg.mpr (hterm_le y')).mp hy_sum0
    have hy_eq : G y z * S wStar y = G y z * M y :=
      (sub_eq_zero.mp (hall_y y (Finset.mem_univ y))).symm
    have hMy : S wStar y = M y := mul_left_cancel₀ hy_pos.ne' hy_eq
    change S w y ≤ S wStar y
    rw [hMy]
    exact Finset.le_sup' (fun w' => S w' y) (Finset.mem_univ w)
  · intro hcommon
    rw [hpost_lhs, hpost_rhs]
    refine Finset.sum_congr rfl fun z _ => ?_
    refine le_antisymm (hz_le z) ?_
    obtain ⟨wStar, hwStar⟩ := hcommon z
    have hterm_eq : ∀ y : Y, G y z * M y = G y z * S wStar y := fun y => by
      rcases eq_or_lt_of_le ((hG y).1 z) with h0 | hpos
      · rw [← h0, zero_mul, zero_mul]
      · congr 1
        refine le_antisymm ?_ (Finset.le_sup' (fun w' => S w' y) (Finset.mem_univ wStar))
        exact (Finset.sup'_le_iff _ _).mpr fun w _ => hwStar y hpos w
    rw [Finset.sum_congr rfl (fun y _ => hterm_eq y)]
    exact Finset.le_sup' (fun w : W => ∑ y : Y, G y z * S w y) (Finset.mem_univ wStar)

/-- Helper: under `bayesGain`, `∑ x, μ x * K x y * bayesGain w x = μ w * K w y`. -/
private theorem sum_bayesGain_eq {X Y : Type*} [Fintype X] [DecidableEq X]
    (μ : X → ℝ) (K : X → Y → ℝ) (w : X) (y : Y) :
    (∑ x : X, μ x * K x y * bayesGain w x) = μ w * K w y := by
  unfold bayesGain
  rw [Finset.sum_eq_single w]
  · simp
  · intro x _ hxw; simp [Ne.symm hxw]
  · intro hnot; exact absurd (Finset.mem_univ w) hnot

/-- **Exact General-Channel Bayes QIF Sufficiency (`↔`, Stochastic Garbling):**
For ANY prior `μ`, ANY (possibly noisy) channel `K : X → Y → ℝ`, and ANY stochastic garbling
`G : Y → Z → ℝ`, posterior Bayes vulnerability is preserved (`V_1(μ, K * G) = V_1(μ, K)`)
**if and only if** every garbled output `z : Z` admits a single **common MAP secret** `w* : X`
simultaneously maximizing `μ w * K w y` over all `y` with `G y z > 0`! -/
theorem postGVuln_bayes_garbling_eq_iff_common_map
    {X Y Z : Type*} [Fintype X] [DecidableEq X] [Nonempty X] [Fintype Y] [Fintype Z]
    (μ : X → ℝ) (K : X → Y → ℝ) {G : Y → Z → ℝ} (hG : IsStochasticChannel G) :
    postGVuln μ (channelComp K G) bayesGain = postGVuln μ K bayesGain ↔
      ∀ z : Z, ∃ wStar : X, ∀ y : Y, 0 < G y z → ∀ w : X,
        μ w * K w y ≤ μ wStar * K wStar y := by
  rw [postGVuln_garbling_eq_iff_common_action μ K hG bayesGain]
  simp_rw [sum_bayesGain_eq]

/-- **Exact Deterministic-Quotient Noisy-Channel Bayes QIF Sufficiency (`↔`):**
Coarsening any (possibly noisy) channel `K : X → Y → ℝ` by `π : Y → Z` preserves posterior Bayes
vulnerability **if and only if** every fiber `π⁻¹(z)` shares a common MAP secret `w* : X`! -/
theorem postGVuln_bayes_detQuotient_eq_iff_common_map
    {X Y Z : Type*} [Fintype X] [DecidableEq X] [Nonempty X]
    [Fintype Y] [Fintype Z] [DecidableEq Z]
    (μ : X → ℝ) (K : X → Y → ℝ) (π : Y → Z) :
    postGVuln μ (channelComp K (detGarbling π)) bayesGain = postGVuln μ K bayesGain ↔
      ∀ z : Z, ∃ wStar : X, ∀ y : Y, π y = z → ∀ w : X,
        μ w * K w y ≤ μ wStar * K wStar y := by
  rw [postGVuln_bayes_garbling_eq_iff_common_map μ K (detGarbling_isStochasticChannel π)]
  have hpos_iff : ∀ (y : Y) (z : Z), 0 < detGarbling π y z ↔ π y = z := fun y z => by
    unfold detGarbling; split_ifs with h
    · exact ⟨fun _ => h, fun _ => by norm_num⟩
    · exact ⟨fun hlt => by linarith, fun heq => absurd heq h⟩
  simp_rw [hpos_iff]

/-- Explicit noisy binary-secret channel `K : Bool → Fin 3 → ℝ` whose outputs `0` and `1` have
strictly non-proportional posteriors (`2:1` vs `3:1`) yet share MAP secret `true`, while output `2`
has MAP secret `false`. -/
noncomputable def noisyMergeChannel (x : Bool) (y : Fin 3) : ℝ :=
  if x then
    if y = 0 then 1 / 2 else if y = 1 then 3 / 10 else 1 / 5
  else
    if y = 0 then 1 / 4 else if y = 1 then 1 / 10 else 13 / 20

theorem noisyMergeChannel_isStochasticChannel : IsStochasticChannel noisyMergeChannel := fun x =>
  ⟨fun y => by cases x <;> fin_cases y <;> simp [noisyMergeChannel] <;> norm_num,
   by cases x <;> rw [Fin.sum_univ_three] <;> simp [noisyMergeChannel] <;> norm_num⟩

/-- Outputs `0` and `1` of `noisyMergeChannel` have strictly non-proportional likelihood columns
(distinct Bayesian posteriors). -/
theorem noisyMergeChannel_cols_nonproportional :
    noisyMergeChannel true 0 * noisyMergeChannel false 1 ≠
      noisyMergeChannel false 0 * noisyMergeChannel true 1 := by
  norm_num [noisyMergeChannel]

/-- **Noisy-Channel Zero-Loss Merge Witness:**
Merging outputs `{0, 1}` of `noisyMergeChannel` (distinct posteriors, common MAP `true`) incurs
**exact zero** Bayes vulnerability loss under uniform prior `μ = 1/2`, strictly contrasting with
deterministic same-partition rigidity (`bayes_vulnerability_eq_iff_same_partition`)! -/
theorem noisyMerge_zero_bayes_loss :
    postGVuln (fun _ : Bool => (1 : ℝ) / 2)
      (channelComp noisyMergeChannel (detGarbling (fun y : Fin 3 => decide (y.val < 2))))
      bayesGain =
    postGVuln (fun _ : Bool => (1 : ℝ) / 2) noisyMergeChannel bayesGain := by
  rw [postGVuln_bayes_detQuotient_eq_iff_common_map]
  intro z
  cases z
  · refine ⟨false, fun y hy w => ?_⟩
    fin_cases y
    · simp at hy
    · simp at hy
    · cases w <;> norm_num [noisyMergeChannel]
  · refine ⟨true, fun y hy w => ?_⟩
    fin_cases y
    · cases w <;> norm_num [noisyMergeChannel]
    · cases w <;> norm_num [noisyMergeChannel]
    · simp at hy

/-- **Noisy-Channel Conflicting-MAP Strict Loss Witness:**
Merging outputs `{1, 2}` of `noisyMergeChannel` (distinct strict MAP secrets `true` vs `false`)
causes a **strict Bayes vulnerability drop**! -/
theorem noisyMerge_bad_strict_bayes_loss :
    postGVuln (fun _ : Bool => (1 : ℝ) / 2)
      (channelComp noisyMergeChannel (detGarbling (fun y : Fin 3 => decide (y.val = 0))))
      bayesGain <
    postGVuln (fun _ : Bool => (1 : ℝ) / 2) noisyMergeChannel bayesGain := by
  refine lt_of_le_of_ne (postGVuln_detQuotient_le _ _ _ _) fun hEq => ?_
  have hcomm := (postGVuln_bayes_detQuotient_eq_iff_common_map _ _ _).mp hEq false
  obtain ⟨wStar, hwStar⟩ := hcomm
  cases wStar
  · have h1 := hwStar 1 (by decide) true
    simp [noisyMergeChannel] at h1
    norm_num at h1
  · have h2 := hwStar 2 (by decide) false
    simp [noisyMergeChannel] at h2
    norm_num at h2

end UnifiedQIFAndNoisyBayesIff

end AtlasWhitebox.Emergence.ApproximateStochasticLumpabilityCE2
