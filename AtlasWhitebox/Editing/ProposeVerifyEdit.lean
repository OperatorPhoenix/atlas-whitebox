import Mathlib
import AtlasWhitebox.DecisionContracts.HypothesisBridge
import ExactNumerics.Policy.MonotonePolicyLattice
import AtlasWhitebox.DecisionContracts.ControlFlipLaw
import SequenceOptim.Foundations.CommitmentKinematics
import VerificationKernel.Kernel.Source.FarkasReduced

/-!
# End-to-End Certified "Propose → Verify → Edit" Composition

Machine-checked, `0 sorry` end-to-end composition of the complete three-stage certified neural
editing pipeline across five Wave-1 / Kernel pillars:
- **Stage 1 (`Propose → Verify`):** `AtlasWhitebox.DecisionContracts.HypothesisBridge` &
  `AtlasWhitebox.DecisionContracts.WorklistCover` (`A13Opus.LoopFinal`), hardened with the footprint-masked
  A15 firewall `maskedProposer V proposer K o := proposer (K ∩ V.fp o) o` that preserves `Local`
  and `Total` unconditionally against arbitrary adversarial external proposers.
- **Stage 2 (`Verify → Synthesize`):** Self-contained null-space Gram KKT synthesis (`A Δw ≥ τ`,
  `K0 Δw = 0`, minimum Euclidean norm `Δw ⬝ᵥ Δw = λ ⬝ᵥ τ`, strict uniqueness) paired with exact
  infeasibility certificates via `VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect`
  (Farkas dual ray) and `ExactNumerics.Policy.MonotonePolicyLattice.infeasible_of_replay_below_lo`
  (monotone constraint replay).
- **Stage 3 (`Edit → Certify Stability`):** Post-edit trajectory basin invariance via
  `SequenceOptim.Foundations.CommitmentKinematics.no_basin_flip_of_lipschitz_clearance` &
  `no_event_window_of_lipschitz_clearance` (fed directly by the dual-value edit norm
  `‖Δw‖₂ = √(λ ⬝ᵥ τ)`) AND fixed-fan decision stability via
  `AtlasWhitebox.DecisionContracts.ControlFlipLaw.no_flip_of_lt_flipRadius`.
- **End-to-End Soundness & Exhaustive Trichotomy:** Every run of `runPipeline` under an arbitrary
  external proposer halts in a mutually exclusive certified outcome (`refuted`, `refused`,
  `infeasibleWithCertificate`, or `appliedWithCertifiedMarginAndBasin` — collapsing to the exact
  3-way trichotomy when Stage 1 decides the obligation with zero pending refusal), never silently
  violating a target margin, preservation constraint, or stability envelope.
-/

namespace AtlasWhitebox.Editing.ProposeVerifyEdit

open scoped BigOperators
open A13Opus.LoopFinal
open A13Opus.AUD6
open AtlasWhitebox.DecisionContracts.HypothesisBridge
open ExactNumerics.Policy.MonotonePolicyLattice
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AtlasWhitebox.DecisionContracts.ControlFlipLaw
open SequenceOptim.Foundations.CommitmentKinematics
open VerificationKernel.Mechanics.Recovered.SourceConstraintSearch

/-! ## Stage 1: Masked-Oracle A15 Firewall (`Propose → Verify`) -/

section Stage1ProposeVerify

variable {O F X : Type*} [DecidableEq F] [Fintype F]

/-- Native worklist problem obtained from `V : NativeVerifier O F X` without any external proposer. -/
def nativeProblem (V : NativeVerifier O F X) : LProblem O F X where
  region := V.region
  size := V.size
  hsize := V.hsize
  Claim := V.Claim
  Fails := V.Fails
  cert := V.cert
  cert_sound := V.cert_sound
  honest := V.honest
  fp := V.fp
  R := V.R
  attempt := V.nativeAttempt

/-- **Footprint-masked external proposer (A15 Locality Firewall):**
restricts the untrusted proposer's view of knowledge `K` to `K ∩ V.fp o`, preventing any
adversarial proposer from breaking `Local` via facts outside `V.fp o`. -/
def maskedProposer (V : NativeVerifier O F X) (proposer : ExternalProposer O F) :
    ExternalProposer O F :=
  fun K o => proposer (K ∩ V.fp o) o

/-- Masked A15-compliant attempt. -/
noncomputable def maskedAttempt (V : NativeVerifier O F X) (proposer : ExternalProposer O F) :
    ∀ K o, LOutcome V.region V.size V.R V.Claim V.Fails K o :=
  guidedAttempt V (maskedProposer V proposer)

/-- Masked A15-compliant worklist problem. -/
noncomputable def maskedProblem (V : NativeVerifier O F X) (proposer : ExternalProposer O F) :
    LProblem O F X :=
  guidedProblem V (maskedProposer V proposer)

/-- Helper: inserting a fact outside `V.fp o` leaves `K ∩ V.fp o` unchanged. -/
theorem insert_inter_fp_eq (V : NativeVerifier O F X) (K : Finset F) (o : O) (f : F)
    (hf : f ∉ V.fp o) :
    insert f K ∩ V.fp o = K ∩ V.fp o := by
  ext x
  simp only [Finset.mem_inter, Finset.mem_insert]
  constructor
  · rintro ⟨rfl | hxK, hxfp⟩
    · exact absurd hxfp hf
    · exact ⟨hxK, hxfp⟩
  · rintro ⟨hxK, hxfp⟩
    exact ⟨Or.inr hxK, hxfp⟩

/-- **Unconditional Locality Preservation:**
If the native verifier is `Local`, then `maskedProblem V proposer` is `Local` for EVERY
external proposer `proposer` (including arbitrary adversarial proposers). -/
theorem maskedProblem_local (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) :
    Local (maskedProblem V proposer) := by
  intro K o f hf href
  have hfp : insert f K ∩ V.fp o = K ∩ V.fp o := insert_inter_fp_eq V K o f hf
  have hmp : maskedProposer V proposer (insert f K) o = maskedProposer V proposer K o := by
    unfold maskedProposer
    rw [hfp]
  change IsRefuse (guidedAttempt V (maskedProposer V proposer) K o) at href
  change IsRefuse (guidedAttempt V (maskedProposer V proposer) (insert f K) o)
  unfold guidedAttempt at href ⊢
  rw [hmp]
  cases hprop : maskedProposer V proposer K o with
  | none =>
    rw [hprop] at href
    exact hloc K o f hf href
  | some ch =>
    rw [hprop] at href
    dsimp only at href ⊢
    by_cases hadm : AdmissibleSplit V.region V.size V.Claim o ch
    · simp only [dif_pos hadm] at href
      exact absurd href (by simp [IsRefuse])
    · simp only [dif_neg hadm] at href ⊢
      exact hloc K o f hf href

/-- **Unconditional Totality Preservation:**
If `V.nativeAttempt` never exhausts, then `maskedAttempt V proposer` never exhausts for ANY
external proposer `proposer`. -/
theorem maskedProblem_total (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o)) :
    ∀ K o, ¬ IsExhaust (maskedAttempt V proposer K o) := by
  intro K o
  unfold maskedAttempt guidedAttempt
  cases maskedProposer V proposer K o with
  | none => exact htot K o
  | some ch =>
    dsimp only
    split_ifs
    · simp [IsExhaust]
    · exact htot K o

/-- **Stage-1 Verified Outcome** extracted directly from executing `lrun (maskedProblem V proposer) K [o] []`. -/
inductive Stage1Outcome (V : NativeVerifier O F X) (o : O) where
  | certified (hclaim : ∀ x ∈ V.region o, V.Claim o x)
  | refuted (e : Σ o' : O, LResult V.region V.Claim o')
      (y : X) (hy : y ∈ V.region e.1) (hn : ¬ V.Claim e.1 y)
  | refused (o' : O) (K_final : Finset F) (hnotcert : ¬ V.cert K_final o')

/-- Execute Stage 1 (`lrun (maskedProblem V proposer) K [o] []`) and extract its certified outcome
genuinely from the worklist output via `typed_closure`. -/
noncomputable def runStage1 (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O) : Stage1Outcome V o := by
  classical
  let P := maskedProblem V proposer
  let res := lrun P K [o] []
  by_cases href : ∃ e ∈ res.2.1, ∃ y hy hn, e.2 = LResult.refuted y hy hn
  · let e := Classical.choose href
    have he := Classical.choose_spec href
    let y := Classical.choose he.2
    have hy_ex := Classical.choose_spec he.2
    let hy := Classical.choose hy_ex
    have hn_ex := Classical.choose_spec hy_ex
    let hn := Classical.choose hn_ex
    exact Stage1Outcome.refuted e y hy hn
  · by_cases hpend : ∃ o' ∈ res.2.2.1, ¬ V.cert res.1 o'
    · let o' := Classical.choose hpend
      have ho' := Classical.choose_spec hpend
      exact Stage1Outcome.refused o' res.1 ho'.2
    · refine Stage1Outcome.certified ?_
      intro x hx
      have hclo := typed_closure P (maskedProblem_local V proposer hloc)
        (maskedProblem_total V proposer htot) K [o] o (List.mem_cons_self ..) x hx
      rcases hclo with ⟨e, he, hxe, htr, l, hc, hdis⟩ | ⟨e, he, _, y, hy, hn, hre⟩ |
          ⟨o', ho', _, _, _, hnc⟩
      · exact htr (hc x hxe)
      · exact absurd ⟨e, he, y, hy, hn, hre⟩ href
      · exact absurd ⟨o', ho', hnc⟩ hpend

/-- **Stage-1 Refutation Permanence:**
Any `Stage1Outcome.refuted e y hy hn` permanently blocks certification of `e.1` under EVERY
future knowledge base `K'`. -/
theorem stage1_refuted_permanent (V : NativeVerifier O F X)
    (e : Σ o' : O, LResult V.region V.Claim o') (y : X) (hy : y ∈ V.region e.1)
    (hn : ¬ V.Claim e.1 y) (K' : Finset F) :
    ¬ V.cert K' e.1 := fun hcert => hn (V.cert_sound K' e.1 hcert y hy)

/-- **Stage-1 Deciding-Verifier Dichotomy:**
When `lrun (maskedProblem V proposer) K [o] []` leaves no pending refusals, `runStage1` never
returns `.refused`: it emits either `.certified` or `.refuted`. -/
theorem runStage1_no_refusal_of_empty_pending (V : NativeVerifier O F X)
    (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O)
    (hnp : (lrun (maskedProblem V proposer) K [o] []).2.2.1 = []) :
    (∃ hclaim, runStage1 V proposer hloc htot K o = Stage1Outcome.certified hclaim) ∨
      (∃ e y hy hn, runStage1 V proposer hloc htot K o = Stage1Outcome.refuted e y hy hn) := by
  cases h : runStage1 V proposer hloc htot K o with
  | certified hclaim => exact Or.inl ⟨hclaim, rfl⟩
  | refuted e y hy hn => exact Or.inr ⟨e, y, hy, hn, rfl⟩
  | refused o' K_final hnc =>
    exfalso
    classical
    unfold runStage1 at h
    dsimp only at h
    split_ifs at h with href hpend
    rcases hpend with ⟨o'', ho'', _⟩
    rw [hnp] at ho''
    cases ho''

end Stage1ProposeVerify

/-! ## Stage 2: Null-Space Gram KKT Synthesis & Dual Infeasibility Certificates -/

section Stage2Synthesis

/-- Valid zero-leakage target edit: meets every target margin floor `τ j ≤ (A w) j`
while annihilating the preservation matrix `K0 w = 0`. -/
def ValidEdit {p m d : ℕ} (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (w : Fin d → ℝ) : Prop :=
  (∀ j : Fin p, τ j ≤ A.mulVec w j) ∧ K0.mulVec w = 0

/-- Exact null-space KKT optimality certificate for an edit `w : Fin d → ℝ` with dual
multipliers `(lam, μ)`. -/
structure NullSpaceKKTCert {p m d : ℕ} (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (w : Fin d → ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ) : Prop where
  feas : ValidEdit A τ K0 w
  lam_nonneg : ∀ j : Fin p, 0 ≤ lam j
  stationarity : w = Matrix.vecMul lam A + Matrix.vecMul μ K0
  comp_slack : ∀ j : Fin p, lam j * (A.mulVec w j - τ j) = 0

/-- Exact Farkas null-space infeasibility certificate `(lam, μ)`. -/
structure FarkasNullSpaceCert {p m d : ℕ} (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ) : Prop where
  lam_nonneg : ∀ j : Fin p, 0 ≤ lam j
  dual_zero : Matrix.vecMul lam A + Matrix.vecMul μ K0 = 0
  dual_pos : 0 < lam ⬝ᵥ τ

/-- Exact monotone policy-lattice replay infeasibility certificate (`MonotonePolicyLattice`). -/
structure MonotoneReplayInfeasibleCert {q : ℕ} (E : List (MonotoneEdge q))
    (lo hi : Fin q → ℤ) where
  trace : List (MonotoneEdge q)
  trace_sub : ∀ e ∈ trace, e ∈ E
  viol_idx : Fin q
  viol : replayTrace trace hi viol_idx < lo viol_idx

/-- Unified Stage-2 infeasibility certificate (either Farkas null-space conflict or
monotone-lattice replay below `lo`). -/
inductive InfeasibilityCert {p m d q : ℕ} (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ) where
  | farkas (lam : Fin p → ℝ) (μ : Fin m → ℝ) (cert : FarkasNullSpaceCert A τ K0 lam μ)
  | monotoneReplay (cert : MonotoneReplayInfeasibleCert E lo hi)

/-- Inner product of a dual-stationary vector `w = Aᵀ lam + K0ᵀ μ` with any zero-leakage vector `u`. -/
theorem stationary_dot_zero_leakage {p m d : ℕ} (A : Matrix (Fin p) (Fin d) ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (w u : Fin d → ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ)
    (hstat : w = Matrix.vecMul lam A + Matrix.vecMul μ K0) (hK0 : K0.mulVec u = 0) :
    w ⬝ᵥ u = lam ⬝ᵥ A.mulVec u := by
  rw [hstat, add_dotProduct, ← Matrix.dotProduct_mulVec, ← Matrix.dotProduct_mulVec, hK0,
    dotProduct_zero, add_zero]

/-- **Dual Value Identity (`w ⬝ᵥ w = lam ⬝ᵥ τ`):**
Every KKT-certified null-space edit has squared Euclidean norm identically equal to `lam ⬝ᵥ τ`. -/
theorem kkt_norm_sq_eq_dual_val {p m d : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {w : Fin d → ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : NullSpaceKKTCert A τ K0 w lam μ) :
    w ⬝ᵥ w = lam ⬝ᵥ τ := by
  rw [stationary_dot_zero_leakage A K0 w w lam μ hcert.stationarity hcert.feas.2]
  unfold dotProduct
  refine Finset.sum_congr rfl fun j _ => ?_
  have hc := hcert.comp_slack j
  linarith

/-- **Exact Pythagorean Surplus Identity:**
For every feasible zero-leakage edit `u`,
`u ⬝ᵥ u = w ⬝ᵥ w + (u - w) ⬝ᵥ (u - w) + 2 * (lam ⬝ᵥ (A.mulVec u - τ))`. -/
theorem kkt_pythagorean_surplus {p m d : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {w u : Fin d → ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : NullSpaceKKTCert A τ K0 w lam μ) (hu : ValidEdit A τ K0 u) :
    u ⬝ᵥ u = w ⬝ᵥ w + (u - w) ⬝ᵥ (u - w) + 2 * (lam ⬝ᵥ (A.mulVec u - τ)) := by
  have hwu : w ⬝ᵥ u = lam ⬝ᵥ A.mulVec u :=
    stationary_dot_zero_leakage A K0 w u lam μ hcert.stationarity hu.2
  have hww : w ⬝ᵥ w = lam ⬝ᵥ τ := kkt_norm_sq_eq_dual_val hcert
  have hdiff : (u - w) ⬝ᵥ (u - w) = u ⬝ᵥ u - 2 * (w ⬝ᵥ u) + w ⬝ᵥ w := by
    unfold dotProduct
    have hterm : ∀ i : Fin d, (u i - w i) * (u i - w i) =
        u i * u i - 2 * (w i * u i) + w i * w i := fun i => by ring
    simp_rw [Pi.sub_apply, hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hdual : lam ⬝ᵥ (A.mulVec u - τ) = lam ⬝ᵥ A.mulVec u - lam ⬝ᵥ τ := dotProduct_sub lam _ _
  linarith

/-- **Global Minimum Euclidean Norm & Strict Uniqueness of KKT-Certified Edits:**
Any KKT-certified null-space edit achieves the unique minimum squared Euclidean norm among
all valid zero-leakage edits meeting `A u ≥ τ`. -/
theorem kkt_min_norm_and_unique {p m d : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {w u : Fin d → ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : NullSpaceKKTCert A τ K0 w lam μ) (hu : ValidEdit A τ K0 u) :
    w ⬝ᵥ w ≤ u ⬝ᵥ u ∧ (u ⬝ᵥ u = w ⬝ᵥ w → u = w) := by
  have hpyth := kkt_pythagorean_surplus hcert hu
  have hsq_nonneg : 0 ≤ (u - w) ⬝ᵥ (u - w) := by
    unfold dotProduct
    exact Finset.sum_nonneg fun i _ => mul_self_nonneg (u i - w i)
  have hdual_nonneg : 0 ≤ lam ⬝ᵥ (A.mulVec u - τ) := by
    unfold dotProduct
    exact Finset.sum_nonneg fun j _ =>
      mul_nonneg (hcert.lam_nonneg j) (sub_nonneg.mpr (hu.1 j))
  refine ⟨by linarith, fun heq => ?_⟩
  have hzero : (u - w) ⬝ᵥ (u - w) = 0 := by linarith
  have hcoord : ∀ i : Fin d, (u i - w i) * (u i - w i) = 0 := fun i =>
    (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => mul_self_nonneg (u k - w k))).mp hzero i
      (Finset.mem_univ i)
  funext i
  have hi := mul_self_eq_zero.mp (hcoord i)
  exact sub_eq_zero.mp hi

/-- Helper: splitting a real number into positive and negative parts `max x 0 - max (-x) 0 = x`. -/
private theorem max_zero_sub_max_neg_zero (x : ℝ) : max x 0 - max (-x) 0 = x := by
  rcases le_total 0 x with hx | hx
  · rw [max_eq_left hx, max_eq_right (neg_nonpos.mpr hx), sub_zero]
  · rw [max_eq_right hx, max_eq_left (neg_nonneg.mpr hx), zero_sub, neg_neg]

/-- **Null-Space Farkas Infeasibility Theorem (directly via `FarkasReduced.farkas_rect`):**
If `(lam, μ)` satisfies `lam ≥ 0`, `Aᵀ lam + K0ᵀ μ = 0`, and `lam ⬝ᵥ τ > 0`, then NO
zero-leakage edit `w` satisfies `A w ≥ τ` and `K0 w = 0`. -/
theorem farkas_nullSpace_infeasible {p m d : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : FarkasNullSpaceCert A τ K0 lam μ) :
    ¬ ∃ w : Fin d → ℝ, ValidEdit A τ K0 w := by
  let G : Matrix (Fin (p + (m + m))) (Fin d) ℝ :=
    Fin.addCases A (Fin.addCases K0 (-K0))
  let bvec : Fin (p + (m + m)) → ℝ :=
    Fin.addCases (-τ) (Fin.addCases (0 : Fin m → ℝ) (0 : Fin m → ℝ))
  let wts : Fin (p + (m + m)) → ℝ :=
    Fin.addCases lam (Fin.addCases (fun i => max (μ i) 0) (fun i => max (-(μ i)) 0))
  have hpos : ∀ k : Fin (p + (m + m)), 0 ≤ wts k := by
    intro k
    refine Fin.addCases (fun j => ?_) (Fin.addCases (fun i => ?_) (fun i => ?_)) k
    · simp only [wts, Fin.addCases_left]; exact hcert.lam_nonneg j
    · simp only [wts, Fin.addCases_right, Fin.addCases_left]; exact le_max_right _ _
    · simp only [wts, Fin.addCases_right]; exact le_max_right _ _
  have hker : Matrix.vecMul wts G = 0 := by
    funext col
    simp only [Matrix.vecMul, dotProduct, Fin.sum_univ_add, wts, G, Fin.addCases_left,
      Fin.addCases_right, Matrix.neg_apply, Pi.zero_apply]
    have hKsum :
        (∑ i : Fin m, max (μ i) 0 * K0 i col) + ∑ i : Fin m, max (-(μ i)) 0 * (-K0 i col) =
          ∑ i : Fin m, μ i * K0 i col := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hsplit := max_zero_sub_max_neg_zero (μ i)
      calc
        max (μ i) 0 * K0 i col + max (-(μ i)) 0 * (-K0 i col)
          = (max (μ i) 0 - max (-(μ i)) 0) * K0 i col := by ring
        _ = μ i * K0 i col := by rw [hsplit]
    rw [hKsum]
    have hzero := congrFun hcert.dual_zero col
    simpa only [Pi.add_apply, Pi.zero_apply, Matrix.vecMul, dotProduct] using hzero
  have hneg : wts ⬝ᵥ bvec < 0 := by
    simp only [dotProduct, Fin.sum_univ_add, wts, bvec, Fin.addCases_left, Fin.addCases_right,
      Pi.zero_apply, mul_zero, Finset.sum_const_zero, add_zero, Pi.neg_apply, mul_neg,
      Finset.sum_neg_distrib]
    exact neg_lt_zero.mpr hcert.dual_pos
  have hno := farkas_rect (p + (m + m)) d G bvec wts hpos hker hneg
  rintro ⟨w, htarget, hpres⟩
  apply hno
  refine ⟨w, fun k => ?_⟩
  refine Fin.addCases (fun j => ?_) (Fin.addCases (fun i => ?_) (fun i => ?_)) k
  · have hrow : G.mulVec w (Fin.castAdd (m + m) j) = A.mulVec w j := by
      simp only [Matrix.mulVec, dotProduct, G, Fin.addCases_left]
    simp only [hrow, bvec, Fin.addCases_left, Pi.neg_apply]
    linarith [htarget j]
  · have hrow : G.mulVec w (Fin.natAdd p (Fin.castAdd m i)) = K0.mulVec w i := by
      simp only [Matrix.mulVec, dotProduct, G, Fin.addCases_right, Fin.addCases_left]
    have hi : K0.mulVec w i = 0 := congrFun hpres i
    simp only [hrow, hi, bvec, Fin.addCases_right, Fin.addCases_left, Pi.zero_apply, add_zero, le_rfl]
  · have hrow : G.mulVec w (Fin.natAdd p (Fin.natAdd m i)) = -(K0.mulVec w i) := by
      simp only [Matrix.mulVec, dotProduct, G, Fin.addCases_right, Matrix.neg_apply, neg_mul,
        Finset.sum_neg_distrib]
    have hi : K0.mulVec w i = 0 := congrFun hpres i
    simp only [hrow, hi, neg_zero, bvec, Fin.addCases_right, Pi.zero_apply, add_zero, le_rfl]

/-- **Unified Stage-2 Infeasibility Soundness:**
Every `InfeasibilityCert` genuinely certifies either nonexistence of any valid zero-leakage
edit (via `farkas_rect`) or nonexistence of any monotone box solution (via
`MonotonePolicyLattice.infeasible_of_replay_below_lo`). -/
theorem infeasibilityCert_sound {p m d q : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {E : List (MonotoneEdge q)} {lo hi : Fin q → ℤ}
    (cert : InfeasibilityCert A τ K0 E lo hi) :
    (¬ ∃ w : Fin d → ℝ, ValidEdit A τ K0 w) ∨ (¬ ∃ r : Fin q → ℤ, Feasible E lo hi r) := by
  cases cert with
  | farkas _ _ hfc => exact Or.inl (farkas_nullSpace_infeasible hfc)
  | monotoneReplay hmc =>
    exact Or.inr (infeasible_of_replay_below_lo E lo hi hmc.trace hmc.trace_sub hmc.viol_idx hmc.viol)

/-- Mutual exclusivity: no problem simultaneously admits a valid edit + feasible monotone rank
vector AND an `InfeasibilityCert`. -/
theorem validEdit_and_infeasibilityCert_exclusive {p m d q : ℕ}
    {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ} {K0 : Matrix (Fin m) (Fin d) ℝ}
    {E : List (MonotoneEdge q)} {lo hi : Fin q → ℤ}
    (w : Fin d → ℝ) (hw : ValidEdit A τ K0 w) (r : Fin q → ℤ) (hr : Feasible E lo hi r)
    (cert : InfeasibilityCert A τ K0 E lo hi) : False := by
  rcases infeasibilityCert_sound cert with hnoW | hnoR
  · exact hnoW ⟨w, hw⟩
  · exact hnoR ⟨r, hr⟩

end Stage2Synthesis

/-! ## Stage 3: Post-Edit Basin & Fixed-Fan Control Stability -/

section Stage3Stability

/-- Euclidean norm of a KKT-certified edit equals `√(lam ⬝ᵥ τ)`. -/
theorem kkt_euclidean_norm_eq_sqrt_dual {p m d : ℕ} {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ}
    {K0 : Matrix (Fin m) (Fin d) ℝ} {w : Fin d → ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : NullSpaceKKTCert A τ K0 w lam μ) :
    ‖WithLp.toLp 2 w‖ = Real.sqrt (lam ⬝ᵥ τ) := by
  have hsq : ‖WithLp.toLp 2 w‖ ^ 2 = lam ⬝ᵥ τ := by
    rw [EuclideanSpace.norm_sq_eq, ← kkt_norm_sq_eq_dual_val hcert]
    unfold dotProduct
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [Real.norm_eq_abs, sq]
  rw [← hsq, Real.sqrt_sq (norm_nonneg _)]

/-- **Stage-3 Lipschitz Basin-Preservation Bridge (`CommitmentKinematics`):**
For any KKT-certified null-space edit `w` applied at `t = 0` (`z' 0 - z 0 = toLp 2 w`),
whenever the dual-value edit norm `√(lam ⬝ᵥ τ)` stays strictly inside the Lipschitz trajectory
clearance `|obs (z t) - θ|` across `[0, T]`, the edited trajectory `z'` preserves the exact
basin label of `z` at every `t ≤ T` AND preserves `NoEventOnWindow`. -/
theorem certified_edit_preserves_basin_lipschitz {p m d : ℕ} {B : Type*}
    {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ} {K0 : Matrix (Fin m) (Fin d) ℝ}
    {w : Fin d → ℝ} {lam : Fin p → ℝ} {μ : Fin m → ℝ}
    (hcert : NullSpaceKKTCert A τ K0 w lam μ)
    (F : ℕ → B → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (b b' : ℕ → B) (z z' : ℕ → EuclideanSpace ℝ (Fin d))
    (obs : EuclideanSpace ℝ (Fin d) → ℝ) (L K θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hinit : z' 0 - z 0 = WithLp.toLp 2 w)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v, |obs u - obs v| ≤ K * ‖u - v‖)
    (hclear : ∀ t ≤ T, K * L ^ t * Real.sqrt (lam ⬝ᵥ τ) < |obs (z t) - θ|) :
    (∀ t ≤ T, (θ ≤ obs (z' t) ↔ θ ≤ obs (z t))) ∧
      (NoEventOnWindow (fun t => obs (z t)) θ 0 (T + 1) →
        NoEventOnWindow (fun t => obs (z' t)) θ 0 (T + 1)) := by
  have hclear' : ∀ t ≤ T, K * L ^ t * ‖z' 0 - z 0‖ < |obs (z t) - θ| := by
    intro t ht
    rw [hinit, kkt_euclidean_norm_eq_sqrt_dual hcert]
    exact hclear t ht
  exact ⟨no_basin_flip_of_lipschitz_clearance F b b' z z' obs L K θ T hL hK hz hz' hcfg hFlip
      hmlip hclear',
    no_event_window_of_lipschitz_clearance F b b' z z' obs L K θ T hL hK hz hz' hcfg hFlip
      hmlip hclear'⟩

/-- **Stage-3 Fixed-Fan Control-Flip Bridge (`ControlFlipLaw`):**
Whenever a post-edit target margin `0 < τ j ≤ fanMargin s f_post` is certified by `ValidEdit`,
every coordinatewise-relative fan perturbation at radius `ε < flipRadius s f_post` strictly
preserves positive decision sign. -/
theorem certified_edit_preserves_control_fan {ι : Type*} {p m d : ℕ}
    {A : Matrix (Fin p) (Fin d) ℝ} {τ : Fin p → ℝ} {K0 : Matrix (Fin m) (Fin d) ℝ}
    {w : Fin d → ℝ} (hw : ValidEdit A τ K0 w)
    (j : Fin p) (hτ : 0 < τ j)
    (s : Finset ι) (f_post : ι → ℝ) (hfan : A.mulVec w j ≤ fanMargin s f_post)
    {ε : ℝ} (hε : ε < flipRadius s f_post) :
    ∀ δ : ι → ℝ, AdmissibleRel s f_post ε δ →
      0 < fanMargin s (fun i => f_post i + δ i) := by
  have hM : 0 < fanMargin s f_post := lt_of_lt_of_le (lt_of_lt_of_le hτ (hw.1 j)) hfan
  intro δ hadm
  exact no_flip_of_lt_flipRadius hM hε hadm

end Stage3Stability

/-! ## Section 4: End-to-End 3-Stage Pipeline (`Propose → Verify → Edit`) -/

section EndToEndPipeline

variable {O F X : Type*} [DecidableEq F] [Fintype F]

/-- Typed output of Stage-2 synthesis (either a certified infeasibility witness or a
KKT-certified minimum-norm zero-leakage edit paired with a feasible monotone rank policy). -/
inductive SynthesisOutcome {p m d q : ℕ} (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ)
    (K0 : Matrix (Fin m) (Fin d) ℝ) (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ) where
  | infeasible (cert : InfeasibilityCert A τ K0 E lo hi)
  | certifiedEdit (Δw : Fin d → ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ)
      (kkt : NullSpaceKKTCert A τ K0 Δw lam μ)
      (r : Fin q → ℤ) (hmon : Feasible E lo hi r)

/-- Exhaustive certified outcomes of the full 3-stage `Propose → Verify → Edit` pipeline. -/
inductive PipelineOutcome {p m d q : ℕ} (V : NativeVerifier O F X) (o : O)
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ) where
  | refuted (e : Σ o' : O, LResult V.region V.Claim o')
      (y : X) (hy : y ∈ V.region e.1) (hn : ¬ V.Claim e.1 y)
  | refused (o' : O) (K_final : Finset F) (hnotcert : ¬ V.cert K_final o')
  | infeasibleWithCertificate
      (hclaim : ∀ x ∈ V.region o, V.Claim o x)
      (cert : InfeasibilityCert A τ K0 E lo hi)
  | appliedWithCertifiedMarginAndBasin
      (hclaim : ∀ x ∈ V.region o, V.Claim o x)
      (Δw : Fin d → ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ)
      (kkt : NullSpaceKKTCert A τ K0 Δw lam μ)
      (r : Fin q → ℤ) (hmon : Feasible E lo hi r)

/-- **Complete 3-Stage Certified Pipeline (`Propose → Verify → Edit`):**
Stage 1 runs the footprint-masked A15 worklist verifier `runStage1`; ONLY upon native discharge
of `V.Claim o` across `V.region o` does Stage 2's synthesis outcome proceed to either an exact
infeasibility certificate or a KKT-certified zero-leakage edit. -/
noncomputable def runPipeline {p m d q : ℕ}
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O)
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ)
    (syn : SynthesisOutcome A τ K0 E lo hi) :
    PipelineOutcome V o A τ K0 E lo hi :=
  match runStage1 V proposer hloc htot K o with
  | .refuted e y hy hn => PipelineOutcome.refuted e y hy hn
  | .refused o' K_final hnc => PipelineOutcome.refused o' K_final hnc
  | .certified hclaim =>
    match syn with
    | .infeasible cert => PipelineOutcome.infeasibleWithCertificate hclaim cert
    | .certifiedEdit Δw lam μ kkt r hmon =>
      PipelineOutcome.appliedWithCertifiedMarginAndBasin hclaim Δw lam μ kkt r hmon

/-- **End-to-End Soundness Invariant (No Silent Violation under Arbitrary External Proposers):**
Every outcome returned by `runPipeline` carries a machine-checked certificate:
- `.refuted`: permanent non-certifiability `∀ K', ¬ V.cert K' e.1`;
- `.refused`: honest refusal `¬ V.cert K_final o'`;
- `.infeasibleWithCertificate`: native verification of `o` PLUS nonexistence of a valid edit or
  monotone feasible policy;
- `.appliedWithCertifiedMarginAndBasin`: native verification of `o` PLUS exact target margins,
  exact zero preservation leakage `K0 Δw = 0`, global minimum Euclidean norm `Δw ⬝ᵥ Δw = lam ⬝ᵥ τ`
  with strict uniqueness, and monotone box feasibility. -/
theorem pipeline_never_silent_violation {p m d q : ℕ}
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O)
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ)
    (syn : SynthesisOutcome A τ K0 E lo hi) :
    match runPipeline V proposer hloc htot K o A τ K0 E lo hi syn with
    | .refuted e _ _ _ => ∀ K' : Finset F, ¬ V.cert K' e.1
    | .refused o' K_final _ => ¬ V.cert K_final o'
    | .infeasibleWithCertificate _ _ =>
        (∀ x ∈ V.region o, V.Claim o x) ∧
        ((¬ ∃ w : Fin d → ℝ, ValidEdit A τ K0 w) ∨ (¬ ∃ r : Fin q → ℤ, Feasible E lo hi r))
    | .appliedWithCertifiedMarginAndBasin _ Δw lam _ _ r _ =>
        (∀ x ∈ V.region o, V.Claim o x) ∧
        ValidEdit A τ K0 Δw ∧
        Δw ⬝ᵥ Δw = lam ⬝ᵥ τ ∧
        (∀ w : Fin d → ℝ, ValidEdit A τ K0 w → Δw ⬝ᵥ Δw ≤ w ⬝ᵥ w ∧ (w ⬝ᵥ w = Δw ⬝ᵥ Δw → w = Δw)) ∧
        Feasible E lo hi r := by
  unfold runPipeline
  cases runStage1 V proposer hloc htot K o with
  | refuted e y hy hn =>
    exact stage1_refuted_permanent V e y hy hn
  | refused o' K_final hnc =>
    exact hnc
  | certified hclaim =>
    cases syn with
    | infeasible cert =>
      exact ⟨hclaim, infeasibilityCert_sound cert⟩
    | certifiedEdit Δw lam μ kkt r hmon =>
      exact ⟨hclaim, kkt.feas, kkt_norm_sq_eq_dual_val kkt,
        fun w hw => kkt_min_norm_and_unique kkt hw, hmon⟩

/-- **Exact 3-Way Closed Trichotomy:**
Whenever Stage 1 decides obligation `o` without pending refusal
(`(lrun (maskedProblem V proposer) K [o] []).2.2.1 = []`), `runPipeline` ALWAYS terminates in
exactly one of the 3 mutually exclusive certified outcomes:
`Refuted | InfeasibleWithCertificate | AppliedWithCertifiedMarginAndBasin`. -/
theorem pipeline_closed_trichotomy {p m d q : ℕ}
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O)
    (hnp : (lrun (maskedProblem V proposer) K [o] []).2.2.1 = [])
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ)
    (syn : SynthesisOutcome A τ K0 E lo hi) :
    (∃ e y hy hn, runPipeline V proposer hloc htot K o A τ K0 E lo hi syn =
        PipelineOutcome.refuted e y hy hn) ∨
      (∃ hclaim cert, runPipeline V proposer hloc htot K o A τ K0 E lo hi syn =
        PipelineOutcome.infeasibleWithCertificate hclaim cert) ∨
      (∃ hclaim Δw lam μ kkt r hmon, runPipeline V proposer hloc htot K o A τ K0 E lo hi syn =
        PipelineOutcome.appliedWithCertifiedMarginAndBasin hclaim Δw lam μ kkt r hmon) := by
  unfold runPipeline
  rcases runStage1_no_refusal_of_empty_pending V proposer hloc htot K o hnp with
      ⟨hclaim, hcert⟩ | ⟨e, y, hy, hn, href⟩
  · rw [hcert]
    cases syn with
    | infeasible cert => exact Or.inr (Or.inl ⟨hclaim, cert, rfl⟩)
    | certifiedEdit Δw lam μ kkt r hmon =>
      exact Or.inr (Or.inr ⟨hclaim, Δw, lam, μ, kkt, r, hmon, rfl⟩)
  · rw [href]
    exact Or.inl ⟨e, y, hy, hn, rfl⟩

/-- **Mutual Exclusivity of Certified Outcomes:**
1. A verified obligation (`∀ x ∈ V.region o, V.Claim o x`) can NEVER carry a refutation witness on `o`.
2. An applied edit (`ValidEdit` + `Feasible`) can NEVER coexist with any `InfeasibilityCert`. -/
theorem pipeline_outcomes_mutually_exclusive {p m d q : ℕ}
    (V : NativeVerifier O F X) (o : O)
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ) :
    (¬ ((∀ x ∈ V.region o, V.Claim o x) ∧ ∃ y ∈ V.region o, ¬ V.Claim o y)) ∧
      (¬ ((∃ w : Fin d → ℝ, ValidEdit A τ K0 w) ∧ (∃ r : Fin q → ℤ, Feasible E lo hi r) ∧
        Nonempty (InfeasibilityCert A τ K0 E lo hi))) := by
  refine ⟨?_, ?_⟩
  · rintro ⟨hall, y, hy, hny⟩
    exact hny (hall y hy)
  · rintro ⟨⟨w, hw⟩, ⟨r, hr⟩, ⟨cert⟩⟩
    exact validEdit_and_infeasibilityCert_exclusive w hw r hr cert

/-- **Full Post-Edit Stability Package for an Applied Pipeline Run:**
Whenever `runPipeline` outputs `.appliedWithCertifiedMarginAndBasin`, the synthesized edit `Δw`
simultaneously satisfies:
1. A15 native verification (`∀ x ∈ V.region o, V.Claim o x`),
2. Exact target margins (`∀ j, τ j ≤ A.mulVec Δw j`) & zero preservation leakage (`K0.mulVec Δw = 0`),
3. Minimum Euclidean norm (`Δw ⬝ᵥ Δw = lam ⬝ᵥ τ`, strictly unique),
4. Exact Lipschitz basin & no-event-window stability across `[0, T]` (`CommitmentKinematics`), AND
5. Exact fixed-fan control-flip stability for all admissible relative perturbations `ε < r*`
   (`ControlFlipLaw`). -/
theorem pipeline_applied_full_stability_package {p m d q : ℕ} {B ι : Type*}
    (V : NativeVerifier O F X) (proposer : ExternalProposer O F)
    (hloc : Local (nativeProblem V)) (htot : ∀ K o, ¬ IsExhaust (V.nativeAttempt K o))
    (K : Finset F) (o : O)
    (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) (K0 : Matrix (Fin m) (Fin d) ℝ)
    (E : List (MonotoneEdge q)) (lo hi : Fin q → ℤ)
    (syn : SynthesisOutcome A τ K0 E lo hi)
    (hclaim : ∀ x ∈ V.region o, V.Claim o x)
    (Δw : Fin d → ℝ) (lam : Fin p → ℝ) (μ : Fin m → ℝ)
    (kkt : NullSpaceKKTCert A τ K0 Δw lam μ)
    (r : Fin q → ℤ) (hmon : Feasible E lo hi r)
    (hrun : runPipeline V proposer hloc htot K o A τ K0 E lo hi syn =
      PipelineOutcome.appliedWithCertifiedMarginAndBasin hclaim Δw lam μ kkt r hmon)
    -- Stage 3a: Lipschitz trajectory stability inputs
    (F_dyn : ℕ → B → EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (b b' : ℕ → B) (z z' : ℕ → EuclideanSpace ℝ (Fin d))
    (obs : EuclideanSpace ℝ (Fin d) → ℝ) (L K_m θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K_m)
    (hinit : z' 0 - z 0 = WithLp.toLp 2 Δw)
    (hz : ∀ t < T, z (t + 1) = F_dyn t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F_dyn t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v, ‖F_dyn t (b t) u - F_dyn t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v, |obs u - obs v| ≤ K_m * ‖u - v‖)
    (hclear : ∀ t ≤ T, K_m * L ^ t * Real.sqrt (lam ⬝ᵥ τ) < |obs (z t) - θ|)
    -- Stage 3b: Fixed-fan control-flip inputs
    (j : Fin p) (hτ : 0 < τ j)
    (s : Finset ι) (f_post : ι → ℝ) (hfan : A.mulVec Δw j ≤ fanMargin s f_post)
    {ε : ℝ} (hε : ε < flipRadius s f_post) :
    (∀ x ∈ V.region o, V.Claim o x) ∧
      ValidEdit A τ K0 Δw ∧
      Δw ⬝ᵥ Δw = lam ⬝ᵥ τ ∧
      (∀ w : Fin d → ℝ, ValidEdit A τ K0 w → Δw ⬝ᵥ Δw ≤ w ⬝ᵥ w ∧ (w ⬝ᵥ w = Δw ⬝ᵥ Δw → w = Δw)) ∧
      Feasible E lo hi r ∧
      (∀ t ≤ T, (θ ≤ obs (z' t) ↔ θ ≤ obs (z t))) ∧
      (NoEventOnWindow (fun t => obs (z t)) θ 0 (T + 1) →
        NoEventOnWindow (fun t => obs (z' t)) θ 0 (T + 1)) ∧
      (∀ δ : ι → ℝ, AdmissibleRel s f_post ε δ →
        0 < fanMargin s (fun i => f_post i + δ i)) := by
  have hnv := pipeline_never_silent_violation V proposer hloc htot K o A τ K0 E lo hi syn
  rw [hrun] at hnv
  rcases hnv with ⟨hcl, hval, hnorm, hmin, hfe⟩
  have hbas := certified_edit_preserves_basin_lipschitz kkt F_dyn b b' z z' obs L K_m θ T hL hK
    hinit hz hz' hcfg hFlip hmlip hclear
  exact ⟨hcl, hval, hnorm, hmin, hfe, hbas.1, hbas.2,
    certified_edit_preserves_control_fan hval j hτ s f_post hfan hε⟩

end EndToEndPipeline

end AtlasWhitebox.Editing.ProposeVerifyEdit
