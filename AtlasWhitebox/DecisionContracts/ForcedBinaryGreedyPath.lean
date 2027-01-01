import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# The minimum KL cost of prescribing a binary greedy path

Each decision must make the designated edge at least as likely as its sibling.
A continuation costs KL only with the probability that the altered law reaches
that continuation. The exponential of the negative optimal cost admits an
exact backward recursion. The ordinary weighted sum in Todorov's KL control
(NeurIPS 2006) becomes twice a geometric mean when enforcing the greedy order
requires the two branches to tie.
-/

namespace AtlasWhitebox.DecisionContracts.ForcedBinaryGreedyPath

open scoped BigOperators
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality

noncomputable section

/-- Conditional cost at the current decision plus the continuation cost weighted by its reach. -/
def prependCosts (p : ℝ) (S : Set ℝ) : Set ℝ :=
  {d | ∃ q : Fin 2 → ℝ, IsProbVec q ∧ q 1 ≤ q 0 ∧
    ∃ c ∈ S, klDiv q ![p, 1 - p] + q 0 * c = d}

/-- Exponential of the negative optimal cost after enforcing one binary greedy choice. -/
def prependPartition (p Z : ℝ) : ℝ :=
  if 1 - p ≤ p * Z then p * Z + (1 - p) else 2 * Real.sqrt (p * Z * (1 - p))

private theorem optimal_at_multiplier (p Z v : ℝ) (hp : 0 < p) (hp1 : p < 1)
    (hZ : 0 < Z) (hv : 1 ≤ v) (horder : (1 - p) / v ≤ p * Z * v)
    (hcomp : v = 1 ∨ (1 - p) / v = p * Z * v)
    {S : Set ℝ} (hS : IsLeast S (-Real.log Z)) :
    IsLeast (prependCosts p S) (-Real.log (p * Z * v + (1 - p) / v)) := by
  let base : Fin 2 → ℝ := ![p, 1 - p]
  let r : Fin 2 → ℝ := ![Real.log Z + Real.log v, -Real.log v]
  let qstar := tiltedSoftmax base 1 r
  have hb : ∀ i, 0 < base i := by intro i; fin_cases i <;> simp [base, hp, sub_pos.mpr hp1]
  have hs : IsStrictProbVec qstar := tiltedSoftmax_isStrictProbVec hb 1 r
  have hvpos : 0 < v := zero_lt_one.trans_le hv
  have hpZ : 0 < p * Z := mul_pos hp hZ
  let T := p * Z * v + (1 - p) / v
  have hT : 0 < T := add_pos (mul_pos hpZ hvpos) (div_pos (sub_pos.mpr hp1) hvpos)
  have hpart : tiltedPartition base 1 r = T := by
    simp [tiltedPartition, Fin.sum_univ_two, base, r, T, Real.exp_add,
      Real.exp_log hZ, Real.exp_log hvpos, Real.exp_neg, div_eq_mul_inv, mul_assoc]
  have hs0 : qstar 0 = p * Z * v / T := by
    simp [qstar, tiltedSoftmax, hpart, base, r, Real.exp_add, Real.exp_log hZ,
      Real.exp_log hvpos, mul_assoc]
  have hs1 : qstar 1 = ((1 - p) / v) / T := by
    simp [qstar, tiltedSoftmax, hpart, base, r, Real.exp_neg, Real.exp_log hvpos, div_eq_mul_inv]
  have hsf : qstar 1 ≤ qstar 0 := by
    rw [hs0, hs1]; exact div_le_div_of_nonneg_right horder hT.le
  have hzero : (qstar 0 - qstar 1) * Real.log v = 0 := by
    rcases hcomp with rfl | htie
    · simp
    · rw [hs0, hs1, htie, sub_self, zero_mul]
  have identity (q : Fin 2 → ℝ) (hq : IsProbVec q) :
      klDiv q base + q 0 * (-Real.log Z) =
        -Real.log T + (q 0 - q 1) * Real.log v + klDiv q qstar := by
    have h := rlhf_kl_variational_identity hq hb r (β := 1) (by norm_num)
    simp only [inv_one, one_mul, tiltedFreeEnergy, hpart, Fin.sum_univ_two] at h
    change q 0 * (Real.log Z + Real.log v) + q 1 * (-Real.log v) - klDiv q base =
      Real.log T - klDiv q qstar at h
    linarith only [h]
  constructor
  · refine ⟨qstar, hs.toProbVec, hsf, -Real.log Z, hS.1, ?_⟩
    rw [show klDiv qstar ![p, 1-p] = klDiv qstar base from rfl,
      identity qstar hs.toProbVec, hzero, klDiv_self, add_zero, add_zero]
  · rintro _ ⟨q, hq, hqorder, c, hc, rfl⟩
    change -Real.log T ≤ klDiv q base + q 0 * c
    have hdiff := mul_nonneg (sub_nonneg.mpr hqorder) (Real.log_nonneg hv)
    have htail := mul_le_mul_of_nonneg_left (hS.2 hc) (hq.1 0)
    linarith [identity q hq, klDiv_nonneg hq hs]

/-- The one-step constrained optimum is attained, even on the active tie branch. -/
theorem prepend_partition_least (p Z : ℝ) (hp : 0 < p) (hp1 : p < 1) (hZ : 0 < Z)
    {S : Set ℝ} (hS : IsLeast S (-Real.log Z)) :
    IsLeast (prependCosts p S) (-Real.log (prependPartition p Z)) := by
  by_cases h : 1 - p ≤ p * Z
  · simpa [prependPartition, h] using
      optimal_at_multiplier p Z 1 hp hp1 hZ le_rfl (by simpa using h) (Or.inl rfl) hS
  · let x := Real.sqrt (p * Z)
    let y := Real.sqrt (1 - p)
    have hx : 0 < x := Real.sqrt_pos.mpr (mul_pos hp hZ)
    have hy : 0 < y := Real.sqrt_pos.mpr (sub_pos.mpr hp1)
    have hxx : x^2 = p * Z := Real.sq_sqrt (mul_pos hp hZ).le
    have hyy : y^2 = 1 - p := Real.sq_sqrt (sub_pos.mpr hp1).le
    have hv : 1 ≤ y / x := (one_le_div hx).mpr (Real.sqrt_le_sqrt (le_of_not_ge h))
    have hleft : p * Z * (y / x) = x * y := by rw [← hxx]; field_simp
    have hright : (1 - p) / (y / x) = x * y := by rw [← hyy]; field_simp
    have heq := hright.trans hleft.symm
    have hroot : Real.sqrt (p * Z * (1 - p)) = x * y := Real.sqrt_mul (mul_pos hp hZ).le _
    have result := optimal_at_multiplier p Z (y / x) hp hp1 hZ hv heq.le (Or.inr heq) hS
    rw [hleft, hright, ← two_mul, ← hroot] at result
    simpa [prependPartition, h] using result

private theorem prependPartition_pos {p Z : ℝ} (hp : 0 < p) (hp1 : p < 1) (hZ : 0 < Z) :
    0 < prependPartition p Z := by
  unfold prependPartition
  split
  · exact add_pos (mul_pos hp hZ) (sub_pos.mpr hp1)
  · exact mul_pos (by norm_num) (Real.sqrt_pos.mpr (mul_pos (mul_pos hp hZ) (sub_pos.mpr hp1)))

/-- **Finite-horizon Bellman law.** Starting at a free terminal node, the least
attained sum of reach-weighted conditional KL costs is the negative logarithm
of the backwards partition fold. P lists reference probabilities along the
desired path in chronological order. -/
theorem forced_path_partition_least (P : List ℝ) (hP : ∀ p ∈ P, 0 < p ∧ p < 1) :
    IsLeast (P.foldr prependCosts ({0} : Set ℝ)) (-Real.log (P.foldr prependPartition 1)) := by
  suffices h : 0 < P.foldr prependPartition 1 ∧
      IsLeast (P.foldr prependCosts ({0} : Set ℝ)) (-Real.log (P.foldr prependPartition 1)) from h.2
  induction P with
  | nil => simp [IsLeast, lowerBounds]
  | cons p P ih =>
    obtain ⟨hp, hp1⟩ := hP p (by simp)
    obtain ⟨hZ, hS⟩ := ih (fun a ha => hP a (by simp [ha]))
    exact ⟨prependPartition_pos hp hp1 hZ, prepend_partition_least p _ hp hp1 hZ hS⟩

/-- A row records the reference probability of continuing and the changed
two-way law (index 0 continues along the prescribed path). -/
abbrev PolicyRow := ℝ × (Fin 2 → ℝ)

/-- Paired reference and changed masses on each possible first exit, ending
with a final atom for completing the whole prescribed path. -/
def firstExitMasses : List PolicyRow → List (ℝ × ℝ)
  | [] => [(1, 1)]
  | (p, q) :: tail => (1 - p, q 1) :: (firstExitMasses tail).map
      (fun x => (p * x.1, q 0 * x.2))

/-- Relative entropy on aligned finite outcomes, with the changed mass second. -/
def pairedKL (mass : List (ℝ × ℝ)) : ℝ :=
  (mass.map fun x => x.2 * Real.log (x.2 / x.1)).sum

private def validRows (rows : List PolicyRow) : Prop :=
  ∀ r ∈ rows, 0 < r.1 ∧ r.1 < 1 ∧ IsProbVec r.2 ∧ r.2 1 ≤ r.2 0

private def pathCost : List PolicyRow → ℝ
  | [] => 0
  | (p, q) :: tail => klDiv q ![p, 1-p] + q 0 * pathCost tail

private theorem exit_law_valid {rows : List PolicyRow} (h : validRows rows) :
    (∀ x ∈ firstExitMasses rows, 0 < x.1 ∧ 0 ≤ x.2) ∧
      ((firstExitMasses rows).map Prod.fst).sum = 1 ∧
      ((firstExitMasses rows).map Prod.snd).sum = 1 := by
  induction rows with
  | nil => simp [firstExitMasses]
  | cons r rows ih =>
    rcases r with ⟨p, q⟩
    obtain ⟨hp, hp1, hq, _⟩ := h (p,q) (by simp)
    obtain ⟨hx, hl, hr⟩ := ih (fun t ht => h t (by simp [ht]))
    have hqs : q 0 + q 1 = 1 := by simpa [Fin.sum_univ_two] using hq.2
    constructor
    · intro x hm
      rcases List.mem_cons.mp hm with rfl | hm
      · exact ⟨sub_pos.mpr hp1, hq.1 1⟩
      · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hm
        exact ⟨mul_pos hp (hx y hy).1, mul_nonneg (hq.1 0) (hx y hy).2⟩
    · simp only [firstExitMasses, List.map_cons, List.sum_cons, List.map_map, Function.comp_def]
      rw [List.sum_map_mul_left, List.sum_map_mul_left, hl, hr]
      constructor <;> linarith

private theorem scaled_kl (L : List (ℝ × ℝ)) {p m : ℝ} (hp : 0 < p) (hm : 0 < m)
    (hx : ∀ x ∈ L, 0 < x.1 ∧ 0 ≤ x.2) :
    pairedKL (L.map (fun x => (p * x.1, m * x.2))) =
      m * pairedKL L + m * (L.map Prod.snd).sum * Real.log (m/p) := by
  induction L with
  | nil => simp [pairedKL]
  | cons x xs ih =>
    have h := hx x (by simp)
    have ht := ih (fun y hy => hx y (by simp [hy]))
    have term : m*x.2 * Real.log ((m*x.2)/(p*x.1)) =
        m*(x.2 * Real.log (x.2/x.1)) + m*x.2*Real.log (m/p) := by
      rcases eq_or_lt_of_le h.2 with hz | hz
      · rw [← hz]; simp
      · rw [show (m*x.2)/(p*x.1) = m/p*(x.2/x.1) by ring,
          Real.log_mul (div_pos hm hp).ne' (div_pos hz h.1).ne']
        ring
    simp only [pairedKL, List.map_cons, List.sum_cons] at ht ⊢
    rw [term, ht]
    ring

private theorem first_exit_kl_eq_cost {rows : List PolicyRow} (h : validRows rows) :
    pairedKL (firstExitMasses rows) = pathCost rows := by
  induction rows with
  | nil => simp [firstExitMasses, pairedKL, pathCost]
  | cons r rows ih =>
    rcases r with ⟨p,q⟩
    obtain ⟨hp, _, hq, hord⟩ := h (p,q) (by simp)
    have htail : validRows rows := fun t ht => h t (by simp [ht])
    obtain ⟨hx, _, hr⟩ := exit_law_valid htail
    have hqs : q 0 + q 1 = 1 := by simpa [Fin.sum_univ_two] using hq.2
    have hm : 0 < q 0 := by linarith
    change q 1 * Real.log (q 1 / (1-p)) +
      pairedKL ((firstExitMasses rows).map fun x => (p*x.1, q 0*x.2)) =
      klDiv q ![p, 1-p] + q 0 * pathCost rows
    rw [scaled_kl _ hp hm hx, hr, ih htail, klDiv, Fin.sum_univ_two]
    simp
    ring

private theorem cost_image (P : List ℝ) :
    P.foldr prependCosts ({0} : Set ℝ) = {d | ∃ rows : List PolicyRow,
      rows.map Prod.fst = P ∧ (∀ r ∈ rows, IsProbVec r.2 ∧ r.2 1 ≤ r.2 0) ∧ pathCost rows = d} := by
  induction P with
  | nil =>
    ext d
    constructor
    · intro hd
      have hzero : d = 0 := hd
      exact ⟨[], rfl, by simp, hzero.symm⟩
    · rintro ⟨rows, hrows, _, hcost⟩
      cases rows with
      | nil => exact hcost.symm
      | cons r rs => simp at hrows
  | cons p P ih =>
    ext d
    change (∃ q : Fin 2 → ℝ, IsProbVec q ∧ q 1 ≤ q 0 ∧ ∃ c ∈ P.foldr prependCosts ({0} : Set ℝ),
      klDiv q ![p, 1-p] + q 0*c = d) ↔ _
    rw [ih]
    constructor
    · rintro ⟨q, hq, hor, c, ⟨rows, hrows, hv, rfl⟩, rfl⟩
      refine ⟨(p,q)::rows, by simp [hrows], ?_, rfl⟩
      intro r hr
      rcases List.mem_cons.mp hr with rfl | ht
      · exact ⟨hq, hor⟩
      · exact hv _ ht
    · rintro ⟨rows, heq, hv, rfl⟩
      cases rows with
      | nil => simp at heq
      | cons r rows =>
        obtain ⟨p',q⟩ := r
        obtain ⟨rfl, htail⟩ := List.cons.inj heq
        obtain ⟨hq, hor⟩ := hv (p',q) (by simp)
        exact ⟨q, hq, hor, pathCost rows, ⟨rows, htail, fun t ht => hv t (by simp [ht]), rfl⟩, rfl⟩

/-- **The optimal joint first-exit divergence.** The backward partition is the
attained minimum of ordinary relative entropy on the n+1 concrete exit atoms,
over binary conditional policies favoring every specified choice. -/
theorem forced_path_first_exit_kl_least (P : List ℝ) (hP : ∀ p ∈ P, 0 < p ∧ p < 1) :
    IsLeast {d | ∃ rows : List PolicyRow, rows.map Prod.fst = P ∧
      (∀ r ∈ rows, IsProbVec r.2 ∧ r.2 1 ≤ r.2 0) ∧ pairedKL (firstExitMasses rows) = d}
      (-Real.log (P.foldr prependPartition 1)) := by
  have e := forced_path_partition_least P hP
  rw [cost_image] at e
  convert e using 1
  ext d
  have h' (rows : List PolicyRow) (hm : rows.map Prod.fst = P)
      (hv : ∀ r ∈ rows, IsProbVec r.2 ∧ r.2 1 ≤ r.2 0) : validRows rows := by
    intro r hr
    have hp := hP r.1 (hm ▸ List.mem_map_of_mem hr)
    exact ⟨hp.1, hp.2, hv r hr⟩
  constructor <;> rintro ⟨rows, hm, hv, hkl⟩
  · exact ⟨rows, hm, hv, (first_exit_kl_eq_cost (h' rows hm hv)).symm.trans hkl⟩
  · exact ⟨rows, hm, hv, (first_exit_kl_eq_cost (h' rows hm hv)).trans hkl⟩

end

end AtlasWhitebox.DecisionContracts.ForcedBinaryGreedyPath
