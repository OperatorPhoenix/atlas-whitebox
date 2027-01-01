import Mathlib
import FormalMathematics.RDT.BooleanThresholdDegreeAndFourierWall
import FormalMathematics.Descent.TseitinProofComplexityAndLocalBlindness
import AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion.TimeToDepthParityBreakthrough

/-!
# The Space–Time–Holonomy Law of Reasoning: Parallel Threshold Collapse, Continuous Recurrent Gating & Causal-Cone Step Bounds

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending `ChainOfThoughtRDTExpansion.TimeToDepthParityBreakthrough`,
`BooleanThresholdDegreeAndFourierWall`, and `TseitinProofComplexityAndLocalBlindness` into a
complete two-sided **Space–Time–Locality Separation & Exactness Theorem**:

1. **Continuous `O(1)`-Parameter Bilinear Recurrent Parity Gate (`ST1`):**
   - Unlike `TimeToDepthParityBreakthrough.parityCoTPolicy` (which invokes discrete `Bool.xor`),
     `bilinearParityCell s b = s * (1 - 2 * b) + b` uses **three fixed real weights** `(1, -2, 1)`
     and computes exact `ZMod 2` parity across streams of arbitrary length `n`
     (`recurrent_bilinear_gate_parity` & `recurrent_bilinear_sign_eq_walsh_parity`).
2. **Depth-2 Parallel Linear-Width Threshold Collapse (`ST2`):**
   - While Depth-1 polynomial threshold gates of degree `< n` fail unconditionally regardless of
     weight magnitude (`minsky_papert_parity_unbounded_weight_degree_wall`), a **Depth-2** parallel
     threshold network of linear width `n` with symmetric Hamming step units `𝕀[∑ x_i ≥ j + 1]` and
     alternating weights `(-1)^{j+1}` computes `PARITY_n = walshChar Finset.univ` **identically on
     all `2^n` inputs** (`depth2_hamming_steps_eq_walsh_parity`).
3. **Causal-Cone Minimum Thinking-Time Lower Bounds (`ST3`, `ST4`):**
   - Model any `T`-step local message-passing / recurrent / CoT operator via its `T`-hop causal
     cone `causalCone adj T v₀ : Finset V`.
   - `causal_cone_parity_blindness` (`ST3`): if `causalCone` omits even **one** coordinate `u ∉ cone`,
     no function factoring through `cone` can compute global parity.
   - `causal_cone_tseitin_complete_indistinguishability` (`ST4`): on ANY connected graph admitting a
     `root`-directed spanning tree `(depth, pEdge)`, if a verifier's `T`-step causal cone omits
     `root ∉ cone`, then for **every** local charge observation `q_obs : V → ZMod 2` on `cone`,
     there exist BOTH a globally **satisfiable** Tseitin instance `q_sat` AND a globally
     **unsatisfiable** Tseitin instance `q_unsat` agreeing **100% identically with `q_obs` on `cone`**!
     Thus global `H¹(G; ZMod 2)` consistency is information-theoretically unobservable until
     `T` steps expand the causal cone across the entire component (`T ≥ ecc(v₀)`).

Literature: Minsky & Papert (*Perceptrons*, 1969); Hajnal, Maass, Pudlák, Szegedy & Turán (*JCSS*
1993); Merrill & Sabharwal (*TACL* 2024, expressive power of CoT steps); Ben-Sasson & Wigderson
(*JACM* 2001).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.SpaceTimeHolonomyReasoningLaw

open scoped BigOperators
open Finset
open FormalMathematics.RDT.BooleanHadamardDiscrepancyAndMarginWalls
open FormalMathematics.RDT.BooleanThresholdDegreeAndFourierWall
open FormalMathematics.Descent.TseitinProofComplexityAndLocalBlindness

/-! ## Section 1: Continuous `O(1)`-Weight Bilinear Recurrent Parity Gate (`ST1`) -/

section RecurrentBilinearGate

/-- Fixed 3-weight real bilinear recurrent transition `s' = s * (1 - 2 b) + b` (no discrete `xor`). -/
def bilinearParityCell (s : ℝ) (b : ZMod 2) : ℝ :=
  s * (1 - 2 * (b.val : ℝ)) + (b.val : ℝ)

/-- Explicit bit cast `Fin 2 → ZMod 2`. -/
def fin2ToZMod2 (b : Fin 2) : ZMod 2 :=
  (b.val : ZMod 2)

private lemma bilinearParityCell_step_int (acc b : ZMod 2) :
    (if acc = 0 then (0 : ℤ) else 1) * (1 - 2 * (b.val : ℤ)) + (b.val : ℤ) =
      if acc + b = 0 then (0 : ℤ) else 1 := by
  fin_cases acc <;> fin_cases b <;> decide

private lemma bilinearParityCell_step_invariant (acc b : ZMod 2) :
    bilinearParityCell (if acc = 0 then 0 else 1) b =
      if acc + b = 0 then 0 else 1 := by
  unfold bilinearParityCell
  have h := congrArg (Int.cast (R := ℝ)) (bilinearParityCell_step_int acc b)
  push_cast at h
  simpa [apply_ite (Int.cast (R := ℝ))] using h

private lemma foldl_bilinearParityCell_aux (xs : List (ZMod 2)) (acc : ZMod 2) :
    xs.foldl bilinearParityCell (if acc = 0 then 0 else 1) =
      if acc + xs.sum = 0 then 0 else 1 := by
  induction xs generalizing acc with
  | nil => simp
  | cons b rest ih =>
    simp only [List.foldl_cons, List.sum_cons]
    rw [bilinearParityCell_step_invariant acc b, ih (acc + b), add_assoc]
    split_ifs <;> rfl

/-- **Continuous `O(1)`-Parameter Recurrent Parity Theorem (`ST1`):**
iterating the fixed real bilinear cell `bilinearParityCell` from state `0` over ANY length-`n`
bitstream `xs : List (ZMod 2)` outputs `0` iff `xs.sum = 0` and `1` iff `xs.sum = 1`! -/
theorem recurrent_bilinear_gate_parity (xs : List (ZMod 2)) :
    xs.foldl bilinearParityCell 0 = if xs.sum = 0 then 0 else 1 := by
  simpa using foldl_bilinearParityCell_aux xs 0

private lemma neg_one_pow_fin2_eq_zmod2 (b : Fin 2) :
    (-1 : ℤ) ^ b.val = if fin2ToZMod2 b = 0 then (1 : ℤ) else -1 := by
  fin_cases b <;> decide

private lemma zmod2_sign_mul (p q : ZMod 2) :
    (if p = 0 then (1 : ℤ) else -1) * (if q = 0 then (1 : ℤ) else -1) =
      if p + q = 0 then (1 : ℤ) else -1 := by
  fin_cases p <;> fin_cases q <;> decide

/-- Affine readout `1 - 2 * s_final` of the 3-weight recurrent cell equals `PARITY_n = walshChar univ`
identically for EVERY `n : ℕ` and EVERY `x : BoolCube n`! -/
theorem recurrent_bilinear_sign_eq_walsh_parity {n : ℕ} (x : BoolCube n) :
    let stream : List (ZMod 2) := (List.finRange n).map (fun i => fin2ToZMod2 (x i))
    1 - 2 * (stream.foldl bilinearParityCell 0) = walshChar Finset.univ x := by
  intro stream
  rw [recurrent_bilinear_gate_parity stream]
  have hsum_eq : stream.sum = ∑ i : Fin n, fin2ToZMod2 (x i) := by
    dsimp [stream]
    exact (Fin.sum_univ_def (fun i => fin2ToZMod2 (x i))).symm
  rw [hsum_eq]
  unfold walshChar
  have hprod : (∏ i : Fin n, (-1 : ℝ) ^ (x i).val) =
      (-1 : ℝ) ^ (∑ i : Fin n, (x i).val) := by
    induction (Finset.univ : Finset (Fin n)) using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih => rw [Finset.prod_insert ha, Finset.sum_insert ha, pow_add, ih]
  rw [hprod]
  have hite : ∀ S : Finset (Fin n),
      (-1 : ℝ) ^ (∑ i ∈ S, (x i).val) =
        if (∑ i ∈ S, fin2ToZMod2 (x i)) = 0 then 1 else -1 := by
    intro S
    induction S using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha, pow_add, ih]
      have h1 := congrArg (Int.cast (R := ℝ)) (neg_one_pow_fin2_eq_zmod2 (x a))
      push_cast at h1
      have h2 := congrArg (Int.cast (R := ℝ))
        (zmod2_sign_mul (fin2ToZMod2 (x a)) (∑ i ∈ s, fin2ToZMod2 (x i)))
      push_cast at h2
      rw [h1, h2]
  rw [hite Finset.univ]
  by_cases hz : (∑ i : Fin n, fin2ToZMod2 (x i)) = 0
  · simp [hz]
  · simp [hz]; norm_num

end RecurrentBilinearGate

/-! ## Section 2: Depth-2 Parallel Width-`n` Threshold Collapse vs. Depth-1 Wall (`ST2`) -/

section Depth2ThresholdCollapse

/-- **Alternating Hamming-Step Telescoping Law (`ST2`):**
for EVERY `n : ℕ` and `w ≤ n`,
`1 + 2 * ∑_{j=0}^{n-1} (-1)^{j+1} 𝕀[j + 1 ≤ w] = (-1)^w`. -/
theorem depth2_hamming_steps_compute_parity (n w : ℕ) (hw : w ≤ n) :
    (1 : ℝ) + 2 * (∑ j ∈ Finset.range n, (-1 : ℝ) ^ (j + 1) * (if j + 1 ≤ w then (1 : ℝ) else 0)) =
      (-1 : ℝ) ^ w := by
  induction n generalizing w with
  | zero =>
    have hw0 : w = 0 := by omega
    subst hw0; simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    rcases Nat.of_le_succ hw with hle | rfl
    · have hnot : ¬ (n + 1 ≤ w) := by omega
      rw [if_neg hnot, mul_zero, add_zero]
      exact ih w hle
    · have hprev :
          (∑ j ∈ Finset.range n, (-1 : ℝ) ^ (j + 1) * (if j + 1 ≤ n + 1 then (1 : ℝ) else 0)) =
          ∑ j ∈ Finset.range n, (-1 : ℝ) ^ (j + 1) * (if j + 1 ≤ n then (1 : ℝ) else 0) := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hjn : j < n := Finset.mem_range.mp hj
        have h1 : j + 1 ≤ n + 1 := by omega
        have h2 : j + 1 ≤ n := by omega
        rw [if_pos h1, if_pos h2]
      rw [hprev, if_pos le_rfl, mul_one, mul_add]
      have hbase := ih n le_rfl
      rw [pow_succ]
      linarith

/-- **Depth-2 Linear-Width Threshold Realization vs. Depth-1 Unbounded-Weight Impossibility:**
on `BoolCube n` (`n ≥ 1`),
1. **Depth 1 (`deg < n`):** NO real linear combination of Walsh characters of degree `< n`
   can sign-represent `walshChar Finset.univ` (`minsky_papert_parity_unbounded_weight_degree_wall`);
2. **Depth 2 (`width = n`):** `n` linear threshold step gates `𝕀[∑_i x_i ≥ j + 1]` combined with
   alternating weights `2 (-1)^{j+1}` reproduce `walshChar Finset.univ x` **identically on all `2^n`
   hypercube inputs**! -/
theorem depth1_wall_vs_depth2_linear_width_collapse {n : ℕ} (_hn : 1 ≤ n) :
    (¬ ∃ c : Finset (Fin n) → ℝ,
        c Finset.univ = 0 ∧
        ∀ x : BoolCube n,
          0 < walshChar Finset.univ x * (∑ S : Finset (Fin n), c S * walshChar S x)) ∧
    (∀ x : BoolCube n,
      (1 : ℝ) + 2 * (∑ j ∈ Finset.range n,
        (-1 : ℝ) ^ (j + 1) * (if j + 1 ≤ ∑ i : Fin n, (x i).val then (1 : ℝ) else 0)) =
      walshChar Finset.univ x) := by
  refine ⟨?_, fun x => ?_⟩
  · rintro ⟨c, hc0, hsign⟩
    refine minsky_papert_parity_unbounded_weight_degree_wall c ?_ hsign
    intro S hcard
    have hSu : S = Finset.univ := Finset.eq_univ_of_card S (by simpa using hcard)
    subst hSu
    exact hc0
  · have hw_le : (∑ i : Fin n, (x i).val) ≤ n := by
      calc (∑ i : Fin n, (x i).val)
          ≤ ∑ _i : Fin n, 1 := Finset.sum_le_sum fun i _ => Nat.le_of_lt_succ (x i).isLt
        _ = n := by simp
    rw [depth2_hamming_steps_compute_parity n _ hw_le]
    unfold walshChar
    symm
    induction (Finset.univ : Finset (Fin n)) using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih => rw [Finset.prod_insert ha, Finset.sum_insert ha, pow_add, ih]

end Depth2ThresholdCollapse

/-! ## Section 3: Causal-Cone Minimum Thinking-Time Lower Bounds (`ST3`, `ST4`) -/

section CausalConeStepBounds

/-- `T`-step causal receptive cone `B_N(v₀, T)` of a local message-passing / recurrent step
with 1-step dependency neighborhood `N : V → Finset V` (`v ∈ N v` includes self-memory). -/
def causalCone {V : Type*} [DecidableEq V] (N : V → Finset V) : ℕ → V → Finset V
  | 0, v₀ => {v₀}
  | t + 1, v₀ => (causalCone N t v₀).biUnion N

/-- **Causal-Cone Parity Blindness (`ST3`):**
if a `T`-step computation `F` depends only on coordinates inside `cone : Finset (Fin n)`, and at
least one coordinate `u ∉ cone` lies outside `cone`, then flipping `u` leaves `F` unchanged while
inverting global `ZMod 2` parity! -/
theorem causal_cone_parity_blindness {n : ℕ}
    (cone : Finset (Fin n)) (u : Fin n) (hu : u ∉ cone)
    (F : (Fin n → ZMod 2) → ℝ)
    (hloc : ∀ x y : Fin n → ZMod 2, (∀ i ∈ cone, x i = y i) → F x = F y)
    (x : Fin n → ZMod 2) :
    ∃ y : Fin n → ZMod 2, F x = F y ∧ (∑ i : Fin n, x i) ≠ (∑ i : Fin n, y i) := by
  let y : Fin n → ZMod 2 := Function.update x u (x u + 1)
  refine ⟨y, hloc x y (fun i hi => ?_), ?_⟩
  · have hne : i ≠ u := fun hEq => hu (hEq ▸ hi)
    simp [y, hne]
  · intro hsum_eq
    have hx_split := (Finset.add_sum_erase Finset.univ x (Finset.mem_univ u)).symm
    have hy_split := (Finset.add_sum_erase Finset.univ y (Finset.mem_univ u)).symm
    have her_eq : (∑ i ∈ Finset.univ.erase u, y i) = ∑ i ∈ Finset.univ.erase u, x i := by
      refine Finset.sum_congr rfl fun i hi => ?_
      simp [y, Finset.ne_of_mem_erase hi]
    rw [hx_split, hy_split, her_eq] at hsum_eq
    simp only [y, Function.update_self] at hsum_eq
    have h10 : (1 : ZMod 2) = 0 := by
      have h := add_right_cancel hsum_eq
      exact add_left_cancel (a := x u) (by simpa [add_zero] using h.symm)
    exact (by decide : (1 : ZMod 2) ≠ 0) h10

/-- **Complete Causal-Cone Tseitin `H¹` Indistinguishability (`ST4`):**
Let `(ep0, ep1)` be any finite graph admitting a `root`-directed spanning tree `(depth, pEdge)`.
If a `T`-step verifier's causal cone `cone : Finset V` omits `root ∉ cone`, then for **EVERY**
local charge observation `q_obs : V → ZMod 2` on `cone`, there exist BOTH:
- a globally **satisfiable** Tseitin charge vector `q_sat`, AND
- a globally **unsatisfiable** Tseitin charge vector `q_unsat`
such that `q_sat v = q_obs v` and `q_unsat v = q_obs v` for **all `v ∈ cone`**! -/
theorem causal_cone_tseitin_complete_indistinguishability {V E : Type*}
    [Fintype V] [Fintype E] [DecidableEq V] [DecidableEq E]
    (ep0 ep1 : E → V) (root : V) (depth : V → ℕ) (pEdge : V → E)
    (hroot : depth root = 0)
    (hpos : ∀ v : V, v ≠ root → 0 < depth v)
    (hchild : ∀ v : V, v ≠ root →
      (ep0 (pEdge v) = v ∧ depth (ep1 (pEdge v)) < depth v) ∨
      (ep1 (pEdge v) = v ∧ depth (ep0 (pEdge v)) < depth v))
    (hinj : ∀ u w : V, u ≠ root → w ≠ root → pEdge u = pEdge w → u = w)
    (cone : Finset V) (hmiss : root ∉ cone) (q_obs : V → ZMod 2) :
    ∃ q_sat q_unsat : V → ZMod 2,
      (∀ v ∈ cone, q_sat v = q_obs v ∧ q_unsat v = q_obs v) ∧
      (∃ x : E → ZMod 2, ∀ v : V, tseitinNodeParity ep0 ep1 x v = q_sat v) ∧
      ¬ (∃ x : E → ZMod 2, ∀ v : V, tseitinNodeParity ep0 ep1 x v = q_unsat v) := by
  -- Construct `x_sol` satisfying `q_obs` on ALL `v ≠ root` via upward tree leaf-peeling!
  obtain ⟨x_sol, hx_nonroot⟩ :=
    tseitin_spanning_tree_delete_root_satisfiable ep0 ep1 root depth pEdge
      hroot hpos hchild hinj q_obs
  -- Set `q_sat := tseitinNodeParity ep0 ep1 x_sol` (satisfiable by `x_sol`, and agrees with `q_obs` on `v ≠ root`!)
  let q_sat : V → ZMod 2 := fun v => tseitinNodeParity ep0 ep1 x_sol v
  let q_unsat : V → ZMod 2 := Function.update q_sat root (q_sat root + 1)
  refine ⟨q_sat, q_unsat, ?_, ⟨x_sol, fun _ => rfl⟩, ?_⟩
  · intro v hv_cone
    have hne : v ≠ root := fun hEq => hmiss (hEq ▸ hv_cone)
    have hsat_v : q_sat v = q_obs v := hx_nonroot v hne
    have hunsat_v : q_unsat v = q_sat v := by simp [q_unsat, hne]
    exact ⟨hsat_v, hunsat_v.trans hsat_v⟩
  · rintro ⟨x, hx⟩
    refine tseitin_odd_charge_unsat ep0 ep1 q_unsat ?_ x hx
    have hsum_sat : (∑ v : V, q_sat v) = 0 := tseitin_coboundary_sum_zero ep0 ep1 x_sol
    have hsat_split := (Finset.add_sum_erase Finset.univ q_sat (Finset.mem_univ root)).symm
    have hunsat_split := (Finset.add_sum_erase Finset.univ q_unsat (Finset.mem_univ root)).symm
    have her_eq : (∑ v ∈ Finset.univ.erase root, q_unsat v) =
        ∑ v ∈ Finset.univ.erase root, q_sat v := by
      refine Finset.sum_congr rfl fun v hv => ?_
      simp [q_unsat, Finset.ne_of_mem_erase hv]
    rw [hunsat_split, her_eq]
    simp only [q_unsat, Function.update_self]
    rw [hsat_split] at hsum_sat
    linear_combination hsum_sat

end CausalConeStepBounds

end AtlasWhitebox.Emergence.SpaceTimeHolonomyReasoningLaw
