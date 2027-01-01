import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.RDT.RDTRealizabilityHierarchy
import SequenceOptim.Emergence.TransformerVsSSMExpressivity

/-!
# Chain-of-Thought RDT Expansion: Time-to-Depth Expressivity Breakthrough (`n`-Bit Parity)

Constant-width 1-bit recurrent scratchpad CoT inside `AutoregressiveResponseRDT.arRollout`,
exact `n`-bit parity realization `(-1)^(|{i | x i = true}|)`, and direct separations against
quadratic/Pearce bilinear readouts (`RDTRealizabilityHierarchy`) and fixed-temperature
single-step Softmax attention (`TransformerVsSSMExpressivity`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
open AtlasWhitebox.RDT

open scoped BigOperators
open Finset Filter Topology
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.RDT.RDTRealizabilityHierarchy
open SequenceOptim.Emergence.TransformerVsSSMExpressivity
open SequenceOptim.Attention.LongContextAttentionDilution
open EconomicNetworks.Hodge.CausalInterventionTransport

section TimeToDepthParityBreakthrough

/-- Constant-width 1-bit CoT state transition: keeps the read-only input bits `x` and stores the
emitted 1-bit CoT token `b` as the running parity scratchpad. -/
def parityCoTStep {n : ℕ} (s : (Fin n → Bool) × Bool) (b : Bool) : (Fin n → Bool) × Bool :=
  (s.1, b)

/-- Constant-depth 1-bit CoT step policy: at step `t < n`, emits `xor acc (x t)`; thereafter holds
`acc`. -/
def parityCoTPolicy {n : ℕ} (t : ℕ) (s : (Fin n → Bool) × Bool) : Bool :=
  if h : t < n then xor s.2 (s.1 ⟨t, h⟩) else s.2

/-- Exact prefix XOR of the first `k ≤ n` bits of `x : Fin n → Bool`. -/
def prefixXor {n : ℕ} (x : Fin n → Bool) : (k : ℕ) → k ≤ n → Bool
  | 0, _ => false
  | k + 1, hk => xor (prefixXor x k (Nat.le_of_succ_le hk)) (x ⟨k, hk⟩)

/-- Exact `n`-bit Boolean parity of `x : Fin n → Bool`. -/
def boolParity {n : ℕ} (x : Fin n → Bool) : Bool :=
  prefixXor x n le_rfl

/-- Signed `{+1, -1}` encoding of a parity bit (`false ↦ +1`, `true ↦ -1`). -/
def paritySign (b : Bool) : ℝ :=
  if b then -1 else 1

theorem paritySign_xor (a b : Bool) :
    paritySign (xor a b) = paritySign a * paritySign b := by
  cases a <;> cases b <;> norm_num [paritySign]

/-- At every step `k ≤ n`, `arState parityCoTStep parityCoTPolicy k (x, false)` holds the exact
prefix XOR `prefixXor x k hk`. -/
theorem parityCoT_arState_exact {n : ℕ} (x : Fin n → Bool) :
    ∀ (k : ℕ) (hk : k ≤ n),
      arState parityCoTStep parityCoTPolicy k (x, false) = (x, prefixXor x k hk)
  | 0, _ => rfl
  | k + 1, hk => by
    dsimp only [arState]
    rw [parityCoT_arState_exact x k (Nat.le_of_succ_le hk)]
    unfold parityCoTStep parityCoTPolicy
    simp only [show k < n from hk, ↓reduceDIte]; rfl

/-- For EVERY `n ≥ 1` and EVERY `x : Fin n → Bool`, the `n`-th (final) CoT token emitted by
`arRollout parityCoTStep parityCoTPolicy n (x, false)` equals `boolParity x` identically! -/
theorem parityCoT_final_token_exact {n : ℕ} (hn : 1 ≤ n) (x : Fin n → Bool) :
    arRollout parityCoTStep parityCoTPolicy n (x, false) ⟨n - 1, by omega⟩ = boolParity x := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : n ≠ 0)
  dsimp only [arRollout, boolParity]
  have hsub : m + 1 - 1 = m := Nat.add_sub_cancel m 1
  simp only [hsub, parityCoT_arState_exact x m (Nat.le_succ m)]
  unfold parityCoTPolicy
  simp only [Nat.lt_succ_self m, ↓reduceDIte]; rfl

theorem paritySign_prefixXor_eq_neg_one_pow {n : ℕ} (x : Fin n → Bool) :
    ∀ (k : ℕ) (hk : k ≤ n),
      paritySign (prefixXor x k hk) =
        (-1 : ℝ) ^ (Finset.univ.filter (fun i : Fin n => i.val < k ∧ x i = true)).card
  | 0, _ => by simp [prefixXor, paritySign]
  | k + 1, hk => by
    dsimp only [prefixXor]
    rw [paritySign_xor, paritySign_prefixXor_eq_neg_one_pow x k (Nat.le_of_succ_le hk)]
    let Sk : Finset (Fin n) := Finset.univ.filter (fun i : Fin n => i.val < k ∧ x i = true)
    let Sk1 : Finset (Fin n) := Finset.univ.filter (fun i : Fin n => i.val < k + 1 ∧ x i = true)
    change (-1 : ℝ) ^ Sk.card * paritySign (x ⟨k, hk⟩) = (-1 : ℝ) ^ Sk1.card
    cases hx : x ⟨k, hk⟩
    · have hEq : Sk1 = Sk := by
        ext i; simp only [Sk, Sk1, Finset.mem_filter, Finset.mem_univ, true_and]
        refine ⟨fun ⟨hlt, hxt⟩ => ⟨by
          by_contra hge
          have hval : i.val = k := by omega
          have hEq_i : i = ⟨k, hk⟩ := Fin.ext hval
          rw [hEq_i, hx] at hxt; exact Bool.false_ne_true hxt, hxt⟩,
          fun ⟨hlt, hxt⟩ => ⟨Nat.lt_succ_of_lt hlt, hxt⟩⟩
      rw [hEq]; simp [paritySign]
    · have hEq : Sk1 = insert ⟨k, hk⟩ Sk := by
        ext i; simp only [Sk, Sk1, Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and]
        refine ⟨fun ⟨hlt, hxt⟩ => by
          by_cases heq : i.val = k
          · exact Or.inl (Fin.ext heq)
          · exact Or.inr ⟨by omega, hxt⟩,
          fun h => h.elim (fun h => h ▸ ⟨Nat.lt_succ_self k, hx⟩)
            (fun ⟨hlt, hxt⟩ => ⟨Nat.lt_succ_of_lt hlt, hxt⟩)⟩
      rw [hEq, Finset.card_insert_of_notMem (by simp [Sk]), pow_succ]; simp [paritySign]

/-- Signed `n`-bit Boolean parity identity: `paritySign (boolParity x) = (-1)^(|{i | x i = true}|)`. -/
theorem paritySign_boolParity_eq_neg_one_pow {n : ℕ} (x : Fin n → Bool) :
    paritySign (boolParity x) =
      (-1 : ℝ) ^ (Finset.univ.filter (fun i : Fin n => x i = true)).card := by
  unfold boolParity
  rw [paritySign_prefixXor_eq_neg_one_pow x n le_rfl]
  congr 2; ext i; simp

/-- **Exact `n`-Bit Parity via Constant-Width 1-Bit CoT:**
For EVERY `n ≥ 1` and EVERY `x : Fin n → Bool`, `n` steps of 1-bit CoT emit the exact signed
`n`-bit parity `(-1)^(|{i | x i = true}|)`. -/
theorem parityCoT_nbit_exact_sign {n : ℕ} (hn : 1 ≤ n) (x : Fin n → Bool) :
    paritySign (arRollout parityCoTStep parityCoTPolicy n (x, false) ⟨n - 1, by omega⟩) =
      (-1 : ℝ) ^ (Finset.univ.filter (fun i : Fin n => x i = true)).card := by
  rw [parityCoT_final_token_exact hn x, paritySign_boolParity_eq_neg_one_pow x]

/-- **Exact 3-Bit Parity Realization (`parity3`):**
3 steps of constant-width 1-bit CoT realize `RDTRealizabilityHierarchy.parity3 S` with exact `0`
error on EVERY `S : Finset (Fin 3)`. -/
theorem parityCoT_3bit_realizes_parity3 (S : Finset (Fin 3)) :
    paritySign (arRollout parityCoTStep parityCoTPolicy 3 (fun i => decide (i ∈ S), false)
      ⟨2, by omega⟩) = parity3 S := by
  rw [parityCoT_nbit_exact_sign (n := 3) (by omega) (fun i => decide (i ∈ S))]
  unfold parity3; congr 2; ext i; simp

/-- **CoT Breaks the Quadratic / Pearce Bilinear Parity Wall (`RDTRealizabilityHierarchy` Bridge):**
1. 3 steps of constant-depth, constant-width 1-bit CoT realize `parity3 S` with exact `0` error
   across all `8` corners of `{0, 1}³`;
2. By contrast, EVERY single-layer quadratic / Pearce bilinear readout
   `q(S) = c + ∑_{i ∈ S} u_i + ∑_{i, j ∈ S} Q i j` incurs exact `L² ≥ 8` and worst-corner `L∞ ≥ 1`! -/
theorem cot_breaks_quadratic_bilinear_parity_wall
    (c : ℝ) (u : Fin 3 → ℝ) (Q : Fin 3 → Fin 3 → ℝ) :
    (∀ S : Finset (Fin 3),
      paritySign (arRollout parityCoTStep parityCoTPolicy 3 (fun i => decide (i ∈ S), false)
        ⟨2, by omega⟩) = parity3 S) ∧
    (let q : Finset (Fin 3) → ℝ := fun S => c + (∑ i ∈ S, u i) + ∑ i ∈ S, ∑ j ∈ S, Q i j
     mobiusSynergy parity3 Finset.univ = -8 ∧
     (8 : ℝ) ≤ ∑ U : Finset (Fin 3), (parity3 U - q U) ^ 2 ∧
     ∃ U : Finset (Fin 3), (1 : ℝ) ≤ |parity3 U - q U|) :=
  ⟨parityCoT_3bit_realizes_parity3, parity3_unattainable_by_quadratic_bilinear c u Q⟩

/-- **CoT Breaks Fixed-Temperature Single-Step Attention Dispersion (`TransformerVsSSMExpressivity`
Bridge):**
1. For EVERY `n ≥ 1`, `n` steps of constant-width 1-bit CoT compute exact `n`-bit parity
   `(-1)^(|{i | x i = true}|)` with `0` error on EVERY `x : Fin n → Bool`;
2. By contrast, for ANY fixed inverse temperature `β_fixed` and fixed logit gap `Δ_fixed`,
   single-step Softmax attention needle mass `needleMassBound N β_fixed Δ_fixed` disperses to `0`
   as `N → ∞`, forcing logarithmic logit-margin growth `log ((τ / (1 - τ)) * (N - 1)) ≤ β_fixed * Δ_fixed`! -/
theorem cot_breaks_fixed_temp_single_step_attention_wall (β_fixed Δ_fixed : ℝ) :
    (∀ (n : ℕ) (hn : 1 ≤ n) (x : Fin n → Bool),
      paritySign (arRollout parityCoTStep parityCoTPolicy n (x, false) ⟨n - 1, by omega⟩) =
        (-1 : ℝ) ^ (Finset.univ.filter (fun i : Fin n => x i = true)).card) ∧
    Tendsto (fun N : ℕ => needleMassBound N β_fixed Δ_fixed) atTop (nhds 0) ∧
    (∀ {N : ℕ}, 2 ≤ N → ∀ {τ : ℝ}, 0 < τ → τ < 1 →
      (τ ≤ needleMassBound N β_fixed Δ_fixed ↔
        Real.log ((τ / (1 - τ)) * ((N : ℝ) - 1)) ≤ β_fixed * Δ_fixed)) :=
  let hsep := householder_parity_vs_fixed_temp_attention β_fixed Δ_fixed
  ⟨fun _ hn x => parityCoT_nbit_exact_sign hn x, hsep.2.1, hsep.2.2⟩

end TimeToDepthParityBreakthrough

end AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
