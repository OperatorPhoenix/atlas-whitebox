import Mathlib
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT
import AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
import VerificationKernel.Kernel.Semantics.FiniteChannelScore

/-!
# Causal Emergence 2.0 Multiscale RDT: Size-Free CE 2.0 Primitives

Base-invariant Shannon entropy `shannonEnt`, uniform-intervention mean effect `meanEffect`,
average row entropy `meanRowEnt`, and Hoel CE 2.0 (`arXiv:2503.13395`) size-free
`determinism`, `degeneracy`, and `causalPrimitives`, together with Gibbs/concavity
nonnegativity (`0 ≤ Det, Deg, CP ≤ 1`), bijection maximality (`CP = 1`), and constant-row
annihilation (`CP = 0`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient

section CE2Primitives

/-- **Constant-Row (Rank-1) Channels Have Zero Causal Primitives (`CP = 0`):** -/
theorem causalPrimitives_eq_zero_of_const_rows {X : Type*} [Fintype X]
    (p : X → ℝ) (hn : 1 ≤ Fintype.card X) :
    causalPrimitives (fun _ : X => p) = 0 := by
  have hn_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast hn
  have hme : meanEffect (fun _ : X => p) = p := funext fun _ => by
    unfold meanEffect; rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']
  have hmre : meanRowEnt (fun _ : X => p) = shannonEnt p := by
    unfold meanRowEnt; rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp [hn_pos.ne']
  rw [causalPrimitives_eq_mi_div_log, hme, hmre, sub_self, zero_div]

end CE2Primitives

end AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
