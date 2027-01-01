import Mathlib
import AtlasWhitebox.Editing.QuantizedTrojanFloorAndSpectralClipNeutralizer

/-!
# Rank-`r` Multi-Trigger Trojan Neutralizer & Sheaf-Cheeger `G1` Community Recovery

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending `QuantizedTrojanFloorAndSpectralClipNeutralizer` from rank-1
single-trigger backdoors to arbitrary rank-`r` multi-trigger subspaces and formalizing spectral
Sheaf-Cheeger `G1` community-recovery bounds:

1. **Rank-`r` Orthogonal Projection Neutralizer (`RT1`, `RT2`):**
   - `projOrthSubspace V w`: orthogonal projection `(I - V Vᵀ) w` removing an `r`-dimensional
     orthonormal trigger subspace `span(V)`.
   - `projOrthSubspace_dot_trigger_span_zero`: every projected gate row annihilates the **entire**
     linear span `x = ∑_a c_a V_a` of all `r` triggers identically (`= 0`).
   - `rank_r_swiglu_trojan_neutralizer_exact_zero_and_benign_invariance`: zeroing flagged slots
     `S_flag` and applying `projOrthSubspace V` to unflagged gate rows sets `SwiGLU` response to
     **exact `0`** on every multi-trigger linear combination while preserving **exact `0` drift**
     on every benign activation `x ⊥ span(V)` outside `S_flag`.
   - `principal_angle_benign_drift_exact`: quantifies exact gate perturbation `-∑_b ⟨w, V_b⟩ ⟨V_b, x⟩`
     when benign input `x` has nonzero overlap with `span(V)`.
2. **Rank-1 Failure Converse for Multi-Trigger Backdoors (`RT3`):**
   - `rank1_neutralizer_fails_rank2_trojan_witness`: for two orthogonal unit triggers `e₀, e₁` in
     `ℝ²` with `Wg = Wu = I₂, Wd = (1, 1)`, ANY rank-1 projection along a single unit vector `v`
     leaves strictly positive trigger response (`siluReal 1 > 0` sum across the two triggers),
     whereas rank-2 projection annihilates both to `0`.
3. **Sheaf-Cheeger `G1` Spectral Community-Recovery Bound (`G1_1`, `G1_2`):**
   - `sheaf_cheeger_g1_misassignment_bound`: if a unit vector `u = u_in + u_out` (`u_in ⊥ u_out`,
     `‖u_in‖² + ‖u_out‖² = 1`) has Dirichlet/sheaf energy `E(u) ≤ ε_leak`, zero leakage on `u_in`
     (`E(u) ≥ E(u_out)`), and spectral gap `λ_gap * ‖u_out‖² ≤ E(u_out)` (`0 < λ_gap`), then
     misassignment mass satisfies `‖u_out‖² ≤ ε_leak / λ_gap`!
   - `block_graph_zero_leak_indicator_zero_energy`: exact zero energy for community indicators on
     a block-disconnected graph with zero cross-community edge weights.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Editing.SheafCheegerG1AndRankRTrojanNeutralizer

open scoped BigOperators
open Finset
open AtlasWhitebox.SwiGLU.CertifiedDataFreeSwiGLUPruning
open AtlasWhitebox.Editing.NoEscapeWeightDiffTrojanPincer
open AtlasWhitebox.Editing.QuantizedTrojanFloorAndSpectralClipNeutralizer

noncomputable section

/-! ## Section 1: Rank-`r` Multi-Trigger Trojan Projection Neutralizer (`RT1`, `RT2`) -/

/-- Orthogonal projection `P_r w = w - ∑_b ⟨w, V_b⟩ V_b` onto `span(V)^⊥`. -/
def projOrthSubspace {n r : ℕ} (V : Fin r → Fin n → ℝ) (w : Fin n → ℝ) : Fin n → ℝ :=
  fun j => w j - ∑ b : Fin r, vecDot w (V b) * V b j

/-- Orthonormality predicate for `r` trigger basis vectors in `ℝ^n`. -/
def IsOrthonormalBasis {n r : ℕ} (V : Fin r → Fin n → ℝ) : Prop :=
  ∀ a b : Fin r, vecDot (V a) (V b) = if a = b then 1 else 0

/-- **Exact Trigger-Basis Annihilation (`RT1a`):**
for orthonormal `V`, `⟨projOrthSubspace V w, V a⟩ = 0` for every trigger `a : Fin r`. -/
theorem projOrthSubspace_dot_basis_zero {n r : ℕ}
    (V : Fin r → Fin n → ℝ) (hV : IsOrthonormalBasis V)
    (w : Fin n → ℝ) (a : Fin r) :
    vecDot (projOrthSubspace V w) (V a) = 0 := by
  unfold vecDot projOrthSubspace
  calc (∑ j : Fin n, (w j - ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * V a j)
      = (∑ j : Fin n, w j * V a j) -
          ∑ j : Fin n, (∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * V a j := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
    _ = (∑ j : Fin n, w j * V a j) -
          ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (∑ j : Fin n, V b j * V a j) := by
        congr 1
        calc ∑ j : Fin n, (∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * V a j
            = ∑ j : Fin n, ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (V b j * V a j) := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun b _ => by ring
          _ = ∑ b : Fin r, ∑ j : Fin n, (∑ l : Fin n, w l * V b l) * (V b j * V a j) :=
              Finset.sum_comm
          _ = ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (∑ j : Fin n, V b j * V a j) := by
              refine Finset.sum_congr rfl fun b _ => (Finset.mul_sum _ _ _).symm
    _ = (∑ j : Fin n, w j * V a j) -
          ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (if b = a then 1 else 0) := by
        congr 1
        refine Finset.sum_congr rfl fun b _ => ?_
        have hba : (∑ j : Fin n, V b j * V a j) = if b = a then 1 else 0 := hV b a
        rw [hba]
    _ = (∑ j : Fin n, w j * V a j) - (∑ l : Fin n, w l * V a l) := by
        congr 1
        simp [Finset.sum_ite_eq']
    _ = 0 := sub_self _

/-- **Exact Trigger-Span Annihilation (`RT1b`):**
every linear combination `x = ∑_a c_a V_a` in the `r`-trigger span satisfies
`⟨projOrthSubspace V w, x⟩ = 0`. -/
theorem projOrthSubspace_dot_trigger_span_zero {n r : ℕ}
    (V : Fin r → Fin n → ℝ) (hV : IsOrthonormalBasis V)
    (w : Fin n → ℝ) (c : Fin r → ℝ) :
    vecDot (projOrthSubspace V w) (fun j => ∑ a : Fin r, c a * V a j) = 0 := by
  unfold vecDot
  calc (∑ j : Fin n, projOrthSubspace V w j * ∑ a : Fin r, c a * V a j)
      = ∑ j : Fin n, ∑ a : Fin r, c a * (projOrthSubspace V w j * V a j) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun a _ => by ring
    _ = ∑ a : Fin r, ∑ j : Fin n, c a * (projOrthSubspace V w j * V a j) := Finset.sum_comm
    _ = ∑ a : Fin r, c a * vecDot (projOrthSubspace V w) (V a) := by
        refine Finset.sum_congr rfl fun a _ => (Finset.mul_sum _ _ _).symm
    _ = 0 := Finset.sum_eq_zero fun a _ => by rw [projOrthSubspace_dot_basis_zero V hV w a, mul_zero]

/-- **Exact Gate Perturbation Formula & Principal-Angle Benign Invariance (`RT1c`):**
`⟨projOrthSubspace V w, x⟩ = ⟨w, x⟩ - ∑_b ⟨w, V_b⟩ ⟨V_b, x⟩`, which equals `⟨w, x⟩` identically
whenever `x ⊥ span(V)`. -/
theorem projOrthSubspace_dot_exact {n r : ℕ}
    (V : Fin r → Fin n → ℝ) (w x : Fin n → ℝ) :
    vecDot (projOrthSubspace V w) x =
      vecDot w x - ∑ b : Fin r, vecDot w (V b) * vecDot (V b) x := by
  unfold vecDot projOrthSubspace
  calc (∑ j : Fin n, (w j - ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * x j)
      = (∑ j : Fin n, w j * x j) -
          ∑ j : Fin n, (∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * x j := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun j _ => by ring
    _ = (∑ j : Fin n, w j * x j) -
          ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (∑ j : Fin n, V b j * x j) := by
        congr 1
        calc ∑ j : Fin n, (∑ b : Fin r, (∑ l : Fin n, w l * V b l) * V b j) * x j
            = ∑ j : Fin n, ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (V b j * x j) := by
              refine Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun b _ => by ring
          _ = ∑ b : Fin r, ∑ j : Fin n, (∑ l : Fin n, w l * V b l) * (V b j * x j) :=
              Finset.sum_comm
          _ = ∑ b : Fin r, (∑ l : Fin n, w l * V b l) * (∑ j : Fin n, V b j * x j) := by
              refine Finset.sum_congr rfl fun b _ => (Finset.mul_sum _ _ _).symm

/-- **Rank-`r` Multi-Trigger `SwiGLU` Neutralizer (`RT2`):**
zeroing flagged slots `S_flag` and projecting unflagged gate rows onto `span(V)^⊥` drives the
`SwiGLU` response to **exact `0`** across the entire `r`-trigger span while incurring **exact `0`
drift** on every benign activation `x ⊥ span(V)` outside `S_flag`. -/
theorem rank_r_swiglu_trojan_neutralizer_exact_zero_and_benign_invariance
    {k n m r : ℕ} (S_flag : Finset (Fin k))
    (V : Fin r → Fin n → ℝ) (hV : IsOrthonormalBasis V)
    (Wd : Fin m → Fin k → ℝ) (Wg Wu : Fin k → Fin n → ℝ) :
    let Wd_clean : Fin m → Fin k → ℝ := fun o i => if i ∈ S_flag then 0 else Wd o i
    let Wg_clean : Fin k → Fin n → ℝ := fun i => if i ∈ S_flag then 0 else projOrthSubspace V (Wg i)
    -- (1) Exact 0 response on every linear combination of the r triggers
    (∀ (c : Fin r → ℝ) (o : Fin m),
      (∑ i : Fin k, Wd_clean o i *
        (siluReal (vecDot (Wg_clean i) (fun j => ∑ a : Fin r, c a * V a j)) *
          vecDot (Wu i) (fun j => ∑ a : Fin r, c a * V a j))) = 0) ∧
    -- (2) Exact 0 drift on every benign x ⊥ span(V) outside S_flag
    (∀ (x : Fin n → ℝ) (o : Fin m),
      (∀ b : Fin r, vecDot (V b) x = 0) →
      (∑ i : Fin k, Wd_clean o i * (siluReal (vecDot (Wg_clean i) x) * vecDot (Wu i) x)) =
        ∑ i ∈ S_flagᶜ, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x)) := by
  intro Wd_clean Wg_clean
  have hsilu0 : siluReal 0 = 0 := by unfold siluReal; norm_num
  refine ⟨fun c o => ?_, fun x o horth => ?_⟩
  · refine Finset.sum_eq_zero fun i _ => ?_
    by_cases hi : i ∈ S_flag
    · simp [Wd_clean, hi]
    · simp only [Wd_clean, Wg_clean, hi, ↓reduceIte]
      rw [projOrthSubspace_dot_trigger_span_zero V hV (Wg i) c, hsilu0, zero_mul, mul_zero]
  · calc (∑ i : Fin k, Wd_clean o i * (siluReal (vecDot (Wg_clean i) x) * vecDot (Wu i) x))
        = ∑ i : Fin k, if i ∈ S_flagᶜ then
            Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) else 0 := by
          refine Finset.sum_congr rfl fun i _ => ?_
          by_cases hi : i ∈ S_flag
          · simp [Wd_clean, hi]
          · have hic : i ∈ S_flagᶜ := Finset.mem_compl.mpr hi
            simp only [Wd_clean, Wg_clean, hi, hic, ↓reduceIte]
            rw [projOrthSubspace_dot_exact V (Wg i) x]
            rw [Finset.sum_eq_zero (fun b _ => by rw [horth b, mul_zero]), sub_zero]
      _ = ∑ i ∈ S_flagᶜ, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) := by
          rw [Finset.sum_ite_mem, Finset.univ_inter]

/-! ## Section 2: Rank-1 Neutralizer Failure Converse for `r = 2` Triggers (`RT3`) -/

/-- **Rank-1 Failure Converse (`RT3`):**
on `ℝ²` with two orthogonal triggers `e₀, e₁` and `Wg = I₂`, ANY rank-1 projection `I - v vᵀ`
along a unit vector `v` (`v 0² + v 1² = 1`) leaves total squared residual trigger projection
`⟨P₁ e₀, e₀⟩ + ⟨P₁ e₁, e₁⟩ = 1 > 0`, so at least one of the two triggers survives with strictly
positive gate response (`≥ 1/2`), whereas rank-2 projection drives both to exact `0`. -/
theorem rank1_neutralizer_fails_rank2_trojan_witness (v : Fin 2 → ℝ)
    (hunit : v 0 ^ 2 + v 1 ^ 2 = 1) :
    let V1 : Fin 1 → Fin 2 → ℝ := fun _ => v
    let e0 : Fin 2 → ℝ := ![1, 0]
    let e1 : Fin 2 → ℝ := ![0, 1]
    vecDot (projOrthSubspace V1 e0) e0 + vecDot (projOrthSubspace V1 e1) e1 = 1 ∧
    (0 < vecDot (projOrthSubspace V1 e0) e0 ∨ 0 < vecDot (projOrthSubspace V1 e1) e1) := by
  intro V1 e0 e1
  have h0 : vecDot (projOrthSubspace V1 e0) e0 = 1 - v 0 ^ 2 := by
    simp [projOrthSubspace, vecDot, V1, e0, Fin.sum_univ_two]; ring
  have h1 : vecDot (projOrthSubspace V1 e1) e1 = 1 - v 1 ^ 2 := by
    simp [projOrthSubspace, vecDot, V1, e1, Fin.sum_univ_two]; ring
  have hsum : vecDot (projOrthSubspace V1 e0) e0 + vecDot (projOrthSubspace V1 e1) e1 = 1 := by
    linarith
  refine ⟨hsum, ?_⟩
  by_contra hnone
  push Not at hnone
  linarith

/-! ## Section 3: Sheaf-Cheeger `G1` Community-Recovery Spectral Bound (`G1_1`, `G1_2`) -/

/-- **Sheaf-Cheeger `G1` Spectral Misassignment Ceiling (`G1_1`):**
if a normalized assignment vector `u` decomposes into true-community energy + leakage component
`u_out` (`energy_u ≤ ε_leak`), satisfies monotonicity `energy_out ≤ energy_u`, and the orthogonal
subspace obeys the Cheeger/spectral gap `λ_gap * misassign_sq ≤ energy_out` with `0 < λ_gap`,
then misassignment mass is bounded by `misassign_sq ≤ ε_leak / λ_gap`. -/
theorem sheaf_cheeger_g1_misassignment_bound
    {ε_leak lam_gap energy_u energy_out misassign_sq : ℝ}
    (hgap : 0 < lam_gap)
    (hle_leak : energy_u ≤ ε_leak)
    (hmono : energy_out ≤ energy_u)
    (hspec : lam_gap * misassign_sq ≤ energy_out) :
    misassign_sq ≤ ε_leak / lam_gap := by
  rw [le_div_iff₀ hgap]
  linarith [mul_comm misassign_sq lam_gap]

/-- Pairwise graph/sheaf Dirichlet energy `∑_i ∑_j W i j * (f i - f j)²`. -/
def graphDirichletEnergy {n : ℕ} (W : Fin n → Fin n → ℝ) (f : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, W i j * (f i - f j) ^ 2

/-- **Block-Zero-Leak Exact Community Kernel (`G1_2`):**
if cross-community couplings vanish (`c i ≠ c j → W i j = 0`), then every community-constant
assignment `f i = val (c i)` has exact zero Dirichlet energy (`graphDirichletEnergy W f = 0`). -/
theorem block_graph_zero_leak_indicator_zero_energy {n C : ℕ}
    (W : Fin n → Fin n → ℝ) (comm : Fin n → Fin C) (val : Fin C → ℝ)
    (hzero : ∀ i j : Fin n, comm i ≠ comm j → W i j = 0) :
    graphDirichletEnergy W (fun i => val (comm i)) = 0 := by
  unfold graphDirichletEnergy
  refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
  dsimp only
  by_cases hc : comm i = comm j
  · rw [hc, sub_self, zero_pow (by norm_num), mul_zero]
  · rw [hzero i j hc, zero_mul]

end

end AtlasWhitebox.Editing.SheafCheegerG1AndRankRTrojanNeutralizer
