import Mathlib
import AtlasWhitebox.RDT.SubcomplexExcisionAccessibilityAndNerveDiscrepancy

/-!
# Pulse-Driven Topology Deformation, Four-Channel Persistence, Debt Traps & Streaming Gate Edits

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) formalization of D/F pulse topology deformation and the four-channel
persistence boundary:

1. **Signed Decomposed Edge Memory & Parameterized D-Write Boundary (`DF0`):**
   - `SignedEdgeMemory`: retains `base`, `facil ≤ 0`, and `inhib ≥ 0` separately (`effCost` vs.
     `hiddenTV = -facil + inhib`).
   - `applyDPracticeWrite`: parameterized by `ρ_D ≥ 0` — at `ρ_D = 0`, D produces zero persistent
     memory change (strict F-only persistence limit), whereas for `ρ_D > 0` D-traversal itself
     strictly lowers `effCost` without any F-pulse.
2. **D-Only Gate Triggering & Multi-Pass `R`-Loop Budget Collapse (`DF1`):**
   - `d_gate_trigger_rewrites_door_without_f`: once D-pulse accumulation crosses `threshold`,
     gate state flips immediately without waiting for F.
   - `multipass_r_loop_budget_collapse`: when Pass 1 costs `b₁` and Pass 2 costs `b₂` with
     `b₁ ≤ B - B_halt < b₁ + b₂`, Pass 1 executes while Pass 2 drops out of `K_avail(B - b₁)`.
3. **Countervailing Memory Non-Erasure & `affordability(B)` Relapse Asymmetry (`DF2`):**
   - `countervailing_memory_same_net_diverges_under_asymmetric_decay`: `(0, 0)` and `(-a, +a)`
     (`a > 0`) share identical net `effCost` at baseline, yet strictly diverge under any asymmetric
     retention `d_fac ≠ d_inh`.
   - `low_budget_affordability_unmasks_hidden_scar`: under `affordability(B) = B / (B + c_p + ε) < 1`,
     facilitation retention `aff` is strictly smaller than inhibition amplification `2 - aff`, so
     low budget strictly elevates effective cost on a countervailing scarred edge above an
     identically priced clean edge!
4. **Debt-Trap Finite-Step Halt & Generative-Edge Necessity (`DF3`):**
   - `positive_cost_debt_hits_halt_in_finite_steps`: every trajectory paying at least `c_min > 0`
     per step hits `B_halt` in finitely many steps.
   - `debt_recovery_requires_generative_step`: any finite trajectory moving from debt `B 0 < 0`
     to `B N ≥ 0` must contain at least one strictly negative-cost (generative) step `B(t+1) > B(t)`.
5. **Streaming Gate Editing Non-Commutativity & Credit-Delay Trace Expiry (`DF4`):**
   - `streaming_gate_edit_noncommutative`: online gate writes during traversal do not commute in
     general and cannot be collapsed into one order-independent batch update on `K₀`.
   - `credit_delay_trace_expiry_threshold`: under geometric trace decay `τ₀ * r^d` (`0 < r < 1`),
     for every positive match threshold `θ > 0`, there exists a finite critical delay `D` beyond
     which `τ₀ * r^d < θ` (trace-expiry no-edit regime).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.PulseTopologyDeformationAndPersistence

/-! ## Section 1: Signed Decomposed Edge Memory & Parameterized `ρ_D ≥ 0` Boundary (`DF0`) -/

/-- Edge memory retaining separate facilitation (`≤ 0`) and inhibition (`≥ 0`) components. -/
structure SignedEdgeMemory where
  base : ℝ
  facil : ℝ
  inhib : ℝ
  facil_nonpos : facil ≤ 0
  inhib_nonneg : 0 ≤ inhib

/-- Net effective signed traversal cost `C_eff = C_base + ΔC_facil + ΔC_inhib`. -/
def SignedEdgeMemory.effCost (m : SignedEdgeMemory) : ℝ :=
  m.base + m.facil + m.inhib

/-- Hidden total variation `|ΔC_facil| + |ΔC_inhib| = -ΔC_facil + ΔC_inhib ≥ 0`. -/
def SignedEdgeMemory.hiddenTV (m : SignedEdgeMemory) : ℝ :=
  (-m.facil) + m.inhib

/-- Parameterized D-pulse practice-facilitation write with strength `ρ_D ≥ 0`. -/
def applyDPracticeWrite (ρ_D : ℝ) (hρ : 0 ≤ ρ_D) (m : SignedEdgeMemory) : SignedEdgeMemory where
  base := m.base
  facil := m.facil - ρ_D
  inhib := m.inhib
  facil_nonpos := by linarith [m.facil_nonpos]
  inhib_nonneg := m.inhib_nonneg

/-- **Parameterized D-Persistence Boundary (`DF0`):**
    At `ρ_D = 0`, D-traversal leaves edge memory unchanged; for `ρ_D > 0`, D-traversal strictly
    lowers effective cost by `ρ_D` without any follow-up F-pulse. -/
theorem d_practice_write_persistence_dichotomy (m : SignedEdgeMemory) :
    (applyDPracticeWrite 0 le_rfl m = m) ∧
    (∀ ρ_D : ℝ, ∀ hρ : 0 < ρ_D,
      (applyDPracticeWrite ρ_D hρ.le m).effCost = m.effCost - ρ_D ∧
      (applyDPracticeWrite ρ_D hρ.le m).effCost < m.effCost) := by
  constructor
  · cases m; simp [applyDPracticeWrite]
  · intro ρ_D hρ
    unfold SignedEdgeMemory.effCost applyDPracticeWrite
    constructor <;> linarith

/-! ## Section 2: D-Only Gate Triggering & Multi-Pass `R`-Loop Budget Collapse (`DF1`) -/

/-- Conditional gate state updated by D-pulse target hits before any F-pulse fires. -/
structure GateLatchState where
  activation : ℝ
  threshold : ℝ
  doorOpen : Bool

/-- Single D-pulse target hit incrementing gate activation and flipping `doorOpen` on threshold. -/
noncomputable def stepGateOnDHit (g : GateLatchState) (gain : ℝ) : GateLatchState :=
  let act' := g.activation + gain
  { activation := act'
    threshold := g.threshold
    doorOpen := g.doorOpen || decide (g.threshold ≤ act') }

/-- **D-Only Gate Trigger Rewrites Door Topology Without F (`DF1a`):**
    When a closed gate accumulates `g.activation + gain ≥ g.threshold`, the D-pulse alone flips
    `doorOpen` from `false` to `true` independent of any outcome F-pulse. -/
theorem d_gate_trigger_rewrites_door_without_f (g : GateLatchState) (gain : ℝ)
    (hclosed : g.doorOpen = false) (hcross : g.threshold ≤ g.activation + gain) :
    (stepGateOnDHit g gain).doorOpen = true := by
  simp [stepGateOnDHit, hclosed, hcross]

/-- **Multi-Pass `R`-Loop Budget Collapse (`DF1b`):**
    If Pass 1 costs `b₁ > 0` and Pass 2 costs `b₂ > 0` with `b₁ ≤ B - B_halt < b₁ + b₂`,
    then Pass 1 is affordable from `B`, while after Pass 1 spends `b₁`, Pass 2 exceeds the
    remaining margin `(B - b₁) - B_halt`, collapsing a 2-pass checking loop into a single pass. -/
theorem multipass_r_loop_budget_collapse (B B_halt b₁ b₂ : ℝ)
    (hpass1 : b₁ ≤ B - B_halt) (htight : B - B_halt < b₁ + b₂) :
    (b₁ ≤ B - B_halt) ∧ ¬ (b₂ ≤ (B - b₁) - B_halt) :=
  ⟨hpass1, by linarith⟩

/-! ## Section 3: Countervailing Memory Non-Erasure & `affordability(B)` Relapse (`DF2`) -/

/-- Budget affordability factor `B / (B + c_p + ε) ∈ [0, 1)`. -/
noncomputable def affordability (B c_p eps : ℝ) : ℝ :=
  B / (B + c_p + eps)

/-- **Countervailing Memory Same-Net Divergence (`DF2a`):**
    A clean baseline edge `(0, 0)` and a countervailing scarred edge `(-a, +a)` (`a > 0`) share
    the exact same net `effCost`, yet under any asymmetric facilitation/inhibition multipliers
    `d_fac ≠ d_inh` their updated net costs strictly diverge. -/
theorem countervailing_memory_same_net_diverges_under_asymmetric_decay
    (c_base a d_fac d_inh : ℝ) (ha : 0 < a) (hd : d_fac ≠ d_inh) :
    (c_base + 0 + 0 = c_base + (-a) + a) ∧
    (c_base + d_fac * 0 + d_inh * 0 ≠ c_base + d_fac * (-a) + d_inh * a) := by
  constructor
  · ring
  · intro heq
    have h1 : (d_inh - d_fac) * a = 0 := by linarith
    rcases mul_eq_zero.mp h1 with hdiff | ha0
    · exact hd (sub_eq_zero.mp hdiff).symm
    · linarith

/-- **Low-Budget Affordability Unmasks Hidden Inhibitory Scar (`DF2b`):**
    With `c_p > 0`, `eps > 0`, `B ≥ 0`, affordability satisfies `aff < 1`, hence `aff < 2 - aff`.
    Scaling facilitation by `aff` and inhibition by `2 - aff` leaves clean `(0, 0)` at `c_base`
    while strictly raising scarred `(-a, +a)` (`a > 0`) above `c_base`! -/
theorem low_budget_affordability_unmasks_hidden_scar
    (c_base a B c_p eps : ℝ) (ha : 0 < a) (hB : 0 ≤ B) (hcp : 0 < c_p) (heps : 0 < eps) :
    let aff := affordability B c_p eps
    (aff < 1) ∧
    (c_base + 0 + 0 = c_base + (-a) + a) ∧
    (c_base + aff * 0 + (2 - aff) * 0 < c_base + aff * (-a) + (2 - aff) * a) := by
  intro aff
  have hden : 0 < B + c_p + eps := by linarith
  have haff_lt : aff < 1 := by
    unfold aff affordability
    rw [div_lt_one hden]
    linarith
  refine ⟨haff_lt, by ring, ?_⟩
  have hgap : 0 < (2 - 2 * aff) * a := by
    have : 0 < 2 - 2 * aff := by linarith
    positivity
  linarith

/-! ## Section 4: Debt-Trap Finite-Step Halt & Generative-Edge Necessity (`DF3`) -/

/-- **Positive-Cost Debt Hits Halt in Finite Steps (`DF3a`):**
    If every step consumes at least `c_min > 0` (`B (t + 1) ≤ B t - c_min`), then `B` hits
    `B_halt` in finitely many steps. -/
theorem positive_cost_debt_hits_halt_in_finite_steps
    (B₀ B_halt c_min : ℝ) (hc : 0 < c_min)
    (B : ℕ → ℝ) (h0 : B 0 = B₀) (hstep : ∀ t, B (t + 1) ≤ B t - c_min) :
    ∃ N : ℕ, B N ≤ B_halt := by
  have hlin : ∀ t : ℕ, B t ≤ B₀ - (t : ℝ) * c_min := by
    intro t
    induction t with
    | zero => simp [h0]
    | succ t ih =>
      have hs := hstep t
      push_cast
      linarith
  obtain ⟨N, hN⟩ := exists_nat_gt ((B₀ - B_halt) / c_min)
  refine ⟨N, ?_⟩
  have hmul : B₀ - B_halt < (N : ℝ) * c_min := (div_lt_iff₀ hc).mp hN
  linarith [hlin N]

/-- **Generative-Edge Necessity for Debt Recovery (`DF3b`):**
    Any finite budget trajectory moving from debt `B 0 < 0` to non-negative budget `0 ≤ B N`
    must take at least one strictly budget-generating step (`B t < B (t + 1)`, i.e., `C_eff < 0`). -/
theorem debt_recovery_requires_generative_step
    (B : ℕ → ℝ) (N : ℕ) (hdebt : B 0 < 0) (hrec : 0 ≤ B N) :
    ∃ t < N, B t < B (t + 1) := by
  by_contra hno
  push Not at hno
  have hmono : ∀ k ≤ N, B k ≤ B 0 := by
    intro k hk
    induction k with
    | zero => exact le_rfl
    | succ k ih =>
      have hk' : k < N := Nat.lt_of_succ_le hk
      exact (hno k hk').trans (ih (Nat.le_of_lt hk'))
  linarith [hmono N le_rfl]

/-! ## Section 5: Streaming Gate Editing Non-Commutativity & Credit-Delay Expiry (`DF4`) -/

/-- **Streaming Gate Editing Non-Commutativity (`DF4a`):**
    When an online gate-1 write (`f₁`) modifies whether gate 2 (`f₂`) fires on the same trajectory,
    applying `f₁` then `f₂` produces a strictly different topology state than `f₂` then `f₁`. -/
theorem streaming_gate_edit_noncommutative :
    ∃ (f₁ f₂ : (Bool × Bool) → (Bool × Bool)) (s₀ : Bool × Bool),
      f₂ (f₁ s₀) ≠ f₁ (f₂ s₀) := by
  refine ⟨fun s => (true, s.2), fun s => (s.1, s.1), (false, false), ?_⟩
  decide

/-- **Credit-Delay Trace Expiry Threshold (`DF4b`):**
    Under geometric trace decay `τ₀ * r^d` with `0 ≤ r < 1` and positive match threshold `θ > 0`,
    there exists a finite delay `D` beyond which every feedback pulse arriving at delay `d ≥ D`
    misses the match gate (`τ₀ * r^d < θ`, producing no edit). -/
theorem credit_delay_trace_expiry_threshold
    (τ₀ r θ : ℝ) (hτ : 0 < τ₀) (hr0 : 0 ≤ r) (hr1 : r < 1) (hθ : 0 < θ) :
    ∃ D : ℕ, ∀ d : ℕ, D ≤ d → τ₀ * r ^ d < θ := by
  have hlim : Filter.Tendsto (fun d : ℕ => τ₀ * r ^ d) Filter.atTop (nhds 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1).const_mul τ₀
  have hev := (Metric.tendsto_atTop.mp hlim) θ hθ
  rcases hev with ⟨D, hD⟩
  refine ⟨D, fun d hd => ?_⟩
  have hdist := hD d hd
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (mul_nonneg hτ.le (pow_nonneg hr0 d))] at hdist
  exact hdist

end AtlasWhitebox.RDT.PulseTopologyDeformationAndPersistence
