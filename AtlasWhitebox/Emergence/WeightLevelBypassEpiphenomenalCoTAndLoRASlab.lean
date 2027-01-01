import Mathlib
import FormalMathematics.TensorSpectrum.RepeatedBlockBypassAndLocalSlab
import AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
import AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
import AtlasWhitebox.Editing.LoRAGaugeOptimality
import AtlasWhitebox.RDT.RDTFiberSensitivityAndEditingLimits

/-!
# Weight-Level Bypass Epiphenomenal CoT & Two-Axis LoRA Thin-Slab Locality Separation

Wave 3 Capstone uniting `TensorSpectrum` (`RepeatedBlockBypassAndLocalSlab`), `Emergence`
(`ChainOfThoughtRDTExpansion`, `MultiscaleCausalEmergenceOfCoT`), `Editing`
(`LoRAGaugeOptimality`), and `RDT` (`RDTFiberSensitivityAndEditingLimits`), resting solely on
`[propext, Classical.choice, Quot.sound]` with `0 sorry`:

1. **Part 1 — Native Weight-Level Sufficient Condition for Epiphenomenal CoT (`TensorSpectrum × Emergence`):**
   - `cotBypassKernel`, `uniformCoTBypassKernel`, `cotChainAnswer`.
   - `uniformCoTBypassKernel_survival`: for an `n`-station repeated-block chain
     `A_j(c) = I_{C₀} ⊗ B_j + E_j(c)`, proves `C₀ R₀ - ∑_c ∑_j rank(E_j(c)) ≤ dim(K_unif)` and
     exact collapse of the full chain to the scratchpad-independent Kronecker chord
     `I_{C₀} ⊗ ∏ B_j` on `K_unif`.
   - `sharedSubspaceCoTBypassKernel_survival`: alphabet-size-independent bound
     `C₀ R₀ - ∑_j rank(U_j) ≤ dim(K_unif)` whenever every CoT perturbation `E_j(c)` factors
     through shared bottleneck kernels `ker(U_j) ≤ ker(E_j(c))`.
   - `weightLevel_bypass_implies_globally_epiphenomenal_and_zero_ce`: whenever prompt embeddings
     stay inside the surviving bypass kernel, proves **all five** causal-emergence collapses
     simultaneously (`IsProbLumpable Prod.fst ans`, global `IsEpiphenomenalCoT`, zero erasure TV
     & QIF gain, zero `cotCondMI`, and **`cotDeltaCP = 0`**).
   - `weightLevel_readout_kernel_bypass_zero_ce`: readout-invariance variant when the readout
     annihilates the perturbation image.
   - `genuine_composition_vs_rank1_bypass_separation_witness`: concrete `C₀ = 2, R₀ = 1, n = 1`
     non-vacuity witness separating zero causal emergence on the rank-1 bypass kernel (`e₀ ∈ K`)
     from strictly positive emergence `1 / (4 log 2) ≤ cotDeltaCP` (`¬ IsEpiphenomenalCoT`) on
     the orthogonal genuine-composition channel (`e₁ ∉ K`).
2. **Part 2 — Two-Axis LoRA Thin-Slab Locality Separation (`TensorSpectrum × Editing × RDT`):**
   - `twoAxis_lora_thinSlab_locality_certificate`: fuses `lora_rank_r_H1_change_le`,
     `localSlab_edit_overhead_exponential_damping`, `localSlab_vs_global_edit_strict_separation`,
     and the contrapositive of `minEditNorm_cech_nerve_change` into a unified 4-property locality
     certificate (sheaf `H¹` cap `≤ r`, exponential spectral damping `≤ (2τ / ln 2) 2^{-c/2}`,
     strict separation from equal-budget global edits, and exact winner-cell + Čech nerve invariance
     for `‖Δθ‖ < η₀ / (2 L_θ)`).
   - `twoAxis_lora_zeroCollateral_thinSlab_certificate`: extends with `lora_zero_leakage_iff_A_zero_leakage`.
   - `thinSlab_lora_damping_beats_global_threshold`: explicit spectral-gap threshold pushing
     thin-slab overhead below arbitrary `ε > 0` while global edits suffer `slabOverhead Δ_glob 0 = Δ_glob`.

Extent: pure `NO DATA` / `law`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Emergence.WeightLevelBypassEpiphenomenalCoTAndLoRASlab

open scoped BigOperators
open Finset
open FormalMathematics.TensorSpectrum.RepeatedBlockBypassAndLocalSlab
open AtlasWhitebox.Emergence.ChainOfThoughtRDTExpansion
open AtlasWhitebox.Emergence.MultiscaleCausalEmergenceOfCoT
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.StochasticQIFResponseQuotient
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open AtlasWhitebox.Editing.LoRAGaugeOptimality
open AtlasWhitebox.RDT.RDTFiberSensitivityAndEditingLimits
open SequenceOptim.Training.TrainingRDTBifurcationBarriers

/-! ## Part 1: Native Weight-Level Bypass Certificate for Epiphenomenal CoT -/

section WeightLevelEpiphenomenalCoT

/-- Per-scratchpad bypass kernel `K(c) = ⋂_j ker(E_j(c) ∘ prefixProd (I ⊗ B) j)` in
`V = Fin C₀ → Fin R₀ → ℝ`. -/
def cotBypassKernel {C : Type*} {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (c : C) : Submodule ℝ (Fin C₀ → Fin R₀ → ℝ) :=
  ⨅ j : Fin n, LinearMap.ker ((E c j).comp (prefixProd (fun k => kroneckerLeft (B k)) j))

/-- Uniform CoT bypass kernel `K_unif = ⋂_c K(c)` surviving across ALL scratchpads `c : C`. -/
def uniformCoTBypassKernel {C : Type*} {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ)) :
    Submodule ℝ (Fin C₀ → Fin R₀ → ℝ) :=
  ⨅ c : C, cotBypassKernel B E c

/-- Raw-weight answer channel produced by encoding prompt `p` into `Fin C₀ → Fin R₀ → ℝ`,
running the `n`-layer CoT-perturbed repeated-block chain `∏_j (I_{C₀} ⊗ B_j + E_j(c))`, and
applying readout `readout`. -/
def cotChainAnswer {P C A : Type*} {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (enc : P → Fin C₀ → Fin R₀ → ℝ)
    (readout : (Fin C₀ → Fin R₀ → ℝ) → A → ℝ) : P × C → A → ℝ :=
  fun pc => readout (chainProd (fun j => kroneckerLeft (B j) + E pc.2 j) (enc pc.1))

private lemma finrank_iInf_ker_fintype_ge {K V ι : Type*} [Field K] [AddCommGroup V]
    [Module K V] [FiniteDimensional K V] [Fintype ι] (T : ι → V →ₗ[K] V) :
    Module.finrank K V - ∑ i : ι, Module.finrank K (LinearMap.range (T i)) ≤
      Module.finrank K (⨅ i : ι, LinearMap.ker (T i) : Submodule K V) := by
  let e : ι ≃ Fin (Fintype.card ι) := Fintype.equivFin ι
  have hbase := finrank_iInf_ker_ge (fun k : Fin (Fintype.card ι) => T (e.symm k))
  have hsum : ∑ k : Fin (Fintype.card ι), Module.finrank K (LinearMap.range (T (e.symm k))) =
      ∑ i : ι, Module.finrank K (LinearMap.range (T i)) :=
    Equiv.sum_comp e.symm (fun i => Module.finrank K (LinearMap.range (T i)))
  have hinf : (⨅ k : Fin (Fintype.card ι), LinearMap.ker (T (e.symm k)) : Submodule K V) =
      (⨅ i : ι, LinearMap.ker (T i) : Submodule K V) := by
    ext x; simp only [Submodule.mem_iInf]
    exact ⟨fun h i => by simpa using h (e i), fun h k => h (e.symm k)⟩
  rwa [hsum, hinf] at hbase

/-- **Uniform CoT Bypass Kernel Survival (Finite Scratchpad Alphabet):**
across any finite scratchpad set `C`, the uniform bypass kernel `K_unif = ⋂_c K(c)` has dimension
at least `C₀ R₀ - ∑_{c, j} rank(E_j(c))`, and on `K_unif` the full `n`-layer chain collapses
identically to the scratchpad-independent Kronecker chord `I_{C₀} ⊗ ∏ B_j`. -/
theorem uniformCoTBypassKernel_survival {C : Type*} [Fintype C] {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ)) :
    let V := Fin C₀ → Fin R₀ → ℝ
    let L : Fin n → V →ₗ[ℝ] V := fun j => kroneckerLeft (B j)
    let K_unif : Submodule ℝ V := ⨅ c : C, ⨅ j : Fin n, LinearMap.ker ((E c j).comp (prefixProd L j))
    C₀ * R₀ - ∑ c : C, ∑ j : Fin n, Module.finrank ℝ (LinearMap.range (E c j)) ≤
        Module.finrank ℝ K_unif ∧
      (∀ x ∈ K_unif, ∀ c : C,
        chainProd (fun j => kroneckerLeft (B j) + E c j) x = kroneckerLeft (chainProd B) x) := by
  intro V L K_unif
  have hdimV : Module.finrank ℝ V = C₀ * R₀ := by
    dsimp only [V]
    rw [Module.finrank_pi_fintype]
    simp
  constructor
  · have hinf_eq : K_unif = ⨅ p : C × Fin n, LinearMap.ker ((E p.1 p.2).comp (prefixProd L p.2)) := by
      ext x; simp only [K_unif, Submodule.mem_iInf, Prod.forall]
    have hge := finrank_iInf_ker_fintype_ge (fun p : C × Fin n => (E p.1 p.2).comp (prefixProd L p.2))
    have hle_sum : ∑ p : C × Fin n, Module.finrank ℝ (LinearMap.range ((E p.1 p.2).comp (prefixProd L p.2))) ≤
        ∑ c : C, ∑ j : Fin n, Module.finrank ℝ (LinearMap.range (E c j)) := by
      rw [Fintype.sum_prod_type]
      exact Finset.sum_le_sum fun c _ => Finset.sum_le_sum fun j _ =>
        finrank_range_comp_le_left (E c j) (prefixProd L j)
    rw [hdimV, ← hinf_eq] at hge
    exact le_trans (Nat.sub_le_sub_left hle_sum (C₀ * R₀)) hge
  · intro x hx c
    have hxc : x ∈ ⨅ j : Fin n, LinearMap.ker ((E c j).comp (prefixProd L j)) := by
      rw [Submodule.mem_iInf] at hx; exact hx c
    exact (repeatedBlock_kronecker_bypass_kernel_survival B (E c)).2 x hxc

/-- **Shared-Bottleneck CoT Bypass Kernel Survival (Independent of Scratchpad Alphabet Size `|C|`):**
even for arbitrarily large or infinite scratchpad sets `C`, whenever every scratchpad perturbation
`E_j(c)` factors through a shared layer-`j` injection bottleneck `U_j` (`ker U_j ≤ ker(E_j(c))`),
the uniform bypass kernel satisfies `C₀ R₀ - ∑_j rank(U_j) ≤ dim(K_unif)` independently of `|C|`. -/
theorem sharedSubspaceCoTBypassKernel_survival {C : Type*} {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (U : Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (hker : ∀ c : C, ∀ j : Fin n, LinearMap.ker (U j) ≤ LinearMap.ker (E c j)) :
    let V := Fin C₀ → Fin R₀ → ℝ
    let L : Fin n → V →ₗ[ℝ] V := fun j => kroneckerLeft (B j)
    let K_unif : Submodule ℝ V := ⨅ c : C, ⨅ j : Fin n, LinearMap.ker ((E c j).comp (prefixProd L j))
    C₀ * R₀ - ∑ j : Fin n, Module.finrank ℝ (LinearMap.range (U j)) ≤
        Module.finrank ℝ K_unif ∧
      (∀ x ∈ K_unif, ∀ c : C,
        chainProd (fun j => kroneckerLeft (B j) + E c j) x = kroneckerLeft (chainProd B) x) := by
  intro V L K_unif
  constructor
  · have hU := repeatedBlock_kronecker_bypass_kernel_survival B U
    have hsub : (⨅ j : Fin n, LinearMap.ker ((U j).comp (prefixProd L j)) : Submodule ℝ V) ≤ K_unif := by
      intro x hx
      simp only [K_unif, Submodule.mem_iInf, LinearMap.mem_ker, LinearMap.comp_apply] at hx ⊢
      intro c j
      exact hker c j (hx j)
    exact le_trans hU.1 (Submodule.finrank_mono hsub)
  · intro x hx c
    have hxc : x ∈ ⨅ j : Fin n, LinearMap.ker ((E c j).comp (prefixProd L j)) := by
      rw [Submodule.mem_iInf] at hx; exact hx c
    exact (repeatedBlock_kronecker_bypass_kernel_survival B (E c)).2 x hxc

/-- **Master Fusion 1 — Native Weight-Level Bypass Implies Global Epiphenomenality & Zero Causal Emergence:**
whenever prompt embeddings `enc p` lie in the surviving bypass kernel (`∀ p c j, E_j(c) (prefixProd L j (enc p)) = 0`),
the raw-weight CoT answer channel `ans = cotChainAnswer B E enc readout` collapses on ALL FIVE
information-theoretic and RDT faithfulness axes:
1. Erasure dynamical lumpability (`IsProbLumpable Prod.fst ans`),
2. Global epiphenomenality for EVERY stochastic scratchpad generator `q`,
3. Zero erasure TV distance & zero QIF vulnerability gain for every prior `μ` and gain `g`,
4. Zero conditional scratchpad mutual information `cotCondMI q ans p = 0`, and
5. **Zero multiscale causal emergence `cotDeltaCP q ans = 0`**! -/
theorem weightLevel_bypass_implies_globally_epiphenomenal_and_zero_ce
    {P C A W : Type*} [Fintype P] [Fintype C] [DecidableEq C] [Fintype A] [Fintype W] [Nonempty W]
    {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (enc : P → Fin C₀ → Fin R₀ → ℝ)
    (readout : (Fin C₀ → Fin R₀ → ℝ) → A → ℝ)
    (henc : ∀ p : P, ∀ c : C, ∀ j : Fin n,
      E c j (prefixProd (fun k => kroneckerLeft (B k)) j (enc p)) = 0) :
    let ans : P × C → A → ℝ := cotChainAnswer B E enc readout
    IsProbLumpable (Prod.fst : P × C → P) ans ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q → IsEpiphenomenalCoT q ans) ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q →
      (∀ p c, tvDist (ans (p, c)) (cotMarginal q ans p) = 0) ∧
      (∀ (μ : P × C → ℝ) (g : W → (P × C) → ℝ),
        postGVuln μ ans g = postGVuln μ (fun pc => cotMarginal q ans pc.1) g)) ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q → ∀ p : P, cotCondMI q ans p = 0) ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q → IsStochasticChannel ans → cotDeltaCP q ans = 0) := by
  intro ans
  have hconst : ∀ (p : P) (c : C) (a : A), ans (p, c) a = readout (kroneckerLeft (chainProd B) (enc p)) a := by
    intro p c a
    have hmem : enc p ∈ cotBypassKernel B E c := by
      simp only [cotBypassKernel, Submodule.mem_iInf, LinearMap.mem_ker, LinearMap.comp_apply]
      exact henc p c
    have hcol := (repeatedBlock_kronecker_bypass_kernel_survival B (E c)).2 (enc p) hmem
    simp only [ans, cotChainAnswer, hcol]
  have hlump : IsProbLumpable (Prod.fst : P × C → P) ans :=
    (globally_epiphenomenal_iff_erasure_lumpable ans).2.mpr
      ⟨fun p => readout (kroneckerLeft (chainProd B) (enc p)), hconst⟩
  have hepi : ∀ q : P → C → ℝ, IsStochasticChannel q → IsEpiphenomenalCoT q ans :=
    (globally_epiphenomenal_iff_erasure_lumpable ans).1.mp hlump
  refine ⟨hlump, hepi, fun q hq => epiphenomenal_zero_erasure_tv_and_qif_gain hq hlump,
    fun q hq p => epiphenomenal_zero_cond_mi hq (hepi q hq) p, ?_⟩
  intro q hq hans
  rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans]
  have hsum0 : ∑ p : P, cotCondMI q ans p = 0 :=
    Finset.sum_eq_zero fun p _ => epiphenomenal_zero_cond_mi hq (hepi q hq) p
  rw [hsum0, mul_zero, zero_div]

/-- **Readout-Factored Weight-Level Bypass Variant:**
even if `enc p` does not lie in `K_unif`, if the readout is blind to the CoT perturbation
discrepancy `chainProd (L + E(c)) (enc p) - chainProd L (enc p)`, the exact same erasure
lumpability, global epiphenomenality, and `cotDeltaCP = 0` collapse holds. -/
theorem weightLevel_readout_kernel_bypass_zero_ce
    {P C A : Type*} [Fintype P] [Fintype C] [DecidableEq C] [Fintype A]
    {C₀ R₀ n : ℕ}
    (B : Fin n → (Fin R₀ → ℝ) →ₗ[ℝ] (Fin R₀ → ℝ))
    (E : C → Fin n → (Fin C₀ → Fin R₀ → ℝ) →ₗ[ℝ] (Fin C₀ → Fin R₀ → ℝ))
    (enc : P → Fin C₀ → Fin R₀ → ℝ)
    (readout : (Fin C₀ → Fin R₀ → ℝ) → A → ℝ)
    (hblind : ∀ (p : P) (c : C) (a : A),
      readout (chainProd (fun j => kroneckerLeft (B j) + E c j) (enc p)) a =
        readout (kroneckerLeft (chainProd B) (enc p)) a) :
    let ans : P × C → A → ℝ := cotChainAnswer B E enc readout
    IsProbLumpable (Prod.fst : P × C → P) ans ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q → IsEpiphenomenalCoT q ans) ∧
    (∀ q : P → C → ℝ, IsStochasticChannel q → IsStochasticChannel ans → cotDeltaCP q ans = 0) := by
  intro ans
  have hlump : IsProbLumpable (Prod.fst : P × C → P) ans :=
    (globally_epiphenomenal_iff_erasure_lumpable ans).2.mpr
      ⟨fun p => readout (kroneckerLeft (chainProd B) (enc p)), hblind⟩
  have hepi : ∀ q : P → C → ℝ, IsStochasticChannel q → IsEpiphenomenalCoT q ans :=
    (globally_epiphenomenal_iff_erasure_lumpable ans).1.mp hlump
  refine ⟨hlump, hepi, fun q hq hans => ?_⟩
  rw [cotDeltaCP_eq_avg_cotCondMI_div_log hq hans]
  have hsum0 : ∑ p : P, cotCondMI q ans p = 0 :=
    Finset.sum_eq_zero fun p _ => epiphenomenal_zero_cond_mi hq (hepi q hq) p
  rw [hsum0, mul_zero, zero_div]

/-- **Concrete Non-Vacuity Separation Witness (Rank-1 Bypass vs. Orthogonal Genuine Composition):**
on `C₀ = 2, R₀ = 1, n = 1, P = Unit, C = Bool, A = Bool` with repeated-block backbone `B_0 = I₁`
and rank-`1` CoT injection `E(false) = 0`, `E(true)(x) = (0, x 1 0)`:
1. The uniform bypass kernel `K_unif` has `dim K_unif ≥ 2 - 1 = 1` and contains `e₀ = (1, 0)`;
2. Encoding onto `e₀ ∈ K_unif` yields `IsEpiphenomenalCoT q ans_bypass` AND **`cotDeltaCP q ans_bypass = 0`**;
3. Encoding onto the orthogonal channel `e₁ = (0, 1) ∉ K_unif` yields **`¬ IsEpiphenomenalCoT q ans_genuine`**
   AND **`1 / (4 * Real.log 2) ≤ cotDeltaCP q ans_genuine`** (`0 < cotDeltaCP q ans_genuine`)! -/
theorem genuine_composition_vs_rank1_bypass_separation_witness :
    let B : Fin 1 → (Fin 1 → ℝ) →ₗ[ℝ] (Fin 1 → ℝ) := fun _ => LinearMap.id
    let E : Bool → Fin 1 → (Fin 2 → Fin 1 → ℝ) →ₗ[ℝ] (Fin 2 → Fin 1 → ℝ) := fun c _ =>
      if c then
        { toFun := fun x i j => if i = 1 then x 1 j else 0
          map_add' := fun x y => by ext i j; by_cases hi : i = 1 <;> simp [hi]
          map_smul' := fun r x => by ext i j; by_cases hi : i = 1 <;> simp [hi] }
      else 0
    let e₀ : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 0 then 1 else 0
    let e₁ : Fin 2 → Fin 1 → ℝ := fun i _ => if i = 1 then 1 else 0
    let readout : (Fin 2 → Fin 1 → ℝ) → Bool → ℝ := fun v a =>
      if v 1 0 = 2 then (if a = true then 1 else 0)
      else if v 1 0 = 1 then (if a = false then 1 else 0)
      else 1 / 2
    let q : Unit → Bool → ℝ := fun _ _ => 1 / 2
    let ansBypass := cotChainAnswer B E (fun _ => e₀) readout
    let ansGenuine := cotChainAnswer B E (fun _ => e₁) readout
    1 ≤ Module.finrank ℝ (uniformCoTBypassKernel B E) ∧
    (IsEpiphenomenalCoT q ansBypass ∧ cotDeltaCP q ansBypass = 0) ∧
    (¬ IsEpiphenomenalCoT q ansGenuine ∧ (1 / (4 * Real.log 2)) ≤ cotDeltaCP q ansGenuine ∧
      0 < cotDeltaCP q ansGenuine) := by
  intro B E e₀ e₁ readout q ansBypass ansGenuine
  have hq : IsStochasticChannel q := fun _ => ⟨fun _ => by norm_num [q], by simp [q]⟩
  have hK_e0 : ∀ c : Bool, ∀ j : Fin 1,
      E c j (prefixProd (fun k => kroneckerLeft (B k)) j e₀) = 0 := by
    intro c j; fin_cases j; cases c
    · simp [E, prefixProd]
    · ext i k; by_cases hi : i = 1 <;> simp [E, prefixProd, chainProd, e₀, hi]
  have hdim_ge : 1 ≤ Module.finrank ℝ (uniformCoTBypassKernel B E) := by
    have hmem : e₀ ∈ uniformCoTBypassKernel B E := by
      simp only [uniformCoTBypassKernel, cotBypassKernel, Submodule.mem_iInf,
        LinearMap.mem_ker, LinearMap.comp_apply]
      exact hK_e0
    have hne : e₀ ≠ 0 := fun h0 => by have := congr_fun (congr_fun h0 0) 0; simp [e₀] at this
    have hspan_le : Submodule.span ℝ {e₀} ≤ uniformCoTBypassKernel B E := by
      rw [Submodule.span_le]; rintro _ rfl; exact hmem
    have h1 : Module.finrank ℝ (Submodule.span ℝ {e₀}) = 1 := finrank_span_singleton hne
    have hle := Submodule.finrank_mono hspan_le
    rwa [h1] at hle
  have hBypass_eval : ∀ (c : Bool) (a : Bool), ansBypass ((), c) a = 1 / 2 := by
    intro c a
    have hmem : e₀ ∈ cotBypassKernel B E c := by
      simp only [cotBypassKernel, Submodule.mem_iInf, LinearMap.mem_ker, LinearMap.comp_apply]
      exact hK_e0 c
    have hcol := (repeatedBlock_kronecker_bypass_kernel_survival B (E c)).2 e₀ hmem
    have hval : kroneckerLeft (chainProd B) e₀ 1 0 = 0 := by
      simp [chainProd, kroneckerLeft, B, e₀]
    simp only [ansBypass, cotChainAnswer, hcol, readout, hval]
    norm_num
  have hansB : IsStochasticChannel ansBypass := fun ⟨_, c⟩ =>
    ⟨fun a => by rw [hBypass_eval c a]; norm_num, by simp [hBypass_eval]⟩
  have hB_res := weightLevel_bypass_implies_globally_epiphenomenal_and_zero_ce (P := Unit) (W := Unit)
    B E (fun _ : Unit => e₀) readout (fun _ => hK_e0)
  have hGen_false : ∀ a : Bool, ansGenuine ((), false) a = if a = false then 1 else 0 := by
    intro a
    have hval : chainProd (fun j => kroneckerLeft (B j) + E false j) e₁ 1 0 = 1 := by
      simp [chainProd, kroneckerLeft, B, E, e₁]
    simp only [ansGenuine, cotChainAnswer, readout, hval]; norm_num
  have hGen_true : ∀ a : Bool, ansGenuine ((), true) a = if a = true then 1 else 0 := by
    intro a
    have hval : chainProd (fun j => kroneckerLeft (B j) + E true j) e₁ 1 0 = 2 := by
      simp [chainProd, kroneckerLeft, B, E, e₁]; norm_num
    simp only [ansGenuine, cotChainAnswer, readout, hval]; norm_num
  have hansG : IsStochasticChannel ansGenuine := fun ⟨_, c⟩ => by
    cases c
    · exact ⟨fun a => by rw [hGen_false]; split_ifs <;> norm_num, by simp [hGen_false]⟩
    · exact ⟨fun a => by rw [hGen_true]; split_ifs <;> norm_num, by simp [hGen_true]⟩
  have hmargG : ∀ a : Bool, cotMarginal q ansGenuine () a = 1 / 2 := fun a => by
    cases a <;> simp [cotMarginal, q, hGen_false, hGen_true]
  have hnot_epi : ¬ IsEpiphenomenalCoT q ansGenuine := fun hepi => by
    have h1 := hepi () true (by norm_num [q]) true
    rw [hGen_true true, hmargG true] at h1; norm_num at h1
  have hpinsker := cotDeltaCP_ge_pinsker_tv_sq hq hansG (by simp) (by simp)
  have htv_f : tvDist (ansGenuine ((), false)) (cotMarginal q ansGenuine ()) = 1 / 2 := by
    unfold tvDist; simp [hGen_false, hmargG]; norm_num
  have htv_t : tvDist (ansGenuine ((), true)) (cotMarginal q ansGenuine ()) = 1 / 2 := by
    unfold tvDist; simp [hGen_true, hmargG]; norm_num
  have hlb : 1 / (4 * Real.log 2) ≤ cotDeltaCP q ansGenuine := by
    have hsum_eq : ((1 / (Fintype.card Unit : ℝ)) *
        ∑ p : Unit, ∑ c : Bool, q p c * (tvDist (ansGenuine (p, c)) (cotMarginal q ansGenuine p)) ^ 2) /
          Real.log (Fintype.card Bool : ℝ) = 1 / (4 * Real.log 2) := by
      simp only [Fintype.card_unit, Fintype.card_bool, Nat.cast_one, Nat.cast_ofNat, div_one,
        one_mul, Fintype.sum_unique, Fintype.sum_bool, htv_f, htv_t, q]
      ring
    rwa [hsum_eq] at hpinsker
  have hpos : 0 < cotDeltaCP q ansGenuine :=
    lt_of_lt_of_le (div_pos one_pos (mul_pos (by norm_num) (Real.log_pos (by norm_num)))) hlb
  exact ⟨hdim_ge, ⟨hB_res.2.1 q hq, hB_res.2.2.2.2 q hq hansB⟩, ⟨hnot_epi, hlb, hpos⟩⟩

end WeightLevelEpiphenomenalCoT

/-! ## Part 2: Two-Axis LoRA Thin-Slab Locality Separation (`TensorSpectrum × Editing × RDT`) -/

section TwoAxisLoRALocality

/-- **Master Fusion 2 — Two-Axis LoRA Thin-Slab Locality Certificate:**
for ANY rank-`r` LoRA coboundary edit `δ' - δ = B ∘ A` confined to a thin slab (`0 < Δ_loc ≤ 2τ`,
`cτ ≤ g`, `Δ_loc < Δ_glob`) whose parameter displacement stays below the RDT margin wall
`‖Δθ‖ < η₀ / (2 L_θ)`, all four axes hold simultaneously:
1. **Sheaf Gluing Ceiling:** `|dim H¹(δ') - dim H¹(δ)| ≤ r` (`lora_rank_r_H1_change_le`);
2. **Exponential Spectral Damping:** `slabOverhead Δ_loc g ≤ (2τ / ln 2) · 2^{-c/2}`;
3. **Strict Global-Edit Separation:** `slabOverhead Δ_loc g < slabOverhead Δ_glob g` and
   `slabOverhead Δ_glob 0 = Δ_glob` (`localSlab_vs_global_edit_strict_separation`);
4. **Exact Čech Decision-Nerve & Winner-Cell Preservation:** every restricted strict decision cell
   and every finite Čech decision simplex on `K` is identically preserved (contrapositive of
   `minEditNorm_cech_nerve_change`). -/
theorem twoAxis_lora_thinSlab_locality_certificate
    {E₀ E₁ Θ X I : Type*}
    [AddCommGroup E₀] [Module ℝ E₀]
    [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    [SeminormedAddCommGroup Θ]
    {r C M : ℕ}
    (δ δ' : E₀ →ₗ[ℝ] E₁) (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A)
    {Δ_loc Δ_glob τ c g : ℝ}
    (hΔloc : 0 < Δ_loc) (hΔlt : Δ_loc < Δ_glob) (hc : 0 < c)
    (hg_pos : 0 < g) (hΔ_le : Δ_loc ≤ 2 * τ) (hg : c * τ ≤ g)
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ Δθ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ)
    (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ' : Θ, ∀ x ∈ K, ∀ a : Fin C, |f θ' x a - f θ₀ x a| ≤ L_θ * ‖θ' - θ₀‖)
    (hnorm : ‖Δθ‖ < η₀ / (2 * L_θ)) :
    |(Module.finrank ℝ (E₁ ⧸ LinearMap.range δ') : ℤ) -
        (Module.finrank ℝ (E₁ ⧸ LinearMap.range δ) : ℤ)| ≤ (r : ℤ) ∧
    slabOverhead Δ_loc g ≤ (2 * τ / Real.log 2) * (2 : ℝ) ^ (-(c / 2)) ∧
    slabOverhead Δ_loc g < slabOverhead Δ_glob g ∧
    (M : ℝ) * slabOverhead Δ_loc g ≤ (M : ℝ) * ((2 * τ / Real.log 2) * (2 : ℝ) ^ (-(c / 2))) ∧
    slabOverhead Δ_glob 0 = Δ_glob ∧
    (∀ a : Fin C, K ∩ strictWinnerSet f (θ₀ + Δθ) a = K ∩ strictWinnerSet f θ₀ a) ∧
    (∀ (U : I → Set X) (a : Fin C) (σ : Finset I),
      CechDecisionSimplex f (θ₀ + Δθ) K U a σ ↔ CechDecisionSimplex f θ₀ K U a σ) := by
  have hH1 := lora_rank_r_H1_change_le δ δ' A B hfac
  have hdamp := localSlab_edit_overhead_exponential_damping hΔloc hc hΔ_le hg
  have hsep := localSlab_vs_global_edit_strict_separation (M := M) hΔloc hΔlt hc hg_pos hΔ_le hg
  have hcells : ∀ a : Fin C, K ∩ strictWinnerSet f (θ₀ + Δθ) a = K ∩ strictWinnerSet f θ₀ a := by
    intro a; by_contra hne
    have hlb := minEditNorm_cech_nerve_change (I := I) f θ₀ Δθ hη hL hm hLip (Or.inl ⟨a, hne⟩)
    linarith
  have hnerve : ∀ (U : I → Set X) (a : Fin C) (σ : Finset I),
      CechDecisionSimplex f (θ₀ + Δθ) K U a σ ↔ CechDecisionSimplex f θ₀ K U a σ := by
    intro U a σ; by_contra hne
    have hlb := minEditNorm_cech_nerve_change f θ₀ Δθ hη hL hm hLip (Or.inr ⟨U, a, σ, hne⟩)
    linarith
  exact ⟨hH1, hdamp, hsep.1, hsep.2.1, hsep.2.2, hcells, hnerve⟩

/-- **Zero-Collateral Two-Axis Thin-Slab LoRA Certificate:**
adds `lora_zero_leakage_iff_A_zero_leakage` (`B * A * K₀ = 0 ↔ A * K₀ = 0` for injective `B`)
to the 4-axis thin-slab locality certificate, certifying zero protected-subspace leakage
simultaneously with `|Δdim H¹| ≤ r`, exponential slab damping, and Čech nerve invariance. -/
theorem twoAxis_lora_zeroCollateral_thinSlab_certificate
    {E₀ E₁ Θ X I : Type*}
    [AddCommGroup E₀] [Module ℝ E₀]
    [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    [SeminormedAddCommGroup Θ]
    {m r n p C M : ℕ}
    (B_mat : Matrix (Fin m) (Fin r) ℝ) (A_mat : Matrix (Fin r) (Fin n) ℝ)
    (K₀ : Matrix (Fin n) (Fin p) ℝ)
    (hinj : ∀ v : Fin r → ℝ, B_mat.mulVec v = 0 → v = 0)
    (hzeroA : A_mat * K₀ = 0)
    (δ δ' : E₀ →ₗ[ℝ] E₁) (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A)
    {Δ_loc Δ_glob τ c g : ℝ}
    (hΔloc : 0 < Δ_loc) (hΔlt : Δ_loc < Δ_glob) (hc : 0 < c)
    (hg_pos : 0 < g) (hΔ_le : Δ_loc ≤ 2 * τ) (hg : c * τ ≤ g)
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ Δθ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ)
    (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ' : Θ, ∀ x ∈ K, ∀ a : Fin C, |f θ' x a - f θ₀ x a| ≤ L_θ * ‖θ' - θ₀‖)
    (hnorm : ‖Δθ‖ < η₀ / (2 * L_θ)) :
    B_mat * A_mat * K₀ = 0 ∧
    |(Module.finrank ℝ (E₁ ⧸ LinearMap.range δ') : ℤ) -
        (Module.finrank ℝ (E₁ ⧸ LinearMap.range δ) : ℤ)| ≤ (r : ℤ) ∧
    slabOverhead Δ_loc g ≤ (2 * τ / Real.log 2) * (2 : ℝ) ^ (-(c / 2)) ∧
    slabOverhead Δ_loc g < slabOverhead Δ_glob g ∧
    (∀ a : Fin C, K ∩ strictWinnerSet f (θ₀ + Δθ) a = K ∩ strictWinnerSet f θ₀ a) ∧
    (∀ (U : I → Set X) (a : Fin C) (σ : Finset I),
      CechDecisionSimplex f (θ₀ + Δθ) K U a σ ↔ CechDecisionSimplex f θ₀ K U a σ) := by
  have hcert := twoAxis_lora_thinSlab_locality_certificate (I := I) (M := M) δ δ' A B hfac
    hΔloc hΔlt hc hg_pos hΔ_le hg f θ₀ Δθ hη hL hm hLip hnorm
  exact ⟨(lora_zero_leakage_iff_A_zero_leakage B_mat A_mat K₀ hinj).mpr hzeroA,
    hcert.1, hcert.2.1, hcert.2.2.1, hcert.2.2.2.2.2.1, hcert.2.2.2.2.2.2⟩

/-- **Quantitative Thin-Slab Damping Threshold vs. Global Edit Ceiling:**
for ANY target spectral overhead tolerance `ε > 0` and slab width `τ > 0`, once the spectral
gap satisfies `c ≥ 2 * log₂(2τ / (ε ln 2))` (and `c > 0`, `cτ ≤ g`), the thin-slab edit
overhead drops below `ε` (`slabOverhead Δ_loc g ≤ ε`), whereas an equal-budget global edit at
zero deficit suffers full `slabOverhead Δ_glob 0 = Δ_glob`. -/
theorem thinSlab_lora_damping_beats_global_threshold
    {Δ_loc Δ_glob τ c g ε : ℝ}
    (hΔloc : 0 < Δ_loc) (hτ : 0 < τ) (hc : 0 < c) (hε : 0 < ε)
    (hΔ_le : Δ_loc ≤ 2 * τ) (hg : c * τ ≤ g)
    (hc_ge : 2 * Real.logb 2 (2 * τ / (Real.log 2 * ε)) ≤ c) :
    slabOverhead Δ_loc g ≤ ε ∧ slabOverhead Δ_glob 0 = Δ_glob := by
  have hln2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have harg_pos : 0 < 2 * τ / (Real.log 2 * ε) := by positivity
  have hdamp := localSlab_edit_overhead_exponential_damping hΔloc hc hΔ_le hg
  have hexp_le : (2 : ℝ) ^ (-(c / 2)) ≤ (Real.log 2 * ε) / (2 * τ) := by
    have hneg : -(c / 2) ≤ -Real.logb 2 (2 * τ / (Real.log 2 * ε)) := by linarith
    calc
      (2 : ℝ) ^ (-(c / 2)) ≤ (2 : ℝ) ^ (-Real.logb 2 (2 * τ / (Real.log 2 * ε))) :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) hneg
      _ = ((2 : ℝ) ^ Real.logb 2 (2 * τ / (Real.log 2 * ε)))⁻¹ := Real.rpow_neg (by norm_num) _
      _ = (2 * τ / (Real.log 2 * ε))⁻¹ := by rw [Real.rpow_logb (by norm_num) (by norm_num) harg_pos]
      _ = (Real.log 2 * ε) / (2 * τ) := inv_div _ _
  have hmul : (2 * τ / Real.log 2) * (2 : ℝ) ^ (-(c / 2)) ≤ ε := by
    have h1 := mul_le_mul_of_nonneg_left hexp_le (by positivity : 0 ≤ 2 * τ / Real.log 2)
    have hsimp : (2 * τ / Real.log 2) * ((Real.log 2 * ε) / (2 * τ)) = ε := by
      field_simp [ne_of_gt hln2, ne_of_gt hτ]
    linarith
  exact ⟨le_trans hdamp hmul, slabOverhead_zero_deficit⟩

end TwoAxisLoRALocality

end AtlasWhitebox.Emergence.WeightLevelBypassEpiphenomenalCoTAndLoRASlab
