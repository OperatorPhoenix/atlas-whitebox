import Mathlib
import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
import AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
import AtlasWhitebox.Emergence.AutoregressiveResponseRDT

/-!
# Capacity-Induced Macro Emergence and Micro Refinement

Information-theoretic chamber-capacity bottleneck (`causalPrimitives_le_log_ratio_of_chamber_factored`),
Zaslavsky hyperplane-arrangement aliasing ceilings (`zaslavsky_aliasing_cp_ceiling`,
`relu_chamber_cp_ceiling`), sub-threshold macro emergence vs. post-threshold micro refinement
(`capacity_induced_macro_emergence_and_micro_refinement`), and the explicit 2-D phase transition
witness (`scale_capacity_2d_phase_transition_witness`).
-/

set_option autoImplicit false

namespace AtlasWhitebox.Training.ScaleCapacityEmergenceLaw

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
open AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
open VerificationKernel.Foundations.Emergence.CausalEmergenceMultiscaleRDT
open AtlasWhitebox.Emergence.CausalEmergenceMultiscaleRDT
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open AtlasWhitebox.Emergence.AutoregressiveResponseRDT
open VerificationKernel.Foundations.Emergence.StochasticQIFResponseQuotient
open EconomicNetworks.Foundations.FiniteChannelQIFCore

noncomputable section

section CapacityInducedEmergence

/-- A stochastic channel `T : X → X → ℝ` is `K`-chamber factored via `φ : X → Fin K` if any two
micro-states mapped to the same chamber share identical transition rows. -/
def IsChamberFactored {X : Type*} (K : ℕ) (φ : X → Fin K) (T : X → X → ℝ) : Prop :=
  ∀ x₁ x₂ : X, φ x₁ = φ x₂ → T x₁ = T x₂

/-- **Pigeonhole Chamber Aliasing:** Whenever `K < |X|`, any assignment `φ : X → Fin K` aliases
two distinct micro-states with identical transition rows. -/
theorem pigeonhole_chamber_aliasing_of_lt_card {X : Type*} [Fintype X] {K : ℕ}
    (hlt : K < Fintype.card X) (φ : X → Fin K) (T : X → X → ℝ)
    (hfac : IsChamberFactored K φ T) :
    ∃ x₁ x₂ : X, x₁ ≠ x₂ ∧ φ x₁ = φ x₂ ∧ T x₁ = T x₂ := by
  have hcard : Fintype.card (Fin K) < Fintype.card X := by simpa [Fintype.card_fin] using hlt
  obtain ⟨x₁, x₂, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt φ hcard
  exact ⟨x₁, x₂, hne, heq, hfac x₁ x₂ heq⟩

private lemma chamber_fiber_mi_le_ent {X : Type*} [Fintype X] {K : ℕ}
    (hn : 2 ≤ Fintype.card X) (φ : X → Fin K) (T : X → X → ℝ)
    (hT : IsStochasticChannel T) (hfac : IsChamberFactored K φ T) :
    let p : Fin K → ℝ := fun k => ((Finset.univ.filter (fun x : X => φ x = k)).card : ℝ) / (Fintype.card X : ℝ)
    IsProbDist p ∧ shannonEnt (meanEffect T) - meanRowEnt T ≤ shannonEnt p := by
  classical
  have hn_pos : (0 : ℝ) < (Fintype.card X : ℝ) := by exact_mod_cast (show 0 < Fintype.card X by omega)
  let fiber : Fin K → Finset X := fun k => Finset.univ.filter (fun x : X => φ x = k)
  let p : Fin K → ℝ := fun k => ((fiber k).card : ℝ) / (Fintype.card X : ℝ)
  have hp : IsProbDist p := ⟨fun _ => by dsimp [p]; positivity, by
    dsimp [p]; rw [← Finset.sum_div]
    have hsum : ∑ k : Fin K, (fiber k).card = Fintype.card X := by
      simpa [fiber] using (Finset.card_eq_sum_card_fiberwise (f := φ)
        (s := Finset.univ) (t := Finset.univ) (fun x _ => Finset.mem_univ (φ x))).symm
    rw [show ∑ k : Fin K, ((fiber k).card : ℝ) = (Fintype.card X : ℝ) from by exact_mod_cast hsum,
      div_self hn_pos.ne']⟩
  have hfib_pos : ∀ x : X, 0 < p (φ x) := fun x => by
    have hx_mem : x ∈ fiber (φ x) := Finset.mem_filter.mpr ⟨Finset.mem_univ x, rfl⟩
    exact div_pos (by exact_mod_cast Finset.card_pos.mpr ⟨x, hx_mem⟩) hn_pos
  have hme_ge : ∀ x y : X, p (φ x) * T x y ≤ meanEffect T y := fun x y => by
    have hconst : ∑ x' ∈ fiber (φ x), T x' y = ((fiber (φ x)).card : ℝ) * T x y := by
      rw [Finset.sum_congr rfl (fun x' hx' => congrFun (hfac x' x (Finset.mem_filter.mp hx').2) y),
        Finset.sum_const, nsmul_eq_mul]
    have hsub := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ (fiber (φ x)))
      (fun x' _ _ => (hT x').1 y)
    unfold meanEffect; dsimp only [p]
    have hm := mul_le_mul_of_nonneg_left (hconst ▸ hsub) (by positivity : (0 : ℝ) ≤ 1 / (Fintype.card X : ℝ))
    linarith [show (1 / (Fintype.card X : ℝ)) * (((fiber (φ x)).card : ℝ) * T x y) =
      ((fiber (φ x)).card : ℝ) / (Fintype.card X : ℝ) * T x y by ring]
  have hrow : ∀ x : X, -shannonEnt (T x) - ∑ y : X, T x y * Real.log (meanEffect T y) ≤ -Real.log (p (φ x)) := fun x => by
    have hpt : ∀ y : X, T x y * Real.log (T x y) - T x y * Real.log (meanEffect T y) ≤ -(T x y * Real.log (p (φ x))) := fun y => by
      rcases eq_or_lt_of_le ((hT x).1 y) with h0 | hpos
      · rw [← h0]; simp
      · have hlog := Real.log_le_log (mul_pos (hfib_pos x) hpos) (hme_ge x y)
        rw [Real.log_mul (hfib_pos x).ne' hpos.ne'] at hlog
        have := mul_le_mul_of_nonneg_left (show Real.log (T x y) - Real.log (meanEffect T y) ≤ -Real.log (p (φ x)) by linarith) hpos.le
        linarith
    have hsum := Finset.sum_le_sum fun y (_ : y ∈ Finset.univ) => hpt y
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.sum_mul, (hT x).2, one_mul] at hsum
    unfold shannonEnt; linarith
  have havg := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun x (_ : x ∈ Finset.univ) => hrow x) (by positivity : (0 : ℝ) ≤ 1 / (Fintype.card X : ℝ))
  have hlhs : (1 / (Fintype.card X : ℝ)) * ∑ x : X, (-shannonEnt (T x) - ∑ y : X, T x y * Real.log (meanEffect T y)) =
      shannonEnt (meanEffect T) - meanRowEnt T := by
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, mul_sub]
    have h2 : (1 / (Fintype.card X : ℝ)) * ∑ x : X, ∑ y : X, T x y * Real.log (meanEffect T y) = -shannonEnt (meanEffect T) := by
      unfold shannonEnt meanEffect; rw [Finset.sum_comm, Finset.mul_sum, neg_neg]
      exact Finset.sum_congr rfl fun y _ => by rw [← Finset.sum_mul]; ring
    rw [h2]; unfold meanRowEnt; ring
  have hrhs : (1 / (Fintype.card X : ℝ)) * ∑ x : X, (-Real.log (p (φ x))) = shannonEnt p := by
    rw [Finset.sum_neg_distrib, mul_neg]
    have hfib_sum : ∑ x : X, Real.log (p (φ x)) = ∑ k : Fin K, ((fiber k).card : ℝ) * Real.log (p k) := by
      rw [← Finset.sum_fiberwise_of_maps_to (g := φ) (s := Finset.univ) (t := Finset.univ)
        (fun x _ => Finset.mem_univ (φ x))]
      exact Finset.sum_congr rfl fun k _ => by
        rw [Finset.sum_congr rfl (fun x hx => by rw [(Finset.mem_filter.mp hx).2]), Finset.sum_const, nsmul_eq_mul]
    rw [hfib_sum, Finset.mul_sum]; unfold shannonEnt
    exact congrArg Neg.neg (Finset.sum_congr rfl fun k _ => by dsimp only [p]; ring)
  exact ⟨hp, by rwa [hlhs, hrhs] at havg⟩

/-- **Information-Theoretic `K`-Chamber Capacity Ceiling on CE 2.0 `CP`:**
Any stochastic channel `T` on finite `X` (`|X| ≥ 2`) factoring through `K ≥ 1` chambers obeys
`causalPrimitives T ≤ Real.log K / Real.log |X|`. -/
theorem causalPrimitives_le_log_ratio_of_chamber_factored {X : Type*} [Fintype X] {K : ℕ}
    (hK : 1 ≤ K) (hn : 2 ≤ Fintype.card X) (φ : X → Fin K) (T : X → X → ℝ)
    (hT : IsStochasticChannel T) (hfac : IsChamberFactored K φ T) :
    causalPrimitives T ≤ Real.log (K : ℝ) / Real.log (Fintype.card X : ℝ) := by
  have hlogX_pos : 0 < Real.log (Fintype.card X : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card X by omega))
  obtain ⟨hp, hmi⟩ := chamber_fiber_mi_le_ent hn φ T hT hfac
  have hent_le := shannonEnt_le_log_card hp (by simpa [Fintype.card_fin] using hK)
  simp only [Fintype.card_fin] at hent_le
  rw [causalPrimitives_eq_mi_div_log]
  exact div_le_div_of_nonneg_right (le_trans hmi hent_le) hlogX_pos.le

/-- **Zaslavsky Aliasing `CP` Ceiling (`m < m*_micro`):**
Whenever `1 ≤ K ≤ zaslavskySum m d < |X|`, every `K`-chamber-factored micro-model `T` is strictly
capped at `CP(T) ≤ log (zaslavskySum m d) / log |X| < 1`. -/
theorem zaslavsky_aliasing_cp_ceiling {X : Type*} [Fintype X] {m d K : ℕ}
    (hK : 1 ≤ K) (hKZ : K ≤ zaslavskySum m d) (hlt : zaslavskySum m d < Fintype.card X)
    (φ : X → Fin K) (T : X → X → ℝ) (hT : IsStochasticChannel T)
    (hfac : IsChamberFactored K φ T) :
    causalPrimitives T ≤ Real.log (zaslavskySum m d : ℝ) / Real.log (Fintype.card X : ℝ) ∧
      causalPrimitives T < 1 := by
  have hlogX_pos : 0 < Real.log (Fintype.card X : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card X by omega))
  have hbase := causalPrimitives_le_log_ratio_of_chamber_factored hK (by omega) φ T hT hfac
  have hlog_KZ : Real.log (K : ℝ) ≤ Real.log (zaslavskySum m d : ℝ) :=
    Real.log_le_log (by exact_mod_cast (show 0 < K by omega)) (by exact_mod_cast hKZ)
  have hlog_ZX : Real.log (zaslavskySum m d : ℝ) < Real.log (Fintype.card X : ℝ) :=
    Real.log_lt_log (by exact_mod_cast (show 0 < zaslavskySum m d by omega)) (by exact_mod_cast hlt)
  have hle := le_trans hbase (div_le_div_of_nonneg_right hlog_KZ hlogX_pos.le)
  exact ⟨hle, lt_of_le_of_lt hle ((div_lt_one hlogX_pos).mpr hlog_ZX)⟩

/-- **Bridge to `relu1Layer_strict_chambers_le_zaslavsky`:** Any `m`-neuron 1-layer ReLU arrangement
with `zaslavskySum m d < |X|` strictly caps chamber-factored `CP(T)` below `1`. -/
theorem relu_chamber_cp_ceiling {E X : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] [Fintype X] {m : ℕ}
    (w : Fin m → E) (b : Fin m → ℝ) (S : Finset (Fin m → Bool)) (hSne : S.Nonempty)
    (hS : ∀ σ ∈ S, ∃ x : E,
      ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0)
    (hlt : zaslavskySum m (Module.finrank ℝ E) < Fintype.card X)
    (ψ : X → S) (T : X → X → ℝ) (hT : IsStochasticChannel T)
    (hfac : ∀ x₁ x₂ : X, ψ x₁ = ψ x₂ → T x₁ = T x₂) :
    causalPrimitives T ≤
        Real.log (zaslavskySum m (Module.finrank ℝ E) : ℝ) / Real.log (Fintype.card X : ℝ) ∧
      causalPrimitives T < 1 := by
  let e : S ≃ Fin S.card := Fintype.equivFinOfCardEq (Fintype.card_coe S)
  exact zaslavsky_aliasing_cp_ceiling (Finset.card_pos.mpr hSne)
    (relu1Layer_strict_chambers_le_zaslavsky w b S hS) hlt (fun x => e (ψ x)) T hT
    (fun x₁ x₂ hEq => hfac x₁ x₂ (e.injective hEq))

/-- Any interior 2-scale apportionment `![a, 1 - a]` (`0 < a < 1`) has `0 < EC ≤ log 2`. -/
theorem emergentComplexity_two_scale_pos {a : ℝ} (ha0 : 0 < a) (ha1 : a < 1) :
    let w : Fin 2 → ℝ := ![a, 1 - a]
    IsProbDist w ∧ 0 < emergentComplexity 1 w ∧ emergentComplexity 1 w ≤ Real.log 2 := by
  intro w
  have hw : IsProbDist w :=
    ⟨fun i => by fin_cases i <;> dsimp [w] <;> linarith, by rw [Fin.sum_univ_two]; dsimp [w]; ring⟩
  have hpos : 0 < emergentComplexity 1 w := by
    unfold emergentComplexity shannonEnt; rw [Fin.sum_univ_two]
    dsimp only [w, Matrix.cons_val_zero, Matrix.cons_val_one]
    linarith [mul_neg_of_pos_of_neg ha0 (Real.log_neg ha0 ha1),
      mul_neg_of_pos_of_neg (show 0 < 1 - a by linarith)
        (Real.log_neg (show 0 < 1 - a by linarith) (show 1 - a < 1 by linarith))]
  simpa using ⟨hw, hpos, (emergentComplexity_bounds hw).2⟩

/-- **Capacity-Induced Macro Emergence vs. Post-Threshold Micro Refinement:**
Sub-threshold capacity (`|M| ≤ zaslavskySum m₁ d < |X|`) forces positive macro emergence
`ΔCP ≥ 1 - log(zaslavskySum m₁ d)/log |X| > 0`, whereas crossing `|X| ≤ zaslavskySum m₂ d`
unlocks full deterministic micro-resolution (`CP = 1`, `ΔCP = 0`, `EC = 0`). -/
theorem capacity_induced_macro_emergence_and_micro_refinement
    {X M : Type*} [Fintype X] [DecidableEq X] [Fintype M] [DecidableEq M]
    {m₁ m₂ d K : ℕ}
    (hM2 : 2 ≤ Fintype.card M)
    (hMZ : Fintype.card M ≤ zaslavskySum m₁ d)
    (hZX : zaslavskySum m₁ d < Fintype.card X)
    (hXZ₂ : Fintype.card X ≤ zaslavskySum m₂ d)
    (hK : 1 ≤ K) (hKZ : K ≤ zaslavskySum m₁ d)
    (φ_micro : X → Fin K) (T_micro : X → X → ℝ) (hTm : IsStochasticChannel T_micro)
    (hfac_m : IsChamberFactored K φ_micro T_micro)
    (eM : M ≃ M) :
    let T_macro : M → M → ℝ := fun a b => if b = eM a then 1 else 0
    (0 < 1 - Real.log (zaslavskySum m₁ d : ℝ) / Real.log (Fintype.card X : ℝ) ∧
      1 - Real.log (zaslavskySum m₁ d : ℝ) / Real.log (Fintype.card X : ℝ) ≤
        causalPrimitives T_macro - causalPrimitives T_micro ∧
      (0 < causalPrimitives T_micro →
        0 < emergentComplexity 1 ![causalPrimitives T_micro,
          causalPrimitives T_macro - causalPrimitives T_micro]) ∧
      ∃ φ_M : M → Fin (zaslavskySum m₁ d), Function.Injective φ_M) ∧
    (∃ (φ_full : X → Fin (zaslavskySum m₂ d)) (T_full : X → X → ℝ),
      Function.Injective φ_full ∧
      IsStochasticChannel T_full ∧
      IsChamberFactored (zaslavskySum m₂ d) φ_full T_full ∧
      causalPrimitives T_full = 1 ∧
      causalPrimitives T_macro - causalPrimitives T_full = 0 ∧
      emergentComplexity 1 ![causalPrimitives T_full,
        causalPrimitives T_macro - causalPrimitives T_full] = 0) := by
  intro T_macro
  have hM_cp : causalPrimitives T_macro = 1 := (causalPrimitives_eq_one_of_perm eM hM2).2.2
  have hceil := zaslavsky_aliasing_cp_ceiling hK hKZ hZX φ_micro T_micro hTm hfac_m
  have hlogX_pos : 0 < Real.log (Fintype.card X : ℝ) :=
    Real.log_pos (by exact_mod_cast (show 1 < Fintype.card X by omega))
  have hgap_pos : 0 < 1 - Real.log (zaslavskySum m₁ d : ℝ) / Real.log (Fintype.card X : ℝ) := by
    have hlt : Real.log (zaslavskySum m₁ d : ℝ) < Real.log (Fintype.card X : ℝ) :=
      Real.log_lt_log (by exact_mod_cast (show 0 < zaslavskySum m₁ d by omega)) (by exact_mod_cast hZX)
    linarith [(div_lt_one hlogX_pos).mpr hlt]
  refine ⟨⟨hgap_pos, by linarith [hceil.1], fun hpos => by
      rw [hM_cp]; exact (emergentComplexity_two_scale_pos hpos hceil.2).2.1,
    ⟨fun a => Fin.castLE hMZ (Fintype.equivFin M a),
      fun _ _ h => (Fintype.equivFin M).injective (Fin.castLE_injective hMZ h)⟩⟩, ?_⟩
  let φ_full : X → Fin (zaslavskySum m₂ d) := fun x => Fin.castLE hXZ₂ (Fintype.equivFin X x)
  let T_full : X → X → ℝ := fun x y => if y = x then 1 else 0
  have hinj : Function.Injective φ_full := fun _ _ h =>
    (Fintype.equivFin X).injective (Fin.castLE_injective hXZ₂ h)
  have hcp_f : causalPrimitives T_full = 1 :=
    (causalPrimitives_eq_one_of_perm (Equiv.refl X) (by omega)).2.2
  have hzero_ec : emergentComplexity 1 ![causalPrimitives T_full,
      causalPrimitives T_macro - causalPrimitives T_full] = 0 := by
    rw [show (![causalPrimitives T_full, causalPrimitives T_macro - causalPrimitives T_full] : Fin 2 → ℝ) =
      fun i => if i = (0 : Fin 2) then (1 : ℝ) else 0 from funext fun i => by fin_cases i <;> simp [hcp_f, hM_cp]]
    exact emergentComplexity_single_scale_zero (k := 1) (0 : Fin 2)
  exact ⟨φ_full, T_full, hinj,
    fun _ => ⟨fun _ => by dsimp [T_full]; split_ifs <;> norm_num, by simp [T_full]⟩,
    fun _ _ h => by rw [hinj h], hcp_f, by linarith, hzero_ec⟩

/-- **Explicit 2-D Exact Zaslavsky Phase Transition Witness (`m = 1` vs. `m = 2` on `Fin 4`).** -/
theorem scale_capacity_2d_phase_transition_witness :
    zaslavskySum 1 2 = 2 ∧
    zaslavskySum 2 2 = 4 ∧
    (∀ (φ : Fin 4 → Fin 2) (T : Fin 4 → Fin 4 → ℝ),
      IsStochasticChannel T → IsChamberFactored 2 φ T → causalPrimitives T ≤ (1 : ℝ) / 2) ∧
    (∃ (T_micro : Fin 4 → Fin 4 → ℝ) (T_macro : Bool → Bool → ℝ),
      IsStochasticChannel T_micro ∧ IsStochasticChannel T_macro ∧
      causalPrimitives T_micro = (1 : ℝ) / 2 ∧
      causalPrimitives T_macro = 1 ∧
      causalPrimitives T_macro - causalPrimitives T_micro = (1 : ℝ) / 2 ∧
      emergentComplexity 1 ![causalPrimitives T_micro,
        causalPrimitives T_macro - causalPrimitives T_micro] = Real.log 2) ∧
    (∃ (w : Fin 2 → EuclideanSpace ℝ (Fin 2)) (b : Fin 2 → ℝ) (S : Finset (Fin 2 → Bool)),
      (∀ σ ∈ S, ∃ p : EuclideanSpace ℝ (Fin 2), RealizesSign (fun i => innerSL ℝ (w i)) b σ p) ∧
      S.card = 4) := by
  have hz1 : zaslavskySum 1 2 = 2 := by rw [zaslavskySum_two_eq]
  have hz2 : zaslavskySum 2 2 = 4 := by rw [zaslavskySum_two_eq]
  have hlog2_pos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlog4 : Real.log (4 : ℝ) = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]; norm_num
  have hcap : ∀ (φ : Fin 4 → Fin 2) (T : Fin 4 → Fin 4 → ℝ),
      IsStochasticChannel T → IsChamberFactored 2 φ T → causalPrimitives T ≤ (1 : ℝ) / 2 := fun φ T hT hfac => by
    have h := causalPrimitives_le_log_ratio_of_chamber_factored (by norm_num) (by simp) φ T hT hfac
    rw [Fintype.card_fin] at h
    have hratio : Real.log ((2 : ℕ) : ℝ) / Real.log ((4 : ℕ) : ℝ) = (1 : ℝ) / 2 := by
      norm_num; rw [hlog4]; field_simp [hlog2_pos.ne']
    linarith
  have hlump := lumpable_emergence_via_degeneracy_collapse
  obtain ⟨w2, b2, S2, hS2_real, hS2_card, _, _⟩ := zaslavsky_2d_exact_attainment 2
  refine ⟨hz1, hz2, hcap, ⟨_, _, hlump.1, hlump.2.1, hlump.2.2.2.2.2.2.1,
    hlump.2.2.2.2.2.2.2.2.2.1, hlump.2.2.2.2.2.2.2.2.2.2, ?_⟩,
    ⟨w2, b2, S2, hS2_real, by rw [hS2_card, hz2]⟩⟩
  rw [hlump.2.2.2.2.2.2.1, hlump.2.2.2.2.2.2.2.2.2.1,
    show (![(1 : ℝ) / 2, (1 : ℝ) - (1 : ℝ) / 2] : Fin 2 → ℝ) = fun _ => (1 : ℝ) / ((1 + 1 : ℕ) : ℝ) from
      funext fun i => by fin_cases i <;> norm_num]
  simpa using emergentComplexity_uniform_eq_log 1

end CapacityInducedEmergence

end

end AtlasWhitebox.Training.ScaleCapacityEmergenceLaw
