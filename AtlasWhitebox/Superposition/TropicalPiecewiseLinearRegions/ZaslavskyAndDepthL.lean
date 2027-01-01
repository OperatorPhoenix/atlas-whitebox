import Mathlib

/-!
# Exact Zaslavsky Hyperplane-Arrangement Bound & Depth-`L` ReLU-Network Ceiling

Sub-module 3 of `AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions`.
Proves Zaslavsky's deletion–restriction bound `zaslavsky_region_bound` in any finite-dimensional
real vector space, its 1D tightness witness, and the exact depth-`L` compositional bottleneck-width
activation-pattern ceiling `reluNet_activation_patterns_le`.
-/

set_option autoImplicit false

namespace AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

open scoped BigOperators
open Finset

section ZaslavskyAndDepthL

/-- Zaslavsky's maximum region count for `m` affine hyperplanes in dimension `d`:
`R(m, d) = ∑_{k=0}^d C(m, k)`. -/
def zaslavskySum (m d : ℕ) : ℕ :=
  ∑ k ∈ Finset.range (d + 1), Nat.choose m k

theorem zaslavskySum_zero_left (d : ℕ) : zaslavskySum 0 d = 1 := by
  unfold zaslavskySum; rw [Finset.sum_range_succ']; simp [Nat.choose_zero_succ]

theorem zaslavskySum_zero_right (m : ℕ) : zaslavskySum m 0 = 1 := by
  unfold zaslavskySum; simp

theorem zaslavskySum_one_right (m : ℕ) : zaslavskySum m 1 = m + 1 := by
  unfold zaslavskySum; simp [Finset.sum_range_succ]; omega

/-- Exact Zaslavsky deletion–restriction Pascal recurrence:
`R(m + 1, d + 1) = R(m, d + 1) + R(m, d)`. -/
theorem zaslavskySum_succ_succ (m d : ℕ) :
    zaslavskySum (m + 1) (d + 1) = zaslavskySum m (d + 1) + zaslavskySum m d := by
  unfold zaslavskySum
  rw [Finset.sum_range_succ' _ (d + 1)]
  simp only [Nat.choose_zero_right]
  have hsplit : ∑ k ∈ Finset.range (d + 1), Nat.choose (m + 1) (k + 1) =
      ∑ k ∈ Finset.range (d + 1), (Nat.choose m k + Nat.choose m (k + 1)) :=
    Finset.sum_congr rfl fun k _ => Nat.choose_succ_succ m k
  have hright : (∑ k ∈ Finset.range (d + 1), Nat.choose m (k + 1)) + 1 =
      ∑ k ∈ Finset.range (d + 1 + 1), Nat.choose m k := by
    rw [Finset.sum_range_succ' _ (d + 1)]; simp only [Nat.choose_zero_right]
  rw [hsplit, Finset.sum_add_distrib]; omega

/-- Exact saturation at `d ≥ m`: `R(m, d) = 2^m`. -/
theorem zaslavskySum_eq_two_pow_of_le {m d : ℕ} (h : m ≤ d) :
    zaslavskySum m d = 2 ^ m := by
  unfold zaslavskySum; rw [← Nat.sum_range_choose m]; symm
  exact Finset.sum_subset (Finset.range_mono (Nat.succ_le_succ h)) fun k _ hk =>
    Nat.choose_eq_zero_of_lt (by rw [Finset.mem_range] at hk; omega)

/-- Global upper bound `R(m, d) ≤ 2^m`. -/
theorem zaslavskySum_le_two_pow (m d : ℕ) : zaslavskySum m d ≤ 2 ^ m := by
  rcases le_total m d with h | h
  · rw [zaslavskySum_eq_two_pow_of_le h]
  · unfold zaslavskySum; rw [← Nat.sum_range_choose m]
    exact Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_succ h))

/-- Strict open sign-pattern realization for `m` affine hyperplanes `(L_i, b_i)` on a real
vector space `V`. -/
def RealizesSign {V : Type*} [AddCommGroup V] [Module ℝ V] {m : ℕ}
    (L : Fin m → V →ₗ[ℝ] ℝ) (b : Fin m → ℝ) (σ : Fin m → Bool) (x : V) : Prop :=
  ∀ i : Fin m, if σ i then 0 < L i x + b i else L i x + b i < 0

private theorem realizesSign_convex_comb {V : Type*} [AddCommGroup V] [Module ℝ V] {m : ℕ}
    {L : Fin m → V →ₗ[ℝ] ℝ} {b : Fin m → ℝ} {σ : Fin m → Bool} {x y : V} {t : ℝ}
    (ht0 : 0 < t) (ht1 : t < 1)
    (hx : RealizesSign L b σ x) (hy : RealizesSign L b σ y) :
    RealizesSign L b σ ((1 - t) • x + t • y) := fun i => by
  have hlin : L i ((1 - t) • x + t • y) + b i =
      (1 - t) * (L i x + b i) + t * (L i y + b i) := by
    rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; ring
  have hxi := hx i; have hyi := hy i
  cases hσ : σ i <;> simp only [hσ, Bool.false_eq_true, ↓reduceIte] at hxi hyi ⊢ <;>
    (rw [hlin]; nlinarith)

/-- Combinatorial deletion–restriction cardinality split: dropping the last coordinate splits
`S` into its projection `S_proj` plus the fiber-doubled subset `S_split`. -/
private theorem card_le_proj_add_split {m : ℕ} (S : Finset (Fin (m + 1) → Bool)) :
    let dropLast : (Fin (m + 1) → Bool) → (Fin m → Bool) := fun σ i => σ i.castSucc
    let S_proj := S.image dropLast
    let S_split := S_proj.filter (fun τ => Fin.snoc τ true ∈ S ∧ Fin.snoc τ false ∈ S)
    S.card ≤ S_proj.card + S_split.card := by
  intro dropLast S_proj S_split
  have hfib : S.card = ∑ τ ∈ S_proj, (S.filter (fun σ => dropLast σ = τ)).card := by
    simpa [S_proj] using Finset.card_eq_sum_card_fiberwise (f := dropLast) (s := S) (t := S_proj)
      (fun σ hσ => Finset.mem_image_of_mem dropLast hσ)
  have hper : ∀ τ ∈ S_proj,
      (S.filter (fun σ => dropLast σ = τ)).card ≤ 1 + if τ ∈ S_split then 1 else 0 := by
    intro τ hτ
    have hsub_pair : S.filter (fun σ => dropLast σ = τ) ⊆
        ({Fin.snoc τ true, Fin.snoc τ false} : Finset (Fin (m + 1) → Bool)) := by
      intro σ hσ
      have hsnoc : σ = Fin.snoc τ (σ (Fin.last m)) := by
        funext i; refine Fin.lastCases (by simp) (fun j => ?_) i
        rw [Fin.snoc_castSucc]; exact congrFun (Finset.mem_filter.mp hσ).2 j
      cases hlast : σ (Fin.last m) <;> (rw [hlast] at hsnoc; simp [hsnoc])
    by_cases hmem : τ ∈ S_split
    · rw [if_pos hmem]; exact (Finset.card_le_card hsub_pair).trans Finset.card_le_two
    · rw [if_neg hmem, add_zero]
      have hnotboth : ¬ (Fin.snoc τ true ∈ S ∧ Fin.snoc τ false ∈ S) :=
        fun hb => hmem (Finset.mem_filter.mpr ⟨hτ, hb⟩)
      refine Finset.card_le_one.mpr fun σ₁ hσ₁ σ₂ hσ₂ => ?_
      have h1 := Finset.mem_insert.mp (hsub_pair hσ₁)
      have h2 := Finset.mem_insert.mp (hsub_pair hσ₂)
      rcases h1 with rfl | h1' <;> rcases h2 with rfl | h2'
      · rfl
      · rw [Finset.mem_singleton] at h2'; subst h2'
        exact (hnotboth ⟨(Finset.mem_filter.mp hσ₁).1, (Finset.mem_filter.mp hσ₂).1⟩).elim
      · rw [Finset.mem_singleton] at h1'; subst h1'
        exact (hnotboth ⟨(Finset.mem_filter.mp hσ₂).1, (Finset.mem_filter.mp hσ₁).1⟩).elim
      · rw [Finset.mem_singleton] at h1' h2'; rw [h1', h2']
  calc S.card = ∑ τ ∈ S_proj, (S.filter (fun σ => dropLast σ = τ)).card := hfib
    _ ≤ ∑ τ ∈ S_proj, (1 + if τ ∈ S_split then 1 else 0) := Finset.sum_le_sum hper
    _ = S_proj.card + S_split.card := by
        rw [Finset.sum_add_distrib, Finset.sum_const, smul_eq_mul, mul_one,
          ← Finset.sum_filter (p := fun τ => τ ∈ S_split), Finset.sum_const, smul_eq_mul, mul_one,
          Finset.filter_mem_eq_inter, Finset.inter_eq_right.mpr (Finset.filter_subset _ _)]

/-- Intermediate-value interpolation: any sign prefix realized on both sides of the last
hyperplane has a convex-combination witness lying directly ON the hyperplane. -/
private theorem exists_witness_on_last_hyperplane {V : Type*} [AddCommGroup V] [Module ℝ V] {m : ℕ}
    {L : Fin (m + 1) → V →ₗ[ℝ] ℝ} {b : Fin (m + 1) → ℝ} {τ : Fin m → Bool} {xp xm : V}
    (hxp : RealizesSign L b (Fin.snoc τ true) xp)
    (hxm : RealizesSign L b (Fin.snoc τ false) xm) :
    ∃ x : V, L (Fin.last m) x + b (Fin.last m) = 0 ∧
      RealizesSign (fun i => L i.castSucc) (fun i => b i.castSucc) τ x := by
  have hvp : 0 < L (Fin.last m) xp + b (Fin.last m) := by simpa using hxp (Fin.last m)
  have hvm : L (Fin.last m) xm + b (Fin.last m) < 0 := by simpa using hxm (Fin.last m)
  set vp := L (Fin.last m) xp + b (Fin.last m)
  set vm := L (Fin.last m) xm + b (Fin.last m)
  set t := (-vm) / (vp - vm)
  have hden : 0 < vp - vm := by linarith
  refine ⟨(1 - t) • xm + t • xp, ?_, ?_⟩
  · have hlin : L (Fin.last m) ((1 - t) • xm + t • xp) + b (Fin.last m) =
        (1 - t) * vm + t * vp := by
      rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]; dsimp only [vp, vm]; ring
    rw [hlin]; dsimp only [t]; field_simp [hden.ne']; ring
  · exact realizesSign_convex_comb (div_pos (by linarith) hden)
      ((div_lt_one hden).mpr (by linarith))
      (fun i => by simpa using hxm i.castSucc) (fun i => by simpa using hxp i.castSucc)

/-- **Exact Zaslavsky Hyperplane-Arrangement Region Bound (`zaslavsky_region_bound`):**
In ANY finite-dimensional real vector space `V` with `dim V ≤ d`, any finite set `S` of
realizable strict open sign patterns of `m` affine hyperplanes `(L_i, b_i)` satisfies
`S.card ≤ ∑_{k=0}^d Nat.choose m k`. -/
theorem zaslavsky_region_bound (m d : ℕ)
    {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (hdim : Module.finrank ℝ V ≤ d)
    (L : Fin m → V →ₗ[ℝ] ℝ) (b : Fin m → ℝ)
    (S : Finset (Fin m → Bool))
    (hS : ∀ σ ∈ S, ∃ x : V, RealizesSign L b σ x) :
    S.card ≤ zaslavskySum m d := by
  induction m generalizing d V with
  | zero =>
    rw [zaslavskySum_zero_left]
    exact Finset.card_le_one.mpr fun _ _ _ _ => funext fun i => Fin.elim0 i
  | succ m ih =>
    cases d with
    | zero =>
      rw [zaslavskySum_zero_right]
      have hsub : Subsingleton V := Module.finrank_zero_iff.mp (Nat.le_zero.mp hdim)
      refine Finset.card_le_one.mpr fun σ₁ hσ₁ σ₂ hσ₂ => ?_
      obtain ⟨x₁, hx₁⟩ := hS σ₁ hσ₁; obtain ⟨x₂, hx₂⟩ := hS σ₂ hσ₂
      have hx : x₁ = x₂ := Subsingleton.elim x₁ x₂; subst hx
      funext i; have h1 := hx₁ i; have h2 := hx₂ i
      cases h1' : σ₁ i <;> cases h2' : σ₂ i <;>
        simp only [h1', h2', Bool.false_eq_true, ↓reduceIte] at h1 h2 ⊢ <;> linarith
    | succ d =>
      let dropLast : (Fin (m + 1) → Bool) → (Fin m → Bool) := fun σ i => σ i.castSucc
      let S_proj : Finset (Fin m → Bool) := S.image dropLast
      let S_split : Finset (Fin m → Bool) :=
        S_proj.filter (fun τ => Fin.snoc τ true ∈ S ∧ Fin.snoc τ false ∈ S)
      have hcard_split : S.card ≤ S_proj.card + S_split.card := card_le_proj_add_split S
      let L_init : Fin m → V →ₗ[ℝ] ℝ := fun i => L i.castSucc
      let b_init : Fin m → ℝ := fun i => b i.castSucc
      have hproj_bound : S_proj.card ≤ zaslavskySum m (d + 1) :=
        ih (d + 1) hdim L_init b_init S_proj fun τ hτ => by
          obtain ⟨σ, hσS, rfl⟩ := Finset.mem_image.mp hτ
          obtain ⟨x, hx⟩ := hS σ hσS
          exact ⟨x, fun i => hx i.castSucc⟩
      have hsplit_bound : S_split.card ≤ zaslavskySum m d := by
        by_cases hne : S_split.Nonempty
        · let L_last := L (Fin.last m); let b_last := b (Fin.last m)
          have hon_plane : ∀ τ ∈ S_split,
              ∃ x : V, L_last x + b_last = 0 ∧ RealizesSign L_init b_init τ x := fun τ hτ => by
            have hb := (Finset.mem_filter.mp hτ).2
            obtain ⟨xp, hxp⟩ := hS _ hb.1; obtain ⟨xm, hxm⟩ := hS _ hb.2
            exact exists_witness_on_last_hyperplane hxp hxm
          obtain ⟨τ₀, hτ₀⟩ := hne
          obtain ⟨p₀, hp₀_zero, _⟩ := hon_plane τ₀ hτ₀
          have hboth₀ := (Finset.mem_filter.mp hτ₀).2
          obtain ⟨xp₀, hxp₀⟩ := hS _ hboth₀.1; obtain ⟨xm₀, hxm₀⟩ := hS _ hboth₀.2
          have hvp₀ : 0 < L_last xp₀ + b_last := by simpa [L_last, b_last] using hxp₀ (Fin.last m)
          have hvm₀ : L_last xm₀ + b_last < 0 := by simpa [L_last, b_last] using hxm₀ (Fin.last m)
          have hne_val : L_last (xp₀ - xm₀) ≠ 0 := by rw [map_sub]; linarith
          have hrange_top : LinearMap.range L_last = ⊤ := Submodule.eq_top_iff'.mpr fun r =>
            ⟨(r / L_last (xp₀ - xm₀)) • (xp₀ - xm₀), by
              rw [map_smul, smul_eq_mul, div_mul_cancel₀ _ hne_val]⟩
          have hker_dim : Module.finrank ℝ (LinearMap.ker L_last) ≤ d := by
            have hrk := LinearMap.finrank_range_add_finrank_ker L_last
            rw [hrange_top, finrank_top, Module.finrank_self] at hrk; omega
          let W := LinearMap.ker L_last
          refine ih d hker_dim (fun i => (L_init i).comp W.subtype)
            (fun i => L_init i p₀ + b_init i) S_split fun τ hτ => ?_
          obtain ⟨x, hx_zero, hx_sign⟩ := hon_plane τ hτ
          have hker_mem : x - p₀ ∈ W := by rw [LinearMap.mem_ker, map_sub]; linarith
          refine ⟨⟨x - p₀, hker_mem⟩, fun i => ?_⟩
          have hval : (L_init i).comp W.subtype ⟨x - p₀, hker_mem⟩ + (L_init i p₀ + b_init i) =
              L_init i x + b_init i := by
            simp only [LinearMap.comp_apply, Submodule.coe_subtype, map_sub]; ring
          rw [hval]; exact hx_sign i
        · rw [Finset.not_nonempty_iff_eq_empty.mp hne, Finset.card_empty]; exact Nat.zero_le _
      rw [zaslavskySum_succ_succ]; omega

/-- Inner-product specialization of `zaslavsky_region_bound` for `m` affine hyperplanes
`⟨w_i, x⟩ + b_i = 0` in a finite-dimensional real inner-product space `E`. -/
theorem zaslavsky_inner_product_bound (m d : ℕ)
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (hdim : Module.finrank ℝ E ≤ d)
    (w : Fin m → E) (b : Fin m → ℝ)
    (S : Finset (Fin m → Bool))
    (hS : ∀ σ ∈ S, ∃ x : E,
      ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0) :
    S.card ≤ zaslavskySum m d :=
  zaslavsky_region_bound m d hdim (fun i => innerSL ℝ (w i)) b S fun σ hσ =>
    let ⟨x, hx⟩ := hS σ hσ; ⟨x, fun i => by simpa using hx i⟩

/-- **Exact 1D Tightness Witness for Zaslavsky's Bound (`R(m, 1) = m + 1`):**
In `ℝ` (`dim = 1`), `m` distinct affine points `x = 1/2, 3/2, …, m - 1/2` realize exactly
`m + 1 = zaslavskySum m 1` distinct strict open sign patterns. -/
theorem zaslavsky_1d_tight_witness (m : ℕ) :
    ∃ (L : Fin m → ℝ →ₗ[ℝ] ℝ) (b : Fin m → ℝ) (S : Finset (Fin m → Bool)),
      S.card = zaslavskySum m 1 ∧
      ∀ σ ∈ S, ∃ x : ℝ, RealizesSign L b σ x := by
  let L : Fin m → ℝ →ₗ[ℝ] ℝ := fun _ => LinearMap.id
  let b : Fin m → ℝ := fun i => -(i.val : ℝ) - (1 / 2 : ℝ)
  let pat : Fin (m + 1) → (Fin m → Bool) := fun k i => decide (i.val < k.val)
  have hpat_inj : Function.Injective pat := fun k₁ k₂ hEq => by_contra fun hne => by
    rcases lt_or_gt_of_ne (fun h => hne (Fin.ext h)) with hlt | hlt
    · have hidx := congrFun hEq ⟨k₁.val, by omega⟩; simp [pat, hlt] at hidx
    · have hidx := congrFun hEq ⟨k₂.val, by omega⟩; simp [pat, hlt] at hidx
  refine ⟨L, b, Finset.univ.image pat, ?_, fun σ hσ => ?_⟩
  · rw [Finset.card_image_of_injective _ hpat_inj, Finset.card_univ, Fintype.card_fin,
      zaslavskySum_one_right]
  · obtain ⟨k, _, rfl⟩ := Finset.mem_image.mp hσ
    refine ⟨(k.val : ℝ), fun i => ?_⟩
    dsimp only [L, b, pat, LinearMap.id_apply]
    by_cases hik : i.val < k.val
    · simp only [hik, decide_true, ↓reduceIte]
      have : (i.val : ℝ) + 1 ≤ (k.val : ℝ) := by exact_mod_cast (hik : i.val + 1 ≤ k.val)
      linarith
    · simp only [hik, decide_false, Bool.false_eq_true, ↓reduceIte]
      have : (k.val : ℝ) ≤ (i.val : ℝ) := by exact_mod_cast not_lt.mp hik
      linarith

/-! ### Depth-`L` Compositional ReLU Network & Bottleneck-Width Zaslavsky Ceiling -/

/-- A single affine + ReLU layer from `ℝ^{d_in}` to `ℝ^{d_out}`. -/
structure ReLULayer (d_in d_out : ℕ) where
  W : (Fin d_in → ℝ) →ₗ[ℝ] (Fin d_out → ℝ)
  b : Fin d_out → ℝ

/-- Affine pre-activation `W x + b` of a ReLU layer. -/
def ReLULayer.preact {d_in d_out : ℕ} (layer : ReLULayer d_in d_out) (x : Fin d_in → ℝ) :
    Fin d_out → ℝ :=
  layer.W x + layer.b

/-- Post-activation `max(0, W x + b)` of a ReLU layer. -/
noncomputable def ReLULayer.apply {d_in d_out : ℕ} (layer : ReLULayer d_in d_out)
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  fun i => max 0 (layer.preact x i)

/-- A depth-`L` feedforward ReLU network with layer width sequence `w : ℕ → ℕ`
(`w 0` = input dimension, `w (ℓ + 1)` = width of hidden layer `ℓ + 1`). -/
def ReLUNet (w : ℕ → ℕ) (L : ℕ) : Type :=
  ∀ ℓ : Fin L, ReLULayer (w ℓ.val) (w (ℓ.val + 1))

/-- Hidden representation at layer `k ≤ L`. -/
noncomputable def ReLUNet.hidden {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L) :
    (k : ℕ) → (k ≤ L) → (Fin (w 0) → ℝ) → (Fin (w k) → ℝ)
  | 0, _, x => x
  | k + 1, hk, x => (net ⟨k, hk⟩).apply (net.hidden k (Nat.le_of_lt hk) x)

/-- Pre-activation at layer `ℓ : Fin L`. -/
noncomputable def ReLUNet.preact {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L)
    (ℓ : Fin L) (x : Fin (w 0) → ℝ) : Fin (w (ℓ.val + 1)) → ℝ :=
  (net ℓ).preact (net.hidden ℓ.val ℓ.isLt.le x)

/-- Strict open activation sign-pattern trajectory across all `L` layers of `net`. -/
def ReLUNet.RealizesPattern {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L)
    (σ : ∀ ℓ : Fin L, Fin (w (ℓ.val + 1)) → Bool) (x : Fin (w 0) → ℝ) : Prop :=
  ∀ ℓ : Fin L, ∀ i : Fin (w (ℓ.val + 1)),
    if σ ℓ i then 0 < net.preact ℓ x i else net.preact ℓ x i < 0

/-- Cumulative bottleneck width `min_{0 ≤ j ≤ k} w j` up to layer `k`. -/
def bottleneckWidth (w : ℕ → ℕ) : ℕ → ℕ
  | 0 => w 0
  | k + 1 => min (bottleneckWidth w k) (w (k + 1))

theorem bottleneckWidth_zero (w : ℕ → ℕ) : bottleneckWidth w 0 = w 0 := rfl

theorem bottleneckWidth_succ (w : ℕ → ℕ) (k : ℕ) :
    bottleneckWidth w (k + 1) = min (bottleneckWidth w k) (w (k + 1)) := rfl

theorem bottleneckWidth_le (w : ℕ → ℕ) {j k : ℕ} (h : j ≤ k) :
    bottleneckWidth w k ≤ w j := by
  induction k with
  | zero => have hj : j = 0 := Nat.le_zero.mp h; subst hj; exact le_rfl
  | succ k ih =>
    rw [bottleneckWidth_succ]
    rcases Nat.eq_or_lt_of_le h with rfl | hlt
    · exact min_le_right _ _
    · exact le_trans (min_le_left _ _) (ih (Nat.le_of_lt_succ hlt))

/-- Diagonal 0/1 gate mask linear operator for a fixed layer sign pattern `s`. -/
def gateMask {m : ℕ} (s : Fin m → Bool) : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ) where
  toFun v i := if s i then v i else 0
  map_add' u v := funext fun i => by cases h : s i <;> simp [h]
  map_smul' c v := funext fun i => by cases h : s i <;> simp [h]

/-- Exact affine representation `(M_σ, c_σ)` of `net.hidden k` on a fixed strict sign trajectory
`σ` over layers `0..k-1`. -/
def ReLUNet.maskedAffine {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L) :
    (k : ℕ) → (k ≤ L) → (∀ ℓ : Fin k, Fin (w (ℓ.val + 1)) → Bool) →
      ((Fin (w 0) → ℝ) →ₗ[ℝ] (Fin (w k) → ℝ)) × (Fin (w k) → ℝ)
  | 0, _, _ => (LinearMap.id, 0)
  | k + 1, hk, σ =>
    let prev := net.maskedAffine k (Nat.le_of_lt hk) (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩)
    let mask := gateMask (σ ⟨k, Nat.lt_succ_self k⟩)
    let layer := net ⟨k, hk⟩
    (mask.comp (layer.W.comp prev.1), mask (layer.W prev.2 + layer.b))

/-- On any point `x` realizing the prefix sign pattern `σ`, the layer-`k` hidden state equals
the exact masked affine map `M_σ x + c_σ`. -/
theorem ReLUNet.hidden_eq_maskedAffine {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L) :
    ∀ (k : ℕ) (hk : k ≤ L) (σ : ∀ ℓ : Fin k, Fin (w (ℓ.val + 1)) → Bool) (x : Fin (w 0) → ℝ),
      (∀ ℓ : Fin k, ∀ i : Fin (w (ℓ.val + 1)),
        if σ ℓ i then 0 < net.preact ⟨ℓ.val, lt_of_lt_of_le ℓ.isLt hk⟩ x i
        else net.preact ⟨ℓ.val, lt_of_lt_of_le ℓ.isLt hk⟩ x i < 0) →
      net.hidden k hk x = (net.maskedAffine k hk σ).1 x + (net.maskedAffine k hk σ).2 := by
  intro k
  induction k with
  | zero => intro _ _ _ _; simp [ReLUNet.hidden, ReLUNet.maskedAffine]
  | succ k ih =>
    intro hk σ x hσ
    have hprev := ih (Nat.le_of_lt hk) (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩) x
      fun ℓ i => hσ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩ i
    funext i
    have hlast := hσ ⟨k, Nat.lt_succ_self k⟩ i
    simp only [ReLUNet.hidden, ReLUNet.maskedAffine, ReLULayer.apply, ReLULayer.preact,
      LinearMap.comp_apply, Pi.add_apply, gateMask, LinearMap.coe_mk, AddHom.coe_mk]
    have hpre_eq :
        (net ⟨k, hk⟩).W (net.hidden k (Nat.le_of_lt hk) x) i + (net ⟨k, hk⟩).b i =
        (net ⟨k, hk⟩).W ((net.maskedAffine k (Nat.le_of_lt hk)
          (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩)).1 x) i +
        ((net ⟨k, hk⟩).W ((net.maskedAffine k (Nat.le_of_lt hk)
          (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩)).2) i + (net ⟨k, hk⟩).b i) := by
      rw [hprev, map_add, Pi.add_apply]; ring
    cases hs : σ ⟨k, Nat.lt_succ_self k⟩ i <;>
      simp only [hs, Bool.false_eq_true, ↓reduceIte] at hlast ⊢
    · have hlt : (net ⟨k, hk⟩).W (net.hidden k (Nat.le_of_lt hk) x) i + (net ⟨k, hk⟩).b i < 0 := hlast
      rw [max_eq_left hlt.le, add_zero]
    · have hgt : 0 < (net ⟨k, hk⟩).W (net.hidden k (Nat.le_of_lt hk) x) i + (net ⟨k, hk⟩).b i := hlast
      rw [max_eq_right hgt.le, hpre_eq]

/-- The linear range of the masked affine map at layer `k` has dimension bounded by the
cumulative bottleneck width `bottleneckWidth w k = min_{0 ≤ j ≤ k} w j`. -/
theorem ReLUNet.finrank_range_maskedAffine_le {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w L) :
    ∀ (k : ℕ) (hk : k ≤ L) (σ : ∀ ℓ : Fin k, Fin (w (ℓ.val + 1)) → Bool),
      Module.finrank ℝ (LinearMap.range (net.maskedAffine k hk σ).1) ≤ bottleneckWidth w k := by
  intro k
  induction k with
  | zero =>
    intro _ _
    rw [bottleneckWidth_zero]
    change Module.finrank ℝ (LinearMap.range (LinearMap.id : (Fin (w 0) → ℝ) →ₗ[ℝ] _)) ≤ w 0
    rw [LinearMap.range_id, finrank_top, Module.finrank_fin_fun]
  | succ k ih =>
    intro hk σ
    rw [bottleneckWidth_succ]
    refine le_min ?_ ((Submodule.finrank_le _).trans_eq (Module.finrank_fin_fun ℝ))
    have hcomp : LinearMap.range (net.maskedAffine (k + 1) hk σ).1 =
        Submodule.map ((gateMask (σ ⟨k, Nat.lt_succ_self k⟩)).comp (net ⟨k, hk⟩).W)
          (LinearMap.range (net.maskedAffine k (Nat.le_of_lt hk)
            (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩)).1) := by
      simp only [ReLUNet.maskedAffine, LinearMap.range_comp, Submodule.map_comp]
    rw [hcomp]
    exact (Submodule.finrank_map_le _ _).trans
      (ih (Nat.le_of_lt hk) (fun ℓ => σ ⟨ℓ.val, Nat.lt_succ_of_lt ℓ.isLt⟩))

private theorem hidden_prefix_eq {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w (L + 1))
    (x : Fin (w 0) → ℝ) :
    ∀ (k : ℕ) (hk : k ≤ L),
      ReLUNet.hidden (fun ℓ : Fin L => net ℓ.castSucc) k hk x =
        net.hidden k (Nat.le_succ_of_le hk) x := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ihk =>
    intro hk; simp only [ReLUNet.hidden]; rw [ihk (Nat.le_of_lt hk)]; rfl

private theorem fiber_card_le_zaslavsky {w : ℕ → ℕ} {L : ℕ} (net : ReLUNet w (L + 1))
    (S : Finset (∀ ℓ : Fin (L + 1), Fin (w (ℓ.val + 1)) → Bool))
    (hS : ∀ σ ∈ S, ∃ x : Fin (w 0) → ℝ, net.RealizesPattern σ x)
    (τ : ∀ ℓ : Fin L, Fin (w (ℓ.val + 1)) → Bool) :
    (S.filter (fun σ => (fun ℓ : Fin L => σ ℓ.castSucc) = τ)).card ≤
      zaslavskySum (w (L + 1)) (bottleneckWidth w L) := by
  let drop : (∀ ℓ : Fin (L + 1), Fin (w (ℓ.val + 1)) → Bool) →
      (∀ ℓ : Fin L, Fin (w (ℓ.val + 1)) → Bool) := fun σ ℓ => σ ℓ.castSucc
  let aff := net.maskedAffine L (Nat.le_succ L) τ
  let V := LinearMap.range aff.1
  let lastLayer := net (Fin.last L)
  let L_fib : Fin (w (L + 1)) → V →ₗ[ℝ] ℝ :=
    fun i => (LinearMap.proj i).comp (lastLayer.W.comp V.subtype)
  let b_fib : Fin (w (L + 1)) → ℝ := fun i => lastLayer.W aff.2 i + lastLayer.b i
  let lastProj : (∀ ℓ : Fin (L + 1), Fin (w (ℓ.val + 1)) → Bool) →
      (Fin (w (L + 1)) → Bool) := fun σ => σ (Fin.last L)
  let S_fib := (S.filter (fun σ => drop σ = τ)).image lastProj
  have hinj : Set.InjOn lastProj (S.filter (fun σ => drop σ = τ) : Set _) := by
    intro σ₁ hσ₁ σ₂ hσ₂ hlast
    have hd1 := (Finset.mem_filter.mp hσ₁).2; have hd2 := (Finset.mem_filter.mp hσ₂).2
    funext ℓ; refine Fin.lastCases hlast (fun j => ?_) ℓ
    have h1 : σ₁ j.castSucc = τ j := congrFun hd1 j
    have h2 : σ₂ j.castSucc = τ j := congrFun hd2 j
    rw [h1, h2]
  rw [(Finset.card_image_of_injOn hinj).symm]
  refine zaslavsky_region_bound (w (L + 1)) (bottleneckWidth w L)
    (net.finrank_range_maskedAffine_le L (Nat.le_succ L) τ) L_fib b_fib S_fib fun s hs => ?_
  obtain ⟨σ, hσ_fib, rfl⟩ := Finset.mem_image.mp hs
  obtain ⟨hσS, hdrop⟩ := Finset.mem_filter.mp hσ_fib
  obtain ⟨x, hx⟩ := hS σ hσS
  have hhid : net.hidden L (Nat.le_succ L) x = aff.1 x + aff.2 :=
    net.hidden_eq_maskedAffine L (Nat.le_succ L) τ x fun ℓ i => by
      rw [(congrFun hdrop ℓ).symm]; exact hx ℓ.castSucc i
  refine ⟨⟨aff.1 x, LinearMap.mem_range_self aff.1 x⟩, fun i => ?_⟩
  have hval : L_fib i ⟨aff.1 x, LinearMap.mem_range_self aff.1 x⟩ + b_fib i =
      net.preact (Fin.last L) x i := by
    have hWadd : (net (Fin.last L)).W (aff.1 x + aff.2) =
        (net (Fin.last L)).W (aff.1 x) + (net (Fin.last L)).W aff.2 :=
      (net (Fin.last L)).W.map_add (aff.1 x) aff.2
    change (net (Fin.last L)).W (aff.1 x) i + ((net (Fin.last L)).W aff.2 i + (net (Fin.last L)).b i) =
      (net (Fin.last L)).W (net.hidden L (Nat.le_succ L) x) i + (net (Fin.last L)).b i
    rw [hhid, hWadd, Pi.add_apply]; ring
  rw [hval]; exact hx (Fin.last L) i

/-- **Exact Depth-`L` Compositional ReLU-Network Region Ceiling (`reluNet_activation_patterns_le`):**
For ANY depth-`L` feedforward ReLU network `net` with width sequence `w : ℕ → ℕ`, the cardinality
of ANY finite set `S` of realizable strict open activation sign-pattern trajectories satisfies
`S.card ≤ ∏ ℓ : Fin L, zaslavskySum (w (ℓ.val + 1)) (bottleneckWidth w ℓ.val)`. -/
theorem reluNet_activation_patterns_le {w : ℕ → ℕ} :
    ∀ (L : ℕ) (net : ReLUNet w L)
      (S : Finset (∀ ℓ : Fin L, Fin (w (ℓ.val + 1)) → Bool)),
      (∀ σ ∈ S, ∃ x : Fin (w 0) → ℝ, net.RealizesPattern σ x) →
      S.card ≤ ∏ ℓ : Fin L, zaslavskySum (w (ℓ.val + 1)) (bottleneckWidth w ℓ.val) := by
  intro L
  induction L with
  | zero =>
    intro _ _ _
    rw [Fin.prod_univ_zero]
    exact Finset.card_le_one.mpr fun _ _ _ _ => funext fun ℓ => Fin.elim0 ℓ
  | succ L ih =>
    intro net S hS
    let netPrev : ReLUNet w L := fun ℓ => net ℓ.castSucc
    let drop : (∀ ℓ : Fin (L + 1), Fin (w (ℓ.val + 1)) → Bool) →
        (∀ ℓ : Fin L, Fin (w (ℓ.val + 1)) → Bool) := fun σ ℓ => σ ℓ.castSucc
    let S_prev := S.image drop
    have hprev_card : S_prev.card ≤
        ∏ ℓ : Fin L, zaslavskySum (w (ℓ.val + 1)) (bottleneckWidth w ℓ.val) :=
      ih netPrev S_prev fun τ hτ => by
        obtain ⟨σ, hσS, rfl⟩ := Finset.mem_image.mp hτ
        obtain ⟨x, hx⟩ := hS σ hσS
        refine ⟨x, fun ℓ i => ?_⟩
        have hpre : netPrev.preact ℓ x = net.preact ℓ.castSucc x := by
          unfold ReLUNet.preact; rw [hidden_prefix_eq net x ℓ.val ℓ.isLt.le]; rfl
        rw [hpre]; exact hx ℓ.castSucc i
    have hfib_sum : S.card = ∑ τ ∈ S_prev, (S.filter (fun σ => drop σ = τ)).card := by
      simpa [S_prev] using Finset.card_eq_sum_card_fiberwise (f := drop) (s := S) (t := S_prev)
        (fun σ hσ => Finset.mem_image_of_mem drop hσ)
    rw [Fin.prod_univ_castSucc]
    calc S.card = ∑ τ ∈ S_prev, (S.filter (fun σ => drop σ = τ)).card := hfib_sum
      _ ≤ ∑ _τ ∈ S_prev, zaslavskySum (w (L + 1)) (bottleneckWidth w L) :=
          Finset.sum_le_sum fun τ _ => fiber_card_le_zaslavsky net S hS τ
      _ = S_prev.card * zaslavskySum (w (L + 1)) (bottleneckWidth w L) := by
          rw [Finset.sum_const, smul_eq_mul]
      _ ≤ (∏ ℓ : Fin L, zaslavskySum (w (ℓ.val + 1)) (bottleneckWidth w ℓ.val)) *
            zaslavskySum (w (L + 1)) (bottleneckWidth w L) :=
          Nat.mul_le_mul_right _ hprev_card

end ZaslavskyAndDepthL

end AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions
