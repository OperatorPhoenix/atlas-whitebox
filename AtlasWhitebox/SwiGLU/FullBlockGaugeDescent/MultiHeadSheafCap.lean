import Mathlib
import EconomicNetworks.Foundations.CellularSheafObstruction

/-!
# Multi-Head Rank Cap and Cellular Sheaf `H¹` Obstruction Survival

Proves subadditive rank bounds for sums of `k` attention heads factoring through `d_v`-dimensional
value channels (`≤ k * d_v` for single-factor edits, `≤ 2 * k * d_v` for joint-OV edits) and plugs
them into `CellularSheafObstruction` to show that any cellular-sheaf gluing obstruction with
`k * d_v < dim H¹(F)` strictly survives edits to `k` attention heads.
-/

namespace AtlasWhitebox.SwiGLU.FullBlockGaugeDescent

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.CellularSheafObstruction

section MultiHeadSheafCap

/-- Subadditivity of `finrank (range (f + g))` over finite-dimensional real vector spaces. -/
theorem finrank_range_add_le {U W : Type*} [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    (f g : U →ₗ[ℝ] W) :
    Module.finrank ℝ (LinearMap.range (f + g)) ≤
      Module.finrank ℝ (LinearMap.range f) + Module.finrank ℝ (LinearMap.range g) := by
  have hmono := Submodule.finrank_mono (show LinearMap.range (f + g) ≤
    LinearMap.range f ⊔ LinearMap.range g from fun _ ⟨x, hx⟩ => hx ▸ Submodule.add_mem_sup ⟨x, rfl⟩ ⟨x, rfl⟩)
  have hsup := Submodule.finrank_sup_add_finrank_inf_eq (LinearMap.range f) (LinearMap.range g)
  omega

/-- Subadditivity of `finrank (range (∑ a ∈ S, T a))` over any finite index set `S`. -/
theorem finrank_range_sum_le {ι U W : Type*} [DecidableEq ι]
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    (S : Finset ι) (T : ι → (U →ₗ[ℝ] W)) :
    Module.finrank ℝ (LinearMap.range (∑ a ∈ S, T a)) ≤
      ∑ a ∈ S, Module.finrank ℝ (LinearMap.range (T a)) := by
  induction S using Finset.induction_on with
  | empty => rw [Finset.sum_empty, Finset.sum_empty, LinearMap.range_zero, finrank_bot]
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha]
    exact le_trans (finrank_range_add_le (T a) (∑ b ∈ s, T b)) (Nat.add_le_add_left ih _)

/-- Any linear head `O ∘ V` factoring through a `d_v`-dimensional value channel has rank at most `d_v`. -/
theorem finrank_range_comp_le_intermediate {U W : Type*}
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    (d_v : ℕ) (O : (Fin d_v → ℝ) →ₗ[ℝ] W) (V : U →ₗ[ℝ] (Fin d_v → ℝ)) :
    Module.finrank ℝ (LinearMap.range (O.comp V)) ≤ d_v := by
  have h1 := Submodule.finrank_mono (show LinearMap.range (O.comp V) ≤ LinearMap.range O from
    fun _ ⟨x, hx⟩ => hx ▸ ⟨V x, rfl⟩)
  have h2 := LinearMap.finrank_range_add_finrank_ker O
  rw [Module.finrank_fin_fun] at h2; omega

/-- **Multi-Head Sum Rank Cap (`multiHead_sum_finrank_le`):**
a sum of `h` attention heads each factoring through a `d_v`-dimensional value channel has
`finrank (range (∑_{a : Fin h} O_a ∘ V_a)) ≤ h * d_v`. -/
theorem multiHead_sum_finrank_le {U W : Type*}
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    (h d_v : ℕ) (O : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] W)) (V : Fin h → (U →ₗ[ℝ] (Fin d_v → ℝ))) :
    Module.finrank ℝ (LinearMap.range (∑ a : Fin h, (O a).comp (V a))) ≤ h * d_v :=
  calc Module.finrank ℝ (LinearMap.range (∑ a : Fin h, (O a).comp (V a)))
      ≤ ∑ a : Fin h, Module.finrank ℝ (LinearMap.range ((O a).comp (V a))) :=
        finrank_range_sum_le Finset.univ _
    _ ≤ ∑ _a : Fin h, d_v := Finset.sum_le_sum fun a _ => finrank_range_comp_le_intermediate d_v (O a) (V a)
    _ = h * d_v := by simp

/-- Subset version: summing `k = K.card` heads of dimension `d_v` has rank at most `K.card * d_v`. -/
theorem multiHead_subset_finrank_le {U W : Type*}
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    {h d_v : ℕ} (K : Finset (Fin h))
    (O : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] W)) (V : Fin h → (U →ₗ[ℝ] (Fin d_v → ℝ))) :
    Module.finrank ℝ (LinearMap.range (∑ a ∈ K, (O a).comp (V a))) ≤ K.card * d_v :=
  calc Module.finrank ℝ (LinearMap.range (∑ a ∈ K, (O a).comp (V a)))
      ≤ ∑ a ∈ K, Module.finrank ℝ (LinearMap.range ((O a).comp (V a))) :=
        finrank_range_sum_le K _
    _ ≤ ∑ _a ∈ K, d_v := Finset.sum_le_sum fun a _ => finrank_range_comp_le_intermediate d_v (O a) (V a)
    _ = K.card * d_v := by simp

/-- Joint-OV head edit cap: simultaneously editing BOTH `O_a` and `V_a` on `K` heads
(`∑_{a ∈ K} (O'_a ∘ V'_a - O_a ∘ V_a)`) has rank at most `2 * K.card * d_v`. -/
theorem multiHead_jointOV_edit_finrank_le {U W : Type*}
    [AddCommGroup U] [Module ℝ U]
    [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W]
    {h d_v : ℕ} (K : Finset (Fin h))
    (O O' : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] W)) (V V' : Fin h → (U →ₗ[ℝ] (Fin d_v → ℝ))) :
    Module.finrank ℝ (LinearMap.range (∑ a ∈ K, ((O' a).comp (V' a) - (O a).comp (V a)))) ≤
      2 * K.card * d_v := by
  have hsub : (∑ a ∈ K, ((O' a).comp (V' a) - (O a).comp (V a))) =
      (∑ a ∈ K, (O' a).comp (V' a)) + ∑ a ∈ K, ((-O a).comp (V a)) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun a _ => by ext x; simp [sub_eq_add_neg]
  rw [hsub]
  have h1 := finrank_range_add_le (∑ a ∈ K, (O' a).comp (V' a)) (∑ a ∈ K, ((-O a).comp (V a)))
  have h2 := multiHead_subset_finrank_le K O' V'
  have h3 := multiHead_subset_finrank_le K (fun a => -O a) V
  have hmul : 2 * K.card * d_v = K.card * d_v + K.card * d_v := by ring
  omega

/-- **Multi-Head Cellular Sheaf `H¹` & `H⁰` Rank-Change Cap (`multiHead_sheaf_H1_H0_rank_change_bound`):**
plugged directly into `CellularSheafObstruction.volk_H1_rank_change_bound` and
`volk_H0_rank_change_bound`: if editing `k = K.card` heads of dimension `d_v` produces coboundary
delta `δ₀(F') - δ₀(F) = ∑_{a ∈ K} O_a ∘ W_a`, then BOTH `dim H¹` and `dim H⁰` change by at most
`k * d_v`. -/
theorem multiHead_sheaf_H1_H0_rank_change_bound {V E : Type*} [Fintype V] [Fintype E]
    {G : DirGraph V E} (F : CellularSheaf G)
    (resSrc' : ∀ e : E, (Fin (F.vDim (G.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    {h d_v : ℕ} (K : Finset (Fin h))
    (O : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] C1 F))
    (W : Fin h → (C0 F →ₗ[ℝ] (Fin d_v → ℝ)))
    (hΔ : δ0 (editedSheaf F resSrc' resTgt') - δ0 F = ∑ a ∈ K, (O a).comp (W a)) :
    let F' := editedSheaf F resSrc' resTgt'
    |(Module.finrank ℝ (H1 F') : ℤ) - (Module.finrank ℝ (H1 F) : ℤ)| ≤ (K.card * d_v : ℤ) ∧
    |(Module.finrank ℝ (H0 F') : ℤ) - (Module.finrank ℝ (H0 F) : ℤ)| ≤ (K.card * d_v : ℤ) := by
  intro F'
  have hrank_z : (Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) : ℤ) ≤ (K.card * d_v : ℤ) := by
    exact_mod_cast (hΔ ▸ multiHead_subset_finrank_le K O W)
  exact ⟨le_trans (volk_H1_rank_change_bound F resSrc' resTgt') hrank_z,
    le_trans (volk_H0_rank_change_bound F resSrc' resTgt') hrank_z⟩

/-- **Multi-Head Cellular Sheaf Obstruction Survival Theorem (`multiHead_sheaf_obstruction_survives`):**
directly wired to `CellularSheafObstruction.obstruction_survives_low_rank_edit`:
if `k * d_v < dim H¹(G; F)`, then NO edit of `k` attention heads (each of dimension `d_v`) can
eliminate the gluing obstruction — strictly `0 < dim H¹(G; F')` and
`dim H¹(G; F) - k * d_v ≤ dim H¹(G; F')`. -/
theorem multiHead_sheaf_obstruction_survives {V E : Type*} [Fintype V] [Fintype E]
    {G : DirGraph V E} (F : CellularSheaf G)
    (resSrc' : ∀ e : E, (Fin (F.vDim (G.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    {h d_v : ℕ} (K : Finset (Fin h))
    (O : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] C1 F))
    (W : Fin h → (C0 F →ₗ[ℝ] (Fin d_v → ℝ)))
    (hΔ : δ0 (editedSheaf F resSrc' resTgt') - δ0 F = ∑ a ∈ K, (O a).comp (W a))
    (hlt : K.card * d_v < Module.finrank ℝ (H1 F)) :
    let F' := editedSheaf F resSrc' resTgt'
    0 < Module.finrank ℝ (H1 F') ∧
      Module.finrank ℝ (H1 F) - K.card * d_v ≤ Module.finrank ℝ (H1 F') := by
  intro F'
  have hrank : Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) ≤ K.card * d_v :=
    hΔ ▸ multiHead_subset_finrank_le K O W
  have hsurv := obstruction_survives_low_rank_edit F resSrc' resTgt' (lt_of_le_of_lt hrank hlt)
  exact ⟨hsurv.1, le_trans (Nat.sub_le_sub_left hrank _) hsurv.2⟩

/-- **Joint-OV Multi-Head Obstruction Survival Corollary (`2 * k * d_v` threshold):**
even if BOTH `W_O` and `W_V` are edited jointly on `k` heads, any gluing obstruction with
`2 * k * d_v < dim H¹(G; F)` strictly survives. -/
theorem multiHead_jointOV_sheaf_obstruction_survives {V E : Type*} [Fintype V] [Fintype E]
    {G : DirGraph V E} (F : CellularSheaf G)
    (resSrc' : ∀ e : E, (Fin (F.vDim (G.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    {h d_v : ℕ} (K : Finset (Fin h))
    (O O' : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] C1 F))
    (W W' : Fin h → (C0 F →ₗ[ℝ] (Fin d_v → ℝ)))
    (hΔ : δ0 (editedSheaf F resSrc' resTgt') - δ0 F =
      ∑ a ∈ K, ((O' a).comp (W' a) - (O a).comp (W a)))
    (hlt : 2 * K.card * d_v < Module.finrank ℝ (H1 F)) :
    let F' := editedSheaf F resSrc' resTgt'
    |(Module.finrank ℝ (H1 F') : ℤ) - (Module.finrank ℝ (H1 F) : ℤ)| ≤ (2 * K.card * d_v : ℤ) ∧
      0 < Module.finrank ℝ (H1 F') := by
  intro F'
  have hrank : Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) ≤ 2 * K.card * d_v :=
    hΔ ▸ multiHead_jointOV_edit_finrank_le K O O' W W'
  exact ⟨le_trans (volk_H1_rank_change_bound F resSrc' resTgt') (by exact_mod_cast hrank),
    (obstruction_survives_low_rank_edit F resSrc' resTgt' (lt_of_le_of_lt hrank hlt)).1⟩

/-- **Concrete Single-Edge Multi-Head Restriction Edit Witness:**
when a cellular sheaf's target restriction map on a single edge `e₀` is perturbed by a sum of
`K` head channels `∑_{a ∈ K} O_a ∘ V_a` (leaving all other edges and `resSrc` untouched), the
coboundary difference `δ₀(F') - δ₀(F)` literally factors through those `K` head channels, so
`dim H¹` shifts by at most `K.card * d_v` and obstructions with `K.card * d_v < dim H¹(F)`
strictly survive. -/
theorem multiHead_edgeEdit_sheaf_obstruction_survives {V E : Type*} [Fintype V] [Fintype E]
    [DecidableEq E] {G : DirGraph V E} (F : CellularSheaf G) (e₀ : E)
    {h d_v : ℕ} (K : Finset (Fin h))
    (O : Fin h → ((Fin d_v → ℝ) →ₗ[ℝ] (Fin (F.eDim e₀) → ℝ)))
    (W : Fin h → ((Fin (F.vDim (G.tgt e₀)) → ℝ) →ₗ[ℝ] (Fin d_v → ℝ))) :
    let resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ) :=
      fun e => if he : e = e₀ then he ▸ (F.resTgt e₀ + ∑ a ∈ K, (O a).comp (W a)) else F.resTgt e
    let F' := editedSheaf F F.resSrc resTgt'
    |(Module.finrank ℝ (H1 F') : ℤ) - (Module.finrank ℝ (H1 F) : ℤ)| ≤ (K.card * d_v : ℤ) ∧
      (K.card * d_v < Module.finrank ℝ (H1 F) → 0 < Module.finrank ℝ (H1 F')) := by
  intro resTgt' F'
  let incl : (Fin (F.eDim e₀) → ℝ) →ₗ[ℝ] C1 F :=
    { toFun := fun v => WithLp.toLp 2 (fun p : Σ e : E, Fin (F.eDim e) =>
        if he : p.1 = e₀ then v (he ▸ p.2) else 0)
      map_add' := fun u v => by
        ext ⟨e, i⟩; change (if he : e = e₀ then (u + v) (he ▸ i) else 0) =
          (if he : e = e₀ then u (he ▸ i) else 0) + (if he : e = e₀ then v (he ▸ i) else 0)
        by_cases he : e = e₀
        · subst he; simp
        · simp [he]
      map_smul' := fun r u => by
        ext ⟨e, i⟩; change (if he : e = e₀ then (r • u) (he ▸ i) else 0) =
          r * (if he : e = e₀ then u (he ▸ i) else 0)
        by_cases he : e = e₀
        · subst he; simp
        · simp [he] }
  let proj : C0 F →ₗ[ℝ] (Fin (F.vDim (G.tgt e₀)) → ℝ) :=
    { toFun := fun φ => stalkAt F φ (G.tgt e₀), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  have hΔ : δ0 F' - δ0 F = ∑ a ∈ K, (incl.comp (O a)).comp ((W a).comp proj) := by
    ext φ ⟨e, i⟩
    change (F'.resTgt e (stalkAt F' φ (G.tgt e)) i - F'.resSrc e (stalkAt F' φ (G.src e)) i) -
        (F.resTgt e (stalkAt F φ (G.tgt e)) i - F.resSrc e (stalkAt F φ (G.src e)) i) =
      ((∑ a ∈ K, (incl.comp (O a)).comp ((W a).comp proj)) φ).ofLp ⟨e, i⟩
    rw [LinearMap.sum_apply, WithLp.ofLp_sum, Finset.sum_apply]
    by_cases he : e = e₀
    · subst he
      have hrhs : ∑ a ∈ K, (incl (O a (W a (stalkAt F φ (G.tgt e))))).ofLp ⟨e, i⟩ =
          ∑ a ∈ K, O a (W a (stalkAt F φ (G.tgt e))) i :=
        Finset.sum_congr rfl fun a _ => by simp [incl]
      have hres : F'.resTgt e (stalkAt F' φ (G.tgt e)) i =
          F.resTgt e (stalkAt F φ (G.tgt e)) i + ∑ a ∈ K, O a (W a (stalkAt F φ (G.tgt e))) i := by
        simp [F', editedSheaf, resTgt']; rfl
      change (F'.resTgt e (stalkAt F' φ (G.tgt e)) i - F.resSrc e (stalkAt F φ (G.src e)) i) -
          (F.resTgt e (stalkAt F φ (G.tgt e)) i - F.resSrc e (stalkAt F φ (G.src e)) i) =
        ∑ a ∈ K, (incl (O a (W a (stalkAt F φ (G.tgt e))))).ofLp ⟨e, i⟩
      rw [hres, hrhs]; ring
    · have hrhs : ∑ a ∈ K, (incl (O a (W a (stalkAt F φ (G.tgt e₀))))).ofLp ⟨e, i⟩ = 0 :=
        Finset.sum_eq_zero fun a _ => by simp [incl, he]
      have hres : F'.resTgt e (stalkAt F' φ (G.tgt e)) i = F.resTgt e (stalkAt F φ (G.tgt e)) i := by
        simp only [F', editedSheaf, resTgt', he, ↓reduceDIte]; rfl
      change (F'.resTgt e (stalkAt F' φ (G.tgt e)) i - F.resSrc e (stalkAt F φ (G.src e)) i) -
          (F.resTgt e (stalkAt F φ (G.tgt e)) i - F.resSrc e (stalkAt F φ (G.src e)) i) =
        ∑ a ∈ K, (incl (O a (W a (stalkAt F φ (G.tgt e₀))))).ofLp ⟨e, i⟩
      rw [hres, hrhs]; ring
  exact ⟨(multiHead_sheaf_H1_H0_rank_change_bound F F.resSrc resTgt' K
      (fun a => incl.comp (O a)) (fun a => (W a).comp proj) hΔ).1,
    fun hlt => (multiHead_sheaf_obstruction_survives F F.resSrc resTgt' K
      (fun a => incl.comp (O a)) (fun a => (W a).comp proj) hΔ hlt).1⟩

end MultiHeadSheafCap

end AtlasWhitebox.SwiGLU.FullBlockGaugeDescent
