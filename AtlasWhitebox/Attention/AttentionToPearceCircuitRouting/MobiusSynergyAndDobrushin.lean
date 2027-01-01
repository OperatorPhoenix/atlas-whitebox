import AtlasWhitebox.Attention.AttentionToPearceCircuitRouting.GaugeBoundsFirewall

namespace AtlasWhitebox.Attention.AttentionToPearceCircuitRouting

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open AtlasWhitebox.Attention.MultiLayerTransformerPathAlgebra
open AtlasWhitebox.Attention.AttentionCircuitCompositionAlgebra
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open AtlasWhitebox.Hodge.DobrushinHodgeRankCollapse
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear
open AtlasWhitebox.Superposition.CircuitIdentifiabilityUniqueness

/-! ## 3. Exact Cross-Position 2-Token Möbius Synergy & Dobrushin–Hodge Decay -/

section MobiusSynergyAndDobrushin

variable {N d : Type*} [Fintype N] [Fintype d]

/-- Perturb token at position `p` by additive vector `δ`, leaving all other positions unchanged. -/
def perturbTok [DecidableEq N] (x : N → (d → ℝ)) (p : N) (δ : d → ℝ) : N → (d → ℝ) :=
  fun m => if m = p then x m + δ else x m

/-- Exact 2-position Möbius synergy (mixed 2nd finite difference / 2-face interaction) of a
sequence functional `f` with respect to perturbations `(δj, δk)` at positions `(j, k)`. -/
def mobiusSynergy2 [DecidableEq N] (f : (N → (d → ℝ)) → ℝ)
    (x : N → (d → ℝ)) (j k : N) (δj δk : d → ℝ) : ℝ :=
  f (perturbTok (perturbTok x j δj) k δk) -
    f (perturbTok x j δj) -
    f (perturbTok x k δk) +
    f x

theorem attnResidualOut_perturbTok [DecidableEq N] (A : Matrix N N ℝ) (W_OV : Matrix d d ℝ)
    (x : N → (d → ℝ)) (i p : N) (δ : d → ℝ) :
    attnResidualOut A W_OV (perturbTok x p δ) i =
      attnResidualOut A W_OV x i +
        ((if i = p then δ else 0) + A i p • (W_OV.mulVec δ)) := by
  funext c
  unfold attnResidualOut attnOut perturbTok
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply]
  have hsum :
      (∑ j : N, A i j * (W_OV.mulVec (if j = p then x j + δ else x j)) c) =
        (∑ j : N, A i j * (W_OV.mulVec (x j)) c) + A i p * (W_OV.mulVec δ) c := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ p),
      ← Finset.add_sum_erase _ (fun j => A i j * (W_OV.mulVec (x j)) c) (Finset.mem_univ p)]
    simp only [↓reduceIte, Matrix.mulVec_add, Pi.add_apply]
    have hrest :
        ∑ j ∈ Finset.univ.erase p,
            A i j * (W_OV.mulVec (if j = p then x j + δ else x j)) c =
          ∑ j ∈ Finset.univ.erase p, A i j * (W_OV.mulVec (x j)) c :=
      Finset.sum_congr rfl fun j hj => by simp [(Finset.mem_erase.mp hj).1]
    rw [hrest]; ring
  rw [hsum]; split_ifs <;> simp <;> ring

/-- Universal quadratic-form 2-face polarization identity:
`Q(z + u + v) - Q(z + u) - Q(z + v) + Q(z) = 2 * (u ⬝ᵥ H *ᵥ v)` for any symmetric `H`. -/
theorem symm_quad_mobius_diff {H : Matrix d d ℝ} (hH : H.IsSymm) (z u v : d → ℝ) :
    ((z + u + v) ⬝ᵥ H.mulVec (z + u + v)) -
      ((z + u) ⬝ᵥ H.mulVec (z + u)) -
      ((z + v) ⬝ᵥ H.mulVec (z + v)) +
      (z ⬝ᵥ H.mulVec z) = 2 * (u ⬝ᵥ H.mulVec v) := by
  rw [symm_quad_add hH (z + u) v, symm_quad_add hH z u, symm_quad_add hH z v, add_dotProduct]
  ring

/-- **MAIN THEOREM 3 — Exact Cross-Position 2-Token Möbius Synergy (`Attention→Pearce`):**
For any symmetric Pearce matrix `H`, fixed attention weights `A`, and distinct context positions
`j ≠ i`, `k ≠ i`, the exact 2-position Möbius synergy is
`Δ_{j,k} = 2 * A_{ij} * A_{ik} * (δ_jᵀ (W_OVᵀ H W_OV) δ_k)`. -/
theorem attnPearce_mobiusSynergy2_exact [DecidableEq N]
    (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ) (hH : H.IsSymm)
    (x : N → (d → ℝ)) {i j k : N} (hji : j ≠ i) (hki : k ≠ i)
    (δj δk : d → ℝ) :
    mobiusSynergy2 (fun seq => attnPearceReadout A W_OV H seq i) x j k δj δk =
      2 * A i j * A i k * (δj ⬝ᵥ (routedPearce W_OV H).mulVec δk) := by
  dsimp only [mobiusSynergy2, attnPearceReadout]
  have h1 := attnResidualOut_perturbTok A W_OV x i j δj
  have h2 := attnResidualOut_perturbTok A W_OV x i k δk
  have h12 := attnResidualOut_perturbTok A W_OV (perturbTok x j δj) i k δk
  rw [h1] at h12
  simp only [Ne.symm hji, Ne.symm hki, ↓reduceIte, zero_add] at h1 h2 h12
  rw [h12, h1, h2, symm_quad_mobius_diff hH,
    smul_dotProduct, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_routedPearce_eq]
  ring

/-- Query-to-context 2-position Möbius synergy (`j = i`, `k ≠ i`):
combines residual–attention cross-coupling `H W_OV` with self-attention routing `A_{ii} M_v`. -/
theorem attnPearce_mobiusSynergy2_with_query [DecidableEq N]
    (A : Matrix N N ℝ) (W_OV H : Matrix d d ℝ) (hH : H.IsSymm)
    (x : N → (d → ℝ)) {i k : N} (hki : k ≠ i) (δi δk : d → ℝ) :
    mobiusSynergy2 (fun seq => attnPearceReadout A W_OV H seq i) x i k δi δk =
      2 * A i k * (δi ⬝ᵥ ((H * W_OV + A i i • routedPearce W_OV H).mulVec δk)) := by
  dsimp only [mobiusSynergy2, attnPearceReadout]
  have h1 := attnResidualOut_perturbTok A W_OV x i i δi
  have h2 := attnResidualOut_perturbTok A W_OV x i k δk
  have h12 := attnResidualOut_perturbTok A W_OV (perturbTok x i δi) i k δk
  rw [h1] at h12
  simp only [↓reduceIte, Ne.symm hki, zero_add] at h1 h2 h12
  rw [h12, h1, h2, symm_quad_mobius_diff hH,
    Matrix.add_mulVec, Matrix.smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul,
    Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul, add_dotProduct,
    smul_dotProduct, smul_eq_mul, ← Matrix.mulVec_mulVec, dotProduct_routedPearce_eq]
  ring

/-- **Impossibility 1 — Pure Linear Attention Has Zero 2-Token Synergy:**
Any linear readout of attention `vᵀ (x_i + ∑_m A_{im} W_OV x_m)` has identically zero 2-position
Möbius synergy for all positions `(j, k)` and all perturbations `(δj, δk)`. -/
theorem linear_attention_mobiusSynergy2_zero [DecidableEq N]
    (A : Matrix N N ℝ) (W_OV : Matrix d d ℝ) (v : d → ℝ)
    (x : N → (d → ℝ)) (i j k : N) (δj δk : d → ℝ) :
    mobiusSynergy2 (fun seq => v ⬝ᵥ attnResidualOut A W_OV seq i) x j k δj δk = 0 := by
  dsimp only [mobiusSynergy2]
  have h1 := attnResidualOut_perturbTok A W_OV x i j δj
  have h2 := attnResidualOut_perturbTok A W_OV x i k δk
  have h12 := attnResidualOut_perturbTok A W_OV (perturbTok x j δj) i k δk
  rw [h1] at h12
  rw [h12, h1, h2]; simp only [dotProduct_add]; ring

omit [Fintype N] [Fintype d] in
/-- **Impossibility 2 — Arbitrary Nonlinear Positionwise MLP Has Zero Cross-Token Synergy:**
Any single-token function `g (seq i)` (even arbitrarily nonlinear) has identically zero 2-position
Möbius synergy whenever `j ≠ i ∨ k ≠ i`. -/
theorem single_token_mlp_mobiusSynergy2_zero [DecidableEq N]
    (g : (d → ℝ) → ℝ) (x : N → (d → ℝ)) {i j k : N} (hne : j ≠ i ∨ k ≠ i)
    (δj δk : d → ℝ) :
    mobiusSynergy2 (fun seq => g (seq i)) x j k δj δk = 0 := by
  unfold mobiusSynergy2 perturbTok
  rcases hne with hji | hki
  · by_cases hik : i = k
    · subst hik; simp [hji.symm]
    · simp [hji.symm, hik]
  · simp [hki.symm]

/-- **Strict Expressivity Separation Witness (`Attention→SwiGLU-Pearce` vs. Pure Attention / Pure MLP):**
For every model dimension `n ≥ 1` and sequence length `T ≥ 3`, there exist a 1-neuron SwiGLU
Pearce matrix `H_v = pearceMatrix Wg Wu Wd v`, row-stochastic attention `A`, `W_OV = 1`, and unit
perturbations `δ₁, δ₂` at positions `1, 2` (query `0`) whose 2-token Möbius synergy is strictly
positive (`1 / 2 > 0`), whereas EVERY linear attention readout AND EVERY positionwise MLP achieves `0`. -/
theorem attnPearce_nonzero_mobiusSynergy2_witness {n T : ℕ} (hn : 0 < n) (hT : 3 ≤ T) :
    ∃ (Wg Wu : Matrix (Fin 1) (Fin n) ℝ) (Wd : Matrix (Fin n) (Fin 1) ℝ) (v : Fin n → ℝ)
      (A : Matrix (Fin T) (Fin T) ℝ) (x : Fin T → (Fin n → ℝ)) (δ₁ δ₂ : Fin n → ℝ),
      IsRowStochastic A ∧
      mobiusSynergy2
        (fun seq => attnPearceReadout A (1 : Matrix (Fin n) (Fin n) ℝ)
          (pearceMatrix Wg Wu Wd v) seq ⟨0, by omega⟩)
        x ⟨1, by omega⟩ ⟨2, by omega⟩ δ₁ δ₂ = 1 / 2 := by
  let e0 : Fin n → ℝ := Pi.single ⟨0, hn⟩ (1 : ℝ)
  let Wg : Matrix (Fin 1) (Fin n) ℝ := fun _ c => if c.1 = 0 then (1 : ℝ) else 0
  let Wu : Matrix (Fin 1) (Fin n) ℝ := fun _ c => if c.1 = 0 then (1 : ℝ) else 0
  let Wd : Matrix (Fin n) (Fin 1) ℝ := fun r _ => if r.1 = 0 then (1 : ℝ) else 0
  let A : Matrix (Fin T) (Fin T) ℝ := fun _ j =>
    if j.1 = 1 then (1 / 2 : ℝ) else if j.1 = 2 then (1 / 2 : ℝ) else 0
  have hstoch : IsRowStochastic A := by
    refine ⟨fun r c => by dsimp only [A]; split_ifs <;> norm_num, fun r => ?_⟩
    have h12 : (⟨1, by omega⟩ : Fin T) ≠ ⟨2, by omega⟩ := by simp [Fin.ext_iff]
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (⟨1, by omega⟩ : Fin T)),
      ← Finset.add_sum_erase _ _
        (Finset.mem_erase.mpr ⟨h12.symm, Finset.mem_univ (⟨2, by omega⟩ : Fin T)⟩)]
    have hzero : ∑ c ∈ (Finset.univ.erase (⟨1, by omega⟩ : Fin T)).erase ⟨2, by omega⟩, A r c = 0 :=
      Finset.sum_eq_zero fun c hc => by
        have hc2 : c.1 ≠ 2 := fun h => (Finset.mem_erase.mp hc).1 (Fin.ext h)
        have hc1 : c.1 ≠ 1 := fun h => (Finset.mem_erase.mp (Finset.mem_erase.mp hc).2).1 (Fin.ext h)
        simp [A, hc1, hc2]
    rw [hzero, add_zero]; simp [A]; norm_num
  refine ⟨Wg, Wu, Wd, e0, A, fun _ => 0, e0, e0, hstoch, ?_⟩
  rw [attnPearce_mobiusSynergy2_exact A (1 : Matrix (Fin n) (Fin n) ℝ) (pearceMatrix Wg Wu Wd e0)
    (pearceMatrix_isSymm Wg Wu Wd e0) (fun _ => 0) (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff]) e0 e0]
  have hM : routedPearce (1 : Matrix (Fin n) (Fin n) ℝ) (pearceMatrix Wg Wu Wd e0) =
      pearceMatrix Wg Wu Wd e0 := by simp [routedPearce]
  have hquad : e0 ⬝ᵥ (pearceMatrix Wg Wu Wd e0).mulVec e0 = 1 := by
    have hdot : e0 ⬝ᵥ (pearceMatrix Wg Wu Wd e0).mulVec e0 =
        pearceMatrix Wg Wu Wd e0 ⟨0, hn⟩ ⟨0, hn⟩ := by
      simp [e0, dotProduct, Matrix.mulVec, Pi.single_apply]
    rw [hdot]
    simp only [pearceMatrix, Matrix.of_apply, Finset.univ_unique, Fin.default_eq_zero,
      Finset.sum_singleton]
    have hwd : ∑ r : Fin n, e0 r * Wd r 0 = 1 := by
      rw [Finset.sum_eq_single (⟨0, hn⟩ : Fin n)]
      · simp [e0, Wd]
      · intro r _ hr; simp [e0, hr]
      · intro hnot; exact (hnot (Finset.mem_univ _)).elim
    rw [hwd]; simp [Wg, Wu]; norm_num
  rw [hM, hquad]; simp [A]

/-- Viewing `attnOut A W_OV x` in `EuclideanSpace ℝ d` equals `matApply A` applied to the mapped
value vectors `W_OV *ᵥ x m`. -/
theorem toLp_attnOut_eq_matApply (A : Matrix N N ℝ) (W_OV : Matrix d d ℝ) (x : N → (d → ℝ)) :
    (fun p : N => WithLp.toLp 2 (attnOut A W_OV x p)) =
      matApply A (fun m : N => WithLp.toLp 2 (W_OV.mulVec (x m))) := by
  funext p; ext c
  simp only [attnOut, matApply]
  rw [WithLp.ofLp_sum]
  simp [Finset.sum_apply, WithLp.ofLp_smul]

/-- Operator-norm scaling of `vecDiam` under linear map `W_OV.mulVec`. -/
theorem vecDiam_mulVec_le [Nonempty N] (W_OV : Matrix d d ℝ) {L_OV : ℝ} (hLOV_nn : 0 ≤ L_OV)
    (hOV : ∀ u : d → ℝ, ‖WithLp.toLp 2 (W_OV.mulVec u)‖ ≤ L_OV * ‖WithLp.toLp 2 u‖)
    (x : N → (d → ℝ)) :
    AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (W_OV.mulVec (x m))) ≤
      L_OV * AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (x m)) := by
  unfold AttentionSoftmaxPolytopeGeometry.vecDiam
  rw [Finset.sup'_le_iff]
  intro pq _
  have hsub : WithLp.toLp 2 (W_OV.mulVec (x pq.1)) - WithLp.toLp 2 (W_OV.mulVec (x pq.2)) =
      WithLp.toLp 2 (W_OV.mulVec (x pq.1 - x pq.2)) := by ext c; simp [Matrix.mulVec_sub]
  have hsub_x : WithLp.toLp 2 (x pq.1 - x pq.2) = WithLp.toLp 2 (x pq.1) - WithLp.toLp 2 (x pq.2) := by
    ext c; rfl
  dsimp only
  rw [hsub]
  refine (hOV (x pq.1 - x pq.2)).trans ?_
  rw [hsub_x]
  exact mul_le_mul_of_nonneg_left
    (Finset.le_sup' (fun ab : N × N => ‖WithLp.toLp 2 (x ab.1) - WithLp.toLp 2 (x ab.2)‖)
      (Finset.mem_univ pq)) hLOV_nn

/-- **Exact Dobrushin–Hodge Query-to-Query Attention-Output Contraction:**
For row-softmax attention `A = rowSoftmaxTemp β Lmat` (`0 ≤ β`), the Euclidean difference between
any two queries' attention outputs contracts by `tanh(β Ω(Lmat) / 4) * L_OV * vecDiam(x)`. -/
theorem attnOut_diff_norm_le_dobrushin_hodge [Nonempty N]
    (β : ℝ) (hβ : 0 ≤ β) (Lmat : Matrix N N ℝ) (W_OV : Matrix d d ℝ)
    {L_OV : ℝ} (hLOV_nn : 0 ≤ L_OV)
    (hOV : ∀ u : d → ℝ, ‖WithLp.toLp 2 (W_OV.mulVec u)‖ ≤ L_OV * ‖WithLp.toLp 2 u‖)
    (x : N → (d → ℝ)) (p q : N) :
    let A := rowSoftmaxTemp β Lmat
    ‖WithLp.toLp 2 (attnOut A W_OV x p) - WithLp.toLp 2 (attnOut A W_OV x q)‖ ≤
      Real.tanh (β * hodgeOscillation Lmat / 4) * L_OV *
        AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (x m)) := by
  intro A
  have hdiff_le_diam :
      ‖WithLp.toLp 2 (attnOut A W_OV x p) - WithLp.toLp 2 (attnOut A W_OV x q)‖ ≤
        AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (attnOut A W_OV x m)) :=
    Finset.le_sup' (fun ab : N × N =>
      ‖WithLp.toLp 2 (attnOut A W_OV x ab.1) - WithLp.toLp 2 (attnOut A W_OV x ab.2)‖)
      (Finset.mem_univ (p, q))
  have hcontr :
      AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (attnOut A W_OV x m)) ≤
        dobrushin A *
          AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (W_OV.mulVec (x m))) := by
    rw [toLp_attnOut_eq_matApply]
    exact dobrushin_diam_contraction (rowSoftmaxTemp_isRowStochastic β Lmat) _
  have hdob_le : dobrushin A ≤ Real.tanh (β * hodgeOscillation Lmat / 4) := by
    rw [dobrushin_eq_dobrushinCoeff]
    exact (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ Lmat).1
  have hstep := mul_le_mul hdob_le (vecDiam_mulVec_le W_OV hLOV_nn hOV x)
    (AttentionSoftmaxPolytopeGeometry.vecDiam_nonneg _) ((dobrushin_nonneg A).trans hdob_le)
  linarith [hdiff_le_diam.trans hcontr]

/-- Convex-hull norm bound: for any row-stochastic `A`, `‖attnOut A W_OV x p‖₂ ≤ L_OV * R_X`. -/
theorem attnOut_norm_le_of_isRowStochastic {A : Matrix N N ℝ} (hA : IsRowStochastic A)
    (W_OV : Matrix d d ℝ) {L_OV R_X : ℝ} (hLOV_nn : 0 ≤ L_OV)
    (hOV : ∀ u : d → ℝ, ‖WithLp.toLp 2 (W_OV.mulVec u)‖ ≤ L_OV * ‖WithLp.toLp 2 u‖)
    (x : N → (d → ℝ)) (hx : ∀ m : N, ‖WithLp.toLp 2 (x m)‖ ≤ R_X) (p : N) :
    ‖WithLp.toLp 2 (attnOut A W_OV x p)‖ ≤ L_OV * R_X := by
  have hsum_eq :
      WithLp.toLp 2 (attnOut A W_OV x p) =
        ∑ m : N, A p m • WithLp.toLp 2 (W_OV.mulVec (x m)) := by
    ext c; simp only [attnOut]; rw [WithLp.ofLp_sum]; simp [Finset.sum_apply, WithLp.ofLp_smul]
  rw [hsum_eq]
  calc ‖∑ m : N, A p m • WithLp.toLp 2 (W_OV.mulVec (x m))‖
      ≤ ∑ m : N, ‖A p m • WithLp.toLp 2 (W_OV.mulVec (x m))‖ := norm_sum_le _ _
    _ ≤ ∑ m : N, A p m * (L_OV * R_X) := Finset.sum_le_sum fun m _ => by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hA.1 p m)]
        exact mul_le_mul_of_nonneg_left
          ((hOV (x m)).trans (mul_le_mul_of_nonneg_left (hx m) hLOV_nn)) (hA.1 p m)
    _ = L_OV * R_X := by rw [← Finset.sum_mul, hA.2 p, one_mul]

/-- **MAIN THEOREM 4 — Dobrushin–Hodge Decay of Query-to-Query Attention→Pearce Routing Variance:**
For row-softmax attention `A = rowSoftmaxTemp β Lmat` (`0 ≤ β`) and symmetric Pearce matrix `H`,
the query-to-query variation of `u_pᵀ H u_p` contracts as:
`|u_pᵀ H u_p - u_qᵀ H u_q| ≤ 2 * L_H * L_OV² * R_X * vecDiam(x) * tanh(β Ω(Lmat) / 4)`. -/
theorem pureRoutedPearce_query_variance_dobrushin_hodge_decay [Nonempty N]
    (β : ℝ) (hβ : 0 ≤ β) (Lmat : Matrix N N ℝ) (W_OV H : Matrix d d ℝ)
    (hH : H.IsSymm) (L_OV L_H R_X : ℝ)
    (hLOV_nn : 0 ≤ L_OV) (hLH_nn : 0 ≤ L_H)
    (hOV : ∀ u : d → ℝ, ‖WithLp.toLp 2 (W_OV.mulVec u)‖ ≤ L_OV * ‖WithLp.toLp 2 u‖)
    (hH_op : ∀ u : d → ℝ, ‖WithLp.toLp 2 (H.mulVec u)‖ ≤ L_H * ‖WithLp.toLp 2 u‖)
    (x : N → (d → ℝ)) (hx : ∀ m : N, ‖WithLp.toLp 2 (x m)‖ ≤ R_X) (p q : N) :
    let A := rowSoftmaxTemp β Lmat
    let u_p := attnOut A W_OV x p
    let u_q := attnOut A W_OV x q
    |u_p ⬝ᵥ H.mulVec u_p - u_q ⬝ᵥ H.mulVec u_q| ≤
      2 * L_H * L_OV ^ 2 * R_X *
        AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (x m)) *
        Real.tanh (β * hodgeOscillation Lmat / 4) := by
  intro A u_p u_q
  have hRX_nn : 0 ≤ R_X := (norm_nonneg _).trans (hx p)
  have hstoch : IsRowStochastic A := rowSoftmaxTemp_isRowStochastic β Lmat
  have hdiff_id : u_p ⬝ᵥ H.mulVec u_p - u_q ⬝ᵥ H.mulVec u_q =
      inner ℝ (WithLp.toLp 2 (u_p + u_q)) (WithLp.toLp 2 (H.mulVec (u_p - u_q))) := by
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial]
    rw [dotProduct_comm (H.mulVec (u_p - u_q)) (u_p + u_q),
      Matrix.mulVec_sub, add_dotProduct, dotProduct_sub, dotProduct_sub,
      symm_dotProduct_mulVec_comm hH u_q u_p]
    ring
  rw [hdiff_id]
  have hadd_norm : ‖WithLp.toLp 2 (u_p + u_q)‖ ≤ 2 * (L_OV * R_X) := by
    have h1 : WithLp.toLp 2 (u_p + u_q) = WithLp.toLp 2 u_p + WithLp.toLp 2 u_q := by ext c; rfl
    rw [h1]
    linarith [norm_add_le (WithLp.toLp 2 u_p) (WithLp.toLp 2 u_q),
      attnOut_norm_le_of_isRowStochastic hstoch W_OV hLOV_nn hOV x hx p,
      attnOut_norm_le_of_isRowStochastic hstoch W_OV hLOV_nn hOV x hx q]
  have hsub_norm :
      ‖WithLp.toLp 2 (H.mulVec (u_p - u_q))‖ ≤
        L_H * (Real.tanh (β * hodgeOscillation Lmat / 4) * L_OV *
          AttentionSoftmaxPolytopeGeometry.vecDiam (fun m : N => WithLp.toLp 2 (x m))) := by
    have h1 : WithLp.toLp 2 (u_p - u_q) = WithLp.toLp 2 u_p - WithLp.toLp 2 u_q := by ext c; rfl
    refine (hH_op (u_p - u_q)).trans ?_
    rw [h1]
    exact mul_le_mul_of_nonneg_left
      (attnOut_diff_norm_le_dobrushin_hodge β hβ Lmat W_OV hLOV_nn hOV x p q) hLH_nn
  have hprod := mul_le_mul hadd_norm hsub_norm (norm_nonneg _) (by positivity)
  linarith [abs_real_inner_le_norm (WithLp.toLp 2 (u_p + u_q))
    (WithLp.toLp 2 (H.mulVec (u_p - u_q)))]

/-- **Hodge-Flat Rank-1 Routing Collapse Corollary:**
Whenever the attention logit matrix is Hodge-flat (`Ω(Lmat) = 0`), the pure cross-token
Attention→Pearce routing readout is strictly constant across all queries `p, q : N`. -/
theorem pureRoutedPearce_constant_of_hodge_flat [Nonempty N]
    (β : ℝ) (hβ : 0 ≤ β) (Lmat : Matrix N N ℝ) (hflat : hodgeOscillation Lmat = 0)
    (W_OV H : Matrix d d ℝ) (x : N → (d → ℝ)) (p q : N) :
    let A := rowSoftmaxTemp β Lmat
    let u_p := attnOut A W_OV x p
    let u_q := attnOut A W_OV x q
    u_p ⬝ᵥ H.mulVec u_p = u_q ⬝ᵥ H.mulVec u_q := by
  intro A u_p u_q
  have hdob0 : dobrushin A = 0 := by
    refine le_antisymm ?_ (dobrushin_nonneg A)
    rw [dobrushin_eq_dobrushinCoeff]
    simpa [hflat] using (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ Lmat).1
  have hrows : ∀ j : N, A p j = A q j :=
    (AttentionSoftmaxPolytopeGeometry.dobrushin_eq_zero_iff A).mp hdob0 p q
  have hu_eq : u_p = u_q := Finset.sum_congr rfl fun j _ => by rw [hrows j]
  rw [hu_eq]

end MobiusSynergyAndDobrushin

end AtlasWhitebox.Attention.AttentionToPearceCircuitRouting
