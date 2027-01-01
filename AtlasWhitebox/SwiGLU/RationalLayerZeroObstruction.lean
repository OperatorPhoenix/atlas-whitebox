import AtlasWhitebox.SwiGLU.LiteralVocabularyObstruction
import AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography
import Mathlib.RingTheory.Localization.Rat

/-! # Integer-weight obstructions at the first MLP of a one-token decoder

At the first block the input to the MLP is a scalar multiple of e+b/√r, with
rational vectors e,b and positive rational r. Two rational equations per token
suffice to make an integer quadratic vanish exactly. Its nonzero coefficients
are confined to monomials xᵢxⱼ with i<k and i≤j<d.
-/

namespace AtlasWhitebox.SwiGLU.RationalLayerZeroObstruction

open Matrix VerificationKernel.Mechanics.Recovered.EditGauge SingleMLPObservation
open scoped BigOperators
noncomputable section

variable {k d m : ℕ}
private abbrev Idx (k d : ℕ) := (i : Fin k) × Fin (d-i.val)
private abbrev Vec (d : ℕ) := Fin d → ℝ
private def col (i : Fin k) (t : Fin (d-i.val)) : Fin d := ⟨i.val + t.val, by omega⟩

private theorem integral_kernel {α β : Type*} [Fintype α] [Fintype β]
    (hshort : Fintype.card β < Fintype.card α) (w : β → α → ℚ) :
    ∃ z : α → ℤ, z ≠ 0 ∧ ∀ b, ∑ i, (z i : ℚ) * w b i = 0 := by
  let P : (α → ℚ) →ₗ[ℚ] (β → ℚ) := LinearMap.pi fun b => ∑ i, w b i • LinearMap.proj (R := ℚ) i
  have hni : ¬Function.Injective P := by
    intro hi
    have hdim := LinearMap.finrank_le_finrank_of_injective hi
    simp only [Module.finrank_fintype_fun_eq_card] at hdim
    omega
  rw [Function.Injective] at hni
  push Not at hni
  obtain ⟨u,v,hp,huv⟩ := hni
  let c := u-v
  have hc : c ≠ 0 := sub_ne_zero.mpr huv
  have hPc : P c = 0 := by simp [c,map_sub,hp]
  obtain ⟨den, hden⟩ := IsLocalization.exist_integer_multiples_of_finite (nonZeroDivisors ℤ) c
  choose z hz using hden
  have hcast (i : α) : (z i : ℚ) = (den.val : ℚ) * c i := by
    simpa [Algebra.smul_def] using hz i
  have hden' : (den.val : ℚ) ≠ 0 := by exact_mod_cast (mem_nonZeroDivisors_iff_ne_zero.mp den.prop)
  refine ⟨z, ?_, ?_⟩
  · intro h0
    apply hc
    funext i
    have h := hcast i
    rw [h0] at h
    exact (mul_eq_zero.mp (by simpa using h.symm)).resolve_left hden'
  · intro b
    have hsum : ∑ i, c i * w b i = 0 := by
      simpa [P, LinearMap.sum_apply, mul_comm] using congrFun hPc b
    simp_rw [hcast, mul_assoc, ← Finset.mul_sum, hsum, mul_zero]

private def expand (z : Idx k d → ℤ) (i : Fin k) : Fin d → ℤ :=
  ∑ t : Fin (d-i.val), Pi.single (col i t) (z ⟨i,t⟩)

private theorem expand_read (z : Idx k d → ℤ) (i : Fin k) (t : Fin (d-i.val)) :
    expand z i (col i t) = z ⟨i,t⟩ := by
  have hi : Function.Injective (col (d := d) i) := fun a b h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))
  simp [expand, Finset.sum_apply, Pi.single_apply, hi.eq_iff]

private theorem expand_lower (z : Idx k d → ℤ) (i : Fin k) (j : Fin d) (hji : j.val < i.val) :
    expand z i j = 0 := by
  simp only [expand, Finset.sum_apply]
  apply Finset.sum_eq_zero
  intro t _
  have hne : j ≠ col i t := fun h => by
    have he := congrArg Fin.val h
    dsimp [col] at he
    omega
  simp [hne]

private theorem expand_form (hkd : k ≤ d) (z : Idx k d → ℤ) (x : Vec d) :
    (∑ i : Fin k, x (Fin.castLE hkd i) * dotProduct (fun j => (expand z i j : ℝ)) x) =
    ∑ p : Idx k d, (z p : ℝ) * (x (Fin.castLE hkd p.1) * x (col p.1 p.2)) := by
  classical
  rw [Fintype.sum_sigma]
  apply Finset.sum_congr rfl
  intro i _
  simp only [expand, dotProduct, Finset.sum_apply, Int.cast_sum, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t _
  simp [Pi.single_apply, apply_ite, ite_mul, mul_left_comm]

/-- The canonical matrix polarization test recovers an upper triangular array:
its symmetric part vanishes only when every array entry vanishes. -/
private theorem triangular_visible (hkd : k ≤ d) (z : Idx k d → ℤ) (hn : z ≠ 0) :
    ∃ y : Vec d, ∑ i : Fin k, y (Fin.castLE hkd i) * dotProduct (fun j => (expand z i j : ℝ)) y ≠ 0 := by
  classical
  by_contra! hall
  let M : Matrix (Fin d) (Fin d) ℝ := ∑ i : Fin k,
    vecMulVec (Pi.single (Fin.castLE hkd i) 1) (fun j => (expand z i j : ℝ))
  have hm (x : Vec d) : dotProduct x (M.mulVec x) = 0 := by
    simpa only [M, sum_mulVec, dotProduct_sum, vecMulVec_mulVec, dotProduct_smul,
      op_smul_eq_smul, smul_eq_mul, dotProduct_single_one, mul_comm] using hall x
  have hM : M + M.transpose = 0 := by
    apply (FiniteVisiblePearceTomography.symmetric_matrix_eq_iff_pair_reads
      (isSymm_add_transpose_self M) Matrix.isSymm_zero).mp
    intro p
    simp only [add_mulVec, dotProduct_add, dotProduct_transpose_mulVec, hm, add_zero,
      zero_mulVec, dotProduct_zero]
  have entry (i : Fin k) (j : Fin d) : M (Fin.castLE hkd i) j = (expand z i j : ℝ) := by
    simp [M, Matrix.sum_apply, vecMulVec_apply, Pi.single_apply, ite_mul]
  apply hn
  funext p
  obtain ⟨i,t⟩ := p
  let j := col i t
  have h := congrArg (fun T : Matrix (Fin d) (Fin d) ℝ => T (Fin.castLE hkd i) j) hM
  simp only [Matrix.add_apply, transpose_apply, Matrix.zero_apply, entry] at h
  by_cases h0 : t.val = 0
  · have he : j = Fin.castLE hkd i := Fin.ext (by simp [j,col,h0])
    have h' : M j (Fin.castLE hkd i) = (expand z i j : ℝ) := he ▸ entry i (Fin.castLE hkd i)
    rw [h', expand_read] at h
    exact_mod_cast (by linarith : (z ⟨i,t⟩ : ℝ) = 0)
  · have ht : i.val < j.val := by dsimp [j,col]; omega
    have hlow : M j (Fin.castLE hkd i) = 0 := by
      simp only [M, Matrix.sum_apply, vecMulVec_apply]
      apply Finset.sum_eq_zero
      intro l _
      by_cases hj : j = Fin.castLE hkd l
      · have hlt : (Fin.castLE hkd i).val < l.val := by simpa [hj] using ht
        simp [expand_lower z l _ hlt]
      · simp [hj]
    rw [hlow, add_zero, expand_read] at h
    exact_mod_cast h

private def momentRows (hkd : k ≤ d) (e b : Fin m → Fin d → ℚ) (r : Fin m → ℚ)
    (l : Fin m × Bool) (p : Idx k d) : ℚ :=
  let i := Fin.castLE hkd p.1
  let j := col p.1 p.2
  if l.2 then e l.1 i * b l.1 j + b l.1 i * e l.1 j
  else r l.1 * (e l.1 i * e l.1 j) + b l.1 i * b l.1 j

/-- Two rational equations per literal input annihilate a nonzero integer quadratic
at the actual real radical vector, including any subsequent RMS scaling. -/
theorem integer_quadratic_null_on_radical_inputs (hkd : k ≤ d)
    (hm : 2*m < ∑ i : Fin k, (d-i.val)) (e b : Fin m → Fin d → ℚ) (r : Fin m → ℚ)
    (hr : ∀ l, 0 < r l) (s : Fin m → ℝ) :
    ∃ a : Fin k → Fin d → ℤ,
      (∀ l, let x : Fin d → ℝ := fun j => s l * ((e l j : ℝ) + (b l j : ℝ) / Real.sqrt (r l : ℝ))
        ∑ i : Fin k, x (Fin.castLE hkd i) * dotProduct (fun j => (a i j : ℝ)) x = 0) ∧
      ∃ y : Fin d → ℝ, ∑ i : Fin k, y (Fin.castLE hkd i) * dotProduct (fun j => (a i j : ℝ)) y ≠ 0 := by
  have hdim : Fintype.card (Fin m × Bool) < Fintype.card (Idx k d) := by
    simpa [Idx, Nat.mul_comm] using hm
  obtain ⟨z, hn, hz⟩ := integral_kernel hdim (momentRows hkd e b r)
  refine ⟨expand z, fun l => ?_, triangular_visible hkd z hn⟩
  intro x
  rw [expand_form]
  let i (p : Idx k d) := Fin.castLE hkd p.1
  let j (p : Idx k d) := col p.1 p.2
  let q := Real.sqrt (r l : ℝ)
  have hpos : 0 < (r l : ℝ) := by exact_mod_cast hr l
  have hq : 0 < q := Real.sqrt_pos.mpr hpos
  have hq2 : q^2 = (r l : ℝ) := Real.sq_sqrt hpos.le
  let diag (p : Idx k d) : ℝ := (r l : ℝ) * ((e l (i p):ℝ) * e l (j p)) + (b l (i p):ℝ) * b l (j p)
  let cross (p : Idx k d) : ℝ := (e l (i p):ℝ)*b l (j p) + (b l (i p):ℝ)*e l (j p)
  have hdiag : ∑ p, (z p : ℝ)*diag p = 0 := by
    dsimp [diag,i,j]
    exact_mod_cast (show ∑ p, (z p : ℚ)*momentRows hkd e b r (l,false) p = 0 from hz _)
  have hcross : ∑ p, (z p : ℝ)*cross p = 0 := by
    dsimp [cross,i,j]
    exact_mod_cast (show ∑ p, (z p : ℚ)*momentRows hkd e b r (l,true) p = 0 from hz _)
  have lift (u : Fin d) : q*x u = s l * (q*(e l u : ℝ) + (b l u : ℝ)) := by
    change q*(s l*((e l u:ℝ) + (b l u:ℝ)/q)) = _
    field_simp
  have hterm (p : Idx k d) : (r l : ℝ) * ((z p:ℝ) * (x (i p) * x (j p))) =
      (s l)^2 * ((z p:ℝ)*diag p + q*((z p:ℝ)*cross p)) := by
    calc
      _ = (z p:ℝ) * ((q*x (i p))*(q*x (j p))) := by rw [← hq2]; ring
      _ = _ := by rw [lift,lift]; dsimp [diag,cross]; rw [←hq2]; ring
  suffices hzero : (r l:ℝ) * (∑ p, (z p:ℝ)*(x (i p)*x (j p))) = 0 from
    (mul_eq_zero.mp hzero).resolve_left hpos.ne'
  simp_rw [Finset.mul_sum, hterm, ← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum,
    hdiag, hcross, mul_zero, add_zero]
  exact mul_zero _

private theorem silu_opposite (x : ℝ) : silu x - silu (-x) = x := by
  simp only [silu,neg_neg,Real.exp_neg]
  have h := Real.exp_pos x
  field_simp
  ring

/-- Expand integer coefficients into signed copies of unit-coordinate pairs.
This is a finite network using only entries −1, 0, 1; N counts pairs, not neurons. -/
theorem signed_unit_silu_realizes_integer_quadratic (hkd : k ≤ d) (a : Fin k → Fin d → ℤ) :
    ∃ (N : ℕ) (gate up : Fin N → Fin d) (positive : Fin N → Bool), ∀ x : Fin d → ℝ,
      (∑ i : Fin k, x (Fin.castLE hkd i) * dotProduct (fun j => (a i j : ℝ)) x) =
      ∑ u : Fin N, (if positive u then (1:ℝ) else -1) * x (up u) *
        (silu (x (gate u)) - silu (-(x (gate u)))) := by
  let T := (p : Fin k × Fin d) × Fin (a p.1 p.2).natAbs
  let e := Fintype.equivFin T
  refine ⟨Fintype.card T, fun u => Fin.castLE hkd (e.symm u).1.1,
    fun u => (e.symm u).1.2, fun u => decide (0 ≤ a (e.symm u).1.1 (e.symm u).1.2), ?_⟩
  intro x
  rw [← e.sum_comp]
  simp only [T, Equiv.symm_apply_apply, silu_opposite, decide_eq_true_eq, Fintype.sum_sigma,
    Fintype.sum_prod_type,
    dotProduct, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  change _ = ∑ _ : Fin (a i j).natAbs, (if 0 ≤ a i j then (1:ℝ) else -1) * x j * x (Fin.castLE hkd i)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hv : ((a i j).natAbs : ℝ) = |(a i j : ℝ)| := by
    rw [← Int.cast_natCast, Int.natCast_natAbs, Int.cast_abs]
  rw [hv]
  by_cases h : 0 ≤ a i j
  · rw [if_pos h, abs_of_nonneg (by exact_mod_cast h)]
    ring
  · rw [if_neg h, abs_of_neg (by exact_mod_cast lt_of_not_ge h)]
    ring

section Native
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AtlasWhitebox.DecisionContracts.ReadoutConvexity

abbrev State (d : ℕ) := EuclideanSpace ℝ (Fin d)

/-- The one-token attention residual followed by the MLP's actual normalization
and gain. The attention value/output composite includes grouped-query replication. -/
def firstFeature (A Γa Γm : State d →L[ℝ] State d) (D eps : ℝ) (x : State d) : State d :=
  Γm (normVec D eps (x + A (Γa (normVec D eps x))))

def embedding (w : Fin d → ℚ) : State d := WithLp.toLp 2 (fun j => (w j : ℝ))

/-- Stored rational embeddings, gains, and the one-token attention value/output
matrix produce precisely the single-radical coordinates needed by the theorem.
The norm here is the Euclidean norm used by RMS normalization. -/
theorem first_feature_radical_form (w : Fin m → Fin d → ℚ) (D eps : ℚ) (hD : 0 < D) (he : 0 < eps)
    (A Γa Γm : State d →L[ℝ] State d) (W : Matrix (Fin d) (Fin d) ℚ) (ga gm : Fin d → ℚ)
    (hA : ∀ y j, A y j = ∑ t, (W j t : ℝ) * y t)
    (hGa : ∀ y j, Γa y j = (ga j : ℝ) * y j) (hGm : ∀ y j, Γm y j = (gm j : ℝ) * y j) :
    ∃ (e b : Fin m → Fin d → ℚ) (r : Fin m → ℚ) (s : Fin m → ℝ),
      (∀ l, 0 < r l) ∧ ∀ l j, firstFeature A Γa Γm D eps (embedding (w l)) j =
        s l * ((e l j : ℝ) + (b l j : ℝ)/Real.sqrt (r l : ℝ)) := by
  let e (l : Fin m) (j : Fin d) := gm j * w l j
  let b (l : Fin m) (j : Fin d) := gm j * ∑ t, W j t * (ga t * w l t)
  let r (l : Fin m) := eps + (∑ j, (w l j)^2) / D
  let z (l : Fin m) := embedding (w l) + A (Γa (normVec D eps (embedding (w l))))
  let s (l : Fin m) := (normScale D eps (z l))⁻¹
  refine ⟨e,b,r,s,fun l => ?_,fun l j => ?_⟩
  · dsimp [r]
    positivity
  · have hr : normScale (D:ℝ) eps (embedding (w l)) = Real.sqrt (r l : ℝ) := by
      simp [normScale, EuclideanSpace.real_norm_sq_eq, r, embedding]
    have hz : Γm (z l) = Γm (embedding (w l)) +
        (Real.sqrt (r l : ℝ))⁻¹ • Γm (A (Γa (embedding (w l)))) := by
      simp [z, normVec, hr]
    change (Γm (normVec D eps (z l))) j = _
    simp only [normVec, map_smul, hz, PiLp.smul_apply, PiLp.add_apply, smul_eq_mul]
    simp only [hGm, hGa, hA, e, b, embedding, Rat.cast_mul, Rat.cast_sum,
      s, div_eq_inv_mul]

private def coordinate (j : Fin d) : State d →L[ℝ] ℝ :=
  (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin d => ℝ) j).comp
    (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin d => ℝ)).toContinuousLinearMap

def integerGate (hkd : k ≤ d) : Fin k ⊕ Fin k → State d →L[ℝ] ℝ :=
  Sum.elim (fun i => coordinate (Fin.castLE hkd i)) (fun i => -coordinate (Fin.castLE hkd i))

def integerUp (a : Fin k → Fin d → ℤ) : Fin k ⊕ Fin k → State d →L[ℝ] ℝ :=
  let row := fun i : Fin k => ∑ j, (a i j : ℝ) • coordinate j
  Sum.elim row row

def integerDown (o : Fin d) : Fin k ⊕ Fin k → State d :=
  Sum.elim (fun _ => EuclideanSpace.single o 1) (fun _ => -EuclideanSpace.single o 1)

/-- The two opposite gates and down columns are signed unit vectors. The learned
up row in each pair has exactly the supplied integer coefficients. -/
def pairedIntegerWrite (hkd : k ≤ d) (a : Fin k → Fin d → ℤ) (o : Fin d) : State d → State d :=
  write (integerGate hkd) (integerUp a) (integerDown o)

theorem pairedIntegerWrite_eq (hkd : k ≤ d) (a : Fin k → Fin d → ℤ) (o : Fin d) (x : State d) :
    pairedIntegerWrite hkd a o x =
      (∑ i : Fin k, x (Fin.castLE hkd i) * dotProduct (fun j => (a i j : ℝ)) x) • EuclideanSpace.single o 1 := by
  simp only [pairedIntegerWrite, integerGate, integerUp, integerDown, write,
    Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
    smul_neg, ← Finset.sum_add_distrib, Finset.sum_smul, ← sub_eq_add_neg, ← sub_smul]
  apply Finset.sum_congr rfl
  intro i _
  have hlin : (∑ j, (a i j:ℝ) • coordinate j) x = dotProduct (fun j => (a i j:ℝ)) x := by
    simp [coordinate, dotProduct]
  change (((∑ j, (a i j:ℝ) • coordinate j) x * silu (x (Fin.castLE hkd i)) -
    (∑ j, (a i j:ℝ) • coordinate j) x * silu (-(x (Fin.castLE hkd i))))) • _ = _
  rw [hlin, ←mul_sub, silu_opposite, mul_comm]

/-- An actual raw SiLU roster, using signed coordinate gates, coordinate up rows
and signed unit output columns. All stored parameter entries belong to {−1,0,1}. -/
def ternaryWrite {N : ℕ} (gate up : Fin N → Fin d) (positive : Fin N → Bool) (o : Fin d) :
    State d → State d :=
  let g := fun i : Fin N => coordinate (gate i)
  let u := fun i : Fin N => coordinate (up i)
  let v := fun i : Fin N => (if positive i then (1:ℝ) else -1) • EuclideanSpace.single o 1
  write (Sum.elim g (fun i => -g i)) (Sum.elim u u) (Sum.elim v (fun i => -v i))

/-- Expanding the integer up rows gives an equivalent finite ternary raw network
on all real inputs. The pair count depends on the integer coefficient heights. -/
theorem pairedIntegerWrite_eq_ternary (hkd : k ≤ d) (a : Fin k → Fin d → ℤ) (o : Fin d) :
    ∃ (N : ℕ) (gate up : Fin N → Fin d) (positive : Fin N → Bool),
      pairedIntegerWrite hkd a o = ternaryWrite gate up positive o := by
  obtain ⟨N,g,u,sign,h⟩ := signed_unit_silu_realizes_integer_quadratic hkd a
  refine ⟨N,g,u,sign,funext fun x => ?_⟩
  rw [pairedIntegerWrite_eq, h]
  simp only [ternaryWrite, write, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
    smul_neg, ← Finset.sum_add_distrib, Finset.sum_smul, ← sub_eq_add_neg, ← sub_smul]
  apply Finset.sum_congr rfl
  intro i _
  change _ = (x (u i) * silu (x (g i)) - x (u i) * silu (-(x (g i)))) •
    ((if sign i then (1:ℝ) else -1) • EuclideanSpace.single o 1)
  rw [smul_smul, ←mul_sub]
  congr 1
  ring

set_option maxRecDepth 16000 in
theorem integer_roster_counts : (∑ i : Fin 208, (576-i.val)) = 98280 ∧
    (∑ i : Fin 209, (576-i.val)) = 98648 ∧ Fintype.card (Fin 209 ⊕ Fin 209) = 418 := by
  exact ⟨by decide, by decide, by simp⟩

/-- Actual layer-zero dimensions: a nonzero 418-neuron integer write can be
appended to any fixed reference MLP and is zero on all 49,152 literal MLP inputs. -/
theorem integer_418_invisible_at_first_mlp
    (w : Fin 49152 → Fin 576 → ℚ) (D eps : ℚ) (hD : 0 < D) (he : 0 < eps)
    (A Γa Γm : State 576 →L[ℝ] State 576) (W : Matrix (Fin 576) (Fin 576) ℚ) (ga gm : Fin 576 → ℚ)
    (hA : ∀ y j, A y j = ∑ t, (W j t : ℝ) * y t)
    (hGa : ∀ y j, Γa y j = (ga j : ℝ) * y j) (hGm : ∀ y j, Γm y j = (gm j : ℝ) * y j)
    (o : Fin 576) : ∃ a : Fin 209 → Fin 576 → ℤ,
      (∀ l, pairedIntegerWrite (by decide) a o (firstFeature A Γa Γm D eps (embedding (w l))) = 0) ∧
      ∃ y, pairedIntegerWrite (by decide) a o y ≠ 0 := by
  obtain ⟨e,b,r,s,hr,hx⟩ := first_feature_radical_form w D eps hD he A Γa Γm W ga gm hA hGa hGm
  obtain ⟨a,ha,y,hy⟩ := integer_quadratic_null_on_radical_inputs (by decide : 209 ≤ 576)
    (by rw [integer_roster_counts.2.1]; decide : 2*49152 < ∑ i : Fin 209, (576-i.val)) e b r hr s
  refine ⟨a, fun l => ?_, WithLp.toLp 2 y, ?_⟩
  · rw [pairedIntegerWrite_eq]
    have h := ha l
    change (∑ i : Fin 209, firstFeature A Γa Γm D eps (embedding (w l)) (Fin.castLE _ i) *
      dotProduct (fun j => (a i j:ℝ)) (fun j => firstFeature A Γa Γm D eps (embedding (w l)) j)) • _ = 0
    simp only [hx, h, zero_smul]
  · rw [pairedIntegerWrite_eq]
    exact smul_ne_zero hy (by simp)

open VocabularyMixtureIdentification LiteralVocabularyObstruction

/-- Appending the 418 integer-valued rows to the first MLP preserves the terminal
residual on all literal tokens and changes selected next-token odds on a tied
embedding mixture. The same added write has a finite ternary realization. -/
theorem integer_418_first_layer_end_to_end {L : Type*}
    (n : L → ℕ) (A Γa Γm : L → State 576 →L[ℝ] State 576)
    (g a : (l : L) → Fin (n l) → State 576 →L[ℝ] ℝ) (d₀ : (l : L) → Fin (n l) → State 576)
    (D eps : ℚ) (hD : 0 < D) (he : 0 < eps)
    (hJ : ∀ i, Function.Bijective (ContinuousLinearMap.id ℝ (State 576) + (Real.sqrt eps)⁻¹ • (A i).comp (Γa i)))
    (l : L) (post : List L) (hsurj : Function.Surjective (Γm l))
    (W : Matrix (Fin 576) (Fin 576) ℚ) (ga gm : Fin 576 → ℚ)
    (hA : ∀ y j, A l y j = ∑ t, (W j t : ℝ) * y t)
    (hGa : ∀ y j, Γa l y j = (ga j : ℝ) * y j) (hGm : ∀ y j, Γm l y j = (gm j : ℝ) * y j)
    (w : Fin 49152 → Fin 576 → ℚ) (U : Fin 49152 → State 576 →ₗ[ℝ] ℝ)
    (htie : ∀ i x, U i x = inner ℝ (embedding (w i)) x) (ref : Fin 49152) (roster : Finset (Fin 49152))
    (hU : ∀ x y : State 576, (∀ i ∈ roster, U i x - U ref x = U i y - U ref y) → x = y)
    (G : State 576 ≃ₗ[ℝ] State 576) (Df ef : ℝ) (hDf : 0 < Df) (hef : 0 < ef) (o : Fin 576) :
    let P := beforeMLP n A Γa Γm g a d₀ D eps [] l
    let S := frozenSlice n A Γa Γm g a d₀ D eps post
    let R := terminalOdds U ref roster G Df ef
    ∃ rows : Fin 209 → Fin 576 → ℤ,
      let gg := Sum.elim (g l) (integerGate (by decide : 209 ≤ 576))
      let aa := Sum.elim (a l) (integerUp rows)
      let dd := Sum.elim (d₀ l) (integerDown (k := 209) o)
      (∀ i, observation P S id (Γm l) D eps (g l) (a l) (d₀ l) (embedding (w i)) =
        observation P S id (Γm l) D eps gg aa dd (embedding (w i))) ∧
      (∃ z ∈ convexHull ℝ (selectedEmbeddings (fun i => embedding (w i)) ref roster),
        observation P S R (Γm l) D eps (g l) (a l) (d₀ l) z ≠ observation P S R (Γm l) D eps gg aa dd z) ∧
      ∃ (N : ℕ) (gate up : Fin N → Fin 576) (positive : Fin N → Bool),
        pairedIntegerWrite (by decide) rows o = ternaryWrite gate up positive o := by
  classical
  intro P S R
  obtain ⟨rows,hrows,y,hy⟩ := integer_418_invisible_at_first_mlp w D eps hD he
    (A l) (Γa l) (Γm l) W ga gm hA hGa hGm o
  refine ⟨rows, ?_⟩
  intro gg aa dd
  refine ⟨fun i => ?_, ?_, pairedIntegerWrite_eq_ternary _ rows o⟩
  · have hi := hrows i
    change write (integerGate _) (integerUp rows) (integerDown o)
      (Γm l (normVec D eps (P (embedding (w i))))) = 0 at hi
    simp only [observation, gg, aa, dd, write_append, hi, add_zero]
  · by_contra! hall
    have h := (tied_mixture_odds_iff_native_write n A Γa Γm g a d₀ D eps
      (by exact_mod_cast hD) (by exact_mod_cast he) hJ [] post l gg aa dd
      (fun i => embedding (w i)) U htie ref roster hU G Df ef hDf hef).mp (fun z hz => hall z hz)
    obtain ⟨z,hz⟩ := hsurj y
    have hwrite := h z
    have hsum : write gg aa dd y = write (g l) (a l) (d₀ l) y + pairedIntegerWrite _ rows o y :=
      write_append (g l) (a l) (d₀ l) (integerGate (by decide : 209 ≤ 576)) (integerUp rows)
        (integerDown (k := 209) o) y
    rw [hz, hsum] at hwrite
    exact hy (add_eq_left.mp hwrite.symm)

end Native
end
end AtlasWhitebox.SwiGLU.RationalLayerZeroObstruction
