import AtlasWhitebox.DecisionContracts.RadialLinearRealization
import AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Algebra.Polynomial.RuleOfSigns
import Mathlib.Data.Sym.Sym2.Order

/-!
# Finite directional measurements of a normalized linear map

Two responses on a visible ray recover both its signed numerator vector and its quadratic
value. A hidden ray still identifies a zero of the numerator. Thus the remaining question
for the quadratic form is whether probes outside a hyperplane determine the form.
-/

namespace AtlasWhitebox.DecisionContracts.RadialProbeDesign

noncomputable section

section Recovery
variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The unit-constant representative of a radial realization. -/
def read (A : E →ₗ[ℝ] F) (Q : QuadraticForm ℝ E) (x : E) : F :=
  (Real.sqrt (1 + Q x))⁻¹ • A x

theorem read_eq_eval (f : RadialLinearRealization.RadialForm E F) (hc : f.constant = 1)
    (x : E) : read f.linear f.quadratic x = f.eval x := by
  simp only [read, RadialLinearRealization.RadialForm.eval, hc]

theorem read_eq_zero_iff (A : E →ₗ[ℝ] F) (Q : QuadraticForm ℝ E) (hQ : ∀ x, 0 ≤ Q x) (x : E) :
    read A Q x = 0 ↔ A x = 0 := by
  have hp : 0 < 1 + Q x := by linarith [hQ x]
  simp [read, (Real.sqrt_pos.mpr hp).ne']

private theorem read_norm_sq (A : E →ₗ[ℝ] F) (Q : QuadraticForm ℝ E) (hQ : ∀ x, 0 ≤ Q x)
    (x : E) : ‖read A Q x‖ ^ 2 = ‖A x‖ ^ 2 / (1 + Q x) := by
  have hp : 0 < 1 + Q x := by linarith [hQ x]
  simp only [read, norm_smul, Real.norm_eq_abs, abs_inv, abs_of_nonneg (Real.sqrt_nonneg _),
    mul_pow, inv_pow, Real.sq_sqrt hp.le, div_eq_inv_mul]

/-- Algebraic inversion from two radii. The strict inequality is the nonzero denominator
certificate for both fields of the recovered pair. -/
theorem two_radius_reconstruction (A : E →ₗ[ℝ] F) (Q : QuadraticForm ℝ E)
    (hQ : ∀ x, 0 ≤ Q x) (v : E) (hv : A v ≠ 0) :
    let u := ‖read A Q v‖ ^ 2
    let w := ‖read A Q ((2 : ℝ) • v)‖ ^ 2
    u < w ∧ Q v = (4*u - w)/(4*(w-u)) ∧ A v = Real.sqrt (3*w/(4*(w-u))) • read A Q v := by
  intro u w
  let q := Q v
  let s := ‖A v‖ ^ 2
  have hs : 0 < s := pow_pos (norm_pos_iff.mpr hv) _
  have hq : 0 ≤ q := hQ v
  have h₁ : 0 < 1 + q := by linarith
  have h₂ : 0 < 1 + 4*q := by linarith
  have hu : u = s / (1 + q) := read_norm_sq A Q hQ v
  have hw : w = 4*s/(1 + 4*q) := by
    dsimp [w, s, q]
    rw [read_norm_sq A Q hQ, map_smul, Q.map_smul, norm_smul, Real.norm_eq_abs, smul_eq_mul]
    norm_num
    ring
  have hd : w - u = 3*s / ((1+4*q)*(1+q)) := by
    rw [hu, hw]
    field_simp
    ring
  have hwpos : 0 < w-u := hd ▸ div_pos (by positivity) (mul_pos h₂ h₁)
  have hdpos : 0 < 4*(w-u) := by positivity
  have key : 3*w / (4*(w-u)) = 1+q := by
    apply (div_eq_iff hdpos.ne').mpr
    rw [hd, hw]
    field_simp
  refine ⟨sub_pos.mp hwpos, (eq_div_iff hdpos.ne').mpr ?_, ?_⟩
  · change q * _ = _
    rw [hd, hu, hw]
    field_simp
    ring
  · rw [key, read, smul_smul]
    simp [q, (Real.sqrt_pos.mpr h₁).ne']

private theorem pair_identifies (A B : E →ₗ[ℝ] F) (Q R : QuadraticForm ℝ E)
    (hQ : ∀ x, 0 ≤ Q x) (hR : ∀ x, 0 ≤ R x) (v : E)
    (h₁ : read A Q v = read B R v)
    (h₂ : read A Q ((2 : ℝ) • v) = read B R ((2 : ℝ) • v)) :
    A v = B v ∧ (A v ≠ 0 → Q v = R v) := by
  have hz := (read_eq_zero_iff A Q hQ v).symm.trans
    (h₁ ▸ read_eq_zero_iff B R hR v)
  by_cases hv : A v = 0
  · exact ⟨hv.trans (hz.mp hv).symm, fun h => (h hv).elim⟩
  · have ha := two_radius_reconstruction A Q hQ v hv
    have hb := two_radius_reconstruction B R hR v (mt hz.mpr hv)
    dsimp only at ha hb
    rw [h₁, h₂] at ha
    exact ⟨ha.2.2.trans hb.2.2.symm, fun _ => ha.2.1.trans hb.2.1.symm⟩

/-- Two radii on each probe recover a nonzero numerator and its quadratic cost when
the visible observations after every linear hyperplane erasure are sufficient. -/
theorem hyperplane_erasure_recovery {m : ℕ} (v : Fin m → E)
    (hspan : Submodule.span ℝ (Set.range v) = ⊤)
    (hdesign : ∀ (l : E →ₗ[ℝ] ℝ), l ≠ 0 → ∀ Q R : QuadraticForm ℝ E,
      (∀ i, l (v i) ≠ 0 → Q (v i) = R (v i)) → Q = R)
    (A B : E →ₗ[ℝ] F) (Q R : QuadraticForm ℝ E) (hA : A ≠ 0)
    (hQ : ∀ x, 0 ≤ Q x) (hR : ∀ x, 0 ≤ R x)
    (h : ∀ i (t : ℝ), (t = 1 ∨ t = 2) → read A Q (t • v i) = read B R (t • v i)) :
    A = B ∧ Q = R := by
  have observe (i : Fin m) := pair_identifies A B Q R hQ hR (v i)
    (by simpa using h i 1 (Or.inl rfl)) (h i 2 (Or.inr rfl))
  refine ⟨LinearMap.ext_on_range hspan (fun i => (observe i).1), ?_⟩
  obtain ⟨y, hy⟩ : ∃ y, A y ≠ 0 := by
    by_contra! hall
    exact hA (LinearMap.ext hall)
  obtain ⟨l, hl⟩ := Module.Projective.exists_dual_ne_zero ℝ hy
  have hn : l.comp A ≠ 0 := fun hzero => hl (congrArg (fun f : E →ₗ[ℝ] ℝ => f y) hzero)
  apply hdesign (l.comp A) hn
  intro i hi
  apply (observe i).2
  intro hzero
  exact hi (by simp [hzero])

end Recovery

section FiniteCoordinates

open Matrix
open scoped BigOperators
open AtlasWhitebox.SwiGLU.FiniteVisiblePearceTomography

variable {d m : ℕ}
private abbrev Vec (d : ℕ) := Fin d → ℝ
private abbrev Mat (d : ℕ) := Matrix (Fin d) (Fin d) ℝ

private theorem gram_nonnegative (M : Mat d) (x : Vec d) :
    0 ≤ dotProduct x ((M.transpose * M).mulVec x) := by
  rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- A nonzero signed ambiguity is the difference, up to a fixed factor, of two
positive semidefinite quadratic costs. This keeps both candidate radial functions physical. -/
private theorem psd_ambiguity {J : Mat d} (hs : J.IsSymm) (hj : J ≠ 0) :
    ∃ H K : Mat d, H.IsSymm ∧ K.IsSymm ∧ H ≠ K ∧
      (∀ x, 0 ≤ dotProduct x (H.mulVec x)) ∧ (∀ x, 0 ≤ dotProduct x (K.mulVec x)) ∧
      ∀ x, dotProduct x (J.mulVec x) = 0 → dotProduct x (H.mulVec x) = dotProduct x (K.mulVec x) := by
  let H := (1 + J).transpose * (1 + J)
  let K := (1 - J).transpose * (1 - J)
  have hd : H - K = J + J + J + J := by
    dsimp [H, K]
    rw [transpose_add, transpose_sub, transpose_one, hs.eq]
    noncomm_ring
  refine ⟨H, K, isSymm_transpose_mul_self _, isSymm_transpose_mul_self _, ?_,
    gram_nonnegative _, gram_nonnegative _, ?_⟩
  · intro he
    rw [he, sub_self] at hd
    apply hj
    ext i j
    have hentry := congrArg (fun M : Mat d => M i j) hd
    simp only [Matrix.zero_apply, Matrix.add_apply] at hentry ⊢
    linarith
  · intro x hx
    have hval := congrArg (fun M : Mat d => dotProduct x (M.mulVec x)) hd
    simpa only [sub_mulVec, dotProduct_sub, add_mulVec, dotProduct_add, hx, add_zero,
      sub_eq_zero] using hval

private theorem linear_vanishing (v : Fin m → Vec d) (S : Finset (Fin m)) (hc : S.card < d) :
    ∃ a : Vec d, a ≠ 0 ∧ ∀ i ∈ S, dotProduct a (v i) = 0 := by
  let P : Vec d →ₗ[ℝ] (S → ℝ) := LinearMap.pi fun i => dotProductEquiv ℝ (Fin d) (v i)
  have hn : ¬Function.Injective P := by
    intro hi
    have hdim := LinearMap.finrank_le_finrank_of_injective hi
    simp only [Module.finrank_fintype_fun_eq_card, Fintype.card_fin, Fintype.card_coe] at hdim
    omega
  rw [Function.Injective] at hn
  push Not at hn
  obtain ⟨a, b, heq, hne⟩ := hn
  refine ⟨a-b, sub_ne_zero.mpr hne, ?_⟩
  intro i hi
  rw [dotProduct_comm, dotProduct_sub]
  exact sub_eq_zero.mpr (congrFun heq ⟨i, hi⟩)

/-- A split of the roster is paid either by separation of linear numerators on its first
part or by separation of symmetric quadratic costs on the remainder. -/
def MixedComplement (v : Fin m → Vec d) : Prop :=
  ∀ S : Finset (Fin m),
    (∀ w : Vec d, (∀ i ∈ S, dotProduct (v i) w = 0) → w = 0) ∨
    (∀ J : Mat d, J.IsSymm → (∀ i ∈ Sᶜ, dotProduct (v i) (J.mulVec (v i)) = 0) → J = 0)

def Identifies (v : Fin m → Vec d) : Prop :=
  ∀ (a b : Vec d) (H K : Mat d), a ≠ 0 → H.IsSymm → K.IsSymm →
    (∀ x, 0 ≤ dotProduct x (H.mulVec x)) → (∀ x, 0 ≤ dotProduct x (K.mulVec x)) →
    (∀ (i : Fin m) (t : ℝ), (t = 1 ∨ t = 2) → let x := t • v i
      dotProduct a x / Real.sqrt (1 + dotProduct x (H.mulVec x)) =
      dotProduct b x / Real.sqrt (1 + dotProduct x (K.mulVec x))) → a = b ∧ H = K

private theorem matrix_quadratic_apply (H : Mat d) (x : Vec d) :
    H.toQuadraticForm' x = dotProduct x (H.mulVec x) := by
  simp [Matrix.toQuadraticForm', Matrix.toLinearMap₂'_apply']

private theorem scalar_probe (a : Vec d) (H : Mat d) (x : Vec d) :
    read (dotProductEquiv ℝ (Fin d) a) H.toQuadraticForm' x =
      dotProduct a x / Real.sqrt (1 + dotProduct x (H.mulVec x)) := by
  rw [read, matrix_quadratic_apply, div_eq_inv_mul]
  rfl

private theorem equal_on_split (v : Fin m → Vec d) (S : Finset (Fin m)) (a : Vec d) (H K : Mat d)
    (hzero : ∀ i ∈ S, dotProduct a (v i) = 0)
    (hsame : ∀ i ∈ Sᶜ, dotProduct (v i) (H.mulVec (v i)) = dotProduct (v i) (K.mulVec (v i))) :
    ∀ (i : Fin m) (t : ℝ), let x := t • v i
      dotProduct a x / Real.sqrt (1 + dotProduct x (H.mulVec x)) =
      dotProduct a x / Real.sqrt (1 + dotProduct x (K.mulVec x)) := by
  intro i t x
  by_cases hi : i ∈ S
  · simp [x, dotProduct_smul, hzero i hi]
  · simp only [x, mulVec_smul, smul_dotProduct, dotProduct_smul,
      hsame i (Finset.mem_compl.mpr hi)]

/-- Exact fixed-roster criterion, including nonnegative costs and rank-one scalar outputs. -/
theorem mixed_complement_iff_identifies (hd : 0 < d) (v : Fin m → Vec d) :
    MixedComplement v ↔ Identifies v := by
  classical
  constructor
  · intro design a b H K ha hH hK hpH hpK hobs
    have ray (i : Fin m) :
        dotProduct a (v i) = dotProduct b (v i) ∧
        (dotProduct a (v i) ≠ 0 → dotProduct (v i) (H.mulVec (v i)) =
          dotProduct (v i) (K.mulVec (v i))) := by
      have hh (t : ℝ) (ht : t = 1 ∨ t = 2) :
          read (dotProductEquiv ℝ (Fin d) a) H.toQuadraticForm' (t • v i) =
          read (dotProductEquiv ℝ (Fin d) b) K.toQuadraticForm' (t • v i) := by
        simpa only [scalar_probe] using hobs i t ht
      have h := pair_identifies (dotProductEquiv ℝ (Fin d) a) (dotProductEquiv ℝ (Fin d) b)
        H.toQuadraticForm' K.toQuadraticForm' (by simpa only [matrix_quadratic_apply] using hpH)
        (by simpa only [matrix_quadratic_apply] using hpK) (v i)
        (by simpa using hh 1 (Or.inl rfl)) (hh 2 (Or.inr rfl))
      have dot (w : Vec d) : dotProductEquiv ℝ (Fin d) w (v i) = dotProduct w (v i) := rfl
      simpa only [matrix_quadratic_apply, dot] using h
    have hab : a = b := by
      rcases design Finset.univ with hlin | hquad
      · apply sub_eq_zero.mp
        apply hlin (a-b)
        intro i _
        rw [dotProduct_comm, sub_dotProduct, (ray i).1, sub_self]
      · have h1 := hquad 1 Matrix.isSymm_one (by simp)
        let j : Fin d := ⟨0, hd⟩
        have he := congrArg (fun M : Mat d => M j j) h1
        simp at he
    refine ⟨hab, sub_eq_zero.mp ?_⟩
    let S := Finset.univ.filter fun i => dotProduct a (v i) = 0
    rcases design S with hlin | hquad
    · exact (ha (hlin a (fun i hi => (dotProduct_comm ..).trans (Finset.mem_filter.mp hi).2))).elim
    · apply hquad (H-K) (hH.sub hK)
      intro i hi
      have hv : dotProduct a (v i) ≠ 0 := fun he => Finset.mem_compl.mp hi
        (Finset.mem_filter.mpr ⟨Finset.mem_univ _, he⟩)
      rw [sub_mulVec, dotProduct_sub, (ray i).2 hv, sub_self]
  · intro recover S
    by_contra hbad
    push Not at hbad
    obtain ⟨⟨a, hzero, ha⟩, J, hJ, hjv, hnJ⟩ := hbad
    obtain ⟨H, K, hsH, hsK, hne, hpH, hpK, hagree⟩ := psd_ambiguity hJ hnJ
    have hall := equal_on_split v S a H K (fun i hi => (dotProduct_comm ..).trans (hzero i hi))
      (fun i hi => hagree _ (hjv i hi))
    exact hne (recover a a H K ha hsH hsK hpH hpK (fun i t _ => hall i t)).2

/-- A roster smaller than d+choose(d+1,2)−1 cannot identify a unit-offset PSD radial
realization. The same nonzero scalar numerator in both models hides the ambiguity at
every radius on every chosen line. -/
theorem undersized_fixed_lines_psd_ambiguity (hd : 0 < d)
    (hm : m < (d+1).choose 2 + d - 1) (v : Fin m → Vec d) :
    ∃ (a : Vec d) (H K : Mat d), a ≠ 0 ∧ H.IsSymm ∧ K.IsSymm ∧ H ≠ K ∧
      (∀ x, 0 ≤ dotProduct x (H.mulVec x)) ∧ (∀ x, 0 ≤ dotProduct x (K.mulVec x)) ∧
      ∀ (i : Fin m) (t : ℝ), let x := t • v i
        dotProduct a x / Real.sqrt (1 + dotProduct x (H.mulVec x)) =
        dotProduct a x / Real.sqrt (1 + dotProduct x (K.mulVec x)) := by
  classical
  obtain ⟨S, _, hS⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (Fin m)))
    (show min m (d-1) ≤ Finset.univ.card from by simp)
  obtain ⟨a, ha, hzero⟩ := linear_vanishing v S (by omega)
  have hshort : Fintype.card (↥(Sᶜ) : Type) < (d+1).choose 2 := by
    rw [Fintype.card_coe, Finset.card_compl, Fintype.card_fin]
    have hpos : 0 < (d+1).choose 2 := Nat.choose_pos (by omega)
    omega
  let e := Fintype.equivFin (↥(Sᶜ) : Type)
  obtain ⟨J, hJ, hnJ, hvanish⟩ := exists_invisible_symmetric_matrix hshort (fun j => v (e.symm j))
  obtain ⟨H, K, hsH, hsK, hne, hpH, hpK, hagree⟩ := psd_ambiguity hJ hnJ
  refine ⟨a, H, K, ha, hsH, hsK, hne, hpH, hpK, ?_⟩
  apply equal_on_split v S a H K hzero
  intro i hic
  apply hagree
  simpa using hvanish (e ⟨i, hic⟩)

private theorem variations_lt_support (P : Polynomial ℝ) (hp : P ≠ 0) :
    P.signVariations < P.support.card := by
  by_cases he : P.eraseLead = 0
  · have hm := P.eraseLead_add_monomial_natDegree_leadingCoeff
    rw [he, zero_add] at hm
    rw [Polynomial.card_support_eq_one_of_eraseLead_eq_zero hp he, ← hm,
      Polynomial.signVariations_monomial]
    decide
  · have h := variations_lt_support P.eraseLead he
    have h₁ := P.signVariations_le_eraseLead_succ
    have h₂ := Polynomial.card_support_eraseLead_add_one hp
    omega
termination_by P.support.card
decreasing_by exact Polynomial.eraseLead_support_card_lt hp

/-- Positive distinct nodes separate any fixed set of distinct monomials as
soon as there are as many nodes as monomials. -/
private theorem sparse_separation {α : Type*} [Fintype α]
    (e : α → ℕ) (he : Function.Injective e) (t : Fin m → ℝ) (ht : Function.Injective t)
    (hpos : ∀ i, 0 < t i) (S : Finset (Fin m)) (hsize : Fintype.card α ≤ S.card)
    (w : α → ℝ) (hv : ∀ i ∈ S, ∑ j, w j * (t i) ^ (e j) = 0) : w = 0 := by
  classical
  let P : Polynomial ℝ := ∑ j, Polynomial.monomial (e j) (w j)
  have hc (k : ℕ) : P.coeff k = ∑ j, if e j = k then w j else 0 := by
    simp only [P, Polynomial.finsetSum_coeff, Polynomial.coeff_monomial]
  have hsupp : P.support ⊆ Finset.univ.image e := by
    intro k hk
    by_contra h
    apply Polynomial.mem_support_iff.mp hk
    rw [hc]
    apply Finset.sum_eq_zero
    intro j _
    exact if_neg fun heq => h (Finset.mem_image.mpr ⟨j, Finset.mem_univ _, heq⟩)
  have hcard : P.support.card ≤ Fintype.card α :=
    (Finset.card_le_card hsupp).trans (Finset.card_image_le)
  have hev (i : Fin m) (hi : i ∈ S) : P.eval (t i) = 0 := by
    simpa only [P, Polynomial.eval_finsetSum, Polynomial.eval_monomial] using hv i hi
  have hp : P = 0 := by
    by_contra hn
    have hsub : S.image t ⊆ (P.roots.filter (0 < ·)).toFinset := by
      intro x hx
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hx
      simpa only [Multiset.mem_toFinset, Multiset.mem_filter, Polynomial.mem_roots hn] using
        (show Polynomial.IsRoot P (t i) ∧ 0 < t i from ⟨hev i hi, hpos i⟩)
    have hobs := Finset.card_le_card hsub
    rw [Finset.card_image_of_injective _ ht] at hobs
    have hnroots := Multiset.toFinset_card_le (P.roots.filter (0 < ·))
    have hsign := P.roots_countP_pos_le_signVariations
    rw [Multiset.countP_eq_card_filter] at hsign
    have hsupport := variations_lt_support P hn
    omega
  funext j
  have h := hc (e j)
  simpa [hp, he.eq_iff] using h.symm

/-- A Sidon-power direction sampled at a positive real parameter. -/
def sidonDirection (d : ℕ) (t : ℝ) : Vec d := fun j => t ^ (2 ^ j.val)

private def pairExponent (p : Sym2 (Fin d)) : ℕ := 2 ^ p.inf.val + 2 ^ p.sup.val

private theorem pairExponent_mk (i j : Fin d) :
    pairExponent s(i, j) = 2 ^ i.val + 2 ^ j.val := by
  rcases le_total i j with h | h
  · simp [pairExponent, inf_of_le_left h, sup_of_le_right h]
  · simp [pairExponent, inf_of_le_right h, sup_of_le_left h, Nat.add_comm]

private theorem pairExponent_injective : Function.Injective (pairExponent (d := d)) := by
  have upper {p q : Sym2 (Fin d)} (h : pairExponent p = pairExponent q) : p.sup ≤ q.sup := by
    by_contra! hbad
    have h₁ := Nat.pow_le_pow_right (by decide : 0 < 2) (show q.inf.val ≤ q.sup.val from q.inf_le_sup)
    have h₂ := Nat.pow_le_pow_right (by decide : 0 < 2) (show q.sup.val + 1 ≤ p.sup.val from hbad)
    have hpos : 0 < 2 ^ p.inf.val := by positivity
    rw [pow_succ] at h₂
    dsimp [pairExponent] at h
    omega
  intro p q h
  have hs := le_antisymm (upper h) (upper h.symm)
  apply Sym2.inf_eq_inf_and_sup_eq_sup.mp
  refine ⟨Fin.ext ?_, hs⟩
  dsimp [pairExponent] at h
  rw [hs] at h
  exact Nat.pow_right_injective (by decide : 1 < 2) (Nat.add_right_cancel h)

private def symCoeff (H : Mat d) (a : Sym2 (Fin d)) : ℝ :=
  ∑ p : Fin d × Fin d, if s(p.1, p.2) = a then H p.1 p.2 else 0

private def pairProduct (x : Vec d) : Sym2 (Fin d) → ℝ :=
  Sym2.lift ⟨fun i j => x i * x j, fun _ _ => mul_comm _ _⟩

private theorem quadratic_grouped (H : Mat d) (x : Vec d) :
    dotProduct x (H.mulVec x) = ∑ a, symCoeff H a * pairProduct x a := by
  classical
  simp only [symCoeff, Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm, Fintype.sum_prod_type]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true, pairProduct, Sym2.lift_mk,
    dotProduct, Matrix.mulVec, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

private theorem sidon_pairProduct (z : ℝ) (a : Sym2 (Fin d)) :
    pairProduct (sidonDirection d z) a = z ^ pairExponent a := by
  induction a using Sym2.inductionOn with
  | _ i j => simp [pairProduct, sidonDirection, pairExponent_mk, pow_add]

/-- Every set of d distinct positive Sidon-power nodes determines a linear form,
and every set of choose(d+1,2) such nodes determines a symmetric matrix. -/
theorem positive_sidon_direction_design (t : Fin m → ℝ) (ht : Function.Injective t)
    (hpos : ∀ i, 0 < t i) (S : Finset (Fin m)) :
    (d ≤ S.card → ∀ w : Vec d,
      (∀ i ∈ S, dotProduct (sidonDirection d (t i)) w = 0) → w = 0) ∧
    ((d+1).choose 2 ≤ S.card → ∀ H : Mat d, H.IsSymm →
      (∀ i ∈ S, dotProduct (sidonDirection d (t i)) (H.mulVec (sidonDirection d (t i))) = 0)
      → H = 0) := by
  constructor
  · intro hcard w hv
    apply sparse_separation (fun j : Fin d => 2 ^ j.val)
      (fun _ _ eq => Fin.ext (Nat.pow_right_injective (by decide : 1 < 2) eq))
      t ht hpos S (by simpa using hcard) w
    intro i hi
    simpa only [dotProduct, sidonDirection, mul_comm] using hv i hi
  · intro hcard H hH hv
    have hc : symCoeff H = 0 := by
      apply sparse_separation pairExponent pairExponent_injective t ht hpos S
        (by simpa only [Sym2.card, Fintype.card_fin] using hcard)
      intro i hi
      simpa only [quadratic_grouped, sidon_pairProduct] using hv i hi
    apply (symmetric_matrix_eq_iff_pair_reads hH Matrix.isSymm_zero).mp
    intro a
    rw [quadratic_grouped, hc]
    simp

/-- The family has the mixed complement property even when the numerator hides all
the probes on a hyperplane. -/
theorem sidon_identifies (hd : 0 < d) (hm : (d+1).choose 2 + d - 1 ≤ m)
    (t : Fin m → ℝ) (ht : Function.Injective t) (hpos : ∀ i, 0 < t i) :
    Identifies (fun i => sidonDirection d (t i)) := by
  apply (mixed_complement_iff_identifies hd _).mp
  intro S
  by_cases hS : d ≤ S.card
  · exact Or.inl ((positive_sidon_direction_design t ht hpos S).1 hS)
  · apply Or.inr
    apply (positive_sidon_direction_design t ht hpos Sᶜ).2
    rw [Finset.card_compl, Fintype.card_fin]
    omega

/-- Sharp fixed-line count for recovering the whole scalar nonzero-numerator PSD model.
The constructive design uses two evaluations per direction. The obstruction below the
threshold persists with every radius available on the chosen lines. -/
theorem exists_identifying_design_iff (hd : 0 < d) :
    (∃ v : Fin m → Vec d, Identifies v) ↔ (d+1).choose 2 + d - 1 ≤ m := by
  constructor
  · rintro ⟨v, hv⟩
    by_contra! h
    obtain ⟨a, H, K, ha, hsH, hsK, hne, hpH, hpK, he⟩ :=
      undersized_fixed_lines_psd_ambiguity hd h v
    exact hne (hv a a H K ha hsH hsK hpH hpK (fun i t _ => he i t)).2
  · intro hm
    let t (i : Fin m) : ℝ := (i.val : ℝ) + 1
    refine ⟨_, sidon_identifies hd hm t ?_ ?_⟩
    · intro i j h
      apply Fin.ext
      have h' : (i.val : ℝ) = j.val := add_right_cancel h
      exact_mod_cast h'
    · intro i
      dsimp [t]
      positivity

end FiniteCoordinates
end
end AtlasWhitebox.DecisionContracts.RadialProbeDesign
