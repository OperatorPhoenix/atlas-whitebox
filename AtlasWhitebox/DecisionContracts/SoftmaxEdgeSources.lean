import AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry.SoftmaxLipschitz

/-!
# Four-execution source attribution at normalized attention key pairs

Liang et al., DeltaTrace (2026), Appendix A.2, Proposition 1, own the two-run
logarithmic-mean softmax secant. This module proves that secant and compares
it between contexts. A pair whose task logit gap did not move in one context
borrows the other observed conductance. Its generated source is then zero.
-/

namespace AtlasWhitebox.DecisionContracts.SoftmaxEdgeSources
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open scoped BigOperators
noncomputable section

def logMean (a b : ℝ) : ℝ :=
  if b = a then a else (b-a)/(Real.log b - Real.log a)

theorem logMean_pos {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : 0 < logMean a b := by
  rcases lt_trichotomy a b with h | h | h
  · simp only [logMean, h.ne', if_false]
    exact div_pos (sub_pos.mpr h) (sub_pos.mpr (Real.log_lt_log ha h))
  · simp [logMean, h, hb]
  · simp only [logMean, h.ne, if_false]
    exact div_pos_of_neg_of_neg (sub_neg.mpr h) (sub_neg.mpr (Real.log_lt_log hb h))

theorem logMean_contact {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    logMean a b * (Real.log b - Real.log a) = b-a := by
  by_cases h : b = a
  · simp [h]
  · have ne : Real.log b ≠ Real.log a := fun eq => h (Real.log_injOn_pos hb ha eq)
    simp [logMean, h, sub_ne_zero.mpr ne]

variable {n : ℕ} [Nonempty (Fin n)]
def moment (z w : Fin n → ℝ) (i : Fin n) := logMean (softmaxVec z i) (softmaxVec w i)
def conductance (z w : Fin n → ℝ) (i j : Fin n) := moment z w i * moment z w j / ∑ k, moment z w k
def drive (z w : Fin n → ℝ) (i j : Fin n) := (w i-z i) - (w j-z j)

theorem conductance_pos (z w : Fin n → ℝ) (i j : Fin n) : 0 < conductance z w i j := by
  have h k : 0 < moment z w k := logMean_pos (softmaxVec_pos _ _) (softmaxVec_pos _ _)
  exact div_pos (mul_pos (h i) (h j)) (Finset.sum_pos (fun k _ => h k) Finset.univ_nonempty)

/-- DeltaTrace's two-run normalization, written as a sum of pairwise flows. -/
theorem softmax_secant_edges (z w : Fin n → ℝ) (i : Fin n) :
    softmaxVec w i - softmaxVec z i = ∑ j, conductance z w i j * drive z w i j := by
  let l := moment z w
  let d := fun j => w j-z j
  let k := Real.log (∑ j, Real.exp (w j)) - Real.log (∑ j, Real.exp (z j))
  let S := ∑ j, l j
  have hs : 0 < S := Finset.sum_pos (fun t _ => logMean_pos (softmaxVec_pos _ _) (softmaxVec_pos _ _))
    Finset.univ_nonempty
  have hc t : softmaxVec w t - softmaxVec z t = l t * (d t - k) := by
    rw [← logMean_contact (softmaxVec_pos z t) (softmaxVec_pos w t)]
    change l t * (Real.log (softmaxVec w t) - Real.log (softmaxVec z t)) = _
    congr 1
    simp only [softmaxVec, Real.log_div (Real.exp_ne_zero _) (softmaxVec_denom_pos _).ne', Real.log_exp, d, k]
    ring
  have hsum : (∑ j, l j * d j) = S * k := by
    have hup : ∑ j, (softmaxVec w j - softmaxVec z j) = 0 := by
      rw [Finset.sum_sub_distrib, softmaxVec_sum_one, softmaxVec_sum_one, sub_self]
    simp_rw [hc, mul_sub] at hup
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul] at hup
    exact sub_eq_zero.mp hup
  rw [hc]
  change l i * (d i-k) = ∑ j, l i*l j/S*(d i-d j)
  calc
    _ = (l i/S) * (d i*S - ∑ j, l j*d j) := by rw [hsum]; field_simp [hs.ne']
    _ = ∑ j, (l i/S) * (d i*l j-l j*d j) := by
      simp only [← Finset.mul_sum, Finset.sum_sub_distrib, S]
    _ = _ := Finset.sum_congr rfl fun j _ => by ring

omit [Nonempty (Fin n)] in
private theorem half_edge_sum (C : Fin n → Fin n → ℝ) (g r : Fin n → ℝ)
    (hs : ∀ i j, C i j = C j i) :
    (∑ i, r i * ∑ j, C i j * (g i-g j)) =
      (1/2:ℝ) * ∑ i, ∑ j, (r i-r j) * C i j * (g i-g j) := by
  let E := fun i j => C i j * (g i-g j)
  have hedge i j : E j i = -E i j := by dsimp [E]; rw [hs j i]; ring
  have hswap : (∑ i, ∑ j, r j * E i j) = -(∑ i, ∑ j, r i * E i j) := by
    calc
      _ = ∑ i, ∑ j, r i * E j i := Finset.sum_comm
      _ = ∑ i, ∑ j, -(r i * E i j) := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        rw [hedge i j, mul_neg]
      _ = _ := by simp only [Finset.sum_neg_distrib]
  change (∑ i, r i * ∑ j, E i j) = _
  have h : (∑ i, ∑ j, (r i-r j) * C i j * (g i-g j)) =
      (∑ i, ∑ j, r i*E i j) - ∑ i, ∑ j, r j*E i j := by
    simp only [mul_assoc, sub_mul, Finset.sum_sub_distrib, E]
  rw [h, hswap]
  simp only [Finset.mul_sum]
  ring

def fill (d e c k : ℝ) := if d = 0 then (if e = 0 then 0 else k) else c
def transported (c k d e : ℝ) := (fill d e c k + fill e d k c) / 2 * (e-d)
def generated (c k d e : ℝ) := (fill e d k c - fill d e c k) * ((e+d)/2)

theorem pair_split (c k d e : ℝ) : k*e-c*d = transported c k d e + generated c k d e := by
  by_cases hd : d = 0
  · by_cases he : e = 0 <;> simp [transported, generated, fill, hd, he]
  · by_cases he : e = 0
    · simp [transported, generated, fill, hd, he]
    · simp [transported, generated, fill, hd, he]
      ring

theorem observed_pair {c k d e : ℝ} (h : generated c k d e ≠ 0) :
    d ≠ 0 ∧ e ≠ 0 ∧ k ≠ c ∧ e+d ≠ 0 := by
  by_cases hd : d = 0
  · by_cases he : e = 0 <;> simp [generated, fill, hd, he] at h
  by_cases he : e = 0
  · simp [generated, fill, hd, he] at h
  exact ⟨hd,he,fun hc => h (by simp [generated,fill,hd,he,hc]), fun hs => h (by simp [generated,hs])⟩

def pieces (z w y v r : Fin n → ℝ) (i j : Fin n) : ℝ × ℝ :=
  let c := conductance z w i j
  let k := conductance y v i j
  let d := drive z w i j
  let e := drive y v i j
  ((r i-r j)*transported c k d e, (r i-r j)*generated c k d e)

/-- Sum over both edge orientations with the factor one-half. The executable
reader reports each unordered pair once. -/
theorem crossed_softmax_edge_account (z w y v r : Fin n → ℝ) :
    (∑ i, r i * ((softmaxVec v i-softmaxVec y i) - (softmaxVec w i-softmaxVec z i))) =
      (1/2:ℝ) * ∑ i, ∑ j, ((pieces z w y v r i j).1 + (pieces z w y v r i j).2) := by
  have one (a b : Fin n → ℝ) :
      (∑ i, r i * (softmaxVec b i-softmaxVec a i)) =
        (1/2:ℝ) * ∑ i, ∑ j, (r i-r j)*conductance a b i j*drive a b i j := by
    simp_rw [softmax_secant_edges]
    exact half_edge_sum (conductance a b) (fun i => b i-a i) r
      (fun i j => by simp only [conductance, mul_comm])
  have hs i : r i*((softmaxVec v i-softmaxVec y i)-(softmaxVec w i-softmaxVec z i)) =
      r i*(softmaxVec v i-softmaxVec y i)-r i*(softmaxVec w i-softmaxVec z i) := mul_sub _ _ _
  rw [Finset.sum_congr rfl fun i _ => hs i, Finset.sum_sub_distrib, one,one,← mul_sub,← Finset.sum_sub_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [pieces, mul_assoc, ← mul_sub, ← mul_add, pair_split]

omit [Nonempty (Fin n)] in
theorem pair_row_shift (z w y v r : Fin n → ℝ) (a b c d : ℝ) (i j : Fin n) :
    pieces (fun k => z k+a) (fun k => w k+b) (fun k => y k+c) (fun k => v k+d) r i j =
      pieces z w y v r i j := by
  have shift (p q : Fin n → ℝ) (f g : ℝ) :
      drive (fun k => p k+f) (fun k => q k+g) i j = drive p q i j := by unfold drive; ring
  simp only [pieces, conductance, moment, softmaxVec_shift, shift]

end
end AtlasWhitebox.DecisionContracts.SoftmaxEdgeSources
