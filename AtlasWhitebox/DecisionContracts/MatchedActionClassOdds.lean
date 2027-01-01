import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-! # A matched audit of prespecified action-class odds

The observable uses every vocabulary token in each declared action class.
Two logits need not represent its odds. A paired native intervention has an
exact account involving token motion and class-conditional redistribution.
Independent token intervals propagate to an attained class-odds interval.
-/

namespace AtlasWhitebox.DecisionContracts.MatchedActionClassOdds

open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Training.KLSoftmaxDuality
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open scoped BigOperators

noncomputable section

variable {I J V : Type*} [Fintype I] [Nonempty I] [Fintype J] [Nonempty J]

def odds (a : I → ℝ) (b : J → ℝ) : ℝ := logSumExp 1 a - logSumExp 1 b

/-- The event partition over nonempty token classes equals native log probability odds.
The rest of the vocabulary may contain further classes. -/
theorem native_event_odds [Fintype V] [Nonempty V] (z : V → ℝ)
    (A B : Finset V) (ha : A.Nonempty) (hb : B.Nonempty) :
    Real.log ((∑ i ∈ A,softmax 1 z i) / ∑ i ∈ B,softmax 1 z i) =
    (letI : Nonempty A := ⟨⟨ha.choose,ha.choose_spec⟩⟩
     letI : Nonempty B := ⟨⟨hb.choose,hb.choose_spec⟩⟩
     odds (fun i : A => z i) (fun i : B => z i)) := by
  letI : Nonempty A := ⟨⟨ha.choose,ha.choose_spec⟩⟩
  letI : Nonempty B := ⟨⟨hb.choose,hb.choose_spec⟩⟩
  let w := fun i : V => Real.exp (z i)
  have pos (S : Finset V) (hs : S.Nonempty) : 0 < ∑ i ∈ S,w i :=
    Finset.sum_pos (fun i _ => Real.exp_pos _) hs
  have total : (∑ i, w i) ≠ 0 := (pos Finset.univ Finset.univ_nonempty).ne'
  have mass (S : Finset V) : (∑ i ∈ S,softmax 1 z i) = (∑ i ∈ S,w i) / ∑ i,w i := by
    simp [softmax,w,Finset.sum_div]
  rw [mass,mass,div_div_div_cancel_right₀ total,Real.log_div (pos A ha).ne' (pos B hb).ne']
  simp [odds,logSumExp,w]
  rw [A.sum_attach (fun i => Real.exp (z i)),B.sum_attach (fun i => Real.exp (z i))]

/-- The within-class KL term is the exact residual from averaging token movement
under the conditional distribution before the intervention. -/
theorem class_treatment (z w : I → ℝ) :
    logSumExp 1 w - logSumExp 1 z =
    (∑ i, softmax 1 z i * (w i-z i)) + klDiv (softmax 1 z) (softmax 1 w) := by
  have prob : IsProbVec (softmax 1 z) :=
    ⟨fun i => (softmax_pos 1 z i).le,softmax_sum_one 1 z⟩
  have before := gibbs_variational_identity prob z (β := 1) zero_lt_one
  have after := gibbs_variational_identity prob w (β := 1) zero_lt_one
  simp only [inv_one,one_mul,klDiv_self,sub_zero] at before after
  simp only [mul_sub,Finset.sum_sub_distrib]
  linarith

/-- Class odds move by the difference in conditional mean token shifts plus the
difference in conditional KL divergences. Both signs are essential. -/
theorem paired_class_odds (a a' : I → ℝ) (b b' : J → ℝ) :
    odds a' b' - odds a b =
      ((∑ i, softmax 1 a i * (a' i-a i)) - ∑ j,softmax 1 b j * (b' j-b j)) +
      (klDiv (softmax 1 a) (softmax 1 a') - klDiv (softmax 1 b) (softmax 1 b')) := by
  unfold odds
  linarith [class_treatment a a',class_treatment b b']

/-- With native linear unembedding rows, the conditional-mean term is the
baseline class-weighted readout covector applied to the actual residual movement.
The residuals here are those consumed by the unembed, after the final normalization. -/
theorem native_class_covector {E : Type*} [AddCommGroup E] [Module ℝ E]
    (U : I → E →ₗ[ℝ] ℝ) (V : J → E →ₗ[ℝ] ℝ) (c : I → ℝ) (d : J → ℝ) (x y : E) :
    let a := fun i => U i x+c i
    let a' := fun i => U i y+c i
    let b := fun j => V j x+d j
    let b' := fun j => V j y+d j
    let axis := (∑ i, softmax 1 a i • U i) - ∑ j, softmax 1 b j • V j
    odds a' b' - odds a b = axis (y-x) +
      (klDiv (softmax 1 a) (softmax 1 a') - klDiv (softmax 1 b) (softmax 1 b')) := by
  dsimp only
  rw [paired_class_odds]
  simp [LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul]

omit [Nonempty I] [Nonempty J] in
/-- Every redistribution with preserved unnormalized class masses leaves the odds invariant. -/
theorem preserve_class_mass (a a' : I → ℝ) (b b' : J → ℝ)
    (ha : ∑ i, Real.exp (a i) = ∑ i, Real.exp (a' i))
    (hb : ∑ j, Real.exp (b j) = ∑ j, Real.exp (b' j)) : odds a b = odds a' b' := by
  simp only [odds,logSumExp,inv_one,one_mul,ha,hb]

private theorem lse_mono {a b : I → ℝ} (h : a ≤ b) : logSumExp 1 a ≤ logSumExp 1 b := by
  simp only [logSumExp,inv_one,one_mul]
  apply Real.log_le_log (Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty)
  exact Finset.sum_le_sum fun i _ => Real.exp_le_exp.mpr (h i)

private theorem lse_path_continuous (z : ℝ → I → ℝ) (h : ∀ i, Continuous fun t => z t i) :
    Continuous (fun t => logSumExp 1 (z t)) := by
  simp only [logSumExp,inv_one,one_mul]
  apply Continuous.log
  · exact continuous_finsetSum _ fun i _ => (h i).rexp
  · intro t
    exact (Finset.sum_pos (fun i _ => Real.exp_pos _) Finset.univ_nonempty).ne'

/-- Exact attainable uncertainty on independent, heterogeneous logit intervals. -/
theorem action_box_exact (a b : I → ℝ) (c d : J → ℝ) (hab : a ≤ b) (hcd : c ≤ d) :
    {t : ℝ | ∃ (u : I → ℝ) (v : J → ℝ), (∀ i, u i ∈ Set.Icc (a i) (b i)) ∧
       (∀ j, v j ∈ Set.Icc (c j) (d j)) ∧ odds u v=t} =
      Set.Icc (odds a d) (odds b c) := by
  ext x
  constructor
  · rintro ⟨u,v,hu,hv,rfl⟩
    constructor
    · exact sub_le_sub (lse_mono fun i => (hu i).1) (lse_mono fun j => (hv j).2)
    · exact sub_le_sub (lse_mono fun i => (hu i).2) (lse_mono fun j => (hv j).1)
  · intro hx
    let u := fun (t : ℝ) (i : I) => a i + t*(b i-a i)
    let v := fun (t : ℝ) (j : J) => d j - t*(d j-c j)
    let f := fun t => odds (u t) (v t)
    have cont : Continuous f := (lse_path_continuous u (by intro i; dsimp [u]; fun_prop)).sub
      (lse_path_continuous v (by intro j; dsimp [v]; fun_prop))
    have h0 : f 0 = odds a d := by simp [f,u,v]
    have h1 : f 1 = odds b c := by
      have ha : u 1 = b := funext fun i => by dsimp [u]; ring
      have hb : v 1 = c := funext fun j => by dsimp [v]; ring
      change odds (u 1) (v 1) = _
      rw [ha,hb]
    have range : x ∈ Set.Icc (f 0) (f 1) := by rw [h0,h1]; exact hx
    obtain ⟨t,ht,he⟩ := intermediate_value_Icc (show (0:ℝ) ≤ 1 by norm_num) cont.continuousOn range
    have budget {a b : ℝ} (h : a ≤ b) : 0 ≤ t*(b-a) ∧ t*(b-a) ≤ b-a :=
      ⟨mul_nonneg ht.1 (sub_nonneg.mpr h),by simpa using mul_le_mul_of_nonneg_right ht.2 (sub_nonneg.mpr h)⟩
    refine ⟨u t,v t,fun i => ?_,fun j => ?_,he⟩
    · have := budget (hab i)
      change a i ≤ a i+t*(b i-a i) ∧ a i+t*(b i-a i) ≤ b i
      constructor <;> linarith [this.1,this.2]
    · have := budget (hcd j)
      change c j ≤ d j-t*(d j-c j) ∧ d j-t*(d j-c j) ≤ d j
      constructor <;> linarith [this.1,this.2]

/-- A single task-plus-cue explanation fits some complete action-class score table
within the token intervals iff it fits each sharp class-odds interval. -/
theorem matched_class_box_iff {X T C : Type*} {A B : X → Type*}
    [∀ x, Fintype (A x)] [∀ x, Nonempty (A x)] [∀ x, Fintype (B x)] [∀ x, Nonempty (B x)]
    (task : X → T) (cue : X → C)
    (a b : (x : X) → A x → ℝ) (c d : (x : X) → B x → ℝ)
    (hab : ∀ x, a x ≤ b x) (hcd : ∀ x, c x ≤ d x) :
    (∃ (f : T → ℝ) (g : C → ℝ) (u : (x : X) → A x → ℝ) (v : (x : X) → B x → ℝ), ∀ x,
      (∀ i, u x i ∈ Set.Icc (a x i) (b x i)) ∧ (∀ j, v x j ∈ Set.Icc (c x j) (d x j)) ∧
      odds (u x) (v x) = f (task x) + g (cue x)) ↔
    ∃ (f : T → ℝ) (g : C → ℝ), ∀ x, f (task x) + g (cue x) ∈ Set.Icc
      (odds (a x) (d x)) (odds (b x) (c x)) := by
  constructor
  · rintro ⟨f,g,u,v,h⟩
    refine ⟨f,g,fun x => ?_⟩
    rw [← action_box_exact (a x) (b x) (c x) (d x) (hab x) (hcd x)]
    exact ⟨u x,v x,h x⟩
  · rintro ⟨f,g,h⟩
    have localFit (x : X) : ∃ (u : A x → ℝ) (v : B x → ℝ),
        (∀ i, u i ∈ Set.Icc (a x i) (b x i)) ∧ (∀ j, v j ∈ Set.Icc (c x j) (d x j)) ∧
        odds u v = f (task x) + g (cue x) := by
      have hx := h x
      rw [← action_box_exact (a x) (b x) (c x) (d x) (hab x) (hcd x)] at hx
      exact hx
    choose u v hfit using localFit
    exact ⟨f,g,u,v,hfit⟩

omit [Nonempty I] [Nonempty J] in
/-- Permuting scores inside each declared class preserves its entire matched odds field. -/
theorem redistribution_invariant (a : I → ℝ) (b : J → ℝ) (s : I ≃ I) (t : J ≃ J) :
    odds (a ∘ s) (b ∘ t) = odds a b := by
  simp only [odds,logSumExp,inv_one,one_mul,Function.comp_apply]
  rw [s.sum_comp (fun i => Real.exp (a i)),t.sum_comp (fun j => Real.exp (b j))]

/-- A designated token can move by any prescribed logit amount while its class odds stay fixed. -/
theorem arbitrary_token_motion_same_odds (amount : ℝ) :
    ∃ z w : Bool → ℝ, odds z (fun _ : Unit => 0) = odds w (fun _ : Unit => 0) ∧
      w true-z true=amount := by
  let z := fun b : Bool => if b then (0:ℝ) else amount
  let s := Equiv.swap true false
  refine ⟨z,z ∘ s,?_,?_⟩
  · simpa using (redistribution_invariant z (fun _ : Unit => (0:ℝ)) s (Equiv.refl Unit)).symm
  · simp [z,s,Function.comp_apply]

end
end AtlasWhitebox.DecisionContracts.MatchedActionClassOdds
