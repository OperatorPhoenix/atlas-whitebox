import AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.ReLUArbitraryDimWall
import AtlasWhitebox.SwiGLU.AdaptiveRankOnePhase

/-! # Adaptive phase retrieval on finite unions of real subspaces

A fixed linear readout of intrinsic dimension is injective on each model subspace.
Squaring each reading leaves a finite candidate set. An adaptive final direction
separates the remaining global sign orbits. All probes have sup norm at most one.
-/

namespace AtlasWhitebox.SwiGLU.SubspaceAdaptivePhase

open Matrix
noncomputable section
variable {n s k : ℕ} {ι : Type*} [Fintype ι]
abbrev Vec (n : ℕ) := Fin n → ℝ

private theorem bounded_avoid (F : Finset (Vec n)) (hF : ∀ x ∈ F, x ≠ 0) :
    ∃ a : Vec n, ‖a‖ ≤ 1 ∧ ∀ x ∈ F, dotProduct a x ≠ 0 := by
  classical
  let lift := fun x : Vec n => WithLp.toLp 2 x
  obtain ⟨v, hv⟩ := AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall.exists_vec_not_ortho_all
    (E := EuclideanSpace ℝ (Fin n)) F lift (fun x hx he => hF x hx (congrArg WithLp.ofLp he))
  let a := WithLp.ofLp v
  let c := (1 + ‖a‖)⁻¹
  have hc : 0 < c := by dsimp [c]; positivity
  refine ⟨c • a, ?_, fun x hx => ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos hc]
    dsimp only [c]
    rw [inv_mul_eq_div]
    exact (div_le_one (by positivity)).mpr (by linarith)
  · rw [smul_dotProduct, smul_eq_mul]
    apply mul_ne_zero hc.ne'
    simpa [EuclideanSpace.inner_eq_star_dotProduct, lift, a] using hv x hx

/-- The same s signed readings are injective on each of finitely many subspaces of
dimension at most s. Their amplitudes are bounded independently of the subspaces. -/
theorem simultaneous_reads (V : ι → Submodule ℝ (Vec n))
    (hd : ∀ j, Module.finrank ℝ (V j) ≤ s) :
    ∃ a : Fin s → Vec n, (∀ i, ‖a i‖ ≤ 1) ∧
      ∀ j (x : Vec n), x ∈ V j → (∀ i, dotProduct (a i) x = 0) → x = 0 := by
  classical
  induction s generalizing V with
  | zero =>
    refine ⟨Fin.elim0, fun i => i.elim0, fun j x hx _ => ?_⟩
    simpa [Submodule.finrank_eq_zero.mp (Nat.le_zero.mp (hd j))] using hx
  | succ s ih =>
    have ex (j : ι) (hj : V j ≠ ⊥) : ∃ w ∈ V j, w ≠ (0 : Vec n) := by
      by_contra! h
      exact hj (eq_bot_iff.mpr fun x hx => (Submodule.mem_bot ℝ).mpr (h x hx))
    let u (j : ι) : Vec n := if h : V j ≠ ⊥ then (ex j h).choose else 0
    let active := Finset.univ.filter (fun j => V j ≠ ⊥)
    obtain ⟨b, hb, avoid⟩ := bounded_avoid (active.image u) (by
      intro x hx
      obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hx
      have hV := (Finset.mem_filter.mp hj).2
      simpa [u, hV] using (ex j hV).choose_spec.2)
    let V' := fun j => V j ⊓ LinearMap.ker (dotProductEquiv ℝ (Fin n) b)
    have smaller (j : ι) : Module.finrank ℝ (V' j) ≤ s := by
      by_cases hz : V j = ⊥
      · change Module.finrank ℝ ↥(V j ⊓ _) ≤ s
        rw [hz, bot_inf_eq, finrank_bot]
        exact Nat.zero_le _
      · have hstrict : V' j < V j := lt_of_le_of_ne inf_le_left (by
          intro eq
          have hu : u j ∈ V j := by simpa [u, hz] using (ex j hz).choose_spec.1
          have hh : u j ∈ V' j := eq.symm ▸ hu
          exact avoid _ (Finset.mem_image.mpr ⟨j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hz⟩, rfl⟩) hh.2)
        have := Submodule.finrank_lt_finrank_of_lt hstrict
        have := hd j
        omega
    obtain ⟨tail, ht, hinj⟩ := ih V' smaller
    refine ⟨Fin.cons b tail, fun i => Fin.cases hb ht i, fun j x hx h => ?_⟩
    exact hinj j x ⟨hx, by change dotProduct b x = 0; simpa only [Fin.cons_zero] using h 0⟩
      (fun i => by simpa only [Fin.cons_succ] using h i.succ)

/-- One extra bounded squared projection separates any finite set modulo global sign. -/
theorem finite_sign_separation (F : Finset (Vec n)) :
    ∃ a : Vec n, ‖a‖ ≤ 1 ∧ ∀ x ∈ F, ∀ y ∈ F,
      (dotProduct a x)^2 = (dotProduct a y)^2 → x = y ∨ x = -y := by
  classical
  let pairs := F ×ˢ F
  let dirs := (pairs.image (fun z => z.1 - z.2) ∪ pairs.image (fun z => z.1 + z.2)).erase 0
  obtain ⟨a, ha, avoid⟩ := bounded_avoid dirs fun _ h => (Finset.mem_erase.mp h).1
  refine ⟨a, ha, fun x hx y hy he => ?_⟩
  have hxy : (x,y) ∈ pairs := Finset.mem_product.mpr ⟨hx,hy⟩
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp he with h | h
  · left
    by_contra hne
    exact avoid (x-y) (Finset.mem_erase.mpr ⟨sub_ne_zero.mpr hne,
      Finset.mem_union_left _ (Finset.mem_image.mpr ⟨(x,y), hxy, rfl⟩)⟩)
      (by rw [dotProduct_sub, h, sub_self])
  · right
    by_contra hne
    exact avoid (x+y) (Finset.mem_erase.mpr ⟨fun h0 => hne (eq_neg_of_add_eq_zero_left h0),
      Finset.mem_union_right _ (Finset.mem_image.mpr ⟨(x,y), hxy, rfl⟩)⟩)
      (by rw [dotProduct_add, h, neg_add_cancel])

/-- A model can include every point on every listed subspace, including zero. -/
def InModel (V : ι → Submodule ℝ (Vec n)) (x : Vec n) : Prop := ∃ j, x ∈ V j

abbrev fiber (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n) (d : Vec s) :=
  {x : Vec n // InModel V x ∧ ∀ i, (dotProduct (a i) x)^2 = d i}

private def fiberCode (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n) (d : Vec s)
    (x : fiber V a d) : ι × (Fin s → Bool) :=
  ⟨x.property.1.choose, fun i => decide (dotProduct (a i) x.val < 0)⟩

omit [Fintype ι] in
private theorem fiberCode_injective (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n)
    (hinj : ∀ j (x : Vec n), x ∈ V j → (∀ i, dotProduct (a i) x = 0) → x = 0)
    (d : Vec s) : Function.Injective (fiberCode V a d) := by
  intro x y he
  have hj : x.property.1.choose = y.property.1.choose := congrArg Prod.fst he
  have hx := x.property.1.choose_spec
  have hy := y.property.1.choose_spec
  rw [← hj] at hy
  apply Subtype.ext
  apply sub_eq_zero.mp
  apply hinj _ _ ((V _).sub_mem hx hy)
  intro i
  have same := congrFun (congrArg Prod.snd he) i
  change decide (dotProduct (a i) x.val < 0) = decide (dotProduct (a i) y.val < 0) at same
  have hh := decide_eq_decide.mp same
  have hsq := (x.property.2 i).trans (y.property.2 i).symm
  rw [dotProduct_sub, sub_eq_zero]
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with heq | heq
  · exact heq
  · by_cases h : dotProduct (a i) x.val < 0
    · have := hh.mp h; linarith
    · have := mt hh.mpr h; linarith

/-- The signed lift has at most |ι|·2^s candidates, including any zero coordinates. -/
theorem fiber_card_le (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n)
    (hinj : ∀ j (x : Vec n), x ∈ V j → (∀ i, dotProduct (a i) x = 0) → x = 0)
    (d : Vec s) : Nat.card (fiber V a d) ≤ Fintype.card ι * 2^s := by
  classical
  letI := Fintype.ofInjective (fiberCode V a d) (fiberCode_injective V a hinj d)
  simpa [Nat.card_eq_fintype_card, Fintype.card_fun] using
    Fintype.card_le_of_injective _ (fiberCode_injective V a hinj d)

private theorem final_probe (V : ι → Submodule ℝ (Vec n)) (a : Fin s → Vec n)
    (hinj : ∀ j (x : Vec n), x ∈ V j → (∀ i, dotProduct (a i) x = 0) → x = 0)
    (d : Vec s) : ∃ b : Vec n, ‖b‖ ≤ 1 ∧ ∀ x y : fiber V a d,
      (dotProduct b x.val)^2 = (dotProduct b y.val)^2 → x.val = y.val ∨ x.val = -y.val := by
  classical
  letI := Fintype.ofInjective (fiberCode V a d) (fiberCode_injective V a hinj d)
  let F := Finset.univ.image (Subtype.val : fiber V a d → Vec n)
  obtain ⟨b, hb, h⟩ := finite_sign_separation F
  exact ⟨b, hb, fun x y => h _ (Finset.mem_image.mpr ⟨x, Finset.mem_univ _, rfl⟩)
    _ (Finset.mem_image.mpr ⟨y, Finset.mem_univ _, rfl⟩)⟩


open AtlasWhitebox.SwiGLU.AdaptiveRankOnePhase

/-- Sign-orbit identifiability restricted to weights in a specified model. -/
def IdentifiesOn (M : Vec n → Prop) (p : Policy n) (k : ℕ) : Prop :=
  ∀ x, M x → ∀ y, M y → history p x k = history p y k → x = y ∨ x = -y

private def twoStage (a : Fin s → Vec n) (last : Vec s → Vec n) : Policy n := fun k h =>
  if hk : k < s then a ⟨k, hk⟩
  else if heq : k = s then last (fun i => h (Fin.cast heq.symm i)) else 0

private theorem twoStage_prefix (a : Fin s → Vec n) (last : Vec s → Vec n) (w : Vec n)
    (hk : k ≤ s) (i : Fin k) : history (twoStage a last) w k i =
      (dotProduct (a ⟨i.val, lt_of_lt_of_le i.isLt hk⟩) w)^2 := by
  induction k with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [history, twoStage, show k < s by omega]
    · simpa only [history, Fin.snoc_castSucc, Fin.val_castSucc] using ih (by omega) j

theorem history_prefix (p : Policy n) (w v : Vec n) {a b : ℕ} (hab : a ≤ b)
    (h : history p w b = history p v b) : history p w a = history p v a := by
  induction b with
  | zero => have := Nat.eq_zero_of_le_zero hab; subst a; exact h
  | succ b ih =>
    rcases Nat.eq_or_lt_of_le hab with rfl | hlt
    · exact h
    · apply ih (Nat.le_of_lt_succ hlt)
      exact funext fun i => by simpa only [history, Fin.snoc_castSucc] using congrFun h i.castSucc

/-- A finite union admits a sup-norm-bounded policy with s fixed probes and one adaptive probe. -/
theorem union_upper (V : ι → Submodule ℝ (Vec n)) (hd : ∀ j, Module.finrank ℝ (V j) ≤ s) :
    ∃ p : Policy n, (∀ k h, ‖p k h‖ ≤ 1) ∧ IdentifiesOn (InModel V) p (s+1) := by
  classical
  obtain ⟨a, ha, hinj⟩ := simultaneous_reads V hd
  let last := fun d => (final_probe V a hinj d).choose
  let p := twoStage a last
  refine ⟨p, fun k h => ?_, fun x hx y hy heq => ?_⟩
  · dsimp only [p, twoStage]
    split
    · exact ha _
    · split
      · exact (final_probe V a hinj _).choose_spec.1
      · simp
  · let d := history p x s
    have hdxy := history_prefix p x y (Nat.le_succ s) heq
    have hxread (i : Fin s) : (dotProduct (a i) x)^2 = d i :=
      (twoStage_prefix a last x le_rfl i).symm
    have hyread (i : Fin s) : (dotProduct (a i) y)^2 = d i :=
      (twoStage_prefix a last y le_rfl i).symm.trans (congrFun hdxy.symm i)
    apply (final_probe V a hinj d).choose_spec.2 ⟨x,hx,hxread⟩ ⟨y,hy,hyread⟩
    have hh := congrFun heq (Fin.last s)
    simp only [history, Fin.snoc_last] at hh
    rw [← hdxy] at hh
    simpa [p, twoStage, d, last] using hh

/-- Every ambient adaptive query pulls back to a squared linear query on a model subspace. -/
private def pullPolicy (L : Vec s →ₗ[ℝ] Vec n) (p : Policy n) : Policy s := fun t h =>
  (dotProductEquiv ℝ (Fin s)).symm (((dotProductEquiv ℝ (Fin n)) (p t h)).comp L)

private theorem pull_history (L : Vec s →ₗ[ℝ] Vec n) (p : Policy n) (x : Vec s) (k : ℕ) :
    history (pullPolicy L p) x k = history p (L x) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [history, history, ih]
    congr 2
    change (dotProductEquiv ℝ (Fin s) ((dotProductEquiv ℝ (Fin s)).symm _)) x = _
    rw [LinearEquiv.apply_symm_apply]
    rfl

private def coordinates (V : Submodule ℝ (Vec n)) (hd : Module.finrank ℝ V = s) :
    Vec s ≃ₗ[ℝ] V := (Module.finBasisOfFinrankEq ℝ V hd).equivFun.symm

/-- Any subspace of full intrinsic dimension transfers the dense adaptive lower bound. -/
theorem plane_lower (V : Submodule ℝ (Vec n)) (hd : Module.finrank ℝ V = s)
    {M : Vec n → Prop} (incl : ∀ x ∈ V, M x) (hs : 2 ≤ s)
    (p : Policy n) (success : IdentifiesOn M p k) : s+1 ≤ k := by
  let e := coordinates V hd
  let L := V.subtype.comp e.toLinearMap
  have inj : Function.Injective L := Subtype.val_injective.comp e.injective
  apply (adaptive_budget_iff hs).mp
  refine ⟨pullPolicy L p, fun x y hh => ?_⟩
  rw [pull_history, pull_history] at hh
  rcases success _ (incl _ (e x).property) _ (incl _ (e y).property) hh with h | h
  · exact Or.inl (inj h)
  · exact Or.inr (inj (h.trans (map_neg L y).symm))

/-- The sharp worst-case number is s+1 once one model subspace attains dimension s≥2. -/
theorem union_budget_iff (V : ι → Submodule ℝ (Vec n)) (hd : ∀ j, Module.finrank ℝ (V j) ≤ s)
    (attained : ∃ j, Module.finrank ℝ (V j) = s) (hs : 2 ≤ s) :
    (∃ p, IdentifiesOn (InModel V) p k) ↔ s+1 ≤ k := by
  constructor
  · rintro ⟨p,hp⟩
    obtain ⟨j,hj⟩ := attained
    exact plane_lower (V j) hj (fun _ h => ⟨j,h⟩) hs p hp
  · intro hk
    obtain ⟨p,_,hp⟩ := union_upper V hd
    exact ⟨p, fun x hx y hy h => hp x hx y hy (history_prefix p x y hk h)⟩


/-- The coordinate plane with support contained in T. -/
def coordinatePlane (T : Finset (Fin n)) : Submodule ℝ (Vec n) where
  carrier := {x | ∀ i, i ∉ T → x i = 0}
  zero_mem' := by simp
  add_mem' hx hy i hi := by simp [hx i hi, hy i hi]
  smul_mem' c x hx i hi := by simp [hx i hi]

private def supportCoordinates (T : Finset (Fin n)) : coordinatePlane T ≃ₗ[ℝ] (T → ℝ) where
  toFun x i := x.val i.val
  invFun y := ⟨fun i => if h : i ∈ T then y ⟨i,h⟩ else 0, fun i hi => by simp [hi]⟩
  left_inv x := by
    apply Subtype.ext
    funext i
    by_cases hi : i ∈ T
    · simp [hi]
    · simp [hi, x.property i hi]
  right_inv y := by funext i; simp [i.property]
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

theorem coordinatePlane_finrank (T : Finset (Fin n)) :
    Module.finrank ℝ (coordinatePlane T) = T.card := by
  simpa using (supportCoordinates T).finrank_eq

/-- Sparse weights may use any subset of at most s coordinates. -/
def Sparse (s : ℕ) (x : Vec n) : Prop := (Finset.univ.filter (fun i => x i ≠ 0)).card ≤ s

private abbrev Supports (n s : ℕ) := {T : Finset (Fin n) // T.card ≤ s}

private theorem sparse_iff_union (x : Vec n) : Sparse s x ↔
    InModel (fun T : Supports n s => coordinatePlane T.val) x := by
  classical
  constructor
  · intro h
    refine ⟨⟨Finset.univ.filter (fun i => x i ≠ 0),h⟩, fun i hi => ?_⟩
    simpa using hi
  · rintro ⟨T,hT⟩
    apply le_trans _ T.property
    apply Finset.card_le_card
    intro i hi
    by_contra hn
    exact (Finset.mem_filter.mp hi).2 (hT i hn)

/-- Sharp adaptive recovery for unknown-support s-sparse real weights in any dimension n≥s≥2. -/
theorem sparse_budget_iff (hs : 2 ≤ s) (hn : s ≤ n) :
    (∃ p : Policy n, IdentifiesOn (Sparse s) p k) ↔ s+1 ≤ k := by
  classical
  have hmodel : Sparse s = (InModel (fun T : Supports n s => coordinatePlane T.val)) :=
    funext fun x => propext (sparse_iff_union x)
  rw [hmodel]
  apply union_budget_iff _ (fun T => (coordinatePlane_finrank _).trans_le T.property) _ hs
  obtain ⟨T,_,hT⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (Fin n)))
    (n := s) (by simpa using hn)
  exact ⟨⟨T,hT.le⟩,(coordinatePlane_finrank T).trans hT⟩

open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval

/-- The sparse budget identifies the tied GLU's effective matrix from its actual forward reads. -/
theorem sparse_glu_budget_iff (hs : 2 ≤ s) (hn : s ≤ n) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    (∃ p : Policy n, ∀ w, Sparse s w → ∀ v, Sparse s v →
      gluHistory p ψ w k = gluHistory p ψ v k → vecMulVec w w = vecMulVec v v) ↔ s+1 ≤ k := by
  simpa only [gluHistory_eq_history _ hψ, rank_one_eq_iff_sign, IdentifiesOn] using
    (sparse_budget_iff (k := k) hs hn)


private theorem no_zero_reads {M : Vec n → Prop} (h0 : M 0) {x : Vec n}
    (hx : M x) (hn : x ≠ 0) (p : Policy n) : ¬ IdentifiesOn M p 0 := by
  intro h
  rcases h x hx 0 h0 rfl with h | h
  · exact hn h
  · exact hn (by simpa using h)

/-- A known one-dimensional subspace needs exactly one query. -/
theorem known_line_budget_iff (U : Submodule ℝ (Vec n)) (hd : Module.finrank ℝ U = 1) :
    (∃ p, IdentifiesOn (fun x => x ∈ U) p k) ↔ 1 ≤ k := by
  constructor
  · rintro ⟨p,hp⟩
    by_contra! h
    have : k = 0 := by omega
    subst k
    let e := coordinates U hd
    let u := (e (1 : Vec 1)).val
    have hu : u ≠ 0 := by
      intro hz
      have he : e (1 : Vec 1) = e 0 := by rw [map_zero]; exact Subtype.ext hz
      have hh := congrFun (e.injective he) 0
      norm_num at hh
    exact no_zero_reads U.zero_mem (e 1).property hu p hp
  · intro hk
    obtain ⟨a,_,hinj⟩ := simultaneous_reads (fun _ : Fin 1 => U) (fun _ => hd.le)
    let p : Policy n := fun _ _ => a 0
    refine ⟨p, fun x hx y hy hh => ?_⟩
    have h := congrFun (history_prefix p x y hk hh) (Fin.last 0)
    simp only [history, Fin.snoc_last, p] at h
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp h with h | h
    · left
      apply sub_eq_zero.mp
      apply hinj 0 _ (U.sub_mem hx hy)
      intro i
      simp only [Subsingleton.elim i 0, dotProduct_sub, h, sub_self]
    · right
      apply eq_neg_of_add_eq_zero_left
      apply hinj 0 _ (U.add_mem hx hy)
      intro i
      simp only [Subsingleton.elim i 0, dotProduct_add, h, neg_add_cancel]

/-- Distinct lines admit signals with every common positive reading whenever the
first probe is nonzero on both. A blind line already collides with the zero signal. -/
private theorem two_directions_lower (U V : Submodule ℝ (Vec n)) (u v : Vec n)
    (hu : u ∈ U) (huV : u ∉ V) (hv : v ∈ V) (hnv : v ≠ 0)
    {M : Vec n → Prop} (hU : ∀ x ∈ U, M x) (hV : ∀ x ∈ V, M x) (p : Policy n) :
    ¬ IdentifiesOn M p 1 := by
  let a := p 0 Fin.elim0
  let b := dotProduct a u
  let c := dotProduct a v
  have eqh (x y : Vec n) (he : (dotProduct a x)^2 = (dotProduct a y)^2) :
      history p x 1 = history p y 1 := by
    change Fin.snoc (α := fun _ : Fin 1 => ℝ) Fin.elim0 ((dotProduct a x)^2) =
      Fin.snoc (α := fun _ : Fin 1 => ℝ) Fin.elim0 ((dotProduct a y)^2)
    rw [he]
  intro success
  by_cases hb : b = 0
  · have hh := success u (hU _ hu) 0 (hV _ V.zero_mem)
      (eqh _ _ (by change b^2 = _; simp [hb]))
    have h0 : u = 0 := by rcases hh with h | h <;> simpa using h
    exact huV (h0 ▸ V.zero_mem)
  by_cases hc : c = 0
  · have hh := success v (hV _ hv) 0 (hV _ V.zero_mem)
      (eqh _ _ (by change c^2 = _; simp [hc]))
    exact hnv (by rcases hh with h | h <;> simpa using h)
  have hh := success (c • u) (hU _ (U.smul_mem c hu)) (b • v) (hV _ (V.smul_mem b hv))
    (eqh _ _ (by simp only [dotProduct_smul, smul_eq_mul]; change (c*b)^2 = (b*c)^2; ring))
  have hmem : c • u ∈ V := by
    rcases hh with h | h
    · rw [h]; exact V.smul_mem _ hv
    · rw [h]; exact V.neg_mem (V.smul_mem _ hv)
  exact huV (by simpa [smul_smul, hc] using V.smul_mem c⁻¹ hmem)

/-- A finite union of lines containing two distinct lines needs exactly two queries. -/
theorem multiple_lines_budget_iff (V : ι → Submodule ℝ (Vec n))
    (hd : ∀ j, Module.finrank ℝ (V j) ≤ 1) {i j : ι}
    (hi : Module.finrank ℝ (V i) = 1) (hj : Module.finrank ℝ (V j) = 1) (hij : V i ≠ V j) :
    (∃ p, IdentifiesOn (InModel V) p k) ↔ 2 ≤ k := by
  constructor
  · rintro ⟨p,hp⟩
    by_contra! hk
    have hle : ¬ V i ≤ V j := fun h => hij (Submodule.eq_of_le_of_finrank_eq h (hi.trans hj.symm))
    obtain ⟨u, hu, hun⟩ := Set.not_subset.mp hle
    have hex : ∃ v ∈ V j, v ≠ (0 : Vec n) := by
      by_contra! hh
      have hb : V j = ⊥ := eq_bot_iff.mpr fun x hx => (Submodule.mem_bot ℝ).mpr (hh x hx)
      rw [hb, finrank_bot] at hj; omega
    obtain ⟨v,hv,hvn⟩ := hex
    exact two_directions_lower (V i) (V j) u v hu hun hv hvn (fun _ h => ⟨i,h⟩)
      (fun _ h => ⟨j,h⟩) p (fun x hx y hy h => hp x hx y hy (history_prefix p x y (by omega) h))
  · intro hk
    obtain ⟨p,_,hp⟩ := union_upper V hd
    exact ⟨p, fun x hx y hy h => hp x hx y hy (history_prefix p x y hk h)⟩

omit [Fintype ι] in
/-- A union consisting entirely of zero subspaces admits the zero-query policy. -/
theorem zero_union (V : ι → Submodule ℝ (Vec n)) (hd : ∀ j, Module.finrank ℝ (V j) = 0)
    (p : Policy n) : IdentifiesOn (InModel V) p 0 := by
  rintro x ⟨i,hi⟩ y ⟨j,hj⟩ _
  rw [Submodule.finrank_eq_zero.mp (hd i)] at hi
  rw [Submodule.finrank_eq_zero.mp (hd j)] at hj
  exact Or.inl (((Submodule.mem_bot ℝ).mp hi).trans ((Submodule.mem_bot ℝ).mp hj).symm)

/-- Unknown one-sparse support has sharp budget two as soon as there are two coordinates. -/
theorem one_sparse_budget_iff (hn : 2 ≤ n) :
    (∃ p : Policy n, IdentifiesOn (Sparse 1) p k) ↔ 2 ≤ k := by
  classical
  let i : Fin n := ⟨0, by omega⟩
  let j : Fin n := ⟨1, by omega⟩
  have hij : i ≠ j := by intro h; have hh := congrArg Fin.val h; norm_num [i,j] at hh
  let I : Supports n 1 := ⟨{i}, by simp⟩
  let J : Supports n 1 := ⟨{j}, by simp⟩
  let V := fun T : Supports n 1 => coordinatePlane T.val
  have hdiff : V I ≠ V J := by
    intro heq
    let w : Vec n := Pi.single i 1
    have hw : w ∈ V I := by
      intro t ht
      have hti : t ≠ i := by simpa [I] using ht
      simp [w, hti]
    rw [heq] at hw
    have hh := hw i (by simpa [J] using hij)
    simp [w] at hh
  have hmodel : Sparse 1 = InModel V := funext fun x => propext (sparse_iff_union x)
  rw [hmodel]
  apply multiple_lines_budget_iff V (fun T => (coordinatePlane_finrank _).trans_le T.property)
    (i := I) (j := J) _ _ hdiff
  · simp [V,I,coordinatePlane_finrank]
  · simp [V,J,coordinatePlane_finrank]

end
end AtlasWhitebox.SwiGLU.SubspaceAdaptivePhase
