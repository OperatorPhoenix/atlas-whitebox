import AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval

/-!
# Sharp adaptive recovery for a real tied GLU neuron

A policy chooses a real probe from the preceding exact scalar antipodal reads. A coordinate
pass followed by a magnitude-dependent sign probe recovers the weights up to global sign.
For n≥2 every n-query policy confounds two different effective quadratic matrices.
-/

namespace AtlasWhitebox.SwiGLU.AdaptiveRankOnePhase

open Matrix AtlasWhitebox.SwiGLU.RankOnePhaseRetrieval

noncomputable section

variable {n k : ℕ}

/-- The query at round k can use exactly its k preceding scalar readings. -/
abbrev Policy (n : ℕ) := (k : ℕ) → (Fin k → ℝ) → Fin n → ℝ

/-- The transcript is the ordered vector of squared real projections. -/
def history (p : Policy n) (w : Fin n → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (history p w k) ((dotProduct (p k (history p w k)) w)^2)

/-- Any two candidate weights with the same complete transcript differ only in global sign. -/
def Identifies (p : Policy n) (k : ℕ) : Prop :=
  ∀ w v, history p w k = history p v k → w = v ∨ w = -v

private theorem prefix_eq (p : Policy n) (w v : Fin n → ℝ) {a b : ℕ} (hab : a ≤ b)
    (h : history p w b = history p v b) : history p w a = history p v a := by
  induction b with
  | zero => have := Nat.eq_zero_of_le_zero hab; subst a; exact h
  | succ b ih =>
    rcases Nat.eq_or_lt_of_le hab with rfl | hlt
    · exact h
    · apply ih (Nat.le_of_lt_succ hlt)
      exact funext fun i => by simpa only [history, Fin.snoc_castSucc] using congrFun h i.castSucc

private def digit (a : ℝ) : ℤ := if a < 0 then -1 else if a = 0 then 0 else 1

private theorem digit_bounds (a : ℝ) : -1 ≤ digit a ∧ digit a ≤ 1 := by
  unfold digit
  split_ifs <;> decide

private theorem digit_reconstruct (a : ℝ) : (digit a : ℝ) * |a| = a := by
  rcases lt_trichotomy a 0 with h | rfl | h
  · simp [digit, h, abs_of_neg h]
  · simp [digit]
  · simp [digit, h.not_gt, h.ne', abs_of_pos h]

private theorem digit_neg (a : ℝ) : digit (-a) = -digit a := by
  rcases lt_trichotomy a 0 with h | rfl | h
  · simp [digit, h, h.ne, h.not_gt]
  · simp [digit]
  · simp [digit, h, h.not_gt, h.ne']

private def code (d : Fin n → ℤ) : ℤ := ∑ j, 3 ^ j.val * d j

private theorem code_succ (d : Fin (n+1) → ℤ) : code d = d 0 + 3 * code (fun i => d i.succ) := by
  rw [code, Fin.sum_univ_succ, code, Finset.mul_sum]
  simp only [Fin.val_zero, pow_zero, one_mul, Fin.val_succ, pow_succ]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

private theorem code_injective (d e : Fin n → ℤ)
    (hd : ∀ i, -1 ≤ d i ∧ d i ≤ 1) (he : ∀ i, -1 ≤ e i ∧ e i ≤ 1)
    (h : code d = code e) : d = e := by
  induction n with
  | zero => exact Subsingleton.elim _ _
  | succ n ih =>
    rw [code_succ, code_succ] at h
    have hhead : d 0 = e 0 := by have := hd 0; have := he 0; omega
    have htail := ih (fun i => d i.succ) (fun i => e i.succ)
      (fun i => hd i.succ) (fun i => he i.succ) (by omega)
    exact funext (Fin.cases hhead fun i => congrFun htail i)

private theorem code_neg (d : Fin n → ℤ) : code (fun i => -d i) = -code d := by
  simp [code]

/-- Divide each radix weight by its measured coordinate magnitude. Division by zero gives zero. -/
def radixProbe (s : Fin n → ℝ) (i : Fin n) : ℝ := 3 ^ i.val / Real.sqrt (s i)

private theorem radix_dot (w : Fin n → ℝ) :
    dotProduct (radixProbe (fun i => (w i)^2)) w = (code (fun i => digit (w i)) : ℝ) := by
  simp only [dotProduct, code, Int.cast_sum, Int.cast_mul, Int.cast_pow, Int.cast_ofNat]
  apply Finset.sum_congr rfl
  intro i _
  rw [radixProbe, Real.sqrt_sq_eq_abs]
  by_cases hw : w i = 0
  · simp [hw, digit]
  · have hpos := abs_ne_zero.mpr hw
    field_simp [hpos]
    have hrec := digit_reconstruct (w i)
    linear_combination -hrec

/-- Rescale the final probe by a known positive factor. Its sup norm is less than one. -/
def signProbe (s : Fin n → ℝ) : Fin n → ℝ := (1 + ‖radixProbe s‖)⁻¹ • radixProbe s

theorem signProbe_norm_lt_one (s : Fin n → ℝ) : ‖signProbe s‖ < 1 := by
  have hp : 0 < 1 + ‖radixProbe s‖ := by positivity
  rw [signProbe, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hp), inv_mul_eq_div]
  exact (div_lt_one hp).mpr (by linarith)

/-- Equality of coordinate squares and of the one extra intensity identifies the sign orbit. -/
theorem sign_probe_identifies (w v : Fin n → ℝ) (hmag : ∀ i, (w i)^2 = (v i)^2)
    (hr : (dotProduct (signProbe (fun i => (w i)^2)) w)^2 =
      (dotProduct (signProbe (fun i => (v i)^2)) v)^2) : w = v ∨ w = -v := by
  have hvec : (fun i => (w i)^2) = (fun i => (v i)^2) := funext hmag
  simp only [signProbe, smul_dotProduct, smul_eq_mul, mul_pow, radix_dot] at hr
  rw [hvec] at hr
  have hp : (1 + ‖radixProbe (fun i => (v i)^2)‖)⁻¹ ^ 2 ≠ 0 := by positivity
  have he := sq_eq_sq_iff_eq_or_eq_neg.mp (mul_left_cancel₀ hp hr)
  have hsame (a b : Fin n → ℝ) (habs : ∀ i, |a i| = |b i|)
      (hc : code (fun i => digit (a i)) = code (fun i => digit (b i))) : a = b := by
    have hd := code_injective _ _ (fun i => digit_bounds (a i)) (fun i => digit_bounds (b i)) hc
    funext i
    rw [← digit_reconstruct (a i), ← digit_reconstruct (b i), habs i, congrFun hd i]
  have habs (i : Fin n) := (sq_eq_sq_iff_abs_eq_abs _ _).mp (hmag i)
  rcases he with h | h
  · left
    apply hsame w v habs
    exact_mod_cast h
  · right
    apply hsame w (-v) (fun i => by simpa using habs i)
    simp only [Pi.neg_apply, digit_neg, code_neg]
    exact_mod_cast h

/-- Standard coordinate probes followed by the normalized radix sign probe. -/
def coordinatePolicy (n : ℕ) : Policy n := fun k h =>
  if hk : k < n then Pi.single ⟨k, hk⟩ 1
  else if heq : k = n then signProbe (fun i => h (Fin.cast heq.symm i)) else 0

/-- Every coefficient of every query is in the unit interval in absolute value, for all histories. -/
theorem coordinatePolicy_norm_le_one (h : Fin k → ℝ) : ‖coordinatePolicy n k h‖ ≤ 1 := by
  unfold coordinatePolicy
  split
  · apply (pi_norm_le_iff_of_nonneg zero_le_one).mpr
    intro i
    simp only [Pi.single_apply]
    split <;> simp
  · split
    · exact (signProbe_norm_lt_one _).le
    · simp

private theorem coordinate_prefix (w : Fin n → ℝ) (hk : k ≤ n) (i : Fin k) :
    history (coordinatePolicy n) w k i = (w ⟨i.val, lt_of_lt_of_le i.isLt hk⟩)^2 := by
  induction k with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [history, coordinatePolicy, show k < n by omega, single_dotProduct]
    · simpa only [history, Fin.snoc_castSucc, Fin.val_castSucc] using ih (by omega) j

theorem coordinate_policy_identifies : Identifies (coordinatePolicy n) (n+1) := by
  intro w v h
  have hw : history (coordinatePolicy n) w n = fun i => (w i)^2 :=
    funext fun i => coordinate_prefix w le_rfl i
  have hv : history (coordinatePolicy n) v n = fun i => (v i)^2 :=
    funext fun i => coordinate_prefix v le_rfl i
  have hpre := prefix_eq _ _ _ (Nat.le_succ n) h
  rw [hw, hv] at hpre
  apply sign_probe_identifies w v (congrFun hpre)
  simpa [history, coordinatePolicy, hw, hv] using congrFun h (Fin.last n)

private theorem history_eq_of_path (p : Policy n) (x y : Fin n → ℝ) (k : ℕ)
    (heq : ∀ j < k, (dotProduct (p j (history p x j)) x)^2 =
      (dotProduct (p j (history p x j)) y)^2) : history p x k = history p y k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hpre := ih fun j hj => heq j (Nat.lt_trans hj (Nat.lt_succ_self k))
    rw [history, history, ← hpre, heq k (Nat.lt_succ_self k)]

private theorem short_linear_null {r : ℕ} (rows : Fin r → Fin n → ℝ) (hr : r < n) :
    ∃ u : Fin n → ℝ, u ≠ 0 ∧ ∀ i, dotProduct (rows i) u = 0 := by
  let A := LinearMap.pi fun i => dotProductEquiv ℝ (Fin n) (rows i)
  by_contra! h
  have hinj : Function.Injective A := by
    intro u v huv
    by_contra hne
    obtain ⟨i, hi⟩ := h (u-v) (sub_ne_zero.mpr hne)
    exact hi (by rw [dotProduct_sub]; exact sub_eq_zero.mpr (congrFun huv i))
  have hd := LinearMap.finrank_le_finrank_of_injective hinj
  simp [Module.finrank_fintype_fun_eq_card] at hd
  omega

private theorem line_square_collision (a b : ℝ) :
    ∃ s t : ℝ, s ≠ t ∧ (a + s*b)^2 = (a+t*b)^2 := by
  by_cases hb : b = 0
  · exact ⟨0, 1, by norm_num, by simp [hb]⟩
  · refine ⟨-a/b-1, -a/b+1, by linarith, ?_⟩
    apply sq_eq_sq_iff_eq_or_eq_neg.mpr
    right
    field_simp
    ring

private theorem dimension_query_collision (d : ℕ) (p : Policy (d+2)) :
    ∃ w v, w ≠ 0 ∧ v ≠ 0 ∧ history p w (d+2) = history p v (d+2) ∧ w ≠ v ∧ w ≠ -v := by
  let first := p 0 (history p (0 : Fin (d+2) → ℝ) 0)
  by_cases h0 : first = 0
  · let rows := fun i : Fin (d+1) => p (i.val+1) (history p 0 (i.val+1))
    obtain ⟨u, hnu, hu⟩ := short_linear_null rows (by omega)
    have invis (s : ℝ) : history p 0 (d+2) = history p (s • u) (d+2) := by
      apply history_eq_of_path
      intro j hj
      cases j with
      | zero => change (dotProduct first 0)^2 = (dotProduct first (s • u))^2; simp [h0]
      | succ j =>
        have hrow : dotProduct (p (j+1) (history p 0 (j+1))) u = 0 := hu ⟨j, by omega⟩
        simp [dotProduct_smul, hrow]
    obtain ⟨i, hi⟩ : ∃ i, u i ≠ 0 := by
      by_contra! hall
      exact hnu (funext hall)
    refine ⟨u, (2 : ℝ) • u, hnu, smul_ne_zero (by norm_num) hnu, ?_, ?_, ?_⟩
    · simpa only [one_smul] using (invis 1).symm.trans (invis 2)
    all_goals
      intro h
      have hc := congrFun h i
      simp only [Pi.neg_apply, Pi.smul_apply, smul_eq_mul] at hc
      exact hi (by linarith)
  · let x := first
    have anchor : dotProduct first x ≠ 0 := fun h => h0 (dotProduct_self_eq_zero.mp h)
    let rows := fun i : Fin (d+1) => p i.val (history p x i.val)
    obtain ⟨u, hnu, hu⟩ := short_linear_null rows (by omega)
    obtain ⟨j, hj⟩ : ∃ j, u j ≠ 0 := by
      by_contra! hall
      exact hnu (funext hall)
    have hfixed (s : ℝ) : history p x (d+1) = history p (x + s • u) (d+1) := by
      apply history_eq_of_path
      intro i hi
      have hrow := hu ⟨i, hi⟩
      change dotProduct (p i (history p x i)) u = 0 at hrow
      simp [dotProduct_add, dotProduct_smul, hrow]
    let last := p (d+1) (history p x (d+1))
    let a := dotProduct last x
    let b := dotProduct last u
    obtain ⟨s, t, hst, hsq⟩ := line_square_collision a b
    have transcript (v : ℝ) : history p (x + v • u) (d+2) =
        Fin.snoc (history p x (d+1)) ((a+v*b)^2) := by
      rw [history, ← hfixed, dotProduct_add, dotProduct_smul]
      rfl
    have hu0 : dotProduct first u = 0 := hu 0
    have nz (v : ℝ) : x + v • u ≠ 0 := by
      intro h
      apply anchor
      simpa [dotProduct_add, dotProduct_smul, hu0] using congrArg (dotProduct first) h
    refine ⟨x + s • u, x + t • u, nz s, nz t, by rw [transcript, transcript, hsq], ?_, ?_⟩
    · intro heq
      have h := congrFun heq j
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_right_inj] at h
      exact hst (mul_right_cancel₀ hj h)
    · intro hneg
      have h := congrArg (dotProduct first) hneg
      simp only [dotProduct_add, dotProduct_smul, dotProduct_neg, hu0, smul_zero, add_zero] at h
      exact anchor (by linarith)

/-- Every deterministic n-query policy in dimension n≥2 fails on a pair outside one sign orbit. -/
theorem adaptive_n_queries_fail (hn : 2 ≤ n) (p : Policy n) :
    ∃ w v, w ≠ 0 ∧ v ≠ 0 ∧ history p w n = history p v n ∧ w ≠ v ∧ w ≠ -v := by
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hn
  rw [Nat.add_comm] at hd
  subst n
  exact dimension_query_collision d p

/-- Exact deterministic adaptive budget in dimension at least two. -/
theorem adaptive_budget_iff (hn : 2 ≤ n) :
    (∃ p : Policy n, Identifies p k) ↔ n+1 ≤ k := by
  constructor
  · rintro ⟨p, hp⟩
    by_contra! h
    obtain ⟨w, v, _, _, heq, hne, hneg⟩ := adaptive_n_queries_fail hn p
    exact (hp w v (prefix_eq p w v (by omega) heq)).elim hne hneg
  · intro hk
    exact ⟨coordinatePolicy n, fun w v heq => coordinate_policy_identifies w v
      (prefix_eq _ w v hk heq)⟩

theorem one_dimensional_budget_iff :
    (∃ p : Policy 1, Identifies p k) ↔ 1 ≤ k := by
  constructor
  · rintro ⟨p, hp⟩
    by_contra! h
    have hk : k = 0 := by omega
    subst k
    have h := hp 0 1 rfl
    rcases h with h | h <;> have bad := congrFun h 0 <;> norm_num at bad
  · intro hk
    let p : Policy 1 := fun _ _ => Pi.single 0 1
    refine ⟨p, fun w v h => ?_⟩
    have hp := congrFun (prefix_eq p w v hk h) (Fin.last 0)
    have hs : (w 0)^2 = (v 0)^2 := by
      simp only [history, Fin.snoc_last, p, single_dotProduct, one_mul] at hp
      exact hp
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp hs with h | h
    · left; funext i; simpa only [Subsingleton.elim i 0] using h
    · right; funext i; simpa only [Subsingleton.elim i 0, Pi.neg_apply] using h

open AtlasWhitebox.SwiGLU.SwiGLUEvenBilinear

/-- The squared-projection transcript is the actual forward transcript of the tied GLU. -/
def gluHistory (p : Policy n) (ψ : ℝ → ℝ) (w : Fin n → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (gluHistory p ψ w k) (tiedRead ψ w (p k (gluHistory p ψ w k)))

theorem gluHistory_eq_history (p : Policy n) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) (w : Fin n → ℝ)
    (k : ℕ) : gluHistory p ψ w k = history p w k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [gluHistory, history, ih, tied_read_eq_square hψ]

/-- Exact adaptive budget for recovering the effective matrix from actual GLU evaluations. -/
theorem adaptive_tied_glu_budget_iff (hn : 2 ≤ n) {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    (∃ p : Policy n, ∀ w v, gluHistory p ψ w k = gluHistory p ψ v k →
      vecMulVec w w = vecMulVec v v) ↔ n+1 ≤ k := by
  simpa only [gluHistory_eq_history _ hψ, rank_one_eq_iff_sign, Identifies] using
    (adaptive_budget_iff (k := k) hn)

end

end AtlasWhitebox.SwiGLU.AdaptiveRankOnePhase
