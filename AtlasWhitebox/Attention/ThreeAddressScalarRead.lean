import AtlasWhitebox.Attention.AttentionIntrinsicGauge

/-! # Exact row identification by a three-address scalar attention write at a fixed bias -/

namespace AtlasWhitebox.Attention.ThreeAddressScalarRead

open Filter Topology
open scoped BigOperators
open AtlasWhitebox.Attention.AttentionIntrinsicGauge

noncomputable section

private def weight (s b : Fin 3 → ℝ) (t : ℝ) (j : Fin 3) := Real.exp (b j + t*s j)
private def num (s v b : Fin 3 → ℝ) (t : ℝ) := ∑ j, weight s b t j * v j
private def den (s b : Fin 3 → ℝ) (t : ℝ) := ∑ j, weight s b t j
private def pair (s v b : Fin 3 → ℝ) (h : ℝ) (i j : Fin 3) :=
  Real.exp (b i + b j) * (Real.exp (h*s j) - Real.exp (h*s i)) * (v j - v i)
private def diff (s v b : Fin 3 → ℝ) (h t : ℝ) :=
  pair s v b h 0 1 * Real.exp (t*(s 1-s 2)) + pair s v b h 0 2 +
    pair s v b h 1 2 * Real.exp (t*(s 1-s 0))

private theorem cross (s v b : Fin 3 → ℝ) (h t : ℝ) :
    num s v b (t+h)*den s b t - num s v b t*den s b (t+h) =
      Real.exp (t*(s 0+s 2))*diff s v b h t := by
  let w := weight s b t
  let e := fun i => Real.exp (h*s i)
  have wshift (i : Fin 3) : weight s b (t+h) i = w i * e i := by
    change Real.exp _ = Real.exp _ * Real.exp _
    rw [← Real.exp_add]
    congr 1; ring
  have wp (i j : Fin 3) : w i * w j =
      Real.exp (b i+b j) * Real.exp (t*(s i+s j)) := by
    change Real.exp _ * Real.exp _ = _
    rw [← Real.exp_add, ← Real.exp_add]
    congr 1; ring
  let term := fun i j => w i * w j * (e j-e i) * (v j-v i)
  have hp (i j : Fin 3) : term i j = Real.exp (t*(s i+s j)) * pair s v b h i j := by
    simp only [term, wp, pair, e]
    ring
  have ex (i j : Fin 3) : Real.exp (t*(s i+s j)) =
      Real.exp (t*(s 0+s 2)) * Real.exp (t*(s i+s j-(s 0+s 2))) := by
    rw [← Real.exp_add]
    congr 1; ring
  calc
    _ = term 0 1 + term 0 2 + term 1 2 := by
      simp only [num, den, Fin.sum_univ_three, wshift]
      change ((w 0*e 0*v 0+w 1*e 1*v 1+w 2*e 2*v 2)*(w 0+w 1+w 2) -
        (w 0*v 0+w 1*v 1+w 2*v 2)*(w 0*e 0+w 1*e 1+w 2*e 2)) = _
      dsimp only [term]
      ring
    _ = _ := by
      simp only [hp, diff]
      rw [ex 0 1, ex 1 2, show s 0+s 1-(s 0+s 2) = s 1-s 2 by ring,
        show s 1+s 2-(s 0+s 2) = s 1-s 0 by ring]
      ring

private theorem scalar_eq_iff (s v b : Fin 3 → ℝ) (h t : ℝ) :
    let A := rowSoftmax (fun (u : ℝ) j => b j+u*s j)
    (∑ j, A (t+h) j*v j) = (∑ j, A t j*v j) ↔ diff s v b h t = 0 := by
  intro A
  have read (u : ℝ) : (∑ j, A u j*v j) = num s v b u / den s b u := by
    unfold num
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    change weight s b u j / den s b u * v j = _
    ring
  have pos (u : ℝ) : 0 < den s b u := rowSoftmax_denom_pos (fun (u : ℝ) j => b j+u*s j) u
  rw [read, read, div_eq_div_iff (pos _).ne' (pos _).ne', ← sub_eq_zero, cross,
    mul_eq_zero, or_iff_right (Real.exp_pos _).ne']

private theorem row_inj (s b : Fin 3 → ℝ) (hs : s 0 < s 2) :
    Function.Injective (rowSoftmax (fun (t : ℝ) j => b j+t*s j)) := by
  let L := fun (t : ℝ) j => b j+t*s j
  intro t u eq
  have h (j : Fin 3) := congrArg Real.log (congrFun eq j)
  have h₀ := h 0
  have h₂ := h 2
  change Real.log (rowSoftmax L t 0) = Real.log (rowSoftmax L u 0) at h₀
  change Real.log (rowSoftmax L t 2) = Real.log (rowSoftmax L u 2) at h₂
  simp only [log_rowSoftmax] at h₀ h₂
  have e : (t-u)*(s 2-s 0) = 0 := by
    dsimp only [L] at h₀ h₂
    linear_combination h₂-h₀
  exact sub_eq_zero.mp ((mul_eq_zero.mp e).resolve_right (sub_ne_zero.mpr hs.ne'))

private theorem exp_decay_bot {k : ℝ} (hk : 0 < k) :
    Tendsto (fun t : ℝ => Real.exp (t*k)) atBot (𝓝 0) :=
  Real.tendsto_exp_atBot.comp ((tendsto_mul_const_atBot_of_pos hk).mpr tendsto_id)

private theorem exp_decay_top {k : ℝ} (hk : k < 0) :
    Tendsto (fun t : ℝ => Real.exp (t*k)) atTop (𝓝 0) :=
  Real.tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg hk)

private theorem tails_zero {A B C u v : ℝ} (hu : 0 < u) (hv : 0 < v) (hAC : A*C < 0) :
    ∃ t : ℝ, A*Real.exp (t*(-u)) + B + C*Real.exp (t*v) = 0 := by
  let g := fun t : ℝ => A*Real.exp (t*(-u)) + B + C*Real.exp (t*v)
  have cc : Continuous g := by dsimp [g]; fun_prop
  have neg_prod (t x : ℝ) : Real.exp (t*(-x)) * Real.exp (t*x) = 1 := by
    rw [← Real.exp_add, show t*(-x)+t*x = 0 by ring, Real.exp_zero]
  have hL : Tendsto (fun t => g t * Real.exp (t*u)) atBot (𝓝 A) := by
    have heq (t : ℝ) : g t * Real.exp (t*u) =
        A + B*Real.exp (t*u) + C*(Real.exp (t*v)*Real.exp (t*u)) := by
      dsimp only [g]
      linear_combination A * (neg_prod t u)
    simp_rw [heq]
    simpa using (tendsto_const_nhds.add ((exp_decay_bot hu).const_mul B)).add
      (((exp_decay_bot hv).mul (exp_decay_bot hu)).const_mul C)
  have hR : Tendsto (fun t => g t * Real.exp (t*(-v))) atTop (𝓝 C) := by
    have heq (t : ℝ) : g t * Real.exp (t*(-v)) =
        A*(Real.exp (t*(-u))*Real.exp (t*(-v))) + B*Real.exp (t*(-v)) + C := by
      dsimp only [g]
      linear_combination C * (neg_prod t v)
    simp_rw [heq]
    simpa using ((((exp_decay_top (neg_lt_zero.mpr hu)).mul
      (exp_decay_top (neg_lt_zero.mpr hv))).const_mul A).add
      ((exp_decay_top (neg_lt_zero.mpr hv)).const_mul B)).add tendsto_const_nhds
  have pos {l : Filter ℝ} [NeBot l] {k a : ℝ}
      (hg : Tendsto (fun t => g t * Real.exp (t*k)) l (𝓝 a)) (ha : 0 < a) :
      ∃ t, 0 ≤ g t := by
    obtain ⟨t, ht⟩ := (hg.eventually (eventually_gt_nhds ha)).exists
    exact ⟨t, (pos_of_mul_pos_left ht (Real.exp_pos _).le).le⟩
  have neg {l : Filter ℝ} [NeBot l] {k a : ℝ}
      (hg : Tendsto (fun t => g t * Real.exp (t*k)) l (𝓝 a)) (ha : a < 0) :
      ∃ t, g t ≤ 0 := by
    obtain ⟨t, ht⟩ := (hg.eventually (eventually_lt_nhds ha)).exists
    exact ⟨t, (neg_of_mul_neg_left ht (Real.exp_pos _).le).le⟩
  rcases mul_neg_iff.mp hAC with ⟨ha, hc⟩ | ⟨ha, hc⟩
  · exact mem_range_of_exists_le_of_exists_ge cc (neg hR hc) (pos hL ha)
  · exact mem_range_of_exists_le_of_exists_ge cc (neg hL ha) (pos hR hc)

private theorem pair_factor_positive (s b : Fin 3 → ℝ) {i j : Fin 3} {h : ℝ}
    (hi : s i < s j) (hh : 0 < h) :
    0 < Real.exp (b i+b j) * (Real.exp (h*s j)-Real.exp (h*s i)) :=
  mul_pos (Real.exp_pos _) (sub_pos.mpr (Real.exp_lt_exp.mpr (mul_lt_mul_of_pos_left hi hh)))

/-- At a strict middle extremum, every positive query separation has an alias at the
given, fixed biases. The two queries have different full attention rows. -/
theorem extremum_alias_at_every_step (s v b : Fin 3 → ℝ) (h01 : s 0 < s 1) (h12 : s 1 < s 2) :
    let A := rowSoftmax (fun (t : ℝ) j => b j+t*s j)
    let y := fun t : ℝ => ∑ j, A t j * v j
    (v 0 < v 1 ∧ v 2 < v 1 ∨ v 1 < v 0 ∧ v 1 < v 2) →
      ∀ h : ℝ, 0 < h → ∃ t : ℝ, y (t+h) = y t ∧ A (t+h) ≠ A t := by
  intro A y hv h hh
  have z : pair s v b h 0 1 * pair s v b h 1 2 < 0 := by
    have p := pair_factor_positive s b h01 hh
    have q := pair_factor_positive s b h12 hh
    unfold pair
    rcases hv with ⟨h₀, h₂⟩ | ⟨h₀, h₂⟩
    · exact mul_neg_of_pos_of_neg (mul_pos p (sub_pos.mpr h₀)) (mul_neg_of_pos_of_neg q (sub_neg.mpr h₂))
    · exact mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg p (sub_neg.mpr h₀)) (mul_pos q (sub_pos.mpr h₂))
  obtain ⟨t, ht⟩ := tails_zero (B := pair s v b h 0 2) (sub_pos.mpr h12) (sub_pos.mpr h01) z
  refine ⟨t, (scalar_eq_iff _ _ _ _ _).mpr ?_, fun eq => ?_⟩
  · simpa only [diff, neg_sub] using ht
  · have e := row_inj s b (h01.trans h12) eq
    linarith

/-- The regime where the fixed-bias scalar write identifies all native rows, including
ties at one end and constant-value degeneracy. -/
theorem identified_iff_monotone_nonconstant (s v b : Fin 3 → ℝ) (h01 : s 0 < s 1) (h12 : s 1 < s 2) :
    let A := rowSoftmax (fun (t : ℝ) j => b j+t*s j)
    let y := fun t : ℝ => ∑ j, A t j * v j
    (∀ t u, y t = y u → A t = A u) ↔ ((v 0 ≤ v 1 ∧ v 1 ≤ v 2 ∧ v 0 < v 2) ∨
      (v 2 ≤ v 1 ∧ v 1 ≤ v 0 ∧ v 2 < v 0)) := by
  intro A y
  constructor
  · intro identifies
    by_contra bad
    by_cases cst : v 0 = v 1 ∧ v 1 = v 2
    · have e : y (0+1) = y 0 := (scalar_eq_iff _ _ _ _ _).mpr (by simp [diff, pair, cst.1, cst.2])
      have eq := row_inj s b (h01.trans h12) (identifies _ _ e)
      norm_num at eq
    · have hx : v 0 < v 1 ∧ v 2 < v 1 ∨ v 1 < v 0 ∧ v 1 < v 2 := by grind
      obtain ⟨t, he, hn⟩ := extremum_alias_at_every_step s v b h01 h12 hx 1 zero_lt_one
      exact hn (identifies _ _ he)
  · intro order
    have distinct (t u : ℝ) (ht : t < u) : y u ≠ y t := by
      intro hy
      let h := u-t
      have hh : 0 < h := sub_pos.mpr ht
      have htu : t+h=u := by dsimp only [h]; ring
      have e := (scalar_eq_iff s v b h t).mp (by simpa only [htu] using hy)
      have p := pair_factor_positive s b h01 hh
      have q := pair_factor_positive s b (h01.trans h12) hh
      have r := pair_factor_positive s b h12 hh
      have ea := Real.exp_pos (t*(s 1-s 2))
      have ec := Real.exp_pos (t*(s 1-s 0))
      unfold diff pair at e
      rcases order with ⟨a, z, m⟩ | ⟨z, a, m⟩
      · have x := mul_nonneg (mul_nonneg p.le (sub_nonneg.mpr a)) ea.le
        have y₁ := mul_pos q (sub_pos.mpr m)
        have y₂ := mul_nonneg (mul_nonneg r.le (sub_nonneg.mpr z)) ec.le
        linarith
      · have x := mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos p.le (sub_nonpos.mpr a)) ea.le
        have y₁ := mul_neg_of_pos_of_neg q (sub_neg.mpr m)
        have y₂ := mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos r.le (sub_nonpos.mpr z)) ec.le
        linarith
    intro t u eq
    rcases lt_trichotomy t u with lt | rfl | gt
    · exact (distinct t u lt eq.symm).elim
    · rfl
    · exact (distinct u t gt eq).elim

end
end AtlasWhitebox.Attention.ThreeAddressScalarRead
