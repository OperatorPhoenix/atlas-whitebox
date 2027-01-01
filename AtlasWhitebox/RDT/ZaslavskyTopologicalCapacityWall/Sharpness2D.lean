import Mathlib
import AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

/-!
# Zaslavsky 2-D Exact Sharpness Attainment (`1 + m + m (m - 1) / 2`)

Sub-module of `AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall` proving the exact 2-D closed form
`zaslavskySum m 2 = 1 + m + m * (m - 1) / 2` and sharp attainment via the parabola-tangent
arrangement `L_i(x, y) = 2 i x - y - i² = (x² - y) - (x - i)²` (Zaslavsky 1975).
-/

set_option autoImplicit false

namespace AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall

open scoped BigOperators
open Finset
open AtlasWhitebox.Superposition.TropicalPiecewiseLinearRegions

noncomputable section

section Zaslavsky2DSharpness

/-- Exact closed form for `d = 2`: `zaslavskySum m 2 = 1 + m + m * (m - 1) / 2`. -/
theorem zaslavskySum_two_eq (m : ℕ) :
    zaslavskySum m 2 = 1 + m + m * (m - 1) / 2 := by
  unfold zaslavskySum
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one]
  simp [Nat.choose_two_right]

/-- Monotonicity of `zaslavskySum m d` in the hyperplane count `m`. -/
theorem zaslavskySum_mono_left {k m : ℕ} (hkm : k ≤ m) (d : ℕ) :
    zaslavskySum k d ≤ zaslavskySum m d :=
  Finset.sum_le_sum fun j _ => Nat.choose_le_choose j hkm

/-- Parabola-tangent normal vector `w_i = (2 i, -1)` in `EuclideanSpace ℝ (Fin 2)`. -/
def parabolaTangentW (m : ℕ) (i : Fin m) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![2 * (i.val : ℝ), -1]

/-- Parabola-tangent bias `b_i = -i²` so `⟨w_i, (x, y)⟩ + b_i = (x² - y) - (x - i)²`. -/
def parabolaTangentB (m : ℕ) (i : Fin m) : ℝ :=
  -((i.val : ℝ) ^ 2)

/-- Exact parabola-tangent evaluation: `⟨w_i, (x, y)⟩ + b_i = (x² - y) - (x - i)²`. -/
theorem parabolaTangent_eval (m : ℕ) (i : Fin m) (x y : ℝ) :
    inner ℝ (parabolaTangentW m i) (WithLp.toLp 2 ![x, y]) + parabolaTangentB m i =
      (x ^ 2 - y) - (x - (i.val : ℝ)) ^ 2 := by
  unfold parabolaTangentW parabolaTangentB
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  ring

/-- Interval indicator sign pattern on `Fin m`: `true` iff `a ≤ i ≤ b`. -/
def intervalSign (m : ℕ) (a b : ℕ) : Fin m → Bool :=
  fun i => decide (a ≤ i.val ∧ i.val ≤ b)

/-- Empty sign pattern (`false` on every hyperplane). -/
def allFalseSign (m : ℕ) : Fin m → Bool :=
  fun _ => false

/-- Every nonempty interval `a ≤ b` is realized as a strict open chamber of the
parabola-tangent arrangement at `x = (a + b) / 2`, `y = x² - ((b - a) / 2 + 1/4)²`. -/
theorem parabolaTangent_realizes_interval (m : ℕ) {a b : ℕ} (hab : a ≤ b) :
    ∃ p : EuclideanSpace ℝ (Fin 2),
      RealizesSign (fun i => innerSL ℝ (parabolaTangentW m i)) (parabolaTangentB m)
        (intervalSign m a b) p := by
  let x : ℝ := ((a : ℝ) + (b : ℝ)) / 2
  let rad : ℝ := ((b : ℝ) - (a : ℝ)) / 2 + (1 / 4 : ℝ)
  let y : ℝ := x ^ 2 - rad ^ 2
  have hab_r : (a : ℝ) ≤ (b : ℝ) := by exact_mod_cast hab
  refine ⟨WithLp.toLp 2 ![x, y], fun i => ?_⟩
  have heval : inner ℝ (parabolaTangentW m i) (WithLp.toLp 2 ![x, y]) + parabolaTangentB m i =
      rad ^ 2 - (x - (i.val : ℝ)) ^ 2 := by
    rw [parabolaTangent_eval]; dsimp only [y]; ring
  simp only [ContinuousLinearMap.coe_coe, innerSL_apply_apply, heval, intervalSign]
  by_cases hmem : a ≤ i.val ∧ i.val ≤ b
  · rw [if_pos (decide_eq_true hmem)]
    have ha_r : (a : ℝ) ≤ (i.val : ℝ) := by exact_mod_cast hmem.1
    have hb_r : (i.val : ℝ) ≤ (b : ℝ) := by exact_mod_cast hmem.2
    have hdiff_lt : |x - (i.val : ℝ)| < rad := by
      dsimp only [x, rad]; rw [abs_lt]; constructor <;> linarith
    have := sq_lt_sq' (by linarith [abs_nonneg (x - (i.val : ℝ))]) hdiff_lt
    rw [sq_abs] at this; linarith
  · rw [if_neg (by simp [hmem])]
    have hrad_lt : rad < |x - (i.val : ℝ)| := by
      dsimp only [x, rad]
      rcases (by omega : i.val < a ∨ b < i.val) with hlt | hgt
      · have hle : (i.val : ℝ) + 1 ≤ (a : ℝ) := by exact_mod_cast hlt
        rw [abs_of_nonneg (by linarith)]; linarith
      · have hle : (b : ℝ) + 1 ≤ (i.val : ℝ) := by exact_mod_cast hgt
        rw [abs_of_nonpos (by linarith)]; linarith
    have := sq_lt_sq' (by dsimp only [rad]; linarith [abs_nonneg (x - (i.val : ℝ))]) hrad_lt
    rw [sq_abs] at this; linarith

/-- The empty sign pattern `allFalseSign m` is realized at `(0, 1)` (strictly above the parabola). -/
theorem parabolaTangent_realizes_empty (m : ℕ) :
    ∃ p : EuclideanSpace ℝ (Fin 2),
      RealizesSign (fun i => innerSL ℝ (parabolaTangentW m i)) (parabolaTangentB m)
        (allFalseSign m) p := by
  refine ⟨WithLp.toLp 2 ![(0 : ℝ), (1 : ℝ)], fun i => ?_⟩
  change if false then _ else inner ℝ (parabolaTangentW m i) (WithLp.toLp 2 ![0, 1]) +
    parabolaTangentB m i < 0
  rw [if_neg Bool.false_ne_true, parabolaTangent_eval]
  nlinarith [sq_nonneg ((0 : ℝ) - (i.val : ℝ))]

private theorem card_pairs_le (k : ℕ) :
    (Finset.univ.filter (fun p : Fin k × Fin k => p.1.val ≤ p.2.val)).card =
      k + k * (k - 1) / 2 := by
  have hsum : ∀ n : ℕ,
      (Finset.univ.filter (fun p : Fin n × Fin n => p.1.val ≤ p.2.val)).card =
        ∑ b : Fin n, (b.val + 1) := fun n => by
    have h1 : (Finset.univ.filter (fun p : Fin n × Fin n => p.1.val ≤ p.2.val)).card =
        (Finset.univ.sigma fun b : Fin n => Finset.univ.filter (fun a : Fin n => a.val ≤ b.val)).card :=
      Finset.card_bij (fun p _ => ⟨p.2, p.1⟩)
        (fun p hp => by simpa using (Finset.mem_filter.mp hp).2)
        (fun _ _ _ _ h => by simp only [Sigma.mk.inj_iff, heq_eq_eq] at h; exact Prod.ext h.2 h.1)
        (fun s hs => ⟨(s.2, s.1), Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using hs⟩, rfl⟩)
    rw [h1, Finset.card_sigma]
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [← Finset.card_range (b.val + 1)]
    exact Finset.card_bij (fun a _ => a.val)
      (fun a ha => Finset.mem_range.mpr (by have := (Finset.mem_filter.mp ha).2; omega))
      (fun _ _ _ _ h => Fin.ext h)
      (fun j hj => ⟨⟨j, by have := Finset.mem_range.mp hj; omega⟩,
        Finset.mem_filter.mpr ⟨Finset.mem_univ _, by have := Finset.mem_range.mp hj; dsimp; omega⟩, rfl⟩)
  rw [hsum k]
  induction k with
  | zero => simp
  | succ r ih =>
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel]
    rw [ih]
    cases r with
    | zero => simp
    | succ q =>
      have h2 : (q + 1 + 1) * (q + 1) = (q + 1) * q + 2 * (q + 1) := by ring
      rw [Nat.add_sub_cancel, h2, Nat.add_mul_div_left _ _ (by norm_num : 0 < 2)]
      omega

/-- **Exact 2-D Zaslavsky Sharpness Attainment (`R(m, 2) = 1 + m + m (m - 1) / 2`):**
the parabola-tangent arrangement in `EuclideanSpace ℝ (Fin 2)` realizes exact
`S.card = zaslavskySum m 2` strict open chambers for every `m : ℕ`. -/
theorem zaslavsky_2d_exact_attainment (m : ℕ) :
    ∃ (w : Fin m → EuclideanSpace ℝ (Fin 2)) (b : Fin m → ℝ) (S : Finset (Fin m → Bool)),
      (∀ σ ∈ S, ∃ p : EuclideanSpace ℝ (Fin 2), RealizesSign (fun i => innerSL ℝ (w i)) b σ p) ∧
      S.card = zaslavskySum m 2 ∧
      zaslavskySum m 2 = 1 + m + m * (m - 1) / 2 ∧
      ∀ S' : Finset (Fin m → Bool),
        (∀ σ ∈ S', ∃ p : EuclideanSpace ℝ (Fin 2), RealizesSign (fun i => innerSL ℝ (w i)) b σ p) →
        S'.card ≤ S.card := by
  let pairs : Finset (Fin m × Fin m) := Finset.univ.filter fun p => p.1.val ≤ p.2.val
  let S_int : Finset (Fin m → Bool) := pairs.image fun p => intervalSign m p.1.val p.2.val
  let S : Finset (Fin m → Bool) := insert (allFalseSign m) S_int
  have hnotmem : allFalseSign m ∉ S_int := by
    rintro hmem
    obtain ⟨⟨a, b⟩, hab, heq⟩ := Finset.mem_image.mp hmem
    have hAtA := congrFun heq a
    simp [intervalSign, allFalseSign, (Finset.mem_filter.mp hab).2] at hAtA
  have hinj : Set.InjOn (fun p : Fin m × Fin m => intervalSign m p.1.val p.2.val) pairs := by
    rintro ⟨a₁, b₁⟩ h1 ⟨a₂, b₂⟩ h2 heq
    have hle1 : a₁.val ≤ b₁.val := (Finset.mem_filter.mp h1).2
    have hle2 : a₂.val ≤ b₂.val := (Finset.mem_filter.mp h2).2
    have ha1 : a₂.val ≤ a₁.val ∧ a₁.val ≤ b₂.val := by simpa [intervalSign, hle1] using (congrFun heq a₁).symm
    have hb1 : a₂.val ≤ b₁.val ∧ b₁.val ≤ b₂.val := by simpa [intervalSign, hle1] using (congrFun heq b₁).symm
    have ha2 : a₁.val ≤ a₂.val ∧ a₂.val ≤ b₁.val := by simpa [intervalSign, hle2] using congrFun heq a₂
    have hb2 : a₁.val ≤ b₂.val ∧ b₂.val ≤ b₁.val := by simpa [intervalSign, hle2] using congrFun heq b₂
    exact Prod.ext (Fin.ext (Nat.le_antisymm ha2.1 ha1.1)) (Fin.ext (Nat.le_antisymm hb1.2 hb2.2))
  have hcard : S.card = zaslavskySum m 2 := by
    rw [Finset.card_insert_of_notMem hnotmem, Finset.card_image_of_injOn hinj, card_pairs_le m,
      zaslavskySum_two_eq]
    omega
  refine ⟨parabolaTangentW m, parabolaTangentB m, S, ?_, hcard, zaslavskySum_two_eq m, ?_⟩
  · intro σ hσ
    rcases Finset.mem_insert.mp hσ with rfl | hmem
    · exact parabolaTangent_realizes_empty m
    · obtain ⟨⟨a, b⟩, hab, rfl⟩ := Finset.mem_image.mp hmem
      exact parabolaTangent_realizes_interval m (Finset.mem_filter.mp hab).2
  · intro S' hS'
    rw [hcard]
    refine zaslavsky_inner_product_bound m 2 (by simp) (parabolaTangentW m) (parabolaTangentB m) S' ?_
    intro σ hσ; obtain ⟨p, hp⟩ := hS' σ hσ
    exact ⟨p, fun i => by simpa [RealizesSign] using hp i⟩

/-- **Unified 1-D & 2-D Exact Zaslavsky Sharpness Theorem:** -/
theorem zaslavsky_1d_and_2d_exact_sharpness (m : ℕ) :
    (∃ (L : Fin m → ℝ →ₗ[ℝ] ℝ) (b : Fin m → ℝ) (S : Finset (Fin m → Bool)),
      S.card = m + 1 ∧ ∀ σ ∈ S, ∃ x : ℝ, RealizesSign L b σ x) ∧
    (∃ (w : Fin m → EuclideanSpace ℝ (Fin 2)) (b : Fin m → ℝ) (S : Finset (Fin m → Bool)),
      S.card = 1 + m + m * (m - 1) / 2 ∧
      ∀ σ ∈ S, ∃ p : EuclideanSpace ℝ (Fin 2), RealizesSign (fun i => innerSL ℝ (w i)) b σ p) := by
  constructor
  · obtain ⟨L, b, S, hcard, hreal⟩ := zaslavsky_1d_tight_witness m
    have h1 : zaslavskySum m 1 = m + 1 := by
      unfold zaslavskySum; rw [Finset.sum_range_succ, Finset.sum_range_one]; simp; omega
    exact ⟨L, b, S, hcard.trans h1, hreal⟩
  · obtain ⟨w, b, S, hreal, hcard, h2, _⟩ := zaslavsky_2d_exact_attainment m
    exact ⟨w, b, S, hcard.trans h2, hreal⟩

end Zaslavsky2DSharpness

end

end AtlasWhitebox.RDT.ZaslavskyTopologicalCapacityWall
