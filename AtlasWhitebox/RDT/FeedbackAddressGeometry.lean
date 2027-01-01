import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.InnerProductSpace.Dual
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic

/-! # Dynamics of a consequence-conditioned rank-one write on decision addresses

The Wave 38 paid update acts on a linear response map. These laws concern that
specified normalized update. Observing its effects at a roster of addresses
gives a closed transition law for every subsequent write of the same kind.
-/

namespace AtlasWhitebox.RDT.FeedbackAddressGeometry

open scoped BigOperators MatrixOrder
open Matrix

section Writes

variable {E V I : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [AddCommGroup V] [Module ℝ V]

/-- Correct the prediction at the selected address by its residual. -/
noncomputable def paidWrite (M : E →ₗ[ℝ] V) (a : E) (y : V) : E →ₗ[ℝ] V :=
  M + (innerSL ℝ a).toLinearMap.smulRight ((inner ℝ a a)⁻¹ • (y - M a))

theorem paidWrite_apply (M : E →ₗ[ℝ] V) (a b : E) (y : V) :
    paidWrite M a y b = M b + (inner ℝ a b / inner ℝ a a) • (y - M a) := by
  simp [paidWrite, div_eq_mul_inv, smul_smul]

theorem paidWrite_hits_target (M : E →ₗ[ℝ] V) {a : E} (ha : a ≠ 0) (y : V) :
    paidWrite M a y a = y := by
  rw [paidWrite_apply, div_self (real_inner_self_pos.mpr ha).ne', one_smul]
  abel

/-- H i j measures the response at i to a unit prediction error paid at j. -/
noncomputable def transfer (a : I → E) (i j : I) : ℝ :=
  inner ℝ (a j) (a i) / inner ℝ (a j) (a j)

theorem write_history (a : I → E) (M : E →ₗ[ℝ] V) (ops : List (I × V)) :
    (fun i => (ops.foldl (fun N p => paidWrite N (a p.1) p.2) M) (a i)) =
      ops.foldl (fun f p i => f i + transfer a i p.1 • (p.2 - f p.1)) (fun i => M (a i)) := by
  induction ops generalizing M with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.foldl_cons]
    rw [ih]
    congr 1
    funext i
    exact paidWrite_apply M (a p.1) (a i) p.2

/-- The return map comes directly from the two paid writes on the coupling map. -/
theorem paid_pair_residual (M : E →ₗ[ℝ] V) (a b : E) (ha : a ≠ 0) (hb : b ≠ 0)
    (u v : V) :
    let N := paidWrite (paidWrite M a u) b v
    (u - N a, v - N b) =
      (-(inner ℝ b a / inner ℝ b b) •
        ((v - M b) - (inner ℝ a b / inner ℝ a a) • (u - M a)), 0) := by
  dsimp only
  rw [paidWrite_hits_target _ hb, sub_self, paidWrite_apply, paidWrite_hits_target _ ha,
    paidWrite_apply]
  simp only [smul_sub, smul_add, neg_smul]
  congr 1
  abel

/-- Intertwining persists when the next write is chosen from the current
observable response, including a request that pays no write. -/
theorem adaptive_history {X Y U A : Type*} (q : X → Y) (update : X → A → X)
    (reduced : Y → A → Y) (choose : U → Y → Option A)
    (h : ∀ x a, q (update x a) = reduced (q x) a) (x : X) (us : List U) :
    q (us.foldl (fun x u => (choose u (q x)).elim x (update x)) x) =
    us.foldl (fun y u => (choose u y).elim y (reduced y)) (q x) := by
  induction us generalizing x with
  | nil => rfl
  | cons u us ih =>
    simp only [List.foldl_cons]
    rw [ih]
    cases hs : choose u (q x) with
    | none => rfl
    | some a => simp [h]

/-- Exact closed-loop dynamics, specialized to the physical coupling matrix
and its declared decision-address readout. -/
theorem adaptive_paid_history {U : Type*} (a : I → E) (choose : U → (I → V) → Option (I × V))
    (M : E →ₗ[ℝ] V) (requests : List U) :
    let q := fun N : E →ₗ[ℝ] V => fun i => N (a i)
    let step := fun N (p : I × V) => paidWrite N (a p.1) p.2
    let readStep := fun (f : I → V) (p : I × V) i => f i + transfer a i p.1 • (p.2 - f p.1)
    q (requests.foldl (fun N u => (choose u (q N)).elim N (step N)) M) =
      requests.foldl (fun f u => (choose u f).elim f (readStep f)) (q M) := by
  intro q step readStep
  refine adaptive_history q step readStep choose ?_ M requests
  intro x p
  funext i
  exact paidWrite_apply x (a p.1) (a i) p.2

end Writes

theorem read_transfer {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {z : V} (hz : z ≠ 0) (t : ℝ) : inner ℝ z (t • z) / inner ℝ z z = t := by
  rw [real_inner_smul_right, mul_div_cancel_right₀ _ (real_inner_self_pos.mpr hz).ne']

/-- With one independently admissible nonzero excitation at each address, the
initial field and one-step observations identify the entire directed table. -/
theorem one_pulse_identifies_table {I V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (f : I → V) (H K : I → I → ℝ) {v : V} (hv : v ≠ 0) :
    (∀ i j, f i + H i j • ((f j + v) - f j) = f i + K i j • ((f j + v) - f j)) ↔ H = K := by
  constructor
  · intro h
    funext i j
    have he : H i j • v = K i j • v := by simpa using h i j
    calc
      H i j = inner ℝ v (H i j • v) / inner ℝ v v := (read_transfer hv _).symm
      _ = K i j := he ▸ read_transfer hv _
  · rintro rfl _ _
    rfl

/-- A table of measured transfer coefficients is realizable precisely when
the squared address lengths convert it to a positive semidefinite Gram matrix. -/
theorem gram_realizability {I : Type*} [Fintype I] [DecidableEq I]
    (H : Matrix I I ℝ) (d : I → ℝ) (hd : ∀ i, 0 < d i) (hh : ∀ i, H i i = 1) :
    (H * diagonal d).PosSemidef ↔ ∃ A : Matrix I I ℝ,
      (∀ j, ∑ k, A k j * A k j = d j) ∧ ∀ i j, H i j = (∑ k, A k i * A k j) / d j := by
  constructor
  · intro h
    obtain ⟨A, hA⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.mp h.nonneg
    have he (i j : I) : H i j * d j = ∑ k, A k i * A k j := by
      have hij := congrArg (fun B : Matrix I I ℝ => B i j) hA
      change (H * diagonal d) i j = (star A * A) i j at hij
      rw [Matrix.mul_diagonal] at hij
      simpa [Matrix.star_eq_conjTranspose, Matrix.mul_apply] using hij
    refine ⟨A, fun j => ?_, fun i j => (eq_div_iff (hd j).ne').2 (he i j)⟩
    rw [← he, hh, one_mul]
  · rintro ⟨A, _, hA⟩
    have he : H * diagonal d = Aᴴ * A := by
      ext i j
      rw [Matrix.mul_diagonal]
      simpa [Matrix.mul_apply] using (eq_div_iff (hd j).ne').1 (hA i j)
    rw [he]
    exact posSemidef_conjTranspose_mul_self A

/-- Every coordinate realization has this same effective address rank. -/
theorem realized_address_rank {I J : Type*} [Fintype I] [Fintype J] [DecidableEq I]
    (H : Matrix I I ℝ) (d : I → ℝ) (A : Matrix J I ℝ)
    (h : H * diagonal d = Aᵀ * A) :
    (H * diagonal d).rank = A.rank ∧ (H * diagonal d).rank ≤ Fintype.card J := by
  rw [h, Matrix.rank_transpose_mul_self]
  exact ⟨rfl, A.rank_le_card_height⟩

/-- Reciprocal observations fix relative squared lengths along any connected
chain of nonzero overlaps. Orthogonal components have no such edge. -/
theorem length_ratio_on_component {I : Type*} (H : I → I → ℝ)
    (d e : I → ℝ) (hd : ∀ i, d i ≠ 0)
    (hrd : ∀ i j, H i j * d j = H j i * d i)
    (hre : ∀ i j, H i j * e j = H j i * e i)
    {i j : I} (path : Relation.ReflTransGen (fun a b => H a b ≠ 0) i j) :
    e i / d i = e j / d j := by
  induction path with
  | refl => rfl
  | @tail b c _ edge ih =>
    apply ih.trans
    apply (div_eq_div_iff (hd b) (hd c)).2
    apply mul_left_cancel₀ edge
    calc
      H b c * (e b * d c) = (H b c * d c) * e b := by ring
      _ = (H c b * d b) * e b := by rw [hrd]
      _ = (H c b * e b) * d b := by ring
      _ = (H b c * e c) * d b := by rw [hre b c]
      _ = H b c * (e c * d b) := by ring

/-- Once the second address was just corrected, each full first/second pair
multiplies the remaining error by the product of the directional transfers. -/
theorem paired_history {V : Type*} [AddCommGroup V] [Module ℝ V]
    (a b : ℝ) (z : V) (n : ℕ) :
    ((fun x : V × V => (-b • (x.2 - a • x.1), (0 : V)))^[n] (z, 0)) =
      ((a*b)^n • z, 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Function.iterate_succ_apply', ih]
    simp [smul_smul, pow_succ, mul_comm, mul_left_comm, mul_assoc]

end AtlasWhitebox.RDT.FeedbackAddressGeometry
