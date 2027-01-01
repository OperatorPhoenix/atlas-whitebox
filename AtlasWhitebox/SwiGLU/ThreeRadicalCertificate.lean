import Mathlib.Algebra.QuadraticAlgebra.Basic
import Mathlib.Algebra.MvPolynomial.Eval
import Mathlib

/-!
# Certifying a polynomial at real square roots with a splitting prime

Eliminating one root replaces the polynomial with its norm in the free algebra
of pairs R[T]/(T²-a) over the remaining polynomial ring. After any specialization,
this norm is the product of the evaluations at both signs. Iterating to zero
variables leaves an integer. The proof uses no independence of square classes.
-/

namespace AtlasWhitebox.SwiGLU.ThreeRadicalCertificate

open MvPolynomial

private abbrev Poly (n : ℕ) := MvPolynomial (Fin n) ℤ
private abbrev ev {K : Type*} [CommRing K] {n : ℕ} (x : Fin n → K) :=
  eval₂Hom (Int.castRingHom K) x

private def rootEval {R K : Type*} [CommRing R] [CommRing K] {a : R} (f : R →+* K)
    (r : K) (hr : r^2 = f a) : QuadraticAlgebra R a 0 →+* K where
  toFun z := f z.re + f z.im * r
  map_zero' := by simp
  map_one' := by change f 1 + f 0 * r = 1; simp
  map_add' z w := by simp; ring
  map_mul' z w := by simp [← hr]; ring

private theorem root_norm {R K : Type*} [CommRing R] [CommRing K] {a : R} (f : R →+* K)
    (r : K) (hr : r^2 = f a) (z : QuadraticAlgebra R a 0) :
    f z.norm = rootEval f r hr z * rootEval f (-r) (by simpa using hr) z := by
  simp [QuadraticAlgebra.norm_def, rootEval, ← hr]
  ring

private abbrev Adjoined (n : ℕ) (a : ℤ) := QuadraticAlgebra (Poly n) (a : Poly n) 0

private noncomputable def adjoinedVars {n : ℕ} (a : ℤ) : Fin (n+1) → Adjoined n a :=
  Fin.cases ⟨0, 1⟩ (fun i => ⟨X i, 0⟩)

private noncomputable def removeRoot {n : ℕ} (P : Poly (n+1)) (a : ℤ) : Poly n :=
  (ev (adjoinedVars a) P).norm

private theorem evaluate_adjoined {n : ℕ} (P : Poly (n+1)) (a : ℤ) {K : Type*} [CommRing K]
    (x : Fin n → K) (r : K) (hr : r^2 = (a : K)) :
    rootEval (ev x) r (by simpa using hr) (ev (adjoinedVars a) P) = ev (Fin.cases r x) P := by
  rw [MvPolynomial.map_eval₂Hom]
  apply MvPolynomial.eval₂Hom_congr _ _ rfl
  · exact Subsingleton.elim _ _
  · funext i
    refine Fin.cases ?_ (fun j => ?_) i <;> simp [adjoinedVars, rootEval, ev]

/-- Eliminating one square root multiplies the two possible evaluations over every
commutative target ring in which the radicand has a root. -/
private theorem evaluate_removeRoot {n : ℕ} (P : Poly (n+1)) (a : ℤ) {K : Type*} [CommRing K]
    (x : Fin n → K) (r : K) (hr : r^2 = (a : K)) :
    ev x (removeRoot P a) = ev (Fin.cases r x) P * ev (Fin.cases (-r) x) P := by
  unfold removeRoot
  rw [root_norm (ev x) r (by simpa using hr), evaluate_adjoined P a x r hr,
    evaluate_adjoined P a x (-r) (by simpa using hr)]

private theorem cast_constant_polynomial {K : Type*} [CommRing K] (P : Poly 0) (x : Fin 0 → K) :
    ((ev (Fin.elim0 : Fin 0 → ℤ) P : ℤ) : K) = ev x P := by
  change (Int.castRingHom K) (ev _ P) = _
  rw [MvPolynomial.map_eval₂Hom]
  apply MvPolynomial.eval₂Hom_congr _ _ rfl
  · exact Subsingleton.elim _ _
  · exact Subsingleton.elim _ _

/-- A nonzero evaluation at every residue sign forces a nonzero evaluation at every real
tuple with the indicated squares, for any finite number of integer radicands. -/
theorem all_signs_certificate {n : ℕ} (P : MvPolynomial (Fin n) ℤ) (a : Fin n → ℤ)
    {p : ℕ} [Fact p.Prime] (s : Fin n → ZMod p) (x : Fin n → ℝ)
    (hs : ∀ i, s i ^ 2 = (a i : ZMod p)) (hx : ∀ i, x i ^ 2 = (a i : ℝ))
    (h : ∀ b : Fin n → Bool, eval₂Hom (Int.castRingHom (ZMod p))
      (fun i => if b i then s i else -s i) P ≠ 0) :
    eval₂Hom (Int.castRingHom ℝ) x P ≠ 0 := by
  induction n with
  | zero =>
    let z : ℤ := ev (Fin.elim0 : Fin 0 → ℤ) P
    have hmod : (z : ZMod p) ≠ 0 := by
      rw [show (z : ZMod p) = _ from cast_constant_polynomial P (fun i => if true then s i else -s i)]
      exact h (fun _ => true)
    rw [← cast_constant_polynomial P x]
    exact_mod_cast (fun hz : z = 0 => hmod (by simp [hz]))
  | succ n ih =>
    let y := fun i : Fin n => x i.succ
    let t := fun i : Fin n => s i.succ
    let c := fun i : Fin n => a i.succ
    let Q := removeRoot P (a 0)
    have hmod (b : Fin n → Bool) : ev (fun i => if b i then t i else -t i) Q ≠ 0 := by
      rw [show Q = removeRoot P (a 0) from rfl, evaluate_removeRoot _ _ _ (s 0) (hs 0)]
      apply mul_ne_zero
      · convert h (Fin.cases true b) using 2
        apply congrArg (eval₂Hom (Int.castRingHom (ZMod p)))
        funext i
        exact Fin.cases (by simp) (fun j => by simp [t]) i
      · convert h (Fin.cases false b) using 2
        apply congrArg (eval₂Hom (Int.castRingHom (ZMod p)))
        funext i
        exact Fin.cases (by simp) (fun j => by simp [t]) i
    have hn : ev y Q ≠ 0 := ih Q c t y (fun i => hs i.succ) (fun i => hx i.succ) hmod
    have hsplit := evaluate_removeRoot P (a 0) y (x 0) (hx 0)
    change ev y Q = _ at hsplit
    have hfirst : ev (Fin.cases (x 0) y) P ≠ 0 := left_ne_zero_of_mul (hsplit ▸ hn)
    have hxy : Fin.cases (x 0) y = x := funext (fun i => Fin.cases rfl (fun _ => rfl) i)
    simpa only [hxy] using hfirst

/-- Three radicands give the eight residue sign evaluations used for a fixed
minor of three stacked token-moment matrices. -/
theorem three_radical_certificate (P : MvPolynomial (Fin 3) ℤ) (a : Fin 3 → ℤ)
    {p : ℕ} [Fact p.Prime] (s : Fin 3 → ZMod p) (x : Fin 3 → ℝ)
    (hs : ∀ i, s i ^ 2 = (a i : ZMod p)) (hx : ∀ i, x i ^ 2 = (a i : ℝ))
    (h : ∀ b : Fin 3 → Bool, eval₂Hom (Int.castRingHom (ZMod p))
      (fun i => if b i then s i else -s i) P ≠ 0) :
    eval₂Hom (Int.castRingHom ℝ) x P ≠ 0 :=
  all_signs_certificate P a s x hs hx h

/-- Clearing the denominator of a radicand u/v replaces its root r by v*r and
the radicand by u*v. The same lemma checks the real and modular specializations. -/
theorem clear_radicand {K : Type*} [Field K] (u v r : K) (hv : v ≠ 0)
    (hr : r^2 = u / v) : (v * r)^2 = u * v := by
  rw [mul_pow, hr]
  field_simp

/-- A common square minor can be formed before or after specialization. All sign
choices refer to the same rows and columns of the integer polynomial matrix. -/
theorem fixed_minor_certificate {n m p : ℕ} [Fact p.Prime]
    (A : Matrix (Fin m) (Fin m) (MvPolynomial (Fin n) ℤ))
    (a : Fin n → ℤ) (s : Fin n → ZMod p) (x : Fin n → ℝ)
    (hs : ∀ i, s i ^ 2 = (a i : ZMod p)) (hx : ∀ i, x i ^ 2 = (a i : ℝ))
    (h : ∀ b : Fin n → Bool, ((eval₂Hom (Int.castRingHom (ZMod p))
      (fun i => if b i then s i else -s i)).mapMatrix A).det ≠ 0) :
    ((eval₂Hom (Int.castRingHom ℝ) x).mapMatrix A).det ≠ 0 := by
  rw [← RingHom.map_det]
  apply all_signs_certificate A.det a s x hs hx
  intro b
  rw [RingHom.map_det]
  exact h b

/-- Inconsistent signs of equal radicals can make a single residue test pass while
the same integer polynomial X₀−X₁ is zero at the chosen positive real roots. -/
theorem one_sign_counterexample :
    (3 : ZMod 7)^2 = 2 ∧ (-3 : ZMod 7)^2 = 2 ∧
    (3 : ZMod 7) - (-3) ≠ 0 ∧ Real.sqrt 2 - Real.sqrt 2 = 0 := by
  exact ⟨by decide, by decide, by decide, sub_self _⟩

end AtlasWhitebox.SwiGLU.ThreeRadicalCertificate
