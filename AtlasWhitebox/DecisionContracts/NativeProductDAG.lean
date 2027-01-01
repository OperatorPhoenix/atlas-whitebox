import AtlasWhitebox.DecisionContracts.OversightGateSources
import AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry.SoftmaxLipschitz

/-!
# Native product gates and shared-register four-forward source accounts

A finite straight-line program appends affine/elementwise gates and binary
products, keeping all previous registers. This represents fanout without
unrolling paths. The declared read has a signed source at each generating
instruction. Product sources resolve the two crossed operand roles.
-/

namespace AtlasWhitebox.DecisionContracts.NativeProductDAG

open OversightGateSources
open AtlasWhitebox.Attention.AttentionSoftmaxPolytopeGeometry
open scoped BigOperators

noncomputable section

def delta (x : Cross ℝ) := (x.task1 - x.base1) - (x.task0 - x.base0)
def mean (x : Cross ℝ) := (x.base0 + x.task0 + x.base1 + x.task1) / 4
def contextChange (x : Cross ℝ) := ((x.base1 + x.task1) - (x.base0 + x.task0)) / 2
def taskChange (x : Cross ℝ) := ((x.task1 - x.base1) + (x.task0 - x.base0)) / 2
def times (x y : Cross ℝ) : Cross ℝ :=
  ⟨x.base0*y.base0, x.task0*y.task0, x.base1*y.base1, x.task1*y.task1⟩

theorem product_source_identity (x y : Cross ℝ) :
    delta (times x y) = mean y * delta x + mean x * delta y +
      (contextChange x * taskChange y + contextChange y * taskChange x) := by
  simp only [delta, times, mean, contextChange, taskChange]
  ring

def coord {n : ℕ} (q : Cross (Fin n → ℝ)) (i : Fin n) : Cross ℝ := q.map (fun x => x i)

/-- The already normalized attention weights and projected values at four runs. -/
def mixingTerms {n : ℕ} (p v : Cross (Fin n → ℝ)) (j : Fin n) : ℝ :=
  let a := coord p j
  let b := coord v j
  mean b * delta a + mean a * delta b + (contextChange a * taskChange b + contextChange b * taskChange a)

theorem attention_mixing_identity {n : ℕ} (p v : Cross (Fin n → ℝ)) :
    delta ⟨readContrast p.base0 v.base0, readContrast p.task0 v.task0,
      readContrast p.base1 v.base1, readContrast p.task1 v.task1⟩ = ∑ j, mixingTerms p v j := by
  simp only [delta, readContrast]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => product_source_identity (coord p j) (coord v j)

/-- Each individual normalized attention mixing account survives an arbitrary
score shift per run at the selected query row. -/
theorem softmax_mixing_gauge {n : ℕ} (z v : Cross (Fin n → ℝ)) (g : Cross ℝ) (j : Fin n) :
    let shifted : Cross (Fin n → ℝ) := ⟨fun i => z.base0 i + g.base0, fun i => z.task0 i + g.task0,
      fun i => z.base1 i + g.base1, fun i => z.task1 i + g.task1⟩
    mixingTerms (shifted.map softmaxVec) v j = mixingTerms (z.map softmaxVec) v j := by
  simp only [Cross.map, softmaxVec_shift]

/-- The new register can use any older register, including the same one twice. -/
inductive Op (n : ℕ)
  | activation (L : Layer n 1)
  | product (left right : Fin n)

def Op.eval {n : ℕ} : Op n → (Fin n → ℝ) → ℝ
  | .activation L, x => L.forward x 0
  | .product a b, x => x a * x b

def Op.coefficient {n : ℕ} (op : Op n) (q : Cross (Fin n → ℝ)) (i : Fin n) : ℝ :=
  match op with
  | .activation L => L.pull q (fun _ => 1) 0 i
  | .product a b => (if i = a then mean (coord q b) else 0) + (if i = b then mean (coord q a) else 0)

def Op.formed {n : ℕ} (op : Op n) (q : Cross (Fin n → ℝ)) : ℝ :=
  match op with
  | .activation L => (L.site q (fun _ => 1) 0 0).contribution
  | .product a b => contextChange (coord q a) * taskChange (coord q b) +
      contextChange (coord q b) * taskChange (coord q a)

theorem Op.local_account {n : ℕ} (op : Op n) (q : Cross (Fin n → ℝ)) :
    delta (q.map op.eval) = readContrast (op.coefficient q) q.mixed + op.formed q := by
  cases op with
  | activation L =>
    simpa [Op.eval, Op.coefficient, Op.formed, delta, Cross.map, Cross.mixed, readContrast]
      using layer_source_identity L q (fun _ => 1) 0
  | product a b =>
    have h := product_source_identity (coord q a) (coord q b)
    simp only [readContrast, Op.coefficient, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, if_true]
    exact h

def Op.append {n : ℕ} (op : Op n) (x : Fin n → ℝ) : Fin (n+1) → ℝ := Fin.cons (op.eval x) x

def Op.pull {n : ℕ} (op : Op n) (q : Cross (Fin n → ℝ)) (r : Fin (n+1) → ℝ) (i : Fin n) : ℝ :=
  r i.succ + r 0 * op.coefficient q i

theorem Op.register_account {n : ℕ} (op : Op n) (q : Cross (Fin n → ℝ)) (r : Fin (n+1) → ℝ) :
    readContrast r ((q.map op.append).mixed) = readContrast (op.pull q r) q.mixed + r 0 * op.formed q := by
  unfold readContrast
  rw [Fin.sum_univ_succ]
  simp only [Cross.map, Cross.mixed, Op.append, Fin.cons_zero, Fin.cons_succ]
  change r 0 * delta (q.map op.eval) + ∑ i, r i.succ * q.mixed i =
    (∑ i, op.pull q r i * q.mixed i) + r 0 * op.formed q
  rw [op.local_account]
  simp only [readContrast, Op.pull, add_mul, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
  ring

inductive Program : ℕ → ℕ → Type
  | finish (n : ℕ) : Program n n
  | step {n m : ℕ} (op : Op n) (tail : Program (n+1) m) : Program n m

def Program.forward {n m : ℕ} : Program n m → (Fin n → ℝ) → Fin m → ℝ
  | .finish _, x => x
  | .step op tail, x => tail.forward (op.append x)

structure Record where
  instruction : ℕ
  source : ℝ

structure Account (n : ℕ) where
  inlet : Fin n → ℝ
  sites : List Record

def Program.audit {n m : ℕ} : Program n m → Cross (Fin n → ℝ) → (Fin m → ℝ) → ℕ → Account n
  | .finish _, _, r, _ => ⟨r, []⟩
  | .step op tail, q, r, k =>
    let next := tail.audit (q.map op.append) r (k+1)
    ⟨op.pull q next.inlet, ⟨k, next.inlet 0 * op.formed q⟩ :: next.sites⟩

/-- Exact terminal read for every finite straight-line circuit in these native
operations, with an arbitrary linear read of any live registers at termination. -/
theorem Program.audit_closes {n m : ℕ} (P : Program n m) (q : Cross (Fin n → ℝ)) (r : Fin m → ℝ) (k : ℕ) :
    readContrast r ((q.map P.forward).mixed) =
      readContrast (P.audit q r k).inlet q.mixed + ((P.audit q r k).sites.map Record.source).sum := by
  induction P generalizing k with
  | finish n => simp [Program.forward, Program.audit, Cross.map]
  | step op tail ih =>
    change readContrast r (((q.map op.append).map tail.forward).mixed) = _
    rw [ih (q.map op.append) r (k+1), op.register_account]
    exact add_assoc _ _ _

end
end AtlasWhitebox.DecisionContracts.NativeProductDAG
