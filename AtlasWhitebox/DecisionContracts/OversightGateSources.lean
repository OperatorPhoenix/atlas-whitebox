import Mathlib

/-!
# Exact sites of a context-dependent task response

Four native forwards cross the same task change with two fixed contexts. For a
stored affine-and-elementwise network, signed internal site terms reconstruct
the mixed response of a declared output read. Each term separates change in a
gate's task secant from an interaction already present at its input.

Single-context secant attribution follows DeepLIFT's Rescale idea (Shrikumar,
Greenside and Kundaje, ICML 2017). This result compares two such secants and
uses coherent completion when one task interval has zero length. It diagnoses
computation on the four specified inputs. Oversight or intent is not inferred
from the numeric contrast.
-/

namespace AtlasWhitebox.DecisionContracts.OversightGateSources

open scoped BigOperators

noncomputable section

/-- Baseline task and changed task at each of two matched contexts. -/
structure Cross (α : Type*) where
  base0 : α
  task0 : α
  base1 : α
  task1 : α

def Cross.map {α β : Type*} (q : Cross α) (f : α → β) : Cross β :=
  ⟨f q.base0, f q.task0, f q.base1, f q.task1⟩

def Cross.mixed {n : ℕ} (q : Cross (Fin n → ℝ)) (i : Fin n) : ℝ :=
  (q.task1 i - q.base1 i) - (q.task0 i - q.base0 i)

/-- A zero local drive supplies no measured slope. In that context, reuse the
observed slope from the other context. If both drives vanish both slopes are zero. -/
def pairedSlope (drive change otherDrive otherChange : ℝ) : ℝ :=
  if drive = 0 then otherChange / otherDrive else change / drive

private theorem slope_contact {u v : ℝ} (u' v' : ℝ) (h : u = 0 → v = 0) :
    pairedSlope u v u' v' * u = v := by
  by_cases hu : u = 0
  · simp [pairedSlope, hu, h hu]
  · simp [pairedSlope, hu]

private theorem equal_slope_of_zero {u v s t : ℝ} (h : u = 0 ∨ s = 0) :
    pairedSlope u v s t = pairedSlope s t u v := by
  rcases h with hu | hs
  · subst u
    by_cases hz : s = 0 <;> simp [pairedSlope, hz]
  · subst s
    by_cases hz : u = 0 <;> simp [pairedSlope, hz]

/-- Stored-weight affine map followed by a coordinatewise scalar activation.
The activation can differ by coordinate. The bias may be nonzero. -/
structure Layer (m n : ℕ) where
  weight : Fin n → Fin m → ℝ
  bias : Fin n → ℝ
  activation : Fin n → ℝ → ℝ

def Layer.affine {m n : ℕ} (L : Layer m n) (x : Fin m → ℝ) (j : Fin n) : ℝ :=
  L.bias j + ∑ i, L.weight j i * x i

def Layer.forward {m n : ℕ} (L : Layer m n) (x : Fin m → ℝ) (j : Fin n) : ℝ :=
  L.activation j (L.affine x j)

/-- Native pre- and post-activation task changes, with signed downstream gain. -/
structure Site where
  depth : ℕ
  neuron : ℕ
  drive0 : ℝ
  drive1 : ℝ
  change0 : ℝ
  change1 : ℝ
  downstream : ℝ

def Site.slope0 (s : Site) : ℝ := pairedSlope s.drive0 s.change0 s.drive1 s.change1
def Site.slope1 (s : Site) : ℝ := pairedSlope s.drive1 s.change1 s.drive0 s.change0
def Site.meanSlope (s : Site) : ℝ := (s.slope0 + s.slope1) / 2

/-- Signed amount of this site's newly generated context-by-task interaction
which reaches the declared read through the averaged downstream secants. -/
def Site.contribution (s : Site) : ℝ :=
  s.downstream * (s.slope1 - s.slope0) * ((s.drive0 + s.drive1) / 2)

/-- Every reported nonzero source has two observed task drives, a change of
measured slope, a nonzero average task drive and a nonzero downstream gain. -/
theorem Site.nonzero_source {s : Site} (h : s.contribution ≠ 0) :
    s.drive0 ≠ 0 ∧ s.drive1 ≠ 0 ∧ s.slope1 ≠ s.slope0 ∧
      s.drive0 + s.drive1 ≠ 0 ∧ s.downstream ≠ 0 := by
  have hn : s.slope1 ≠ s.slope0 := fun he => h (by simp [Site.contribution, he])
  have hdrive : ¬ (s.drive0 = 0 ∨ s.drive1 = 0) :=
    fun he => hn (equal_slope_of_zero he).symm
  exact ⟨fun h => hdrive (.inl h), fun h => hdrive (.inr h), hn,
    fun he => h (by simp [Site.contribution, he]), fun he => h (by simp [Site.contribution, he])⟩

def Layer.site {m n : ℕ} (L : Layer m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (depth : ℕ) (j : Fin n) : Site :=
  ⟨depth, j, L.affine q.task0 j - L.affine q.base0 j, L.affine q.task1 j - L.affine q.base1 j,
   L.forward q.task0 j - L.forward q.base0 j, L.forward q.task1 j - L.forward q.base1 j, r j⟩

private theorem local_split {m n : ℕ} (L : Layer m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (d : ℕ) (j : Fin n) :
    let s := L.site q r d j
    s.downstream * (s.change1 - s.change0) =
      s.downstream * s.meanSlope * (s.drive1 - s.drive0) + s.contribution := by
  intro s
  have hc0 : s.drive0 = 0 → s.change0 = 0 := by
    intro h; exact sub_eq_zero.mpr (congrArg (L.activation j) (sub_eq_zero.mp h))
  have hc1 : s.drive1 = 0 → s.change1 = 0 := by
    intro h; exact sub_eq_zero.mpr (congrArg (L.activation j) (sub_eq_zero.mp h))
  have h0 : s.slope0 * s.drive0 = s.change0 := slope_contact _ _ hc0
  have h1 : s.slope1 * s.drive1 = s.change1 := slope_contact _ _ hc1
  unfold Site.meanSlope Site.contribution
  linear_combination s.downstream * h0 - s.downstream * h1

/-- Pull a linear output read through the mean of the two native task secants. -/
def Layer.pull {m n : ℕ} (L : Layer m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (d : ℕ) (i : Fin m) : ℝ :=
  ∑ j, r j * (L.site q r d j).meanSlope * L.weight j i

def readContrast {n : ℕ} (r x : Fin n → ℝ) : ℝ := ∑ i, r i * x i

private theorem mixed_affine {m n : ℕ} (L : Layer m n) (q : Cross (Fin m → ℝ)) (j : Fin n) :
    (L.affine q.task1 j - L.affine q.base1 j) - (L.affine q.task0 j - L.affine q.base0 j) =
      ∑ i, L.weight j i * q.mixed i := by
  simp only [Layer.affine, Cross.mixed, mul_sub, Finset.sum_sub_distrib]
  ring

/-- Exact four-forward local source plus transported upstream interaction. -/
theorem layer_source_identity {m n : ℕ} (L : Layer m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (d : ℕ) :
    readContrast r ((q.map L.forward).mixed) = readContrast (L.pull q r d) q.mixed +
      ∑ j, (L.site q r d j).contribution := by
  have hlocal j : r j * (q.map L.forward).mixed j =
      (r j * (L.site q r d j).meanSlope) * (∑ i, L.weight j i * q.mixed i) +
      (L.site q r d j).contribution := by
    rw [← mixed_affine]
    exact local_split L q r d j
  unfold readContrast
  rw [Finset.sum_congr rfl fun j _ => hlocal j, Finset.sum_add_distrib]
  congr 1
  simp only [Layer.pull, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]

/-- Arbitrary finite depth with independently chosen layer widths. -/
inductive Network : ℕ → ℕ → Type
  | finish (n : ℕ) : Network n n
  | layer {m k n : ℕ} (L : Layer m k) (tail : Network k n) : Network m n

def Network.forward {m n : ℕ} : Network m n → (Fin m → ℝ) → Fin n → ℝ
  | .finish _, x => x
  | .layer L tail, x => tail.forward (L.forward x)

structure Account (m : ℕ) where
  inletRead : Fin m → ℝ
  sites : List Site

/-- Execute four native forwards and propagate the selected logit contrast
backwards. Site records retain their exact layer and coordinate. -/
def Network.audit {m n : ℕ} : Network m n → Cross (Fin m → ℝ) → (Fin n → ℝ) → ℕ → Account m
  | .finish _, _, r, _ => ⟨r, []⟩
  | .layer L tail, q, r, d =>
    let next := tail.audit (q.map L.forward) r (d+1)
    ⟨L.pull q next.inletRead d, List.ofFn (L.site q next.inletRead d) ++ next.sites⟩

/-- The output interaction equals the signed sum of newly generated native
sources plus the transported interaction already present in the input design. -/
theorem Network.audit_closes {m n : ℕ} (net : Network m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (d : ℕ) :
    readContrast r ((q.map net.forward).mixed) =
      readContrast (net.audit q r d).inletRead q.mixed + ((net.audit q r d).sites.map Site.contribution).sum := by
  induction net generalizing d with
  | finish n => simp [Network.forward, Network.audit, Cross.map]
  | layer L tail ih =>
    let next := tail.audit (q.map L.forward) r (d+1)
    have htail := ih (q.map L.forward) r (d+1)
    change readContrast r (((q.map L.forward).map tail.forward).mixed) = _
    rw [htail]
    change readContrast next.inletRead ((q.map L.forward).mixed) + _ = _
    rw [layer_source_identity L q next.inletRead d]
    simp only [Network.audit, List.map_append, List.sum_append, List.map_ofFn, List.sum_ofFn]
    exact add_assoc _ _ _

private theorem zero_sites (ss : List Site) (h : ∀ s ∈ ss, s.contribution = 0) :
    (ss.map Site.contribution).sum = 0 := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp [h s (by simp), ih (fun t ht => h t (by simp [ht]))]

/-- Under additive matched inputs, a nonzero measured output interaction forces
a scored internal gate with both task secants observed and different. Signed
terms may cancel, so equal output interactions do not give the reverse claim. -/
theorem Network.exists_modulated_gate {m n : ℕ} (net : Network m n) (q : Cross (Fin m → ℝ))
    (r : Fin n → ℝ) (hin : ∀ i, q.mixed i = 0) (hout : readContrast r ((q.map net.forward).mixed) ≠ 0) :
    ∃ s ∈ (net.audit q r 0).sites, s.contribution ≠ 0 ∧ s.drive0 ≠ 0 ∧ s.drive1 ≠ 0 ∧
      s.slope1 ≠ s.slope0 ∧ s.drive0 + s.drive1 ≠ 0 ∧ s.downstream ≠ 0 := by
  classical
  have hex : ∃ s ∈ (net.audit q r 0).sites, s.contribution ≠ 0 := by
    by_contra! hall
    apply hout
    rw [net.audit_closes q r 0, zero_sites _ hall]
    simp [readContrast, hin]
  obtain ⟨s, hs, hn⟩ := hex
  exact ⟨s, hs, hn, s.nonzero_source hn⟩

/-- Two actual affine decoder logits, including both stored bias terms. -/
def logitMargin {n : ℕ} (rowA rowB : Fin n → ℝ) (biasA biasB : ℝ) (x : Fin n → ℝ) : ℝ :=
  (readContrast rowA x + biasA) - (readContrast rowB x + biasB)

/-- The native difference of the two affine logits at the four outputs has
the same account as the signed difference of the two stored decoder rows. -/
theorem Network.logit_margin_audit {m n : ℕ} (net : Network m n) (q : Cross (Fin m → ℝ))
    (rowA rowB : Fin n → ℝ) (biasA biasB : ℝ) :
    let score := fun x => logitMargin rowA rowB biasA biasB (net.forward x)
    let acct := net.audit q (fun j => rowA j - rowB j) 0
    (score q.task1 - score q.base1) - (score q.task0 - score q.base0) =
      readContrast acct.inletRead q.mixed + (acct.sites.map Site.contribution).sum := by
  dsimp only
  rw [← net.audit_closes]
  simp only [logitMargin, readContrast, Cross.mixed, Cross.map, sub_mul, mul_sub, Finset.sum_sub_distrib]
  ring

end

end AtlasWhitebox.DecisionContracts.OversightGateSources
