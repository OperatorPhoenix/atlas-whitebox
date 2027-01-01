import SequenceOptim.Crystallization.SwitchedHankelRealization

/-!
# Delayed return from hidden coordinates of a decision trajectory

A fixed section prepares hidden coordinate zero. Each letter selects a transition
in visible and hidden blocks. The projected transfer factors on every word precisely
when no excursion from the section can return to the observation. The finite test
uses the switched linear nonzero-word theorem; letters may be noncommuting.
-/

namespace AtlasWhitebox.RDT.HiddenReturnMemory

open SequenceOptim.Crystallization.SwitchedHankelRealization (exists_short_nonzero_word)

variable {K α : Type} [Field K] {v d : ℕ}

abbrev Coord (K : Type) (n : ℕ) := Fin n → K

structure Blocks (K α : Type) [Field K] (v d : ℕ) where
  A : α → Coord K v →ₗ[K] Coord K v
  B : α → Coord K d →ₗ[K] Coord K v
  C : α → Coord K v →ₗ[K] Coord K d
  D : α → Coord K d →ₗ[K] Coord K d

variable (M : Blocks K α v d)

/-- Literal joint step, with the visible coordinate first. -/
def step (s : Coord K v × Coord K d) (a : α) : Coord K v × Coord K d :=
  (M.A a s.1 + M.B a s.2, M.C a s.1 + M.D a s.2)

def run (w : List α) (s : Coord K v × Coord K d) := w.foldl (step M) s

def visible (w : List α) (x : Coord K v) := w.foldl (fun z a => M.A a z) x

def hidden (w : List α) (h : Coord K d) := w.foldl (fun z a => M.D a z) h

def Agrees (w : List α) : Prop := ∀ x, (run M w (x,0)).1 = visible M w x

private theorem run_add (w : List α) (s t : Coord K v × Coord K d) :
    run M w (s+t) = run M w s + run M w t := by
  induction w generalizing s t with
  | nil => rfl
  | cons a u ih =>
    have hs : step M (s+t) a = step M s a + step M t a := by
      ext <;> simp [step, add_comm, add_left_comm, add_assoc]
    change run M u (step M (s+t) a) = _
    rw [hs]
    exact ih _ _

/-- Agreement up to a given length forces every hidden excursion that fits within it
to have zero observable return. -/
private theorem return_zero_of_agrees (n : ℕ) (ha : ∀ w : List α, w.length ≤ n → Agrees M w)
    (a b : α) (w : List α) (hw : w.length + 2 ≤ n) (x : Coord K v) :
    M.B b (hidden M w (M.C a x)) = 0 := by
  have invisible (u : List α) (hu : u.length + 1 ≤ n) :
      (run M u (0,M.C a x)).1 = 0 := by
    have h₁ := ha (a :: u) (by simpa using hu) x
    have h₂ := ha u (by omega) (M.A a x)
    change (run M u (step M (x,0) a)).1 = visible M u (M.A a x) at h₁
    have hstep : step M (x,0) a = (M.A a x,0) + (0,M.C a x) := by simp [step]
    rw [hstep, run_add] at h₁
    change (run M u (M.A a x,0)).1 + (run M u (0,M.C a x)).1 = _ at h₁
    rw [h₂] at h₁
    exact add_left_cancel (h₁.trans (add_zero _).symm)
  have trajectory (u : List α) (hu : u.length + 1 ≤ n) :
      run M u (0,M.C a x) = (0,hidden M u (M.C a x)) := by
    induction u using List.reverseRecOn with
    | nil => rfl
    | append_singleton u j ih =>
      have pre := ih (by simp only [List.length_append, List.length_singleton] at hu; omega)
      apply Prod.ext (invisible _ hu)
      dsimp only [run]
      rw [List.foldl_append]
      change (step M (run M u (0,M.C a x)) j).2 = _
      rw [pre]
      simp [step, hidden, List.foldl_append]
  have h := invisible (w ++ [b]) (by simp only [List.length_append, List.length_singleton]; omega)
  change (run M (w ++ [b]) _).1 = 0 at h
  unfold run at h
  rw [List.foldl_append] at h
  change (step M (run M w (0,M.C a x)) b).1 = 0 at h
  rw [trajectory w (by omega)] at h
  simpa [step] using h

private theorem agrees_of_returns
    (h : ∀ a b w x, M.B b (hidden M w (M.C a x)) = 0) (w : List α) : Agrees M w := by
  let silent := fun z : Coord K d => ∀ (u : List α) (b : α), M.B b (hidden M u z) = 0
  have hadd (u : List α) (s t : Coord K d) :
      hidden M u (s+t) = hidden M u s + hidden M u t := by
    induction u generalizing s t with
    | nil => rfl
    | cons j u ih =>
      change hidden M u (M.D j (s+t)) = _
      rw [map_add]; exact ih _ _
  have go (u : List α) (x : Coord K v) (z : Coord K d) (hz : silent z) :
      (run M u (x,z)).1 = visible M u x := by
    induction u generalizing x z with
    | nil => rfl
    | cons j u ih =>
      have hb : M.B j z = 0 := hz [] j
      have hstep : step M (x,z) j = (M.A j x, M.C j x + M.D j z) := by simp [step, hb]
      change (run M u (step M (x,z) j)).1 = visible M u (M.A j x)
      rw [hstep]
      apply ih
      intro t b
      rw [hadd, map_add, h j b t x]
      simpa [hidden] using hz (j :: t) b
  intro x
  apply go
  intro t b
  have hz : ∀ u : List α, hidden M u (0 : Coord K d) = 0 := by
    intro u
    induction u with
    | nil => rfl
    | cons j u ih => simpa [hidden] using ih
  simp [hz]

theorem words_agree_iff_hidden_returns_vanish :
    (∀ w, Agrees M w) ↔ ∀ a b w x, M.B b (hidden M w (M.C a x)) = 0 := by
  constructor
  · intro h a b w x
    exact return_zero_of_agrees M (w.length + 2) (fun u _ => h u) a b w le_rfl x
  · exact agrees_of_returns M

/-- Prepared equality on all schedules is decided by lengths through hidden width plus one. -/
theorem words_agree_iff_through_hidden_width :
    (∀ w, Agrees M w) ↔ ∀ w : List α, w.length ≤ d+1 → Agrees M w := by
  constructor
  · exact fun h w _ => h w
  · intro h
    apply (words_agree_iff_hidden_returns_vanish M).2
    intro a b w x
    funext i
    by_contra hne
    let o : Coord K d →ₗ[K] K := (LinearMap.proj i).comp (M.B b)
    obtain ⟨u,hu,ho⟩ := exists_short_nonzero_word (M.C a x) M.D o ⟨w,hne⟩
    have hu₀ := return_zero_of_agrees M (d+1) h a b u (by omega) x
    exact ho (congrFun hu₀ i)

/-- Every microstate with the same visible coordinate has the same next observation
exactly when the immediate hidden-to-visible block vanishes on its whole domain. -/
theorem strong_closure_iff_exit_zero :
    (∀ a x h, (step M (x,h) a).1 = M.A a x) ↔ ∀ a, M.B a = 0 := by
  constructor
  · intro h a
    apply LinearMap.ext
    intro z
    simpa [step] using h a 0 z
  · intro h a x z
    simp [step, h]

end AtlasWhitebox.RDT.HiddenReturnMemory
