import VerificationKernel.Kernel.Composition.ReciprocalState

/-! Time-dependent reserve on the closed dispatcher and power manager.
The released constructor permits 1–2048 integer posts in [0,96]. The control
registers retain the route, committed bank and last productive load. -/

namespace AtlasWhitebox.RDT.ReciprocalDrive

open VerificationKernel.Mechanics.Recovered.ReciprocalJointCells
open VerificationKernel.Mechanics.Recovered.ReciprocalServiceOrbit

/-- The lower-priority-index side owns equality at all four walls. -/
def choose (s : Control) (r : ℤ) : Pair :=
  match s.d, s.p with
  | false, false => if r ≤ 16*s.q+2 then (false,false) else (false,true)
  | false, true  => if r ≤ 16*s.q-4 then (false,false) else (true,true)
  | true, false  => if r ≤ 16*s.q+4 then (false,false) else (true,true)
  | true, true   => if r ≤ 16*s.q-2 then (true,false) else (true,true)

theorem choice_in_cell (s : Control) (r : ℤ) :
    cell s.d s.p s.p s.q r (choose s r).1 (choose s r).2 := by
  rcases s with ⟨d,p,q⟩
  cases d <;> cases p <;> simp only [choose] <;> split <;> constructor
  all_goals first | exact Or.inl rfl | exact Or.inr rfl | (intro a b hf; cases a <;> cases b <;>
    simp [feasible,cost,dispatch,supply,priority,bit,edit] at hf ⊢ <;> omega)

theorem cell_iff (s : Control) (r : ℤ) (a : Pair) :
    cell s.d s.p s.p s.q r a.1 a.2 ↔ a = choose s r := by
  constructor
  · intro h
    obtain ⟨hd,hp⟩ := unique_choice _ _ _ _ _ _ _ _ _ h (choice_in_cell s r)
    exact Prod.ext hd hp
  · rintro rfl
    exact choice_in_cell s r

def step (w : ℤ) (s : Control) (r : ℤ) := advance w s (choose s r)

abbrev allowed (xs : List ℤ) := ∀ r ∈ xs, 0 ≤ r ∧ r ≤ 96

def carrier (w : ℤ) (s : Control) : Prop :=
  (s.q = 0 ∧ ¬ (s.d = true ∧ s.p = false)) ∨ s.q = w ∨ s.q = 2*w

theorem step_mem (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) (r : ℤ)
    (hr : 0 ≤ r) (hs : carrier w s) : carrier w (step w s r) := by
  rcases s with ⟨d,p,q⟩
  rcases hw with rfl | rfl <;> cases d <;> cases p <;>
    simp [carrier] at hs <;>
    simp [carrier,step,advance,work,choose] <;>
    split <;> simp_all <;> omega

theorem fold_mem (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) (xs : List ℤ)
    (hs : carrier w s) (hx : allowed xs) : carrier w (xs.foldl (step w) s) := by
  induction xs generalizing s with
  | nil => exact hs
  | cons r rs ih =>
    exact ih _ (step_mem w hw s r (hx r (by simp)).1 hs)
      (fun v hv => hx v (List.mem_cons_of_mem r hv))

/-- Explicit cold words reaching the indicated state when it belongs to the carrier. -/
def coldWord (w : ℤ) (s : Control) : List ℤ :=
  if s.q = 0 then
    match s.d, s.p with
    | false, false => [] | false, true => [96] | _, _ => [96,96]
  else if s.q = w then
    match s.d, s.p with
    | false,false => [0] | false,true => [0,96]
    | true,true => [0,96,96] | true,false => [0,96,96,0]
  else
    match s.d, s.p with
    | true,true => [96,96,96] | true,false => [96,96,96,0]
    | false,false => [96,96,96,0,0] | false,true => [96,96,96,0,0,96]

theorem cold_witness (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) (hs : carrier w s) :
    (coldWord w s).length ≤ 6 ∧ allowed (coldWord w s) ∧
      (coldWord w s).foldl (step w) origin = s := by
  rcases s with ⟨d,p,q⟩
  change (q=0 ∧ ¬ (d=true ∧ p=false)) ∨ q=w ∨ q=2*w at hs
  rcases hw with rfl | rfl <;> cases d <;> cases p <;>
    rcases hs with ⟨rfl,hn⟩ | rfl | rfl <;>
    first | exact (hn ⟨rfl,rfl⟩).elim | decide

theorem reachable_iff (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) :
    (∃ xs : List ℤ, xs.length ≤ 2048 ∧ allowed xs ∧ xs.foldl (step w) origin = s) ↔
    carrier w s := by
  constructor
  · rintro ⟨xs,_,hx,rfl⟩
    exact fold_mem _ hw _ _ (by simp [carrier,origin]) hx
  · intro hs
    obtain ⟨size, admissible, reaches⟩ := cold_witness w hw s hs
    exact ⟨_, by omega, admissible, reaches⟩

def vertices (w : ℤ) : List Control :=
  [⟨false,false,0⟩,⟨false,true,0⟩,⟨true,true,0⟩] ++
    [w,2*w].flatMap (fun q => [⟨false,false,q⟩,⟨false,true,q⟩,⟨true,false,q⟩,⟨true,true,q⟩])

theorem mem_vertices (w : ℤ) (s : Control) : s ∈ vertices w ↔ carrier w s := by
  rcases s with ⟨d,p,q⟩
  cases d <;> cases p <;> simp [vertices,carrier]

private theorem choose_cut {α : Type*} (a b : α) (r c : ℤ) (h : 0 ≤ r ∧ r ≤ 96) :
    (if r ≤ c then a else b) = (if 0 ≤ c then a else b) ∨
    (if r ≤ c then a else b) = (if 96 ≤ c then a else b) := by
  by_cases hr : r ≤ c
  · exact Or.inl (by simp [hr,show 0 ≤ c by omega])
  · exact Or.inr (by simp [hr,show ¬ 96 ≤ c by omega])

theorem extreme_choices (s : Control) (r : ℤ) (h : 0 ≤ r ∧ r ≤ 96) :
    choose s r = choose s 0 ∨ choose s r = choose s 96 := by
  rcases s with ⟨d,p,q⟩
  cases d <;> cases p <;> exact choose_cut _ _ _ _ h

def edges (w : ℤ) : List (Control × Control) :=
  ((vertices w).flatMap fun s => [(s,step w s 0),(s,step w s 96)]).eraseDups

theorem mem_edges (w : ℤ) (s t : Control) : (s,t) ∈ edges w ↔
    carrier w s ∧ ∃ r : ℤ, (0 ≤ r ∧ r ≤ 96) ∧ t = step w s r := by
  simp only [edges,List.mem_eraseDups,List.mem_flatMap,List.mem_cons,List.not_mem_nil,or_false]
  constructor
  · rintro ⟨z,hz,h | h⟩
    · cases h
      exact ⟨(mem_vertices _ _).mp hz,0,by decide,rfl⟩
    · cases h
      exact ⟨(mem_vertices _ _).mp hz,96,by decide,rfl⟩
  · rintro ⟨hs,r,hr,rfl⟩
    refine ⟨s,(mem_vertices _ _).mpr hs,?_⟩
    rcases extreme_choices s r hr with h | h
    · exact Or.inl (by simp [step,h])
    · exact Or.inr (by simp [step,h])

theorem graph_size (w : ℤ) (hw : w=1 ∨ w=2) :
    (vertices w).Nodup ∧ (vertices w).length=11 ∧ (edges w).Nodup ∧ (edges w).length=20 := by
  rcases hw with rfl | rfl <;> decide

theorem sharp_pulse (w l u : ℤ) :
    (cell true true true (2*w) l true false ∧ cell true false false (2*w) u true true) ↔
    l ≤ 32*w-2 ∧ 32*w+4 < u := by
  have h₁ := cell_iff (high w) l (true,false)
  have h₂ := cell_iff (⟨true,false,2*w⟩ : Control) u (true,true)
  change cell true true true (2*w) l true false ↔ _ at h₁
  change cell true false false (2*w) u true true ↔ _ at h₂
  rw [h₁,h₂]
  simp only [high,choose]
  split <;> split <;> simp_all <;> omega

abbrev Account := Control × ℤ × ℤ

def tick (w : ℤ) (z : Account) (r : ℤ) : Account :=
  let t := work z.1 (choose z.1 r)
  (step w z.1 r, z.2.1+t, z.2.2+(if t=0 then 1 else 0))

def offset (z : Account) (items edits : ℤ) : Account :=
  (z.1,z.2.1+items,z.2.2+edits)

theorem fold_offset (w : ℤ) (xs : List ℤ) (z : Account) (i e : ℤ) :
    xs.foldl (tick w) (offset z i e) = offset (xs.foldl (tick w) z) i e := by
  induction xs generalizing z with
  | nil => rfl
  | cons r rs ih =>
    have ht : tick w (offset z i e) r = offset (tick w z r) i e := by
      simp [tick,offset,add_right_comm]
    simp only [List.foldl_cons, ht, ih]

def lower (w : ℤ) := 32*w-2
def upper (w : ℤ) := 32*w+6
def middle (w : ℤ) := 32*w+2

def equalMean (w : ℤ) (b : Bool) : List ℤ :=
  if b then [lower w, upper w] else [middle w, middle w]

def equalHistogram (w : ℤ) (b : Bool) : List ℤ :=
  if b then List.replicate 6 (lower w) ++ List.replicate 6 (upper w)
  else (List.replicate 6 [lower w, upper w]).flatten

theorem cold_start (w : ℤ) (hw : w=1 ∨ w=2) :
    ([96,96,96] : List ℤ).foldl (tick w) (origin,0,0) = (high w,2,2) := by
  rcases hw with rfl | rfl <;> decide

theorem two_tick_account (w : ℤ) (hw : w=1 ∨ w=2) (b : Bool) :
    (equalMean w b).foldl (tick w) (high w,0,0) =
      (high w, if b then 0 else 4, if b then 2 else 0) := by
  rcases hw with rfl | rfl <;> cases b <;> decide

theorem twelve_tick_account (w : ℤ) (hw : w=1 ∨ w=2) (b : Bool) :
    (equalHistogram w b).foldl (tick w) (high w,0,0) =
      (high w, if b then 15 else 0, if b then 4 else 12) := by
  rcases hw with rfl | rfl <;> cases b <;> decide

private theorem count_blocks (w : ℤ) (f : Bool → List ℤ)
    (i₀ i₁ e₀ e₁ : ℤ)
    (h : ∀ b : Bool, (f b).foldl (tick w) (high w,0,0) =
      (high w,if b then i₁ else i₀,if b then e₁ else e₀)) (bs : List Bool) :
    (bs.flatMap f).foldl (tick w) (high w,0,0) =
    (high w, i₀*(bs.count false : ℤ)+i₁*(bs.count true : ℤ),
      e₀*(bs.count false : ℤ)+e₁*(bs.count true : ℤ)) := by
  induction bs with
  | nil => simp
  | cons b bs ih =>
    simp only [List.flatMap_cons,List.foldl_append,h]
    have ho := fold_offset w (bs.flatMap f) (high w,0,0) (if b then i₁ else i₀)
      (if b then e₁ else e₀)
    simp only [offset,zero_add] at ho
    rw [ho,ih]
    cases b <;> simp <;> constructor <;> ring

theorem fixed_mean_spectrum (w : ℤ) (hw : w=1 ∨ w=2) (bs : List Bool) :
    (bs.flatMap (equalMean w)).sum = 2*middle w*(bs.length : ℤ) ∧
    (bs.flatMap (equalMean w)).foldl (tick w) (high w,0,0) =
      (high w,4*(bs.count false : ℤ),2*(bs.count true : ℤ)) := by
  constructor
  · induction bs with
    | nil => simp
    | cons b bs ih =>
      cases b <;> simp [equalMean, lower, upper, middle] at ih ⊢ <;> linarith
  · simpa using count_blocks w (equalMean w) 4 0 0 2 (two_tick_account w hw) bs

theorem same_histogram_spectrum (w : ℤ) (hw : w=1 ∨ w=2) (bs : List Bool) :
    (bs.flatMap (equalHistogram w)).Perm
      (List.replicate (6*bs.length) (lower w) ++ List.replicate (6*bs.length) (upper w)) ∧
    (bs.flatMap (equalHistogram w)).foldl (tick w) (high w,0,0) =
      (high w,15*(bs.count true : ℤ),4*(bs.count true : ℤ)+12*(bs.count false : ℤ)) := by
  constructor
  · have single (b : Bool) : (equalHistogram w b).Perm
        (List.replicate 6 (lower w) ++ List.replicate 6 (upper w)) := by
      rcases hw with rfl | rfl <;> cases b <;> decide
    rw [List.perm_iff_count]
    intro a
    induction bs with
    | nil => simp
    | cons b bs ih =>
      simp only [List.flatMap_cons,List.count_append,List.length_cons]
      rw [List.perm_iff_count.mp (single b) a,ih]
      simp only [List.count_append,List.count_replicate]
      split <;> split <;> omega
  · simpa [add_comm] using count_blocks w (equalHistogram w) 0 15 12 4
      (twelve_tick_account w hw) bs

/-- The action word induced by the variable reserve and the actual feedback update. -/
def actions (w : ℤ) (s : Control) : List ℤ → List Pair
  | [] => []
  | r::rs => choose s r :: actions w (step w s r) rs

theorem accounted (w : ℤ) (s : Control) (xs : List ℤ) :
    xs.foldl (tick w) (s,0,0) =
    (run w s (actions w s xs), bill w s (actions w s xs)) := by
  induction xs generalizing s with
  | nil => rfl
  | cons r rs ih =>
    let a := choose s r
    have h := fold_offset w rs (step w s r,0,0) (work s a) (if work s a = 0 then 1 else 0)
    simp only [offset,zero_add] at h
    simp only [List.foldl_cons, tick, zero_add]
    rw [h,ih]
    simp [a,actions,run,bill,step,add_comm]

theorem energy_bill (w : ℤ) (s : Control) (as : List Pair) :
    energy w s as = w*(bill w s as).1+(bill w s as).2 := by
  induction as generalizing s with
  | nil => simp [energy,bill]
  | cons a as ih =>
    simp only [energy,bill,ih]
    by_cases h : work s a = 0 <;> simp [h] <;> ring

/-- Actual consumed energy is tariff times completed items plus paid maintenance. -/
theorem driven_energy (w : ℤ) (s : Control) (xs : List ℤ) :
    let z := xs.foldl (tick w) (s,0,0)
    energy w s (actions w s xs) = w*z.2.1 + z.2.2 := by
  rw [accounted]
  exact energy_bill _ _ _

theorem service_bounds (w : ℤ) (s : Control) (xs : List ℤ) :
    let n := (xs.foldl (tick w) (s,0,0)).2.1
    0 ≤ n ∧ n ≤ 2*(xs.length : ℤ) := by
  induction xs generalizing s with
  | nil => simp
  | cons r rs ih =>
    let a := choose s r
    have h := fold_offset w rs (step w s r,0,0) (work s a) (if work s a = 0 then 1 else 0)
    simp only [offset,zero_add] at h
    simp only [List.foldl_cons, tick, zero_add, List.length_cons, Nat.cast_add, Nat.cast_one]
    rw [h]
    have v := ih (step w s r)
    have prodBound : 0 ≤ work s a ∧ work s a ≤ 2 := by
      unfold work
      split <;> simp_all only <;> omega
    dsimp only at v ⊢
    omega

end AtlasWhitebox.RDT.ReciprocalDrive
