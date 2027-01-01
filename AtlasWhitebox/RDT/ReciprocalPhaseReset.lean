import AtlasWhitebox.RDT.ReciprocalDrive

/-! Shortest reserve-driven synchronization of the native scheduling registers. -/
namespace AtlasWhitebox.RDT.ReciprocalPhaseReset

open VerificationKernel.Mechanics.Recovered.ReciprocalServiceOrbit
open AtlasWhitebox.RDT.ReciprocalDrive

abbrev walk (w : ℤ) (s : Control) (xs : List ℤ) := xs.foldl (step w) s
abbrev account (w : ℤ) (s : Control) (xs : List ℤ) := xs.foldl (tick w) (s,0,0)
def common : Control := ⟨false,false,2⟩
def bankOnly : Control := ⟨false,true,0⟩
def six : List ℤ := [96,96,96,40,0,0]

private def options (w : ℤ) (s : Control) : ℕ → List Control
  | 0 => [s]
  | n+1 => s :: (options w (step w s 0) n ++ options w (step w s 96) n)

private theorem mem_options (w : ℤ) (s : Control) (xs : List ℤ) (n : ℕ)
    (hn : xs.length ≤ n) (h : allowed xs) : walk w s xs ∈ options w s n := by
  induction n generalizing xs s with
  | zero =>
    have : xs=[] := List.length_eq_zero_iff.mp (by omega)
    simp [this,options]
  | succ n ih =>
    cases xs with
    | nil => simp [options]
    | cons a rs =>
      have hh := h a (by simp)
      have left := ih (step w s a) rs (by simpa using hn)
        (fun r hr => h r (List.mem_cons_of_mem a hr))
      rcases extreme_choices s a hh with low | high
      · have e : step w s a = step w s 0 := by simp [step,low]
        exact List.mem_cons_of_mem _ (List.mem_append_left _ (e ▸ left))
      · have e : step w s a = step w s 96 := by simp [step,high]
        exact List.mem_cons_of_mem _ (List.mem_append_right _ (e ▸ left))

theorem six_resets (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) (hs : carrier w s) :
    walk w s six = common := by
  have finite : ∀ t ∈ vertices w, walk w t six = common := by
    rcases hw with rfl | rfl <;> decide
  exact finite s ((mem_vertices _ _).mpr hs)

/-- Even pooling the two tariffs' states in physical coordinates needs six ticks.
    Unfolding the two extreme successors gives an overapproximation for each
    initial phase. The two constructor tests must additionally share their first post. -/
theorem six_minimal (xs : List ℤ) (ad : allowed xs) (t : Control)
    (reset : ∀ w : ℤ, (w=1 ∨ w=2) → ∀ s, carrier w s → walk w s xs=t) :
    6 ≤ xs.length := by
  by_contra! short
  have possible (w : ℤ) (hw : w=1 ∨ w=2) (s : Control) (hs : carrier w s) : t ∈ options w s 5 :=
    reset w hw s hs ▸ mem_options w s xs 5 (by omega) ad
  have overlap : ∀ z ∈ options 1 (high 1) 5, z ∈ options 2 (high 2) 5 → z.q=2 := by decide
  have fixed : ∀ z ∈ options 2 bankOnly 5, z.q=2 → z=common := by decide
  have qt := overlap t (possible 1 (Or.inl rfl) _ (Or.inr (Or.inr rfl)))
    (possible 2 (Or.inr rfl) _ (Or.inr (Or.inr rfl)))
  have ht := fixed t (possible 2 (Or.inr rfl) _ (by simp [carrier,bankOnly])) qt
  subst t
  cases xs with
  | nil =>
    have hh := reset 1 (Or.inl rfl) origin (by simp [carrier,origin])
    exact (by decide : origin ≠ common) hh
  | cons a rs =>
    have ha : allowed rs := fun r hr => ad r (List.mem_cons_of_mem a hr)
    have len : rs.length ≤ 4 := by simp only [List.length_cons] at short; omega
    by_cases low : a ≤ 2
    · have e : step 1 origin a = ⟨false,false,1⟩ := by simp [step,advance,work,origin,choose,low]
      have h := reset 1 (Or.inl rfl) origin (by simp [carrier,origin])
      change walk 1 (step 1 origin a) rs = common at h
      rw [e] at h
      exact (by decide : common ∉ options 1 ⟨false,false,1⟩ 4) (h ▸ mem_options _ _ _ _ len ha)
    · have e : step 2 origin a = bankOnly := by simp [step,advance,work,origin,bankOnly,choose,low]
      have h := reset 2 (Or.inr rfl) origin (by simp [carrier,origin])
      change walk 2 (step 2 origin a) rs = common at h
      rw [e] at h
      exact (by decide : common ∉ options 2 bankOnly 4) (h ▸ mem_options _ _ _ _ len ha)

theorem first_service_equal (r : ℤ) :
    (account 1 common [r]).2.1 = (account 2 common [r]).2.1 := by rfl

theorem second_service_separates :
    (account 1 common [0,24]).2.1=1 ∧ (account 2 common [0,24]).2.1=2 := by decide

private def samples (w : ℤ) := [0,3,5,16*w-3,16*w-1,16*w+3,16*w+5,
  32*w-3,32*w-1,32*w+3,32*w+5]

private def snap (w r : ℤ) : ℤ :=
  if r ≤ 2 then 0 else if r ≤ 4 then 3 else if r ≤ 16*w-4 then 5
  else if r ≤ 16*w-2 then 16*w-3 else if r ≤ 16*w+2 then 16*w-1
  else if r ≤ 16*w+4 then 16*w+3 else if r ≤ 32*w-4 then 16*w+5
  else if r ≤ 32*w-2 then 32*w-3 else if r ≤ 32*w+2 then 32*w-1
  else if r ≤ 32*w+4 then 32*w+3 else 32*w+5

private abbrev sameWalls (w r u : ℤ) :=
  (32*w+2<r ↔ 32*w+2<u) ∧ (32*w-4<r ↔ 32*w-4<u) ∧
  (32*w-2<r ↔ 32*w-2<u) ∧ (32*w+4<r ↔ 32*w+4<u)

set_option maxHeartbeats 1400000 in
private theorem snap_cert (w : ℤ) (hw : w=1 ∨ w=2) (r : ℤ) (hr : 0 ≤ r ∧ r ≤ 96) :
    snap w r ∈ samples w ∧ sameWalls w r (snap w r) ∧
    ∀ s ∈ vertices w, choose s r = choose s (snap w r) := by
  have ⟨_,_⟩ := hr
  rcases hw with rfl | rfl <;> interval_cases r <;> decide

private theorem account_snap (w : ℤ) (hw : w=1 ∨ w=2) (xs : List ℤ) (z : Account)
    (hs : carrier w z.1) (ad : allowed xs) :
    xs.foldl (tick w) z = (xs.map (snap w)).foldl (tick w) z := by
  induction xs generalizing z with
  | nil => rfl
  | cons r rs ih =>
    have hr := ad r (by simp)
    have eq := (snap_cert w hw r hr).2.2 z.1 ((mem_vertices _ _).mpr hs)
    have te : tick w z r = tick w z (snap w r) := by simp [tick,step,eq]
    simp only [List.map_cons,List.foldl_cons]
    rw [←te]
    exact ih _ (step_mem w hw _ _ hr.1 hs) (fun x h => ad x (List.mem_cons_of_mem r h))

theorem control_projection (w : ℤ) (xs : List ℤ) (z : Account) :
    (xs.foldl (tick w) z).1 = walk w z.1 xs := by
  induction xs generalizing z with
  | nil => rfl
  | cons a as ih => exact ih (tick w z a)

abbrev sync (w : ℤ) (xs : List ℤ) :=
  ∀ s ∈ vertices w, (account w s xs).1 = (account w origin xs).1

abbrev guaranteed (w : ℤ) (xs : List ℤ) :=
  ∀ s ∈ vertices w, 2 ≤ (account w s xs).2.1 ∧ (account w s xs).2.2 ≤ 2

abbrev resetWalls (w a b c : ℤ) :=
  32*w+2<a ∧ 32*w-4<b ∧ 32*w-2<c ∧ (32*w+4<a ∨ 32*w+2<b) ∧ (32*w-2<b ∨ 32*w+4<c)

abbrev good (w a b : ℤ) := 32*w+4<a ∧ 32*w-2<b
def vulnerable (w : ℤ) : Control := ⟨true,false,2*w⟩

private abbrev summary (w a b c : ℤ) :=
  (sync w [a,b,c] ↔ resetWalls w a b c) ∧ (sync w [a,b,c] →
    (account w origin [a,b,c]).1=high w ∧
    (good w a b ↔ guaranteed w [a,b,c]) ∧
    (¬good w a b → account w (vulnerable w) [a,b,c]=(high w,0,3)))

set_option maxRecDepth 12000 in
set_option maxHeartbeats 0 in
private theorem finite_summary (w : ℤ) (hw : w=1 ∨ w=2) :
    ∀ a ∈ samples w, ∀ b ∈ samples w, ∀ c ∈ samples w, summary w a b c := by
  rcases hw with rfl | rfl <;> decide +kernel

private theorem whole_summary (w : ℤ) (hw : w=1 ∨ w=2) (a b c : ℤ) (ad : allowed [a,b,c]) :
    summary w a b c := by
  obtain ⟨ha,wa,_⟩ := snap_cert w hw a (ad _ (by simp))
  obtain ⟨hb,wb,_⟩ := snap_cert w hw b (ad _ (by simp))
  obtain ⟨hc,wc,_⟩ := snap_cert w hw c (ad _ (by simp))
  have facts := finite_summary _ hw _ ha _ hb _ hc
  have eq (s : Control) (hs : s ∈ vertices w) : account w s [a,b,c] =
      account w s [snap w a,snap w b,snap w c] :=
    account_snap w hw [a,b,c] (s,0,0) ((mem_vertices _ _).mp hs) ad
  have eo := eq origin ((mem_vertices _ _).mpr (by simp [origin,carrier]))
  have ev := eq (vulnerable w) ((mem_vertices _ _).mpr (Or.inr (Or.inr rfl)))
  have sy : sync w [a,b,c] ↔ sync w [snap w a,snap w b,snap w c] := by
    constructor <;> intro h s hs <;> simpa only [←eq s hs,←eo] using h s hs
  have gu : guaranteed w [a,b,c] ↔ guaranteed w [snap w a,snap w b,snap w c] := by
    constructor <;> intro h s hs <;> simpa only [←eq s hs] using h s hs
  unfold summary at facts ⊢
  simpa only [←sy,←gu,←eo,←ev,resetWalls,good,←wa.1,←wa.2.2.2,
    ←wb.1,←wb.2.1,←wb.2.2.1,←wc.2.2.1,←wc.2.2.2] using facts

theorem exact_threshold_triples (w : ℤ) (hw : w=1 ∨ w=2) (a b c : ℤ) (ad : allowed [a,b,c]) :
    sync w [a,b,c] ↔ resetWalls w a b c := (whole_summary w hw a b c ad).1

theorem sync_iff_common (w : ℤ) (xs : List ℤ) :
    sync w xs ↔ ∃ t : Control, ∀ s, carrier w s → walk w s xs = t := by
  constructor
  · intro h
    refine ⟨walk w origin xs,fun s hs => ?_⟩
    simpa only [control_projection] using h s ((mem_vertices _ _).mpr hs)
  · rintro ⟨t,h⟩ s hs
    simp only [control_projection]
    exact (h s ((mem_vertices _ _).mp hs)).trans (h origin (by simp [origin,carrier])).symm

theorem reset_service_price (w : ℤ) (hw : w=1 ∨ w=2) (a b c : ℤ) (ad : allowed [a,b,c])
    (hs : sync w [a,b,c]) :
    (account w origin [a,b,c]).1=high w ∧ (good w a b ↔ guaranteed w [a,b,c]) ∧
    (¬good w a b → account w (vulnerable w) [a,b,c]=(high w,0,3)) :=
  (whole_summary w hw a b c ad).2 hs

theorem cold_price (w : ℤ) (hw : w=1 ∨ w=2) (a b c : ℤ) (ad : allowed [a,b,c])
    (reset : sync w [a,b,c]) : account w origin [a,b,c] = (high w,2,2) := by
  obtain ⟨ha,hb,hc,_,_⟩ := (exact_threshold_triples w hw a b c ad).mp reset
  rcases hw with rfl | rfl <;>
    simp [account,tick,step,origin,work,advance,choose,high,show ¬a ≤ 2 by omega,
      show ¬b ≤ -4 by omega,show ¬c ≤ -2 by omega]

/-- The common control determines future increments. The full ledger is translated
    by the amounts delivered and the maintenance paid before starting the suffix. -/
theorem suffix_account (w : ℤ) (xs : List ℤ) (z : Account) :
    xs.foldl (tick w) z = offset (account w z.1 xs) z.2.1 z.2.2 := by
  simpa [offset] using fold_offset w xs (z.1,0,0) z.2.1 z.2.2

theorem two_steps_distinguish (w : ℤ) (hw : w=1 ∨ w=2) (xs : List ℤ)
    (hs : xs.length ≤ 2) (ad : allowed xs) : walk w origin xs ≠ walk w bankOnly xs := by
  cases xs with
  | nil => exact (by decide : origin ≠ bankOnly)
  | cons a rs =>
    cases rs with
    | nil =>
      have h₁ := mem_options w origin [a] 1 (by simp) ad
      have b : walk w bankOnly [a] = ⟨true,true,0⟩ := by
        have ha := (ad a (by simp)).1
        simp [walk,bankOnly,step,advance,work,choose,show ¬ a ≤ -4 by omega]
      rw [b]
      have separated : (⟨true,true,0⟩ : Control) ∉ options w origin 1 := by rcases hw with rfl|rfl <;> decide
      exact fun e => separated (e ▸ h₁)
    | cons b rest =>
      change rest.length+1+1 ≤ 2 at hs
      have hr : rest=[] := List.length_eq_zero_iff.mp (by omega)
      subst rest
      have h₁ := mem_options w origin [a,b] 2 (by simp) ad
      have ha := (ad a (by simp)).1
      have hb := (ad b (by simp)).1
      have e : walk w bankOnly [a,b]=high w := by
        simp [walk,bankOnly,step,advance,work,choose,high,
          show ¬ a ≤ -4 by omega,show ¬ b ≤ -2 by omega]
      rw [e]
      have separated : high w ∉ options w origin 2 := by rcases hw with rfl|rfl <;> decide
      exact fun eq => separated (eq ▸ h₁)

end AtlasWhitebox.RDT.ReciprocalPhaseReset
