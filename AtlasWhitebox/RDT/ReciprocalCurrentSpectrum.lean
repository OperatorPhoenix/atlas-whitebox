import AtlasWhitebox.RDT.ReciprocalDrive

/-!
# The frequency–throughput polygon of the reciprocal controller

Only L = 32w−2 and U = 32w+6 are posted after the cold controller reaches H.
Potential differences certify each supporting face on arbitrary finite prefixes.
All four vertex cycles return to the same scheduling registers.
-/

namespace AtlasWhitebox.RDT.ReciprocalCurrentSpectrum

open VerificationKernel.Mechanics.Recovered.ReciprocalJointCells VerificationKernel.Mechanics.Recovered.ReciprocalServiceOrbit
open AtlasWhitebox.RDT.ReciprocalDrive (choose tick lower upper)

inductive Site | H | bankDown | bothDown | light | bankUp | pairedLight | bypass
  deriving DecidableEq, Repr

open Site

/-- The seven scheduling states, with the native last productive energy. -/
def registers (w : ℤ) : Site → Control
  | H => high w
  | bankDown => ⟨true,false,2*w⟩
  | bothDown => ⟨false,false,2*w⟩
  | light => ⟨false,false,w⟩
  | bankUp => ⟨false,true,w⟩
  | pairedLight => ⟨true,true,w⟩
  | bypass => ⟨false,true,2*w⟩

def next : Site → Bool → Site
  | H, u => if u then H else bankDown
  | bankDown, u => if u then H else bothDown
  | bothDown, u => if u then bypass else light
  | light, _ => bankUp
  | bankUp, _ => pairedLight
  | pairedLight, _ => H
  | bypass, _ => H

def items : Site → Bool → ℤ
  | H, true => 2
  | bothDown, false => 1
  | pairedLight, _ => 2
  | _, _ => 0

def edits (s : Site) (u : Bool) : ℤ := if items s u = 0 then 1 else 0

def reserve (w : ℤ) (u : Bool) : ℤ := if u then upper w else lower w

theorem native_edge (w : ℤ) (hw : w = 1 ∨ w = 2) (s : Site) (u : Bool) :
    tick w (registers w s,0,0) (reserve w u) =
      (registers w (next s u),items s u,edits s u) := by
  rcases hw with rfl | rfl <;> cases s <;> cases u <;> decide

def walk (s : Site) : List Bool → Site × ℤ × ℤ
  | [] => (s,0,0)
  | b :: bs =>
    let tail := walk (next s b) bs
    (tail.1, items s b + tail.2.1, edits s b + tail.2.2)

theorem native_walk (w : ℤ) (hw : w=1 ∨ w=2) (s : Site) (xs : List Bool) (j e : ℤ) :
    (xs.map (reserve w)).foldl (tick w) (registers w s,j,e) =
      (registers w (walk s xs).1,j+(walk s xs).2.1,e+(walk s xs).2.2) := by
  induction xs generalizing s j e with
  | nil => simp [walk]
  | cons b bs ih =>
    have he := native_edge w hw s b
    have hk : tick w (registers w s,j,e) (reserve w b) =
        (registers w (next s b),j+items s b,e+edits s b) := by
      simpa [tick, AtlasWhitebox.RDT.ReciprocalDrive.step] using
        congrArg (fun z : Control × ℤ × ℤ => (z.1,j+z.2.1,e+z.2.2)) he
    simp only [List.map_cons, List.foldl_cons, hk, ih, walk, add_assoc]

inductive Face | low | nonnegative | high | ceiling
  deriving DecidableEq, Repr

def slack : Face → ℤ → ℤ → ℤ → ℤ
  | .low, n,u,j => 2*j+4*u-n
  | .nonnegative, _,_,j => j
  | .high, n,u,j => j-4*u+2*n
  | .ceiling, n,u,j => n+3*u-2*j

/-- Shortest signed slack from H for the selected face. -/
def potential (f : Face) (s : Site) : ℤ :=
  match f, s with
  | .low, H => 0 | .low, bankDown => -1 | .low, bothDown => -2 | .low, light => -1
  | .low, bankUp => -2 | .low, pairedLight => -3 | .low, bypass => 1
  | .nonnegative, light | .nonnegative, bankUp | .nonnegative, pairedLight => 1
  | .nonnegative, _ => 0
  | .high, H => 0 | .high, bankDown => 2 | .high, bothDown => 4 | .high, light => 7
  | .high, bankUp => 5 | .high, pairedLight => 3 | .high, bypass => 2
  | .ceiling, H => 0 | .ceiling, bankDown => 1 | .ceiling, bothDown => 2 | .ceiling, light => 1
  | .ceiling, bankUp => 2 | .ceiling, pairedLight => 3 | .ceiling, bypass => 6

theorem edge_potential (f : Face) (s : Site) (b : Bool) :
    potential f (next s b) - potential f s ≤ slack f 1 (if b then 1 else 0) (items s b) := by
  cases f <;> cases s <;> cases b <;> decide

/-- Each face carries its own exact boundary correction on an arbitrary finite path. -/
theorem prefix_certificate (f : Face) (s : Site) (xs : List Bool) :
    potential f (walk s xs).1 - potential f s ≤
      slack f xs.length (xs.count true) (walk s xs).2.1 := by
  induction xs generalizing s with
  | nil => cases f <;> simp [walk,slack]
  | cons b bs ih =>
    have tail := ih (next s b)
    have edge := edge_potential f s b
    cases f <;> cases b <;> simp [walk,slack] at edge tail ⊢ <;> omega

/-- Unnormalized polygon inequalities on every closed physical control word. -/
theorem closed_faces (s : Site) (xs : List Bool) (hc : (walk s xs).1 = s) :
    let n : ℤ := xs.length
    let u : ℤ := xs.count true
    let j := (walk s xs).2.1
    n-4*u ≤ 2*j ∧ 0 ≤ j ∧ 4*u-2*n ≤ j ∧ 2*j ≤ n+3*u := by
  have a := prefix_certificate .low s xs
  have b := prefix_certificate .nonnegative s xs
  have c := prefix_certificate .high s xs
  have d := prefix_certificate .ceiling s xs
  simp only [hc,sub_self,slack] at a b c d
  dsimp only
  omega

def LoopBill (xs : List Bool) (n u : ℕ) (j e : ℤ) :=
  xs.length = n ∧ xs.count true = u ∧ walk H xs = (H,j,e)

private theorem walk_append (s : Site) (xs ys : List Bool) :
    let first := walk s xs
    let rest := walk first.1 ys
    walk s (xs++ys) = (rest.1,first.2.1+rest.2.1,first.2.2+rest.2.2) := by
  induction xs generalizing s with
  | nil => simp [walk]
  | cons b xs ih => simp [walk, ih, add_assoc]

private theorem append_bill {x y n u n' u' j e j' e'}
    (hx : LoopBill x n u j e) (hy : LoopBill y n' u' j' e') :
    LoopBill (x++y) (n+n') (u+u') (j+j') (e+e') := by
  rcases hx with ⟨len,count,h⟩
  rcases hy with ⟨len',count',h'⟩
  simp [LoopBill,walk_append,len,count,h,len',count',h']

private theorem repeat_bill {x n u j e} (hx : LoopBill x n u j e) (k : ℕ) :
    LoopBill ((List.replicate k x).flatten) (k*n) (k*u) (k*j) (k*e) := by
  induction k with
  | zero => simp [LoopBill,walk]
  | succ k ih =>
    simpa [List.replicate_succ, Nat.succ_mul, add_mul, add_comm] using append_bill hx ih

/-- Exact periods sharing a common physical root, including the count of maintenance edits. -/
theorem vertex_mixtures (a b c d : ℕ) :
    ∃ xs, LoopBill xs (6*a+4*b+2*c+d) (b+c+d) (3*(a:ℤ)+2*d) (4*(a:ℤ)+4*b+2*c) := by
  have xa : LoopBill [false,false,false,false,false,false] 6 0 3 4 := by unfold LoopBill; decide
  have xb : LoopBill [false,false,true,false] 4 1 0 4 := by unfold LoopBill; decide
  have xc : LoopBill [false,true] 2 1 0 2 := by unfold LoopBill; decide
  have xd : LoopBill [true] 1 1 2 0 := by unfold LoopBill; decide
  refine ⟨(((List.replicate a [false,false,false,false,false,false]).flatten ++
    (List.replicate b [false,false,true,false]).flatten) ++
    (List.replicate c [false,true]).flatten) ++ (List.replicate d [true]).flatten, ?_⟩
  simpa [mul_comm] using append_bill (append_bill (append_bill (repeat_bill xa a)
    (repeat_bill xb b)) (repeat_bill xc c)) (repeat_bill xd d)

private theorem counts_of_point (p j : ℚ)
    (h : 1-4*p ≤ 2*j ∧ 0 ≤ j ∧ 4*p-2 ≤ j ∧ 2*j ≤ 1+3*p) :
    ∃ a b c d : ℚ, 0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ c ∧ 0 ≤ d ∧
      6*a+4*b+2*c+d = 1 ∧ b+c+d=p ∧ 3*a+2*d=j := by
  obtain ⟨h₁,h₂,h₃,h₄⟩ := h
  by_cases side : j + p ≤ 1/2
  · refine ⟨j/3, 1/2-j-p, 2*p+j-1/2, 0, ?_⟩
    refine ⟨by linarith,by linarith,by linarith,by norm_num,?_,?_,?_⟩ <;> ring
  · refine ⟨(j-4*p+2)/15, 0, (3*p-2*j+1)/5, (2*j+2*p-1)/5, ?_⟩
    refine ⟨by linarith,by norm_num,by linarith,by linarith,?_,?_,?_⟩ <;> ring

private theorem numerator_nonnegative (r : ℚ) (hr : 0 ≤ r) :
    (r.num.toNat : ℚ) = r * r.den := by
  have hnum : 0 ≤ r.num := Rat.num_nonneg.mpr hr
  have hc : (r.num.toNat : ℚ) = (r.num : ℚ) := by exact_mod_cast Int.toNat_of_nonneg hnum
  rw [hc]
  exact (div_eq_iff (by exact_mod_cast r.den_ne_zero)).mp r.num_div_den

private theorem common_counts (a b c d : ℚ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    ∃ n A B C D : ℕ, 0 < n ∧
      (A:ℚ) = a*n ∧ (B:ℚ) = b*n ∧ (C:ℚ) = c*n ∧ (D:ℚ) = d*n := by
  refine ⟨a.den*b.den*c.den*d.den,
    a.num.toNat*b.den*c.den*d.den, b.num.toNat*a.den*c.den*d.den,
    c.num.toNat*a.den*b.den*d.den, d.num.toNat*a.den*b.den*c.den, ?_, ?_⟩
  · exact Nat.mul_pos (Nat.mul_pos (Nat.mul_pos a.den_pos b.den_pos) c.den_pos) d.den_pos
  · push_cast
    rw [numerator_nonnegative a ha, numerator_nonnegative b hb,
        numerator_nonnegative c hc, numerator_nonnegative d hd]
    exact ⟨by ring,by ring,by ring,by ring⟩

/-- Every rational point, including every point on the boundary, is a single periodic
control drive. Replaying a period preserves the scheduling registers. -/
theorem rational_point_period (p j : ℚ)
    (h : 1-4*p ≤ 2*j ∧ 0 ≤ j ∧ 4*p-2 ≤ j ∧ 2*j ≤ 1+3*p) :
    ∃ xs : List Bool, 0 < xs.length ∧ (xs.count true : ℚ) = p*xs.length ∧
      (walk H xs).1 = H ∧ ((walk H xs).2.1 : ℚ) = j*xs.length := by
  obtain ⟨a,b,c,d,ha,hb,hc,hd,hl,hu,hj⟩ := counts_of_point p j h
  obtain ⟨n,A,B,C,D,hn,hA,hB,hC,hD⟩ := common_counts a b c d ha hb hc hd
  obtain ⟨xs,len,count,ret⟩ := vertex_mixtures A B C D
  have length : (xs.length : ℚ) = n := by
    rw [len]; push_cast; rw [hA,hB,hC,hD]
    linear_combination (n : ℚ)*hl
  refine ⟨xs,?_,?_,?_,?_⟩
  · have hlen : xs.length = n := by exact_mod_cast length
    omega
  · rw [count,length]; push_cast; rw [hB,hC,hD]
    linear_combination (n : ℚ)*hu
  · rw [ret]
  · rw [ret,length]; dsimp; push_cast; rw [hA,hD]
    linear_combination (n : ℚ)*hj

theorem native_rational_point_period (w : ℤ) (hw : w=1 ∨ w=2) (p j : ℚ)
    (h : 1-4*p ≤ 2*j ∧ 0 ≤ j ∧ 4*p-2 ≤ j ∧ 2*j ≤ 1+3*p) :
    ∃ xs : List Bool, 0 < xs.length ∧ (xs.count true : ℚ) = p*xs.length ∧
      let z := (xs.map (reserve w)).foldl (tick w) (high w,0,0)
      z.1 = high w ∧ (z.2.1 : ℚ) = j*xs.length := by
  obtain ⟨xs,len,c,s,work⟩ := rational_point_period p j h
  refine ⟨xs,len,c,?_⟩
  dsimp only
  have full := native_walk w hw H xs 0 0
  change (xs.map _).foldl _ (high w,0,0) = _ at full
  rw [full]
  simpa [s,registers] using work

private def index : Site → Fin 7
  | H => 0 | bankDown => 1 | bothDown => 2 | light => 3
  | bankUp => 4 | pairedLight => 5 | bypass => 6

/-- Encodes a minimizing path. Bit k selects the k-th offer; the last bit is the delimiter. -/
private def witnessRow : Face → Site → Fin 7 → ℕ
  | .low, H => ![1,2,4,8,16,32,12]
  | .low, bankDown => ![10,1,2,4,8,16,6]
  | .low, bothDown => ![5,9,1,2,4,8,3]
  | .low, light => ![8,16,32,1,2,4,96]
  | .low, bankUp => ![4,8,16,32,1,2,48]
  | .low, pairedLight => ![2,4,8,16,32,1,24]
  | .low, bypass => ![2,4,8,16,32,64,1]
  | .nonnegative, H => ![1,2,4,8,16,32,12]
  | .nonnegative, bankDown => ![3,1,2,4,8,16,6]
  | .nonnegative, bothDown => ![5,9,1,2,4,8,3]
  | .nonnegative, light => ![8,16,32,1,2,4,96]
  | .nonnegative, bankUp => ![4,8,16,32,1,2,48]
  | .nonnegative, pairedLight => ![2,4,8,16,32,1,24]
  | .nonnegative, bypass => ![2,4,8,16,32,64,1]
  | .high, H => ![1,2,4,8,24,56,12]
  | .high, bankDown => ![3,1,2,4,12,28,6]
  | .high, bothDown => ![7,11,1,2,6,14,3]
  | .high, light => ![15,23,39,1,3,7,103]
  | .high, bankUp => ![7,11,19,35,1,3,51]
  | .high, pairedLight => ![3,5,9,17,49,1,25]
  | .high, bypass => ![3,5,9,17,49,113,1]
  | .ceiling, H => ![1,2,4,8,16,32,12]
  | .ceiling, bankDown => ![32,1,2,4,8,16,6]
  | .ceiling, bothDown => ![16,32,1,2,4,8,3]
  | .ceiling, light => ![8,16,32,1,2,4,96]
  | .ceiling, bankUp => ![4,8,16,32,1,2,48]
  | .ceiling, pairedLight => ![2,4,8,16,32,1,24]
  | .ceiling, bypass => ![2,4,8,16,32,64,1]

def boundaryWord (f : Face) (s t : Site) : List Bool :=
  let code := witnessRow f s (index t)
  (List.range code.log2).map (fun k => code.testBit k)

/-- Signed slack of the displayed path connecting the two boundary states. -/
def boundary (f : Face) (s t : Site) : ℤ :=
  let w := boundaryWord f s t
  slack f w.length (w.count true) (walk s w).2.1

set_option maxRecDepth 12000 in
private theorem all_boundary_edges (f : Face) (root s : Site) (b : Bool) :
    boundary f root (next s b) - boundary f root s ≤ slack f 1 (if b then 1 else 0) (items s b) := by
  cases f <;> cases root <;> cases s <;> cases b <;> decide

private theorem relative_bound (f : Face) (root s : Site) (xs : List Bool) :
    boundary f root (walk s xs).1 - boundary f root s ≤
      slack f xs.length (xs.count true) (walk s xs).2.1 := by
  induction xs generalizing s with
  | nil => cases f <;> simp [walk,slack]
  | cons b bs ih =>
    have tail := ih (next s b)
    have edge := all_boundary_edges f root s b
    cases f <;> cases b <;> simp [walk,slack] at edge tail ⊢ <;> omega

set_option maxRecDepth 12000 in
/-- The best face correction for *any* fixed input and output scheduling states.
The displayed path attains it in at most six ticks; every compatible finite word obeys it. -/
theorem boundary_minimum (f : Face) (s t : Site) :
    let tight := boundaryWord f s t
    tight.length ≤ 6 ∧ (walk s tight).1 = t ∧
      slack f tight.length (tight.count true) (walk s tight).2.1 = boundary f s t ∧
      ∀ xs : List Bool, (walk s xs).1 = t →
        boundary f s t ≤ slack f xs.length (xs.count true) (walk s xs).2.1 := by
  have hr : (boundaryWord f s t).length ≤ 6 ∧ (walk s (boundaryWord f s t)).1 = t := by
    cases f <;> cases s <;> cases t <;> decide
  refine ⟨hr.1,hr.2,rfl,?_⟩
  intro xs ht
  have h := relative_bound f s s xs
  have zero : boundary f s s = 0 := by cases f <;> cases s <;> decide
  simpa [ht,zero] using h

private theorem registers_injective (w : ℤ) (hw : w=1 ∨ w=2) : Function.Injective (registers w) := by
  intro s t h
  rcases hw with rfl | rfl <;> cases s <;> cases t <;> simp_all [registers,high]

/-- Complete source-cell characterization. It holds for any action selector admitted by
the physical joint comparison, including the original tie priority. -/
theorem native_frequency_current_iff (w : ℤ) (hw : w=1 ∨ w=2)
    (select : Control → ℤ → Pair)
    (hs : ∀ s r, cell s.d s.p s.p s.q r (select s r).1 (select s r).2)
    (p j : ℚ) :
    (∃ xs : List Bool, 0 < xs.length ∧ (xs.count true : ℚ) = p*xs.length ∧
      let z := xs.foldl (fun (z : Control × ℤ × ℤ) b =>
        let a := select z.1 (reserve w b)
        let t := work z.1 a
        (advance w z.1 a,z.2.1+t,z.2.2+(if t=0 then 1 else 0))) (high w,0,0)
      z.1 = high w ∧ (z.2.1 : ℚ) = j*xs.length) ↔
      1-4*p ≤ 2*j ∧ 0 ≤ j ∧ 4*p-2 ≤ j ∧ 2*j ≤ 1+3*p := by
  have hselect : select = choose := by
    funext s r
    exact (AtlasWhitebox.RDT.ReciprocalDrive.cell_iff s r _).mp (hs s r)
  subst select
  have convert (xs : List Bool) :
      xs.foldl (fun (z : Control × ℤ × ℤ) b =>
        let a := choose z.1 (reserve w b)
        let t := work z.1 a
        (advance w z.1 a,z.2.1+t,z.2.2+(if t=0 then 1 else 0))) (high w,0,0) =
      (xs.map (reserve w)).foldl (tick w) (high w,0,0) := by rw [List.foldl_map]; rfl
  simp_rw [convert]
  constructor
  · rintro ⟨xs,hlen,count,returnH,work⟩
    have full := native_walk w hw H xs 0 0
    change (xs.map _).foldl _ (high w,0,0) = _ at full
    rw [full] at returnH work
    have hback := registers_injective w hw (show registers w (walk H xs).1 = registers w H from returnH)
    simp only [zero_add] at work
    obtain ⟨h₁,h₂,h₃,h₄⟩ := closed_faces H xs hback
    have l₁ : (xs.length:ℚ)-4*(xs.count true:ℚ) ≤ 2*((walk H xs).2.1:ℚ) := by exact_mod_cast h₁
    have l₂ : (0:ℚ) ≤ ((walk H xs).2.1:ℚ) := by exact_mod_cast h₂
    have l₃ : 4*(xs.count true:ℚ)-2*(xs.length:ℚ) ≤ ((walk H xs).2.1:ℚ) := by exact_mod_cast h₃
    have l₄ : 2*((walk H xs).2.1:ℚ) ≤ (xs.length:ℚ)+3*(xs.count true:ℚ) := by exact_mod_cast h₄
    have hn : (0:ℚ) < xs.length := by exact_mod_cast hlen
    rw [count,work] at l₁ l₃ l₄
    rw [work] at l₂
    refine ⟨(mul_le_mul_iff_left₀ hn).mp ?_,(mul_le_mul_iff_left₀ hn).mp ?_,
      (mul_le_mul_iff_left₀ hn).mp ?_,(mul_le_mul_iff_left₀ hn).mp ?_⟩ <;> linarith
  · exact native_rational_point_period w hw p j

end AtlasWhitebox.RDT.ReciprocalCurrentSpectrum
