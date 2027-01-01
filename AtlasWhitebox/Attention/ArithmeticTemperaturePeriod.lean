import AtlasWhitebox.Attention.TemperatureReadoutEquivalence
import SequenceOptim.Attention.SoftmaxQueryRank

/-!
# Exact periodicity of softmax readouts on two arithmetic progressions

The two score tables have common nonzero spacing, arbitrary starts and possibly different
lengths. The scalar response curves agree exactly when both value tables repeat the same
pattern of length the greatest common divisor of their lengths.
-/
namespace AtlasWhitebox.Attention.ArithmeticTemperaturePeriod
open SequenceOptim.Attention

open scoped BigOperators
open Finset AtlasWhitebox.Attention.TemperatureReadoutEquivalence
open AtlasWhitebox.Superposition.TropicalSoftmaxTopKBridge
noncomputable section

def periodicValue {m : ℕ} [NeZero m] (v : Fin m → ℝ) (k : ℕ) : ℝ :=
  v ⟨k % m, Nat.mod_lt _ (NeZero.pos _)⟩

def numerator {m : ℕ} (v : Fin m → ℝ) (u : ℝ) : ℝ :=
  ∑ i, Real.exp (u * (i.val : ℝ)) * v i

def periodRead {m : ℕ} (v : Fin m → ℝ) (u : ℝ) : ℝ :=
  numerator v u / numerator (fun _ : Fin m => 1) u

private theorem head_eq_period {m : ℕ} [NeZero m] (v : Fin m → ℝ) (a h β : ℝ) :
    readout β (fun i : Fin m => a + (i.val : ℝ) * h) v = periodRead v (β * h) := by
  have hs : (fun i : Fin m => a + (i.val : ℝ) * h) = fun i => (i.val : ℝ) * h + a :=
    funext fun _ => add_comm _ _
  rw [hs]
  unfold readout
  simp_rw [softmax_shift_invariant]
  unfold softmax periodRead numerator
  simp_rw [show ∀ i : Fin m, β * ((i.val : ℝ) * h) = β * h * (i.val : ℝ) from fun i => by ring]
  simp only [mul_one, Finset.sum_div]
  exact sum_congr rfl fun i _ => by ring

private theorem tile_numerator {k m : ℕ} [NeZero m] (v : Fin m → ℝ) (u : ℝ) :
    numerator (fun i : Fin (k*m) => periodicValue v i.val) u =
      (∑ b : Fin k, Real.exp (u * ((m : ℝ) * (b.val : ℝ)))) * numerator v u := by
  unfold numerator
  rw [← Equiv.sum_comp (finProdFinEquiv : Fin k × Fin m ≃ Fin (k*m))
    (fun i => Real.exp (u * (i.val : ℝ)) * periodicValue v i.val), Fintype.sum_prod_type,
    Finset.sum_mul]
  apply sum_congr rfl
  intro b _
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  change Real.exp (u * ((i.val + m * b.val : ℕ) : ℝ)) * periodicValue v (i.val + m * b.val) = _
  have hi : periodicValue v (i.val + m * b.val) = v i := by
    unfold periodicValue
    congr 1
    apply Fin.ext
    exact (Nat.add_mul_mod_self_left _ _ _).trans (Nat.mod_eq_of_lt i.isLt)
  rw [hi, Nat.cast_add, Nat.cast_mul, mul_add, Real.exp_add]
  ring

private theorem tiled {m L : ℕ} [NeZero m] [NeZero L] (hm : m ∣ L) (v : Fin m → ℝ) (u : ℝ) :
    periodRead (fun i : Fin L => periodicValue v i.val) u = periodRead v u := by
  obtain ⟨k, hk⟩ := hm
  rw [Nat.mul_comm] at hk
  subst L
  have hk : k ≠ 0 := by intro h; exact NeZero.ne (k*m) (by rw [h, Nat.zero_mul])
  letI : NeZero k := ⟨hk⟩
  have hpos : 0 < ∑ b : Fin k, Real.exp (u * ((m : ℝ) * b.val)) :=
    sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty
  unfold periodRead
  rw [tile_numerator]
  have hd := tile_numerator (k := k) (fun _ : Fin m => (1 : ℝ)) u
  simp only [periodicValue] at hd
  rw [hd, mul_div_mul_left _ _ hpos.ne']

private theorem same_grid {m : ℕ} [NeZero m] (v w : Fin m → ℝ) :
    (∀ u, periodRead v u = periodRead w u) ↔ v = w := by
  refine ⟨fun h => ?_, fun he _ => by rw [he]⟩
  let q (i : Fin m) := (i.val : ℝ)
  have hq : StrictMono q := by
    intro i j h
    change (i.val : ℝ) < (j.val : ℝ)
    exact_mod_cast (show i.val < j.val from h)
  have hz (i : Fin m) : ∑ j, (v j - w j) * Real.exp (q j * q i) = 0 := by
    have hd : numerator (fun _ : Fin m => 1) (q i) ≠ 0 := by
      simpa [numerator] using (softmax_denom_pos (q i) q).ne'
    have hnum := (div_left_inj' hd).mp (h (q i))
    calc
      _ = numerator v (q i) - numerator w (q i) := by
        unfold numerator
        rw [← sum_sub_distrib]
        exact sum_congr rfl fun j _ => by dsimp [q]; rw [mul_comm (j.val : ℝ) (i.val : ℝ)]; ring
      _ = 0 := sub_eq_zero.mpr hnum
  have hh := SoftmaxQueryRank.exponential_coefficients_zero q q (fun i => v i - w i)
    hq hq.injective hz
  exact funext fun i => sub_eq_zero.mp (hh i)

/-- A comparison of all temperatures is a finite comparison of residue classes. -/
theorem all_iff_common_period {m n : ℕ} [NeZero m] [NeZero n] (a b h : ℝ) (hh : h ≠ 0)
    (v : Fin m → ℝ) (w : Fin n → ℝ) :
    (∀ β, readout β (fun i : Fin m => a + (i.val : ℝ) * h) v =
      readout β (fun j : Fin n => b + (j.val : ℝ) * h) w) ↔
    ∀ (i : Fin m) (j : Fin n), i.val % (m.gcd n) = j.val % (m.gcd n) → v i = w j := by
  let L := m.lcm n
  letI : NeZero L := ⟨Nat.lcm_ne_zero (NeZero.ne _) (NeZero.ne _)⟩
  let V (k : Fin L) := periodicValue v k.val
  let W (k : Fin L) := periodicValue w k.val
  have he : (∀ β, readout β (fun i : Fin m => a + (i.val : ℝ) * h) v =
      readout β (fun j : Fin n => b + (j.val : ℝ) * h) w) ↔ V = W := by
    simp_rw [head_eq_period]
    rw [← same_grid V W]
    have hV (u : ℝ) : periodRead V u = periodRead v u := tiled (Nat.dvd_lcm_left _ _) _ _
    have hW (u : ℝ) : periodRead W u = periodRead w u := tiled (Nat.dvd_lcm_right _ _) _ _
    simp_rw [hV, hW]
    exact ⟨fun H u => by simpa [hh] using H (u / h), fun H β => H _⟩
  rw [he]
  constructor
  · intro hVW i j hij
    let k := Nat.chineseRemainder' (show i.val ≡ j.val [MOD m.gcd n] from hij)
    let p : Fin L := ⟨k.val, Nat.chineseRemainder'_lt_lcm hij (NeZero.ne _) (NeZero.ne _)⟩
    have hi : k.val % m = i.val := Eq.trans k.property.1 (Nat.mod_eq_of_lt i.isLt)
    have hj : k.val % n = j.val := Eq.trans k.property.2 (Nat.mod_eq_of_lt j.isLt)
    simpa [V, W, p, periodicValue, hi, hj] using congrFun hVW p
  · intro hc
    funext p
    apply hc
    exact (Nat.mod_mod_of_dvd p.val (Nat.gcd_dvd_left m n)).trans
      (Nat.mod_mod_of_dvd p.val (Nat.gcd_dvd_right m n)).symm

end
end AtlasWhitebox.Attention.ArithmeticTemperaturePeriod
