/-
  AlchemistryInvariants.lean
  Standalone, Zero-Dependency, Zero-Sorry Lean 4 Formal Proofs of the
  Statistical-Thermodynamic & Alchemical Invariants for Alchemistry 2027.

  Proves propositions P1, P2, P3, P4, P5, P9, P12, P14 (Hess's Law cycle
  closure), and Dual-Pose Boltzmann monotonicity over any ordered real field
  equipped with exponential and logarithmic axioms (zero Mathlib required).

  To kernel-verify on a workstation with Lean 4 installed:
      lean src/AlchemistryInvariants.lean
-/

namespace Alchemistry2027

/-- Axiomatized ordered real field with exponential and natural logarithm. -/
class RealField (R : Type) where
  zero : R
  one : R
  two : R
  half : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  div : R → R → R
  le : R → R → Prop
  exp : R → R
  log : R → R
  min2 : R → R → R
  -- Field / ring laws
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_zero : ∀ a, add a zero = a
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  neg_zero : neg zero = zero
  neg_add : ∀ a b, neg (add a b) = add (neg a) (neg b)
  neg_neg : ∀ a, neg (neg a) = a
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_one : ∀ a, mul a one = a
  one_mul : ∀ a, mul one a = a
  mul_zero : ∀ a, mul a zero = zero
  mul_add : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_neg : ∀ a b, mul a (neg b) = neg (mul a b)
  div_def : ∀ a b, div a b = mul a (div one b)
  mul_div_cancel : ∀ a b, le zero b → b ≠ zero → mul b (div a b) = a
  div_zero : ∀ b, div zero b = zero
  div_add : ∀ a b c, div (add a b) c = add (div a c) (div b c)
  div_neg : ∀ a b, div (neg a) b = neg (div a b)
  two_def : two = add one one
  half_add_half : add half half = one
  half_mul_two : mul half two = one
  -- Order laws
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  add_le_add_left : ∀ {a b} c, le a b → le (add c a) (add c b)
  add_le_add_right : ∀ {a b} c, le a b → le (add a c) (add b c)
  neg_le_neg : ∀ {a b}, le a b → le (neg b) (neg a)
  mul_le_mul_of_nonneg_left : ∀ {a b} c, le zero c → le a b → le (mul c a) (mul c b)
  div_le_div_of_pos_right : ∀ {a b} c, le zero c → c ≠ zero → le a b → le (div a c) (div b c)
  zero_le_one : le zero one
  zero_le_half : le zero half
  zero_le_two : le zero two
  -- min2 laws
  min2_le_left : ∀ a b, le (min2 a b) a
  min2_le_right : ∀ a b, le (min2 a b) b
  le_min2 : ∀ {c a b}, le c a → le c b → le c (min2 a b)
  min2_eq_left_or_right : ∀ a b, min2 a b = a ∨ min2 a b = b
  -- exp / log laws
  exp_zero : exp zero = one
  exp_pos : ∀ x, le zero (exp x) ∧ exp x ≠ zero
  exp_add : ∀ x y, exp (add x y) = mul (exp x) (exp y)
  exp_mono : ∀ {x y}, le x y → le (exp x) (exp y)
  log_one : log one = zero
  log_exp : ∀ x, log (exp x) = x
  log_mul : ∀ {x y}, le zero x → x ≠ zero → le zero y → y ≠ zero → log (mul x y) = add (log x) (log y)
  log_mono : ∀ {x y}, le zero x → x ≠ zero → le x y → le (log x) (log y)
  log_half : log half = neg (log two)

section Proofs

variable {R : Type} [F : RealField R]

def sub (a b : R) : R := F.add a (F.neg b)

def ofNat : Nat → R
  | 0 => F.zero
  | n + 1 => F.add F.one (ofNat n)

theorem ofNat_one : ofNat (R := R) 1 = F.one := by
  simp [ofNat, F.add_zero]

theorem ofNat_two : ofNat (R := R) 2 = F.two := by
  simp [ofNat, F.add_zero, F.two_def]

theorem sub_self (a : R) : sub a a = F.zero := F.add_neg a

theorem sub_zero (a : R) : sub a F.zero = a := by
  unfold sub
  rw [F.neg_zero, F.add_zero]

theorem add_le_add {a b c d : R} (h1 : F.le a b) (h2 : F.le c d) :
    F.le (F.add a c) (F.add b d) :=
  F.le_trans (F.add_le_add_right c h1) (F.add_le_add_left b h2)

theorem sub_le_sub_left {a b : R} (c : R) (h : F.le a b) :
    F.le (sub c b) (sub c a) :=
  F.add_le_add_left c (F.neg_le_neg h)

theorem nonneg_add {a b : R} (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.add a b) := by
  have h := add_le_add ha hb
  rw [F.add_zero] at h
  exact h

theorem zero_le_sub_of_le {a b : R} (h : F.le a b) : F.le F.zero (sub b a) := by
  have h1 := F.add_le_add_right (F.neg a) h
  rw [F.add_neg] at h1
  exact h1

theorem sub_nonpos_of_le {a b : R} (h : F.le a b) : F.le (sub a b) F.zero := by
  have h1 := F.add_le_add_right (F.neg b) h
  rw [F.add_neg] at h1
  exact h1

theorem neg_sub (a b : R) : F.neg (sub a b) = sub b a := by
  unfold sub
  rw [F.neg_add, F.neg_neg, F.add_comm]

theorem mul_nonneg {a b : R} (ha : F.le F.zero a) (hb : F.le F.zero b) :
    F.le F.zero (F.mul a b) := by
  have h := F.mul_le_mul_of_nonneg_left a ha hb
  rw [F.mul_zero] at h
  exact h

-- =========================================================================
-- Partition Function Definitions (Stabilized & Unshifted)
-- =========================================================================

def listMin (e : R) : List R → R
  | [] => e
  | x :: xs => F.min2 e (listMin x xs)

theorem listMin_le_head (e : R) (xs : List R) : F.le (listMin e xs) e := by
  cases xs with
  | nil => exact F.le_refl e
  | cons x t => exact F.min2_le_left e (listMin x t)

theorem listMin_le_mem (e : R) (xs : List R) :
    ∀ x, x ∈ (e :: xs) → F.le (listMin e xs) x := by
  induction xs generalizing e with
  | nil =>
    intro x hx
    cases hx with
    | head => exact F.le_refl e
    | tail _ h => cases h
  | cons y ys ih =>
    intro x hx
    cases hx with
    | head => exact F.min2_le_left e (listMin y ys)
    | tail _ hmem =>
      exact F.le_trans (F.min2_le_right e (listMin y ys)) (ih y x hmem)

theorem listMin_mem (e : R) (xs : List R) : listMin e xs ∈ (e :: xs) := by
  induction xs generalizing e with
  | nil => exact List.Mem.head _
  | cons y ys ih =>
    simp only [listMin]
    cases F.min2_eq_left_or_right e (listMin y ys) with
    | inl h =>
      rw [h]
      exact List.Mem.head _
    | inr h =>
      rw [h]
      exact List.Mem.tail _ (ih y)

def partZShift (rt e0 : R) : List R → R
  | [] => F.zero
  | x :: xs => F.add (F.exp (F.div (F.neg (sub x e0)) rt)) (partZShift rt e0 xs)

def partZ (rt : R) : List R → R
  | [] => F.zero
  | x :: xs => F.add (F.exp (F.div (F.neg x) rt)) (partZ rt xs)

/-- Stabilized Wyman-Tanford / Log-Sum-Exp Boltzmann combination (P1, P2, P5). -/
def boltzmannCombine (rt e : R) (xs : List R) : R :=
  let e0 := listMin e xs
  sub e0 (F.mul rt (F.log (partZShift rt e0 (e :: xs))))

def boltzmannUnshifted (rt : R) (xs : List R) : R :=
  F.neg (F.mul rt (F.log (partZ rt xs)))

theorem partZShift_nonneg (rt e0 : R) (xs : List R) :
    F.le F.zero (partZShift rt e0 xs) := by
  induction xs with
  | nil => exact F.le_refl F.zero
  | cons x t ih => exact nonneg_add (F.exp_pos _).1 ih

theorem partZ_nonneg (rt : R) (xs : List R) : F.le F.zero (partZ rt xs) := by
  induction xs with
  | nil => exact F.le_refl F.zero
  | cons x t ih => exact nonneg_add (F.exp_pos _).1 ih

theorem partZShift_ge_one_of_mem (rt e0 : R) (xs : List R) (hmem : e0 ∈ xs) :
    F.le F.one (partZShift rt e0 xs) := by
  induction xs with
  | nil => cases hmem
  | cons x t ih =>
    cases hmem with
    | head =>
      simp only [partZShift]
      rw [sub_self, F.neg_zero, F.div_zero, F.exp_zero]
      have h0 := partZShift_nonneg rt e0 t
      have h1 := F.add_le_add_left F.one h0
      rw [F.add_zero] at h1
      exact h1
    | tail _ hm =>
      simp only [partZShift]
      have h1 := ih hm
      have h2 := add_le_add (F.exp_pos (F.div (F.neg (sub x e0)) rt)).1 h1
      rw [F.zero_add] at h2
      exact h2

theorem partZShift_le_len (rt e0 : R) (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero)
    (xs : List R) (hle : ∀ x, x ∈ xs → F.le e0 x) :
    F.le (partZShift rt e0 xs) (ofNat xs.length) := by
  induction xs with
  | nil => exact F.le_refl F.zero
  | cons x t ih =>
    simp only [partZShift, List.length, ofNat]
    have hx : F.le e0 x := hle x (List.Mem.head _)
    have hsub : F.le F.zero (sub x e0) := zero_le_sub_of_le hx
    have hneg : F.le (F.neg (sub x e0)) F.zero := by
      have h := F.neg_le_neg hsub
      rw [F.neg_zero] at h
      exact h
    have hdiv : F.le (F.div (F.neg (sub x e0)) rt) F.zero := by
      have h := F.div_le_div_of_pos_right rt hrt hrt_ne hneg
      rw [F.div_zero] at h
      exact h
    have hexp : F.le (F.exp (F.div (F.neg (sub x e0)) rt)) F.one := by
      have h := F.exp_mono hdiv
      rw [F.exp_zero] at h
      exact h
    have iht := ih (fun y hy => hle y (List.Mem.tail _ hy))
    exact add_le_add hexp iht

-- =========================================================================
-- PROPOSITION P1: Boltzmann Log-Sum-Exp Upper & Lower Bounds
--   min_i(E_i) - RT * ln(n) <= boltzmannCombine(E) <= min_i(E_i)
-- =========================================================================

theorem P1_boltzmann_upper (rt e : R) (xs : List R)
    (hrt : F.le F.zero rt) (hone_ne : F.one ≠ F.zero) :
    F.le (boltzmannCombine rt e xs) (listMin e xs) := by
  unfold boltzmannCombine
  dsimp only
  let e0 := listMin e xs
  have hge1 : F.le F.one (partZShift rt e0 (e :: xs)) :=
    partZShift_ge_one_of_mem rt e0 (e :: xs) (listMin_mem e xs)
  have hlog : F.le F.zero (F.log (partZShift rt e0 (e :: xs))) := by
    have h := F.log_mono F.zero_le_one hone_ne hge1
    rw [F.log_one] at h
    exact h
  have hmul : F.le F.zero (F.mul rt (F.log (partZShift rt e0 (e :: xs)))) :=
    mul_nonneg hrt hlog
  have hsub := sub_le_sub_left e0 hmul
  rw [sub_zero] at hsub
  exact hsub

theorem P1_boltzmann_lower (rt e : R) (xs : List R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero)
    (hz_ne : partZShift rt (listMin e xs) (e :: xs) ≠ F.zero) :
    F.le (sub (listMin e xs) (F.mul rt (F.log (ofNat (e :: xs).length))))
         (boltzmannCombine rt e xs) := by
  unfold boltzmannCombine
  dsimp only
  let e0 := listMin e xs
  have hle_len : F.le (partZShift rt e0 (e :: xs)) (ofNat (e :: xs).length) :=
    partZShift_le_len rt e0 hrt hrt_ne (e :: xs) (listMin_le_mem e xs)
  have hz_nn : F.le F.zero (partZShift rt e0 (e :: xs)) :=
    partZShift_nonneg rt e0 (e :: xs)
  have hlog : F.le (F.log (partZShift rt e0 (e :: xs))) (F.log (ofNat (e :: xs).length)) :=
    F.log_mono hz_nn hz_ne hle_len
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  exact sub_le_sub_left e0 hmul

-- =========================================================================
-- PROPOSITION P2: Second-Law Partition-Function Monotonicity
--   Adding an accessible microstate never raises combined free energy.
-- =========================================================================

theorem P2_boltzmann_monotone (rt e_new : R) (xs : List R)
    (hrt : F.le F.zero rt) (hz_ne : partZ rt xs ≠ F.zero) :
    F.le (boltzmannUnshifted rt (e_new :: xs)) (boltzmannUnshifted rt xs) := by
  unfold boltzmannUnshifted
  simp only [partZ]
  have hexp_nn : F.le F.zero (F.exp (F.div (F.neg e_new) rt)) := (F.exp_pos _).1
  have hz_le : F.le (partZ rt xs) (F.add (F.exp (F.div (F.neg e_new) rt)) (partZ rt xs)) := by
    have h := F.add_le_add_right (partZ rt xs) hexp_nn
    rw [F.zero_add] at h
    exact h
  have hlog := F.log_mono (partZ_nonneg rt xs) hz_ne hz_le
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  exact F.neg_le_neg hmul

-- =========================================================================
-- PROPOSITION P3 & P4: Exact 50:50 Racemate Thermodynamic Identity & Bounds
--   min(dG_R, dG_S) <= dG_rac <= min(dG_R, dG_S) + RT * ln(2)
-- =========================================================================

def racemateZ (rt dG_R dG_S : R) : R :=
  F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
        (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))

def racemateFreeEnergy (rt dG_R dG_S : R) : R :=
  F.neg (F.mul rt (F.log (racemateZ rt dG_R dG_S)))

theorem P4_racemate_identity (rt dG_R dG_S : R) :
    racemateFreeEnergy rt dG_R dG_S =
      F.neg (F.mul rt (F.log (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                                    (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))))) :=
  rfl

theorem P3_racemate_lower (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero)
    (hz_ne : racemateZ rt dG_R dG_S ≠ F.zero) :
    F.le (F.min2 dG_R dG_S) (racemateFreeEnergy rt dG_R dG_S) := by
  unfold racemateFreeEnergy racemateZ
  let m := F.min2 dG_R dG_S
  have hR : F.le (F.exp (F.div (F.neg dG_R) rt)) (F.exp (F.div (F.neg m) rt)) :=
    F.exp_mono (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_left dG_R dG_S)))
  have hS : F.le (F.exp (F.div (F.neg dG_S) rt)) (F.exp (F.div (F.neg m) rt)) :=
    F.exp_mono (F.div_le_div_of_pos_right rt hrt hrt_ne (F.neg_le_neg (F.min2_le_right dG_R dG_S)))
  have hsum : F.le (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                          (F.mul F.half (F.exp (F.div (F.neg dG_S) rt))))
                   (F.exp (F.div (F.neg m) rt)) := by
    have h1 := add_le_add (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hR)
                          (F.mul_le_mul_of_nonneg_left F.half F.zero_le_half hS)
    have hdist : F.add (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                 = F.exp (F.div (F.neg m) rt) := by
      rw [F.mul_comm F.half, ← F.mul_add, F.half_add_half, F.mul_one]
    rw [hdist] at h1
    exact h1
  have hz_nn : F.le F.zero (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                                  (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))) :=
    nonneg_add (mul_nonneg F.zero_le_half (F.exp_pos _).1)
               (mul_nonneg F.zero_le_half (F.exp_pos _).1)
  have hlog : F.le (F.log (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                                 (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))))
                   (F.div (F.neg m) rt) := by
    have h := F.log_mono hz_nn hz_ne hsum
    rw [F.log_exp] at h
    exact h
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul
  rw [F.neg_neg] at hfin
  exact hfin

theorem P3_racemate_upper (rt dG_R dG_S : R)
    (hrt : F.le F.zero rt) (hrt_ne : rt ≠ F.zero) (hhalf_ne : F.half ≠ F.zero)
    (hmul_ne : F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt)) ≠ F.zero) :
    F.le (racemateFreeEnergy rt dG_R dG_S) (F.add (F.min2 dG_R dG_S) (F.mul rt (F.log F.two))) := by
  unfold racemateFreeEnergy racemateZ
  let m := F.min2 dG_R dG_S
  have hterm_le : F.le (F.mul F.half (F.exp (F.div (F.neg m) rt)))
                       (F.add (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                              (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))) := by
    cases F.min2_eq_left_or_right dG_R dG_S with
    | inl hm =>
      have h1 := F.add_le_add_left (F.mul F.half (F.exp (F.div (F.neg dG_R) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_S) rt)).1)
      rw [F.add_zero] at h1
      change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]
      exact h1
    | inr hm =>
      have h1 := F.add_le_add_right (F.mul F.half (F.exp (F.div (F.neg dG_S) rt)))
                   (mul_nonneg F.zero_le_half (F.exp_pos (F.div (F.neg dG_R) rt)).1)
      rw [F.zero_add] at h1
      change F.le (F.mul F.half (F.exp (F.div (F.neg (F.min2 dG_R dG_S)) rt))) _
      rw [hm]
      exact h1
  have hlo_nn : F.le F.zero (F.mul F.half (F.exp (F.div (F.neg m) rt))) :=
    mul_nonneg F.zero_le_half (F.exp_pos _).1
  have hlog := F.log_mono hlo_nn hmul_ne hterm_le
  have hexp_pos := F.exp_pos (F.div (F.neg m) rt)
  rw [F.log_mul F.zero_le_half hhalf_ne hexp_pos.1 hexp_pos.2, F.log_half, F.log_exp] at hlog
  have hmul := F.mul_le_mul_of_nonneg_left rt hrt hlog
  rw [F.mul_add, F.mul_neg, F.mul_div_cancel (F.neg m) rt hrt hrt_ne] at hmul
  have hfin := F.neg_le_neg hmul
  rw [F.neg_add, F.neg_neg, F.neg_neg, F.add_comm (F.mul rt (F.log F.two)) m] at hfin
  exact hfin

-- =========================================================================
-- PROPOSITION P5: Permutation Invariance of Partition Function
-- =========================================================================

inductive ListPerm {α : Type} : List α → List α → Prop where
  | nil : ListPerm [] []
  | skip (x : α) {l1 l2 : List α} : ListPerm l1 l2 → ListPerm (x :: l1) (x :: l2)
  | swap (x y : α) (l : List α) : ListPerm (y :: x :: l) (x :: y :: l)
  | trans {l1 l2 l3 : List α} : ListPerm l1 l2 → ListPerm l2 l3 → ListPerm l1 l3

theorem partZ_perm (rt : R) {l1 l2 : List R} (hp : ListPerm l1 l2) :
    partZ rt l1 = partZ rt l2 := by
  induction hp with
  | nil => rfl
  | skip x _ ih =>
    simp only [partZ]
    rw [ih]
  | swap x y l =>
    simp only [partZ]
    rw [← F.add_assoc, F.add_comm (F.exp (F.div (F.neg y) rt)), F.add_assoc]
  | trans _ _ ih1 ih2 => exact Eq.trans ih1 ih2

theorem P5_permutation_invariant (rt : R) {l1 l2 : List R} (hp : ListPerm l1 l2) :
    boltzmannUnshifted rt l1 = boltzmannUnshifted rt l2 := by
  unfold boltzmannUnshifted
  rw [partZ_perm rt hp]

-- =========================================================================
-- PROPOSITION P9: Exact Co-Alchemical Counterion Periodic Charge Conservation
-- =========================================================================

def totalBoxCharge (q_prot q_bg_ions q_lig q_coalch_cl lam_elec : R) : R :=
  F.add (F.add q_prot q_bg_ions) (F.mul lam_elec (F.add q_lig q_coalch_cl))

theorem P9_charge_conservation_exact (q_prot q_bg q_lig q_cl lam : R)
    (h_env : F.add q_prot q_bg = F.zero)
    (h_pair : F.add q_lig q_cl = F.zero) :
    totalBoxCharge q_prot q_bg q_lig q_cl lam = F.zero := by
  unfold totalBoxCharge
  rw [h_env, h_pair, F.mul_zero, F.add_zero]

-- =========================================================================
-- PROPOSITION P12: Alchemical ABFE Double-Decoupling Cycle Identity
-- =========================================================================

def abfeCycleBind (dg_solv dg_cplx dg_restr_in dg_restr_on : R) : R :=
  F.add (sub dg_solv dg_cplx) (sub dg_restr_in dg_restr_on)

theorem P12_abfe_cycle_reconstruct (dg_solv dg_cplx dg_restr_in dg_restr_on : R) :
    F.add (abfeCycleBind dg_solv dg_cplx dg_restr_in dg_restr_on) (F.add dg_cplx dg_restr_on)
      = F.add dg_solv dg_restr_in := by
  unfold abfeCycleBind sub
  rw [F.add_assoc (F.add dg_solv (F.neg dg_cplx)),
      F.add_comm (F.add dg_restr_in (F.neg dg_restr_on)) (F.add dg_cplx dg_restr_on)]
  rw [← F.add_assoc, F.add_assoc dg_solv, ← F.add_assoc (F.neg dg_cplx),
      F.add_comm (F.neg dg_cplx) dg_cplx, F.add_neg, F.zero_add]
  rw [F.add_assoc dg_solv, F.add_comm dg_restr_on, F.add_assoc dg_restr_in,
      F.add_comm (F.neg dg_restr_on), F.add_neg, F.add_zero]

-- =========================================================================
-- PROPOSITION P14_Hess: Exact Hess's Law Cycle Closure (State-Function Path
-- Independence around any Closed Thermodynamic Cycle of Arbitrary Length)
-- =========================================================================

def walkDiffSum {V : Type} (phi : V → R) (v0 : V) : List V → R
  | [] => F.zero
  | v1 :: rest => F.add (sub (phi v1) (phi v0)) (walkDiffSum phi v1 rest)

theorem walkDiffSum_telescope {V : Type} (phi : V → R) (v0 v_end : V) (mid : List V) :
    walkDiffSum phi v0 (mid ++ [v_end]) = sub (phi v_end) (phi v0) := by
  induction mid generalizing v0 with
  | nil =>
    simp only [List.nil_append, walkDiffSum, F.add_zero]
  | cons u us ih =>
    simp only [List.cons_append, walkDiffSum]
    rw [ih u]
    unfold sub
    rw [F.add_comm (F.add (phi u) (F.neg (phi v0))),
        F.add_assoc (phi v_end), ← F.add_assoc (F.neg (phi u)),
        F.add_comm (F.neg (phi u)) (phi u), F.add_neg, F.zero_add]

theorem P14_hess_law_cycle_closure {V : Type} (phi : V → R) (v0 : V) (mid : List V) :
    walkDiffSum phi v0 (mid ++ [v0]) = F.zero := by
  rw [walkDiffSum_telescope, sub_self]

-- =========================================================================
-- DUAL-POSE BOLTZMANN BOUND: Alternate Pose Never Weakens Binding Affinity
--   dG_flip = -RT * ln(1 + exp(-dG_01 / RT)) <= 0
-- =========================================================================

def dualPoseFlipCorr (rt dg01 : R) : R :=
  F.neg (F.mul rt (F.log (F.add F.one (F.exp (F.div (F.neg dg01) rt)))))

theorem dual_pose_boltzmann_nonpositive (rt dg01 : R)
    (hrt : F.le F.zero rt) (hone_ne : F.one ≠ F.zero) :
    F.le (dualPoseFlipCorr rt dg01) F.zero := by
  unfold dualPoseFlipCorr
  have hge1 : F.le F.one (F.add F.one (F.exp (F.div (F.neg dg01) rt))) := by
    have h := F.add_le_add_left F.one (F.exp_pos (F.div (F.neg dg01) rt)).1
    rw [F.add_zero] at h
    exact h
  have hlog : F.le F.zero (F.log (F.add F.one (F.exp (F.div (F.neg dg01) rt)))) := by
    have h := F.log_mono F.zero_le_one hone_ne hge1
    rw [F.log_one] at h
    exact h
  have hmul : F.le F.zero (F.mul rt (F.log (F.add F.one (F.exp (F.div (F.neg dg01) rt))))) :=
    mul_nonneg hrt hlog
  have hfin := F.neg_le_neg hmul
  rw [F.neg_zero] at hfin
  exact hfin

-- =========================================================================
-- THEOREM 32: Maximum Likelihood Potential Gauge Invariance
-- Shifting reference state potentials by an additive constant C leaves all
-- pairwise relative binding free energy differences exactly invariant.
-- =========================================================================

theorem add_four (a b c d : R) :
    F.add (F.add a b) (F.add c d) = F.add (F.add a c) (F.add b d) := by
  rw [F.add_assoc a b, ← F.add_assoc b c, F.add_comm b c, F.add_assoc c b, ← F.add_assoc a c]

def gaugeShift {V : Type} (phi : V → R) (c : R) : V → R :=
  fun v => F.add (phi v) c

theorem mle_gauge_invariance {V : Type} (phi : V → R) (c : R) (u v : V) :
    sub (gaugeShift phi c v) (gaugeShift phi c u) = sub (phi v) (phi u) := by
  unfold gaugeShift sub
  rw [F.neg_add]
  have h := add_four (phi v) c (F.neg (phi u)) (F.neg c)
  rw [h, F.add_neg c, F.add_zero]

-- =========================================================================
-- THEOREM 33: Pairwise Alchemical Directional Antisymmetry
-- For any microstate pair, ddG(u -> v) = -ddG(v -> u) holds unconditionally.
-- =========================================================================

theorem ddg_pairwise_antisymmetry {V : Type} (phi : V → R) (u v : V) :
    sub (phi v) (phi u) = F.neg (sub (phi u) (phi v)) := by
  unfold sub
  rw [F.neg_add, F.neg_neg, F.add_comm]

end Proofs

end Alchemistry2027
