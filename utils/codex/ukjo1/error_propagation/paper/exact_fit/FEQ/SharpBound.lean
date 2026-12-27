module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Topology.Order.MonotoneConvergence
public import Mathlib.Dynamics.FixedPoints.Topology
public import Mathlib.Topology.Instances.Real.Lemmas

/-! Sharp stability threshold for fitted expectile backups.
The units of the score here agree with the paper (no factor of ten).
I indexes state-action pairs and S indexes states. -/
@[expose] public section
namespace FEQ.Sharp
noncomputable section

def φ (τ x : ℝ) : ℝ := if 0 ≤ x then τ*x else (1-τ)*x
def loss (τ x : ℝ) : ℝ := φ τ x * x

theorem pos_branch (τ : ℝ) {x : ℝ} (hx : 0 ≤ x) : φ τ x = τ*x := ite_eq_left hx
theorem neg_branch (τ : ℝ) {x : ℝ} (hx : x ≤ 0) : φ τ x = (1-τ)*x := by
  rcases hx.eq_or_lt with h|h
  · simp [φ, h]
  · exact ite_eq_right (not_le.mpr h)

private theorem slopes {τ x y : ℝ} (hτ : 1/2 ≤ τ) (h : x ≤ y) :
    (1-τ)*(y-x) ≤ φ τ y - φ τ x ∧ φ τ y - φ τ x ≤ τ*(y-x) := by
  by_cases hy : 0 ≤ y
  · rw [pos_branch τ hy]
    by_cases hx : 0 ≤ x
    · rw [pos_branch τ hx]
      constructor <;> nlinarith
    · rw [neg_branch τ (le_of_not_ge hx)]
      constructor <;> nlinarith
  · rw [neg_branch τ (le_of_not_ge hy), neg_branch τ (h.trans (le_of_not_ge hy))]
    constructor <;> nlinarith

/-- Valid across score breakpoints, including ties. -/
theorem secant {τ : ℝ} (hτ : 1/2 ≤ τ) (x y : ℝ) :
    ∃ a : ℝ, 1-τ ≤ a ∧ a ≤ τ ∧ φ τ x - φ τ y = a*(x-y) := by
  have aux (b c : ℝ) (h : c < b) :
      ∃ a : ℝ, 1-τ ≤ a ∧ a ≤ τ ∧ φ τ b - φ τ c = a*(b-c) := by
    have hp := sub_pos.mpr h
    obtain ⟨hl,hu⟩ := slopes hτ h.le
    exact ⟨_, (le_div_iff₀ hp).2 hl, (div_le_iff₀ hp).2 hu, (div_mul_cancel₀ _ hp.ne').symm⟩
  rcases lt_trichotomy x y with h | h | h
  · obtain ⟨a,l,u,e⟩ := aux y x h
    exact ⟨a,l,u,by linarith⟩
  · exact ⟨τ, by linarith, le_rfl, by simp [h]⟩
  · exact aux x y h

theorem score_strict {τ : ℝ} (ht : 1/2 ≤ τ) (hu : τ < 1) :
    StrictMono (φ τ) := by
  intro x y h
  exact sub_pos.mp ((mul_pos (sub_pos.mpr hu) (sub_pos.mpr h)).trans_le (slopes ht h.le).1)

/-- Upper and lower quadratic models of the asymmetric loss. -/
theorem remainder {τ : ℝ} (ht : 1/2 ≤ τ) (_hu : τ < 1) (x y : ℝ) :
    (1-τ)*(y-x)^2 ≤ loss τ y - loss τ x - 2*φ τ x*(y-x) ∧
    loss τ y - loss τ x - 2*φ τ x*(y-x) ≤ τ*(y-x)^2 := by
  have ax := mul_nonneg (by linarith : 0 ≤ 2*τ-1) (sq_nonneg x)
  have ay := mul_nonneg (by linarith : 0 ≤ 2*τ-1) (sq_nonneg y)
  have ad := mul_nonneg (by linarith : 0 ≤ 2*τ-1) (sq_nonneg (y-x))
  unfold loss
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · rw [pos_branch τ hx, pos_branch τ hy]
    constructor <;> linarith
  · rw [pos_branch τ hx, neg_branch τ (le_of_not_ge hy)]
    have a := mul_nonpos_of_nonneg_of_nonpos (by linarith : 0 ≤ 2*τ-1)
      (mul_nonpos_of_nonneg_of_nonpos hx (le_of_not_ge hy))
    constructor <;> linarith
  · rw [neg_branch τ (le_of_not_ge hx), pos_branch τ hy]
    have a := mul_nonpos_of_nonneg_of_nonpos (by linarith : 0 ≤ 2*τ-1)
      (mul_nonpos_of_nonneg_of_nonpos hy (le_of_not_ge hx))
    constructor <;> linarith
  · rw [neg_branch τ (le_of_not_ge hx), neg_branch τ (le_of_not_ge hy)]
    constructor <;> linarith

/-- After summation the cross term vanishes by the two normal equations. -/
theorem pointwise {τ : ℝ} (ht : 1/2 ≤ τ) (x y u v : ℝ) (h : u-v = x-y) :
    4*τ*(1-τ)*y^2 + 4*(φ τ u - φ τ v)*y ≤ x^2 := by
  obtain ⟨a,hl,hu,e⟩ := secant ht u v
  rw [e,h]
  linarith only [sq_nonneg (x-2*a*y),
    mul_nonneg (mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr hu)) (sq_nonneg y)]

variable {I S : Type} [Fintype I] [Fintype S]

def energy {A : Type} [Fintype A] (μ f : A → ℝ) := ∑ i, μ i * (f i)^2

/-- The two exact fits minimize along the entire line joining them.
This one-dimensional condition follows from optimality over a linear class. -/
def OptimalAlong (τ : ℝ) (μ r y : I → ℝ) :=
  ∀ h : ℝ, (∑ i, μ i * loss τ (r i)) ≤ ∑ i, μ i * loss τ (r i - h*y i)

theorem normal {τ : ℝ} (ht : 1/2 ≤ τ) (hu : τ < 1) {μ r y : I → ℝ}
    (hm : ∀ i, 0 ≤ μ i) (opt : OptimalAlong τ μ r y) :
    ∑ i, μ i * (φ τ (r i) * y i) = 0 := by
  let a := ∑ i, μ i * (φ τ (r i) * y i)
  let b := τ * energy μ y
  have hb : 0 ≤ b := mul_nonneg (by linarith : 0 ≤ τ)
    (Finset.sum_nonneg fun i _ => mul_nonneg (hm i) (sq_nonneg _))
  have quad (h : ℝ) : 2*h*a ≤ h^2*b := by
    have step := (opt h).trans (Finset.sum_le_sum (s := Finset.univ)
      (g := fun i => μ i * loss τ (r i) - 2*h*(μ i*(φ τ (r i)*y i))
        + h^2*τ*(μ i*(y i)^2)) (fun i _ => by
        have c := mul_le_mul_of_nonneg_left (remainder ht hu (r i) (r i - h*y i)).2 (hm i)
        linarith only [c]))
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at step
    unfold a b energy
    linarith only [step]
  change a = 0
  by_contra ha
  have hp : 0 < b+1 := by linarith
  have c := quad (a/(b+1))
  field_simp at c
  nlinarith only [c, sq_pos_of_ne_zero ha, mul_nonneg hb (sq_nonneg a)]

/-- Population V fit, measured on state-action pairs before taking a transition. -/
theorem energy_fit {τ : ℝ} (ht : 1/2 ≤ τ) (hu : τ < 1) {μ q q' v v' : I → ℝ}
    (hm : ∀ i, 0 ≤ μ i)
    (h : OptimalAlong τ μ (q-v) (v-v')) (h' : OptimalAlong τ μ (q'-v') (v-v')) :
    4*τ*(1-τ)*energy μ (v-v') ≤ energy μ (q-q') := by
  have aux : (∑ i, ((4*τ*(1-τ))*(μ i*((v-v') i)^2)
      + 4*((μ i*(φ τ ((q-v) i)*(v-v') i)) - (μ i*(φ τ ((q'-v') i)*(v-v') i)))))
      ≤ energy μ (q-q') := by
    apply Finset.sum_le_sum
    intro i _
    have step := pointwise ht ((q-q') i) ((v-v') i) ((q-v) i) ((q'-v') i)
      (by simp only [Pi.sub_apply]; ring)
    linarith only [mul_le_mul_of_nonneg_left step (hm i)]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      Finset.sum_sub_distrib, normal ht hu hm h, normal ht hu hm h'] at aux
  simpa only [energy, sub_self, mul_zero, add_zero] using aux

def next (P : I → S → ℝ) (y : S → ℝ) (i : I) := ∑ s, P i s * y s

theorem jensen (p y : S → ℝ) (hp : ∀ s, 0 ≤ p s) (hs : ∑ s, p s = 1) :
    (∑ s, p s * y s)^2 ≤ ∑ s, p s * (y s)^2 := by
  let a := ∑ s, p s*y s
  have h : 0 ≤ ∑ s, (p s*(y s)^2 - 2*a*(p s*y s) + a^2*p s) :=
    Finset.sum_nonneg (fun s _ => by linarith only [mul_nonneg (hp s) (sq_nonneg (y s-a))])
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hs] at h
  change a^2 ≤ _
  change 0 ≤ _ - 2*a*a + a^2*1 at h
  linarith only [h]

/-- No disintegration lemma needed: stationarity tested against every state function. -/
def Stationary (μ : I → ℝ) (s : I → S) (P : I → S → ℝ) :=
  ∀ f : S → ℝ, (∑ i, μ i * next P f i) = ∑ i, μ i * f (s i)

def update (γ : ℝ) (r : I → ℝ) (P : I → S → ℝ) (v : S → ℝ) (i : I) :=
  r i + γ * next P v i

/-- Global bound for two exact fitted cycles, including all sign changes.
q, q' are arbitrary tabular inputs and v, v' the corresponding V fits. -/
theorem fitted_cycle {τ : ℝ} (ht : 1/2 ≤ τ) (hu : τ < 1)
    (γ : ℝ) (μ r q q' : I → ℝ) (s : I → S) (P : I → S → ℝ) (v v' : S → ℝ)
    (hm : ∀ i, 0 ≤ μ i) (hp : ∀ i j, 0 ≤ P i j) (hs : ∀ i, ∑ j, P i j = 1)
    (hd : Stationary μ s P)
    (hv : OptimalAlong τ μ (q-v ∘ s) (v ∘ s-v' ∘ s))
    (hv' : OptimalAlong τ μ (q'-v' ∘ s) (v ∘ s-v' ∘ s)) :
    4*τ*(1-τ)*energy μ (update γ r P v - update γ r P v') ≤ γ^2 * energy μ (q-q') := by
  have hy := energy_fit ht hu hm hv hv'
  have e : energy μ (update γ r P v - update γ r P v') ≤
      γ^2*energy μ (v ∘ s-v' ∘ s) := by
    have a := hd (fun j => ((v-v') j)^2)
    unfold energy
    rw [show (∑ i, μ i * ((v ∘ s-v' ∘ s) i)^2) = ∑ i, μ i * next P (fun j => ((v-v') j)^2) i
          from a.symm, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro i _
    have c := mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (jensen (P i) (v-v') (hp i) (hs i)) (hm i)) (sq_nonneg γ)
    have id : (update γ r P v - update γ r P v') i = γ * next P (v-v') i := by
      simp only [Pi.sub_apply, update, next, mul_sub, Finset.sum_sub_distrib]
      ring
    rw [id, mul_pow]
    exact le_trans (le_of_eq (by ring : _ = γ^2*(μ i*(next P (v-v') i)^2))) c
  have hpos : 0 ≤ 4*τ*(1-τ) := mul_nonneg (by linarith) (by linarith)
  linarith only [mul_le_mul_of_nonneg_left e hpos, mul_le_mul_of_nonneg_left hy (sq_nonneg γ)]

end
end FEQ.Sharp
