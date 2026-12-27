module

public import FEQ.SharpBound

/-! Exact elimination of one group intercept in the swapping MDP.
The two signs of the state are equally likely. -/
@[expose] public section
namespace FEQ.Sharp
noncomputable section
open Filter Function Set
open scoped Topology

structure Group where
  τ : ℝ
  p : ℝ
  ht : 1/2 < τ
  hu : τ < 1
  hp : 0 < p
  hq : p < 1

namespace Group
variable (g : Group)

def f (x : ℝ) := (1-g.p)*φ g.τ x + g.p*φ g.τ (1+x)
def cost (x : ℝ) := (1-g.p)*loss g.τ x + g.p*loss g.τ (1+x)

theorem strict_f : StrictMono g.f := by
  intro x y h
  have inc := score_strict g.ht.le g.hu
  exact add_lt_add (mul_lt_mul_of_pos_left (inc h) (sub_pos.mpr g.hq))
    (mul_lt_mul_of_pos_left (inc (add_lt_add_right h 1)) g.hp)

theorem cont_f : Continuous g.f := by
  have cs : Continuous (φ g.τ) := by
    unfold φ
    apply Continuous.if_le _ _ continuous_const continuous_id
    · intro x hx
      change (0:ℝ) = x at hx
      simp [← hx]
    · fun_prop
    · fun_prop
  exact (cs.const_mul _).add ((cs.comp (continuous_const.add continuous_id)).const_mul _)

def h := (1-g.p)*(1-g.τ) + g.p*g.τ
def e := g.p*g.τ/g.h

theorem hpos : 0 < g.h :=
  add_pos (mul_pos (sub_pos.mpr g.hq) (sub_pos.mpr g.hu))
    (mul_pos g.hp (by linarith [g.ht]))

theorem epos : 0 < g.e :=
  div_pos (mul_pos g.hp (by linarith [g.ht])) g.hpos

theorem elt : g.e < 1 := by
  rw [e, div_lt_iff₀ g.hpos, h]
  linarith [mul_pos (sub_pos.mpr g.hq) (sub_pos.mpr g.hu)]

theorem central {x : ℝ} (l : g.e-1 ≤ x) (u : x ≤ g.e) :
    g.f (x-g.e) = g.h*x := by
  have id : g.e*g.h = g.p*g.τ := div_mul_cancel₀ _ g.hpos.ne'
  rw [f, neg_branch _ (by linarith), pos_branch _ (by linarith)]
  unfold h at id ⊢
  linarith only [id]

theorem center : g.f (-g.e) = 0 := by
  simpa using g.central (x := 0) (by linarith [g.elt]) g.epos.le

/-- Existence by bracketing the two statewise roots. -/
theorem intercept_exists (k : ℝ) :
    ∃ m, g.f (k-m) + g.f (-k-m) = 0 := by
  have h : Continuous (fun m => g.f (k-m) + g.f (-k-m)) :=
    (g.cont_f.comp (continuous_const.sub continuous_id)).add
      (g.cont_f.comp (continuous_const.sub continuous_id))
  have h₁ : g.e-|k| ≤ g.e+|k| := by linarith [abs_nonneg k]
  have low : g.f (k-(g.e+|k|)) + g.f (-k-(g.e+|k|)) ≤ 0 := by
    have a := g.strict_f.monotone (show k-(g.e+|k|) ≤ -g.e by linarith [le_abs_self k])
    have b := g.strict_f.monotone (show -k-(g.e+|k|) ≤ -g.e by linarith [neg_le_abs k])
    linarith [g.center]
  have high : 0 ≤ g.f (k-(g.e-|k|)) + g.f (-k-(g.e-|k|)) := by
    have a := g.strict_f.monotone (show -g.e ≤ k-(g.e-|k|) by linarith [neg_le_abs k])
    have b := g.strict_f.monotone (show -g.e ≤ -k-(g.e-|k|) by linarith [le_abs_self k])
    linarith [g.center]
  obtain ⟨m,_,hm⟩ := intermediate_value_Icc' h₁ h.continuousOn (show (0:ℝ) ∈ _ from ⟨low,high⟩)
  exact ⟨m,hm⟩

def intercept (k : ℝ) := Classical.choose (g.intercept_exists k)
def H (k : ℝ) := g.f (k-g.intercept k)
theorem balance (k : ℝ) : g.f (-k-g.intercept k) = -g.H k := by
  unfold H intercept
  linarith only [Classical.choose_spec (g.intercept_exists k)]

theorem identify {k m : ℝ} (eq : g.f (k-m) + g.f (-k-m) = 0) :
    g.intercept k = m := by
  have e₀ := g.balance k
  unfold H at e₀
  rcases lt_trichotomy (g.intercept k) m with h|h|h
  · have a := g.strict_f (show k-m < k-g.intercept k by linarith)
    have b := g.strict_f (show -k-m < -k-g.intercept k by linarith)
    linarith
  · exact h
  · have a := g.strict_f (show k-g.intercept k < k-m by linarith)
    have b := g.strict_f (show -k-g.intercept k < -k-m by linarith)
    linarith

theorem odd (k : ℝ) : g.H (-k) = -g.H k := by
  have e₀ := g.balance k
  have eq : g.intercept (-k) = g.intercept k := by
    apply g.identify
    rw [neg_neg,e₀]
    unfold H
    ring
  exact (congrArg (fun x => g.f (-k-x)) eq).trans e₀

theorem zero : g.H 0 = 0 := by
  have h₀ := g.odd 0
  rw [neg_zero] at h₀
  linarith

theorem inc : StrictMono g.H := by
  intro k l h
  by_contra! hl
  have a := g.strict_f.le_iff_le.mp (show g.f (l-g.intercept l) ≤ g.f (k-g.intercept k) from hl)
  have b := g.strict_f.le_iff_le.mp
    (show g.f (-k-g.intercept k) ≤ g.f (-l-g.intercept l) by rw [g.balance, g.balance]; linarith)
  linarith

theorem cont : Continuous g.H := by
  have bound (x y : ℝ) (h : x ≤ y) : g.intercept y - g.intercept x ≤ y-x := by
    have a := g.strict_f.le_iff_le.mp (show g.f (x-g.intercept x) ≤ g.f (y-g.intercept y) from
      g.inc.monotone h)
    linarith
  have low (x y : ℝ) (h : x ≤ y) : g.intercept x - g.intercept y ≤ y-x := by
    have a := g.strict_f.le_iff_le.mp (show g.f (-y-g.intercept y) ≤ g.f (-x-g.intercept x)
      by rw [g.balance, g.balance]; exact neg_le_neg (g.inc.monotone h))
    linarith
  have c : Continuous g.intercept := by
    apply Metric.continuous_iff.mpr
    intro x ε hε
    refine ⟨ε,hε,?_⟩
    intro y hy
    rw [Real.dist_eq] at hy ⊢
    apply lt_of_le_of_lt _ hy
    rw [abs_sub_le_iff]
    rcases le_total x y with h|h
    · rw [abs_of_nonneg (sub_nonneg.mpr h)]
      exact ⟨bound x y h,low x y h⟩
    · rw [abs_of_nonpos (sub_nonpos.mpr h)]
      constructor <;> linarith [bound y x h, low y x h]
  exact g.cont_f.comp (continuous_id.sub c)

/-- Around zero all action signs are strict. -/
theorem near : ∀ᶠ k in 𝓝 (0:ℝ), g.H k = g.h*k := by
  have ep := g.epos
  have eu := g.elt
  filter_upwards [eventually_lt_nhds ep, eventually_gt_nhds (neg_lt_zero.mpr ep),
    eventually_lt_nhds (show 0 < 1-g.e by linarith),
    eventually_gt_nhds (show g.e-1 < 0 by linarith)] with k h₁ h₂ h₃ h₄
  have p := g.central h₄.le h₁.le
  have n := g.central (x := -k) (by linarith) (by linarith)
  rw [H, g.identify (m := g.e) (by rw [p,n]; ring), p]

/-- For large positive shifts the sign of the state determines both action weights. -/
theorem far : ∀ᶠ k in atTop, g.H k = 2*g.τ*(1-g.τ)*k := by
  have hτ : 0 < g.τ := by linarith [g.ht]
  have hm := sub_pos.mpr g.hu
  filter_upwards [eventually_ge_atTop (g.p / (2*(1-g.τ))),
                  eventually_ge_atTop ((1-g.p)/(2*g.τ))] with k hp hn
  have a := (div_le_iff₀ (by positivity : 0 < 2*(1-g.τ))).mp hp
  have b := (div_le_iff₀ (by positivity : 0 < 2*g.τ)).mp hn
  let m := g.p+(2*g.τ-1)*k
  have p : g.f (k-m) = 2*g.τ*(1-g.τ)*k := by
    have h : 0 ≤ k-m := by dsimp [m]; linarith
    rw [f, pos_branch _ h, pos_branch _ (by linarith)]
    dsimp [m]
    ring
  have n : g.f (-k-m) = -(2*g.τ*(1-g.τ)*k) := by
    have h : 1+(-k-m) ≤ 0 := by dsimp [m]; linarith
    rw [f, neg_branch _ (by linarith), neg_branch _ h]
    dsimp [m]
    ring
  rw [H,g.identify (m := m) (by rw [p,n]; ring),p]

theorem cost_bound (x y : ℝ) :
    g.cost x + 2*g.f x*(y-x) + (1-g.τ)*(y-x)^2 ≤ g.cost y := by
  have a := mul_le_mul_of_nonneg_left (remainder g.ht.le g.hu x y).1 (sub_pos.mpr g.hq).le
  have b := mul_le_mul_of_nonneg_left (remainder g.ht.le g.hu (1+x) (1+y)).1 g.hp.le
  unfold cost f
  linarith only [a,b]

def obj (k m : ℝ) := g.cost (k-m) + g.cost (-k-m)

/-- The profiled first-order equation certifies the unique global minimizer,
including shifts for which the set of positive residuals changes. -/
theorem certificate (k l m : ℝ) :
    g.obj k (g.intercept k) + 4*g.H k*(l-k)
      + 2*(1-g.τ)*((l-k)^2+(m-g.intercept k)^2) ≤ g.obj l m := by
  have a := g.cost_bound (k-g.intercept k) (l-m)
  have b := g.cost_bound (-k-g.intercept k) (-l-m)
  rw [g.balance] at b
  unfold obj
  change g.cost (k-g.intercept k) + 2*g.H k*_ + _ ≤ _ at a
  linarith only [a,b]
end Group
end
end FEQ.Sharp
