module

public import FEQ.Regression
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Topology.Order.MonotoneConvergence
public import Mathlib.Dynamics.FixedPoints.Topology
public import Mathlib.Topology.Instances.Real.Lemmas

/-! Global dynamics of the exact fits certified in FEQ.Regression. -/
@[expose] public section

namespace FEQ
open Filter Function Set
open scoped Topology
noncomputable section

def critical : ℝ := 154/177
def star (g : ℝ) := 27*g/(2066-1857*g)
def update (g t : ℝ) := 3*g/2 * fit t
-- The scalar discount in 'update' is γ*(1-ρ) in the communicating MDP.
def rootGap (rho t : ℝ) := 2*t/(1-rho)-1/10
def visits (g rho : ℝ) := (1-g*(1-rho))/((1-g)*(1+g*rho))

private theorem pos_zero : posFit 0 = 0 := by norm_num [posFit, edge]
private theorem pos_mono : Monotone posFit := by
  intro x y h
  unfold posFit edge farEdge
  split_ifs <;> linarith

private theorem pos_cont : Continuous posFit := by
  unfold posFit
  apply Continuous.if_le _ _ continuous_id continuous_const
  · intro x hx
    change x = edge at hx
    subst x
    norm_num [edge, farEdge]
  · fun_prop
  · apply Continuous.if_le _ _ continuous_id continuous_const
    · intro x hx
      change x = farEdge at hx
      subst x
      norm_num [farEdge]
    · fun_prop
    · fun_prop

private theorem fit_zero : fit 0 = 0 := by simp [fit, pos_zero]

theorem fit_odd (x : ℝ) : fit (-x) = -fit x := by
  rcases lt_trichotomy x 0 with h|h|h
  · simp [fit, h.not_ge, neg_nonneg.mpr h.le]
  · simp [h, fit_zero]
  · simp [fit, h.le, not_le.mpr (neg_neg_of_pos h)]

private theorem fit_mono : Monotone fit := by
  intro x y h
  by_cases hx : 0 ≤ x
  · simpa [fit, hx, hx.trans h] using pos_mono h
  · by_cases hy : 0 ≤ y
    · have a := pos_mono (neg_nonneg.mpr (le_of_not_ge hx))
      have b := pos_mono hy
      rw [pos_zero] at a b
      simp only [fit, ite_eq_right hx, ite_eq_left hy]
      linarith
    · simpa [fit, hx, hy] using neg_le_neg (pos_mono (neg_le_neg h))

private theorem fit_cont : Continuous fit := by
  unfold fit
  apply Continuous.if_le pos_cont (pos_cont.comp continuous_neg).neg continuous_const continuous_id
  intro x hx
  change (0 : ℝ) = x at hx
  simp [← hx, pos_zero]

private theorem upd_zero (g : ℝ) : update g 0 = 0 := by simp [update, fit_zero]

private theorem upd_mono {g : ℝ} (hg : 0 ≤ g) : Monotone (update g) :=
  fun _ _ h => mul_le_mul_of_nonneg_left (fit_mono h) (by positivity)
private theorem upd_cont (g : ℝ) : Continuous (update g) := fit_cont.const_mul _

private theorem iter_neg (g x : ℝ) (n : ℕ) :
    (update g)^[n] (-x) = -(update g)^[n] x := by
  induction n with
  | zero => rfl
  | succ n ih => rw [iterate_succ_apply', iterate_succ_apply', ih]; simp [update, fit_odd]

/-- Convergence by monotone iteration on a closed order interval, with
uniqueness needed only between the starting point and the specified endpoint. -/
private theorem from_below {f : ℝ → ℝ} (hm : Monotone f) (hc : Continuous f)
    {x y : ℝ} (hxy : x ≤ y) (h₀ : x ≤ f x) (hy : IsFixedPt f y)
    (uniq : ∀ l, x ≤ l → l ≤ y → IsFixedPt f l → l = y) :
    Tendsto (fun n : ℕ => f^[n] x) atTop (𝓝 y) := by
  have bound (n : ℕ) : f^[n] x ≤ y := (hm.iterate n hxy).trans_eq (hy.iterate n)
  have hb : BddAbove (range fun n : ℕ => f^[n] x) := ⟨y, by rintro _ ⟨n,rfl⟩; exact bound n⟩
  have lim := tendsto_atTop_ciSup (hm.monotone_iterate_of_le_map h₀) hb
  have h := uniq _ (le_ciSup hb 0) (ciSup_le bound) (isFixedPt_of_tendsto_iterate lim hc.continuousAt)
  simpa only [h] using lim

private theorem from_above {f : ℝ → ℝ} (hm : Monotone f) (hc : Continuous f)
    {x y : ℝ} (hxy : y ≤ x) (h₀ : f x ≤ x) (hy : IsFixedPt f y)
    (uniq : ∀ l, y ≤ l → l ≤ x → IsFixedPt f l → l = y) :
    Tendsto (fun n : ℕ => f^[n] x) atTop (𝓝 y) := by
  have bound (n : ℕ) : y ≤ f^[n] x := (hy.iterate n).symm.trans_le (hm.iterate n hxy)
  have hb : BddBelow (range fun n : ℕ => f^[n] x) := ⟨y, by rintro _ ⟨n,rfl⟩; exact bound n⟩
  have lim := tendsto_atTop_ciInf (hm.antitone_iterate_of_map_le h₀) hb
  have h := uniq _ (le_ciInf bound) (ciInf_le hb 0) (isFixedPt_of_tendsto_iterate lim hc.continuousAt)
  simpa only [h] using lim

private theorem den_pos {g : ℝ} (hg : g < 1) : 0 < 2066-1857*g := by linarith

theorem star_location {g : ℝ} (hs : critical < g) (hg : g < 1) :
    edge < star g ∧ star g < farEdge := by
  unfold critical at hs
  unfold edge star farEdge
  constructor
  · apply (lt_div_iff₀ (den_pos hg)).2
    linarith
  · apply (div_lt_iff₀ (den_pos hg)).2
    linarith

private theorem middle_drift (g x : ℝ) (hg : g < 1) :
    3*g/2*((619*x+9)/1033)-x = (2066-1857*g)/2066*(star g-x) := by
  have mass : star g * (2066-1857*g) = 27*g := div_mul_cancel₀ _ (den_pos hg).ne'
  linarith only [mass]

private theorem star_fixed {g : ℝ} (hs : critical < g) (hg : g < 1) :
    IsFixedPt (update g) (star g) := by
  obtain ⟨lo,hi⟩ := star_location hs hg
  have hpos : 0 ≤ star g := (show (0:ℝ) ≤ edge by norm_num [edge]).trans lo.le
  unfold IsFixedPt update fit posFit
  rw [ite_eq_left hpos, ite_eq_right lo.not_ge, ite_eq_left hi.le]
  linarith only [middle_drift g (star g) hg]

private theorem positive_drift {g x : ℝ} (hs : critical < g) (hg : g < 1)
    (hx : 0 < x) (h : x < star g) : x < update g x := by
  have hi := (star_location hs hg).2
  rw [update, fit, ite_eq_left hx.le, posFit]
  by_cases he : x ≤ edge
  · rw [ite_eq_left he]
    unfold critical at hs
    nlinarith only [mul_pos (sub_pos.mpr hs) hx]
  · rw [ite_eq_right he, ite_eq_left (h.trans hi).le]
    exact lt_of_sub_pos ((middle_drift g x hg).symm ▸
      mul_pos (div_pos (den_pos hg) (by norm_num)) (sub_pos.mpr h))

private theorem negative_drift {g x : ℝ} (hs : critical < g) (hg : g < 1)
    (h : star g < x) : update g x < x := by
  have he := (star_location hs hg).1.trans h
  have hx : 0 < x := (show (0:ℝ) < edge by norm_num [edge]).trans he
  rw [update, fit, ite_eq_left hx.le, posFit, ite_eq_right he.not_ge]
  by_cases hi : x ≤ farEdge
  · rw [ite_eq_left hi]
    have d := mul_neg_of_pos_of_neg (div_pos (den_pos hg) (show (0:ℝ)<2066 by norm_num))
      (sub_neg.mpr h)
    linarith only [d, middle_drift g x hg]
  · rw [ite_eq_right hi]
    nlinarith only [mul_pos (sub_pos.mpr hg) hx, hx]

private theorem only_positive_fixed {g x : ℝ} (hs : critical < g) (hg : g < 1) (hx : 0 < x)
    (hf : IsFixedPt (update g) x) : x = star g := by
  rcases lt_trichotomy x (star g) with h|h|h
  · exact ((positive_drift hs hg hx h).ne hf.symm).elim
  · exact h
  · exact ((negative_drift hs hg h).ne hf).elim

theorem supercritical_positive {g x : ℝ} (hs : critical < g) (hg : g < 1) (hx : 0 < x) :
    Tendsto (fun n : ℕ => (update g)^[n] x) atTop (𝓝 (star g)) := by
  have hg₀ : 0 ≤ g := (show (0:ℝ) ≤ critical by norm_num [critical]).trans hs.le
  have hstar : 0 < star g := (show (0:ℝ) < edge by norm_num [edge]).trans (star_location hs hg).1
  rcases lt_trichotomy x (star g) with h|h|h
  · exact from_below (upd_mono hg₀) (upd_cont g) h.le (positive_drift hs hg hx h).le
      (star_fixed hs hg) (fun _ hxl _ => only_positive_fixed hs hg (hx.trans_le hxl))
  · subst x
    have fixed (n : ℕ) : (update g)^[n] (star g) = star g := (star_fixed hs hg).iterate n
    simpa only [fixed] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => star g) atTop (𝓝 (star g)))
  · exact from_above (upd_mono hg₀) (upd_cont g) h.le (negative_drift hs hg h).le
      (star_fixed hs hg) (fun _ hsl _ => only_positive_fixed hs hg (hstar.trans_le hsl))

theorem supercritical_negative {g x : ℝ} (hs : critical < g) (hg : g < 1) (hx : x < 0) :
    Tendsto (fun n : ℕ => (update g)^[n] x) atTop (𝓝 (-star g)) := by
  simpa only [← iter_neg, neg_neg] using (supercritical_positive hs hg (neg_pos.mpr hx)).neg

private theorem sub_drift {g x : ℝ} (hz : 0 ≤ g) (hg : g < critical) (hx : 0 < x) :
    update g x < x := by
  have bound : posFit x ≤ 59*x/77 := by unfold posFit edge farEdge; split_ifs <;> linarith
  have scaled := mul_le_mul_of_nonneg_left bound (show (0:ℝ) ≤ 3*g/2 by positivity)
  rw [update, fit, ite_eq_left hx.le]
  unfold critical at hg
  nlinarith only [scaled, mul_pos (sub_pos.mpr hg) hx]

theorem subcritical {g : ℝ} (hz : 0 ≤ g) (hg : g < critical) (x : ℝ) :
    Tendsto (fun n : ℕ => (update g)^[n] x) atTop (𝓝 0) := by
  have on_half (y : ℝ) (hy : 0 ≤ y) : Tendsto (fun n : ℕ => (update g)^[n] y) atTop (𝓝 0) := by
    have start : update g y ≤ y := by
      rcases hy.eq_or_lt with h|h
      · simp [← h, upd_zero]
      · exact (sub_drift hz hg h).le
    apply from_above (upd_mono hz) (upd_cont g) hy start (upd_zero g)
    intro l hl _ fixed
    by_contra h
    exact (sub_drift hz hg (lt_of_le_of_ne hl (Ne.symm h))).ne fixed
  by_cases hx : 0 ≤ x
  · exact on_half x hx
  · simpa only [← iter_neg, neg_neg, neg_zero] using (on_half (-x) (by linarith)).neg

private theorem critical_fixed {x : ℝ} (hz : 0 ≤ x) (he : x ≤ edge) :
    IsFixedPt (update critical) x := by
  unfold IsFixedPt update fit posFit
  rw [ite_eq_left hz, ite_eq_left he]
  unfold critical
  ring

private theorem critical_drift {x : ℝ} (he : edge < x) : update critical x < x := by
  have hx := (show (0:ℝ) < edge by norm_num [edge]).trans he
  rw [update, fit, ite_eq_left hx.le, posFit, ite_eq_right he.not_ge]
  unfold critical edge at *
  split_ifs <;> linarith

theorem threshold_positive {x : ℝ} (hx : 0 ≤ x) :
    Tendsto (fun n : ℕ => (update critical)^[n] x) atTop (𝓝 (min x edge)) := by
  by_cases he : x ≤ edge
  · rw [min_eq_left he]
    have h (n : ℕ) : (update critical)^[n] x = x := (critical_fixed hx he).iterate n
    simpa only [h] using (tendsto_const_nhds : Tendsto (fun _ : ℕ => x) atTop (𝓝 x))
  · have h := lt_of_not_ge he
    rw [min_eq_right h.le]
    apply from_above (upd_mono (by norm_num [critical])) (upd_cont critical) h.le (critical_drift h).le
      (critical_fixed (by norm_num [edge]) le_rfl)
    intro l hl _ fixed
    rcases hl.eq_or_lt with eq|lt
    · exact eq.symm
    · exact ((critical_drift lt).ne fixed).elim

theorem threshold_negative {x : ℝ} (hx : x < 0) :
    Tendsto (fun n : ℕ => (update critical)^[n] x) atTop (𝓝 (-min (-x) edge)) := by
  simpa only [← iter_neg, neg_neg] using (threshold_positive (neg_pos.mpr hx).le).neg

/-- Direct FEQ uses r = γ. Scalar-label MSE uses r = 9γ/10. -/
theorem linear_decay {r : ℝ} (hr : 0 ≤ r) (hr' : r < 1) (x : ℝ) :
    Tendsto (fun n : ℕ => (fun t : ℝ => r*t)^[n] x) atTop (𝓝 0) := by
  have h (n : ℕ) : (fun t : ℝ => r*t)^[n] x = r^n*x := by
    induction n with
    | zero => simp
    | succ n ih => rw [iterate_succ_apply', ih, pow_succ]; ring
  simpa only [h, zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one hr hr').mul_const x

/-- A unit mass of replay from the stationary behavior law flows back into
itself. The second coordinate is the mass of any one core state. -/
theorem stationary_mass (rho : ℝ) (hr : 0 ≤ rho) :
    let root := rho/(1+rho)
    let core := 1/(4*(1+rho))
    4*core*rho = root ∧ root/4+(1-rho)*core = core ∧ root+4*core = 1 := by
  dsimp only
  have h : (1+rho) ≠ 0 := by linarith
  constructor
  · field_simp
  constructor <;> field_simp <;> ring

/-- Both forms of the root-target gap reduce to the same readout of the
newly fitted critic coefficient, including when V was regressed. -/
theorem readout_bridge (g rho w t : ℝ) (hr : rho < 1) :
    rootGap rho (3*(g*(1-rho))/2*w) = 3*g*w-1/10 ∧
    rootGap rho (g*(1-rho)*t) = 2*g*t-1/10 := by
  have h : 1-rho ≠ 0 := (sub_pos.mpr hr).ne'
  unfold rootGap
  constructor <;> field_simp

/-- At every sufficiently late cycle the fitted critic prefers the inferior root action. -/
theorem permanently_wrong {d rho x : ℝ} (hs : critical < d) (hd : d < 1)
    (hr₀ : 0 ≤ rho) (hr : rho < 1) (hx : 0 < x) :
    ∀ᶠ n : ℕ in atTop, 0 < rootGap rho ((update d)^[n] x) := by
  have lim := supercritical_positive hs hd hx
  have h₀ : (1-rho)/20 < edge := by unfold edge; linarith
  have h := h₀.trans (star_location hs hd).1
  apply (lim.eventually_const_lt h).mono
  intro n hn
  unfold rootGap
  apply sub_pos.mpr
  apply (lt_div_iff₀ (sub_pos.mpr hr)).2
  linarith

theorem eventually_correct {r rho : ℝ} (hr : 0 ≤ r) (hr' : r < 1) (hp : rho < 1) (x : ℝ) :
    ∀ᶠ n : ℕ in atTop, rootGap rho ((fun t : ℝ => r*t)^[n] x) < 0 := by
  have h : (0:ℝ) < (1-rho)/20 := by linarith
  apply ((linear_decay hr hr' x).eventually_lt_const h).mono
  intro n hn
  unfold rootGap
  apply sub_neg.mpr
  apply (div_lt_iff₀ (sub_pos.mpr hp)).2
  linarith

/-- Simultaneous late-time rankings on the same communicating MDP, at the
same initialization. The second and third recursions are FEQ and scalar-label V. -/
theorem matched_separation {g rho x : ℝ} (hg₀ : 0 < g) (hg : g < 1)
    (hr₀ : 0 < rho) (hr : rho < 1) (hs : critical < g*(1-rho)) (hx : 0 < x) :
    ∀ᶠ n : ℕ in atTop,
      0 < rootGap rho ((update (g*(1-rho)))^[n] x) ∧
      rootGap rho ((fun t : ℝ => (g*(1-rho))*t)^[n] x) < 0 ∧
      rootGap rho ((fun t : ℝ => (9*(g*(1-rho))/10)*t)^[n] x) < 0 := by
  have hd₀ := mul_pos hg₀ (sub_pos.mpr hr)
  have hd : g*(1-rho) < 1 := by nlinarith only [hg, mul_pos hg₀ hr₀]
  have hv := permanently_wrong hs hd hr₀.le hr hx
  have hf := eventually_correct hd₀.le hd hr x
  have hc := eventually_correct (show 0 ≤ 9*(g*(1-rho))/10 by linarith) (by linarith only [hd]) hr x
  exact hv.and (hf.and hc)

def visitGain (k : ℕ) : ℝ := (1/10)*(1-2*(1/2)^k)

/-- Root and uniform-group-average core Bellman equations for the matched
best-of-k policies. Their downstream expected one-step core reward R is shared. -/
theorem deployed_return_gap {g rho a b c e R : ℝ} (k : ℕ) (hg₀ : 0 ≤ g) (hg : g < 1) (hr : 0 ≤ rho)
    (ha : a = (1/10)*(1-(1/2)^k)+g*c) (hb : b = (1/10)*(1/2)^k+g*e)
    (hc : c = R+g*(rho*a+(1-rho)*c)) (he : e = R+g*(rho*b+(1-rho)*e)) :
    a-b = visits g rho * visitGain k := by
  have er : a-b = visitGain k + g*(c-e) := by unfold visitGain; linarith only [ha,hb]
  have ec : c-e = g*(rho*(a-b)+(1-rho)*(c-e)) := by linarith only [hc,he]
  have one := congrArg (fun z : ℝ => z*(1-g*(1-rho))) er
  have two := congrArg (fun z : ℝ => z*g) ec
  unfold visits
  rw [div_mul_eq_mul_div]
  apply (eq_div_iff (mul_pos (sub_pos.mpr hg) (by positivity : 0 < 1+g*rho)).ne').2
  linarith only [one,two]

/-- Solve the two return equations for discounted root occupancy. -/
theorem discounted_root_visits {g rho root core : ℝ} (hg₀ : 0 ≤ g) (hg : g < 1)
    (hr : 0 ≤ rho) (eRoot : root = 1+g*core)
    (eCore : core = g*(rho*root+(1-rho)*core)) : root = visits g rho := by
  unfold visits
  apply (eq_div_iff (mul_pos (sub_pos.mpr hg) (by positivity : 0 < 1+g*rho)).ne').2
  have a := congrArg (fun z : ℝ => z*(1-g*(1-rho))) eRoot
  have b := congrArg (fun z : ℝ => z*g) eCore
  linarith only [a,b]

theorem normalized_loss_limit (rho gain : ℝ) (hr : 0 ≤ rho) :
    Tendsto (fun g : ℝ => (1-g)*(visits g rho*gain)) (𝓝[<] 1) (𝓝 (rho/(1+rho)*gain)) := by
  have hc : ContinuousAt (fun g : ℝ => (1-g*(1-rho))/(1+g*rho)*gain) 1 := by
    fun_prop (disch := simp; linarith)
  have hl : Tendsto (fun g : ℝ => (1-g*(1-rho))/(1+g*rho)*gain)
      (𝓝[<] 1) (𝓝 (rho/(1+rho)*gain)) := by
    simpa using (hc.continuousWithinAt (s := Iio 1)).tendsto
  refine hl.congr' ?_
  have near : ∀ᶠ g : ℝ in 𝓝[<] 1, g < 1 := self_mem_nhdsWithin
  have above : ∀ᶠ g : ℝ in 𝓝[<] 1, 0 < g :=
    mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds (by norm_num : (0:ℝ) < 1))
  filter_upwards [near, above] with g hg hg₀
  have a := (sub_pos.mpr hg).ne'
  have b : 1+g*rho ≠ 0 := (by positivity : 0 < 1+g*rho).ne'
  unfold visits
  field_simp

theorem best_of_nine_loss : (1/10 : ℝ)*(1-2*(1/2)^9) = 51/512 := by norm_num

theorem normalized_nine : Tendsto (fun g : ℝ => (1-g)*(visits g (1/10)*(51/512)))
    (𝓝[<] 1) (𝓝 (51/5632)) := by
  convert normalized_loss_limit (1/10) (51/512) (by norm_num) using 2; norm_num

end
end FEQ
