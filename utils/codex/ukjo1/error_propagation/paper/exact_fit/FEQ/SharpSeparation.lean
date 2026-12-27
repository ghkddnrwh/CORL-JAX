module

public import FEQ.Swap

/-! Above the squared threshold, a full-support swapping example exists.
It is enough to set the rare-action probability and reset probability equal.
All probabilities are strictly positive in the actual example. -/
@[expose] public section
namespace FEQ.Sharp
noncomputable section
open Filter Function Set
open scoped Topology

/-- For every strict threshold violation choose R=γ/(2(1-τ)), then a small
positive common probability. No limiting or zero-mass model is used. -/
theorem choose_swap {τ γ : ℝ} (ht : 1/2 < τ) (hu : τ < 1) (hg : 0 < γ)
    (hc : 4*τ*(1-τ) < γ^2) :
    ∃ (s : Swap) (ρ : ℝ), s.a.τ = τ ∧ s.a.p = 1-ρ ∧ s.b.p = ρ ∧
      0 < ρ ∧ ρ < 1/2 ∧ 1 < γ*(1-ρ)*s.gain := by
  have hm := sub_pos.mpr hu
  let R := γ/(2*(1-τ))
  have hR : 1 < R := by
    apply (one_lt_div (by positivity : 0 < 2*(1-τ))).mpr
    by_contra! h
    nlinarith [mul_pos hm (show 0 < 2*τ-1 by linarith)]
  have id : R*(2*(1-τ)) = γ := div_mul_cancel₀ _ (by positivity : 0 < 2*(1-τ)).ne'
  have margin : τ + (1-τ)*R^2 < γ*R := by
    apply lt_of_mul_lt_mul_left _ (show 0 ≤ 4*(1-τ) by linarith)
    linarith only [hc, congrArg (fun x : ℝ => x^2) id, congrArg (fun x : ℝ => x*γ) id]
  let D := fun p : ℝ => (1-(1-p))*(1-τ)+(1-p)*τ +
      ((1-p)*(1-τ)+p*τ)*R^2
  have h : ∀ᶠ p in 𝓝 (0:ℝ), D p < γ*(1-p)*R := by
    apply (isOpen_lt (show Continuous D by unfold D; fun_prop)
      (show Continuous (fun p : ℝ => γ*(1-p)*R) by fun_prop)).eventually_mem
    simpa [D] using margin
  obtain ⟨ρ,hρ,h₁,h₂⟩ := ((frequently_gt_nhds (0:ℝ)).and_eventually
      ((eventually_lt_nhds (by norm_num : (0:ℝ)<1/2)).and h)).exists
  let a : Group := ⟨τ,1-ρ,ht,hu,by linarith,by linarith⟩
  let b : Group := ⟨τ,ρ,ht,hu,hρ,by linarith⟩
  let s : Swap := ⟨a,b,rfl,R,hR⟩
  refine ⟨s,ρ,rfl,rfl,rfl,hρ,h₁,?_⟩
  have ab : s.a.h+s.b.h = 1 := by dsimp [s,a,b,Group.h]; ring
  have pos := add_pos s.a.hpos (mul_pos s.b.hpos (pow_pos s.rp 2))
  rw [Swap.gain,ab,mul_one,← mul_div_assoc,one_lt_div pos]
  exact h₂

theorem wrong_limit {f : ℝ → ℝ} (hm : Monotone f) (hc : Continuous f)
    {a x : ℝ} (hx : 0 < x) (hxa : x ≤ a)
    (push : ∀ z, 0 < z → z ≤ a → z < f z)
    (bounded : ∀ᶠ z in atTop, f z < z) :
    ∃ t, a < t ∧ IsFixedPt f t ∧ Tendsto (fun n : ℕ => f^[n] x) atTop (𝓝 t) := by
  obtain ⟨u,h₁,h₂⟩ := (bounded.and (eventually_ge_atTop x)).exists
  have limit (n : ℕ) : f^[n] x ≤ u := by
    induction n with
    | zero => exact h₂
    | succ n ih => rw [iterate_succ_apply']; exact (hm ih).trans h₁.le
  have hb : BddAbove (range fun n : ℕ => f^[n] x) :=
    ⟨u,by rintro _ ⟨n,rfl⟩; exact limit n⟩
  have hl := tendsto_atTop_ciSup (hm.monotone_iterate_of_le_map (push x hx hxa).le) hb
  have fix := isFixedPt_of_tendsto_iterate hl hc.continuousAt
  refine ⟨_,?_,fix,hl⟩
  by_contra! he
  exact (push _ (hx.trans_le (le_ciSup hb 0)) he).ne fix.symm

namespace Swap
variable (s : Swap)

def step (d t : ℝ) := d*s.W t
def gap (ρ Δ t : ℝ) := (1+s.R)*t/(1-ρ)-Δ

theorem gap_id (γ ρ Δ w : ℝ) (hr : ρ < 1) :
    s.gap ρ Δ (γ*(1-ρ)*w) = -Δ+γ*(1+s.R)*w := by
  have pos := sub_pos.mpr hr
  unfold gap
  field_simp
  ring

/-- Difference of the two *group-averaged* signed value residuals.
Group offsets (including any finite-candidate bias) cancel. -/
theorem residual_identity (γ ρ Δ t w a b : ℝ) (hr : ρ < 1) :
    let rPlus := ((a+w-s.R*t)+(b+s.R*w-t))/2
    let rMinus := ((a-w+s.R*t)+(b-s.R*w+t))/2
    s.gap ρ Δ (γ*(1-ρ)*w)+Δ =
      γ*(1-ρ)*(s.gap ρ Δ t+Δ) + γ*(rPlus-rMinus) := by
  have pos := sub_pos.mpr hr
  dsimp only [gap]
  field_simp
  ring

/-- At a reversed fixed ranking there must be a positive, sustained
signed fitting error. Here the two arbitrary offsets are shared across signs. -/
theorem residual_needed {γ ρ Δ t w : ℝ} (a b : ℝ) (hr : ρ < 1)
    (hd : γ*(1-ρ) < 1) (fix : γ*(1-ρ)*w = t) (bad : 0 < s.gap ρ Δ t) :
    let rPlus := ((a+w-s.R*t)+(b+s.R*w-t))/2
    let rMinus := ((a-w+s.R*t)+(b-s.R*w+t))/2
    (1-γ*(1-ρ))*Δ < γ*(rPlus-rMinus) := by
  have h := s.residual_identity γ ρ Δ t w a b hr
  rw [fix] at h
  dsimp only at h ⊢
  linarith only [h,mul_pos (sub_pos.mpr hd) bad]

theorem far_drift {d : ℝ} (_hd : 0 < d) (hu : d < 1) :
    ∀ᶠ z in atTop, s.step d z < z := by
  filter_upwards [s.far,eventually_gt_atTop (0:ℝ)] with z h hz
  rw [step,h,← mul_assoc]
  have a : d*s.mse < 1 := (mul_lt_of_lt_one_left s.mse_range.1 hu).trans s.mse_range.2
  exact mul_lt_of_lt_one_left hz a

/-- The same interval works for all sufficiently small positive starts.
Its endpoint is fixed before choosing the reward gap or the initial error. -/
theorem phase {d : ℝ} (hd : 0 < d) (hu : d < 1) (h : 1 < d*s.gain) :
    ∃ a : ℝ, 0 < a ∧ ∀ x, 0 < x → x ≤ a →
      ∃ t, a < t ∧ IsFixedPt (s.step d) t ∧
        Tendsto (fun n : ℕ => (s.step d)^[n] x) atTop (𝓝 t) := by
  obtain ⟨ε,hε,he⟩ := Metric.eventually_nhds_iff.mp s.near
  refine ⟨ε/2, by linarith, ?_⟩
  intro x hx ha
  have hm : Monotone (s.step d) := fun _ _ h =>
    mul_le_mul_of_nonneg_left (s.increasing.monotone h) hd.le
  apply wrong_limit hm (s.continuous.const_mul d) hx ha _ (s.far_drift hd hu)
  intro z hz hu
  have e := he (y := z) (by rw [Real.dist_eq,sub_zero,abs_of_pos hz]; linarith)
  rw [step,e,← mul_assoc]
  exact lt_mul_of_one_lt_left hz h

theorem decays {r : ℝ} (h : 0 < r) (hu : r < 1) (x : ℝ) :
    Tendsto (fun n : ℕ => (fun t => r*t)^[n] x) atTop (𝓝 0) := by
  have id (n : ℕ) : (fun t => r*t)^[n] x = r^n*x := by
    induction n with
    | zero => simp
    | succ n ih => rw [iterate_succ_apply',ih,pow_succ]; ring
  simpa only [id,zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one h.le hu).mul_const x

/-- The gap is indexed by the scalar in the *updated* table.
For direct methods it tracks the sum of the two loadings divided by 1+R. -/
theorem separation {γ ρ : ℝ} (hg : 0 < γ) (hg' : γ < 1)
    (hr : 0 < ρ) (hr' : ρ < 1) (h : 1 < γ*(1-ρ)*s.gain) :
    ∃ a Δ : ℝ, 0 < a ∧ 0 < Δ ∧ ∀ x, 0 < x → x ≤ a →
      let d := γ*(1-ρ)
      ∀ᶠ n : ℕ in atTop,
        0 < s.gap ρ Δ ((s.step d)^[n] x) ∧
        s.gap ρ Δ ((fun t => d*t)^[n] x) < 0 ∧
        s.gap ρ Δ ((fun t => d*s.mse*t)^[n] x) < 0 := by
  let d := γ*(1-ρ)
  have hp := sub_pos.mpr hr'
  have hd : 0 < d := mul_pos hg hp
  have hu : d < 1 := (mul_lt_of_lt_one_right hg (by linarith : 1-ρ < 1)).trans hg'
  obtain ⟨a,ha,phase⟩ := s.phase hd hu h
  have pos : 0 < 1+s.R := by linarith [s.hr]
  let Δ := (1+s.R)*a/(1-ρ)
  refine ⟨a,Δ,ha,div_pos (mul_pos pos ha) hp,?_⟩
  intro x hx he
  obtain ⟨t,ht,_,lim⟩ := phase x hx he
  have mono : StrictMono (s.gap ρ Δ) := fun _ _ e =>
    sub_lt_sub_right (div_lt_div_of_pos_right (mul_lt_mul_of_pos_left e pos) hp) Δ
  have gz : s.gap ρ Δ a = 0 := sub_self _
  have c := decays hd hu x
  have m := decays (mul_pos hd s.mse_range.1)
    ((mul_lt_of_lt_one_left s.mse_range.1 hu).trans s.mse_range.2) x
  dsimp only
  filter_upwards [lim.eventually_const_lt ht,c.eventually_lt_const ha,m.eventually_lt_const ha]
    with n h₁ h₂ h₃
  exact ⟨gz.symm.trans_lt (mono h₁), (mono h₂).trans_eq gz, (mono h₃).trans_eq gz⟩

end Swap

/-- Every strict violation admits a single environment and a reward gap
that work for all arbitrarily small positive perturbations in this direction. -/
theorem sharp_separation {τ γ : ℝ} (ht : 1/2 < τ) (hu : τ < 1) (hg : 0 < γ)
    (hg' : γ < 1) (hc : 4*τ*(1-τ) < γ^2) :
    ∃ (s : Swap) (ρ a Δ : ℝ), s.a.τ = τ ∧ s.a.p = 1-ρ ∧ s.b.p = ρ ∧
      0 < ρ ∧ ρ < 1/2 ∧ 0 < a ∧ 0 < Δ ∧ ∀ x, 0 < x → x ≤ a →
      let d := γ*(1-ρ)
      ∀ᶠ n : ℕ in atTop,
        0 < s.gap ρ Δ ((s.step d)^[n] x) ∧
        s.gap ρ Δ ((fun t => d*t)^[n] x) < 0 ∧
        s.gap ρ Δ ((fun t => d*s.mse*t)^[n] x) < 0 := by
  obtain ⟨s,ρ,he,ha,hb,hr,hr',h⟩ := choose_swap ht hu hg hc
  obtain ⟨a,Δ,u,v,e⟩ := s.separation hg hg' hr (by linarith) h
  exact ⟨s,ρ,a,Δ,he,ha,hb,hr,hr',u,v,e⟩

/-- At equality, every positive point on the indicated ray is fixed.
The two-state V class is the span of (1,R) with the transition swapping states.
The objective is for q=(R*t,t), written without the common factor 1/2. -/
theorem endpoint {τ c : ℝ} (ht : 1/2 < τ) (hu : τ < 1) (hp : 0 < c)
    (hc : c^2 = 4*τ*(1-τ)) :
    ∃ R : ℝ, 1 < R ∧ ∀ t : ℝ, 0 ≤ t →
    ∃ w : ℝ, c*w = t ∧ ∀ y : ℝ,
      loss τ (R*t-w) + loss τ (t-R*w) + (1-τ)*(1+R^2)*(w-y)^2 ≤
      loss τ (R*t-y) + loss τ (t-R*y) := by
  let R := c/(2*(1-τ))
  have h : 0 < 2*(1-τ) := by linarith
  have hR : 1 < R := by
    apply (one_lt_div h).mpr
    by_contra! hh
    nlinarith [mul_pos (sub_pos.mpr hu) (show 0 < 2*τ-1 by linarith)]
  have id : R*(2*(1-τ)) = c := div_mul_cancel₀ _ h.ne'
  have e : R*c = 2*τ := by
    apply mul_right_cancel₀ h.ne'
    linarith only [hc,congrArg (fun x : ℝ => x*c) id]
  have f : τ+(1-τ)*R^2 = c*R := by
    linarith only [e,congrArg (fun x : ℝ => x*R) id]
  refine ⟨R,hR,?_⟩
  intro t ht'
  let w := t/c
  have wpos := div_nonneg ht' hp.le
  have wrel : c*w = t := mul_div_cancel₀ _ hp.ne'
  have hl : 0 ≤ R*t-w := by
    rw [← wrel,← mul_assoc,e]
    exact sub_nonneg.mpr (le_mul_of_one_le_left wpos (by linarith))
  have hu' : t-R*w ≤ 0 := by
    have h₁ : c < 1 := by nlinarith [sq_pos_of_ne_zero (show 2*τ-1 ≠ 0 by linarith)]
    rw [← wrel]
    exact sub_nonpos.mpr (mul_le_mul_of_nonneg_right (h₁.trans hR).le wpos)
  refine ⟨w,wrel,?_⟩
  intro y
  have a := (remainder ht.le hu (R*t-w) (R*t-y)).1
  have b := (remainder ht.le hu (t-R*w) (t-R*y)).1
  rw [pos_branch τ hl] at a
  rw [neg_branch τ hu'] at b
  have station : τ*(R*t-w) + R*(1-τ)*(t-R*w) = 0 := by
    linarith only [congrArg (fun x : ℝ => x*w) f,congrArg (fun x : ℝ => x*R) wrel]
  linarith only [a,b,congrArg (fun x : ℝ => x*(w-y)) station]

variable {I : Type} [Fintype I]
/-- The conditional score at a learned scalar relative to the true
statewise root, for an arbitrary probability distribution on actions. -/
theorem conditional_score {τ : ℝ} (ht : 1/2 ≤ τ) (p q : I → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (v e : ℝ)
    (root : ∑ i, p i * φ τ (q i-e) = 0) :
    ∃ h : ℝ, 1-τ ≤ h ∧ h ≤ τ ∧ ∑ i, p i * φ τ (q i-v) = -h*(v-e) := by
  let a := fun i => Classical.choose (secant ht (q i-v) (q i-e))
  have ha (i : I) : 1-τ ≤ a i ∧ a i ≤ τ ∧
      φ τ (q i-v) - φ τ (q i-e) = a i*((q i-v)-(q i-e)) :=
    Classical.choose_spec (secant ht (q i-v) (q i-e))
  refine ⟨∑ i, p i*a i,?_,?_,?_⟩
  · have h := Finset.sum_le_sum (s := Finset.univ)
      (fun i _ => mul_le_mul_of_nonneg_left (ha i).1 (hp i))
    rwa [← Finset.sum_mul,hs,one_mul] at h
  · have h := Finset.sum_le_sum (s := Finset.univ)
      (fun i _ => mul_le_mul_of_nonneg_left (ha i).2.1 (hp i))
    rwa [← Finset.sum_mul,hs,one_mul] at h
  · have z : ∑ i, (p i*φ τ (q i-v) - p i*φ τ (q i-e)) = ∑ i, (p i*a i)*(e-v) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [← mul_sub,(ha i).2.2]
      ring
    rw [Finset.sum_sub_distrib,root,sub_zero,← Finset.sum_mul] at z
    rw [z]
    ring

/-- Covers population weights on their support and each empirical bank. -/
theorem bank_upper [Nonempty I] {τ : ℝ} (ht : 1/2 ≤ τ) (hu : τ < 1) (p q q' : I → ℝ)
    (hp : ∀ i, 0 < p i) (e e' δ : ℝ)
    (he : ∑ i, p i * φ τ (q i-e) = 0) (he' : ∑ i, p i * φ τ (q' i-e') = 0)
    (hle : ∀ i, q i ≤ q' i+δ) : e ≤ e'+δ := by
  by_contra! h
  have hz : ∑ i, p i * φ τ (q i-e) < ∑ i, p i * φ τ (q' i-e') :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ =>
      mul_lt_mul_of_pos_left (score_strict ht hu (by linarith [hle i])) (hp i)
  linarith only [he,he',hz]

theorem swap_mass (ρ : ℝ) (hr : 0 < ρ) :
    let root := ρ/(1+ρ)
    let core := 1/(4*(1+ρ))
    4*core*ρ = root ∧ root/4+(1-ρ)*core = core ∧ root+4*core = 1 := by
  dsimp only
  have h : 1+ρ ≠ 0 := by linarith
  constructor
  · field_simp
  constructor <;> field_simp <;> ring

/-- Exact return loss from the two Bellman systems averaged over core groups. -/
theorem return_loss {γ ρ Δ a b u v r : ℝ} (n : ℕ)
    (hg : 0 < γ) (hu : γ < 1) (hr : 0 < ρ)
    (ha : a = Δ*(1-(1/2)^n)+γ*u) (hb : b = Δ*(1/2)^n+γ*v)
    (hc : u = r+γ*(ρ*a+(1-ρ)*u)) (he : v = r+γ*(ρ*b+(1-ρ)*v)) :
    a-b = Δ*(1-2*(1/2)^n)*(1-γ*(1-ρ))/((1-γ)*(1+γ*ρ)) := by
  have h : 0 < 1-γ := by linarith
  apply (eq_div_iff (by positivity : 0 < (1-γ)*(1+γ*ρ)).ne').2
  have x : a-b = Δ*(1-2*(1/2)^n)+γ*(u-v) := by linarith only [ha,hb]
  have y : u-v = γ*(ρ*(a-b)+(1-ρ)*(u-v)) := by linarith only [hc,he]
  linarith only [congrArg (fun z : ℝ => z*(1-γ*(1-ρ))) x,congrArg (fun z : ℝ => z*γ) y]

end
end FEQ.Sharp
