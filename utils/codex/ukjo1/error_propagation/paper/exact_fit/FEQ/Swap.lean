module

public import FEQ.Profile

/-! The two groups share a value coefficient with loadings (1,R).
The transition swaps groups, so the *input* critic loadings are (R,1). -/
@[expose] public section
namespace FEQ.Sharp
noncomputable section
open Filter Function Set
open scoped Topology

structure Swap where
  a : Group
  b : Group
  common : b.τ = a.τ
  R : ℝ
  hr : 1 < R

namespace Swap
variable (s : Swap)

theorem rp : 0 < s.R := by linarith [s.hr]
theorem rs : 1 < s.R^2 := by nlinarith [s.hr]

def force (t w : ℝ) := s.a.H (s.R*t-w) - s.R*s.b.H (s.R*w-t)

theorem down (t : ℝ) : StrictAnti (s.force t) := by
  intro w w' h
  exact sub_lt_sub (s.a.inc (by linarith))
    (mul_lt_mul_of_pos_left (s.b.inc (by linarith [mul_lt_mul_of_pos_left h s.rp])) s.rp)

theorem up (w : ℝ) {t t' : ℝ} (h : t < t') : s.force t w < s.force t' w := by
  exact sub_lt_sub (s.a.inc (by linarith [mul_lt_mul_of_pos_left h s.rp]))
    (mul_lt_mul_of_pos_left (s.b.inc (by linarith)) s.rp)

theorem root_nonneg (t : ℝ) (ht : 0 ≤ t) : ∃ w, s.force t w = 0 := by
  have cont : Continuous (s.force t) := by
    exact (s.a.cont.comp (continuous_const.sub continuous_id)).sub
      ((s.b.cont.comp ((continuous_id.const_mul _).sub continuous_const)).const_mul _)
  have at0 : 0 ≤ s.force t 0 := by
    have a := s.a.inc.monotone (show 0 ≤ s.R*t-0 by simpa using mul_nonneg s.rp.le ht)
    have b := s.b.inc.monotone (show s.R*0-t ≤ 0 by linarith)
    rw [s.a.zero] at a
    rw [s.b.zero] at b
    exact sub_nonneg.mpr ((mul_nonpos_of_nonneg_of_nonpos s.rp.le b).trans a)
  have atR : s.force t (s.R*t) ≤ 0 := by
    have b := s.b.inc.monotone (show 0 ≤ s.R*(s.R*t)-t by
      linarith [mul_le_mul_of_nonneg_right s.rs.le ht])
    rw [s.b.zero] at b
    rw [force,sub_self,s.a.zero]
    exact sub_nonpos.mpr (mul_nonneg s.rp.le b)
  obtain ⟨w,_,hw⟩ := intermediate_value_Icc' (mul_nonneg s.rp.le ht) cont.continuousOn
    (show (0:ℝ) ∈ _ from ⟨atR,at0⟩)
  exact ⟨w,hw⟩

theorem root (t : ℝ) : ∃ w, s.force t w = 0 := by
  rcases le_total 0 t with h|h
  · exact s.root_nonneg _ h
  obtain ⟨w,hw⟩ := s.root_nonneg (-t) (neg_nonneg.mpr h)
  refine ⟨-w,?_⟩
  rw [force,show s.R*t- -w = -(s.R*(-t)-w) by ring,
    show s.R*(-w)-t = -(s.R*w- -t) by ring,s.a.odd,s.b.odd]
  unfold force at hw
  linarith

def W (t : ℝ) := Classical.choose (s.root t)
theorem eqn (t : ℝ) : s.force t (s.W t) = 0 := Classical.choose_spec (s.root t)

def objective (t w m n : ℝ) := s.a.obj (s.R*t-w) m + s.b.obj (t-s.R*w) n

/-- For any t, the coefficient W(t) and its two group intercepts give
a global minimum, with a strictly positive quadratic gap for every other fit. -/
theorem exact_minimum (t : ℝ) : ∃ m n, ∀ w m' n',
    s.objective t (s.W t) m n + 2*(1-s.a.τ)*
      ((1+s.R^2)*(w-s.W t)^2 + (m'-m)^2 + (n'-n)^2)
    ≤ s.objective t w m' n' := by
  refine ⟨s.a.intercept (s.R*t-s.W t),s.b.intercept (t-s.R*s.W t),?_⟩
  intro w m' n'
  have a := s.a.certificate (s.R*t-s.W t) (s.R*t-w) m'
  have b := s.b.certificate (t-s.R*s.W t) (t-s.R*w) n'
  have h := s.eqn t
  unfold force at h
  rw [show s.b.H (t-s.R*s.W t) = -s.b.H (s.R*s.W t-t) by rw [← s.b.odd]; congr 1; ring,
    s.common] at b
  unfold objective
  linarith only [a,b,congrArg (fun x : ℝ => x*(w-s.W t)) h]

theorem increasing : StrictMono s.W := by
  intro t u h
  have a := s.up (s.W t) h
  rw [s.eqn] at a
  by_contra! he
  have hle := (s.down u).antitone he
  rw [s.eqn] at hle
  exact a.not_ge hle

theorem continuous : Continuous s.W := by
  have bound (t u : ℝ) (h : t ≤ u) : s.W u-s.W t ≤ s.R*(u-t) := by
    by_contra! hh
    have a := s.a.inc (show s.R*u-s.W u < s.R*t-s.W t by linarith)
    have b := s.b.inc (show s.R*s.W t-t < s.R*s.W u-u by
      linarith [mul_lt_mul_of_pos_left hh s.rp, mul_le_mul_of_nonneg_right s.rs.le (sub_nonneg.mpr h)])
    have c := s.eqn t
    have e := s.eqn u
    unfold force at c e
    linarith [mul_lt_mul_of_pos_left b s.rp]
  apply Metric.continuous_iff.mpr
  intro x ε hε
  refine ⟨ε/s.R,div_pos hε s.rp,?_⟩
  intro y hy
  rw [Real.dist_eq] at hy ⊢
  have a := (lt_div_iff₀ s.rp).mp hy
  rcases le_total x y with h|h
  · rw [abs_of_nonneg (sub_nonneg.mpr h)] at a
    rw [abs_of_nonneg (sub_nonneg.mpr (s.increasing.monotone h))]
    linarith [bound x y h]
  · rw [abs_of_nonpos (sub_nonpos.mpr h)] at a
    rw [abs_of_nonpos (sub_nonpos.mpr (s.increasing.monotone h))]
    linarith [bound y x h]

def gain := s.R*(s.a.h+s.b.h)/(s.a.h+s.b.h*s.R^2)
def mse := 2*s.R/(1+s.R^2)

theorem near : ∀ᶠ t in 𝓝 (0:ℝ), s.W t = s.gain*t := by
  have x : Tendsto (fun t => s.R*t-s.gain*t) (𝓝 (0:ℝ)) (𝓝 0) := by
    simpa using (show Continuous (fun t => s.R*t-s.gain*t) by fun_prop).tendsto 0
  have y : Tendsto (fun t => s.R*(s.gain*t)-t) (𝓝 (0:ℝ)) (𝓝 0) := by
    simpa using (show Continuous (fun t => s.R*(s.gain*t)-t) by fun_prop).tendsto 0
  have hp := add_pos s.a.hpos (mul_pos s.b.hpos (pow_pos s.rp 2))
  have eq : s.gain*(s.a.h+s.b.h*s.R^2) = s.R*(s.a.h+s.b.h) := div_mul_cancel₀ _ hp.ne'
  filter_upwards [x.eventually s.a.near,y.eventually s.b.near] with t ht hu
  apply (s.down t).injective
  rw [s.eqn,force,ht,hu]
  linarith only [congrArg (fun z : ℝ => z*t) eq]

theorem mse_id : s.mse*(1+s.R^2) = 2*s.R :=
  div_mul_cancel₀ _ (by positivity : 0 < 1+s.R^2).ne'

theorem mse_range : 0 < s.mse ∧ s.mse < 1 := by
  have r := s.rp
  rw [mse]
  exact ⟨by positivity,(div_lt_iff₀ (by positivity)).mpr (by nlinarith [sq_pos_of_ne_zero (sub_pos.mpr s.hr).ne'])⟩

/-- The same features with squared loss against any precomputed label
whose odd part has loadings (R,1). -/
theorem mse_fit (t w : ℝ) :
    (s.R*t-w)^2+(t-s.R*w)^2 = (s.R*t-s.mse*t)^2+(t-s.R*(s.mse*t))^2
      + (1+s.R^2)*(w-s.mse*t)^2 := by
  linarith only [congrArg (fun x : ℝ => x*t*(w-s.mse*t)) s.mse_id]

theorem far : ∀ᶠ t in atTop, s.W t = s.mse*t := by
  have a : 0 < s.R-s.mse := by linarith [s.hr,s.mse_range.2]
  have b : 0 < s.R*s.mse-1 := by
    by_contra! h
    linarith only [s.mse_id,s.rs,mul_le_mul_of_nonneg_right h (by positivity : 0 ≤ 1+s.R^2),
      congrArg (fun x : ℝ => x*s.R) s.mse_id]
  have x := (tendsto_id.const_mul_atTop a).eventually s.a.far
  have y := (tendsto_id.const_mul_atTop b).eventually s.b.far
  filter_upwards [x,y] with t ht hu
  apply (s.down t).injective
  simp only [id_eq] at ht hu
  rw [s.eqn,force,show s.R*t-s.mse*t = (s.R-s.mse)*t by ring,
    show s.R*(s.mse*t)-t = (s.R*s.mse-1)*t by ring,ht,hu,s.common]
  linarith only [congrArg (fun z : ℝ => z*(2*s.a.τ*(1-s.a.τ)*t)) s.mse_id]

end Swap
end
end FEQ.Sharp
