module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.FieldSimp

/-! Population regressions for the four-state FEQ separation. The common
positive factor in the τ = 9/10 objective has been removed. -/
@[expose] public section

namespace FEQ

noncomputable section

def loss (x : ℝ) := if 0 ≤ x then 9*x^2 else x^2
def score (x : ℝ) := if 0 ≤ x then 9*x else x

private theorem score_pos {x : ℝ} (h : 0 ≤ x) : score x = 9*x := ite_eq_left h
private theorem score_neg {x : ℝ} (h : x ≤ 0) : score x = x := by
  by_cases h' : 0 ≤ x
  · simp [le_antisymm h h', score]
  · exact ite_eq_right h'

theorem point_certificate (x y : ℝ) :
    loss x + 2*score x*(y-x) + (y-x)^2 ≤ loss y := by
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · simp only [loss, score, ite_eq_left hx, ite_eq_left hy]
    nlinarith [sq_nonneg (y-x)]
  · simp only [loss, score, ite_eq_left hx, ite_eq_right hy]
    nlinarith [sq_nonneg x, mul_nonpos_of_nonneg_of_nonpos hx (le_of_not_ge hy)]
  · simp only [loss, score, ite_eq_right hx, ite_eq_left hy]
    nlinarith [sq_nonneg y]
  · simp only [loss, score, ite_eq_right hx, ite_eq_right hy]
    linarith

/-- p is ten times the probability of action 1. The four arguments of the
loss are exactly the four (action, sign) residuals of one group. -/
def groupLoss (p v k : ℝ) :=
  (10-p)*(loss (-v+k) + loss (-v-k)) + p*(loss (1-v+k) + loss (1-v-k))

def evenScore (p v k : ℝ) :=
  (10-p)*(score (-v+k) + score (-v-k)) + p*(score (1-v+k) + score (1-v-k))

def oddScore (p v k : ℝ) :=
  (10-p)*(score (-v+k) - score (-v-k)) + p*(score (1-v+k) - score (1-v-k))

private theorem group_certificate (p v k v' k' : ℝ) (hp : 0 ≤ p) (hp' : p ≤ 10) :
    groupLoss p v k + 2*((v-v')*evenScore p v k + (k'-k)*oddScore p v k)
      + 20*((v'-v)^2 + (k'-k)^2) ≤ groupLoss p v' k' := by
  have h := add_le_add
    (mul_le_mul_of_nonneg_left (add_le_add (point_certificate (-v+k) (-v'+k'))
      (point_certificate (-v-k) (-v'-k'))) (sub_nonneg.mpr hp'))
    (mul_le_mul_of_nonneg_left (add_le_add (point_certificate (1-v+k) (1-v'+k'))
      (point_certificate (1-v-k) (1-v'-k'))) hp)
  unfold groupLoss evenScore oddScore
  linarith only [h]

private theorem even_flip (p v k : ℝ) : evenScore p v (-k) = evenScore p v k := by
  simp only [evenScore, sub_eq_add_neg, neg_neg]
  ring

private theorem odd_flip (p v k : ℝ) : oddScore p v (-k) = -oddScore p v k := by
  simp only [oddScore, sub_eq_add_neg, neg_neg]
  ring

private theorem loss_flip (p v k : ℝ) : groupLoss p v (-k) = groupLoss p v k := by
  simp only [groupLoss, sub_eq_add_neg, neg_neg]
  ring

def highMean (k : ℝ) : ℝ :=
  if k ≤ 1/82 then 81/82 else if k ≤ 9/2 then (45+36*k)/46 else 9/10+4*k/5
def lowMean (k : ℝ) : ℝ := if k ≤ 1/2 then 1/2 else 1/10+4*k/5
def highForce (k : ℝ) : ℝ :=
  if k ≤ 1/82 then 164*k else if k ≤ 9/2 then (36+820*k)/23 else 36*k

set_option maxHeartbeats 2000000 in
private theorem high_scores (k : ℝ) (hk : 0 ≤ k) :
    evenScore 9 (highMean k) k = 0 ∧ oddScore 9 (highMean k) k = highForce k := by
  unfold highMean highForce
  split_ifs with h₁ h₂ <;> constructor <;> (first | unfold evenScore | unfold oddScore) <;>
    unfold score <;> split_ifs <;> linarith

set_option maxHeartbeats 2000000 in
private theorem low_scores (k : ℝ) (hk : 0 ≤ k) :
    evenScore 1 (lowMean k) k = 0 ∧ oddScore 1 (lowMean k) k = 36*k := by
  unfold lowMean
  split_ifs with h <;> constructor <;> (first | unfold evenScore | unfold oddScore) <;>
    unfold score <;> split_ifs <;> linarith

def edge : ℝ := 77/1476
def farEdge : ℝ := 45/4

/-- Nonnegative-input coefficient of the exact constrained V minimizer. -/
def posFit (t : ℝ) : ℝ :=
  if t ≤ edge then 59*t/77 else if t ≤ farEdge then (619*t+9)/1033 else 3*t/5

private theorem balance (t : ℝ) (ht : 0 ≤ t) :
    0 ≤ t-posFit t ∧ 0 ≤ 2*posFit t-t ∧ highForce (t-posFit t) = 72*(2*posFit t-t) := by
  unfold posFit edge farEdge
  split_ifs with h₁ h₂
  · refine ⟨by linarith, by linarith, ?_⟩
    rw [highForce, ite_eq_left (by linarith)]
    ring
  · refine ⟨by linarith, by linarith, ?_⟩
    rw [highForce, ite_eq_right (by linarith), ite_eq_left (by linarith)]
    ring
  · refine ⟨by linarith, by linarith, ?_⟩
    rw [highForce, ite_eq_right (by linarith), ite_eq_right (by linarith)]
    ring

def vObjective (t v₁ v₂ w : ℝ) := groupLoss 9 v₁ (t-w) + groupLoss 1 v₂ (t-2*w)
def fit (t : ℝ) : ℝ := if 0 ≤ t then posFit t else -posFit (-t)

private theorem v_flip (t v₁ v₂ w : ℝ) :
    vObjective (-t) v₁ v₂ (-w) = vObjective t v₁ v₂ w := by
  unfold vObjective
  rw [show -t- -w = -(t-w) by ring, show -t-2* -w = -(t-2*w) by ring, loss_flip, loss_flip]

/-- A lower bound on the objective everywhere, not just in the candidate's
sign cell. It also proves uniqueness of all three regression coefficients. -/
private theorem positive_fit (t : ℝ) (ht : 0 ≤ t) :
    ∃ m n : ℝ, ∀ v₁ v₂ w : ℝ, vObjective t m n (posFit t) +
      20*((v₁-m)^2+(v₂-n)^2) + 100*(w-posFit t)^2 ≤ vObjective t v₁ v₂ w := by
  let k := t-posFit t
  let l := 2*posFit t-t
  obtain ⟨hk, hl, hf⟩ := balance t ht
  obtain ⟨hz, hq⟩ := high_scores k hk
  obtain ⟨hz', hq'⟩ := low_scores l hl
  refine ⟨highMean k, lowMean l, ?_⟩
  intro v₁ v₂ w
  have h₁ := group_certificate 9 (highMean k) k v₁ (t-w) (by norm_num) (by norm_num)
  have h₂ := group_certificate 1 (lowMean l) (-l) v₂ (t-2*w) (by norm_num) (by norm_num)
  rw [hz, hq, show highForce k = 72*l from hf] at h₁
  rw [even_flip, odd_flip, hz', hq'] at h₂
  unfold vObjective
  rw [show t-posFit t = k from rfl, show t-2*posFit t = -l by dsimp [l]; ring]
  dsimp only [k, l] at h₁ h₂ ⊢
  linarith only [h₁, h₂]

theorem exact_value_fit (t : ℝ) :
    ∃ m n : ℝ, ∀ v₁ v₂ w : ℝ, vObjective t m n (fit t) +
      20*((v₁-m)^2+(v₂-n)^2) + 100*(w-fit t)^2 ≤ vObjective t v₁ v₂ w := by
  by_cases h : 0 ≤ t
  · simpa [fit, h] using positive_fit t h
  · obtain ⟨m, n, cert⟩ := positive_fit (-t) (by linarith)
    refine ⟨m, n, ?_⟩
    intro v₁ v₂ w
    have hc := cert v₁ v₂ (-w)
    rw [v_flip] at hc
    have flip : vObjective t m n (-posFit (-t)) = vObjective (-t) m n (posFit (-t)) := by
      simpa only [neg_neg] using v_flip (-t) m n (posFit (-t))
    rw [fit, ite_eq_right h, flip]
    linarith only [hc]

/-- Actual weighted sum of the eight squared TD residuals, written with
action-slope error x, centered group offsets b₁,b₂, fitted odd coefficient y
and target odd coefficients h, 2h. -/
def pair (b d : ℝ) := (b+d)^2 + (b-d)^2
def qObjective (x b₁ b₂ y h : ℝ) :=
  pair b₁ (y-h) + 9*pair (x+b₁) (y-h) + 9*pair b₂ (y-2*h) + pair (x+b₂) (y-2*h)

theorem critic_certificate (x b₁ b₂ y h : ℝ) :
    qObjective x b₁ b₂ y h = qObjective 0 0 0 (3*h/2) h +
      2*(b₁^2+9*(x+b₁)^2+9*b₂^2+(x+b₂)^2) + 40*(y-3*h/2)^2 := by
  unfold qObjective pair
  ring

theorem mse_certificate (t w : ℝ) :
    (t-w)^2+(t-2*w)^2 = t^2/5 + 5*(w-3*t/5)^2 := by ring

/-- Unavoidable mean-square deviation from the four conditional expectiles.
The offsets d₁,d₂ are arbitrary, including the optimal regression offsets. -/
theorem conditional_fit_floor (t w d₁ d₂ : ℝ) :
    t^2/10 ≤ (pair d₁ (t-w) + pair d₂ (t-2*w))/4 := by
  unfold pair
  nlinarith only [mse_certificate t w, sq_nonneg (w-3*t/5), sq_nonneg d₁, sq_nonneg d₂]

def bernScore (p q₀ q₁ v : ℝ) := (1-p)*score (q₀-v) + p*score (q₁-v)

private theorem score_growth {x y : ℝ} (h : x ≤ y) : y-x ≤ score y-score x := by
  unfold score
  split_ifs <;> linarith

private theorem root_slope {p x y : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1) (q₀ q₁ : ℝ)
    (h : x ≤ y) : y-x ≤ bernScore p q₀ q₁ x-bernScore p q₀ q₁ y := by
  have a := mul_le_mul_of_nonneg_left
    (score_growth (show q₀-y ≤ q₀-x by linarith)) (sub_nonneg.mpr hp')
  have b := mul_le_mul_of_nonneg_left
    (score_growth (show q₁-y ≤ q₁-x by linarith)) hp
  unfold bernScore
  linarith only [a,b]

/-- The Lean score is ten times the paper's score, so this yields the
pointwise lower bound (1/10)|v-e| for the unscaled residual. -/
theorem conditional_residual {p e : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 1) (q₀ q₁ v : ℝ)
    (he : bernScore p q₀ q₁ e = 0) : |v-e| ≤ |bernScore p q₀ q₁ v| := by
  rcases le_total v e with h|h
  · have slope := root_slope hp hp' q₀ q₁ h
    rw [he] at slope
    rw [abs_of_nonpos (sub_nonpos.mpr h)]
    linarith only [slope, le_abs_self (bernScore p q₀ q₁ v)]
  · have slope := root_slope hp hp' q₀ q₁ h
    rw [he] at slope
    rw [abs_of_nonneg (sub_nonneg.mpr h)]
    linarith only [slope, neg_le_abs (bernScore p q₀ q₁ v)]

/-- Every possible binary candidate bank, translated by an arbitrary state
offset x. n,k may even be real nonnegative masses. -/
theorem empirical_root (n k x : ℝ) (hn : 0 < n) (hk : 0 ≤ k) (hkn : k ≤ n) :
    let e := 9*k/(n+8*k)
    (n-k)*score (x-(x+e)) + k*score (1+x-(x+e)) = 0 := by
  dsimp only
  have h : 0 < n+8*k := by linarith
  have h₀ : 0 ≤ 9*k/(n+8*k) := by positivity
  have h₁ : 9*k/(n+8*k) ≤ 1 := (div_le_iff₀ h).2 (by linarith)
  rw [score_neg (by linarith), score_pos (by linarith)]
  field_simp
  ring

end
end FEQ
