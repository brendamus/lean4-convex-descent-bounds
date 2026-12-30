module

public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Descent Lemma for L-Smooth Functions in Lean 4

Formalizes the 1D Descent Lemma and the gradient-descent step progress bound:
if `f : ℝ → ℝ` has derivative `f'` satisfying `|f' y - f' x| ≤ L * |y - x|`,
then for all `x y : ℝ`:
  `f y ≤ f x + f' x * (y - x) + (L / 2) * (y - x) ^ 2`.

Setting `y = x - (1 / L) * f' x` for `L > 0` yields:
  `f (x - (1 / L) * f' x) ≤ f x - (1 / (2 * L)) * (f' x) ^ 2`.
-/

/-- A derivative function `f'` is `L`-smooth (i.e., `L`-Lipschitz continuous). -/
@[expose] public def IsLSmooth (f' : ℝ → ℝ) (L : ℝ) : Prop :=
  ∀ x y, |f' y - f' x| ≤ L * |y - x|

/-- The Descent Lemma for `L`-smooth differentiable functions on `ℝ`,
    proved via monotonicity of the quadratic upper-bound gap function `g`. -/
public theorem descent_lemma
    (f f' : ℝ → ℝ) (L : ℝ)
    (hf : ∀ x, HasDerivAt f (f' x) x)
    (h_smooth : IsLSmooth f' L)
    (x y : ℝ) :
    f y ≤ f x + f' x * (y - x) + (L / 2) * (y - x) ^ 2 := by
  let g : ℝ → ℝ := fun t => f x + f' x * (t - x) + (L / 2) * (t - x) ^ 2 - f t
  have hg : ∀ t, HasDerivAt g (f' x + L * (t - x) - f' t) t := fun t => by
    have h_sub : HasDerivAt (fun t : ℝ => t - x) 1 t := (hasDerivAt_id t).sub_const x
    have h_lin : HasDerivAt (fun t : ℝ => f x + f' x * (t - x)) (f' x) t :=
      ((h_sub.const_mul (f' x)).const_add (f x)).congr_deriv (by ring)
    have h_quad : HasDerivAt (fun t : ℝ => (L / 2) * (t - x) ^ 2) (L * (t - x)) t :=
      ((h_sub.pow 2).const_mul (L / 2)).congr_deriv (by norm_num; ring)
    exact (h_lin.add h_quad).sub (hf t)
  have hg_cont : Continuous g := continuous_iff_continuousAt.mpr fun t => (hg t).continuousAt
  have hg_diff : Differentiable ℝ g := fun t => (hg t).differentiableAt
  have hg_deriv : ∀ t, deriv g t = f' x + L * (t - x) - f' t := fun t => (hg t).deriv
  have hgx : g x = 0 := by simp [g]
  by_cases hxy : x ≤ y
  · have h_mono : MonotoneOn g (Set.Ici x) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ici x) hg_cont.continuousOn hg_diff.differentiableOn
      intro t ht
      have htx : x ≤ t := interior_subset ht
      rw [hg_deriv t]
      have h1 : f' t - f' x ≤ |f' t - f' x| := le_abs_self _
      have hs : |f' t - f' x| ≤ L * |t - x| := h_smooth x t
      have habs : |t - x| = t - x := abs_of_nonneg (by linarith)
      rw [habs] at hs
      linarith
    have h_le : g x ≤ g y := h_mono le_rfl hxy hxy
    rw [hgx] at h_le
    simp only [g] at h_le
    linarith
  · have hyx : y ≤ x := le_of_not_ge hxy
    have h_anti : AntitoneOn g (Set.Iic x) := by
      apply antitoneOn_of_deriv_nonpos (convex_Iic x) hg_cont.continuousOn hg_diff.differentiableOn
      intro t ht
      have htx : t ≤ x := interior_subset ht
      rw [hg_deriv t]
      have h1 : -(f' t - f' x) ≤ |f' t - f' x| := neg_le_abs _
      have hs : |f' t - f' x| ≤ L * |t - x| := h_smooth x t
      have habs : |t - x| = -(t - x) := abs_of_nonpos (by linarith)
      rw [habs, mul_neg] at hs
      linarith
    have h_le : g x ≤ g y := h_anti hyx le_rfl hyx
    rw [hgx] at h_le
    simp only [g] at h_le
    linarith

/-- Gradient descent step progress bound:
    taking a step of size `1 / L` reduces `f` by at least `(1 / (2 * L)) * (f' x) ^ 2`. -/
public theorem gradient_step_progress
    (f f' : ℝ → ℝ) (L : ℝ) (hL : 0 < L)
    (hf : ∀ x, HasDerivAt f (f' x) x)
    (h_smooth : IsLSmooth f' L)
    (x : ℝ) :
    f (x - (1 / L) * f' x) ≤ f x - (1 / (2 * L)) * (f' x) ^ 2 := by
  have h_step := descent_lemma f f' L hf h_smooth x (x - (1 / L) * f' x)
  have h_rhs :
      f x + f' x * (x - (1 / L) * f' x - x) + (L / 2) * (x - (1 / L) * f' x - x) ^ 2 =
      f x - (1 / (2 * L)) * (f' x) ^ 2 := by
    field_simp [hL.ne']
    ring
  rw [h_rhs] at h_step
  exact h_step

#print axioms descent_lemma
#print axioms gradient_step_progress
