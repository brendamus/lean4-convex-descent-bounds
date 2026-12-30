# Lean 4 Formal Verification of Descent Lemma & Optimization Bounds

Formal verification in **Lean 4 (Mathlib)** of the 1D **Descent Lemma** and the **gradient-descent step progress guarantee** for $L$-smooth functions, paired with a Python numerical validation harness and automated GitHub Actions verification.

## Main Theorems Verified

Let $f : \mathbb{R} \to \mathbb{R}$ be differentiable everywhere with derivative $f'$ satisfying the $L$-smoothness ($L$-Lipschitz gradient) condition:
$$|f'(y) - f'(x)| \le L |y - x| \quad \forall x, y \in \mathbb{R}$$

1. **Descent Lemma (`descent_lemma`):** For all $x, y \in \mathbb{R}$,
   $$f(y) \le f(x) + f'(x)(y - x) + \frac{L}{2}(y - x)^2$$
2. **Gradient Step Progress (`gradient_step_progress`):** For $L > 0$ and any $x \in \mathbb{R}$, taking step size $\eta = \frac{1}{L}$ guarantees
   $$f\!\left(x - \frac{1}{L}f'(x)\right) \le f(x) - \frac{1}{2L}\left(f'(x)\right)^2$$

*Note:* Neither theorem requires convexity—both hold for any differentiable $L$-smooth function on $\mathbb{R}$.

## Proof Strategy & Formalization Notes

* **Gap-function monotonicity:** Rather than setting up Bochner/interval integration of $f'$, the proof defines the quadratic upper-bound gap $g(t) = f(x) + f'(x)(t - x) + \frac{L}{2}(t - x)^2 - f(t)$ with $g(x) = 0$. Splitting on $x \le y$ vs. $y < x$, $L$-smoothness implies $g'(t) \ge 0$ on $[x, \infty)$ and $g'(t) \le 0$ on $(-\infty, x]$, so Mathlib's `monotoneOn_of_deriv_nonneg` and `antitoneOn_of_deriv_nonpos` directly yield $g(y) \ge g(x) = 0$.
* **Targeted absolute-value rewriting:** Because $|f'(t) - f'(x)| \le L|t - x|$ contains two absolute values, rewriting `abs_of_nonneg` blindly in Lean grabs $|f'(t) - f'(x)|$ instead of $|t - x|$. Isolating `|t - x|` explicitly avoids tactic misfires.
* **Axiom hygiene:** `#print axioms` confirms both theorems depend strictly on standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) with zero `sorry` or custom axioms.

## Repository Layout

* `Lean4ConvexDescentBounds/DescentLemma.lean` — Lean 4 definitions (`IsLSmooth`) and complete proofs (`descent_lemma`, `gradient_step_progress`)
* `python/validate_bounds.py` — Numerical validation testing bound tightness (quadratic) and non-quadratic/non-convex smooth functions (`softplus`, `sin`)
* `.github/workflows/lean.yml` — Automated CI verifying `lake build`, zero `sorry`/`admit`, and Python checks

## Reproduce Locally

```bash
# 1. Fetch precompiled Mathlib cache and verify Lean 4 proofs
lake exe cache get
lake build

# 2. Run numerical verification harness
python3 python/validate_bounds.py