import math


def softplus(x: float) -> float:
    """Numerically stable log(1 + exp(x))."""
    return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))


def sigmoid(x: float) -> float:
    """Derivative of softplus: 1 / (1 + exp(-x))."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def verify_function(name: str, f, f_prime, L: float, points: list[float]) -> None:
    """Verify both descent_lemma and gradient_step_progress numerically."""
    max_step_violation = 0.0
    min_step_margin = float("inf")

    for x in points:
        grad = f_prime(x)
        x_next = x - (1.0 / L) * grad
        actual_next = f(x_next)
        bound_next = f(x) - (1.0 / (2.0 * L)) * (grad ** 2)
        margin = bound_next - actual_next

        assert actual_next <= bound_next + 1e-12, (
            f"gradient_step_progress violated for {name} at x={x}: "
            f"actual={actual_next}, bound={bound_next}"
        )
        min_step_margin = min(min_step_margin, margin)
        max_step_violation = max(max_step_violation, -margin)

        # Also check the general descent_lemma across nearby y values
        for delta in (-2.0, -0.5, 0.5, 2.0):
            y = x + delta
            rhs = f(x) + grad * (y - x) + (L / 2.0) * ((y - x) ** 2)
            assert f(y) <= rhs + 1e-12, (
                f"descent_lemma violated for {name} at x={x}, y={y}"
            )

    print(
        f"[PASS] {name:28s} | L = {L:<4.2f} | "
        f"min step margin = {min_step_margin:+.2e}"
    )


def main() -> None:
    grid = [i * 0.5 for i in range(-10, 11)]  # -5.0 to 5.0 in steps of 0.5

    print("Validating Lean 4 Descent Lemma & Gradient Step Progress Bounds")
    print("-" * 72)

    # 1. Convex quadratic: f''(x) = 4 everywhere -> bound is exact (margin = 0)
    verify_function(
        "Quadratic: 2x^2 + 3x + 1",
        f=lambda x: 2.0 * x**2 + 3.0 * x + 1.0,
        f_prime=lambda x: 4.0 * x + 3.0,
        L=4.0,
        points=grid,
    )

    # 2. Convex ML loss (softplus): f''(x) = sigma(x)(1 - sigma(x)) <= 1/4
    verify_function(
        "Softplus: log(1 + exp(x))",
        f=softplus,
        f_prime=sigmoid,
        L=0.25,
        points=grid,
    )

    # 3. Non-convex smooth function: |f''(x)| = |sin(x)| <= 1
    verify_function(
        "Non-convex smooth: sin(x)",
        f=math.sin,
        f_prime=math.cos,
        L=1.0,
        points=grid,
    )

    print("-" * 72)
    print("All numerical checks passed within floating-point tolerance (1e-12).")


if __name__ == "__main__":
    main()