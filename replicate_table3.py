"""Replicate Table 3 plain least-squares hyper-covariance estimation experiment."""

from __future__ import annotations

import time
import numpy as np


def build_design_batch(x_batch: np.ndarray, p: int) -> np.ndarray:
    """Build stacked least-squares design rows J for a batch of tasks.

    For task t and target entry (a, b), the row is outer(X[t, a], X[t, b]).reshape(-1) / p.
    """
    # x_batch has shape (B, n, p) -> (B, n, n, p, p) -> (B * n * n, p * p)
    design = (
        x_batch[:, :, None, :, None] * x_batch[:, None, :, None, :]
    ) / p
    return design.reshape(-1, p * p)


def generate_tasks(
    l_tasks: int,
    seed: int,
    p: int = 12,
    n: int = 6,
    noise_var: float = 1.0,
    batch_size: int = 128,
    chol_omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate L independent tasks in fixed-size batches, preserving RNG draw order."""
    rng = np.random.default_rng(seed)
    sqrt_p = np.sqrt(p)
    sqrt_noise = np.sqrt(noise_var)

    x_all = np.empty((l_tasks, n, p), dtype=np.float64)
    y_all = np.empty((l_tasks, n), dtype=np.float64)

    for start in range(0, l_tasks, batch_size):
        end = min(start + batch_size, l_tasks)
        bs = end - start
        x_batch = rng.standard_normal((bs, n, p))
        z_batch = rng.standard_normal((bs, p))
        if chol_omega is None:
            beta_batch = z_batch / sqrt_p
        else:
            beta_batch = (z_batch @ chol_omega.T) / sqrt_p
        eps_batch = rng.standard_normal((bs, n)) * sqrt_noise

        x_all[start:end] = x_batch
        y_all[start:end] = np.einsum("bnp,bp->bn", x_batch, beta_batch) + eps_batch

    return x_all, y_all


def fit_plain_ls(
    x_all: np.ndarray,
    y_all: np.ndarray,
    p: int,
    n: int,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> np.ndarray:
    """Fit unconstrained least-squares Omega_hat from simulated (X, y) in batches."""
    l_tasks = x_all.shape[0]
    eye_n = np.eye(n)
    xtx = np.zeros((p * p, p * p), dtype=np.float64)
    xty = np.zeros(p * p, dtype=np.float64)

    for start in range(0, l_tasks, batch_size):
        end = min(start + batch_size, l_tasks)
        x_batch = x_all[start:end]
        y_batch = y_all[start:end]

        j_batch = build_design_batch(x_batch, p)
        target_batch = (
            y_batch[:, :, None] * y_batch[:, None, :] - noise_var * eye_n
        ).reshape(-1)

        xtx += j_batch.T @ j_batch
        xty += j_batch.T @ target_batch

    a_vec = np.linalg.solve(xtx, xty)
    a_mat = a_vec.reshape(p, p)
    return 0.5 * (a_mat + a_mat.T)


def verify_design_operator(p: int = 12, n: int = 6) -> None:
    """Verify J @ A.reshape(-1) matches (X @ A @ X.T / p).reshape(-1) on a synthetic set."""
    rng = np.random.default_rng(12345)
    num_tasks = 5
    x_synth = rng.standard_normal((num_tasks, n, p))
    a_mat = rng.standard_normal((p, p))

    j_mat = build_design_batch(x_synth, p)
    lhs = j_mat @ a_mat.reshape(-1)

    rhs_mats = (x_synth @ a_mat @ np.swapaxes(x_synth, -1, -2)) / p
    rhs = rhs_mats.reshape(-1)

    max_diff = float(np.max(np.abs(lhs - rhs)))
    if not np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12):
        raise AssertionError(
            f"Design operator check failed: max_diff={max_diff:.3e}"
        )
    print(f"Design operator sanity check passed (max abs diff = {max_diff:.3e}).")


def run_trial(
    l_tasks: int,
    seed: int,
    p: int = 12,
    n: int = 6,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> float:
    """Simulate L independent tasks, fit Omega_hat via batch normal equations, and return squared Frobenius error."""
    x_all, y_all = generate_tasks(
        l_tasks=l_tasks,
        seed=seed,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    omega_hat = fit_plain_ls(
        x_all=x_all,
        y_all=y_all,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    return float(np.sum((omega_hat - np.eye(p)) ** 2))


def main() -> None:
    p = 12
    n = 6
    noise_var = 1.0
    batch_size = 128
    seeds = list(range(20))
    l_values = [2468, 9874]

    verify_design_operator(p=p, n=n)
    print()

    results: dict[int, dict[str, float]] = {}

    header = (
        f"{'L':>6} | {'Trials':>6} | {'Mean Error':>11} | "
        f"{'Std Error':>10} | {'Normalized':>11} | {'Time (s)':>8}"
    )
    print(header)
    print("-" * len(header))

    for l_tasks in l_values:
        t0 = time.perf_counter()
        errors = np.array(
            [
                run_trial(
                    l_tasks=l_tasks,
                    seed=seed,
                    p=p,
                    n=n,
                    noise_var=noise_var,
                    batch_size=batch_size,
                )
                for seed in seeds
            ],
            dtype=np.float64,
        )
        elapsed = time.perf_counter() - t0

        mean_err = float(np.mean(errors))
        std_err = float(np.std(errors, ddof=1) / np.sqrt(len(errors)))
        norm_err = float(l_tasks * n * (n + 1) * mean_err / (p**4))

        results[l_tasks] = {
            "trials": float(len(errors)),
            "mean_error": mean_err,
            "std_error": std_err,
            "norm_error": norm_err,
            "elapsed": elapsed,
        }

        print(
            f"{l_tasks:>6} | {len(errors):>6} | {mean_err:>11.6f} | "
            f"{std_err:>10.6f} | {norm_err:>11.6f} | {elapsed:>8.3f}"
        )

    ratio = results[l_values[0]]["mean_error"] / results[l_values[1]]["mean_error"]
    l_ratio = l_values[1] / l_values[0]
    print()
    print(f"Error ratio (L={l_values[0]} / L={l_values[1]}): {ratio:.6f} (L ratio: {l_ratio:.4f})")


if __name__ == "__main__":
    main()
