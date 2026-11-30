"""Replicate Table 3 plain vs. reweighted least-squares hyper-covariance sweep."""

from __future__ import annotations

import time
import numpy as np

from replicate_table3 import (
    build_design_batch,
    fit_plain_ls,
    generate_tasks,
    verify_design_operator,
)


def clip_eigenvalues(
    mat: np.ndarray, low: float = 0.25, high: float = 4.0
) -> np.ndarray:
    """Symmetrize a matrix and clip its eigenvalues to [low, high]."""
    sym_mat = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym_mat)
    clipped = np.clip(eigvals, low, high)
    out = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (out + out.T)


def compute_inv_sqrt_weights(
    x_batch: np.ndarray,
    omega_pilot: np.ndarray,
    p: int,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Compute symmetric B = (X @ Omega_pilot @ X.T / p + noise_var * I_n)^(-1/2) per task."""
    n = x_batch.shape[1]
    eye_n = np.eye(n)
    sigma_pilot = (
        x_batch @ omega_pilot @ np.swapaxes(x_batch, -1, -2)
    ) / p + noise_var * eye_n
    sigma_pilot = 0.5 * (sigma_pilot + np.swapaxes(sigma_pilot, -1, -2))

    evals, evecs = np.linalg.eigh(sigma_pilot)
    inv_sqrt = 1.0 / np.sqrt(evals)
    b_batch = (evecs * inv_sqrt[:, None, :]) @ np.swapaxes(evecs, -1, -2)
    return 0.5 * (b_batch + np.swapaxes(b_batch, -1, -2))


def fit_reweighted_ls(
    x_all: np.ndarray,
    y_all: np.ndarray,
    omega_pilot: np.ndarray | None,
    p: int,
    n: int,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> np.ndarray:
    """Fit reweighted LS estimator minimizing sum ||B @ R(A) @ B||_F^2 in batches.

    If omega_pilot is None, uses B = I_n for every task (for validation).
    """
    l_tasks = x_all.shape[0]
    eye_n = np.eye(n)
    xtx = np.zeros((p * p, p * p), dtype=np.float64)
    xty = np.zeros(p * p, dtype=np.float64)

    for start in range(0, l_tasks, batch_size):
        end = min(start + batch_size, l_tasks)
        bs = end - start
        x_batch = x_all[start:end]
        y_batch = y_all[start:end]

        if omega_pilot is None:
            b_batch = np.broadcast_to(eye_n, (bs, n, n))
        else:
            b_batch = compute_inv_sqrt_weights(
                x_batch=x_batch,
                omega_pilot=omega_pilot,
                p=p,
                noise_var=noise_var,
            )

        x_weighted = b_batch @ x_batch
        raw_target = y_batch[:, :, None] * y_batch[:, None, :] - noise_var * eye_n
        target_weighted = (b_batch @ raw_target @ b_batch).reshape(-1)

        j_weighted = build_design_batch(x_weighted, p)
        xtx += j_weighted.T @ j_weighted
        xty += j_weighted.T @ target_weighted

    a_vec = np.linalg.solve(xtx, xty)
    a_mat = a_vec.reshape(p, p)
    return 0.5 * (a_mat + a_mat.T)


def verify_weighted_design_and_identity_fit(
    p: int = 12, n: int = 6, noise_var: float = 1.0
) -> None:
    """Validate weighted design operator and identity-weight equivalence to plain LS."""
    rng = np.random.default_rng(54321)
    num_tasks = 5
    x_synth = rng.standard_normal((num_tasks, n, p))
    a_mat = rng.standard_normal((p, p))

    # Build a random SPD pilot matrix so B is a genuine symmetric inverse square root.
    m_rand = rng.standard_normal((p, p))
    omega_pilot = clip_eigenvalues((m_rand @ m_rand.T) / p, low=0.25, high=4.0)
    b_synth = compute_inv_sqrt_weights(
        x_batch=x_synth, omega_pilot=omega_pilot, p=p, noise_var=noise_var
    )

    x_weighted = b_synth @ x_synth
    j_weighted = build_design_batch(x_weighted, p)
    lhs = j_weighted @ a_mat.reshape(-1)

    rhs_mats = (
        b_synth @ x_synth @ a_mat @ np.swapaxes(x_synth, -1, -2) @ b_synth
    ) / p
    rhs = rhs_mats.reshape(-1)

    max_diff_op = float(np.max(np.abs(lhs - rhs)))
    if not np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12):
        raise AssertionError(
            f"Weighted design operator check failed: max_diff={max_diff_op:.3e}"
        )
    print(
        f"Weighted design operator check passed (max abs diff = {max_diff_op:.3e})."
    )

    # Verify B = I_n recovers the plain fit on a well-conditioned synthetic dataset.
    x_fit, y_fit = generate_tasks(
        l_tasks=200, seed=99, p=p, n=n, noise_var=noise_var, batch_size=128
    )
    omega_plain = fit_plain_ls(
        x_all=x_fit, y_all=y_fit, p=p, n=n, noise_var=noise_var, batch_size=128
    )
    omega_ident = fit_reweighted_ls(
        x_all=x_fit,
        y_all=y_fit,
        omega_pilot=None,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=128,
    )
    max_diff_fit = float(np.max(np.abs(omega_plain - omega_ident)))
    if not np.allclose(omega_plain, omega_ident, rtol=1e-12, atol=1e-12):
        raise AssertionError(
            f"Identity-weight equivalence check failed: max_diff={max_diff_fit:.3e}"
        )
    print(
        f"Identity-weight equivalence check passed (max abs diff = {max_diff_fit:.3e})."
    )


def run_paired_trial(
    l_tasks: int,
    seed: int,
    p: int = 12,
    n: int = 6,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> tuple[float, float]:
    """Run plain LS and reweighted LS on the exact same (X, y) and return both errors."""
    eye_p = np.eye(p)
    x_all, y_all = generate_tasks(
        l_tasks=l_tasks,
        seed=seed,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )

    omega_ls = fit_plain_ls(
        x_all=x_all,
        y_all=y_all,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    err_plain = float(np.sum((omega_ls - eye_p) ** 2))

    omega_pilot = clip_eigenvalues(omega_ls, low=0.25, high=4.0)
    omega_rw = fit_reweighted_ls(
        x_all=x_all,
        y_all=y_all,
        omega_pilot=omega_pilot,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    err_rw = float(np.sum((omega_rw - eye_p) ** 2))

    return err_plain, err_rw


def main() -> None:
    p = 12
    noise_var = 1.0
    batch_size = 128
    seeds = list(range(20))

    configs = [
        (2, 17280),
        (2, 69120),
        (6, 2468),
        (6, 9874),
        (12, 664),
        (12, 2658),
    ]
    ref_reweighted = {
        (2, 17280): 1.025,
        (2, 69120): 0.270,
        (6, 2468): 1.067,
        (6, 9874): 0.305,
        (12, 664): 1.565,
        (12, 2658): 0.421,
    }

    verify_design_operator(p=p, n=6)
    verify_weighted_design_and_identity_fit(p=p, n=6, noise_var=noise_var)
    print()

    header = (
        f"{'n':>2} | {'L':>5} | {'Trials':>6} | "
        f"{'Plain Mean (SE)':>19} | {'RW Mean (SE)':>19} | "
        f"{'Plain Norm':>10} | {'RW Norm':>9} | "
        f"{'Paired Diff (SE)':>19} | {'Ref RW':>6} | {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))

    for n, l_tasks in configs:
        t0 = time.perf_counter()
        paired = np.array(
            [
                run_paired_trial(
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

        plain_errs = paired[:, 0]
        rw_errs = paired[:, 1]
        diffs = plain_errs - rw_errs

        n_trials = len(seeds)
        sqrt_t = np.sqrt(n_trials)

        plain_mean = float(np.mean(plain_errs))
        plain_se = float(np.std(plain_errs, ddof=1) / sqrt_t)

        rw_mean = float(np.mean(rw_errs))
        rw_se = float(np.std(rw_errs, ddof=1) / sqrt_t)

        diff_mean = float(np.mean(diffs))
        diff_se = float(np.std(diffs, ddof=1) / sqrt_t)

        scale = l_tasks * n * (n + 1) / (p**4)
        plain_norm = float(scale * plain_mean)
        rw_norm = float(scale * rw_mean)
        ref_val = ref_reweighted[(n, l_tasks)]

        print(
            f"{n:>2} | {l_tasks:>5} | {n_trials:>6} | "
            f"{plain_mean:>8.6f} ({plain_se:>8.6f}) | "
            f"{rw_mean:>8.6f} ({rw_se:>8.6f}) | "
            f"{plain_norm:>10.6f} | {rw_norm:>9.6f} | "
            f"{diff_mean:>8.6f} ({diff_se:>8.6f}) | "
            f"{ref_val:>6.3f} | {elapsed:>7.2f}"
        )


if __name__ == "__main__":
    main()
