"""Heterogeneous task-size Gaussian moments experiment."""

from __future__ import annotations

import time
import numpy as np

from experiment_correlated_covariance import build_correlated_omega, mean_and_se
from experiment_gaussian_moments import (
    accumulate_moment_batch,
    fit_gaussian_moments,
    invert_population_moment,
)
from replicate_table3 import generate_tasks


def fit_heterogeneous_moments(
    task_groups: list[tuple[int, np.ndarray, np.ndarray]],
    p: int,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit q_l-weighted and uniform-averaged corrected estimates from grouped (n_g, X_g, y_g).

    Each group has tasks of equal size n_g and q_g = n_g * (n_g + 1). Since M_{n_g}^{-1}
    is linear, summing per-task U_l within group g equals L_g * M_{n_g}^{-1}(T_bar_g).
    """
    weighted_sum = np.zeros((p, p), dtype=np.float64)
    uniform_sum = np.zeros((p, p), dtype=np.float64)
    total_q = 0
    total_tasks = 0

    for n_g, x_g, y_g in task_groups:
        l_g = x_g.shape[0]
        if l_g == 0:
            continue
        t_sum_g = np.zeros((p, p), dtype=np.float64)
        for start in range(0, l_g, batch_size):
            end = min(start + batch_size, l_g)
            t_sum_g += accumulate_moment_batch(
                x_g[start:end], y_g[start:end], noise_var=noise_var
            )

        u_sum_g = l_g * invert_population_moment(t_sum_g / l_g, p=p, n=n_g)
        q_g = n_g * (n_g + 1)
        weighted_sum += q_g * u_sum_g
        uniform_sum += u_sum_g
        total_q += l_g * q_g
        total_tasks += l_g

    return weighted_sum / total_q, uniform_sum / total_tasks


def validate_heterogeneous_estimator(
    omega_true: np.ndarray, chol_omega: np.ndarray, p: int = 12, noise_var: float = 1.0
) -> None:
    """Verify homogeneous reduction, explicit per-task U_l agreement, and schedule invariants."""
    # 1. Equal task sizes must reduce identically to fit_gaussian_moments
    x_hom, y_hom = generate_tasks(
        l_tasks=40, seed=7, p=p, n=6, noise_var=noise_var, batch_size=128, chol_omega=chol_omega
    )
    omega_gm = fit_gaussian_moments(
        x_hom, y_hom, p=p, n=6, noise_var=noise_var, batch_size=128
    )
    omega_w_hom, omega_u_hom = fit_heterogeneous_moments(
        [(6, x_hom, y_hom)], p=p, noise_var=noise_var, batch_size=128
    )
    diff_w = float(np.max(np.abs(omega_w_hom - omega_gm)))
    diff_u = float(np.max(np.abs(omega_u_hom - omega_gm)))
    if not (np.allclose(omega_w_hom, omega_gm, rtol=1e-14, atol=1e-14)
            and np.allclose(omega_u_hom, omega_gm, rtol=1e-14, atol=1e-14)):
        raise AssertionError(
            f"Homogeneous reduction failed: diff_w={diff_w:.3e}, diff_u={diff_u:.3e}"
        )
    print(
        f"Homogeneous reduction check passed (max abs diff: weighted={diff_w:.3e}, uniform={diff_u:.3e}).",
        flush=True,
    )

    # 2. Mixed task sizes must match explicit per-task U_l accumulation
    x_2, y_2 = generate_tasks(
        l_tasks=15, seed=101, p=p, n=2, noise_var=noise_var, batch_size=128, chol_omega=chol_omega
    )
    x_8, y_8 = generate_tasks(
        l_tasks=18, seed=102, p=p, n=8, noise_var=noise_var, batch_size=128, chol_omega=chol_omega
    )
    omega_w_mix, omega_u_mix = fit_heterogeneous_moments(
        [(2, x_2, y_2), (8, x_8, y_8)], p=p, noise_var=noise_var, batch_size=128
    )

    explicit_w = np.zeros((p, p), dtype=np.float64)
    explicit_u = np.zeros((p, p), dtype=np.float64)
    q_total = 0
    l_total = 0
    for n_g, x_g, y_g in [(2, x_2, y_2), (8, x_8, y_8)]:
        q_g = n_g * (n_g + 1)
        for x_t, y_t in zip(x_g, y_g):
            s_t = x_t.T @ y_t
            t_t = np.outer(s_t, s_t) - noise_var * (x_t.T @ x_t)
            u_t = invert_population_moment(t_t, p=p, n=n_g)
            explicit_w += q_g * u_t
            explicit_u += u_t
            q_total += q_g
            l_total += 1
    explicit_w /= q_total
    explicit_u /= l_total

    diff_mix_w = float(np.max(np.abs(omega_w_mix - explicit_w)))
    diff_mix_u = float(np.max(np.abs(omega_u_mix - explicit_u)))
    if not (np.allclose(omega_w_mix, explicit_w, rtol=1e-13, atol=1e-13)
            and np.allclose(omega_u_mix, explicit_u, rtol=1e-13, atol=1e-13)):
        raise AssertionError(
            f"Explicit per-task U_l check failed: diff_w={diff_mix_w:.3e}, diff_u={diff_mix_u:.3e}"
        )
    print(
        f"Explicit per-task U_l check passed (max abs diff: weighted={diff_mix_w:.3e}, uniform={diff_mix_u:.3e}).",
        flush=True,
    )

    # 3. Schedule invariant check for L in {220, 880, 3520}
    for l_tasks in [220, 880, 3520]:
        if l_tasks % 11 != 0:
            raise AssertionError(f"L={l_tasks} is not divisible by 11")
        l_2 = 5 * (l_tasks // 11)
        l_8 = 6 * (l_tasks // 11)
        q_hom = l_tasks * (6 * 7)
        q_mix = l_2 * (2 * 3) + l_8 * (8 * 9)
        if not (l_2 + l_8 == l_tasks and q_hom == q_mix == 42 * l_tasks):
            raise AssertionError(f"Schedule mismatch at L={l_tasks}")
    print(
        "Schedule invariant check passed: for L in [220, 880, 3520], "
        "both schedules have L_2 + L_8 = L and sum(q_l) = 42*L.",
        flush=True,
    )


def main() -> None:
    p = 12
    noise_var = 1.0
    batch_size = 128
    seeds = list(range(20))
    l_values = [220, 880, 3520]

    omega_true = build_correlated_omega(p=p, seed=2026)
    chol_omega = np.linalg.cholesky(omega_true)
    id_err = float(np.sum((np.eye(p) - omega_true) ** 2))

    validate_heterogeneous_estimator(
        omega_true=omega_true, chol_omega=chol_omega, p=p, noise_var=noise_var
    )
    print(f"Identity baseline (Omega_hat = I_{p}) squared Frobenius error: {id_err:.6f}\n", flush=True)

    rows = []
    t_total_start = time.perf_counter()

    for l_tasks in l_values:
        t0 = time.perf_counter()
        l_2 = 5 * (l_tasks // 11)
        l_8 = 6 * (l_tasks // 11)
        sum_q = 42 * l_tasks

        hom_errs = []
        mix_w_errs = []
        mix_u_errs = []

        for seed in seeds:
            # Homogeneous schedule: n=6 for all L tasks
            x_hom, y_hom = generate_tasks(
                l_tasks=l_tasks,
                seed=seed,
                p=p,
                n=6,
                noise_var=noise_var,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )
            omega_hom = fit_gaussian_moments(
                x_all=x_hom,
                y_all=y_hom,
                p=p,
                n=6,
                noise_var=noise_var,
                batch_size=batch_size,
            )
            hom_errs.append(float(np.sum((omega_hom - omega_true) ** 2)))

            # Mixed schedule: 5/11 at n=2 and 6/11 at n=8, independent RNG streams per group
            ss_2 = np.random.SeedSequence([500001, l_tasks, seed, 2])
            ss_8 = np.random.SeedSequence([500001, l_tasks, seed, 8])
            x_2, y_2 = generate_tasks(
                l_tasks=l_2,
                seed=ss_2,
                p=p,
                n=2,
                noise_var=noise_var,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )
            x_8, y_8 = generate_tasks(
                l_tasks=l_8,
                seed=ss_8,
                p=p,
                n=8,
                noise_var=noise_var,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )
            omega_w, omega_u = fit_heterogeneous_moments(
                task_groups=[(2, x_2, y_2), (8, x_8, y_8)],
                p=p,
                noise_var=noise_var,
                batch_size=batch_size,
            )
            mix_w_errs.append(float(np.sum((omega_w - omega_true) ** 2)))
            mix_u_errs.append(float(np.sum((omega_u - omega_true) ** 2)))

        elapsed = time.perf_counter() - t0
        hom_arr = np.array(hom_errs, dtype=np.float64)
        w_arr = np.array(mix_w_errs, dtype=np.float64)
        u_arr = np.array(mix_u_errs, dtype=np.float64)
        diff_arr = u_arr - w_arr  # positive = q-weighted beats uniform average

        hom_m, hom_se = mean_and_se(hom_arr)
        w_m, w_se = mean_and_se(w_arr)
        u_m, u_se = mean_and_se(u_arr)
        d_m, d_se = mean_and_se(diff_arr)

        scale = sum_q / (p**4)
        rows.append(
            {
                "L": l_tasks,
                "sum_q": sum_q,
                "hom_m": hom_m,
                "hom_se": hom_se,
                "hom_norm": scale * hom_m,
                "w_m": w_m,
                "w_se": w_se,
                "w_norm": scale * w_m,
                "u_m": u_m,
                "u_se": u_se,
                "u_norm": scale * u_m,
                "d_m": d_m,
                "d_se": d_se,
                "elapsed": elapsed,
            }
        )

    total_elapsed = time.perf_counter() - t_total_start

    hdr1 = (
        f"{'L':>4} | {'sum(q_l)':>8} | {'Homog n=6 (SE)':>19} | "
        f"{'Mixed q-Wt (SE)':>19} | {'Mixed Unif (SE)':>19} | {'Time(s)':>7}"
    )
    print("MEAN SQUARED FROBENIUS ERROR (SE) ACROSS SEEDS 0-19 (Identity ref at L=220: 2.430000)")
    print(hdr1)
    print("-" * len(hdr1))
    for r in rows:
        print(
            f"{r['L']:>4} | {r['sum_q']:>8} | "
            f"{r['hom_m']:>8.6f} ({r['hom_se']:>8.6f}) | "
            f"{r['w_m']:>8.6f} ({r['w_se']:>8.6f}) | "
            f"{r['u_m']:>8.6f} ({r['u_se']:>8.6f}) | "
            f"{r['elapsed']:>7.3f}"
        )

    print()
    hdr2 = (
        f"{'L':>4} | {'sum(q_l)':>8} | {'Homog Norm':>10} | {'q-Wt Norm':>10} | "
        f"{'Unif Norm':>10} | {'Paired Diff Unif-Wt (SE)':>24}"
    )
    print("NORMALIZED ERROR sum(q_l)*mean_error/p^4 AND PAIRED DIFFERENCES")
    print(hdr2)
    print("-" * len(hdr2))
    for r in rows:
        print(
            f"{r['L']:>4} | {r['sum_q']:>8} | "
            f"{r['hom_norm']:>10.5f} | {r['w_norm']:>10.5f} | {r['u_norm']:>10.5f} | "
            f"{r['d_m']:>+12.6f} ({r['d_se']:>9.6f})"
        )

    print(f"\nTotal elapsed time: {total_elapsed:.3f} s", flush=True)


if __name__ == "__main__":
    main()
