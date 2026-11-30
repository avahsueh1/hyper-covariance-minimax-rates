"""Focused implementation check for the unknown-heterogeneous-noise estimator."""

from __future__ import annotations

import time
import numpy as np

from experiment_correlated_covariance import mean_and_se
from experiment_gaussian_moments import accumulate_moment_batch, invert_population_moment
from replicate_table3 import generate_tasks
from replicate_table3_reweighted import clip_eigenvalues


def build_shifted_omega(p: int = 12, seed: int = 2026) -> np.ndarray:
    """Build correlated Omega using the QR basis (seed=2026) with half 0.70 and half 1.45 eigs."""
    rng = np.random.default_rng(seed)
    g_mat = rng.standard_normal((p, p))
    q_mat, _ = np.linalg.qr(g_mat)
    half = p // 2
    eigenvalues = np.array([0.70] * half + [1.45] * (p - half), dtype=np.float64)
    omega = (q_mat * eigenvalues) @ q_mat.T
    return 0.5 * (omega + omega.T)


def fit_unknown_noise_moments(
    task_groups: list[tuple[int, np.ndarray, np.ndarray]],
    p: int,
    batch_size: int = 128,
) -> np.ndarray:
    """Fit Omega_hat = (p/Q)*sum(S_l_tf) + (sum(v_l)/Q)*I without using noise variances."""
    s_tf_sum = np.zeros((p, p), dtype=np.float64)
    v_sum = 0.0
    total_q = 0
    eye_p = np.eye(p, dtype=np.float64)

    for n_g, x_g, y_g in task_groups:
        l_g = x_g.shape[0]
        s_sum_g = np.zeros((p, p), dtype=np.float64)
        v_sum_g = 0.0
        for start in range(0, l_g, batch_size):
            end = min(start + batch_size, l_g)
            x_b = x_g[start:end]
            y_b = y_g[start:end]
            s_b = np.einsum("bnp,bn->bp", x_b, y_b)
            s_sum_g += s_b.T @ s_b
            v_sum_g += float(np.sum(s_b**2) - p * np.sum(y_b**2))

        s_tf_sum += s_sum_g - (np.trace(s_sum_g) / p) * eye_p
        v_sum += v_sum_g
        total_q += l_g * n_g * (n_g + 1)

    return (p / total_q) * s_tf_sum + (v_sum / total_q) * eye_p


def fit_known_hetero_noise_moments(
    task_groups: list[tuple[int, np.ndarray, np.ndarray, float]],
    p: int,
    batch_size: int = 128,
) -> np.ndarray:
    """Fit q_l-weighted moment estimator using each group's true noise variance."""
    weighted_sum = np.zeros((p, p), dtype=np.float64)
    total_q = 0

    for n_g, x_g, y_g, noise_var_g in task_groups:
        l_g = x_g.shape[0]
        t_sum_g = np.zeros((p, p), dtype=np.float64)
        for start in range(0, l_g, batch_size):
            end = min(start + batch_size, l_g)
            t_sum_g += accumulate_moment_batch(
                x_g[start:end], y_g[start:end], noise_var=noise_var_g
            )
        u_sum_g = l_g * invert_population_moment(t_sum_g / l_g, p=p, n=n_g)
        q_g = n_g * (n_g + 1)
        weighted_sum += q_g * u_sum_g
        total_q += l_g * q_g

    return weighted_sum / total_q


def decompose_frobenius_error(
    omega_hat: np.ndarray, omega_true: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (total_mse, trace_zero_mse, identity_mse, est_avg_diag)."""
    p = omega_true.shape[0]
    eye_p = np.eye(p, dtype=np.float64)
    mu_hat = float(np.trace(omega_hat) / p)
    mu_true = float(np.trace(omega_true) / p)

    hat_tf = omega_hat - mu_hat * eye_p
    true_tf = omega_true - mu_true * eye_p

    total_mse = float(np.sum((omega_hat - omega_true) ** 2))
    tf_mse = float(np.sum((hat_tf - true_tf) ** 2))
    id_mse = float(p * (mu_hat - mu_true) ** 2)
    return total_mse, tf_mse, id_mse, mu_hat


def validate_unknown_noise_check(
    omega_true: np.ndarray, chol_omega: np.ndarray, p: int = 12
) -> None:
    """Validate Omega spectrum, batched vs explicit formulas, and orthogonal decomposition."""
    eigvals = np.linalg.eigvalsh(omega_true)
    mu_true = float(np.trace(omega_true) / p)
    if not (np.isclose(eigvals[0], 0.70, atol=1e-12) and np.isclose(eigvals[-1], 1.45, atol=1e-12)):
        raise AssertionError(f"Unexpected eigenvalues: {eigvals}")
    if not np.isclose(mu_true, 1.075, atol=1e-12):
        raise AssertionError(f"Unexpected average diagonal: {mu_true}")

    x_2, y_2 = generate_tasks(
        l_tasks=15, seed=201, p=p, n=2, noise_var=0.25, batch_size=128, chol_omega=chol_omega
    )
    x_8, y_8 = generate_tasks(
        l_tasks=18, seed=202, p=p, n=8, noise_var=2.0, batch_size=128, chol_omega=chol_omega
    )

    batched_unk = fit_unknown_noise_moments([(2, x_2, y_2), (8, x_8, y_8)], p=p)
    batched_kn = fit_known_hetero_noise_moments(
        [(2, x_2, y_2, 0.25), (8, x_8, y_8, 2.0)], p=p
    )

    eye_p = np.eye(p, dtype=np.float64)
    exp_s_tf = np.zeros((p, p), dtype=np.float64)
    exp_v = 0.0
    exp_kn = np.zeros((p, p), dtype=np.float64)
    q_tot = 0
    for n_g, x_g, y_g, nv_g in [(2, x_2, y_2, 0.25), (8, x_8, y_8, 2.0)]:
        q_g = n_g * (n_g + 1)
        for x_t, y_t in zip(x_g, y_g):
            s_t = x_t.T @ y_t
            s_mat = np.outer(s_t, s_t)
            exp_s_tf += s_mat - (np.trace(s_mat) / p) * eye_p
            exp_v += float(np.dot(s_t, s_t) - p * np.dot(y_t, y_t))
            t_t = s_mat - nv_g * (x_t.T @ x_t)
            exp_kn += q_g * invert_population_moment(t_t, p=p, n=n_g)
            q_tot += q_g
    exp_unk = (p / q_tot) * exp_s_tf + (exp_v / q_tot) * eye_p
    exp_kn /= q_tot

    diff_unk = float(np.max(np.abs(batched_unk - exp_unk)))
    diff_kn = float(np.max(np.abs(batched_kn - exp_kn)))
    if not (np.allclose(batched_unk, exp_unk, rtol=1e-13, atol=1e-13)
            and np.allclose(batched_kn, exp_kn, rtol=1e-13, atol=1e-13)):
        raise AssertionError(f"Batch vs explicit mismatch: unk={diff_unk:.3e}, kn={diff_kn:.3e}")

    tot, tf, ide, _ = decompose_frobenius_error(batched_unk, omega_true)
    decomp_diff = abs(tot - (tf + ide))
    if decomp_diff > 1e-12:
        raise AssertionError(f"Orthogonal decomposition mismatch: {decomp_diff:.3e}")

    print(
        f"Shifted Omega validated: eigs=[{eigvals[0]:.2f}, {eigvals[-1]:.2f}], "
        f"true avg diag mu={mu_true:.6f}."
    )
    print(
        f"Batch vs explicit per-task check passed (unk max diff={diff_unk:.3e}, "
        f"known max diff={diff_kn:.3e})."
    )
    print(f"Orthogonal risk decomposition check passed (|tot - (tf + id)|={decomp_diff:.3e}).")


def main() -> None:
    p = 12
    m_clip, m_max = 0.5, 1.5
    nv_2, nv_8 = 0.25, 2.0
    batch_size = 128
    seeds = list(range(20))
    l_values = [880, 3520]

    omega_true = build_shifted_omega(p=p, seed=2026)
    chol_omega = np.linalg.cholesky(omega_true)
    mu_true = float(np.trace(omega_true) / p)

    validate_unknown_noise_check(omega_true, chol_omega, p=p)
    print(flush=True)

    hdr = (
        f"{'L':>4} | {'Estimator':<15} | {'Raw Tot (SE)':>17} | "
        f"{'Trace-0 (SE)':>17} | {'Identity (SE)':>17} | "
        f"{'Mean mu_hat (SE)':>17} | {'Clipped (SE)':>17}"
    )
    print(f"MIXED SCHEDULE (5/11 n=2 sigma^2=0.25, 6/11 n=8 sigma^2=2.0; true mu={mu_true:.4f}, clip=[0.5, 1.5])")
    print(hdr)
    print("-" * len(hdr))

    t0 = time.perf_counter()
    for l_tasks in l_values:
        l_2 = 5 * (l_tasks // 11)
        l_8 = 6 * (l_tasks // 11)

        unk_rows = []
        kn_rows = []

        for seed in seeds:
            ss_2 = np.random.SeedSequence([600001, l_tasks, seed, 2])
            ss_8 = np.random.SeedSequence([600001, l_tasks, seed, 8])
            x_2, y_2 = generate_tasks(
                l_tasks=l_2,
                seed=ss_2,
                p=p,
                n=2,
                noise_var=nv_2,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )
            x_8, y_8 = generate_tasks(
                l_tasks=l_8,
                seed=ss_8,
                p=p,
                n=8,
                noise_var=nv_8,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )

            omega_unk = fit_unknown_noise_moments(
                [(2, x_2, y_2), (8, x_8, y_8)], p=p, batch_size=batch_size
            )
            omega_kn = fit_known_hetero_noise_moments(
                [(2, x_2, y_2, nv_2), (8, x_8, y_8, nv_8)], p=p, batch_size=batch_size
            )

            for est_mat, store in [(omega_unk, unk_rows), (omega_kn, kn_rows)]:
                tot, tf, ide, mu_hat = decompose_frobenius_error(est_mat, omega_true)
                clipped_mat = clip_eigenvalues(est_mat, low=m_clip, high=m_max)
                clip_tot = float(np.sum((clipped_mat - omega_true) ** 2))
                store.append((tot, tf, ide, mu_hat, clip_tot))

        for name, data in [("Unknown-Noise", unk_rows), ("Known-Noise qWt", kn_rows)]:
            arr = np.array(data, dtype=np.float64)
            tot_m, tot_se = mean_and_se(arr[:, 0])
            tf_m, tf_se = mean_and_se(arr[:, 1])
            id_m, id_se = mean_and_se(arr[:, 2])
            mu_m, mu_se = mean_and_se(arr[:, 3])
            cl_m, cl_se = mean_and_se(arr[:, 4])
            print(
                f"{l_tasks:>4} | {name:<15} | "
                f"{tot_m:>7.4f} ({tot_se:>7.4f}) | "
                f"{tf_m:>7.4f} ({tf_se:>7.4f}) | "
                f"{id_m:>7.4f} ({id_se:>7.4f}) | "
                f"{mu_m:>7.4f} ({mu_se:>7.4f}) | "
                f"{cl_m:>7.4f} ({cl_se:>7.4f})"
            )

        unk_arr = np.array(unk_rows, dtype=np.float64)
        kn_arr = np.array(kn_rows, dtype=np.float64)
        raw_diff_m, raw_diff_se = mean_and_se(unk_arr[:, 0] - kn_arr[:, 0])
        clip_diff_m, clip_diff_se = mean_and_se(unk_arr[:, 4] - kn_arr[:, 4])
        print(
            f"     | Paired (Unk-Kn) | raw={raw_diff_m:+.4f} ({raw_diff_se:.4f}), "
            f"clipped={clip_diff_m:+.4f} ({clip_diff_se:.4f})"
        )
        print("-" * len(hdr))

    print(f"Elapsed time: {time.perf_counter() - t0:.3f} s", flush=True)


if __name__ == "__main__":
    main()
