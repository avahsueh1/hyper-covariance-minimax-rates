"""Correlated hyper-covariance experiment: plain LS vs. reweighted LS vs. identity baseline."""

from __future__ import annotations

import time
import numpy as np

from replicate_table3 import fit_plain_ls, generate_tasks
from replicate_table3_reweighted import clip_eigenvalues, fit_reweighted_ls


def build_correlated_omega(p: int = 12, seed: int = 2026) -> np.ndarray:
    """Construct fixed dense correlated Omega with half eigenvalues 0.55 and half 1.45."""
    rng = np.random.default_rng(seed)
    g_mat = rng.standard_normal((p, p))
    q_mat, _ = np.linalg.qr(g_mat)
    half = p // 2
    eigenvalues = np.array([0.55] * half + [1.45] * (p - half), dtype=np.float64)
    omega = (q_mat * eigenvalues) @ q_mat.T
    return 0.5 * (omega + omega.T)


def score_estimate(
    omega_hat: np.ndarray, omega_true: np.ndarray
) -> tuple[float, float, float]:
    """Return (total_sq_err, diag_sq_err, offdiag_sq_err) for omega_hat vs omega_true."""
    diff_sq = (omega_hat - omega_true) ** 2
    total_err = float(np.sum(diff_sq))
    diag_err = float(np.sum(np.diag(diff_sq)))
    offdiag_err = float(total_err - diag_err)
    return total_err, diag_err, offdiag_err


def validate_setup(omega_true: np.ndarray, p: int = 12) -> tuple[float, float]:
    """Validate Omega properties, identity baseline score, and score decomposition."""
    sym_diff = float(np.max(np.abs(omega_true - omega_true.T)))
    if not np.allclose(omega_true, omega_true.T, rtol=1e-14, atol=1e-14):
        raise AssertionError(f"Omega is not symmetric: max_diff={sym_diff:.3e}")

    eigvals = np.linalg.eigvalsh(omega_true)
    min_eig, max_eig = float(eigvals[0]), float(eigvals[-1])
    if not (np.isclose(min_eig, 0.55, atol=1e-10) and np.isclose(max_eig, 1.45, atol=1e-10)):
        raise AssertionError(
            f"Unexpected extreme eigenvalues: min={min_eig:.6f}, max={max_eig:.6f}"
        )

    offdiag_mask = ~np.eye(p, dtype=bool)
    offdiag_vals = omega_true[offdiag_mask]
    offdiag_frob = float(np.linalg.norm(offdiag_vals))
    max_abs_offdiag = float(np.max(np.abs(offdiag_vals)))
    frac_nonzero = float(np.mean(np.abs(offdiag_vals) > 1e-6))

    eye_p = np.eye(p)
    id_total, id_diag, id_offdiag = score_estimate(eye_p, omega_true)
    if not np.isclose(id_total, 2.43, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"Expected identity total error 2.43, got {id_total:.12f}")
    if not np.isclose(id_diag + id_offdiag, id_total, rtol=1e-14, atol=1e-14):
        raise AssertionError("Identity baseline diagonal + off-diagonal != total")

    rng_check = np.random.default_rng(777)
    probe = rng_check.standard_normal((p, p))
    probe = 0.5 * (probe + probe.T)
    p_total, p_diag, p_offdiag = score_estimate(probe, omega_true)
    if not np.isclose(p_diag + p_offdiag, p_total, rtol=1e-14, atol=1e-14):
        raise AssertionError("Probe scoring diagonal + off-diagonal != total")

    print(f"Omega symmetry check passed (max |Omega - Omega.T| = {sym_diff:.3e}).")
    print(f"Omega extreme eigenvalues: min = {min_eig:.6f}, max = {max_eig:.6f}.")
    print(
        f"Omega off-diagonal magnitude: Frobenius norm = {offdiag_frob:.6f}, "
        f"max |entry| = {max_abs_offdiag:.6f}, fraction > 1e-6 = {frac_nonzero:.3f}."
    )
    print(
        f"Identity baseline check passed: total = {id_total:.6f} "
        f"(diag = {id_diag:.6f}, off-diag = {id_offdiag:.6f}, "
        f"sum = {id_diag + id_offdiag:.6f})."
    )
    print(
        f"Score decomposition check passed on probe matrix: "
        f"diag + off-diag = {p_diag + p_offdiag:.6f}, total = {p_total:.6f}."
    )
    return id_total, id_offdiag


def run_paired_trial(
    l_tasks: int,
    seed: int,
    omega_true: np.ndarray,
    chol_omega: np.ndarray,
    p: int = 12,
    n: int = 6,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> tuple[float, float, float, float]:
    """Run plain and reweighted LS on the same correlated data; return (p_tot, p_off, rw_tot, rw_off)."""
    x_all, y_all = generate_tasks(
        l_tasks=l_tasks,
        seed=seed,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
        chol_omega=chol_omega,
    )

    omega_ls = fit_plain_ls(
        x_all=x_all,
        y_all=y_all,
        p=p,
        n=n,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    plain_tot, _, plain_off = score_estimate(omega_ls, omega_true)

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
    rw_tot, _, rw_off = score_estimate(omega_rw, omega_true)

    return plain_tot, plain_off, rw_tot, rw_off


def mean_and_se(values: np.ndarray) -> tuple[float, float]:
    """Return sample mean and standard error across trials."""
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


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

    omega_true = build_correlated_omega(p=p, seed=2026)
    chol_omega = np.linalg.cholesky(omega_true)
    id_total, id_offdiag = validate_setup(omega_true, p=p)
    print()

    rows: list[dict[str, float | int]] = []
    t_total_start = time.perf_counter()

    for n, l_tasks in configs:
        t0 = time.perf_counter()
        metrics = np.array(
            [
                run_paired_trial(
                    l_tasks=l_tasks,
                    seed=seed,
                    omega_true=omega_true,
                    chol_omega=chol_omega,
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

        p_tot, p_off, rw_tot, rw_off = (
            metrics[:, 0],
            metrics[:, 1],
            metrics[:, 2],
            metrics[:, 3],
        )
        diff_tot = p_tot - rw_tot
        diff_off = p_off - rw_off

        p_tot_m, p_tot_se = mean_and_se(p_tot)
        p_off_m, p_off_se = mean_and_se(p_off)
        rw_tot_m, rw_tot_se = mean_and_se(rw_tot)
        rw_off_m, rw_off_se = mean_and_se(rw_off)
        d_tot_m, d_tot_se = mean_and_se(diff_tot)
        d_off_m, d_off_se = mean_and_se(diff_off)

        scale = l_tasks * n * (n + 1) / (p**4)
        rows.append(
            {
                "n": n,
                "L": l_tasks,
                "trials": len(seeds),
                "p_tot_m": p_tot_m,
                "p_tot_se": p_tot_se,
                "rw_tot_m": rw_tot_m,
                "rw_tot_se": rw_tot_se,
                "p_norm": scale * p_tot_m,
                "rw_norm": scale * rw_tot_m,
                "d_tot_m": d_tot_m,
                "d_tot_se": d_tot_se,
                "p_off_m": p_off_m,
                "p_off_se": p_off_se,
                "rw_off_m": rw_off_m,
                "rw_off_se": rw_off_se,
                "d_off_m": d_off_m,
                "d_off_se": d_off_se,
                "elapsed": elapsed,
            }
        )

    total_elapsed = time.perf_counter() - t_total_start

    print(
        f"Identity baseline (Omega_hat = I_{p}): "
        f"Total Error = {id_total:.6f}, Off-Diag Error = {id_offdiag:.6f}"
    )
    print()

    hdr1 = (
        f"{'n':>2} | {'L':>5} | {'Plain Tot (SE)':>19} | {'RW Tot (SE)':>19} | "
        f"{'Plain Norm':>10} | {'RW Norm':>9} | {'Paired Diff Tot (SE)':>20} | {'Time(s)':>7}"
    )
    print("TOTAL SQUARED FROBENIUS ERROR")
    print(hdr1)
    print("-" * len(hdr1))
    for r in rows:
        print(
            f"{r['n']:>2} | {r['L']:>5} | "
            f"{r['p_tot_m']:>8.6f} ({r['p_tot_se']:>8.6f}) | "
            f"{r['rw_tot_m']:>8.6f} ({r['rw_tot_se']:>8.6f}) | "
            f"{r['p_norm']:>10.6f} | {r['rw_norm']:>9.6f} | "
            f"{r['d_tot_m']:>9.6f} ({r['d_tot_se']:>8.6f}) | "
            f"{r['elapsed']:>7.2f}"
        )

    print()
    hdr2 = (
        f"{'n':>2} | {'L':>5} | {'Plain Off-Diag (SE)':>19} | {'RW Off-Diag (SE)':>19} | "
        f"{'Paired Diff Off (SE)':>20} | {'ID Off-Diag':>11}"
    )
    print("OFF-DIAGONAL SQUARED ERROR")
    print(hdr2)
    print("-" * len(hdr2))
    for r in rows:
        print(
            f"{r['n']:>2} | {r['L']:>5} | "
            f"{r['p_off_m']:>8.6f} ({r['p_off_se']:>8.6f}) | "
            f"{r['rw_off_m']:>8.6f} ({r['rw_off_se']:>8.6f}) | "
            f"{r['d_off_m']:>9.6f} ({r['d_off_se']:>8.6f}) | "
            f"{id_offdiag:>11.6f}"
        )

    print()
    print(f"Total sweep elapsed time: {total_elapsed:.2f} s")


if __name__ == "__main__":
    main()
