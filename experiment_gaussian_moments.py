"""Closed-form Gaussian method-of-moments hyper-covariance experiment."""

from __future__ import annotations

import csv
import time
from pathlib import Path
import numpy as np

from experiment_correlated_covariance import mean_and_se
from experiment_scaling import verify_omega_family
from replicate_table3 import generate_tasks


SCALING_CSV_PATH = Path(__file__).resolve().parent / "experiment_scaling_results.csv"
JOINED_CSV_PATH = Path(__file__).resolve().parent / "experiment_gaussian_moments_results.csv"


def invert_population_moment(t_mat: np.ndarray, p: int, n: int) -> np.ndarray:
    """Invert E[T] = (n*(n+1)*Omega + n*trace(Omega)*I_p) / p to recover Omega."""
    return (p / (n * (n + 1))) * (
        t_mat - (np.trace(t_mat) / (p + n + 1)) * np.eye(p, dtype=np.float64)
    )


def accumulate_moment_batch(
    x_batch: np.ndarray, y_batch: np.ndarray, noise_var: float = 1.0
) -> np.ndarray:
    """Accumulate sum(outer(X.T@y, X.T@y) - noise_var * X.T@X) over a batch without per-task matrices."""
    p = x_batch.shape[2]
    s_mat = np.einsum("bnp,bn->bp", x_batch, y_batch)
    x_rows = x_batch.reshape(-1, p)
    return (s_mat.T @ s_mat) - noise_var * (x_rows.T @ x_rows)


def fit_gaussian_moments(
    x_all: np.ndarray,
    y_all: np.ndarray,
    p: int,
    n: int,
    noise_var: float = 1.0,
    batch_size: int = 128,
) -> np.ndarray:
    """Fit raw closed-form Gaussian method-of-moments estimator without eigenvalue clipping."""
    l_tasks = x_all.shape[0]
    t_sum = np.zeros((p, p), dtype=np.float64)

    for start in range(0, l_tasks, batch_size):
        end = min(start + batch_size, l_tasks)
        t_sum += accumulate_moment_batch(
            x_all[start:end], y_all[start:end], noise_var=noise_var
        )

    t_bar = t_sum / l_tasks
    return invert_population_moment(t_bar, p=p, n=n)


def validate_moment_estimator(noise_var: float = 1.0) -> None:
    """Verify population moment inversion and batched accumulator equivalence."""
    p, n = 12, 6
    rng = np.random.default_rng(13579)
    a_rand = rng.standard_normal((p, p))
    omega_probe = 0.5 * (a_rand + a_rand.T) + 2.5 * np.eye(p)

    # 1. Population moment inversion check
    t_pop = (
        n * (n + 1) * omega_probe + n * np.trace(omega_probe) * np.eye(p)
    ) / p
    omega_recovered = invert_population_moment(t_pop, p=p, n=n)
    inv_diff = float(np.max(np.abs(omega_recovered - omega_probe)))
    if not np.allclose(omega_recovered, omega_probe, rtol=1e-13, atol=1e-13):
        raise AssertionError(f"Population moment inversion failed: max_diff={inv_diff:.3e}")
    print(
        f"Population moment inversion check passed (trace={np.trace(omega_probe):.4f}, "
        f"max abs diff = {inv_diff:.3e}).",
        flush=True,
    )

    # 2. Batched accumulator vs explicit per-task T sum
    x_small, y_small = generate_tasks(
        l_tasks=25, seed=42, p=p, n=n, noise_var=noise_var, batch_size=128
    )
    t_batched = accumulate_moment_batch(x_small, y_small, noise_var=noise_var)

    t_explicit = np.zeros((p, p), dtype=np.float64)
    for x_task, y_task in zip(x_small, y_small):
        s_task = x_task.T @ y_task
        t_explicit += np.outer(s_task, s_task) - noise_var * (x_task.T @ x_task)

    acc_diff = float(np.max(np.abs(t_batched - t_explicit)))
    if not np.allclose(t_batched, t_explicit, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"Batched accumulator mismatch: max_diff={acc_diff:.3e}")
    print(
        f"Batched accumulator vs explicit per-task sum check passed (max abs diff = {acc_diff:.3e}).",
        flush=True,
    )


def load_scaling_csv(
    csv_path: Path,
) -> dict[tuple[int, int, int, int], tuple[float, float]]:
    """Load experiment_scaling_results.csv keyed by (p, n, L, seed) and enforce uniqueness."""
    records: dict[tuple[int, int, int, int], tuple[float, float]] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=2):
            key = (int(row["p"]), int(row["n"]), int(row["L"]), int(row["seed"]))
            if key in records:
                raise AssertionError(
                    f"Duplicate key {key} in {csv_path} at line {row_num}"
                )
            records[key] = (
                float(row["plain_error"]),
                float(row["reweighted_error"]),
            )
    return records


def summarize_sweep(
    title: str,
    configs: list[tuple[int, int, int]],
    x_label: str,
    x_values: list[float],
    ref_slope: float,
    joined_grouped: dict[tuple[int, int, int], list[tuple[int, float, float, float]]],
) -> None:
    """Print comparative table and log-log slopes across Plain LS, Reweighted LS, and Gaussian Moments."""
    print(f"=== {title} ===", flush=True)
    hdr = (
        f"{'p':>2} | {'n':>2} | {'L':>5} | {'GM Mean (SE)':>19} | "
        f"{'GM Norm':>9} | {'Plain Mean':>10} | {'RW Mean':>10} | "
        f"{'GM/Plain':>8} | {'GM/RW':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    gm_means = []
    plain_means = []
    rw_means = []
    gm_norms = []

    for p, n, l_tasks in configs:
        rows = sorted(joined_grouped[(p, n, l_tasks)], key=lambda t: t[0])
        plain_errs = np.array([r[1] for r in rows], dtype=np.float64)
        rw_errs = np.array([r[2] for r in rows], dtype=np.float64)
        gm_errs = np.array([r[3] for r in rows], dtype=np.float64)

        gm_m, gm_se = mean_and_se(gm_errs)
        p_m = float(np.mean(plain_errs))
        rw_m = float(np.mean(rw_errs))
        gm_norm = float(l_tasks * n * (n + 1) * gm_m / (p**4))

        gm_means.append(gm_m)
        plain_means.append(p_m)
        rw_means.append(rw_m)
        gm_norms.append(gm_norm)

        print(
            f"{p:>2} | {n:>2} | {l_tasks:>5} | "
            f"{gm_m:>8.6f} ({gm_se:>8.6f}) | "
            f"{gm_norm:>9.5f} | {p_m:>10.6f} | {rw_m:>10.6f} | "
            f"{gm_m / p_m:>7.2f}x | {gm_m / rw_m:>6.2f}x"
        )

    log_x = np.log(np.array(x_values, dtype=np.float64))
    slope_gm = float(np.polyfit(log_x, np.log(np.array(gm_means)), 1)[0])
    slope_plain = float(np.polyfit(log_x, np.log(np.array(plain_means)), 1)[0])
    slope_rw = float(np.polyfit(log_x, np.log(np.array(rw_means)), 1)[0])

    print(
        f"Log-log slope vs {x_label} (ref {ref_slope:+.1f}): "
        f"GM = {slope_gm:+.4f}, Plain = {slope_plain:+.4f}, Reweighted = {slope_rw:+.4f}"
    )
    print(
        f"GM normalized error range: [{min(gm_norms):.4f}, {max(gm_norms):.4f}] "
        f"(ratio {max(gm_norms) / min(gm_norms):.3f}x)"
    )
    print(flush=True)


def main() -> None:
    t_e2e_start = time.perf_counter()

    noise_var = 1.0
    batch_size = 128
    seeds = list(range(20))

    vary_l_configs = [(12, 6, 2500), (12, 6, 5000), (12, 6, 10000), (12, 6, 20000)]
    vary_n_configs = [
        (12, 2, 20000),
        (12, 3, 20000),
        (12, 4, 20000),
        (12, 6, 20000),
        (12, 8, 20000),
        (12, 12, 20000),
    ]
    vary_p_configs = [(8, 6, 20000), (12, 6, 20000), (16, 6, 20000), (24, 6, 20000)]

    distinct_configs: list[tuple[int, int, int]] = []
    for cfg in vary_l_configs + vary_n_configs + vary_p_configs:
        if cfg not in distinct_configs:
            distinct_configs.append(cfg)

    validate_moment_estimator(noise_var=noise_var)
    omegas = verify_omega_family(sorted({c[0] for c in distinct_configs}), seed=2026)
    scaling_records = load_scaling_csv(SCALING_CSV_PATH)
    print(
        f"Loaded {len(scaling_records)} unique trial rows from {SCALING_CSV_PATH}.",
        flush=True,
    )

    gm_records: dict[tuple[int, int, int, int], float] = {}
    total_sim_time = 0.0
    total_est_time = 0.0

    for p, n, l_tasks in distinct_configs:
        omega_true, chol_omega = omegas[p]
        for seed in seeds:
            key = (p, n, l_tasks, seed)
            if key in gm_records:
                raise AssertionError(f"Duplicate GM trial key {key}")

            t0 = time.perf_counter()
            x_all, y_all = generate_tasks(
                l_tasks=l_tasks,
                seed=seed,
                p=p,
                n=n,
                noise_var=noise_var,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )
            t1 = time.perf_counter()
            omega_hat = fit_gaussian_moments(
                x_all=x_all,
                y_all=y_all,
                p=p,
                n=n,
                noise_var=noise_var,
                batch_size=batch_size,
            )
            t2 = time.perf_counter()

            total_sim_time += t1 - t0
            total_est_time += t2 - t1
            gm_records[key] = float(np.sum((omega_hat - omega_true) ** 2))

    # Strict inner-join verification: exact 1-to-1 key alignment, no missing or extra keys
    scaling_keys = set(scaling_records.keys())
    gm_keys = set(gm_records.keys())
    if scaling_keys != gm_keys:
        missing_in_gm = sorted(scaling_keys - gm_keys)
        missing_in_scaling = sorted(gm_keys - scaling_keys)
        raise AssertionError(
            f"Key mismatch! missing_in_gm={missing_in_gm[:5]}, "
            f"missing_in_scaling={missing_in_scaling[:5]}"
        )
    print(
        f"Join check passed: exact 1-to-1 match on {len(gm_keys)} (p, n, L, seed) keys "
        "(0 missing, 0 extra, 0 duplicates).",
        flush=True,
    )

    joined_rows: list[tuple[int, int, int, int, float, float, float]] = []
    joined_grouped: dict[tuple[int, int, int], list[tuple[int, float, float, float]]] = {}
    for p, n, l_tasks in distinct_configs:
        for seed in seeds:
            key = (p, n, l_tasks, seed)
            plain_err, rw_err = scaling_records[key]
            gm_err = gm_records[key]
            joined_rows.append((p, n, l_tasks, seed, plain_err, rw_err, gm_err))
            joined_grouped.setdefault((p, n, l_tasks), []).append(
                (seed, plain_err, rw_err, gm_err)
            )

    with JOINED_CSV_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["p", "n", "L", "seed", "plain_error", "reweighted_error", "gaussian_moments_error"]
        )
        writer.writerows(joined_rows)

    total_e2e_time = time.perf_counter() - t_e2e_start
    print(f"Saved {len(joined_rows)} joined rows to {JOINED_CSV_PATH}", flush=True)
    print(
        f"Timing breakdown across {len(joined_rows)} trials: "
        f"simulation = {total_sim_time:.3f} s, "
        f"GM estimation = {total_est_time:.3f} s, "
        f"end-to-end = {total_e2e_time:.3f} s.\n",
        flush=True,
    )

    summarize_sweep(
        title="SWEEP 1: VARY L (p=12, n=6)",
        configs=vary_l_configs,
        x_label="L",
        x_values=[float(c[2]) for c in vary_l_configs],
        ref_slope=-1.0,
        joined_grouped=joined_grouped,
    )
    summarize_sweep(
        title="SWEEP 2: VARY n (p=12, L=20000)",
        configs=vary_n_configs,
        x_label="n*(n+1)",
        x_values=[float(c[1] * (c[1] + 1)) for c in vary_n_configs],
        ref_slope=-1.0,
        joined_grouped=joined_grouped,
    )
    summarize_sweep(
        title="SWEEP 3: VARY p (n=6, L=20000)",
        configs=vary_p_configs,
        x_label="p",
        x_values=[float(c[0]) for c in vary_p_configs],
        ref_slope=4.0,
        joined_grouped=joined_grouped,
    )


if __name__ == "__main__":
    main()
