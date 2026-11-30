"""Main covariance-estimation scaling experiment across L, n, and p."""

from __future__ import annotations

import csv
import time
from pathlib import Path
import numpy as np

from experiment_correlated_covariance import (
    build_correlated_omega,
    mean_and_se,
    run_paired_trial,
)


CSV_PATH = Path(__file__).resolve().parent / "experiment_scaling_results.csv"


def verify_omega_family(p_values: list[int], seed: int = 2026) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build and verify dense correlated Omega and its Cholesky factor for each dimension p."""
    omegas: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for p in p_values:
        omega = build_correlated_omega(p=p, seed=seed)
        eigvals = np.linalg.eigvalsh(omega)
        if not np.allclose(omega, omega.T, rtol=1e-14, atol=1e-14):
            raise AssertionError(f"Omega at p={p} is not symmetric")
        if not (np.isclose(eigvals[0], 0.55, atol=1e-10) and np.isclose(eigvals[-1], 1.45, atol=1e-10)):
            raise AssertionError(
                f"Omega at p={p} has unexpected eigenvalues: [{eigvals[0]:.6f}, {eigvals[-1]:.6f}]"
            )
        chol = np.linalg.cholesky(omega)
        omegas[p] = (omega, chol)

    # Verify p=12 matches the exact correlated Omega construction from experiment_correlated_covariance.py
    omega_12_ref = build_correlated_omega(p=12, seed=2026)
    max_diff_12 = float(np.max(np.abs(omegas[12][0] - omega_12_ref)))
    if not np.allclose(omegas[12][0], omega_12_ref, rtol=0.0, atol=0.0):
        raise AssertionError(f"p=12 Omega mismatch: max_diff={max_diff_12:.3e}")
    print(
        f"Verified correlated Omega for p={p_values} (all symmetric, extreme eigs [0.55, 1.45]; "
        f"p=12 exact match diff={max_diff_12:.3e}).",
        flush=True,
    )
    return omegas


def load_csv_results(
    csv_path: Path,
) -> dict[tuple[int, int, int], list[tuple[int, float, float]]]:
    """Read per-seed results from CSV grouped by (p, n, L)."""
    grouped: dict[tuple[int, int, int], list[tuple[int, float, float]]] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (int(row["p"]), int(row["n"]), int(row["L"]))
            grouped.setdefault(key, []).append(
                (
                    int(row["seed"]),
                    float(row["plain_error"]),
                    float(row["reweighted_error"]),
                )
            )
    return grouped


def summarize_sweep(
    title: str,
    configs: list[tuple[int, int, int]],
    x_label: str,
    x_values: list[float],
    ref_slope: float,
    grouped: dict[tuple[int, int, int], list[tuple[int, float, float]]],
) -> None:
    """Print configuration table, normalized-error range, and log-log slopes for a sweep."""
    print(f"=== {title} ===", flush=True)
    hdr = (
        f"{'p':>2} | {'n':>2} | {'L':>5} | {'Plain Mean (SE)':>19} | "
        f"{'RW Mean (SE)':>19} | {'Plain Norm':>10} | {'RW Norm':>9} | "
        f"{'Paired Diff (SE)':>19} | {'Improv %':>8}"
    )
    print(hdr)
    print("-" * len(hdr))

    plain_means = []
    rw_means = []
    plain_norms = []
    rw_norms = []

    for p, n, l_tasks in configs:
        rows = sorted(grouped[(p, n, l_tasks)], key=lambda t: t[0])
        plain_errs = np.array([r[1] for r in rows], dtype=np.float64)
        rw_errs = np.array([r[2] for r in rows], dtype=np.float64)
        diffs = plain_errs - rw_errs

        p_m, p_se = mean_and_se(plain_errs)
        rw_m, rw_se = mean_and_se(rw_errs)
        d_m, d_se = mean_and_se(diffs)

        scale = l_tasks * n * (n + 1) / (p**4)
        p_norm = scale * p_m
        rw_norm = scale * rw_m
        pct_imp = 100.0 * d_m / p_m

        plain_means.append(p_m)
        rw_means.append(rw_m)
        plain_norms.append(p_norm)
        rw_norms.append(rw_norm)

        print(
            f"{p:>2} | {n:>2} | {l_tasks:>5} | "
            f"{p_m:>8.6f} ({p_se:>8.6f}) | "
            f"{rw_m:>8.6f} ({rw_se:>8.6f}) | "
            f"{p_norm:>10.6f} | {rw_norm:>9.6f} | "
            f"{d_m:>8.6f} ({d_se:>8.6f}) | {pct_imp:>7.2f}%"
        )

    log_x = np.log(np.array(x_values, dtype=np.float64))
    slope_plain = float(np.polyfit(log_x, np.log(np.array(plain_means)), 1)[0])
    slope_rw = float(np.polyfit(log_x, np.log(np.array(rw_means)), 1)[0])

    print(
        f"Log-log slope vs {x_label} (ref {ref_slope:+.1f}): "
        f"Plain = {slope_plain:+.4f}, Reweighted = {slope_rw:+.4f}"
    )
    print(
        f"Normalized error range: "
        f"Plain = [{min(plain_norms):.4f}, {max(plain_norms):.4f}] "
        f"(ratio {max(plain_norms)/min(plain_norms):.3f}x), "
        f"Reweighted = [{min(rw_norms):.4f}, {max(rw_norms):.4f}] "
        f"(ratio {max(rw_norms)/min(rw_norms):.3f}x)"
    )
    print(flush=True)


def main() -> None:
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

    # Distinct configurations (12 total), ordered with smaller runs first and p=24 last.
    distinct_configs: list[tuple[int, int, int]] = []
    for cfg in vary_l_configs + vary_n_configs + vary_p_configs:
        if cfg not in distinct_configs:
            distinct_configs.append(cfg)

    p_values = sorted({cfg[0] for cfg in distinct_configs})
    omegas = verify_omega_family(p_values, seed=2026)

    # Pre-sweep timing of one trial at p=24, n=6, L=20000 (seed=0), then reuse it.
    omega_24, chol_24 = omegas[24]
    t_p24_start = time.perf_counter()
    p24_seed0_result = run_paired_trial(
        l_tasks=20000,
        seed=0,
        omega_true=omega_24,
        chol_omega=chol_24,
        p=24,
        n=6,
        noise_var=noise_var,
        batch_size=batch_size,
    )
    p24_seed0_elapsed = time.perf_counter() - t_p24_start
    print(
        f"Pre-sweep single-trial timing at (p=24, n=6, L=20000, seed=0): "
        f"{p24_seed0_elapsed:.2f} s "
        f"(plain_err={p24_seed0_result[0]:.6f}, rw_err={p24_seed0_result[2]:.6f}; "
        f"est. 20 trials ~ {20 * p24_seed0_elapsed:.1f} s).",
        flush=True,
    )
    print(flush=True)

    all_csv_rows: list[tuple[int, int, int, int, float, float]] = []
    t_sweep_start = time.perf_counter()

    for idx, (p, n, l_tasks) in enumerate(distinct_configs, start=1):
        omega_true, chol_omega = omegas[p]
        t_cfg_start = time.perf_counter()
        cfg_plain = []
        cfg_rw = []

        for seed in seeds:
            if (p, n, l_tasks, seed) == (24, 6, 20000, 0):
                plain_tot, _, rw_tot, _ = p24_seed0_result
            else:
                plain_tot, _, rw_tot, _ = run_paired_trial(
                    l_tasks=l_tasks,
                    seed=seed,
                    omega_true=omega_true,
                    chol_omega=chol_omega,
                    p=p,
                    n=n,
                    noise_var=noise_var,
                    batch_size=batch_size,
                )
            cfg_plain.append(plain_tot)
            cfg_rw.append(rw_tot)
            all_csv_rows.append((p, n, l_tasks, seed, plain_tot, rw_tot))

        cfg_elapsed = time.perf_counter() - t_cfg_start
        p_mean = float(np.mean(cfg_plain))
        rw_mean = float(np.mean(cfg_rw))
        print(
            f"[{idx:>2}/{len(distinct_configs)}] Finished (p={p:>2}, n={n:>2}, L={l_tasks:>5}) "
            f"in {cfg_elapsed:>6.2f} s | plain_mean={p_mean:.6f}, rw_mean={rw_mean:.6f}",
            flush=True,
        )

    total_sweep_elapsed = time.perf_counter() - t_sweep_start
    total_with_presweep = total_sweep_elapsed + p24_seed0_elapsed

    with CSV_PATH.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p", "n", "L", "seed", "plain_error", "reweighted_error"])
        writer.writerows(all_csv_rows)

    print(f"\nSaved {len(all_csv_rows)} trial rows to {CSV_PATH}", flush=True)
    print(
        f"Total runtime: {total_with_presweep:.2f} s "
        f"(pre-sweep p=24 trial {p24_seed0_elapsed:.2f} s + remaining sweep {total_sweep_elapsed:.2f} s)\n",
        flush=True,
    )

    grouped = load_csv_results(CSV_PATH)

    summarize_sweep(
        title="SWEEP 1: VARY L (p=12, n=6)",
        configs=vary_l_configs,
        x_label="L",
        x_values=[float(c[2]) for c in vary_l_configs],
        ref_slope=-1.0,
        grouped=grouped,
    )
    summarize_sweep(
        title="SWEEP 2: VARY n (p=12, L=20000)",
        configs=vary_n_configs,
        x_label="n*(n+1)",
        x_values=[float(c[1] * (c[1] + 1)) for c in vary_n_configs],
        ref_slope=-1.0,
        grouped=grouped,
    )
    summarize_sweep(
        title="SWEEP 3: VARY p (n=6, L=20000)",
        configs=vary_p_configs,
        x_label="p",
        x_values=[float(c[0]) for c in vary_p_configs],
        ref_slope=4.0,
        grouped=grouped,
    )


if __name__ == "__main__":
    main()
