"""Held-out generalized ridge prediction experiment with correlated hyper-covariance."""

from __future__ import annotations

import time
import numpy as np

from experiment_correlated_covariance import build_correlated_omega, mean_and_se
from replicate_table3 import fit_plain_ls, generate_tasks
from replicate_table3_reweighted import clip_eigenvalues, fit_reweighted_ls


def clip_with_flag(
    mat: np.ndarray, low: float = 0.25, high: float = 4.0
) -> tuple[np.ndarray, bool]:
    """Symmetrize mat, clip eigenvalues to [low, high], and report whether clipping occurred."""
    sym_mat = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym_mat)
    needed_clip = bool(np.any(eigvals < low) or np.any(eigvals > high))
    clipped = np.clip(eigvals, low, high)
    out = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (out + out.T), needed_clip


def compute_ridge_gain(
    a_mat: np.ndarray,
    x_test: np.ndarray,
    p: int,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Compute batched K_A = A @ X.T @ inv(X @ A @ X.T + p * noise_var * I) via linear solves."""
    n_test = x_test.shape[1]
    eye_nt = np.eye(n_test)
    xa = x_test @ a_mat
    sys_mat = xa @ np.swapaxes(x_test, -1, -2) + (p * noise_var) * eye_nt
    # Solve sys_mat @ K_A^T = X @ A^T (with A symmetric, X @ A^T = xa)
    kt = np.linalg.solve(sys_mat, xa)
    return np.swapaxes(kt, -1, -2)


def compute_excess_errors(
    a_mat: np.ndarray,
    k_oracle: np.ndarray,
    c_y: np.ndarray,
    x_test: np.ndarray,
    p: int,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Return per-task expected excess squared prediction error trace(D @ C_y @ D.T)."""
    k_a = compute_ridge_gain(a_mat=a_mat, x_test=x_test, p=p, noise_var=noise_var)
    diff = k_a - k_oracle
    return np.einsum("bpn,bpn->b", diff @ c_y, diff)


def make_test_designs(
    n_test: int,
    p: int,
    num_test_tasks: int,
    n_train: int,
    l_train: int,
    seed: int,
) -> np.ndarray:
    """Draw reproducible test designs X_test from an RNG stream independent of training."""
    ss = np.random.SeedSequence([2026001, n_train, l_train, n_test, seed])
    test_rng = np.random.default_rng(ss)
    return test_rng.standard_normal((num_test_tasks, n_test, p))


def validate_prediction_setup(
    omega_true: np.ndarray, p: int = 12, noise_var: float = 1.0
) -> None:
    """Validate oracle zero-excess, identity zero-excess under Omega=I_p, solve vs inv, and stream separation."""
    eye_p = np.eye(p)
    x_probe = make_test_designs(
        n_test=6, p=p, num_test_tasks=32, n_train=6, l_train=2468, seed=0
    )
    eye_nt = np.eye(6)

    # 1. Check linear solve gain against explicit inv on correlated Omega
    k_oracle = compute_ridge_gain(omega_true, x_probe, p=p, noise_var=noise_var)
    sys_explicit = x_probe @ omega_true @ np.swapaxes(x_probe, -1, -2) + (
        p * noise_var
    ) * eye_nt
    k_inv = omega_true @ np.swapaxes(x_probe, -1, -2) @ np.linalg.inv(sys_explicit)
    solve_diff = float(np.max(np.abs(k_oracle - k_inv)))
    if not np.allclose(k_oracle, k_inv, rtol=1e-12, atol=1e-12):
        raise AssertionError(f"K_A solve vs inv mismatch: max_diff={solve_diff:.3e}")

    # 2. Oracle excess under correlated Omega must be zero
    c_y_corr = (
        x_probe @ omega_true @ np.swapaxes(x_probe, -1, -2)
    ) / p + noise_var * eye_nt
    oracle_excess = compute_excess_errors(
        omega_true, k_oracle, c_y_corr, x_probe, p=p, noise_var=noise_var
    )
    max_oracle_excess = float(np.max(np.abs(oracle_excess)))
    if not np.allclose(oracle_excess, 0.0, atol=1e-14):
        raise AssertionError(f"Oracle excess nonzero: {max_oracle_excess:.3e}")

    # 3. Identity excess under true Omega = I_p must be zero
    k_id_oracle = compute_ridge_gain(eye_p, x_probe, p=p, noise_var=noise_var)
    c_y_id = (
        x_probe @ eye_p @ np.swapaxes(x_probe, -1, -2)
    ) / p + noise_var * eye_nt
    id_probe_excess = compute_excess_errors(
        eye_p, k_id_oracle, c_y_id, x_probe, p=p, noise_var=noise_var
    )
    max_id_probe_excess = float(np.max(np.abs(id_probe_excess)))
    if not np.allclose(id_probe_excess, 0.0, atol=1e-14):
        raise AssertionError(
            f"Identity excess under Omega=I_p nonzero: {max_id_probe_excess:.3e}"
        )

    # 4. Nonnegativity of identity excess under correlated Omega
    id_corr_excess = compute_excess_errors(
        eye_p, k_oracle, c_y_corr, x_probe, p=p, noise_var=noise_var
    )
    min_id_corr = float(np.min(id_corr_excess))
    if min_id_corr < -1e-14:
        raise AssertionError(f"Negative excess detected: {min_id_corr:.3e}")

    # 5. Confirm training and test RNG streams are separate and uncorrelated
    x_train_sample, _ = generate_tasks(
        l_tasks=32, seed=0, p=p, n=6, noise_var=noise_var, batch_size=128
    )
    stream_corr = float(np.corrcoef(x_train_sample.ravel(), x_probe.ravel())[0, 1])
    if np.allclose(x_train_sample, x_probe):
        raise AssertionError("Training and test designs unexpectedly match")

    print(f"K_A linear solve vs inv check passed (max abs diff = {solve_diff:.3e}).")
    print(f"Oracle excess check passed (max |excess| = {max_oracle_excess:.3e}).")
    print(
        f"Identity-under-I_p probe excess check passed (max |excess| = {max_id_probe_excess:.3e})."
    )
    print(
        f"Nonnegativity probe check passed (min identity excess = {min_id_corr:.6e})."
    )
    print(
        "Training/test RNG separation confirmed: training uses default_rng(seed), "
        "test uses SeedSequence([2026001, n_train, L_train, n_test, seed]) "
        f"(sample Pearson r = {stream_corr:+.4f})."
    )


def main() -> None:
    p = 12
    noise_var = 1.0
    batch_size = 128
    num_test_tasks = 256
    seeds = list(range(20))
    n_test_values = [2, 6]
    train_configs = [
        (2, 17280),
        (2, 69120),
        (6, 617),
        (6, 2468),
        (6, 9874),
        (12, 664),
        (12, 2658),
    ]

    omega_true = build_correlated_omega(p=p, seed=2026)
    chol_omega = np.linalg.cholesky(omega_true)
    eye_p = np.eye(p)

    validate_prediction_setup(omega_true=omega_true, p=p, noise_var=noise_var)
    print()

    min_excess_observed = float("inf")
    t_total_start = time.perf_counter()

    summary_rows: list[dict[str, float | int]] = []
    clip_rows: list[dict[str, int | float]] = []

    for n_train, l_train in train_configs:
        t_cfg = time.perf_counter()
        plain_clipped_count = 0
        rw_clipped_count = 0

        # Store per-trial mean excess for each n_test and method:
        # methods = (id, plain, rw, diag_rw, oracle)
        per_ntest_trials: dict[int, list[tuple[float, float, float, float, float]]] = {
            nt: [] for nt in n_test_values
        }

        for seed in seeds:
            x_train, y_train = generate_tasks(
                l_tasks=l_train,
                seed=seed,
                p=p,
                n=n_train,
                noise_var=noise_var,
                batch_size=batch_size,
                chol_omega=chol_omega,
            )

            omega_ls = fit_plain_ls(
                x_all=x_train,
                y_all=y_train,
                p=p,
                n=n_train,
                noise_var=noise_var,
                batch_size=batch_size,
            )
            omega_pilot = clip_eigenvalues(omega_ls, low=0.25, high=4.0)
            omega_rw = fit_reweighted_ls(
                x_all=x_train,
                y_all=y_train,
                omega_pilot=omega_pilot,
                p=p,
                n=n_train,
                noise_var=noise_var,
                batch_size=batch_size,
            )

            omega_ls_pred, ls_clipped = clip_with_flag(omega_ls, low=0.25, high=4.0)
            omega_rw_pred, rw_clipped = clip_with_flag(omega_rw, low=0.25, high=4.0)
            omega_diag_rw = np.diag(np.diag(omega_rw_pred))

            if ls_clipped:
                plain_clipped_count += 1
            if rw_clipped:
                rw_clipped_count += 1

            for n_test in n_test_values:
                x_test = make_test_designs(
                    n_test=n_test,
                    p=p,
                    num_test_tasks=num_test_tasks,
                    n_train=n_train,
                    l_train=l_train,
                    seed=seed,
                )
                eye_nt = np.eye(n_test)
                c_y = (
                    x_test @ omega_true @ np.swapaxes(x_test, -1, -2)
                ) / p + noise_var * eye_nt
                k_oracle = compute_ridge_gain(
                    omega_true, x_test, p=p, noise_var=noise_var
                )

                ex_id = compute_excess_errors(
                    eye_p, k_oracle, c_y, x_test, p=p, noise_var=noise_var
                )
                ex_plain = compute_excess_errors(
                    omega_ls_pred, k_oracle, c_y, x_test, p=p, noise_var=noise_var
                )
                ex_rw = compute_excess_errors(
                    omega_rw_pred, k_oracle, c_y, x_test, p=p, noise_var=noise_var
                )
                ex_diag = compute_excess_errors(
                    omega_diag_rw, k_oracle, c_y, x_test, p=p, noise_var=noise_var
                )
                ex_oracle = compute_excess_errors(
                    omega_true, k_oracle, c_y, x_test, p=p, noise_var=noise_var
                )

                batch_min = min(
                    float(np.min(ex_id)),
                    float(np.min(ex_plain)),
                    float(np.min(ex_rw)),
                    float(np.min(ex_diag)),
                    float(np.min(ex_oracle)),
                )
                if batch_min < min_excess_observed:
                    min_excess_observed = batch_min
                if batch_min < -1e-14:
                    raise AssertionError(
                        f"Negative excess error {batch_min:.3e} at "
                        f"n={n_train}, L={l_train}, n_test={n_test}, seed={seed}"
                    )

                per_ntest_trials[n_test].append(
                    (
                        float(np.mean(ex_id)),
                        float(np.mean(ex_plain)),
                        float(np.mean(ex_rw)),
                        float(np.mean(ex_diag)),
                        float(np.mean(ex_oracle)),
                    )
                )

        elapsed_cfg = time.perf_counter() - t_cfg
        clip_rows.append(
            {
                "n_train": n_train,
                "l_train": l_train,
                "plain_clipped": plain_clipped_count,
                "rw_clipped": rw_clipped_count,
                "trials": len(seeds),
                "elapsed": elapsed_cfg,
            }
        )

        for n_test in n_test_values:
            arr = np.array(per_ntest_trials[n_test], dtype=np.float64)
            ex_id_t, ex_pl_t, ex_rw_t, ex_dg_t, ex_or_t = (
                arr[:, 0],
                arr[:, 1],
                arr[:, 2],
                arr[:, 3],
                arr[:, 4],
            )
            m_id, se_id = mean_and_se(ex_id_t)
            m_pl, se_pl = mean_and_se(ex_pl_t)
            m_rw, se_rw = mean_and_se(ex_rw_t)
            m_dg, se_dg = mean_and_se(ex_dg_t)
            m_or, _ = mean_and_se(ex_or_t)

            imp_id, se_imp_id = mean_and_se(ex_id_t - ex_rw_t)
            imp_pl, se_imp_pl = mean_and_se(ex_pl_t - ex_rw_t)
            imp_dg, se_imp_dg = mean_and_se(ex_dg_t - ex_rw_t)

            summary_rows.append(
                {
                    "n_train": n_train,
                    "l_train": l_train,
                    "n_test": n_test,
                    "m_id": m_id,
                    "se_id": se_id,
                    "m_pl": m_pl,
                    "se_pl": se_pl,
                    "m_rw": m_rw,
                    "se_rw": se_rw,
                    "m_dg": m_dg,
                    "se_dg": se_dg,
                    "m_or": m_or,
                    "imp_id": imp_id,
                    "se_imp_id": se_imp_id,
                    "imp_pl": imp_pl,
                    "se_imp_pl": se_imp_pl,
                    "imp_dg": imp_dg,
                    "se_imp_dg": se_imp_dg,
                    "gap_pl": 1.0 - m_pl / m_id,
                    "gap_rw": 1.0 - m_rw / m_id,
                    "gap_dg": 1.0 - m_dg / m_id,
                }
            )

    total_elapsed = time.perf_counter() - t_total_start

    print(
        f"Global nonnegativity check passed across all sweeps "
        f"(min excess = {min_excess_observed:.3e})."
    )
    print()

    print("CLIPPING COUNTS (eigenvalues outside [0.25, 4.0] across 20 trials)")
    clip_hdr = f"{'n':>2} | {'L':>5} | {'Plain Clipped':>13} | {'RW Clipped':>10} | {'Time (s)':>8}"
    print(clip_hdr)
    print("-" * len(clip_hdr))
    for cr in clip_rows:
        print(
            f"{cr['n_train']:>2} | {cr['l_train']:>5} | "
            f"{cr['plain_clipped']:>8d} / {cr['trials']:<2d} | "
            f"{cr['rw_clipped']:>5d} / {cr['trials']:<2d} | "
            f"{cr['elapsed']:>8.2f}"
        )

    print()
    for n_test in n_test_values:
        print(f"HELD-OUT EXCESS PREDICTION ERROR ABOVE ORACLE (n_test = {n_test}, 256 test designs/trial)")
        hdr_err = (
            f"{'n':>2} | {'L':>5} | {'Identity (SE)':>17} | {'Plain LS (SE)':>17} | "
            f"{'RW LS (SE)':>17} | {'Diag-RW (SE)':>17} | {'Oracle':>8}"
        )
        print(hdr_err)
        print("-" * len(hdr_err))
        for r in summary_rows:
            if r["n_test"] != n_test:
                continue
            print(
                f"{r['n_train']:>2} | {r['l_train']:>5} | "
                f"{r['m_id']:>7.5f} ({r['se_id']:>7.5f}) | "
                f"{r['m_pl']:>7.5f} ({r['se_pl']:>7.5f}) | "
                f"{r['m_rw']:>7.5f} ({r['se_rw']:>7.5f}) | "
                f"{r['m_dg']:>7.5f} ({r['se_dg']:>7.5f}) | "
                f"{r['m_or']:>8.2e}"
            )

        print()
        print(f"PAIRED IMPROVEMENT OF RW LS & GAP CLOSED (n_test = {n_test})")
        hdr_imp = (
            f"{'n':>2} | {'L':>5} | {'RW vs ID (SE)':>19} | {'RW vs Plain (SE)':>19} | "
            f"{'RW vs DiagRW (SE)':>19} | {'Gap Pl':>7} | {'Gap RW':>7} | {'Gap Dg':>7}"
        )
        print(hdr_imp)
        print("-" * len(hdr_imp))
        for r in summary_rows:
            if r["n_test"] != n_test:
                continue
            print(
                f"{r['n_train']:>2} | {r['l_train']:>5} | "
                f"{r['imp_id']:>+8.5f} ({r['se_imp_id']:>7.5f}) | "
                f"{r['imp_pl']:>+8.5f} ({r['se_imp_pl']:>7.5f}) | "
                f"{r['imp_dg']:>+8.5f} ({r['se_imp_dg']:>7.5f}) | "
                f"{r['gap_pl']:>+7.3f} | {r['gap_rw']:>+7.3f} | {r['gap_dg']:>+7.3f}"
            )
        print()

    print(f"Total prediction experiment elapsed time: {total_elapsed:.2f} s")


if __name__ == "__main__":
    main()
