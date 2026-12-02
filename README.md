# Hyper-Covariance Estimation & Minimax Rates

Numerical experiments and theoretical notes studying estimation of a shared $p \times p$ coefficient covariance matrix $\Omega$ across $L$ independent underdetermined linear regression tasks ($y_\ell = X_\ell \beta_\ell + \epsilon_\ell$, $X_\ell \in \mathbb{R}^{n_\ell \times p}$ standard Gaussian, $\beta_\ell \sim \mathcal{N}(0, \Omega / p)$, $\epsilon_\ell \sim \mathcal{N}(0, \sigma_\ell^2 I_{n_\ell})$).

## Method Overview

1. **Unconstrained & One-Step Reweighted Least Squares** (`replicate_table3.py`, `replicate_table3_reweighted.py`):
   - **Plain LS:** Accumulates normal equations over batches of 128 tasks for $\mathbb{E}[y_\ell y_\ell^T \mid X_\ell] - \sigma^2 I_n \approx X_\ell \Omega X_\ell^T / p$ and symmetrizes.
   - **One-Step Reweighted LS:** Clips the plain LS eigenvalues to $[0.25, 4.0]$ to form $\Omega_{\mathrm{pilot}}$, computes per-task whitening weights $B_\ell = (X_\ell \Omega_{\mathrm{pilot}} X_\ell^T / p + \sigma^2 I_n)^{-1/2}$, and refits least squares on $B_\ell X_\ell$ and $B_\ell (y_\ell y_\ell^T - \sigma^2 I_n) B_\ell$.
2. **Closed-Form Gaussian Method-of-Moments** (`experiment_gaussian_moments.py`, `experiment_heterogeneous_tasks.py`, `check_unknown_noise.py`, `gaussian_moments_theory.md`):
   - Forms $T_\ell = X_\ell^T(y_\ell y_\ell^T - \sigma^2 I_n)X_\ell$ and inverts $\mathbb{E}[T_\ell] = [n(n+1)\Omega + n\,\mathrm{tr}(\Omega)I_p]/p$ in closed form without forming a $p^2 \times p^2$ linear system.
   - Extends to known heterogeneous task sizes $n_\ell$ via $q_\ell = n_\ell(n_\ell + 1)$ weighting, and to unknown heterogeneous noise variances $\sigma_\ell^2$ by separating the trace-free matrix component $S_{\ell,\mathrm{tf}}$ from the scalar moment $v_\ell = \lVert X_\ell^T y_\ell \rVert_2^2 - p\lVert y_\ell \rVert_2^2$.

## Key Results (All with `p = 12` unless noted, seeds `0–19`)

- **Table 3 Replication (`Omega = I_12`, `sigma^2 = 1`):**
  - `n=6, L=2468 -> 9874`: Plain LS MSE drops from `1.554453` to `0.407568` (`3.814x` reduction for `4.0008x` tasks).
  - Across `n in {2, 6, 12}` (`L*n*(n+1)` matched at two budgets), one-step reweighting lowers MSE by **13%–32%** (`n=2`: `1.0754`/`0.2903`, `n=6`: `1.1218`/`0.3054`, `n=12`: `1.6145`/`0.4083`).
- **Dense Correlated Covariance (`Omega` eigenvalues `6 × 0.55`, `6 × 1.45`; `I_12` MSE = `2.4300`, off-diag = `1.9838`):**
  - Reweighted LS beats `I_12` in all 6 settings (`0.2831–1.6037` total; `0.2377–1.3577` off-diagonal) and cuts off-diagonal MSE by **15%–35%** over Plain LS. Plain LS loses to `I_12` on off-diagonal error at `n=12, L=664` (`2.0571` vs `1.9838`).
- **Held-Out Generalized Ridge Prediction (`n_test in {2, 6}`, 256 test designs/trial):**
  - On all 6 Table 3 budgets, learned covariances close **35.2%–88.2%** of the identity-to-oracle excess prediction gap for RW LS vs only **8.3%–16.3%** for diagonal-only RW, showing off-diagonal correlations drive most of the gain. At the scarce budget (`n=6, L=617`), all learned methods lose to `I_12` (`Gap RW = -52.8% / -51.7%`).
- **Scaling Sweep across `L`, `n`, `p` (`experiment_scaling_results.csv`, `experiment_gaussian_moments_results.csv`):**
  - **Vary `L` (`p=12, n=6`):** Log-log slopes match `-1` closely: `-1.0028` (Plain), `-0.9844` (RW), `-0.9927` (GM).
  - **Vary `n` (`p=12, L=20000` vs `n*(n+1)`):** Slopes are shallower than `-1`: `-0.8129` (Plain), `-0.8572` (RW), `-0.8334` (GM), as normalized error grows with `n/p`.
  - **Vary `p` (`n=6, L=20000`):** Slopes are shallower than `+4`: `+3.4115` (Plain), `+3.6358` (RW), `+3.3558` (GM).
  - **Speed vs Accuracy:** Closed-form GM runs all 240 trials in **0.344 s** (vs **119.55 s** total in `experiment_scaling.py`), with `6%–15%` higher MSE than Plain LS and `25%–70%` higher MSE than Reweighted LS (equivalently RW has `20%–41%` lower MSE than GM).
- **Heterogeneous Task Sizes & Unknown Noise Variances:**
  - Matching `sum(q_l) = 42*L` across homogeneous `n=6` and mixed `5/11 n=2 + 6/11 n=8` yields matching $p^4/\sum q_\ell$ scaling (`8.29–9.47` vs `10.09–10.45` normalized error); $q_\ell$-weighting cuts MSE by `2.4x–2.6x` over uniform task averaging.
  - With unknown heterogeneous noise (`0.25` at `n=2`, `2.0` at `n=8`) and shifted eigenvalues `[0.70, 1.45]` ($\mu = 1.0750$), the noise-oblivious estimator recovers $\hat{\mu} \approx 1.088$, stays within `~10–11%` of the known-noise estimator raw MSE (`4%–8%` after `[0.5, 1.5]` clipping), and cuts error from `11.21 -> 2.70` (`L=880`) and `2.68 -> 1.41` (`L=3520`) via clipping.

## Repository Contents & Usage

Requires Python 3 with NumPy (`python3 -c "import numpy"`). Run any experiment directly:

```bash
python3 replicate_table3.py                  # Table 3 plain LS baseline (n=6)
python3 replicate_table3_reweighted.py       # Table 3 plain vs one-step reweighted sweep
python3 experiment_correlated_covariance.py  # Dense correlated Omega recovery
python3 experiment_prediction.py             # Held-out generalized ridge prediction
python3 experiment_scaling.py                # 12-config scaling sweep -> experiment_scaling_results.csv
python3 experiment_gaussian_moments.py       # Closed-form GM sweep -> experiment_gaussian_moments_results.csv
python3 experiment_heterogeneous_tasks.py    # Mixed n=2/n=8 q_l-weighted vs uniform experiment
python3 check_unknown_noise.py               # Unknown heterogeneous noise variance check
```

See [gaussian_moments_theory.md](gaussian_moments_theory.md) for the non-asymptotic upper/lower bound proofs, heterogeneous-task and unknown-noise extensions, and literature comparisons.

## Independent manuscript validation

See [the validation notes](docs/VALIDATION.md) for an independent symmetric-coordinate implementation, exact benchmark tests, and confirmed partial simulation results. The [manuscript companion](docs/william_comments_resolved.md) addresses William's December 2 annotations and reconciles the draft with the existing Gaussian moment theory. [Editable LaTeX](docs/william_comments_resolved.tex) is also included. The expanded literature review remains open.
