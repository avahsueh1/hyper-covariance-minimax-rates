# Independent manuscript validation

This supplements existing team work at main commit 6b63ea0f7a55c8b7be92c2e852ef2978e4e33128. Existing LS, reweighted, prediction, correlated-covariance, and Gaussian moment results are not claimed as new contributions.

## Run

Requires Python 3.11+ and NumPy. Tested with NumPy 2.2.6.

```sh
python -m unittest discover -s tests -p test_noisy_tasks.py -v
python -m experiments.noisy_tasks --output results/local/noisy
```

Six new tests passed, alongside five baseline tests in the older local checkout. The new tests cover orthonormal coordinates, exact noiseless sample covariance and Fisher benchmark, noise subtraction, the weighted objective, rank-deficiency rejection, and reproducibility.

Cross-checks on identical generated data (p=4, 250 tasks) agreed with the existing plain and reweighted scripts within 6e-15 at n=2 and n=4. At n=1, the existing full-coordinate operator has rank 10 of 16 because skew-symmetric matrices lie in its kernel. The new implementation uses the 10 symmetric coordinates instead.

## Confirmed partial simulation results

The intended sweep has p=8; n=1,2,4,8; two task budgets; identity, Toeplitz correlation 0.35^|i-j|, and unequal diagonal covariances; noise variance 1; and 20 repetitions. The execution environment disconnected before the full CSV and metadata could be recovered. Only console-confirmed normalized reweighted errors are recorded below; do not treat this as a complete reproduction of Tables 2 and 3. Standard errors were computed by the program but were not recovered.

Normalized error is L*n*(n+1)*MSE/p^4.

| Covariance | n | L | Normalized RW error |
|---|---:|---:|---:|
| Identity | 1 | 10240 | 6.027 |
| Identity | 1 | 40960 | 5.666 |
| Identity | 2 | 3413 | 6.108 |
| Identity | 2 | 13653 | 5.801 |
| Identity | 4 | 1024 | 6.004 |
| Identity | 4 | 4096 | 6.704 |
| Identity | 8 | 284 | 8.138 |
| Identity | 8 | 1137 | 8.296 |
| Correlated | 1 | 10240 | 5.474 |
| Correlated | 1 | 40960 | 5.541 |
| Correlated | 2 | 3413 | 6.027 |
| Correlated | 2 | 13653 | 6.258 |
| Correlated | 4 | 1024 | 6.489 |
| Correlated | 4 | 4096 | 6.206 |
| Correlated | 8 | 284 | 8.384 |
| Correlated | 8 | 1137 | 8.513 |
| Unequal | 1 | 10240 | 5.534 |

These fixed-p results are consistent with approximate 1/L decay. They do not establish the asymptotic p exponent or uniform minimax risk. The correlated case has bounded spectrum but is not asserted to belong to the narrow [0.5,1.5] class.

## Implementation boundaries

The symmetric Frobenius-orthonormal basis correctly weights off-diagonal coordinates. Cholesky whitening has the same weighted Frobenius objective as symmetric inverse-square-root whitening. The pilot eigenvalues are clipped to [0.25,4]; the final estimates are unconstrained.

True covariance is used only for error evaluation and the conditional local unbiased Fisher benchmark, never for fitting the estimators. Conditioning checks reject deficient systems instead of silently using a pseudo-inverse.

Dense normal equations require storage quadratic in p(p+1)/2. Intermediate design arrays are chunked; all X and y remain in memory for the refit. This is a validation implementation, not optimized large-dimensional code.

## Document status

The companion provides replacement abstract, introduction, three contributions, model and tools, mathematical corrections, and nearest-literature comparisons. The roughly 40-paper bibliography and shared Overleaf integration remain open. The PDF was rendered and visually reviewed locally but could not be recovered for delivery after the environment disconnected; the Markdown companion and exact LaTeX source are published here.
