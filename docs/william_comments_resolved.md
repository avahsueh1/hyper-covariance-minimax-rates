
# Hyper covariance manuscript revisions
Responses to William and validation updates
2 December 2026

This companion supplies replacement manuscript text, a response to each editorial comment in the eight-page December 2 draft, and technical corrections. It reconciles that draft with the newer repository theory notes at commit `6b63ea0`. The repository already contains least-squares experiments, correlated-covariance and prediction studies, and Gaussian moment theory; these are team work, not new contributions of this validation package.

## Revision decisions


- Replace the proof-heavy abstract with the model, statistical question, rates, and implications below.

- Use three contributions: lower bounds, the Gaussian moment upper bound already developed in the repository, and numerical assessment. Do not attribute the upper bound to reweighted least squares.

- Introduce the model before notation. Explain the marginal response law by integrating out the latent task coefficient.

- Replace the three-item tools list with named lemmas and short explanations of their roles.

- Correct the design-visibility equality, loss saturation, consistency wording, and direct-observation comparison.

- Add the reproducible validation code and result files. Treat its new simulations separately from the original tables.


## Comment resolution register
See the sections below for the abstract, introduction, contributions, model, tools, technical corrections, related work, and code-link resolutions. The approximately 40-paper review remains outstanding.

These are proposed manuscript resolutions, not edits to the shared Overleaf project. The source project was not supplied. Scientific novelty and the final expanded literature review still require team assessment.

## Replacement abstract
Meta-learning uses data from related tasks to improve prediction on a new task with limited observations. We study a Gaussian random-effects model in which each task draws a coefficient vector with covariance $\Omega/p$ and produces $n$ noisy linear observations. Our goal is to determine how accurately the shared hyper-covariance $\Omega$ can be estimated from $L$ tasks when $n<p$. Over well-conditioned covariance matrices, the draft establishes a squared Frobenius minimax lower bound of order $\min\{1,p^2/L\}$ for arbitrary designs and $\min\{1,p^4/[Ln(n+1)]\}$ for uniformly random row spaces. For independent standard Gaussian designs, the accompanying Gaussian moment analysis gives an upper bound of order $p^4/[Ln(n+1)]$, matching the latter dependence in the regime where this ratio tends to zero. Thus uniform Frobenius consistency requires, and in this Gaussian setting is achievable under, $p^4/[Ln(n+1)]\to0$. Numerical experiments compare least-squares and reweighted estimators with the local Fisher-information benchmark. These conclusions concern covariance estimation in Frobenius loss; they do not establish optimal operator-norm or prediction-risk rates.

## Replacement introduction paragraphs
Meta-learning seeks to transfer information from related training tasks to a new task with limited data. In random-effects regression, the shared covariance of task coefficients describes which parameter directions vary together and can inform the regularization used on a new task. The generalized ridge analysis of Jin, Balasubramanian and Paul connects this shared structure to prediction. This places hyper-covariance estimation at the intersection of random-effects modeling, learning across tasks, and covariance recovery from compressed observations.

Their Theorem 3.1 in arXiv:2403.19720v1 gives an $O_P(\sqrt{p^2/L})$ operator-norm guarantee under Assumption 3.1.1. In particular, a fraction $L_0/L\to c>0$ of tasks must have limiting ratios $\gamma_\ell=p/n_\ell\le1-\delta$ for some $\delta>0$. The assumption also imposes bounded aspect ratios, uniformly controlled design-covariance spectra, and sub-Gaussian coefficient and noise conditions. The authors describe the scaling as ``not practical when $p$ is very large'' in their introduction. The underdetermined regime considered here does not satisfy that sufficiently sampled-task condition. We ask what information is available when every task reveals only a lower-dimensional view of its coefficient vector. An in-probability bound must not be relabeled an expected squared-error bound without additional moment control.

## Replacement contributions


- **Lower bounds under compressed observations.** We establish design-free and uniformly random-row-space lower bounds for squared Frobenius risk on a bounded-spectrum class, explicitly distinguishing these assumptions from Gaussian design entries.

- **An upper bound for Gaussian designs.** The repository's closed-form moment estimator attains $O(p^4/[Ln(n+1)])$. Together with the draft lower bound, this identifies the rate in the small-risk regime. This theorem is for the Gaussian moment estimator, not the empirically stronger reweighted estimator.

- **Numerical assessment and prediction relevance.** We compare estimator errors and local information benchmarks, with reproducible code and Monte Carlo uncertainty. Simulations support finite-sample comparisons; they do not prove uniform minimax guarantees.


## Replacement model and tools
Task $\ell$ has a latent coefficient $\bar\beta^{(\ell)}\sim N(0,\Omega/p)$ and a dataset $\{(x_i^{(\ell)},y_i^{(\ell)}):1\le i\le n\}$ satisfying
$
 y_i^{(\ell)}=(x_i^{(\ell)})^\top\bar\beta^{(\ell)}+\varepsilon_i^{(\ell)},
 \qquad \varepsilon^{(\ell)}\sim N(0,\sigma^2I_n).
$
Stacking the rows gives $y^{(\ell)}=X^{(\ell)}\bar\beta^{(\ell)}+\varepsilon^{(\ell)}$. Tasks are independent; designs are observed and independent of coefficients and noise. The design law does not depend on $\Omega$. Integrating out the unobserved Gaussian coefficient gives
$
 y^{(\ell)}\mid X^{(\ell)}\sim N\!\left(0,\frac1p X^{(\ell)}\Omega X^{(\ell)\top}+\sigma^2I_n\right).
$
This is the response distribution conditional on the observed design, not conditional on the latent coefficient. For zero noise assume full row rank. Rotation invariance below refers to the distribution of the row space of $X$, which is uniform over rank-$n$ subspaces. Standard Gaussian designs satisfy this property.

We estimate $\Omega$ in $\mathcal C(m_0,M_0)=\{A=A^\top:m_0I\preceq A\preceq M_0I\}$ using unnormalized squared Frobenius loss. Denote its minimax risk by $R_F$. Define $\|A\|_F^2=\sum_{ij}A_{ij}^2$ and the operator norm separately when first needed. Let $P_X$ be the orthogonal projection onto the row space of $X$.

\begin{lemma}[Gaussian divergence]
For positive definite $A,B\in\mathbb R^{n\times n}$,
$
D_{\rm KL}(N(0,A)\|N(0,B))=\tfrac12\{\operatorname{tr}(B^{-1}A)-n-\log\det(B^{-1}A)\}.
$

This formula converts separation between candidate hyper-covariances into distinguishability of their response distributions.
\begin{lemma}[Binary packing]
For $d\ge8$ there is $V\subset\{0,1\}^d$ with $|V|\ge2^{d/8}$ and pairwise Hamming distance at least $d/8$.

This supplies many separated covariance candidates for the original constant-cap lower bound. Retain the draft's citation to Tsybakov, Lemma 2.9.
\begin{lemma}[Fano testing bound]
For laws $(P_v)_{v\in V}$ and any decoder $\psi$,
$
\max_v P_v(\psi\ne v)\ge1-\frac{\max_{v\ne w}D_{\rm KL}(P_v\|P_w)+\log2}{\log|V|}.
$

Fano converts a packing with controlled divergence into a lower bound on estimation risk. Retain the draft's information-theory references. These lemmas are standard tools, not separate research contributions.

## Technical corrections and reconciliation
**Visibility.** Replace ``with equality when some task has full column rank'' by ``with equality when every task has full column rank; more generally equality requires a common nonzero zero-diagonal symmetric direction preserved by all task projections almost surely.'' A full-rank task paired with a zero design gives $\bar\rho=1/2$, not 1. Positive noise makes this counterexample admissible. For equally weighted tasks, equality in the average contraction requires equality term by term.

**Saturation.** Conjecture 8's dimension-free upper cap is not supplied by the draft proof. The bounded-spectrum class has squared Frobenius diameter of order $p$. Its midpoint estimator has worst-case loss at most $(M_0-m_0)^2p/4$. The repository Gaussian moment analysis already uses the appropriate upper envelope $C\min\{p,p^4/[Ln(n+1)]\}$. The draft's constant-cap lower bound matches this only when $p^4/[Ln(n+1)]\lesssim1$; it is not a global matching minimax result.

**Stronger existing theory.** Section 2 of `gaussian_moments_theory.md` supplies a sign-matrix packing for a stronger $\min\{p,p^4/[Ln(n+1)]\}$ lower bound under Gaussian designs and fixed positive noise. That argument should be integrated and credited as existing team work if the team wants a global matching theorem. It cannot be silently substituted into the draft's more general rotation-invariant and zero-noise theorem. The numerical entropy display should use $1-H_2(0.1)$ exactly, or the safe lower bound $0.530$, instead of rounding it upward to $0.531$. The downstream conservative $0.119p^2$ logarithmic packing bound still follows for $p\ge5$ using $0.530$.

**Consistency.** Replace $L\gtrsim p^2$ and $L\gtrsim p^4/n^2$ as consistency conditions by $p^2/L\to0$ and $p^4/[Ln(n+1)]\to0$, respectively. A fixed constant multiple need not make risk vanish. These statements concern uniform expected Frobenius consistency.

**Direct observation.** The equivalence at $n=p$ is exact for noiseless invertible designs, because the coefficients can then be recovered. With additive noise, $n=p$ does not itself imply direct observation. Gaussian-design rate comparisons should use their own upper bounds rather than that equivalence.

**Fisher information.** Compute $F$ in a Frobenius-orthonormal symmetric basis. Off-diagonal basis elements must be $(E_{ij}+E_{ji})/\sqrt2$. Then $\operatorname{tr}(F^{-1})$ measures total Frobenius variance. It is a local unbiased benchmark, not a global minimax lower bound for arbitrary biased estimators.

**A concrete implementation issue at $n=1$.** Existing scripts solve for $p^2$ unconstrained coordinates. For scalar observations, every skew-symmetric matrix is in the measurement kernel, so those normal equations are singular. The new validation implementation solves for the $p(p+1)/2$ symmetric coordinates and rejects remaining rank deficiency. For $n>1$, skew directions can be identified through the full residual operator; the redundancy argument must not be generalized to all $n$.

## Related work replacement and remaining review
Keep the draft's categories, but distinguish the observation models explicitly. Random-effects meta-learning concerns prediction across related tasks; direct covariance estimation observes entire latent samples; compressed covariance estimation observes task-specific projections. Results for one norm or structured class do not automatically establish the rate for our unstructured Frobenius problem.

Azizyan, Krishnamurthy and Singh study covariance estimation from independently compressed samples, including unstructured targets and population guarantees. Their analysis already identifies a quadratic compression penalty in effective sample size. This is a central comparison, not a peripheral sparse-recovery reference. See <https://arxiv.org/abs/1506.00898>.

Pourkamali-Anaraki studies unbiased sample-covariance recovery from independent random measurements with finite fourth moments. The projection model allows unstructured covariance and includes Gaussian projections. The algebraic removal of isotropic trace bias therefore requires prior-work attribution. See <https://arxiv.org/abs/1512.08887>. The noisy task model, target loss, scaling of coefficients, and finite-sample bounds need separate theorem-level comparisons before any novelty claim.

The original 14-reference list should be retained and corrected, then expanded by relevance across random effects, linear meta-learning, compressed covariance, missing observations, minimax covariance rates, and information-theoretic lower bounds. William's request for roughly 40 screened references is *not yet complete*. Adding unverified citations solely to reach that count would not resolve the scientific comparison.

## Validation package and reproducibility
The new module `experiments/noisy_tasks.py` independently implements the draft's plain and one-step reweighted objectives and Fisher information. It uses chunked accumulation, a symmetric orthonormal basis, eigenvalue-clipped pilots, keyed random seeds, and explicit conditioning checks. It writes empirical errors, standard errors, normalized errors, and source-hashed metadata.

The new tests check orthonormal coordinates, noiseless direct-observation recovery, the exact identity Fisher benchmark $(p^2+p)/L$, noise subtraction, the weighted objective against a direct calculation, deficient-design rejection, and reproducibility. The planned validation sweep uses $p=8$, $n\in\{1,2,4,8\}$, $L=\lfloor5c p^4/[n(n+1)]\rfloor$ for $c\in\{1,4\}$, 20 replications, and noise variance 1. Covariances are identity, Toeplitz correlation $0.35^{|i-j|}$, and diagonal eigenvalues from 0.5 to 1.5. The Toeplitz case is bounded-spectrum but is not asserted to lie in the narrow class $[0.5,1.5]$.

```sh
python -m unittest discover -s tests -p test_noisy_tasks.py -v
python -m experiments.noisy_tasks --output results/local/noisy
```

Code and recorded results:
<https://github.com/avahsueh1/hyper-covariance-minimax-rates/tree/codex/manuscript-validation>

Read `docs/VALIDATION.md` for confirmed partial outcomes and execution status. These are an independent validation grid, not exact reruns of every row in Tables 2 and 3. No new theorem for reweighted least squares or operator-norm optimality is claimed.
