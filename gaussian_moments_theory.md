# Theory and Audit: Closed-Form Gaussian Method-of-Moments for Hyper-Covariance Estimation

> [!NOTE]
> **Manuscript Audit Status:** No manuscript or preprint file is present in this repository (checked workspace contents alongside [experiment_gaussian_moments.py](file:///Users/reyanshsankhyan/Documents/hypercovariance/experiment_gaussian_moments.py) and [experiment_gaussian_moments_results.csv](file:///Users/reyanshsankhyan/Documents/hypercovariance/experiment_gaussian_moments_results.csv)). All model assumptions, upper-bound derivations, and lower-bound arguments below are proved and audited from first principles against the specified model. Any claims attributed to the draft preprint (such as its constant-cap lower bound, exact projection/KL lemma statement, or exact constants) could not be directly verified against the manuscript text and are flagged explicitly.

---

## 0. Model and Estimator

We observe $L$ independent tasks $\ell = 1, \dots, L$. For each task:
- $X_\ell \in \mathbb{R}^{n \times p}$ has i.i.d. $\mathcal{N}(0, 1)$ entries,
- $\beta_\ell \sim \mathcal{N}(0, \Omega / p)$ in $\mathbb{R}^p$,
- $\epsilon_\ell \sim \mathcal{N}(0, \sigma^2 I_n)$ in $\mathbb{R}^n$,
- $y_\ell = X_\ell \beta_\ell + \epsilon_\ell$,

where $X_\ell, \beta_\ell, \epsilon_\ell$ are mutually independent, $1 \le n \le p$, $\sigma^2 > 0$ is known and fixed, and $\Omega \in \mathcal{C}[m, M] := \{A \in \mathbb{S}^p : m I_p \preceq A \preceq M I_p\}$ for fixed $0 < m < M$. Loss is the unnormalized squared Frobenius error $\|\widehat{\Omega} - \Omega\|_F^2 = \sum_{a,b=1}^p (\widehat{\Omega}_{ab} - \Omega_{ab})^2$.

For each task, define $s_\ell = X_\ell^T y_\ell \in \mathbb{R}^p$ and
$$T_\ell = X_\ell^T \big(y_\ell y_\ell^T - \sigma^2 I_n\big) X_\ell = s_\ell s_\ell^T - \sigma^2 X_\ell^T X_\ell, \qquad \bar{T} = \frac{1}{L} \sum_{\ell=1}^L T_\ell.$$
The raw closed-form Gaussian method-of-moments estimator implemented in `fit_gaussian_moments` ([experiment_gaussian_moments.py](file:///Users/reyanshsankhyan/Documents/hypercovariance/experiment_gaussian_moments.py#L19-L55)) is
$$\widehat{\Omega}_{\mathrm{GM}} = \frac{p}{n(n+1)}\left(\bar{T} - \frac{\operatorname{tr}(\bar{T})}{p + n + 1} I_p\right).$$

---

## 1. Non-Asymptotic Upper Bound

### Theorem 1 (Upper Bound for $\widehat{\Omega}_{\mathrm{GM}}$)
Under the model above with $1 \le n \le p$, $\sigma^2 > 0$, and $\Omega \in \mathcal{C}[m, M]$:
1. **Unbiasedness and exact $1/L$ risk law:** $\mathbb{E}[\widehat{\Omega}_{\mathrm{GM}}] = \Omega$, and for fixed $(p, n, \Omega, \sigma^2)$,
   $$\mathbb{E}\|\widehat{\Omega}_{\mathrm{GM}} - \Omega\|_F^2 = \frac{V(p, n, \Omega, \sigma^2)}{L}, \qquad V(p, n, \Omega, \sigma^2) := \mathbb{E}\big\|\mathcal{M}^{-1}(T_1) - \Omega\big\|_F^2.$$
2. **Uniform Frobenius risk upper bound:** There exists a constant $C(M, \sigma^2) = 12 C_8 M^2 + 14 C_4 \sigma^4$, where $C_4, C_8$ are universal numerical constants from Gaussian spectral-norm moments, such that for all $\Omega \in \mathcal{C}[m, M]$ and all $1 \le n \le p$, $L \ge 1$,
   $$\mathbb{E}\|\widehat{\Omega}_{\mathrm{GM}} - \Omega\|_F^2 \le C(M, \sigma^2)\,\frac{p^4}{L (n+1)^2} \le C(M, \sigma^2)\,\frac{p^4}{L n (n+1)}.$$
3. **Constant-estimator bound and adaptive selection:** The constant estimator $\widehat{\Omega}_{\mathrm{const}} = \frac{m+M}{2} I_p$ satisfies $\sup_{\Omega \in \mathcal{C}[m, M]} \|\widehat{\Omega}_{\mathrm{const}} - \Omega\|_F^2 \le \frac{(M-m)^2}{4}\, p = O(p)$. Choosing $\widehat{\Omega}_{\mathrm{GM}}$ when $L n (n+1) \ge \frac{4 C(M, \sigma^2)}{(M-m)^2} p^3$ and $\widehat{\Omega}_{\mathrm{const}}$ otherwise yields a minimax upper bound of order $\min\!\big\{p,\, \frac{p^4}{L n (n+1)}\big\}$.

---

### Proof of Theorem 1

#### Step 1: Population expectation $\mathbb{E}[T]$
Drop the task subscript $\ell$. Conditioning on $X$, since $\beta$ and $\epsilon$ are independent and centered:
$$\mathbb{E}[y y^T \mid X] = \mathbb{E}[(X\beta + \epsilon)(X\beta + \epsilon)^T \mid X] = \frac{1}{p} X \Omega X^T + \sigma^2 I_n.$$
Therefore,
$$\mathbb{E}[T \mid X] = X^T\big(\mathbb{E}[y y^T \mid X] - \sigma^2 I_n\big)X = \frac{1}{p} X^T X \Omega X^T X.$$
Let $x_1, \dots, x_n \in \mathbb{R}^p$ be the rows of $X$ written as column vectors, so $x_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_p)$ and $X^T X = \sum_{i=1}^n x_i x_i^T$. Expanding the double sum:
$$X^T X \Omega X^T X = \sum_{i=1}^n (x_i^T \Omega x_i) x_i x_i^T + \sum_{1 \le i \ne j \le n} (x_i^T \Omega x_j) x_i x_j^T.$$

- **Equal-row terms ($i = j$):** For $x \sim \mathcal{N}(0, I_p)$, the $(a, b)$ entry of $\mathbb{E}[(x^T \Omega x) x x^T]$ is $\sum_{c,d=1}^p \Omega_{cd}\,\mathbb{E}[x_a x_b x_c x_d]$. By Isserlis' (Wick's) theorem, $\mathbb{E}[x_a x_b x_c x_d] = \delta_{ab}\delta_{cd} + \delta_{ac}\delta_{bd} + \delta_{ad}\delta_{bc}$. Using $\Omega_{cd} = \Omega_{dc}$:
  $$\sum_{c,d=1}^p \Omega_{cd}(\delta_{ab}\delta_{cd} + \delta_{ac}\delta_{bd} + \delta_{ad}\delta_{bc}) = \operatorname{tr}(\Omega)\delta_{ab} + 2\Omega_{ab}.$$
  Hence $\mathbb{E}[(x_i^T \Omega x_i) x_i x_i^T] = 2\Omega + \operatorname{tr}(\Omega) I_p$. Summing over $n$ equal-row terms gives $2n\Omega + n\operatorname{tr}(\Omega) I_p$.

- **Distinct-row terms ($i \ne j$):** By independence of $x_i$ and $x_j$ and $\mathbb{E}[x_i x_i^T] = \mathbb{E}[x_j x_j^T] = I_p$:
  $$\mathbb{E}[(x_i^T \Omega x_j) x_i x_j^T] = \mathbb{E}[x_i x_i^T]\,\Omega\,\mathbb{E}[x_j x_j^T] = \Omega.$$
  There are $n(n-1)$ distinct-row pairs, contributing $n(n-1)\Omega$.

Combining both sums and dividing by $p$:
$$\mathbb{E}[T] = \frac{2n\Omega + n\operatorname{tr}(\Omega)I_p + n(n-1)\Omega}{p} = \frac{n(n+1)\Omega + n\operatorname{tr}(\Omega)I_p}{p} =: \mathcal{M}(\Omega).$$

#### Step 2: Inversion and agreement with `experiment_gaussian_moments.py`
For $B = \mathcal{M}(A) = \frac{n(n+1)A + n\operatorname{tr}(A)I_p}{p}$, taking the trace gives
$$\operatorname{tr}(B) = \frac{n(n+1) + np}{p}\operatorname{tr}(A) = \frac{n(p + n + 1)}{p}\operatorname{tr}(A) \implies \frac{n}{p}\operatorname{tr}(A) = \frac{\operatorname{tr}(B)}{p + n + 1}.$$
Substituting back yields the unique inverse on $\mathbb{R}^{p \times p}$:
$$\mathcal{M}^{-1}(B) = \frac{p}{n(n+1)}\left(B - \frac{\operatorname{tr}(B)}{p + n + 1} I_p\right).$$
In [experiment_gaussian_moments.py](file:///Users/reyanshsankhyan/Documents/hypercovariance/experiment_gaussian_moments.py#L19-L55), `accumulate_moment_batch` computes $S^T S - \sigma^2 X_{\text{rows}}^T X_{\text{rows}}$ where row $\ell$ of $S$ is $y_\ell^T X_\ell = s_\ell^T$ and $X_{\text{rows}}$ stacks the rows of $X_\ell$, so `t_bar = t_sum / l_tasks` equals $\bar{T} = \frac{1}{L}\sum_{\ell=1}^L T_\ell$, and `invert_population_moment(t_bar, p, n)` implements $\mathcal{M}^{-1}(\bar{T})$ verbatim (verified numerically to `1.776e-15` in `validate_moment_estimator`).

#### Step 3: Unbiased decomposition, exact $1/L$ law, and $\|\mathcal{M}^{-1}\|_{F \to F}$
By linearity of $\mathcal{M}^{-1}$,
$$\widehat{\Omega}_{\mathrm{GM}} = \mathcal{M}^{-1}(\bar{T}) = \frac{1}{L}\sum_{\ell=1}^L \mathcal{M}^{-1}(T_\ell).$$
Since the task contributions $\widehat{\Omega}_\ell := \mathcal{M}^{-1}(T_\ell)$ are i.i.d. with $\mathbb{E}[\widehat{\Omega}_\ell] = \mathcal{M}^{-1}(\mathbb{E}[T_\ell]) = \Omega$, we have $\mathbb{E}[\widehat{\Omega}_{\mathrm{GM}}] = \Omega$ and
$$\mathbb{E}\|\widehat{\Omega}_{\mathrm{GM}} - \Omega\|_F^2 = \frac{1}{L^2} \sum_{\ell=1}^L \mathbb{E}\|\widehat{\Omega}_\ell - \Omega\|_F^2 = \frac{1}{L}\,\mathbb{E}\|\mathcal{M}^{-1}(T_1) - \Omega\|_F^2.$$
For fixed $(p, n, \Omega, \sigma^2)$, the numerator $\mathbb{E}\|\mathcal{M}^{-1}(T_1) - \Omega\|_F^2$ does not depend on $L$, establishing the **exact $1/L$ dependence** of the raw estimator's risk. Furthermore, since $\Omega = \mathbb{E}[\mathcal{M}^{-1}(T_1)]$ minimizes $\mathbb{E}\|\mathcal{M}^{-1}(T_1) - A\|_F^2$ over $A$,
$$\mathbb{E}\|\mathcal{M}^{-1}(T_1) - \Omega\|_F^2 \le \mathbb{E}\|\mathcal{M}^{-1}(T_1)\|_F^2 \le \|\mathcal{M}^{-1}\|_{F \to F}^2 \, \mathbb{E}\|T_1\|_F^2.$$

To compute $\|\mathcal{M}^{-1}\|_{F \to F}$, decompose $\mathbb{R}^{p \times p} = \operatorname{span}(I_p) \oplus \mathcal{H}_0$, where $\mathcal{H}_0 = \{Z \in \mathbb{R}^{p \times p} : \operatorname{tr}(Z) = 0\}$. Since $\langle I_p, Z \rangle_F = \operatorname{tr}(Z) = 0$, this is a Frobenius-orthogonal direct sum: any $B \in \mathbb{R}^{p \times p}$ writes as $B = \frac{\operatorname{tr}(B)}{p}I_p + B_0$ with $B_0 \in \mathcal{H}_0$ and $\|B\|_F^2 = \|\frac{\operatorname{tr}(B)}{p} I_p\|_F^2 + \|B_0\|_F^2$. Applying $\mathcal{M}^{-1}$ to each invariant subspace:
- On $Z \in \mathcal{H}_0$: $\mathcal{M}^{-1}(Z) = \frac{p}{n(n+1)} Z$.
- On $I_p$: $\mathcal{M}^{-1}(I_p) = \frac{p}{n(n+1)}\left(1 - \frac{p}{p+n+1}\right)I_p = \frac{p}{n(p+n+1)} I_p$.

Since $p \ge 1$ implies $p + n + 1 > n + 1$, we have $0 < \frac{p}{n(p+n+1)} < \frac{p}{n(n+1)}$, so
$$\|\mathcal{M}^{-1}(B)\|_F^2 = \left(\frac{p}{n(p+n+1)}\right)^2 \left\|\frac{\operatorname{tr}(B)}{p} I_p\right\|_F^2 + \left(\frac{p}{n(n+1)}\right)^2 \|B_0\|_F^2 \le \left(\frac{p}{n(n+1)}\right)^2 \|B\|_F^2.$$
Thus $\|\mathcal{M}^{-1}\|_{F \to F} = \frac{p}{n(n+1)}$ (attained on $\mathcal{H}_0$).

#### Step 4: Fourth-moment bound on $\mathbb{E}\|T\|_F^2$
Using $\|A - B\|_F^2 \le 2\|A\|_F^2 + 2\|B\|_F^2$ and $\|s s^T\|_F^2 = \|s\|_2^4$:
$$\|T\|_F^2 = \|s s^T - \sigma^2 X^T X\|_F^2 \le 2\|s\|_2^4 + 2\sigma^4 \|X^T X\|_F^2.$$
Conditional on $X$, $s = X^T y \sim \mathcal{N}(0, \Sigma_s(X))$ where
$$\Sigma_s(X) = \frac{1}{p} X^T X \Omega X^T X + \sigma^2 X^T X = X^T \left(\frac{1}{p} X \Omega X^T + \sigma^2 I_n\right) X.$$
Because $\Sigma_s(X)$ factors through $\mathbb{R}^n$, $\operatorname{rank}(\Sigma_s(X)) \le n$. Moreover, since $\|\Omega\|_{\text{op}} \le M$,
$$\|\Sigma_s(X)\|_{\text{op}} \le \frac{M}{p}\|X\|_{\text{op}}^4 + \sigma^2 \|X\|_{\text{op}}^2.$$
By the Gaussian fourth-moment identity for $s \mid X \sim \mathcal{N}(0, \Sigma_s)$ (via Isserlis' theorem, $\mathbb{E}[s_a^2 s_b^2 \mid X] = (\Sigma_s)_{aa}(\Sigma_s)_{bb} + 2(\Sigma_s)_{ab}^2$):
$$\mathbb{E}[\|s\|_2^4 \mid X] = \big(\operatorname{tr}(\Sigma_s(X))\big)^2 + 2\|\Sigma_s(X)\|_F^2.$$
Because $\operatorname{rank}(\Sigma_s(X)) \le n$ and $n \ge 1$:
$$\operatorname{tr}(\Sigma_s(X)) \le n \|\Sigma_s(X)\|_{\text{op}}, \qquad \|\Sigma_s(X)\|_F^2 \le n \|\Sigma_s(X)\|_{\text{op}}^2,$$
so
$$\mathbb{E}[\|s\|_2^4 \mid X] \le (n^2 + 2n)\|\Sigma_s(X)\|_{\text{op}}^2 \le 3 n^2 \|\Sigma_s(X)\|_{\text{op}}^2.$$
Applying $(a + b)^2 \le 2a^2 + 2b^2$:
$$\|\Sigma_s(X)\|_{\text{op}}^2 \le \frac{2 M^2}{p^2}\|X\|_{\text{op}}^8 + 2\sigma^4 \|X\|_{\text{op}}^4.$$
Since $X \in \mathbb{R}^{n \times p}$ has i.i.d. $\mathcal{N}(0,1)$ entries and $n \le p$, the standard Gaussian spectral-norm moment bound gives $\mathbb{E}\|X\|_{\text{op}}^k \le C_k p^{k/2}$ for universal constants $C_k$ ($k = 4, 8$; from $\mathbb{P}(\|X\|_{\text{op}} > \sqrt{n}+\sqrt{p}+t) \le 2e^{-t^2/2}$ and $\sqrt{n}+\sqrt{p} \le 2\sqrt{p}$). Taking expectations over $X$:
$$\mathbb{E}\|s\|_2^4 \le 3 n^2 \left(\frac{2 M^2}{p^2} C_8 p^4 + 2 \sigma^4 C_4 p^2\right) = 6\big(C_8 M^2 + C_4 \sigma^4\big) n^2 p^2.$$
For the noise-correction term, $\operatorname{rank}(X^T X) \le n \le n^2$ implies $\|X^T X\|_F^2 \le n \|X^T X\|_{\text{op}}^2 = n \|X\|_{\text{op}}^4$, so
$$2\sigma^4 \mathbb{E}\|X^T X\|_F^2 \le 2 \sigma^4 n C_4 p^2 \le 2 C_4 \sigma^4 n^2 p^2.$$
Summing both contributions gives
$$\mathbb{E}\|T\|_F^2 \le \big(12 C_8 M^2 + 14 C_4 \sigma^4\big)\, n^2 p^2 =: C(M, \sigma^2)\, n^2 p^2,$$
where $C_4, C_8$ are universal constants and $C(M, \sigma^2)$ depends **only** on $M$ and $\sigma^2$ (not on $m, p, n, L$).

Combining Steps 3 and 4, and using $n \le n + 1$ so $\frac{1}{(n+1)^2} \le \frac{1}{n(n+1)}$:
$$\mathbb{E}\|\widehat{\Omega}_{\mathrm{GM}} - \Omega\|_F^2 \le \frac{1}{L} \left(\frac{p}{n(n+1)}\right)^2 C(M, \sigma^2)\, n^2 p^2 = C(M, \sigma^2) \frac{p^4}{L (n+1)^2} \le C(M, \sigma^2) \frac{p^4}{L n (n+1)}.$$

#### Step 5: Constant estimator and selecting between bounds
For $\widehat{\Omega}_{\mathrm{const}} = \mu I_p$ with $\mu = \frac{m + M}{2}$, every eigenvalue $\lambda_i(\Omega) \in [m, M]$ satisfies $|\lambda_i(\Omega) - \mu| \le \frac{M - m}{2}$, so
$$\|\widehat{\Omega}_{\mathrm{const}} - \Omega\|_F^2 = \sum_{i=1}^p (\lambda_i(\Omega) - \mu)^2 \le \frac{(M - m)^2}{4}\, p = O(p).$$
Because $p, n, L, m, M, \sigma^2$ are all known a priori, one chooses $\widehat{\Omega}_{\mathrm{GM}}$ when $C(M, \sigma^2) \frac{p^4}{L n (n+1)} \le \frac{(M-m)^2}{4} p$, i.e. $L n (n+1) \ge \frac{4 C(M, \sigma^2)}{(M-m)^2} p^3$, and $\widehat{\Omega}_{\mathrm{const}}$ otherwise, achieving $\min\!\big\{O(p),\, O\!\big(\frac{p^4}{L n(n+1)}\big)\big\}$.

---

## 2. Audit of the Stronger Minimax Lower Bound

We target a minimax lower bound of the form
$$\inf_{\widehat{\Omega}} \sup_{\Omega \in \mathcal{C}[m, M]} \mathbb{E}\|\widehat{\Omega} - \Omega\|_F^2 \ge c(m, M, \sigma^2)\,\min\!\left\{p,\; \frac{p^4}{L n (n+1)}\right\}.$$

### Step 1: Good subset of zero-diagonal symmetric sign matrices
Let $\mathcal{S}_p$ be the set of $p \times p$ symmetric matrices $S$ with $S_{ii} = 0$ and i.i.d. Rademacher ($\pm 1$) entries $\{S_{ij} : 1 \le i < j \le p\}$, so $N := \binom{p}{2} = \frac{p(p-1)}{2}$ and $|\mathcal{S}_p| = 2^N$.

For any fixed unit vector $u \in \mathbb{S}^{p-1}$:
$$u^T S u = \sum_{1 \le i < j \le p} (2 u_i u_j) S_{ij}.$$
Each summand $(2 u_i u_j) S_{ij}$ is centered and bounded in $[-c_{ij}, c_{ij}]$ with $c_{ij} = 2|u_i u_j|$, and
$$\sum_{1 \le i < j \le p} c_{ij}^2 = 4 \sum_{i < j} u_i^2 u_j^2 = 2\left(\|u\|_2^4 - \sum_{i=1}^p u_i^4\right) \le 2.$$
By Hoeffding's inequality ($\mathbb{P}(|\sum_e Z_e| > t) \le 2\exp(-t^2 / [2\sum_e c_e^2])$):
$$\mathbb{P}\big(|u^T S u| > t\big) \le 2 \exp\!\left(-\frac{t^2}{4}\right).$$
Let $\mathcal{N}_{1/4} \subset \mathbb{S}^{p-1}$ be a $(1/4)$-net of $\mathbb{S}^{p-1}$, with $|\mathcal{N}_{1/4}| \le 9^p$. For any $x \in \mathbb{S}^{p-1}$ and $u \in \mathcal{N}_{1/4}$ with $\|x - u\|_2 \le 1/4$, $|x^T S x - u^T S u| \le (2/4)\|S\|_{\text{op}}$, so $\|S\|_{\text{op}} \le 2 \max_{u \in \mathcal{N}_{1/4}} |u^T S u|$. By a union bound with $t = 4\sqrt{p}$:
$$\mathbb{P}\big(\|S\|_{\text{op}} > 8\sqrt{p}\big) \le 2 \cdot 9^p \exp(-4p) = 2 \exp\!\big(-p(4 - \ln 9)\big) \le 2 e^{-1.80 p} < \frac{1}{2} \qquad (\forall p \ge 1).$$
Hence $\mathcal{G} := \{S \in \mathcal{S}_p : \|S\|_{\text{op}} \le 8\sqrt{p}\}$ satisfies $|\mathcal{G}| \ge \frac{1}{2} 2^N = 2^{N - 1}$.

### Step 2: Greedy Hamming packing of $\mathcal{G}$
Let $d_H(S, S') = \#\{1 \le i < j \le p : S_{ij} \ne S'_{ij}\}$, so $\|S - S'\|_F^2 = 8\, d_H(S, S')$. Fix $c_H = \frac{1}{10}$ and $r = \lfloor c_H N \rfloor$. Any Hamming ball in $\{\pm 1\}^N$ of radius $r$ has volume $\sum_{k=0}^r \binom{N}{k} \le 2^{N H_2(r/N)} \le 2^{N H_2(0.1)}$, where $H_2(0.1) \approx 0.4690 < 0.5$. Greedily packing $\mathcal{G}$ at minimum Hamming distance $> r$ yields a subset $\mathcal{V} \subset \mathcal{G}$ of size
$$|\mathcal{V}| \ge \frac{|\mathcal{G}|}{2^{N H_2(0.1)}} \ge 2^{N(1 - H_2(0.1)) - 1} \ge 2^{0.531 N - 1}.$$
For $p \ge 5$, $N = \frac{p(p-1)}{2} \ge 10$ (so $r \ge 1$ and $N \ge \frac{2}{5} p^2$), giving:
$$\ln |\mathcal{V}| \ge (0.531 N - 1)\ln 2 \ge 0.119\, p^2, \qquad d_H(S_u, S_v) \ge r + 1 > \frac{N}{10} \ge \frac{p^2}{25} \quad (u \ne v),$$
and hence pairwise squared Frobenius separation
$$\|S_u - S_v\|_F^2 = 8\, d_H(S_u, S_v) \ge \frac{8}{25}\, p^2 \qquad (\forall u \ne v \in \mathcal{V}).$$

### Step 3: Alternatives in $\mathcal{C}[m, M]$ and KL divergence bound
Set $\mu = \frac{m + M}{2}$, $\Delta = \frac{M - m}{2} > 0$, and $\Omega_v = \mu I_p + a S_v$ for $v \in \mathcal{V}$ and $a > 0$. Since $\|S_v\|_{\text{op}} \le 8\sqrt{p}$, $\Omega_v \in \mathcal{C}[m, M]$ whenever $a \le \frac{\Delta}{8\sqrt{p}} = \frac{M-m}{16\sqrt{p}}$.

For a single task $(X, y)$, $y \mid X \sim \mathcal{N}(0, \Sigma_v(X))$ with $\Sigma_v(X) = \frac{1}{p} X \Omega_v X^T + \sigma^2 I_n$. By conditioning on $X$:
$$\operatorname{KL}(P_{\Omega_u} \| P_{\Omega_v}) = \mathbb{E}_X\left[\frac{1}{2}\big(\operatorname{tr}(E) - \ln\det(I_n + E)\big)\right], \qquad E := \Sigma_v^{-1/2}(\Sigma_u - \Sigma_v)\Sigma_v^{-1/2}.$$
1. **Spectral control of $E$:** Because $\Omega_v \succeq \mu I_p - a(8\sqrt{p}) I_p$, imposing the slightly tighter cap $a \le \frac{\min(M - m,\, \mu)}{16\sqrt{p}} =: \frac{c_{\mathrm{eig}}}{\sqrt{p}}$ guarantees $\Omega_v \succeq \frac{\mu}{2} I_p$ (in fact $\Omega_v \succeq \max(m, \mu/2) I_p$), hence $\Sigma_v(X) \succeq \frac{\mu}{2p} X X^T$, which implies $\|\Sigma_v^{-1/2} X\|_{\text{op}}^2 \le \frac{2p}{\mu}$ deterministically for every $X$. Therefore,
   $$\|E\|_{\text{op}} = \frac{a}{p}\|\Sigma_v^{-1/2} X (S_u - S_v) X^T \Sigma_v^{-1/2}\|_{\text{op}} \le \frac{a}{p} \cdot \frac{2p}{\mu} \cdot 16\sqrt{p} = \frac{32 a \sqrt{p}}{\mu}.$$
   If $a \le \frac{\mu}{64 \sqrt{p}}$, then $\|E\|_{\text{op}} \le \frac{1}{2}$ everywhere, so every eigenvalue $\lambda_k(E) \ge -\frac{1}{2}$ and the scalar inequality $x - \ln(1+x) \le x^2$ ($x \ge -1/2$) gives $\operatorname{tr}(E) - \ln\det(I_n + E) \le \operatorname{tr}(E^2)$.
2. **Exact second-moment expectation over $X$:** Since $\Sigma_v(X) \succeq \sigma^2 I_n$, $\Sigma_v^{-1} \preceq \sigma^{-2} I_n$, so
   $$\operatorname{tr}(E^2) \le \frac{1}{\sigma^4}\|\Sigma_u - \Sigma_v\|_F^2 = \frac{a^2}{p^2 \sigma^4}\|X(S_u - S_v)X^T\|_F^2.$$
   Writing $\Delta S = S_u - S_v$, which is symmetric with **zero diagonal** ($\operatorname{tr}(\Delta S) = 0$):
   $$\mathbb{E}_X\big[\|X\,\Delta S\,X^T\|_F^2\big] = \sum_{i=1}^n \mathbb{E}\big[(x_i^T \Delta S x_i)^2\big] + \sum_{i \ne j} \mathbb{E}\big[(x_i^T \Delta S x_j)^2\big] = n \cdot 2\|\Delta S\|_F^2 + n(n-1)\|\Delta S\|_F^2 = n(n+1)\|\Delta S\|_F^2.$$
   Because $|\Delta S_{ab}| \le 2$ for $a \ne b$ and $\Delta S_{aa} = 0$, $\|\Delta S\|_F^2 \le 4 p(p-1) \le 4 p^2$.

Combining (1) and (2) and tensorizing across $L$ independent tasks:
$$\operatorname{KL}(P_{\Omega_u}^{\otimes L} \| P_{\Omega_v}^{\otimes L}) \le \frac{L}{2\sigma^4} \cdot \frac{a^2}{p^2} \cdot n(n+1) \|\Delta S\|_F^2 \le \frac{2}{\sigma^4} L \left[\frac{n(n+1)}{p^2}\right] a^2 p^2 = \frac{2}{\sigma^4} L n(n+1) a^2.$$

### Step 4: Fano's inequality and resulting lower bound
Choose
$$a^2 = \min\!\left\{\frac{c_0^2}{p},\; \frac{0.119\,\sigma^4}{8}\,\frac{p^2}{L n(n+1)}\right\}, \qquad c_0 := \min\!\left\{\frac{M - m}{16},\; \frac{\mu}{64}\right\} > 0.$$
For $p \ge 5$, $\ln |\mathcal{V}| \ge 0.119 p^2 \ge 2.975$, so $\frac{\ln 2}{\ln |\mathcal{V}|} \le 0.233$ and $\frac{\max_{u \ne v} \operatorname{KL}}{\ln |\mathcal{V}|} \le \frac{1}{4}$. By Fano's inequality:
$$\inf_{\widehat{\Omega}} \sup_{\Omega \in \mathcal{C}[m,M]} \mathbb{E}\|\widehat{\Omega} - \Omega\|_F^2 \ge \frac{1}{4}\left(1 - \frac{1}{4} - 0.233\right) \cdot \frac{8}{25} p^2 a^2 \ge c(m, M, \sigma^2)\,\min\!\left\{p,\; \frac{p^4}{L n (n+1)}\right\}.$$

### Audit of Gaps and Restrictions
> [!WARNING]
> **Explicit Audit of Unverified Manuscript Items and Proof Restrictions:**
> 1. **Manuscript-specific claims could not be verified:** Because the draft manuscript is absent from the repository, we could not inspect the draft's exact "constant cap" lower bound, its "projection/KL lemma" (random row-space visibility on zero-diagonal perturbations), or whether its KL proof avoids the spectral-dominance condition $\|E\|_{\text{op}} \le 1/2$ used above.
> 2. **Dimension restriction $p \ge 5$:** The $p^2$-packing Fano bound requires $\binom{p}{2} \ge 10$ ($p \ge 5$) so that $r = \lfloor N/10 \rfloor \ge 1$ and $\ln|\mathcal{V}| \ge c p^2 > 2\ln 2$. For $p=1$ there are no off-diagonal entries (zero-diagonal sign perturbations vanish; a diagonal 2-point test gives $\min\{1, 1/[L n(n+1)]\}$). For $p \in \{2,3,4\}$, a 2-point Le Cam test gives $\min\{1, 1/[L n(n+1)]\} \asymp_p \min\{p, p^4/[L n(n+1)]\}$ with $p$-dependent constants, so the full range $p \ge 2$ holds if $p \in \{2,3,4\}$ is handled separately.
> 3. **Constant dependence on $m, M, \sigma^2$:** In the lower bound, $c_0 = \min\{(M-m)/16, (m+M)/128\}$ requires $M > m$ (and remains positive even as $m \to 0^+$ if $M > 0$), while $C_{\mathrm{KL}} = 2/\sigma^4$ degrades if $\sigma^2 \ll M n/p$ (when $\Sigma_v \gg \sigma^2 I_n$ in the signal subspace, the true KL is smaller than $\frac{2}{\sigma^4} L n(n+1) a^2$, leaving a constant-factor gap in $\sigma^2$ vs $M$).
> 4. **Upper vs. lower bound $(n/p)$-aspect-ratio gap:** Theorem 1 proves $\le C(M,\sigma^2)\frac{p^4}{L n(n+1)}$ uniformly over $1 \le n \le p$ by bounding $\mathbb{E}\|X\|_{\text{op}}^8 \le C_8 p^4$ (which hides a factor growing with $(1 + \sqrt{n/p})^8$). Thus while both upper and lower bounds match in $(L, n, p)$ up to $(m, M, \sigma^2)$-dependent constants for $p \ge 5$, the upper bound does not capture how the constant varies with $n/p \in (0, 1]$.

---

## 3. Connection to Empirical Results and Related Literature

### Summary of Measured Results (`experiment_gaussian_moments_results.csv` and Logs)
Across the 12 configurations (`seeds 0–19`, `240` joined trials in [experiment_gaussian_moments_results.csv](file:///Users/reyanshsankhyan/Documents/hypercovariance/experiment_gaussian_moments_results.csv)):

1. **Exact $1/L$ law holds cleanly (`p=12, n=6, L in {2500, 5000, 10000, 20000}`):**
   - GM mean squared error drops from `1.740388` (`L=2500`) to `0.220264` (`L=20000`), with normalized error $L n(n+1)\,\mathrm{MSE}/p^4$ nearly constant in `[8.8127, 9.1672]` (`1.040x` spread) and empirical log-log slope **`-0.9927`** (Plain LS `-1.0028`, Reweighted LS `-0.9844`), directly confirming Theorem 1's exact $1/L$ variance law.
2. **Error comparison vs. Plain LS and Reweighted LS:**
   - **Plain LS:** GM is consistently `1.06x–1.15x` of Plain LS MSE across all 12 settings (closest at `p=12, n=12`: `0.083488` vs `0.078662`, `1.06x`; and `p=24, n=6`: `2.416910` vs `2.263577`, `1.07x`).
   - **Reweighted LS:** Reweighted LS outperforms GM across every configuration (`GM / RW` = `1.25x–1.70x`; e.g. `1.70x` at `p=8, n=6`, `1.51x–1.55x` at `p=12, n=6..12`, `1.25x` at `p=24, n=6`).
3. **Normalized error drift with $n/p$:**
   - Varying `n in {2,3,4,6,8,12}` at `p=12, L=20000` gives GM log-log slope **`-0.8334`** vs $n(n+1)$ (normalized error rises `7.3378 -> 12.5619`, `1.712x`).
   - Varying `p in {8,12,16,24}` at `n=6, L=20000` gives GM log-log slope **`+3.3558`** vs $p$ (normalized error falls `12.6139 -> 6.1192`, `2.061x`).
   - This matches the $n/p$-dependence noted in the proof audit: as $n/p$ grows, $\mathbb{E}\|X\|_{\text{op}}$ grows like $\sqrt{p} + \sqrt{n} = \sqrt{p}(1 + \sqrt{n/p})$, increasing the signal-covariance variance term $\frac{M^2}{p^2}\mathbb{E}\|X\|_{\text{op}}^8$ in Theorem 1.
4. **Runtime advantage:**
   - Across all 240 trials, `experiment_gaussian_moments.py` took **`0.344 s`** for GM estimation (`1.789 s` simulation, `2.158 s` end-to-end).
   - By comparison, `experiment_scaling.py` took **`119.55 s`** total on the exact same 240 trials (`43.71 s` for 19 trials + `2.23 s` for seed 0 at `p=24, n=6, L=20000`), making GM estimation over **300x faster** than fitting Plain LS + Reweighted LS.
5. **Theory vs. empirical scope:**
   - Theorem 1 establishes a complete, non-asymptotic $O(p^4 / [L n (n+1)])$ upper bound **for the closed-form $\widehat{\Omega}_{\mathrm{GM}}$ estimator**.
   - By contrast, the empirical comparison between estimators shows that **$\widehat{\Omega}_{\mathrm{GM}}$ has `25%–70%` (`24.9%–70.3%`) higher MSE than one-step Reweighted LS**—equivalently, **one-step Reweighted LS has `20%–41%` (`20.0%–41.3%`) lower MSE than $\widehat{\Omega}_{\mathrm{GM}}$**—and we have not proved a corresponding upper bound for Plain LS or Reweighted LS here.

### Comparison to Compressive Covariance Debiasing (AKS & Pourkamali-Anaraki)
- **Azizyan, Krishnamurthy, and Singh (`arXiv:1506.00898`, Proposition 1):** Computes the expectation of a preliminary compressive back-projection covariance estimator under noiseless random projections $y_t = \Phi_t x_t$, showing $\mathbb{E}[\widehat{\Sigma}_1]$ mixes $\Sigma$ with $\operatorname{tr}(\Sigma) I_d$ and inverting that linear map to obtain an unbiased closed-form estimator.
- **Pourkamali-Anaraki (`arXiv:1512.08887`, *"Estimation of the sample covariance matrix from compressive measurements"*, cf. Eqs. (2)–(8) in the Gaussian noiseless case):** Formulates noiseless compressive projections $Y = \Phi X$ (or $\mathbf{R}_i^T \mathbf{x}_i$) of uncompressed sample covariance $\mathbf{C}_n$ via i.i.d. zero-mean random projection matrices with excess kurtosis $\kappa$. Based on the arXiv text summaries of that work *(note: the full PDF was not inspected locally to verify exact equation-by-equation numbering)*, the expected trace and covariance bias formulas introduce both a diagonal term (proportional to $\kappa$, which **vanishes in the Gaussian case $\kappa = 0$**) and an isotropic trace term with factor $\frac{m + 1 + \kappa + p}{m + 1}$ (which for Gaussian projections with $\kappa = 0$ and $m$ projections reduces to $\frac{p + m + 1}{m + 1}$, matching our $p + n + 1$ trace-correction denominator when $m = n$), leading to the pure trace-subtracted unbiased estimator $\widehat{\mathbf{C}}_n - \alpha_2 \operatorname{tr}(\widehat{\mathbf{C}}_n) I_p$.

**Attribution and What the Noisy Minimax Theorem Adds:**
- **Existing credit:** The closed-form algebraic trace-debiasing step—inverting the isotropic map $A \mapsto c_1 A + c_2 \operatorname{tr}(A) I_p$ by subtracting a scalar multiple of $\operatorname{tr}(\bar{T}) I_p$—is the established Gaussian compressive covariance debiasing mechanism of Azizyan, Krishnamurthy, and Singh (`arXiv:1506.00898`) and Pourkamali-Anaraki (`arXiv:1512.08887`, Gaussian $\kappa = 0$ case), and should not be claimed as novel.
- **What our noisy minimax analysis adds:**
  1. **Additive observation noise ($\sigma^2 I_n$):** Adapts the estimator to noisy meta-learning linear regression $y_\ell = X_\ell \beta_\ell + \epsilon_\ell$ via the $-\sigma^2 X_\ell^T X_\ell$ debiasing term and tracks the $\sigma^4$ noise-variance contribution in $\mathbb{E}\|T_\ell\|_F^2$.
  2. **Non-asymptotic risk bound under $\Omega / p$ scaling:** Proves the finite-sample Frobenius risk upper bound $C(M, \sigma^2)\,\frac{p^4}{L n (n+1)}$ (and exact $1/L$ variance scaling) for $\Omega \in \mathcal{C}[m, M]$, together with the adaptive $\min\{p,\, p^4/[L n(n+1)]\}$ selection rule using the constant midpoint estimator.
  3. **Matching minimax lower bound:** Combines the zero-diagonal sign-matrix packing and Gaussian KL tensorization to establish the matching $\Omega\!\big(\min\{p,\, p^4/[L n(n+1)]\}\big)$ lower bound in the noisy regression model for $p \ge 5$.

---

## 4. Extension to Heterogeneous Task Sizes ($1 \le n_\ell \le p$)

### Model and Weighted Estimator
Suppose task $\ell \in \{1, \dots, L\}$ has a **deterministic, known** observation count $n_\ell \in \{1, \dots, p\}$, with $X_\ell \in \mathbb{R}^{n_\ell \times p}$ i.i.d. $\mathcal{N}(0, 1)$, $\beta_\ell \sim \mathcal{N}(0, \Omega/p)$, $\epsilon_\ell \sim \mathcal{N}(0, \sigma^2 I_{n_\ell})$, and $y_\ell = X_\ell \beta_\ell + \epsilon_\ell$ independently across tasks. Define
$$q_\ell := n_\ell (n_\ell + 1), \qquad Q := \sum_{\ell=1}^L q_\ell, \qquad T_\ell := X_\ell^T\big(y_\ell y_\ell^T - \sigma^2 I_{n_\ell}\big) X_\ell.$$
Applying the per-task inverse map $\mathcal{M}_{n_\ell}^{-1}$ using task $\ell$'s own $n_\ell$ yields the unbiased per-task estimate
$$U_\ell := \mathcal{M}_{n_\ell}^{-1}(T_\ell) = \frac{p}{q_\ell}\left(T_\ell - \frac{\operatorname{tr}(T_\ell)}{p + n_\ell + 1} I_p\right), \qquad \mathbb{E}[U_\ell] = \Omega.$$
The $q_\ell$-weighted estimator is
$$\widehat{\Omega}_q := \frac{\sum_{\ell=1}^L q_\ell U_\ell}{\sum_{\ell=1}^L q_\ell} = \frac{p}{Q} \sum_{\ell=1}^L \left(T_\ell - \frac{\operatorname{tr}(T_\ell)}{p + n_\ell + 1} I_p\right).$$
When all tasks have the same size $n_\ell \equiv n$, $Q = L n(n+1)$ and $\widehat{\Omega}_q$ reduces algebraically to $\widehat{\Omega}_{\mathrm{GM}}$.

### Theorem 2 (Upper and Lower Bounds for Heterogeneous Task Sizes)
1. **Upper bound for $\widehat{\Omega}_q$:** For any deterministic schedule $(n_1, \dots, n_L)$ with $1 \le n_\ell \le p$ and all $\Omega \in \mathcal{C}[m, M]$,
   $$\mathbb{E}\|\widehat{\Omega}_q - \Omega\|_F^2 \le C(M, \sigma^2)\, \frac{p^4}{\sum_{\ell=1}^L q_\ell},$$
   with the exact same constant $C(M, \sigma^2) = 12 C_8 M^2 + 14 C_4 \sigma^4$ as Theorem 1.
2. **Matching minimax lower bound ($p \ge 5$):** For any deterministic schedule $(n_1, \dots, n_L)$ with $n_\ell \ge 1$ and $p \ge 5$,
   $$\inf_{\widehat{\Omega}} \sup_{\Omega \in \mathcal{C}[m, M]} \mathbb{E}\|\widehat{\Omega} - \Omega\|_F^2 \ge c(m, M, \sigma^2)\,\min\!\left\{p,\; \frac{p^4}{\sum_{\ell=1}^L q_\ell}\right\}.$$

### Proof of Theorem 2

#### Upper bound
Since $q_\ell$ are deterministic and $\mathbb{E}[U_\ell] = \Omega$ for every $\ell$, $\mathbb{E}[\widehat{\Omega}_q] = \Omega$. By mutual independence across tasks:
$$\mathbb{E}\|\widehat{\Omega}_q - \Omega\|_F^2 = \frac{1}{Q^2} \sum_{\ell=1}^L q_\ell^2\,\mathbb{E}\|U_\ell - \Omega\|_F^2.$$
Applying Theorem 1 (Steps 3–4) to a single task with $n = n_\ell \in [1, p]$ gives $\|\mathcal{M}_{n_\ell}^{-1}\|_{F \to F} = \frac{p}{q_\ell}$ and $\mathbb{E}\|T_\ell\|_F^2 \le C(M, \sigma^2) n_\ell^2 p^2$, so
$$\mathbb{E}\|U_\ell - \Omega\|_F^2 \le \frac{p^2}{q_\ell^2}\cdot C(M, \sigma^2) n_\ell^2 p^2 = C(M, \sigma^2)\,\frac{n_\ell^2 p^4}{q_\ell^2}.$$
Substituting this into the variance sum and noting that $n_\ell \ge 1$ implies $n_\ell^2 \le n_\ell(n_\ell + 1) = q_\ell$:
$$\mathbb{E}\|\widehat{\Omega}_q - \Omega\|_F^2 \le \frac{1}{Q^2} \sum_{\ell=1}^L q_\ell^2 \cdot C(M, \sigma^2)\,\frac{n_\ell^2 p^4}{q_\ell^2} = C(M, \sigma^2)\,\frac{p^4}{Q^2} \sum_{\ell=1}^L n_\ell^2 \le C(M, \sigma^2)\,\frac{p^4}{Q^2} \sum_{\ell=1}^L q_\ell = C(M, \sigma^2)\,\frac{p^4}{\sum_{\ell=1}^L q_\ell}.$$
By contrast, the uniform average $\widehat{\Omega}_{\mathrm{unif}} = \frac{1}{L}\sum_{\ell=1}^L U_\ell$ has risk bounded by $\frac{C(M,\sigma^2) p^4}{L^2} \sum_{\ell=1}^L \frac{1}{(n_\ell+1)^2}$, which can exceed $\frac{C(M,\sigma^2)p^4}{\sum_\ell q_\ell}$ by up to a factor of $\frac{(\sum_\ell q_\ell)(\sum_\ell (n_\ell+1)^{-2})}{L^2}$ when task sizes are heterogeneous (e.g., many small-$n_\ell$ tasks mixed with large-$n_\ell$ tasks).

#### Lower bound
Keep the exact packing $\mathcal{V} \subset \mathcal{G}$ of zero-diagonal sign matrices and alternatives $\Omega_v = \mu I_p + a S_v \in \mathcal{C}[m, M]$ from Section 2 ($p \ge 5$, $\ln|\mathcal{V}| \ge 0.119 p^2$, $\|S_u - S_v\|_F^2 \ge \frac{8}{25} p^2$, $a \le \frac{c_0}{\sqrt{p}}$). For task $\ell$ with $n_\ell$ observations, Section 2 Step 3 yields
$$\operatorname{KL}\big(P_{\Omega_u}^{(\ell)} \,\|\, P_{\Omega_v}^{(\ell)}\big) \le \frac{2}{\sigma^4} n_\ell(n_\ell + 1) a^2 = \frac{2}{\sigma^4} q_\ell a^2.$$
Because the $L$ tasks are independent (though non-identically distributed across varying $n_\ell$), the joint product measures $P_{\Omega_v}^{\otimes L} := \bigotimes_{\ell=1}^L P_{\Omega_v}^{(\ell)}$ satisfy KL additivity:
$$\operatorname{KL}\!\left(\bigotimes_{\ell=1}^L P_{\Omega_u}^{(\ell)} \,\middle\|\, \bigotimes_{\ell=1}^L P_{\Omega_v}^{(\ell)}\right) = \sum_{\ell=1}^L \operatorname{KL}\big(P_{\Omega_u}^{(\ell)} \,\|\, P_{\Omega_v}^{(\ell)}\big) \le \frac{2}{\sigma^4}\left(\sum_{\ell=1}^L q_\ell\right) a^2.$$
Choosing $a^2 = \min\!\big\{\frac{c_0^2}{p},\; \frac{0.119\,\sigma^4}{8}\,\frac{p^2}{\sum_{\ell=1}^L q_\ell}\big\}$ in Fano's inequality yields $\inf_{\widehat{\Omega}}\sup_{\Omega \in \mathcal{C}[m,M]} \mathbb{E}\|\widehat{\Omega}-\Omega\|_F^2 \ge c(m,M,\sigma^2)\,\min\!\big\{p,\, \frac{p^4}{\sum_{\ell=1}^L q_\ell}\big\}$.

### Audit of Heterogeneous-Setting Gaps
1. **Deterministic & independent $n_\ell$ requirement:** Both unbiasedness of $\widehat{\Omega}_q$ and KL additivity rely on $(n_1,\dots,n_L)$ being deterministic (or conditionally independent of $(X_\ell, \beta_\ell, \epsilon_\ell)$). Random, outcome-dependent task stopping times would break both steps.
2. **Why $q_\ell$-weighting is rate-optimal, not necessarily exact minimum-variance:** In Theorem 1, the per-task variance bound is $\frac{C(M,\sigma^2) p^4}{(n_\ell + 1)^2}$, whereas exact inverse-variance weighting over the upper bound would use $w_\ell \propto (n_\ell + 1)^2$ rather than $q_\ell = n_\ell(n_\ell+1)$ (they differ by at most a factor of $2$ in the upper bound since $\frac{q_\ell}{2} \le n_\ell^2 \le q_\ell$). Moreover, because the true normalized per-task variance grows with $n_\ell / p$ (seen empirically as $7.34$ at $n=2$ vs $10.19$ at $n=8$ for $p=12$), schedules with identical $L$ and $\sum q_\ell$ are predicted to share the same $O(p^4/\sum q_\ell)$ scaling, **not** identical finite-sample MSE.
3. **Inherited restrictions:** $p \ge 5$ for the $p^2$-packing Fano bound, $1 \le n_\ell \le p$ for the $\mathbb{E}\|X_\ell\|_{\text{op}}^k \le C_k p^{k/2}$ upper bound, and the $(m, M, \sigma^2)$ constant dependencies noted in Section 2.
4. **Empirical note on the small-budget threshold ($L=220$):** In `experiment_heterogeneous_tasks.py` at $L=220$, the total information is $Q = 9240$, which already exceeds $p^3 = 1728$, yet the raw unclipped estimators (`21.24–57.25`) still lost to the identity baseline (`2.43`). That is consistent with Theorem 1 Step 5 because the switching boundary $Q \asymp \frac{4 C(M,\sigma^2)}{(M-m)^2} p^3$ carries a $(m, M, \sigma^2)$-dependent prefactor rather than unit constant $1$; the heterogeneous experiment illustrated the small-$Q$ trade-off without identifying a universal switching threshold.

---

## 5. Unknown Heterogeneous Task Noise Variances ($\sigma_\ell^2$)

### Model and Noise-Oblivious Estimator
Keep independent tasks with $X_\ell \in \mathbb{R}^{n_\ell \times p}$ i.i.d. $\mathcal{N}(0, 1)$, $\beta_\ell \sim \mathcal{N}(0, \Omega/p)$, known deterministic $1 \le n_\ell \le p$, and $\Omega \in \mathcal{C}[m, M]$ ($0 < m < M$). Now allow task-specific, unknown deterministic noise variances
$$\epsilon_\ell \sim \mathcal{N}(0, \sigma_\ell^2 I_{n_\ell}), \qquad 0 \le \sigma_\ell^2 \le \bar{\sigma}^2,$$
uniformly bounded by a fixed constant $\bar{\sigma}^2 > 0$. Set $q_\ell = n_\ell(n_\ell + 1)$, $Q = \sum_{\ell=1}^L q_\ell$, $\mu := \frac{\operatorname{tr}(\Omega)}{p}$, and $\Omega_{\mathrm{tf}} := \Omega - \mu I_p$.

For each task $\ell$, compute $s_\ell = X_\ell^T y_\ell$, $S_\ell = s_\ell s_\ell^T$, and
$$S_{\ell,\mathrm{tf}} := S_\ell - \frac{\operatorname{tr}(S_\ell)}{p} I_p, \qquad v_\ell := \|s_\ell\|_2^2 - p\,\|y_\ell\|_2^2.$$
The unknown-noise estimator is
$$\widehat{\Omega}_{\mathrm{unk}} := \frac{p}{Q}\sum_{\ell=1}^L S_{\ell,\mathrm{tf}} + \left(\frac{\sum_{\ell=1}^L v_\ell}{Q}\right) I_p,$$
and its $[m, M]$-clipped version is $\widehat{\Omega}_{\mathrm{unk,clip}} := \Pi_{\mathcal{C}[m,M]}(\widehat{\Omega}_{\mathrm{unk}})$. Neither uses $\{\sigma_\ell^2\}$ or $\operatorname{tr}(\Omega)$.

### Theorem 3 (Unknown Heterogeneous Noise Variances)
1. **Unbiasedness:** $\mathbb{E}[S_{\ell,\mathrm{tf}}] = \frac{q_\ell}{p} \Omega_{\mathrm{tf}}$ and $\mathbb{E}[v_\ell] = q_\ell \mu$ for every $\ell$, so $\mathbb{E}[\widehat{\Omega}_{\mathrm{unk}}] = \Omega$.
2. **Orthogonal risk decomposition and upper bound:** Even though $S_{\ell,\mathrm{tf}}$ and $v_\ell$ use the same data,
   $$\mathbb{E}\|\widehat{\Omega}_{\mathrm{unk}} - \Omega\|_F^2 = \underbrace{\mathbb{E}\left\|\frac{p}{Q}\sum_{\ell=1}^L S_{\ell,\mathrm{tf}} - \Omega_{\mathrm{tf}}\right\|_F^2}_{\le\, C_{\mathrm{tf}}(M,\bar{\sigma}^2)\,\frac{p^4}{Q}} + \underbrace{p\,\mathbb{E}\left(\frac{\sum_{\ell=1}^L v_\ell}{Q} - \mu\right)^2}_{\le\, C_v(M,\bar{\sigma}^2)\,\frac{p^3}{Q}} \le C'(M,\bar{\sigma}^2)\,\frac{p^4}{Q}.$$
3. **Clipped estimator rate and $O(p)$ cap:** Clipping eigenvalues of $\widehat{\Omega}_{\mathrm{unk}}$ to $[m, M]$ satisfies
   $$\mathbb{E}\|\widehat{\Omega}_{\mathrm{unk,clip}} - \Omega\|_F^2 \le \min\!\left\{(M - m)^2 p,\; C'(M, \bar{\sigma}^2)\,\frac{p^4}{Q}\right\} \le \tilde{C}(m, M, \bar{\sigma}^2)\,\min\!\left\{p,\; \frac{p^4}{Q}\right\}.$$
4. **Matching minimax lower bound ($p \ge 5$):** Restricting nature to the sub-model $\sigma_\ell^2 \equiv \bar{\sigma}^2 > 0$ yields
   $$\inf_{\widehat{\Omega}} \sup_{\substack{\Omega \in \mathcal{C}[m,M] \\ 0 \le \sigma_\ell^2 \le \bar{\sigma}^2}} \mathbb{E}\|\widehat{\Omega} - \Omega\|_F^2 \ge c(m, M, \bar{\sigma}^2)\,\min\!\left\{p,\; \frac{p^4}{Q}\right\}.$$

### Proof of Theorem 3

#### Step 1: Unbiasedness of $S_{\ell,\mathrm{tf}}$ and $v_\ell$
Conditioned on $X_\ell$, $\mathbb{E}[y_\ell y_\ell^T \mid X_\ell] = \frac{1}{p} X_\ell \Omega X_\ell^T + \sigma_\ell^2 I_{n_\ell}$. Using Theorem 1 Step 1 and $\mathbb{E}[X_\ell^T X_\ell] = n_\ell I_p$:
$$\mathbb{E}[S_\ell] = \frac{1}{p}\mathbb{E}[X_\ell^T X_\ell \Omega X_\ell^T X_\ell] + \sigma_\ell^2 \mathbb{E}[X_\ell^T X_\ell] = \frac{q_\ell}{p}\Omega + \left(\frac{n_\ell \operatorname{tr}(\Omega)}{p} + n_\ell \sigma_\ell^2\right) I_p.$$
Writing $\Omega = \Omega_{\mathrm{tf}} + \mu I_p$ and applying the linear trace-free projection $\Pi_{\mathrm{tf}}(A) = A - \frac{\operatorname{tr}(A)}{p}I_p$ (which fixes $\Omega_{\mathrm{tf}}$ and annihilates $I_p$) eliminates both $\mu I_p$ and the unknown $\sigma_\ell^2 I_p$:
$$\mathbb{E}[S_{\ell,\mathrm{tf}}] = \Pi_{\mathrm{tf}}(\mathbb{E}[S_\ell]) = \frac{q_\ell}{p}\Omega_{\mathrm{tf}}.$$
For $v_\ell$, taking the trace of $\mathbb{E}[S_\ell]$ gives $\mathbb{E}[\|s_\ell\|_2^2] = q_\ell \mu + n_\ell p \mu + n_\ell p \sigma_\ell^2$, while $\mathbb{E}[\|y_\ell\|_2^2] = \mathbb{E}\big[\frac{1}{p}\operatorname{tr}(\Omega X_\ell^T X_\ell) + n_\ell \sigma_\ell^2\big] = n_\ell \mu + n_\ell \sigma_\ell^2$. Multiplying by $p$ and subtracting yields
$$\mathbb{E}[v_\ell] = \mathbb{E}[\|s_\ell\|_2^2] - p\,\mathbb{E}[\|y_\ell\|_2^2] = q_\ell \mu.$$
Hence $\mathbb{E}[\widehat{\Omega}_{\mathrm{unk}}] = \frac{p}{Q}\sum_\ell \frac{q_\ell}{p}\Omega_{\mathrm{tf}} + \frac{\sum_\ell q_\ell \mu}{Q} I_p = \Omega_{\mathrm{tf}} + \mu I_p = \Omega$.

#### Step 2: Orthogonal decomposition (despite shared data)
Decompose $\widehat{\Omega}_{\mathrm{unk}} - \Omega = \Delta_{\mathrm{tf}} + \delta_{\mathrm{id}} I_p$, where
$$\Delta_{\mathrm{tf}} := \frac{p}{Q}\sum_{\ell=1}^L S_{\ell,\mathrm{tf}} - \Omega_{\mathrm{tf}} \in \mathcal{H}_0, \qquad \delta_{\mathrm{id}} := \frac{\sum_{\ell=1}^L v_\ell}{Q} - \mu \in \mathbb{R}.$$
Because $\operatorname{tr}(\Delta_{\mathrm{tf}}) = 0$ deterministically on every realization, $\langle \Delta_{\mathrm{tf}},\, \delta_{\mathrm{id}} I_p \rangle_F = \delta_{\mathrm{id}} \operatorname{tr}(\Delta_{\mathrm{tf}}) = 0$ identically. By Pythagoras' theorem pointwise and linearity of expectation (no independence between $\Delta_{\mathrm{tf}}$ and $\delta_{\mathrm{id}}$ is needed):
$$\mathbb{E}\|\widehat{\Omega}_{\mathrm{unk}} - \Omega\|_F^2 = \mathbb{E}\|\Delta_{\mathrm{tf}}\|_F^2 + p\,\mathbb{E}[\delta_{\mathrm{id}}^2].$$
Since tasks are independent and $\mathbb{E}[S_{\ell,\mathrm{tf}}] = \frac{q_\ell}{p}\Omega_{\mathrm{tf}}$, $\mathbb{E}[v_\ell] = q_\ell \mu$, and $\|S_{\ell,\mathrm{tf}}\|_F^2 \le \|S_\ell\|_F^2$:
$$\mathbb{E}\|\Delta_{\mathrm{tf}}\|_F^2 = \frac{p^2}{Q^2}\sum_{\ell=1}^L \mathbb{E}\left\|S_{\ell,\mathrm{tf}} - \frac{q_\ell}{p}\Omega_{\mathrm{tf}}\right\|_F^2 \le \frac{p^2}{Q^2}\sum_{\ell=1}^L \mathbb{E}\|S_\ell\|_F^2, \qquad p\,\mathbb{E}[\delta_{\mathrm{id}}^2] = \frac{p}{Q^2}\sum_{\ell=1}^L \operatorname{Var}(v_\ell) \le \frac{p}{Q^2}\sum_{\ell=1}^L \mathbb{E}[v_\ell^2].$$

#### Step 3: Moment bounds $\mathbb{E}\|S_\ell\|_F^2 \le C n_\ell^2 p^2$ and $\mathbb{E}[v_\ell^2] \le C n_\ell^2 p^2$
- **Bound on $\mathbb{E}\|S_\ell\|_F^2 = \mathbb{E}\|s_\ell\|_2^4$:** Conditional on $X_\ell$, $s_\ell \sim \mathcal{N}(0, \Sigma_s(X_\ell))$ with $\operatorname{rank}(\Sigma_s) \le n_\ell$ and $\|\Sigma_s\|_{\text{op}} \le \frac{M}{p}\|X_\ell\|_{\text{op}}^4 + \bar{\sigma}^2 \|X_\ell\|_{\text{op}}^2$ (using $\sigma_\ell^2 \le \bar{\sigma}^2$). Exactly as in Theorem 1 Step 4, $\mathbb{E}[\|s_\ell\|_2^4 \mid X_\ell] \le 3n_\ell^2 \|\Sigma_s\|_{\text{op}}^2$ and $\mathbb{E}\|X_\ell\|_{\text{op}}^k \le C_k p^{k/2}$ ($1 \le n_\ell \le p$) give
  $$\mathbb{E}\|S_\ell\|_F^2 \le 6(C_8 M^2 + C_4 \bar{\sigma}^4)\, n_\ell^2 p^2.$$
  Using $n_\ell^2 \le q_\ell$ yields $\mathbb{E}\|\Delta_{\mathrm{tf}}\|_F^2 \le 6(C_8 M^2 + C_4 \bar{\sigma}^4)\,\frac{p^4}{Q^2}\sum_\ell q_\ell = O(p^4/Q)$.
- **Bound on $\mathbb{E}[v_\ell^2]$:** Since $v_\ell^2 \le 2\|s_\ell\|_2^4 + 2p^2\|y_\ell\|_2^4$, condition on $X_\ell$ for $y_\ell \sim \mathcal{N}(0, \Sigma_y(X_\ell))$ in $\mathbb{R}^{n_\ell}$, where $\Sigma_y = \frac{1}{p}X_\ell \Omega X_\ell^T + \sigma_\ell^2 I_{n_\ell}$ has rank $\le n_\ell$ and $\|\Sigma_y\|_{\text{op}} \le \frac{M}{p}\|X_\ell\|_{\text{op}}^2 + \bar{\sigma}^2$. By the Gaussian fourth-moment identity:
  $$\mathbb{E}[\|y_\ell\|_2^4 \mid X_\ell] = (\operatorname{tr}\Sigma_y)^2 + 2\|\Sigma_y\|_F^2 \le 3 n_\ell^2 \|\Sigma_y\|_{\text{op}}^2 \le 6 n_\ell^2\!\left(\frac{M^2}{p^2}\|X_\ell\|_{\text{op}}^4 + \bar{\sigma}^4\right).$$
  Taking expectation over $X_\ell$ with $\mathbb{E}\|X_\ell\|_{\text{op}}^4 \le C_4 p^2$ gives $\mathbb{E}\|y_\ell\|_2^4 \le 6(C_4 M^2 + \bar{\sigma}^4)\, n_\ell^2$, so
  $$\mathbb{E}[v_\ell^2] \le 2\mathbb{E}\|s_\ell\|_2^4 + 2p^2\mathbb{E}\|y_\ell\|_2^4 \le \big(12 C_8 M^2 + 12 C_4 M^2 + 12(C_4 + 1)\bar{\sigma}^4\big)\, n_\ell^2 p^2 =: C_v(M, \bar{\sigma}^2)\, n_\ell^2 p^2.$$
  Summing with $n_\ell^2 \le q_\ell$ yields $p\,\mathbb{E}[\delta_{\mathrm{id}}^2] \le C_v(M, \bar{\sigma}^2)\,\frac{p^3}{Q^2}\sum_\ell q_\ell = C_v(M, \bar{\sigma}^2)\,\frac{p^3}{Q}$.

#### Step 4: Eigenvalue clipping and matching lower bound
Because $\mathcal{C}[m, M]$ is closed and convex in $(\mathbb{S}^p, \|\cdot\|_F)$ and $\Omega \in \mathcal{C}[m, M]$, Euclidean projection $\widehat{\Omega}_{\mathrm{unk,clip}} = \Pi_{\mathcal{C}[m,M]}(\widehat{\Omega}_{\mathrm{unk}})$ (eigenvalue clipping to $[m, M]$) is non-expansive, so $\|\widehat{\Omega}_{\mathrm{unk,clip}} - \Omega\|_F^2 \le \|\widehat{\Omega}_{\mathrm{unk}} - \Omega\|_F^2$ pointwise (preserving the $O(p^4/Q)$ rate), while any two matrices in $\mathcal{C}[m, M]$ satisfy $\|\widehat{\Omega}_{\mathrm{unk,clip}} - \Omega\|_{\text{op}} \le M - m$ and hence $\|\widehat{\Omega}_{\mathrm{unk,clip}} - \Omega\|_F^2 \le (M - m)^2 p = O(p)$. Thus $\widehat{\Omega}_{\mathrm{unk,clip}}$ achieves $\min\{O(p), O(p^4/Q)\}$ without knowing $\{\sigma_\ell^2\}$ or using an explicit switching rule.

For the lower bound, restricting nature's allowed noise variances to the common positive value $\sigma_\ell^2 \equiv \bar{\sigma}^2 > 0$ only reduces the minimax supremum, so Theorem 2.2 directly gives $\ge c(m, M, \bar{\sigma}^2)\min\{p, p^4/Q\}$ for $p \ge 5$.

### Audit of Gaps and Comparison to Dicker (2014)
1. **Flagged gaps:**
   - The lower bound holds over the full class $\{0 \le \sigma_\ell^2 \le \bar{\sigma}^2\}$ by restricting to $\sigma_\ell^2 \equiv \bar{\sigma}^2 > 0$; if a model restricted $\sigma_\ell^2$ to vanish ($\bar{\sigma}^2 \to 0$), the $2/\bar{\sigma}^4$ KL step would break down.
   - Clipping $\widehat{\Omega}_{\mathrm{unk}}$ to $[m, M]$ preserves the rate without knowing $\{\sigma_\ell^2\}$, but still requires knowing $(m, M)$.
   - As in Theorems 1–2, $p \ge 5$ is needed for the $p^2$-packing Fano bound, $n_\ell \le p$ is used in $\mathbb{E}\|X_\ell\|_{\text{op}}^k \le C_k p^{k/2}$, and $q_\ell$-weighting ignores heteroscedastic $\sigma_\ell^4$ variance differences across tasks.
2. **Comparison to Dicker (*Biometrika*, 2014):** In *"Variance estimation in high-dimensional linear models"*, Dicker uses quadratic forms in $y$ and $X^T y$ (together with matrix traces) to separate signal strength from unknown residual variance $\sigma^2$ without sparsity assumptions. Our scalar statistic $v_\ell = \|X_\ell^T y_\ell\|_2^2 - p\|y_\ell\|_2^2$ relies on the same quadratic-form trace cancellation identity ($\mathbb{E}\|X_\ell^T y_\ell\|_2^2 - p\mathbb{E}\|y_\ell\|_2^2$ eliminates $n_\ell p \sigma_\ell^2$ to isolate $\operatorname{tr}(\Omega)/p$) and is not claimed as novel; what is specific here is pairing that scalar moment with the orthogonal trace-free matrix projection $S_{\ell,\mathrm{tf}}$ across $L$ heterogeneous tasks to achieve the $\min\{p, p^4/Q\}$ rate under unknown heterogeneous noise variances.

