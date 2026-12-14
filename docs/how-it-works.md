# How it works

This page summarizes minimax tilting (Botev, 2017) and how tiltax arranges it for `jit`, `vmap` and accelerators.
Two interactive pages show the same ideas visually:

- [Minimax tilting, visually](explainers/tilting.html): the sequential proposal, the tilt, the bound and why
  accept-reject is exact, for a truncated normal in two dimensions.
- [Under the hood](explainers/pipeline.html): from the call in your code to the setup and the tilted walk on the GPU.

![The three stages of tiltax: a one-off setup per problem, the blocked tilted walk, and exact accept-reject; probabilities use the same walk on lattice points.](figures/method.png)

## The sequential proposal

Let $X \sim N(m, \Sigma)$ be restricted to the box $l \le X \le u$. With the lower Cholesky factor $L$ of $\Sigma$
(in some order of the variables), $X = m + L Z$ with $Z \sim N(0, I)$, and the $k$-th constraint reads

$$
l_k - m_k \;\le\; \sum_{j < k} L_{kj} Z_j + L_{kk} Z_k \;\le\; u_k - m_k .
$$

Given $Z_1, \dots, Z_{k-1}$, it confines $Z_k$ to an interval $[\tilde l_k, \tilde u_k]$. Drawing the coordinates one
after another from normals truncated to these intervals gives a proposal that always satisfies the constraints (the
GHK proposal). Minimax tilting shifts each of these normals by a tilting parameter $\mu_k$: $Z_k$ is drawn from
$N(\mu_k, 1)$ truncated to $[\tilde l_k, \tilde u_k]$, with $\mu_d = 0$. The log likelihood ratio of the target
$N(0, I)$ restricted to the box against this proposal is

$$
\psi(z; \mu) = \sum_{k=1}^{d} \Big[ \tfrac12 \mu_k^2 - \mu_k z_k
  + \log\big( \Phi(\tilde u_k - \mu_k) - \Phi(\tilde l_k - \mu_k) \big) \Big],
$$

so that $P(l \le X \le u) = E[\exp \psi(Z; \mu)]$ for $Z$ drawn from the proposal, for any $\mu$.

## Minimax tilting

Botev chooses the tilt by the minimax problem $\min_\mu \max_z \psi(z; \mu)$, with $z$ over the constrained set. Its
saddle point $(z^*, \mu^*)$ solves $\nabla \psi = 0$, a system of $2(d - 1)$ equations, and its value
$\psi^* = \psi(z^*; \mu^*)$ bounds the likelihood ratio: $\psi(z; \mu^*) \le \psi^*$ for every feasible $z$. This gives:

- **Exact samples by accept-reject.** A proposal $Z$ is accepted with probability $\exp(\psi(Z; \mu^*) - \psi^*)$.
  Accepted proposals are exact iid draws, and the acceptance rate is $\alpha = P\, e^{-\psi^*}$.
- **An unbiased probability estimate.** $\hat P = \frac1n \sum_i \exp \psi(Z_i; \mu^*)$, with the deterministic upper
  bound $P \le e^{\psi^*}$ (`log_bound`).
- **Importance-weighted expectations.** The weights $w_i = \exp(\psi(Z_i; \mu^*) - \psi^*) \le 1$ give self-normalized
  estimates of $E[f(X)]$ from all proposals (`expectation`).

$P$ does not depend on the variable order, but $\psi^*$ does; the order is chosen while $\Sigma$ is factorized, by the
greedy rule of Gibson, Glasbey and Elston (1994) or by a search that minimizes $\psi^*$ (see
[Variable order](guide/ordering.md)).

## Static shapes

Botev's reference implementations draw the univariate truncated normals with rejection loops of random length and run
accept-reject until enough draws are accepted. tiltax restructures every stage so that all array shapes are fixed in
advance, which is what `jit`, `vmap` and accelerators need:

1. **Setup** (`create`, once per problem, $O(d^3)$). The reordering runs inside the Cholesky factorization with swaps
   and masks instead of dynamic slices. The saddle point is found by a damped Newton method with a fixed iteration cap
   (`max_iter`), started at the conditional means of the ordering rather than at zero, which converges on
   ill-conditioned covariances where the zero start fails. The result is a pytree of fixed-size arrays, so
   `jax.vmap(TruncatedMVN.create)` prepares many problems at once.
2. **Proposals** ($O(d^2)$ each). Every univariate draw is an exact inverse CDF evaluated in log space, so a proposal
   is a fixed, differentiable function of exactly $d$ uniforms, also far in the tails. The walk is blocked: rows
   within a block are drawn one after another, and earlier blocks enter through one matrix product per block, which
   moves most of the memory traffic into matrix multiplications. `backend="warp"` fuses each block into one NVIDIA Warp
   kernel.
3. **Exact samples** (`sample`). Proposals are drawn in rounds of fixed size inside an on-device `while_loop`; accepted
   ones are written into an output buffer of `n` rows by a prefix sum, until `n` are accepted or `max_rounds` is
   reached. Rows that were not filled stay NaN. This is why `n` must be a static Python int.
4. **Probabilities** (`log_normalizer`). The proposals are driven by randomly shifted rank-1 lattice points
   (Richtmyer generators with the tent transform, as in Botev's code) instead of iid uniforms; the spread of the
   estimates from 12 independent shifts gives the error bar.
5. **Gradients.** The estimator is unbiased for every order and tilt, so both are held fixed when differentiating, and
   derivatives flow through the factorization and the walk (see [Gradients](guide/gradients.md)).

## Extensions

- **Student-t** (`TruncatedMVT`, Botev and L'Ecuyer, 2015). $X = m + \sqrt{\nu}\, Z / R$ with $R \sim \chi_\nu$. The
  proposal draws $R$ from a tilted normal truncated to $R > 0$ and then $Z$ by the tilted walk with the bounds scaled
  by $R / \sqrt{\nu}$; the saddle point has $2d$ unknowns.
- **Linear constraints** (`LinearTruncatedMVN`). For $l \le A X \le u$ with $A$ of full row rank $m \le d$,
  $Y = A X$ is a box-truncated normal in $m$ dimensions, and $X$ given $Y$ is an unconstrained normal. Additional
  rows are checked by rejection (see [Linear constraints](guide/linear-constraints.md)).

## References

- Botev, Z. I. (2017). The normal law under linear restrictions: simulation and estimation via minimax tilting.
  *Journal of the Royal Statistical Society Series B*, 79(1), 125-148.
  [doi:10.1111/rssb.12162](https://doi.org/10.1111/rssb.12162)
- Botev, Z. I. and L'Ecuyer, P. (2015). Efficient probability estimation and simulation of the truncated multivariate
  Student-t distribution. *Proceedings of the 2015 Winter Simulation Conference*, 380-391.
  [doi:10.1109/WSC.2015.7408180](https://doi.org/10.1109/WSC.2015.7408180)
- Gibson, G. J., Glasbey, C. A. and Elston, D. A. (1994). Monte Carlo evaluation of multivariate normal integrals and
  sensitivity to variate ordering. In *Advances in Numerical Methods and Applications*, World Scientific.
- The report in the repository,
  [`docs/report/tiltax.pdf`](https://github.com/brunzema/tiltax/blob/main/docs/report/tiltax.pdf), describes the
  design and its evaluation in detail.
