# Changelog

All notable changes to tiltax. The project follows [semantic versioning](https://semver.org); before 1.0, minor
versions may change the API, and such changes are listed here.

## 0.1.0 (2026-12-14)

First public release, the JAX successor of [truncated-mvn-sampler](https://github.com/brunzema/truncated-mvn-sampler)
(`tiltax.compat.TruncatedMVN` is a drop-in replacement).

- Normal and Student-t distributions truncated to boxes (`TruncatedMVN`, `TruncatedMVT`), linear constraints
  (`LinearTruncatedMVN`, `LinearTruncatedMVT`), polytopes (`PolytopeTruncatedMVN`), order constraints
  (`OrderTruncatedMVN`), ellipsoids (`EllipsoidTruncatedMVN`) and unions of boxes or polytopes (`TruncatedUnion`).
- Mixtures (`TruncatedMixture`), normal scale mixtures (`TruncatedNormalScaleMixture`), and the unified skew-normal
  and skew-t (`UnifiedSkewNormal`, `UnifiedSkewT`).
- For each: exact iid samples, probability estimates with an error bar, and expectations, differentiable and running
  under `jit`, `vmap` and `grad` on CPUs and GPUs; `devices=` splits the work over several GPUs.
- `tiltax.models`: constraint builders for probit models, censored likelihoods and Gaussian-copula bounds.
- Optional NVIDIA Warp kernels for GPUs (`pip install "tiltax[warp]"`, `backend="warp"`).

Known issue: with `backend="warp"` on a CPU, draws more than about 7 standard deviations into a tail are wrong
(Warp's CPU `erfcinv`). The default backend never uses Warp on a CPU, and on GPUs it is correct.
