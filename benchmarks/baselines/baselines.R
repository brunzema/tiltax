# R baselines for benchmarks/bench_baselines.py: one job per call, specified and answered through JSON files.
#
#     Rscript benchmarks/baselines/baselines.R job.json out.json
#
# The problem is always Botev's equicorrelated orthant: X ~ N(0, (1 - rho) I + rho 11^T) truncated to X_i >= a, built
# here from (d, a, rho). Times are wall-clock seconds measured inside R around the call only, after a warm-up on a
# small problem, so R start-up, package loading and file I/O are excluded. Samples are written (float64, row-major
# n x d) only when the job names a file for them, after timing.

suppressPackageStartupMessages(library(jsonlite))

problem <- function(d, a, rho = 0.5) list(Sig = (1 - rho) * diag(d) + rho, l = rep(a, d), u = rep(Inf, d))

now <- function() as.numeric(Sys.time())

timed <- function(f) {
  t0 <- now()
  out <- f()
  list(t = now() - t0, out = out)
}

# As common.median_time: the median over `reps` calls, or a single call if it takes longer than `slow` seconds (the
# warm-up on a small problem runs before). Also returns the first call's output.
median_time <- function(f, reps = 5, slow = 2.0) {
  r <- timed(f)
  if (r$t > slow) return(r)
  list(t = median(c(r$t, sapply(seq_len(reps - 1), function(i) timed(f)$t))), out = r$out)
}

# For concurrent copies (benchmarks/speed/cpu_parallel.py): after their warm-ups, all start at the same time.
wait_for_start <- function(job) {
  if (!is.null(job$start_at)) Sys.sleep(max(0, job$start_at - now()))
}

# TruncatedNormal::mvrandn split into its setup (variable reordering + Cholesky, then the minimax tilting parameters
# from nleqslv) and its sampling (acceptance-rejection loop), the same split as the original Python sampler's
# compute_factors / sample. Both halves are copied from mvrandn in TruncatedNormal 2.3 and call its internals.
tn_setup <- function(l, u, Sig) {
  d <- length(l)
  out <- TruncatedNormal:::cholperm(as.matrix(Sig), as.numeric(l), as.numeric(u))
  Lfull <- out$L
  D <- diag(Lfull)
  L <- Lfull / D
  u <- out$u / D
  l <- out$l / D
  L <- L - diag(d)
  x0 <- rep(0, 2 * d - 2)
  sol <- nleqslv::nleqslv(x0, fn = TruncatedNormal:::gradpsi, jac = TruncatedNormal:::jacpsi, L = L, l = l, u = u,
                          global = "pwldog", method = "Broyden", control = list(maxit = 500L))
  converged <- sol$termcd %in% c(1, 2) && isTRUE(all.equal(sol$fvec, rep(0, length(x0)), tolerance = 1e-6))
  x <- sol$x[1:(d - 1)]
  mu <- sol$x[d:(2 * d - 2)]
  list(Lfull = Lfull, L = L, l = l, u = u, mu = mu, perm = out$perm, psistar = TruncatedNormal:::psy(x, L, l, u, mu),
       converged = converged)
}

tn_sample <- function(s, n) {
  d <- length(s$l)
  Z <- matrix(0, nrow = d, ncol = n)
  accept <- 0L
  nsim <- n
  ntotsim <- 0L
  while (accept < n) {
    call <- TruncatedNormal:::mvnrnd(n = nsim, L = s$L, l = s$l, u = s$u, mu = s$mu)
    ntotsim <- ntotsim + nsim
    idx <- rexp(nsim) > (s$psistar - call$logpr)
    m <- sum(idx)
    if (m > n - accept) {
      m <- n - accept
      idx <- which(idx)[1:m]
    }
    if (m > 0) Z[, (accept + 1):(accept + m)] <- call$Z[, idx]
    accept <- accept + m
    nsim <- min(c(1e6, n, ceiling(nsim / m)))
  }
  order <- sort(s$perm, decreasing = FALSE, index.return = TRUE)$ix
  Z <- s$Lfull %*% Z
  list(Z = Z[order, , drop = FALSE], acceptance = n / ntotsim)
}

write_samples <- function(path, X_nd) {  # X_nd: n x d
  con <- file(path, "wb")
  writeBin(as.vector(t(X_nd)), con, size = 8)
  close(con)
}

# Exact sampling: setup and sampling time for one (method, d, n).
run_sample <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  w <- problem(min(job$d, 5), job$a, job$rho)
  set.seed(job$seed)
  extra <- list()
  if (job$method == "truncatednormal") {
    tn_sample(tn_setup(w$l, w$u, w$Sig), 10)  # warm-up
    wait_for_start(job)
    setup <- median_time(function() tn_setup(p$l, p$u, p$Sig))
    sample <- median_time(function() tn_sample(setup$out, job$n))
    X <- sample$out$Z  # d x n
    extra <- list(acceptance = sample$out$acceptance, converged = setup$out$converged)
    setup <- setup$t
  } else if (job$method == "truncatednormal-mvrandn") {  # the public one-call API, for the correctness check
    TruncatedNormal::mvrandn(w$l, w$u, w$Sig, 10)
    sample <- median_time(function() TruncatedNormal::mvrandn(p$l, p$u, p$Sig, job$n))
    X <- sample$out
    setup <- 0
  } else if (job$method == "tmvtnorm-rejection") {
    f <- function(q, n) t(suppressWarnings(tmvtnorm::rtmvnorm(n, rep(0, nrow(q$Sig)), q$Sig, q$l, q$u,
                                                              algorithm = "rejection")))
    f(w, 10)
    sample <- median_time(function() f(p, job$n))
    X <- sample$out
    setup <- 0
  } else if (job$method == "vecctmvn") {  # Vecchia approximation with m = 30 neighbours (exact when m >= d - 1)
    f <- function(q, n) VeccTMVN::mvrandn(q$l, q$u, rep(0, length(q$l)), sigma = q$Sig, m = min(30, length(q$l) - 1),
                                          N = n)
    f(w, 10)
    sample <- median_time(function() f(p, job$n))
    X <- sample$out
    setup <- 0
    extra <- list(m = min(30, job$d - 1))
  } else stop("unknown method ", job$method)
  if (!is.null(job$samples)) write_samples(job$samples, t(X))
  c(list(setup = setup, sample = sample$t, in_bounds = all(X >= job$a - 1e-9), n_out = ncol(X)), extra)
}

# MCMC: `chains` chains run one after the other, each from x0 = a + 0.5 with `burnin` discarded draws; `wall` covers
# everything a user would run (for tmg also inverting the covariance). Draws go to job$samples, chain-major.
run_mcmc <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  x0 <- rep(job$a + 0.5, job$d)
  if (job$method == "tmvtnorm-gibbs") {
    one <- function(q, x0, burnin, draws)
      tmvtnorm::rtmvnorm(draws, rep(0, nrow(q$Sig)), q$Sig, q$l, q$u, algorithm = "gibbs",
                         burn.in.samples = burnin, start.value = x0, thinning = 1)
  } else if (job$method == "tmg") {  # exact HMC (Pakman & Paninski, 2014), CRAN archive version
    one <- function(q, x0, burnin, draws) {
      M <- solve(q$Sig)
      tmg::rtmg(draws, M, rep(0, nrow(q$Sig)), x0, diag(nrow(q$Sig)), -q$l, burn.in = burnin)
    }
  } else if (job$method == "hdtg-harmonic") {  # the same exact HMC in hdtg's C++ (integration time ~ U(pi/8, pi/2))
    one <- function(q, x0, burnin, draws)
      hdtg::harmonicHMC(draws, burnin, rep(0, nrow(q$Sig)), chol(q$Sig), diag(nrow(q$Sig)), -q$l, x0,
                        precFlg = FALSE, seed = sample.int(.Machine$integer.max, 1))
  } else if (job$method == "hdtg-zigzag") {  # Zigzag-HMC (Nishimura, Zhang & Suchard, 2024), automatic step size
    one <- function(q, x0, burnin, draws)
      hdtg::zigzagHMC(draws, burnin, rep(0, nrow(q$Sig)), solve(q$Sig), q$l, q$u, init = x0,
                      seed = sample.int(.Machine$integer.max, 1))
  } else stop("unknown method ", job$method)
  w <- problem(min(job$d, 5), job$a, job$rho)
  one(w, rep(job$a + 0.5, nrow(w$Sig)), 10, 10)  # warm-up
  set.seed(job$seed)
  t0 <- now()
  X <- do.call(rbind, lapply(seq_len(job$chains), function(i) one(p, x0, job$burnin, job$draws)))
  wall <- now() - t0
  write_samples(job$samples, X)
  list(wall = wall, in_bounds = all(X >= job$a - 1e-9))
}

# Probabilities: log P(X >= a) for each seed, each call timed once after a warm-up.
run_prob <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  if (job$method == "truncatednormal-qmc") {
    f <- function(q, n) log(TruncatedNormal::mvNqmc(q$l, q$u, q$Sig, n)$prob)
  } else if (job$method == "mvtnorm-genzbretz") {
    f <- function(q, n) log(as.numeric(mvtnorm::pmvnorm(lower = q$l, upper = q$u, sigma = q$Sig,
      algorithm = mvtnorm::GenzBretz(maxpts = n, abseps = 0, releps = 1e-14))))
  } else if (job$method == "mvtnorm-lpmvnorm") {  # Genz (1992) on the log scale, default plain Monte Carlo, M points
    f <- function(q, n) {
      C <- mvtnorm::ltMatrices(t(chol(q$Sig))[lower.tri(q$Sig, diag = TRUE)], diag = TRUE, byrow = FALSE)
      mvtnorm::lpmvnorm(matrix(q$l), matrix(q$u), chol = C, M = n, logLik = TRUE)
    }
  } else if (job$method %in% c("tlrmvnmvt-genz", "tlrmvnmvt-tlrqmc")) {
    # 10 randomized replicates of N antithetic pairs: n = 20 N integrand evaluations. Tile size m = sqrt(d).
    f <- function(q, n) {
      d <- length(q$l)
      N <- max(100, round(n / 20))
      if (9 * d * N + 14 * N > .Machine$integer.max) stop("work array would overflow int (d = ", d, ", N = ", N, ")")
      alg <- if (job$method == "tlrmvnmvt-genz") tlrmvnmvt::GenzBretz(N = N) else
        tlrmvnmvt::TLRQMC(N = N, m = max(4, round(sqrt(d))), epsl = 1e-4)
      log(2) * tlrmvnmvt::pmvn(q$l, q$u, rep(0, d), q$Sig, uselog2 = TRUE, algorithm = alg)
    }
  } else if (job$method == "vecctmvn-pmvn") {  # Vecchia + minimax tilting, m = 30 neighbours, 12 x n / 12 QMC points
    f <- function(q, n) {
      d <- length(q$l)
      as.numeric(VeccTMVN::pmvn(q$l, q$u, rep(0, d), sigma = q$Sig, m = min(30, d - 1), NLevel1 = 12,
                                NLevel2 = ceiling(n / 12), retlog = TRUE))
    }
  } else stop("unknown method ", job$method)
  f(problem(min(job$d, 5), job$a, job$rho), 1000)  # warm-up
  lapply(job$seeds, function(seed) {
    set.seed(seed)
    r <- timed(function() f(p, job$budget))
    list(seed = seed, time = r$t, log_p = r$out)
  })
}

# Truncated multivariate Student-t (Botev & L'Ecuyer 2015), TruncatedNormal's implementation: probabilities by mvTqmc
# (randomized QMC, 12 shifts) and exact samples by mvrandt (setup and sampling in one call), for each seed.
run_tprob <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  w <- problem(min(job$d, 5), job$a, job$rho)
  TruncatedNormal::mvTqmc(w$l, w$u, w$Sig, job$df, 1000)  # warm-up
  lapply(job$seeds, function(seed) {
    set.seed(seed)
    r <- timed(function() suppressWarnings(TruncatedNormal::mvTqmc(p$l, p$u, p$Sig, job$df, job$budget)))
    list(seed = seed, time = r$t, log_p = log(r$out$prob), rel_err = r$out$relErr)
  })
}

run_tsample <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  w <- problem(min(job$d, 5), job$a, job$rho)
  TruncatedNormal::mvrandt(w$l, w$u, w$Sig, job$df, 10)  # warm-up
  set.seed(job$seed)
  warns <- character(0)
  r <- median_time(function() withCallingHandlers(TruncatedNormal::mvrandt(p$l, p$u, p$Sig, job$df, job$n),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") }))
  X <- r$out  # d x n
  if (!is.null(job$samples)) write_samples(job$samples, t(X))
  list(sample = r$t, in_bounds = all(X >= job$a - 1e-9), n_out = ncol(X), warnings = unique(warns))
}

# Exact truncated moments (Tallis / Manjunath & Wilhelm), for the correctness check.
run_moments <- function(job) {
  p <- problem(job$d, job$a, job$rho)
  m <- tmvtnorm::mtmvnorm(rep(0, job$d), p$Sig, p$l, p$u)
  list(mean = m$tmean, var = diag(m$tvar))
}

run_versions <- function(job) {
  pkgs <- c("TruncatedNormal", "tmvtnorm", "mvtnorm", "tmg", "hdtg", "VeccTMVN", "GpGp", "GPvecchia", "tlrmvnmvt",
            "nleqslv", "Rcpp", "RcppArmadillo", "RcppEigen", "jsonlite")
  list(R = R.version.string, packages = lapply(setNames(pkgs, pkgs), function(p) as.character(packageVersion(p))),
       blas = as.character(extSoftVersion()[["BLAS"]]), lapack = La_version(),
       openblas_num_threads = Sys.getenv("OPENBLAS_NUM_THREADS"))
}

args <- commandArgs(trailingOnly = TRUE)
job <- fromJSON(args[1])
if (is.null(job$rho)) job$rho <- 0.5
if (is.null(job$seed)) job$seed <- 0
out <- switch(job$task, sample = run_sample(job), mcmc = run_mcmc(job), prob = run_prob(job),
              tprob = run_tprob(job), tsample = run_tsample(job), moments = run_moments(job),
              versions = run_versions(job), stop("unknown task ", job$task))
write(toJSON(out, auto_unbox = TRUE, digits = NA), args[2])
