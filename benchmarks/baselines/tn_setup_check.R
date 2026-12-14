# Does R TruncatedNormal's setup converge on the Matern grids of Maatouk et al. (2026)? mvrandn solves for the
# minimax-tilting saddle point with nleqslv (Broyden, from the zero start); this repeats exactly that solve on the frozen
# instances (benchmarks/data/instances, exported by bench_paper_baselines.py) and on the same covariance built in R,
# which differs only by rounding.
#
#     Rscript benchmarks/baselines/tn_setup_check.R <instances dir> <out.json>

suppressPackageStartupMessages({
  library(jsonlite)
  library(TruncatedNormal)
})
args <- commandArgs(trailingOnly = TRUE)

solve_setup <- function(S, l, u) {
  d <- length(l)
  out <- cholperm(S, l, u)
  D <- diag(out$L)
  L <- out$L / D - diag(d)
  sol <- nleqslv::nleqslv(rep(0, 2 * d - 2), fn = TruncatedNormal:::gradpsi, jac = TruncatedNormal:::jacpsi, L = L,
                          l = out$l / D, u = out$u / D, global = "pwldog", method = "Broyden",
                          control = list(maxit = 500L))
  list(termcd = sol$termcd, message = sol$message, max_abs_grad = max(abs(sol$fvec)), iterations = sol$iter,
       converged = sol$termcd %in% c(1, 2) && max(abs(sol$fvec)) < 1e-6)
}

records <- list()
for (d in c(50, 100, 250, 500, 1000)) {
  t <- seq(0, 1, length.out = d)
  r <- sqrt(3) * abs(outer(t, t, "-")) / 0.4
  built <- (1 + r) * exp(-r)
  lower <- rep(5, d)   # [0, 10] minus the mean -5
  upper <- rep(15, d)
  records[[length(records) + 1]] <- c(list(d = d, source = "built in R"), solve_setup(built, lower, upper))
  path <- file.path(args[1], sprintf("maatouk2026_d%d.bin", d))
  if (file.exists(path)) {
    con <- file(path, "rb")
    v <- readBin(con, "double", n = 3 * d + d * d, endian = "little")
    close(con)
    frozen <- matrix(v[(3 * d + 1):(3 * d + d * d)], d, d)
    records[[length(records) + 1]] <- c(list(d = d, source = "frozen instance", max_abs_diff = max(abs(frozen - built))),
                                         solve_setup(frozen, lower, upper))
  }
}
writeLines(toJSON(list(version = as.character(packageVersion("TruncatedNormal")), records = records),
                  auto_unbox = TRUE, digits = NA), args[2])
