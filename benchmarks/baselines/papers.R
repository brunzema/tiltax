# R samplers on the frozen constrained-GP instances of benchmarks/constrained_gp_papers.py, one job per call:
#
#     Rscript benchmarks/baselines/papers.R <method> <instance.bin> <instance.json> <n> <out.json>
#
# method: tn (TruncatedNormal::mvrandn, minimax tilting), tmg (exact HMC, tmg::rtmg, burn-in 100 as in lineqGPR),
# vecc (VeccTMVN::mvrandn, Vecchia-approximated minimax tilting, m = 30). The instance is a box problem
# X ~ N(mean, cov) restricted to lower <= X <= upper, stored as little-endian float64 (mean, lower, upper, cov).
# Times are wall-clock seconds around the sampler call only. The caller (baselines/constrained_gp.py) enforces the
# time budget.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
method <- args[1]
meta <- fromJSON(args[3])
d <- meta$d
n <- as.integer(args[4])
con <- file(args[2], "rb")
v <- readBin(con, "double", n = 3 * d + d * d, endian = "little")
close(con)
mu <- v[1:d]
l <- v[(d + 1):(2 * d)]
u <- v[(2 * d + 1):(3 * d)]
Sig <- matrix(v[(3 * d + 1):(3 * d + d * d)], d, d)

interior <- function(l, u) {
  ifelse(is.finite(l) & is.finite(u), (l + u) / 2, ifelse(is.finite(l), l + 1, ifelse(is.finite(u), u - 1, 0)))
}

run <- function() {
  if (method == "tn") {
    TruncatedNormal::mvrandn(l - mu, u - mu, Sig, n) + mu  # d x n
  } else if (method == "tmg") {
    # Density exp(-x'Mx/2 + r'x) with M = Sig^-1, r = Sig^-1 mu; constraints F x + g >= 0 for the finite bounds.
    M <- solve(Sig)
    r <- as.vector(M %*% mu)
    lo <- which(is.finite(l))
    hi <- which(is.finite(u))
    F <- rbind(diag(d)[lo, , drop = FALSE], -diag(d)[hi, , drop = FALSE])
    g <- c(-l[lo], u[hi])
    tmg::rtmg(n, M, r, interior(l, u), f = F, g = g, burn.in = 100)  # n x d
  } else if (method == "vecc") {
    VeccTMVN::mvrandn(l, u, mu, sigma = Sig, N = n, m = 30)
  } else stop("unknown method")
}

warns <- character(0)
t0 <- as.numeric(Sys.time())
x <- withCallingHandlers(run(), warning = function(w) {
  warns <<- c(warns, conditionMessage(w))
  invokeRestart("muffleWarning")
})
elapsed <- as.numeric(Sys.time()) - t0
x <- as.matrix(x)
if (nrow(x) == d && ncol(x) == n && n != d) x <- t(x)  # samples as rows
inside <- all(sweep(x, 2, l - 1e-6, ">=") & sweep(x, 2, u + 1e-6, "<="))
# Standard errors of the means by batch means (20 batches), valid for iid draws and for MCMC chains alike.
nb <- 20
m <- floor(nrow(x) / nb)
se <- apply(x[seq_len(nb * m), , drop = FALSE], 2, function(col) sd(colMeans(matrix(col, m))) / sqrt(nb))
out <- list(method = method, instance = meta$name, d = d, n = n, time = elapsed, rows = nrow(x),
            feasible = inside, means = colMeans(x), sds = apply(x, 2, sd), ses = se, warnings = unique(warns),
            version = as.character(packageVersion(c(tn = "TruncatedNormal", tmg = "tmg", vecc = "VeccTMVN")[[method]])))
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA), args[5])
