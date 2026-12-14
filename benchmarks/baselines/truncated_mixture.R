# The truncated mean and covariance of one normal component by tmvtnorm::mtmvnorm (Manjunath & Wilhelm's formulas
# with mvtnorm's Genz-Bretz algorithm at its defaults), for the `moments` part of
# benchmarks/applications/truncated_mixture.py. Timed as benchmarks/common.median_time does: the median of 5 calls after
# an untimed warm-up call, or one timed call if that takes over 2 s.
#
#   Rscript truncated_mixture.R jobs.json out.json
suppressMessages({
  library(tmvtnorm)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
jobs <- fromJSON(args[1], simplifyVector = FALSE)
elapsed <- function(f) {
  t0 <- proc.time()[["elapsed"]]
  out <- f()
  list(t = proc.time()[["elapsed"]] - t0, out = out)
}
results <- list()
for (job in jobs) {
  mu <- unlist(job$mean)
  S <- do.call(rbind, lapply(job$sigma, unlist))
  lo <- unlist(job$lower)
  up <- unlist(job$upper)
  f <- function() mtmvnorm(mean = mu, sigma = S, lower = lo, upper = up, doComputeVariance = TRUE)
  invisible(f())
  first <- elapsed(f)
  times <- first$t
  if (first$t <= 2) times <- c(times, sapply(1:4, function(i) elapsed(f)$t))
  res <- first$out
  results[[length(results) + 1]] <- list(d = job$d, mean = as.numeric(res$tmean),
                                         cov = lapply(seq_len(nrow(res$tvar)), function(i) as.numeric(res$tvar[i, ])),
                                         time = median(times))
  cat(job$d, median(times), "\n")
  writeLines(toJSON(results, digits = NA, auto_unbox = TRUE), args[2])
}
