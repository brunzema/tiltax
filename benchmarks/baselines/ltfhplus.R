# LT-FH++ baseline: CRAN LTFHPlus::estimate_liability (Pedersen et al., 2022) on a cohort exported by
# benchmarks/applications/liability.py, one call for all families:
#
#     Rscript benchmarks/baselines/ltfhplus.R <cohort.csv> <out.csv> <workers> [tol] [h2]
#
# The cohort is LTFHPlus's long input format, one row per family member: fam_ID, pid, role (o = proband, m, f, s1, ...),
# lower, upper (liability thresholds, -Inf/Inf when unbounded; lower = upper fixes a liability). LTFHPlus adds the
# proband's genetic liability g, builds the covariance from h2 and the roles, and runs its Gibbs sampler per family
# (burn-in 1000, rounds of 1e5 draws until the batch-means standard error of g is <= tol; defaults 0.01 and 0.5), in
# parallel over `workers` future multisession workers. Writes fam_ID, genetic_est, genetic_se to out.csv and the wall
# time of estimate_liability to out.csv.json, timed as common.median_time: after a warm-up on the first `workers`
# families (which also starts the workers), the median of five calls, or one call if it takes longer than 2 s.

suppressPackageStartupMessages({
  library(LTFHPlus)
  library(future)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
workers <- as.integer(args[3])
tol <- if (length(args) >= 4) as.numeric(args[4]) else 0.01
h2 <- if (length(args) >= 5) as.numeric(args[5]) else 0.5
tbl <- utils::read.csv(args[1], stringsAsFactors = FALSE)
tbl$fam_ID <- as.character(tbl$fam_ID)
tbl$lower <- as.numeric(tbl$lower)  # "Inf"/"-Inf" in the file
tbl$upper <- as.numeric(tbl$upper)

options(future.globals.maxSize = 8 * 1024^3)  # the whole table is sent to every worker
if (workers > 1) plan(multisession, workers = workers) else plan(sequential)
run <- function(tbl) {
  estimate_liability(.tbl = tbl, h2 = h2, pid = "pid", fam_id = "fam_ID", role = "role", out = c(1), tol = tol)
}
timed <- function(f) {
  t0 <- as.numeric(Sys.time())
  out <- f()
  list(t = as.numeric(Sys.time()) - t0, out = out)
}

invisible(run(tbl[tbl$fam_ID %in% utils::head(unique(tbl$fam_ID), workers), ]))  # warm-up
r <- timed(function() run(tbl))
res <- r$out
elapsed <- if (r$t > 2) r$t else median(c(r$t, sapply(1:4, function(i) timed(function() run(tbl))$t)))

utils::write.csv(data.frame(fam_ID = res$fam_ID, genetic_est = res$genetic_est, genetic_se = res$genetic_se),
                 args[2], row.names = FALSE)
writeLines(toJSON(list(time = elapsed, families = nrow(res), workers = workers, tol = tol, h2 = h2,
                       version = as.character(packageVersion("LTFHPlus")), r = R.version.string),
                  auto_unbox = TRUE, digits = NA), paste0(args[2], ".json"))
