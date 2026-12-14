# Julia baseline for benchmarks/bench_baselines.py: TruncatedMVN.jl, a port of Botev's minimax tilting sampler.
#
#     julia --project=benchmarks/baselines/julia benchmarks/baselines/baselines.jl job.json out.json
#
# The problem is Botev's equicorrelated orthant: X ~ N(0, (1 - rho) I + rho 11^T) truncated to X_i >= a. Setup is
# TruncatedMVN.compute_factors! (reordering, Cholesky, tilting parameters from NonlinearSolve) on a fresh object, as
# the original Python sampler's compute_factors; sampling is TruncatedMVN.sample. Times exclude compilation: a warm-up
# runs the same code on a problem of dimension min(d, 500) first. Samples (float64, row-major n x d) are written only
# when the job names a file for them.

using JSON, LinearAlgebra, Random, TruncatedMVN

problem(d, a, rho) = (zeros(d), (1 - rho) * Matrix(1.0I, d, d) .+ rho, fill(Float64(a), d), fill(Inf, d))

function setup(d, a, rho)
    t = TruncatedMVNormal(problem(d, a, rho)...)
    TruncatedMVN.compute_factors!(t)
    return t
end

# As common.median_time: the median over `reps` calls, or a single call if it takes longer than `slow` seconds (the
# warm-up on a smaller problem runs before). Also returns the first call's output.
function median_time(f; reps=5, slow=2.0)
    t0 = time_ns()
    out = f()
    t = (time_ns() - t0) / 1e9
    t > slow && return t, out
    ts = [t]
    for _ in 2:reps
        t0 = time_ns()
        f()
        push!(ts, (time_ns() - t0) / 1e9)
    end
    sort!(ts)
    return ts[(length(ts) + 1) ÷ 2], out
end

function run(job)
    if job["task"] == "versions"
        return Dict("julia" => string(VERSION), "TruncatedMVN" => string(pkgversion(TruncatedMVN)),
                    "JSON" => string(pkgversion(JSON)), "blas" => string(BLAS.get_config()),
                    "blas_threads" => BLAS.get_num_threads(), "threads" => Threads.nthreads())
    end
    job["task"] == "sample" || error("unknown task $(job["task"])")
    d, n, a, rho = job["d"], job["n"], job["a"], get(job, "rho", 0.5)
    rng = Xoshiro(get(job, "seed", 0))
    TruncatedMVN.sample(rng, setup(min(d, 500), a, rho), 10)  # warm-up: compilation
    haskey(job, "start_at") && sleep(max(0.0, job["start_at"] - time()))  # concurrent copies start together
    t_setup, t = median_time(() -> setup(d, a, rho))
    t_sample, X = median_time(() -> TruncatedMVN.sample(rng, t, n))  # d x n
    if haskey(job, "samples")
        open(io -> write(io, X), job["samples"], "w")  # column-major d x n = row-major n x d
    end
    return Dict("setup" => t_setup, "sample" => t_sample, "in_bounds" => all(X .>= a - 1e-9), "n_out" => size(X, 2))
end

job = JSON.parsefile(ARGS[1])
open(io -> JSON.print(io, run(job)), ARGS[2], "w")
