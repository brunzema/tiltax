# The Lee & Scott (2012) EM of TruncatedGaussianMixtures.jl (A. Hussain, https://github.com/Potatoasad/
# TruncatedGaussianMixtures.jl, commit c043fd9), from a given start, for benchmarks/applications/truncated_mixture.py.
# Its truncated moments come from the formulas of Tallis / Manjunath & Wilhelm with box probabilities by Genz's
# algorithm (MvNormalCDF.jl).
#
#   julia --project=<env with TruncatedGaussianMixtures and JSON> truncated_mixture.jl jobs.json out.json
#
# Each job: x (N rows of d), the start (eta: weights of the truncated components, locs, covs), lower, upper, max_iter
# and time_limit (seconds; the iterations stop after the first one past it). The first job is run for one iteration
# first, untimed, so that compilation is not counted.
using TruncatedGaussianMixtures, JSON, LinearAlgebra
const TGM = TruncatedGaussianMixtures

function prepare(job)
    X = Matrix{Float64}(reduce(hcat, [Float64.(r) for r in job["x"]]))  # d × N
    a, b = Float64.(job["lower"]), Float64.(job["upper"])
    K = length(job["eta"])
    EM = TGM.ExpectationMaximization(X, K; a=a, b=b, cov=:full)
    d = size(X, 1)
    mus = zeros(d, K)
    Sigmas = zeros(d, d, K)
    for k in 1:K
        mus[:, k] = Float64.(job["locs"][k])
        S = reduce(hcat, [Float64.(r) for r in job["covs"][k]])
        Sigmas[:, :, k] = (S + S') / 2
    end
    EM.mix = TGM.make_mixture(mus, Sigmas, Float64.(job["eta"]), a, b)
    EM
end

function run(job)
    EM = prepare(job)
    times = Float64[]
    status = "ok"
    t0 = time()
    try
        for it in 1:job["max_iter"]
            push!(times, @elapsed TGM.update!(EM))
            time() - t0 > job["time_limit"] && break
        end
    catch e
        status = "error: " * sprint(showerror, e)[1:min(end, 300)]
    end
    mix = EM.mix
    Dict("status" => status, "tag" => job["tag"], "iter_times" => times, "eta" => mix.prior.p,
         "locs" => [collect(c.normal.μ) for c in mix.components],
         "covs" => [[collect(row) for row in eachrow(Matrix(c.normal.Σ))] for c in mix.components])
end

jobs = JSON.parsefile(ARGS[1])
warm = copy(jobs[1]); warm["max_iter"] = 1
run(warm)
results = []
for job in jobs
    r = run(job)
    println(job["tag"], " ", length(r["iter_times"]), " iterations, ", sum(r["iter_times"]), " s, ", r["status"])
    flush(stdout)
    push!(results, r)
    open(ARGS[2], "w") do io
        JSON.print(io, results)
    end
end
