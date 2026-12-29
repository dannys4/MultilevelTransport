# Ablations on §5.2 (single-source diffusion) for the referee responses. Each arm changes one
# factor from the published setup (multi_trial.jl's diffusion_single_setup):
#   baseline            published algorithm (RQMC, reuse, L2 = 1e-3, n_j = 25)
#   noreuse             M7:  MIS over only the current step's n_j points (same forward solves)
#   sobol, grid, mc     M4a: unscrambled Sobol' / midpoint grid (deterministic) / iid uniform
#   L2_<λ>              M4b: L2 penalty λ at every step instead of 1e-3
#   n<k>                M2:  k new evaluations at every step instead of 25
#   front, back         M2:  same 200 evaluations, spent early ([50,50,25,25,15,15,10,10]) or late
# Usage (inside the container):
#   julia --threads=1 run_ablations.jl <arm> <seed>...     e.g.  run_ablations.jl noreuse 1 2 3
# Results: figs/diffusion_single/ablations/<arm>/seed<seed>.jld2 (existing files are skipped).
# Every arm stops a run whose importance weights collapse (ESS < MIN_ESS at some step) and records
# it as seed<seed>.failed: such a step would fit the map to about one point and hang in MParT.

include(joinpath(@__DIR__, "..", "multi_trial.jl"))

const FRONT = [50, 50, 25, 25, 15, 15, 10, 10]
const ARMS = Dict{String,Function}(
    "baseline" => c -> c,
    "noreuse" => c -> variant(c; reuse=false),
    "sobol" => c -> variant(c; quadrature=:sobol),
    "grid" => c -> variant(c; quadrature=:grid),
    "mc" => c -> variant(c; quadrature=:mc),
    "front" => c -> variant(c; N_evals=FRONT),
    "back" => c -> variant(c; N_evals=reverse(FRONT)),
)
for λ in ("0", "1e-6", "1e-5", "1e-4", "1e-2")
    ARMS["L2_$λ"] = c -> variant(c; L2=parse(Float64, λ))
end
for k in (10, 50, 100)
    ARMS["n$k"] = c -> variant(c; N_evals=fill(k, length(c.levels)))
end
const DETERMINISTIC = ("sobol", "grid")  # no randomness: one run stands for every seed
const MIN_ESS = 2.0

function main(args)
    length(args) < 2 && error("usage: run_ablations.jl <$(join(sort(collect(keys(ARMS))), "|"))> <seed>...")
    arm, seeds = args[1], parse.(Int, args[2:end])
    arm in DETERMINISTIC && (seeds = seeds[1:1])
    setup = diffusion_single_setup()
    config = variant(ARMS[arm](setup.config); min_ess=MIN_ESS)
    for seed in seeds
        fname = joinpath(FIGS_DIR, "diffusion_single", "ablations", arm, "seed$(seed).jld2")
        (isfile(fname) || isfile(replace(fname, ".jld2" => ".failed"))) && (@info "Skipping seed $seed"; continue)
        res = try
            run_pipeline(config; seed)
        catch e
            e isa WeightCollapse || rethrow()
            @warn "$arm seed $seed stopped" exception = e
            mkpath(dirname(fname))
            write(replace(fname, ".jld2" => ".failed"), string(now()), "\n", sprint(showerror, e), "\n",
                "rESS: ", join(e.rESS, " "), "\n", "fidelities: ", join(e.fidelities, " "), "\n")
            continue
        end
        metrics = compute_metrics(res, setup.truth)
        @info "$arm seed $seed final" (; (k => v[end] for (k, v) in pairs(metrics))...)
        save_run(fname, res, metrics; arm, finished=string(now()))
    end
end

main(ARGS)
