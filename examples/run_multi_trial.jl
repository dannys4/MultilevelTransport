# Command-line driver for multi_trial.jl. Run inside the container, e.g.
#   julia --threads=4 run_multi_trial.jl helmholtz 28302832
#   julia --threads=4 run_multi_trial.jl helmholtz 1 2 3 --out /root/figs/helmholtz/trials
# `original` as a seed means the seed of the published notebook run.
# Each seed is saved to <out>/<example>_seed<seed>.jld2 (default out: figs/<example>/trials).
# A run whose importance weights collapse (ESS < MIN_ESS at some step) is stopped and recorded as
# <example>_seed<seed>.failed instead (see WeightCollapse in multi_trial.jl).

include(joinpath(@__DIR__, "multi_trial.jl"))
const MIN_ESS = 2.0

function main(args)
    isempty(args) && error("usage: run_multi_trial.jl <$(join(keys(SETUPS), "|"))> <seed|original>... [--out DIR]")
    example, rest = args[1], args[2:end]
    out_idx = findfirst(==("--out"), rest)
    out_dir = isnothing(out_idx) ? joinpath(FIGS_DIR, example, "trials") : rest[out_idx+1]
    seed_args = isnothing(out_idx) ? rest : rest[1:out_idx-1]

    setup = SETUPS[example]()
    config = variant(setup.config; min_ess=MIN_ESS)
    for s in seed_args
        seed = s == "original" ? setup.original_seed : parse(Int, s)
        fname = joinpath(out_dir, "$(example)_seed$(seed).jld2")
        failed = replace(fname, ".jld2" => ".failed")
        if isfile(fname) || isfile(failed)
            @info "Skipping seed $seed, already run"
            continue
        end
        res = try
            run_pipeline(config; seed)
        catch e
            e isa WeightCollapse || rethrow()
            @warn "seed $seed stopped" exception = e
            mkpath(out_dir)
            write(failed, string(now()), "\n", sprint(showerror, e), "\n", "rESS: ", join(e.rESS, " "), "\n")
            continue
        end
        metrics = compute_metrics(res, setup.truth)
        @info "seed $seed final metrics" (; (k => v[end] for (k, v) in pairs(metrics))...)
        save_run(fname, res, metrics; julia_threads=Threads.nthreads(), finished=string(now()))
        @info "Saved $fname"
    end
end

main(ARGS)
