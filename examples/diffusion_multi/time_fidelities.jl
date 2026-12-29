# Wall-clock cost of one forward solve at each fidelity of §5.3 (diffusion_multi), for the R2-12
# single- vs. multi-fidelity comparison. Run inside the container on an otherwise idle machine:
#   OMP_NUM_THREADS=1 julia --threads=1 time_fidelities.jl [reps]
# Writes figs/diffusion_multi/fidelity_timing.csv: fidelity, input file, mesh, median/min/max
# seconds per solve, and the cost relative to the finest fidelity used in inference (input_2).

using MrHyDE, Random, Statistics, Printf

const EX_DIR = @__DIR__
const OUT = joinpath(get(ENV, "ML_FIGS_DIR", normpath(joinpath(EX_DIR, "..", "..", "figs"))), "diffusion_multi", "fidelity_timing.csv")
const MODELS = [(1, "input_0.yaml", "8x8"), (2, "input_1.yaml", "16x16"), (3, "input_2.yaml", "64x64"),
    (0, "input_hi.yaml", "128x128 (reference only)")]

function main(reps)
    cd(EX_DIR)
    rng = Xoshiro(1)
    rows = map(MODELS) do (fid, file, mesh)
        obs = ObservationInterface(joinpath(EX_DIR, file), ["xpos", "ypos"])
        observe(obs, rand(rng, 2))  # compilation and solver set-up
        ts = [@elapsed(observe(obs, rand(rng, 2))) for _ in 1:reps]
        (; fid, file, mesh, med=median(ts), lo=minimum(ts), hi=maximum(ts))
    end
    t_hf = rows[findfirst(r -> r.fid == 3, rows)].med
    mkpath(dirname(OUT))
    open(OUT, "w") do io
        println(io, "fidelity,input,mesh,median_s,min_s,max_s,cost_relative_to_fidelity3,reps,threads")
        for r in rows
            @printf(io, "%d,%s,%s,%.6g,%.6g,%.6g,%.6g,%d,%d\n", r.fid, r.file, r.mesh, r.med, r.lo, r.hi, r.med / t_hf, reps, Threads.nthreads())
            @printf("%-14s %-26s median %.4f s (x%.3f of fidelity 3)\n", r.file, r.mesh, r.med, r.med / t_hf)
        end
    end
    println("Wrote $OUT")
end

main(isempty(ARGS) ? 100 : parse(Int, ARGS[1]))
