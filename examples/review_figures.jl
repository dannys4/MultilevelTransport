# Final figures for the referee responses, written as vector PDFs to figs/review_final/.
# Inputs are the trial results and the CSVs written by the summary scripts:
#   helmholtz/table5_summary.py, diffusion_single/ablations_summary.py, diffusion_multi/r2_12_summary.py
# Run inside the container, after those:  julia --threads=1 review_figures.jl

using CairoMakie, JLD2, Statistics, Random, Printf

const FIGS = get(ENV, "ML_FIGS_DIR", normpath(joinpath(@__DIR__, "..", "figs")))
const OUT = joinpath(FIGS, "review_final")
const ABL = joinpath(FIGS, "diffusion_single", "ablations")
const COLORS = Makie.wong_colors()
const MIN_ESS = 2.0  # as in run_ablations.jl / run_multi_trial.jl

set_theme!(merge(theme_latexfonts(), Theme(fontsize=20,
    Axis=(topspinevisible=false, rightspinevisible=false, xgridvisible=false, ygridvisible=false,
          xticklabelsize=18, yticklabelsize=18),
    Legend=(framevisible=false, labelsize=17, patchsize=(18, 12)))))

## Data helpers

"Rows of a summary CSV as Dicts (the summary CSVs have no quoted fields)."
function readcsv(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    [Dict(zip(header, split(l, ','))) for l in lines[2:end] if !isempty(l)]
end
num(s) = parse(Float64, s)
failed(row) = startswith(row["reached_posterior"], "failed")

"rESS per step of one ablation seed and whether it collapsed (ESS < MIN_ESS), with the
trajectory cut at the collapse; `nothing` for a crash with no trajectory."
function ress_trajectory(arm, seed)
    jl = joinpath(ABL, arm, "seed$seed.jld2")
    if isfile(jl)
        r, w = jldopen(f -> (f["rESS"], f["wts_final"]), jl)
        ess = [sum(x)^2 / sum(abs2, x) for x in w]
        k = findfirst(<(MIN_ESS), ess)
        return isnothing(k) ? (r, false) : (r[1:k], true)  # runs saved before the check: cut post hoc
    end
    fl = joinpath(ABL, arm, "seed$seed.failed")
    line = isfile(fl) ? findfirst(startswith("rESS:"), readlines(fl)) : nothing
    isnothing(line) && return nothing
    (parse.(Float64, split(readlines(fl)[line])[2:end]), true)
end

"Seeds and jittered x positions for a strip of points at category `i`."
jitter(rng, i, n; w=0.12) = n == 1 ? [Float64(i)] : i .+ w .* (2 .* rand(rng, n) .- 1)

"One category of a strip plot: a point per seed (hollow where `hollow`), and mean ± sd beside it."
function strip!(ax, rng, i, vals; color, hollow=falses(length(vals)))
    x = jitter(rng, i, length(vals))
    scatter!(ax, x[.!hollow], vals[.!hollow]; color, markersize=11, strokewidth=0.8, strokecolor=:white)
    any(hollow) && scatter!(ax, x[hollow], vals[hollow]; color=:transparent, strokecolor=color, strokewidth=1.8, markersize=11)
    if length(vals) > 1
        errorbars!(ax, [i + 0.3], [mean(vals)], [std(vals)]; color=:black, whiskerwidth=8, linewidth=1.5)
        scatter!(ax, [i + 0.3], [mean(vals)]; marker=:diamond, color=:black, markersize=12)
    end
end

save_fig(name, fig) = (save(joinpath(OUT, name * ".pdf"), fig); println("wrote ", name, ".pdf"))

## R1-M2, uniform budgets only (n_j the same at every step), with the per-seed values as a CSV

function fig_m2_uniform()
    rows = readcsv(joinpath(ABL, "summary", "ablations_trials.csv"))
    cats = [("n10", 10, 80), ("baseline", 25, 200), ("n50", 50, 400), ("n100", 100, 800)]
    fig = Figure(size=(560, 360))
    ax = Axis(fig[1, 1]; ylabel="Relative MMD", xlabel="Forward solves",
        xticks=(1:length(cats), [string(c[3]) for c in cats]), limits=(0.4, length(cats) + 0.7, 0, nothing))
    rng = Xoshiro(0)
    csv = ["n_j,total_solves,seed,relative_mmd,reached_pi,collapsed"]
    for (i, (arm, nj, solves)) in enumerate(cats)
        all_rs = sort([r for r in rows if r["arm"] == arm]; by=r -> parse(Int, r["seed"]))
        for r in all_rs
            f = failed(r)
            push!(csv, join([nj, solves, r["seed"], f ? "" : r["mmd_sqe"], !f && r["reached_posterior"] == "1", f], ','))
        end
        rs = filter(!failed, all_rs)
        strip!(ax, rng, i, num.(getindex.(rs, "mmd_sqe")); color=COLORS[1], hollow=[r["reached_posterior"] == "0" for r in rs])
    end
    axislegend(ax, [MarkerElement(marker=:circle, color=:gray40, markersize=11),
            MarkerElement(marker=:circle, color=:transparent, strokecolor=:gray40, strokewidth=1.8, markersize=11)],
        ["Reached π", "Ended before π"]; position=:rt)
    save_fig("r1_M2_budget_uniform", fig)
    write(joinpath(OUT, "r1_M2_budget_uniform.csv"), join(csv, '\n') * '\n')
end

## R1-M2: evaluation budget

function fig_m2()
    rows = readcsv(joinpath(ABL, "summary", "ablations_trials.csv"))
    cats = [("n10", "80", COLORS[1]), ("baseline", "200", COLORS[1]), ("n50", "400", COLORS[1]), ("n100", "800", COLORS[1]),
        ("front", "200, early", COLORS[2]), ("back", "200, late", COLORS[3])]
    fig = Figure(size=(760, 360))
    ax = Axis(fig[1, 1]; ylabel="Relative MMD", xlabel="Forward solves",
        xticks=(1:length(cats), [c[2] for c in cats]), limits=(0.4, length(cats) + 0.7, 0, nothing))
    rng = Xoshiro(0)
    for (i, (arm, _, color)) in enumerate(cats)
        rs = [r for r in rows if r["arm"] == arm && !failed(r)]
        strip!(ax, rng, i, num.(getindex.(rs, "mmd_sqe")); color, hollow=[r["reached_posterior"] == "0" for r in rs])
    end
    axislegend(ax, [MarkerElement(marker=:circle, color=:gray40, markersize=11),
            MarkerElement(marker=:circle, color=:transparent, strokecolor=:gray40, strokewidth=1.8, markersize=11)],
        ["Reached π", "Ended before π"]; position=:lt)
    save_fig("r1_M2_budget", fig)
end

## R1-M3: Table 5 over seeds

function fig_m3()
    rows = readcsv(joinpath(FIGS, "helmholtz", "trials", "summary", "table5_trials.csv"))
    rows = [r for r in rows if r["seed"] != "28302832"]  # published seed is reported separately
    methods = [("tm", "Transport map"), ("smc", "SMC"), ("mcmc", "MCMC")]
    fig = Figure(size=(860, 340))
    for (col, (key, ylabel)) in enumerate([("rel_mmd_sqexp", "Relative MMD"), ("forward_solves", "Forward solves")])
        ax = Axis(fig[1, col]; ylabel, xticks=(1:3, last.(methods)), limits=(0.4, 3.7, 0, nothing))
        rng = Xoshiro(col)
        for (i, (m, _)) in enumerate(methods)
            strip!(ax, rng, i, num.(getindex.([r for r in rows if r["method"] == m], key)); color=COLORS[i])
        end
    end
    save_fig("r1_M3_comparison", fig)
end

## R1-M4: quadrature rule and L2 penalty

function fig_m4()
    rows = readcsv(joinpath(ABL, "summary", "ablations_trials.csv"))
    panels = [[("baseline", "RQMC"), ("mc", "MC"), ("sobol", "QMC"), ("grid", "Grid")],
        [("L2_0", L"0"), ("L2_1e-6", L"10^{-6}"), ("baseline", L"10^{-3}"), ("L2_1e-2", L"10^{-2}")]]
    fig = Figure(size=(900, 350))
    for (col, cats) in enumerate(panels)
        ax = Axis(fig[1, col]; ylabel=col == 1 ? "Relative MMD" : "", xlabel=col == 2 ? L"\lambda" : "",
            xticks=(1:length(cats), last.(cats)), limits=(0.4, length(cats) + 0.7, 0, nothing))
        rng = Xoshiro(10 + col)
        for (i, (arm, _)) in enumerate(cats)
            rs = [r for r in rows if r["arm"] == arm && !failed(r)]
            strip!(ax, rng, i, num.(getindex.(rs, "mmd_sqe")); color=COLORS[col == 1 ? i : 1],
                hollow=[r["reached_posterior"] == "0" for r in rs])
        end
        col == 2 && linkyaxes!(fig.content[1], ax)
    end
    Label(fig[1, 1, TopLeft()], "(a)"; padding=(0, 10, 0, 0))
    Label(fig[1, 2, TopLeft()], "(b)"; padding=(0, 10, 0, 0))
    save_fig("r1_M4_ablation", fig)
end

## R1-M7: evaluation reuse

function fig_m7()
    fig = Figure(size=(700, 380))
    ax = Axis(fig[1, 1]; xlabel=L"\mathrm{Step}\; j", ylabel="rESS", limits=(-0.3, 7.3, 0, 1), xticks=0:7)
    for (arm, color) in (("baseline", COLORS[1]), ("noreuse", COLORS[2])), seed in 1:10
        t = ress_trajectory(arm, seed)
        isnothing(t) && continue
        r, collapsed = t
        lines!(ax, 0:length(r)-1, r; color=(color, 0.7), linewidth=1.5)
        collapsed && scatter!(ax, [length(r) - 1], [r[end]]; marker=:xcross, color, markersize=14)
    end
    Legend(fig[0, 1], [LineElement(color=COLORS[1], linewidth=2), LineElement(color=COLORS[2], linewidth=2),
            MarkerElement(marker=:xcross, color=:gray30, markersize=14)],
        ["With reuse", "Without reuse", "Weights collapse"]; orientation=:horizontal, tellwidth=false)
    save_fig("r1_M7_reuse", fig)
end

## R2-12: multi- vs. single-fidelity cost

function fig_r2_12()
    timing = readcsv(joinpath(FIGS, "diffusion_multi", "fidelity_timing.csv"))
    secs = Dict(parse(Int, r["fidelity"]) => num(r["median_s"]) for r in timing)  # idle-machine solve time
    shape = Dict(1 => :circle, 2 => :rect, 3 => :utriangle)  # marker = fidelity of the step's evaluations
    msize = Dict(1 => 18, 2 => 17, 3 => 21)                   # triangles look smaller at equal size
    fig = Figure(size=(880, 380))
    ax = Axis(fig[1, 1]; xlabel="Cumulative solver time (s), log scale", ylabel="Relative MMD", xscale=log10, limits=(0.1, 20, 0, nothing),
        xticks=LogTicks(-1:1), xminorticksvisible=true, xminorticks=IntervalsBetween(9))
    for (ex, color) in (("diffusion_multi", COLORS[1]), ("diffusion_multi_hf", COLORS[2]))
        for fname in filter(endswith(".jld2"), readdir(joinpath(FIGS, ex, "trials"); join=true))
            occursin("seed204820152", fname) && continue  # published seed is reported separately
            fid, n, mmd = jldopen(f -> (f["fidelities"], f["N_evals"], f["metrics/mmd_sqe"]), fname)
            fid = ex == "diffusion_multi" ? fid : fill(3, length(fid))
            cost = cumsum(n .* [secs[k] for k in fid])  # cumulative forward-solve time
            lines!(ax, cost, mmd; color=(color, 0.5), linewidth=1.5)
            scatter!(ax, cost, mmd; marker=[shape[k] for k in fid], markersize=[msize[k] for k in fid],
                color, strokecolor=:white, strokewidth=1)
        end
    end
    level = Dict(1 => "Low", 2 => "Medium", 3 => "High")
    Legend(fig[1, 2],
        [[LineElement(color=COLORS[1], linewidth=3), LineElement(color=COLORS[2], linewidth=3)],
         [MarkerElement(marker=shape[k], color=:gray35, markersize=msize[k]) for k in 1:3]],
        [["Multi-fidelity", "Single-fidelity"], [level[k] for k in 1:3]],
        ["Method", "Fidelity"]; gridshalign=:left, titlehalign=:left, titlefont=:regular)
    save_fig("r2_12_cost", fig)
end

mkpath(OUT)
fig_m2(); fig_m2_uniform(); fig_m3(); fig_m4(); fig_m7(); fig_r2_12()
