# Scripted version of the annealed multi-fidelity transport algorithm (Algorithms 4.1/4.2)
# as it is run, cell by cell, in the Pluto notebooks. The notebooks stay the record of the
# published runs; this file reruns the same algorithm with other seeds/settings.
#
# Usage inside the container (see run_multi_trial.jl for the command-line driver):
#   include("multi_trial.jl")
#   setup = helmholtz_setup()
#   res = run_pipeline(setup.config; seed=28302832)
#   metrics = compute_metrics(res, setup.truth)

using MParT, MrHyDE, Distributions, Random, JLD2, LinearAlgebra, Dates, Printf, Logging, QuasiMonteCarlo

isdefined(Main, :Utils) || include(joinpath(@__DIR__, "utils.jl"))

const FIGS_DIR = get(ENV, "ML_FIGS_DIR", normpath(joinpath(@__DIR__, "..", "figs")))

"""
Per-step hyperparameters. `rng_source` is the step whose RNG state is copied to draw this
step's reference QMC points (`nothing` = the previous step, as in most notebook cells).
"""
Base.@kwdef struct LevelSpec
    N_eval::Int = 25
    total_order::Int
    L2::Float64 = 1e-3
    maxiters::Int = 1000
    rng_source::Union{Nothing,Int} = nothing
    nugget::Float64 = 0.0  # MParT MapOptions.nugget: added to the monotone integrand (0 = published)
    fidelity::Union{Nothing,Int} = nothing  # force this step's fidelity (nothing = the adaptive rule)
end

"""
Configuration of one example. `obs_models[f]` is the forward model at fidelity `f`.
`temper_thresholds[f+1]` is the largest inverse temperature used at fidelity `f`; once it is
reached the next step moves to fidelity `f+1` (the notebooks' `get_next_fidelity`).
`level2_uses_uncomposed_map` reproduces the notebooks' level-2 cell, which trains against
`trimap1` instead of `trimap1_comp` when the fidelity changes at step 2.

Ablation switches (defaults = the published algorithm):
- `reuse`: MIS over every step's evaluations at the current fidelity (true), or only the
  current step's `n_j` new evaluations (false; same number of forward solves).
- `quadrature`: reference points pushed through the map each step. `:rqmc` Owen-scrambled
  Sobol' (published); `:sobol` the same Sobol' points without scrambling (deterministic);
  `:grid` the midpoint rule on a tensor grid (deterministic, needs n_j = m^dim);
  `:mc` iid uniform.
"""
Base.@kwdef struct PipelineConfig{M,O}
    name::String
    obs_models::Vector{M}
    obs_noise_var::Float64
    dim::Int
    levels::Vector{LevelSpec}
    optimizer::O = Utils.Nesterov()
    temper_candidates::Vector{Float64} = [1e-3, 1e-2, (0.025:0.025:1.0)...]
    temper_thresholds::Vector{Float64} = [0.0, 1.0]
    rESS_discount::Float64 = 0.8
    min_rESS_global::Float64 = 0.5
    level2_uses_uncomposed_map::Bool = true
    reuse::Bool = true
    quadrature::Symbol = :rqmc
    min_ess::Float64 = 0.0  # stop with WeightCollapse if a step's quadrature ESS falls below this (0 = never, as published)
end

"""
Thrown by `run_pipeline` when a step's importance weights collapse (ESS below
`config.min_ess`): the map would be fit to about one effective point, which overflows MParT's
adaptive quadrature and hangs (seen with §5.2 seed 6, step 7).
"""
struct WeightCollapse <: Exception
    step::Int
    fidelity::Int
    ess::Float64
    rESS::Vector{Float64}      # every step up to and including the collapsed one
    fidelities::Vector{Int}
end
Base.showerror(io::IO, e::WeightCollapse) = print(io, @sprintf("weight collapse at step %d (fidelity %d): ESS %.2f", e.step, e.fidelity, e.ess))

"""
    variant(config; L2=nothing, N_evals=nothing, nugget=nothing, kwargs...)

Copy of `config` with fields replaced by `kwargs`; `L2` (a number) replaces every step's
penalty, `nugget` (a number) every step's nugget, and `N_evals` (a vector) every step's
number of new evaluations.
"""
function variant(config::PipelineConfig; L2=nothing, N_evals=nothing, nugget=nothing, kwargs...)
    levels = map(enumerate(config.levels)) do (i, l)
        LevelSpec(; N_eval=isnothing(N_evals) ? l.N_eval : N_evals[i], total_order=l.total_order,
            L2=isnothing(L2) ? l.L2 : L2, maxiters=l.maxiters, rng_source=l.rng_source,
            nugget=isnothing(nugget) ? l.nugget : nugget, fidelity=l.fidelity)
    end
    fields = Dict(k => getfield(config, k) for k in fieldnames(PipelineConfig))
    PipelineConfig(; fields..., levels, kwargs...)
end

function reference_points(quadrature::Symbol, rng, dim, N)
    if quadrature == :rqmc
        return Utils.qmc_points(rng, dim, N)
    elseif quadrature == :sobol
        # The points qmc_points scrambles, left unscrambled
        N_samps = QuasiMonteCarlo.nextprime(dim)^ceil(Int, log(QuasiMonteCarlo.nextprime(dim), N))
        return QuasiMonteCarlo.sample(N_samps, dim, QuasiMonteCarlo.SobolSample())[:, 1:N]
    elseif quadrature == :grid
        m = round(Int, N^(1 / dim))
        @assert m^dim == N "Midpoint grid needs n_j = m^$dim, got $N"
        g = ((1:m) .- 0.5) ./ m
        return reduce(hcat, [g[collect(Tuple(I))] for I in CartesianIndices(ntuple(_ -> m, dim))])
    elseif quadrature == :mc
        return rand(rng, dim, N)
    end
    error("Unknown quadrature $quadrature")
end

rESS(wts) = 1 / (length(wts) * sum(abs2, wts))

# Same as the notebooks' `find_beta`: increase the inverse temperature through
# `temper_candidates` while the rESS of the reweighted quadrature stays above `min_rESS`.
function find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, start_temper, temper_candidates,
        min_rESS, max_temper; min_rESS_global)
    min_rESS = max(min_rESS, min_rESS_global)
    @assert start_temper <= 1.0
    pts, wts = Utils.multiple_importance_sampling(dim, start_temper, obs_noise_var, biasing_dists, eval_dicts)
    r = rESS(wts)
    start_temper >= 1.0 && return start_temper, pts, wts, r
    r < min_rESS && @warn "Starting temper param $start_temper has rESS < min_rESS, $r < $min_rESS"
    tmp_r = r
    srt_candidates = sort(temper_candidates[temper_candidates .> start_temper])
    temper_idx, temper = 1, start_temper
    while tmp_r > min_rESS && temper_idx <= length(srt_candidates)
        temper = srt_candidates[temper_idx]
        tmp_pts, tmp_wts = Utils.multiple_importance_sampling(dim, temper, obs_noise_var, biasing_dists, eval_dicts)
        tmp_r = rESS(tmp_wts)
        tmp_r < min_rESS && break
        pts, wts, r = tmp_pts, tmp_wts, tmp_r
        temper_idx += 1
    end
    min(temper, max_temper), pts, wts, r
end

function get_next_fidelity(prev_fidelity, prev_temper, temper_thresholds)
    prev_fidelity == length(temper_thresholds) - 1 && return prev_fidelity
    prev_fidelity + (prev_temper >= temper_thresholds[prev_fidelity+1])
end

"""
    run_pipeline(config; seed, verbose=true)

Run every step in `config.levels`. Step 0 draws its QMC points with `Xoshiro(seed)`; later
steps copy the RNG of `rng_source`, as the notebooks do. Returns a NamedTuple with the
composite maps, the per-step hyperparameters and quadratures, and timings.
"""
function run_pipeline(config::PipelineConfig; seed::Integer, verbose::Bool=true)
    (; obs_models, obs_noise_var, dim, levels, optimizer, temper_candidates, temper_thresholds) = config
    n_fid = length(obs_models)
    @assert length(temper_thresholds) == n_fid + 1 "Need one threshold per fidelity plus the initial 0"
    ref_distribution = product_distribution(fill(Uniform(), dim))

    # MIS proposals and their evaluations, kept separately for each fidelity
    biasing_dists = [Distribution[] for _ in 1:n_fid]
    eval_dicts = [Utils.pde_eval_dict_T[] for _ in 1:n_fid]

    L = length(levels)
    rngs = Vector{Xoshiro}(undef, L)
    trimaps, comps, pullbacks = Any[], Any[], Any[]
    fidelities, betas, rESSs = Int[], Float64[], Float64[]
    pts_final, wts_final = Matrix{Float64}[], Vector{Float64}[]
    pde_time, train_time, train_loss = zeros(L), zeros(L), Float64[]
    t_start = time()

    for (idx, spec) in enumerate(levels)
        j = idx - 1  # step index as in the paper/notebooks
        fid = !isnothing(spec.fidelity) ? spec.fidelity :
              j == 0 ? 1 : get_next_fidelity(fidelities[end], betas[end], temper_thresholds)
        push!(fidelities, fid)

        # Draw reference points and push them through the current approximation
        src = isnothing(spec.rng_source) ? j - 1 : spec.rng_source
        rngs[idx] = j == 0 ? Xoshiro(seed) : copy(rngs[src+1])
        pts_ref = reference_points(config.quadrature, rngs[idx], dim, spec.N_eval)
        if j == 0
            pts_targ, logpdf_pts, biasing = pts_ref, zeros(spec.N_eval), ref_distribution
        else
            pts_targ = Inverse(comps[end], zeros(0, spec.N_eval), pts_ref)
            logpdf_pts = zeros(spec.N_eval)
            logpdf!(logpdf_pts, pullbacks[end], pts_targ)
            biasing = pullbacks[end]
        end
        eval_dict = Utils.pde_eval_dict_T()
        pde_time[idx] = @elapsed for k in 1:spec.N_eval
            eval_dict[pts_targ[:, k]] = (observe(obs_models[fid], pts_targ[:, k]), logpdf_pts[k])
        end
        push!(biasing_dists[fid], biasing)
        push!(eval_dicts[fid], eval_dict)

        # Choose the next inverse temperature and form the MIS quadrature
        start_beta = j == 0 ? 0.0 : betas[end]
        min_rESS = config.rESS_discount * (j == 0 ? 1.0 : rESSs[end])
        mis_dists = config.reuse ? biasing_dists[fid] : biasing_dists[fid][end:end]
        mis_evals = config.reuse ? eval_dicts[fid] : eval_dicts[fid][end:end]
        beta, pts, wts, r = find_beta(dim, obs_noise_var, mis_dists, mis_evals, start_beta,
            temper_candidates, min_rESS, temper_thresholds[fid+1]; min_rESS_global=config.min_rESS_global)
        push!(betas, beta); push!(rESSs, r); push!(pts_final, pts); push!(wts_final, wts)
        ess = sum(wts)^2 / sum(abs2, wts)
        ess < config.min_ess && throw(WeightCollapse(j, fid, ess, copy(rESSs), copy(fidelities)))

        # Train the map: same fidelity => fresh map from the uniform reference;
        # new fidelity => incremental map on the pullback of the previous approximation.
        same_fid = j == 0 || fid == fidelities[end-1]
        train_kwargs = (maxiters=spec.maxiters, solver=optimizer, L2_penalty=Returns(spec.L2), nugget=spec.nugget)
        trimap, opt = nothing, nothing
        train_time[idx] = @elapsed with_logger(ConsoleLogger(stderr, Logging.Warn)) do
            if same_fid
                trimap, opt = Utils.TrainTransport_UniformRef(spec.total_order, pts, wts; train_kwargs...)
            else
                prev = (j == 2 && config.level2_uses_uncomposed_map) ? trimaps[2] : comps[end]
                trimap, opt = Utils.TrainTransport_UniformPullbackRef(spec.total_order, pts, wts, prev; train_kwargs...)
            end
        end
        push!(train_loss, opt.objective)
        comp = same_fid ? trimap : ComposedMap([trimap, comps[end]])
        push!(trimaps, trimap); push!(comps, comp)
        push!(pullbacks, Utils.PullbackDistribution(comp, ref_distribution))

        verbose && @info @sprintf("[%s seed=%d] step %d: fidelity %d, beta %.4g, rESS %.3f, evals %d, pde %.0fs, train %.0fs",
            config.name, seed, j, fid, beta, r, sum(length, eval_dicts[fid]), pde_time[idx], train_time[idx])
        verbose && flush(stderr)  # logs are redirected to files by the trial runners
    end

    (; config_name=config.name, seed, trimaps, comps, fidelities, betas, rESS=rESSs,
        N_evals=[l.N_eval for l in levels], num_coeffs=[Int(numCoeffs(t)) for t in trimaps],
        coeffs=[Vector(CoeffMap(t)) for t in trimaps], pts_final, wts_final,
        total_evals=sum(l.N_eval for l in levels), pde_time, train_time, train_loss,
        evals_per_fidelity=[sum((l.N_eval for (l, fl) in zip(levels, fidelities) if fl == f); init=0) for f in 1:n_fid],
        reuse=config.reuse, quadrature=string(config.quadrature), L2=[l.L2 for l in levels],
        wall_time=time() - t_start)
end

## Reference ("truth") quantities used for the error metrics

"""
Reference data for the metrics. `ref_pts[f]`/`ref_wts[f]`/`ref_evals[f]` is the dense prior
quadrature with forward-model misfits at fidelity `f`; the posterior is the last fidelity at beta=1.
"""
function make_truth(ref_pts, ref_wts, ref_evals, obs_noise_var; mmd_length_scale=5e-2)
    true_wts = exp.(-ref_evals[end] / (2obs_noise_var)) .* ref_wts[end]
    true_wts ./= sum(true_wts)
    mean_true, cov_true = Utils.weighted_moments(ref_pts[end], true_wts)
    sqe = Utils.SquaredExponentialKernel(; length_scale=mmd_length_scale)
    mat = Utils.MaternKernel(; length_scale=mmd_length_scale)
    sqe_prior = Utils.mmd(sqe, ref_pts[end], ref_wts[end], ref_pts[end], true_wts)
    mat_prior = Utils.mmd(mat, ref_pts[end], ref_wts[end], ref_pts[end], true_wts)
    (; ref_pts, ref_wts, ref_evals, true_pts=ref_pts[end], true_wts, mean_true, cov_true,
        sqe, mat, sqe_prior, mat_prior)
end

relative_mmds(truth, pts, wts) = (
    sqe=Utils.mmd(truth.sqe, pts, wts, truth.true_pts, truth.true_wts) / truth.sqe_prior,
    mat=Utils.mmd(truth.mat, pts, wts, truth.true_pts, truth.true_wts) / truth.mat_prior)

"""
    compute_metrics(res, truth; steps=all)

The error metrics of the paper's per-example tables, all relative to the prior, for each step:
- `mean_err`, `cov_err`: moments of the MIS quadrature (`pts_final`, `wts_final`)
- `mmd_sqe`, `mmd_mat`: MMD of the pullback of the reference quadrature through each map
- `is_mmd_sqe`, `is_mmd_mat`: MMD of the MIS quadrature itself (what helmholtz_smc compares in Table 5)
"""
function compute_metrics(res, truth; steps=eachindex(res.comps))
    out = Dict{Symbol,Vector{Float64}}(k => fill(NaN, length(res.comps))
        for k in (:mean_err, :cov_err, :mmd_sqe, :mmd_mat, :is_mmd_sqe, :is_mmd_mat))
    for idx in steps
        _, _, mu_err, cov_err = Utils.get_moments_error(res.pts_final[idx], res.wts_final[idx], truth.mean_true, truth.cov_true)
        out[:mean_err][idx], out[:cov_err][idx] = mu_err, cov_err
        fid = res.fidelities[idx]
        pullback_quad = Inverse(res.comps[idx], zeros(0, length(truth.ref_wts[fid])), truth.ref_pts[fid])
        m = relative_mmds(truth, pullback_quad, truth.ref_wts[end])
        out[:mmd_sqe][idx], out[:mmd_mat][idx] = m.sqe, m.mat
        m_is = relative_mmds(truth, res.pts_final[idx], res.wts_final[idx])
        out[:is_mmd_sqe][idx], out[:is_mmd_mat][idx] = m_is.sqe, m_is.mat
    end
    (; (k => v for (k, v) in out)...)
end

## Example setups, matching the notebooks' settings

function _load_reference_quads(serial_prefix, fidelity_dirs)
    pts, wts, evals = Matrix{Float64}[], Vector{Float64}[], Vector{Float64}[]
    for d in fidelity_dirs
        p, w, e = Utils.get_reference_quad(joinpath(serial_prefix, d))
        push!(pts, p); push!(wts, vec(w)); push!(evals, vec(e))
    end
    pts, wts, evals
end

"§5.2, single-source diffusion (diffusion_single/diffusion_single_source.jl)."
function diffusion_single_setup()
    ex_dir = joinpath(@__DIR__, "diffusion_single")
    cd(ex_dir)  # MrHyDE input files use paths relative to the example directory
    params = ["xpos", "ypos"]
    obs_models = [ObservationInterface(joinpath(ex_dir, "input_$j.yaml"), params) for j in 0:2]
    obs_noise_var = 0.2^2
    orders = [4, 4, 5, 5, 3, 3, 7, 6]
    levels = [LevelSpec(; total_order=o, rng_source=(j == 7 ? 5 : nothing)) for (j, o) in zip(0:7, orders)]
    config = PipelineConfig(; name="diffusion_single", obs_models, obs_noise_var, dim=2, levels,
        temper_thresholds=[0.0, 0.5, 0.8, 1.0])
    serial_prefix = joinpath(FIGS_DIR, "diffusion_single", "serial")
    truth = make_truth(_load_reference_quads(serial_prefix, ["0", "1", "2"])..., obs_noise_var; mmd_length_scale=0.05)
    (; config, truth, original_seed=204820152)
end

"§5.5, Helmholtz (helmholtz/helmholtz.jl): single fidelity, 16 steps of 25 evaluations."
function helmholtz_setup()
    ex_dir = joinpath(@__DIR__, "helmholtz")
    cd(ex_dir)
    obs_models = [ObservationInterface("input.yaml", ["t0", "t1"])]
    obs_noise_var = 0.1 / 4^3
    orders = [4, 5, 5, 5, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10, 11, 13]
    levels = [LevelSpec(; total_order=o) for o in orders]
    config = PipelineConfig(; name="helmholtz", obs_models, obs_noise_var, dim=2, levels,
        temper_thresholds=[0.0, 1.0])
    serial_prefix = joinpath(FIGS_DIR, "helmholtz", "serial")
    ref = Utils.get_reference_quad(serial_prefix)
    truth = make_truth([ref[1]], [vec(ref[2])], [vec(ref[3])], obs_noise_var; mmd_length_scale=5e-2)
    (; config, truth, original_seed=28302832)
end

"""
§5.3, multi-source diffusion (diffusion_multi/diffusion_multisource.jl): fidelities on 8x8, 16x16
and 64x64 meshes, 7 steps of 25 evaluations. As in the notebook, steps 5 and 6 are forced to the
finest fidelity (`fidelity5 = 3`, `fidelity6 = 3`) instead of following the adaptive rule.
"""
function diffusion_multi_setup()
    ex_dir = joinpath(@__DIR__, "diffusion_multi")
    cd(ex_dir)
    params = ["xpos", "ypos"]
    obs_models = [ObservationInterface(joinpath(ex_dir, "input_$j.yaml"), params) for j in 0:2]
    obs_noise_var = 0.2^2
    orders = [4, 6, 6, 3, 3, 6, 7]
    levels = [LevelSpec(; total_order=o, fidelity=(j in (5, 6) ? 3 : nothing)) for (j, o) in zip(0:6, orders)]
    config = PipelineConfig(; name="diffusion_multi", obs_models, obs_noise_var, dim=2, levels,
        temper_thresholds=[0.0, 0.5, 0.8, 1.0])
    serial_prefix = joinpath(FIGS_DIR, "diffusion_multi", "serial")
    truth = make_truth(_load_reference_quads(serial_prefix, ["0", "1", "2"])..., obs_noise_var; mmd_length_scale=0.05)
    (; config, truth, original_seed=204820152)
end

"""
R2-12 comparison for §5.3: the same pipeline (steps, orders, n_j, penalties, seed) with every step
at the finest fidelity (64x64), i.e. single-fidelity tempering. Error metrics use the same truth.
"""
function diffusion_multi_hf_setup()
    s = diffusion_multi_setup()
    c = s.config
    levels = [LevelSpec(; N_eval=l.N_eval, total_order=l.total_order, L2=l.L2, maxiters=l.maxiters) for l in c.levels]
    config = PipelineConfig(; name="diffusion_multi_hf", obs_models=c.obs_models[end:end], c.obs_noise_var, c.dim,
        levels, temper_thresholds=[0.0, 1.0])
    (; config, s.truth, s.original_seed)
end

const SETUPS = Dict("diffusion_single" => diffusion_single_setup, "helmholtz" => helmholtz_setup,
    "diffusion_multi" => diffusion_multi_setup, "diffusion_multi_hf" => diffusion_multi_hf_setup)

"Everything worth keeping from a run, in plain arrays (readable with h5py)."
function save_run(fname, res, metrics; extra...)
    mkpath(dirname(fname))
    jldopen(fname, "w") do f
        for k in (:config_name, :seed, :fidelities, :betas, :rESS, :N_evals, :num_coeffs, :coeffs,
                :pts_final, :wts_final, :total_evals, :pde_time, :train_time, :train_loss,
                :evals_per_fidelity, :reuse, :quadrature, :L2, :wall_time)
            f[string(k)] = getfield(res, k)
        end
        for (k, v) in pairs(metrics)
            f["metrics/" * string(k)] = v
        end
        # Final MIS quadrature as matrices, for the Python comparison scripts
        f["final_pts"] = res.pts_final[end]
        f["final_wts"] = res.wts_final[end]
        for (k, v) in extra
            f[string(k)] = v
        end
    end
end
