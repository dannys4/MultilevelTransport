using MParT, MrHyDE, ProgressMeter

include("utils.jl")

function importance_sampling_iteration(rng, obs_model, dim, temper_beta,
    N_eval, prev_map, prev_pullback_dists, prev_eval_dicts, obs_noise_var)

    pts_reference = Utils.qmc_points(rng, dim, N_eval)
    pts_target = isnothing(prev_map) ? pts_reference : Inverse(prev_map, zeros(0, N_eval), pts_reference)
    logpdf_pts = zeros(N_eval)
    logpdf!(logpdf_pts, prev_pullback_dists[end], pts_targ)
    pde_eval_dict = Utils.pde_eval_dict_T()
    @showprogress for k in 1:N_eval
        pde_eval = observe(obs_model, pts_target[:,k])
        pde_eval_dict[pts_target[:,k]] = (pde_eval, logpdf_pts[k])
    end
    Utils.multiple_importance_sampling(dim, temper_beta, obs_noise_var, prev_pullback_dists, [prev_eval_dicts; pde_eval_dict7])
end

struct AnnealingSchedule{T,O}
    models::Vector{T}
    fidelities::Vector{Float64}
    N_evals::Vector{Int}
    betas::Vector{Float64}
    serial_prefix::String
    tm_orders::Vector{Int}
    L2_penalties::Vector{Float64}
    optimizer::O
    function AnnealingSchedule(model_paths::AbstractVector{<:AbstractString}, model_params::AbstractVector{<:AbstractString},
        model_prefix::AbstractString, args...)
        model_paths = map(Base.Fix1(joinpath, model_prefix), model_paths)
        models = map(Base.Fix2(ObservationInterface, model_params), model_paths)
        Mod_T = eltype(models)
        Opt_T = typeof(args[end])
        new{Mod_T, Opt_T}(models, args...)
    end
end

struct AnnealingResults{M,D,T}
    AS::AnnealingSchedule{T}
    maps::Vector{M}
    pullback_dists::Vector{D}
    eval_dicts::Vector{Dict{Vector{Float64},Tuple{Float64,Float64}}}
end

function multi_level_annealed_transport(rng, sched::AnnealingSchedule)
    
end