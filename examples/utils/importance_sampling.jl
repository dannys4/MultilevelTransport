pde_eval_dict_T = Dict{Vector{Float64},Tuple{Float64,Float64}}

function power_heuristic(j::Int, points, dists, N_props, power=2)
    logpdf_k = Vector{Float64}(undef, size(points, 2))
    log_alphas = similar(logpdf_k)
    denoms = zeros(size(points, 2))
    for (k, dist_k) in enumerate(dists)
        logpdf_k .= 0.0
        logpdf!(logpdf_k, dist_k, points)
        k == j && (log_alphas .= logpdf_k)
        denoms .+= exp.(power * logpdf_k) * (N_props[k]^power) # Remember to exp the logpdf before normalizing
    end
    for idx in eachindex(log_alphas)
        log_alphas[idx] = log_alphas[idx] * (power - 1) + log(N_props[j]) * power - log(denoms[idx])
    end
    log_alphas
end

function multiple_importance_sampling(dim, temper_beta, obs_noise_var, dists, pde_eval_dicts, heuristic=power_heuristic)
    @assert length(dists) == length(pde_eval_dicts) "Must have same number of distributions and pde eval dictionaries, got $(length(dists)) and $(length(pde_eval_dicts))"
    M_dist = length(dists)
    Ns = map(length, pde_eval_dicts)
    N = sum(Ns)
    N_props = Ns / N

    # Create spaces for the points and weights
    points = Matrix{Float64}(undef, dim, N)
    weights = Vector{Float64}(undef, N)

    pt_idx = 1 # Index global across dicts
    # For each group of points
    for (j, dict) in enumerate(pde_eval_dicts)
        pt_start = pt_idx
        # Collect the points
        for (x_ij, (pde, _)) in dict
            points[:, pt_idx] .= x_ij
            weights[pt_idx] = -temper_beta * pde / (2obs_noise_var)
            pt_idx += 1
        end
        j_idxing = pt_start:(pt_idx-1)
        # Calculate the logpdf of each proposal on these points
        # and weight them according to the number of samples
        pts_j = points[:, pt_start:pt_idx-1]
        log_alphas = heuristic(j, pts_j, dists, N_props)
        for (alpha_idx, wt_idx) in enumerate(j_idxing)
            weights[wt_idx] = exp(weights[wt_idx] + log_alphas[alpha_idx]) # Use log for stable division
        end
    end
    weights ./= sum(weights)
    points, weights
end