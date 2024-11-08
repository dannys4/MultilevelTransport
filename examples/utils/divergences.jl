using ProgressLogging

function calculate_reverse_KL(trimap_pullback, ref_quad_pts, ref_quad_wts, model_evals, temper_param, obs_noise_var; trimap_zero_tol=10eps(), target_zero_tol=100eps(), verbose=false)
    N = length(ref_quad_wts)
    logpdf_trimap = zeros(length(ref_quad_wts))
    logpdf!(logpdf_trimap, trimap_pullback, ref_quad_pts)
    logpdf_target = -temper_param * model_evals / (2 * obs_noise_var)
    target_quad_wts = map(1:N) do i
        exp(logpdf_target[i]) * ref_quad_wts[i]
    end

    normalizing_const = sum(target_quad_wts)
    target_quad_wts ./= normalizing_const
    log_normalizing_const = log(normalizing_const)
    sum(1:N) do i
        if exp(logpdf_trimap[i]) < trimap_zero_tol
            verbose && @warn "Found point $(ref_quad_pts[:,i]) with trimap density $(exp(logpdf_trimap[i])) and target density $(exp(logpdf_target[i]-log_normalizing_const))"
            return exp(logpdf_target[i] - log_normalizing_const) < target_zero_tol ? 0.0 : Inf
        end
        (logpdf_target[i] - log_normalizing_const - logpdf_trimap[i]) * target_quad_wts[i]
    end
end


function sinkhorn_div2(pts_mu::AbstractMatrix, wts_mu::AbstractVector,
    pts_nu::AbstractMatrix, wts_nu::AbstractVector, epsilon=0.01; kwargs...)

    # Check dimensionality
    d = size(pts_mu, 1)
    @assert d == size(pts_nu, 1) "Expected pts_mu, pts_nu to be same dimension. Got $d, $(size(pts_nu,1))"

    N_mu, N_nu = size(pts_mu, 2), size(pts_nu, 2)
    @assert N_mu == length(wts_mu) "Got $N_mu points and $(length(wts_mu)) for mu"
    @assert N_nu == length(wts_nu) "Got $N_nu points and $(length(wts_nu)) for nu"

    # Make distance matrices
    dist_mat_mu_mu = map(CartesianIndices((1:N_mu, 1:N_mu))) do idx
        sum(j -> abs2(pts_mu[j, idx[1]] - pts_mu[j, idx[2]]), 1:d)
    end
    dist_mat_mu_nu = map(CartesianIndices((1:N_mu, 1:N_nu))) do idx
        sum(j -> abs2(pts_mu[j, idx[1]] - pts_nu[j, idx[2]]), 1:d)
    end
    dist_mat_nu_nu = map(CartesianIndices((1:N_nu, 1:N_nu))) do idx
        sum(j -> abs2(pts_nu[j, idx[1]] - pts_nu[j, idx[2]]), 1:d)
    end

    sinkhorn_divergence(wts_mu, wts_nu, dist_mat_mu_nu, dist_mat_mu_mu, dist_mat_nu_nu, epsilon; kwargs...)
end

function quadrature_trimap_sinkhorn_div2(dim::Int, N_quad::Int, trimap,
    ref_quad_pts::AbstractMatrix, ref_quad_wts::AbstractVector, ref_quad_evals::AbstractVector,
    temper_beta::Real, obs_noise::Real; quad_method=:tensor_quad, rng=Random.GLOBAL_RNG,
    quad_args::Tuple=(), sinkhorn_args::Tuple=(), kwargs...)

    pts_map_ref, wts_map = nothing, nothing
    if quad_method == :tensor_quad
        pts_map_ref, wts_map = Utils.CreateTensorQuadrature(Int(sqrt(N_quad)), dim, quad_args...)
    elseif quad_method == :qmc
        pts_map_ref = Utils.qmc_points(rng, dim, N_quad, quad_args...)
        wts_map = fill(1 / N_quad, N_quad)
    elseif quad_method isa Function
        pts_map_ref, wts_map = quad_method(dim, N_quad, quad_args...)
    else
        throw(ArgumentError("Unexpected quadrature method $quad_method"))
    end

    # Get the appropriate quadratures
    pts_map = Inverse(trimap, zeros(0, length(wts_map)), pts_map_ref)
    target_quad_wts = exp.(log.(ref_quad_wts) - temper_beta * ref_quad_evals / (2obs_noise))
    target_quad_wts ./= sum(target_quad_wts)
    target_quad_pts = ref_quad_pts

    sinkhorn_div2(target_quad_pts, target_quad_wts, pts_map, wts_map, sinkhorn_args...; kwargs...)
end

function quadrature_sinkhorn_div2(left_quad_pts::AbstractMatrix, left_quad_wts::AbstractVector, left_quad_evals::AbstractVector, left_temper_beta::Real,
    right_quad_pts::AbstractMatrix, right_quad_wts::AbstractVector, right_quad_evals::AbstractVector, right_temper_beta::Real, obs_noise::Real;
    sinkhorn_args::Tuple=(), kwargs...)

    left_target_quad_wts = exp.(log.(left_quad_wts) - left_temper_beta * left_quad_evals / (2obs_noise))
    left_target_quad_wts ./= sum(left_target_quad_wts)

    right_target_quad_wts = exp.(log.(right_quad_wts) - right_temper_beta * right_quad_evals / (2obs_noise))
    right_target_quad_wts ./= sum(right_target_quad_wts)

    sinkhorn_div2(left_quad_pts, left_target_quad_wts, right_quad_pts, right_target_quad_wts, sinkhorn_args...; kwargs...)
end

function weighted_moments(pts, wts)
    mu = pts*wts
    mu, sum(1:length(wts)) do i
        wts[i]*(pts[:,i] - mu)*((pts[:,i]-mu)')
    end/(1-sum(x->x^2,wts))
end

function forstner_dist(A, B)
    gen_evals = eigvals(A, B)
    forstner = sum(x->log(x)^2, gen_evals)
    sqrt(forstner)
end

function get_moments_error(pts, wts, mean_true, cov_true)
    dim = size(pts,1)
    prior_mean, prior_cov = fill(0.5,dim), I(dim)/12
    prior_mean_dist = norm(prior_mean - mean_true)
    prior_cov_dist = Utils.forstner_dist(prior_cov, cov_true)
    mu, sigma = Utils.weighted_moments(pts, wts)
    mu_err = norm(mu - mean_true)
    mu_err /= prior_mean_dist > 100eps() ? prior_mean_dist : 1.
    sigma_err = Utils.forstner_dist(sigma, cov_true)
    sigma_err /= prior_cov_dist > 100eps() ? prior_cov_dist : 1.
    mu, sigma, mu_err, sigma_err
end

function relative_MMDs(length_scale, all_pullbacks_quad_pts, pullback_quad_wts, pts_true, wts_true, pts_prior, wts_prior;
    sqe_kernel=SquaredExponentialKernel(;length_scale), mat_kernel=MaternKernel(;length_scale), )

    sqe_mmd, mat_mmd = [(pts,wts)->mmd(k, pts, wts, pts_true, wts_true) for k in [sqe_kernel, mat_kernel]]
    sqe_prior, mat_prior = [k_mmd(pts_prior, wts_prior) for k_mmd in [sqe_mmd, mat_mmd]]
    @progress sqe_mmds = [sqe_mmd(all_pullbacks_quad_pts[j-1], pullback_quad_wts) for j in 1:length(all_pullbacks_quad_pts)]
    @progress mat_mmds = [mat_mmd(all_pullbacks_quad_pts[j-1], pullback_quad_wts) for j in 1:length(all_pullbacks_quad_pts)]
    sqe_rel_mmds = sqe_mmds/sqe_prior
    mat_rel_mmds = mat_mmds/mat_prior
    sqe_mmd, mat_mmd, sqe_prior, mat_prior, sqe_rel_mmds, mat_rel_mmds
end