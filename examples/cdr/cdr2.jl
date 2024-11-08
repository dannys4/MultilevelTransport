### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 25ce2fb0-6648-11ef-3117-4f9b1e0c843d
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ d1458acf-bbe5-4ec4-a352-94f31faf2c0e
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, JLD2, SparseQuadrature, ProgressLogging; import MultiIndexing

# ╔═╡ 34005596-a2bf-4a65-8b01-04d0108a7b38
begin
	using Folds
	abstract type AbstractKernel end

	function (k::AbstractKernel)(x,y)
		kernel_eval(k, x, y)
	end
	
	## Kernel examples: Matern and Gaussian
	function euclidean_dist(x,y)
	    d = length(x)
	    sq_dist = sum(1:d) do i
	        abs2(x[i]-y[i])
	    end
	    sqrt(sq_dist)
	end
	
	struct MaternKernel{D} <: AbstractKernel
		length_scale::Float64
		length_scale_bounds::Tuple{Float64,Float64}
		nu::Float64
		dist::D
		function MaternKernel(;length_scale=1.0,length_scale_bounds=(1e-5,1e5),nu=1.5,dist::_D=euclidean_dist) where {_D}
			new{_D}(length_scale, length_scale_bounds, nu, dist)
		end
	end
	
	# Replicated from scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/8a2d5ffa0512873a75da608eb14832253979ec44/sklearn/gaussian_process/kernels.py#L1682
	function kernel_eval(k::MaternKernel, x1::AbstractVector, x2::AbstractVector)
		d = max(k.dist(x1,x2)/k.length_scale, eps())
		if k.nu == 0.5
			return exp(-d)
		elseif k.nu == 1.5
			scaled_dist = sqrt(3)*d
			e_m_dist = exp(-scaled_dist)
			return muladd(e_m_dist, scaled_dist, e_m_dist)
		elseif k.nu == 2.5
			scaled_dist = sqrt(5)*d
			return (1 + scaled_dist + scaled_dist^2/3)*exp(-scaled_dist)
		elseif k.nu == Inf
			return exp(-d^2/2)
		else
			nu_scale = sqrt(2*k.nu)
			scaled_dist = d*nu_scale
			nu_exp = (2. ^(1. - k.nu)) / gamma(k.nu)
			raised_dist = (scaled_dist) ^ nu_exp
			try
				return besselk(k.nu, scaled_dist)*raised_dist
			catch e
				@info "" x1
				@info "" x2
				@info "" d k.nu nu_scale scaled_dist nu_exp raised_dist
				rethrow(e)
			end
		end
	end
	
	struct SquaredExponentialKernel <: AbstractKernel
		scale::Float64
		function SquaredExponentialKernel(;length_scale=1.)
			new(1/(2length_scale))
		end
	end
	
	function kernel_eval(k::SquaredExponentialKernel, x1::AbstractVector, x2::AbstractVector)
		d = length(x1)
		dist2 = sum(1:d) do i
			abs2(x1[i]-x2[i])
		end
		exp(-dist2*k.scale)
	end
	
	
	function mmd(kernel_fcn, pts_X::AbstractMatrix, wts_X::AbstractVector, pts_Y::AbstractMatrix, wts_Y::AbstractVector)
	    N_X, N_Y = length(wts_X), length(wts_Y)
		N_max = max(N_X, N_Y)
	    k_xx = Folds.sum(1:(N_X*(N_X+1))÷2) do ij
	        @inbounds begin
	            # Solve for j by inverting the sum formula: j*(j-1)/2 < linear_index <= j*(j+1)/2
		        j = ceil(Int, (sqrt(8 * ij + 1) - 1) / 2)
		        
		        # Calculate i using the relation i = linear_index - sum of previous rows
		        i = ij - (j * (j - 1)) ÷ 2
	            x_i, x_j = @views pts_X[:,i], pts_X[:, j]
	            (2 - (i == j)) * wts_X[i] * wts_X[j] * kernel_fcn(x_i, x_j)
	        end
	    end
	    k_yy = Folds.sum(1:(N_Y*(N_Y+1))÷2) do ij
	        @inbounds begin
	            # Solve for j by inverting the sum formula: j*(j-1)/2 < linear_index <= j*(j+1)/2
		        j = ceil(Int, (sqrt(8 * ij + 1) - 1) / 2)
		        
		        # Calculate i using the relation i = linear_index - sum of previous rows
		        i = ij - (j * (j - 1)) ÷ 2
	            y_i, y_j = @views pts_Y[:, i], pts_Y[:, j]
	            (2 - (i == j)) * wts_Y[i] * wts_Y[j] * kernel_fcn(y_i, y_j)
	        end
	    end
	    k_xy = Folds.sum(CartesianIndices((1:N_X, 1:N_Y))) do ij
	        @inbounds begin    
	            i, j = ij[1], ij[2]
	            x_i, y_j = @views pts_X[:, i], pts_Y[:, j]
	            wts_X[i] * wts_Y[j] * kernel_fcn(x_i, y_j)
	        end
	    end
	    k_xx + k_yy - 2k_xy
	end
	md"### Add MMD"
end

# ╔═╡ db34c892-49c5-41e8-a8c2-f410a7c24409
begin
	img_prefix = "/root/figs/cdr/"
	serial_prefix = joinpath(img_prefix,"serial/")
	include("../utils.jl")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
	sensor_data = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
	md"### Assorted script-wide variables"
end;

# ╔═╡ 74d79cee-b1e6-42da-b9cb-3a3e1fa4e93d
html"""
<style>
	@media screen {
		main {
			margin: 0 auto;
			max-width: 2000px;
    		padding-left: max(100px, 5%);
    		padding-right: max(100px, 5%); 
            # 383px to accomodate TableOfContents(aside=true)
		}
	}
pluto-helpbox {
    width: 40vw;
}
</style>
"""

# ╔═╡ baf4a341-c305-4408-adf0-7c16d581b857
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos2", "ypos2","xpos1", "ypos1"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_noise_var = 0.4^2
	dim = length(params)
	use_serialized = true
	rng = Xoshiro(820482)
	md"### Initialize variables and MrHyDE models"
end

# ╔═╡ f3367696-08b2-4f42-b08f-7927e66cf69b
begin
	N_fine_grid_1d = 7
	fine_grid = range(0, 1, length=N_fine_grid_1d)
	cartesian_idxs_fine_grid = CartesianIndices(ntuple(_->1:length(fine_grid),dim))
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:dim]] for idx in cartesian_idxs_fine_grid]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	
	if use_serialized
		fine_grid_obs_fname = Utils.find_most_recent_files(["fine_grid_obs"], readdir(img_prefix), "jld2")
		@load img_prefix*fine_grid_obs_fname[] fine_grid_obs
	else
		fine_grid_obs_fname = joinpath(img_prefix,"fine_grid_obs_$(now()).jld2")
		fine_grid_obs = map(_->zeros(size(cartesian_idxs_fine_grid)), eachindex(obs_interfaces))
		@progress for idx in CartesianIndices( (eachindex(fine_grid_mesh),eachindex(obs_interfaces)) )
			pt_idx, interface_idx = idx[1], idx[2]
			arr_idx = cartesian_idxs_fine_grid[pt_idx]
			interface = obs_interfaces[interface_idx]
			fine_grid_obs[interface_idx][arr_idx] = observe(interface, fine_grid_mesh[pt_idx])
		end
		@save fine_grid_obs_fname fine_grid_obs
	end
end;

# ╔═╡ 11a5299d-dad8-4007-9374-ed9bc2352276
begin
	N_pullback_1d = 9
	density_floor = 1e-7
	ref_distribution = product_distribution(fill(Uniform(),dim))
	
	fine_grid_pullback = range(0,1,length=N_pullback_1d)
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:N_pullback_1d,dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	md"### Variables for transport maps"
end

# ╔═╡ 898059fd-fa4f-40c6-a2eb-8401608c6eda
begin
	reference_quad_points = Matrix{Float64}[]
	reference_quad_weights = Vector{Float64}[]
	reference_quad_evals = Vector{Float64}[]
	for j in 0:2
		files_j = joinpath(serial_prefix, string(j))
		pattern = r"^quad_evals_ALL"
		all_quads = filter(filename -> occursin(pattern, filename), readdir(files_j))
		# TODO CHOOSE MOST RECENT
		@load joinpath(files_j,all_quads[1]) all_evals
		all_evals_nested = all_evals # Alias
		# Each eval: (index, point, weight, eval)
		all_evals = Tuple{Int64, Vector{Float64}, Float64, Float64}[]
		for core_evals in all_evals_nested
			for cache in core_evals
				append!(all_evals, cache)
			end
		end
		points = reduce(hcat, t[2] for t in all_evals)
		weights = reduce(vcat, t[3] for t in all_evals)
		evals = reduce(vcat, t[4] for t in all_evals)
		push!(reference_quad_points, points)
		push!(reference_quad_weights, weights)
		push!(reference_quad_evals, evals)
	end
	function calculate_reverse_KL(trimap_pullback, ref_quad_pts, ref_quad_wts, model_evals, temper_param, obs_noise_var; trimap_zero_tol = 10eps(), target_zero_tol = 100eps(), verbose = false)
		N = length(ref_quad_wts)
		logpdf_trimap = similar(ref_quad_wts)
		logpdf!(logpdf_trimap, trimap_pullback, ref_quad_pts)
		logpdf_target = -temper_param*model_evals/(2*obs_noise_var)
		target_quad_wts = map(1:N) do i
			exp(logpdf_target[i]) * ref_quad_wts[i]
		end
		normalizing_const = sum(target_quad_wts)
		target_quad_wts ./= normalizing_const
		log_normalizing_const = log(normalizing_const)
		sum(1:N) do i
			if exp(logpdf_trimap[i]) < trimap_zero_tol
				verbose && @warn "Found point $(ref_quad_pts[:,i]) with trimap density $(exp(logpdf_trimap[i])) and target density $(exp(logpdf_target[i]-log_normalizing_const))"
				return exp(logpdf_target[i] - log_normalizing_const) < target_zero_tol ? 0. : Inf
			end
			(logpdf_target[i] - log_normalizing_const - logpdf_trimap[i])*target_quad_wts[i]
		end
	end
	md"### Add KL divergence capabilities"
end

# ╔═╡ 5df5085e-c8ed-4df6-8836-26c10cb0b74b
begin
	biasing_dists = [Distribution[] for _ in eachindex(obs_interfaces)]
	eval_dicts = [Utils.pde_eval_dict_T[] for _ in eachindex(obs_interfaces)]
	pullback_quads = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, fidelity, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820))
		pullback_samps = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[fidelity])), reference_quad_points[fidelity])
		pullback_quads[level] = pullback_quad
		fig_pullback_samps = Utils.scattermat(pullback_samps, lims=(0.,1.), opacity=0.15, markersize=4)
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
end

# ╔═╡ 2644a831-d7a3-4623-a1f0-3ea20b255b8a
optimizer = Utils.Nesterov()

# ╔═╡ 7b0fc6f2-8590-4467-b584-3dc0bbfbab93
begin
	function create_quad_fig(pts, wts, level::Int)
		fig = Figure(size=(800,850))
		gl = fig[1,1] = GridLayout()
		pts_markersize = 20sqrt.(abs.(wts)/maximum(abs.(wts)))
		Utils.scattermat(pts, color=wts, add_hist=false, markersize = pts_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $ %$level $", gridlayout = gl)
		Colorbar(fig[1,2], colorrange=extrema(wts))
		saveFigure("quad$level", fig)
		fig
	end
	
	function create_norm_const_true(ref_weights, ref_evals, temper_beta, obs_noise)
		likelihood = exp.(-temper_beta*vec(ref_evals)/(2obs_noise))
		likelihood'vec(ref_weights)
	end
	
	function target_plot(dim, fine_grid, grid_obs, temper_beta, obs_noise, norm_const, level, img_prefix; hidedecorations=true, colorbar=true, kwargs...)
		dens = exp.(-temper_beta*grid_obs/(2obs_noise) .- log(norm_const))
		Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens)..., "density_evals_$level", img_prefix, title=L"True likelihood $\pi_%$level$"; hidedecorations, colorbar, kwargs...)
	end
	function target_plot(fidelity, temper_beta, level_label; kwargs...)
		norm_const = create_norm_const_true(reference_quad_weights[fidelity], reference_quad_evals[fidelity], temper_beta, obs_noise_var)
		target_plot(dim, fine_grid, fine_grid_obs[fidelity], temper_beta, obs_noise_var, norm_const, level_label, img_prefix; plot_type=:heatmap, kwargs...)
	end
	md"### Assorted figure utilities"
end

# ╔═╡ 06db06c0-ff82-4f67-8621-f40ecada6717
target_plot(1, 1., 0)

# ╔═╡ 379888b9-ea65-4b36-ae75-811a622bc573
target_plot(2, 1., 1)

# ╔═╡ ce2c4fa9-76fb-4820-b867-35ac98c20b4c
target_plot(3, 1., 2)

# ╔═╡ ac267cda-a9f8-4a1b-8526-0115a18d534c
begin
	fidelity0 = 1
	N_eval0 = 100
	Random.seed!(rng, 204820152) # TODO: Remove
	pts0 = Utils.qmc_points(rng, dim, N_eval0)
	pde_eval_dict0 = Utils.pde_eval_dict_T()
	@progress for j in axes(pts0,2)
		pde_eval = observe(obs_interfaces[fidelity0], pts0[:,j])
		pde_eval_dict0[pts0[:,j]] = (pde_eval,0.)
	end
	push!(biasing_dists[fidelity0], ref_distribution)
	push!(eval_dicts[fidelity0], pde_eval_dict0)
end

# ╔═╡ c9e6ad4e-5eca-4a86-9bbe-da93a7cf377b
begin
	temper_beta0=0.25
	pts0_final, wts0_final = Utils.multiple_importance_sampling(dim, temper_beta0, obs_noise_var, biasing_dists[fidelity0], eval_dicts[fidelity0])
	@info "Level 0: $(length(wts0_final)) total evaluations"
end

# ╔═╡ 8910481c-c767-426b-a2ae-723be0b1bb97
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ 52124005-c74a-47f9-9f52-c55ca8f52da5
begin
	total_order_0 = 4
	L2_0 = 1e-3
	maxiters_0 = 1_000
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0), serialize_prefix=serialize_prefix_0)
end

# ╔═╡ 67f01c1c-0d21-43fa-a496-ce2f28a4961a
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution);

# ╔═╡ e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
begin
	pullback_logpdf0 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf0, pullback_trimap0, fine_grid_pullback_mesh_mat)
	pullback_logpdf0 = reshape(pullback_logpdf0, ntuple(_->length(fine_grid_pullback), dim))

	marginals_1d_pullback0, marginals_2d_pullback0 = Utils.get_all_marginal_densities(exp.(pullback_logpdf0))
end

# ╔═╡ 07390648-cfa1-4605-8c83-afdf44eb77f0
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback0, marginals_2d_pullback0, "pullback_evals0", img_prefix, title=L"S^\sharp_0\eta", hidedecorations=true)

# ╔═╡ ab90d04f-2129-484e-9579-1d9a670862ed
target_plot(fidelity0, temper_beta0, 0)

# ╔═╡ 94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
begin
	kl_0_to_end = calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_0^\sharp\eta\|\pi_6) = %$kl_0_to_end"
end

# ╔═╡ bd176b0f-2ad0-48db-b64e-7297492de0dc
pullback_samples(trimap0, fidelity0, 0)

# ╔═╡ a83dfaa0-3f6c-4129-9d93-f201d7ac947f
# begin
# 	N_samp_pullback0 = 5000
# 	sample_pullback0 = Inverse(trimap0, zeros(0, N_samp_pullback0), rand(Xoshiro(204828), dim, N_samp_pullback0))
# 	pullback_quad0 = Inverse(trimap0, zeros(0, length(reference_quad_weights[fidelity0])), reference_quad_points[fidelity0])
# 	pullback_quads[0] = pullback_quad0
# end

# ╔═╡ c273ad21-8d9d-4363-bb81-f8317132dc82
# Utils.scattermat(sample_pullback0, lims=(0.,1.), opacity=0.2)

# ╔═╡ 72c5fbc9-3305-48d3-b534-f99a4fa8e05b
begin
	N_eval1 = 100
	fidelity1 = 2
	Random.seed!(rng, 28402834) # TODO: Remove. Just need reproducibility for now
	pts1_ref = Utils.qmc_points(rng, dim, N_eval1)
	pts1_targ = Inverse(trimap0, zeros(0,N_eval1), pts1_ref)
	logpdf_pts1 = zeros(N_eval1)
	logpdf!(logpdf_pts1, pullback_trimap0, pts1_targ)
	pde_eval_dict1 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval1
		pde_eval = observe(obs_interfaces[fidelity1],pts1_targ[:,j])
		pde_eval_dict1[pts1_targ[:,j]] = (pde_eval,logpdf_pts1[j])
	end
	push!(biasing_dists[fidelity1], pullback_trimap0)
	push!(eval_dicts[fidelity1], pde_eval_dict1)
end

# ╔═╡ d3f8b91d-2cf0-4a5e-b28b-aefd456e4eca
begin
	temper_beta1 = 0.4
	pts1_final, wts1_final = Utils.multiple_importance_sampling(dim, temper_beta1, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1])
	@info "Level 1: $(length(wts1_final)) total evaluations"
end

# ╔═╡ 9a9b30e7-e671-4c7d-b49e-f03b45207393
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ ca85129d-b642-4615-ab48-63c183733fa2
begin
	total_order_1 = 4
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	L2_1 = 1e-1
	maxiters_1 = 100
	trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
end

# ╔═╡ 70d965db-90a7-48a2-a4a9-312e8255eb18
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 1e14bdd4-bb10-42c4-8c5c-101edbe001fe
begin
	pullback_logpdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
	pullback_logpdf1 = reshape(pullback_logpdf1, ntuple(_->length(fine_grid_pullback), dim))

	marginals_1d_pullback1, marginals_2d_pullback1 = Utils.get_all_marginal_densities(exp.(pullback_logpdf1))
end;

# ╔═╡ 3d8dc5fe-1829-46db-9217-18ca44bbd186
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback1, marginals_2d_pullback1, "pullback_evals1", img_prefix, title=L"S_1\eta", hidedecorations=true)

# ╔═╡ 513cfda0-4736-4428-96ab-6bb326e6beee
target_plot(fidelity1, temper_beta1, 1)

# ╔═╡ 26beb364-5048-4780-831c-bb058ab5cdd1
begin
	kl_1_to_end = calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_6) = %$kl_1_to_end"
end

# ╔═╡ 58726836-ab3e-4ee6-8a74-faf23d0cfcf6
# begin
# 	N_pullback1 = 5000
# 	pullback_samps1 = Inverse(trimap1_comp, zeros(0, N_pullback1), rand(Xoshiro(204828), dim, N_pullback1))
# 	pullback_quad1 = Inverse(trimap1_comp, zeros(0, length(reference_quad_weights[fidelity1])), reference_quad_points[fidelity1])
# 	pullback_quads[1] = pullback_quad1
# end

# ╔═╡ 54254796-c289-4e89-9f3e-0b3bc82c425d
# Utils.scattermat(pullback_samps2, lims=(0.,1.), opacity=0.15, markersize=4)

# ╔═╡ da4dc58d-3e6e-4b2c-a889-a446d4327cf8
pullback_samples(trimap1_comp, fidelity1, 1)

# ╔═╡ 5bb4379d-7167-4953-b837-43e5464d02a8
begin
	N_eval2 = 50
	fidelity2 = 2
	Random.seed!(rng, 75721894) #TODO: Remove, just needed for now
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2)
	pts2_targ = Inverse(trimap1_comp, zeros(0,N_eval2), pts2_ref)
	logpdf_pts2 = zeros(N_eval2)
	logpdf!(logpdf_pts2, pullback_trimap1, pts2_targ)
	pde_eval_dict2 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval2
		pde_eval = observe(obs_interfaces[fidelity2],pts2_targ[:,j])
		pde_eval_dict2[pts2_targ[:,j]] = (pde_eval,logpdf_pts2[j])
	end
	push!(biasing_dists[fidelity2], pullback_trimap1)
	push!(eval_dicts[fidelity2], pde_eval_dict2)
end

# ╔═╡ 5d0f90ba-268e-4691-9146-2ba87313341c
begin
	temper_beta2 = 0.5
	pts2_final, wts2_final = Utils.multiple_importance_sampling(dim, temper_beta2, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2])
end

# ╔═╡ c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ 06dea2c7-f47a-4205-8956-9bdbaf45b2ca
begin
	total_order_2 = 4
	maxiters_2 = 1_000
	L2_2 = 1e-3
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
end

# ╔═╡ 4c29437a-ce14-4c4f-8aa2-63b1010d24ed
begin
	trimap2_comp = trimap2 #ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 64cd9031-cf69-423e-b16e-6af8fbfbeb70
Int(numCoeffs(trimap2)), length(wts2_final)

# ╔═╡ fc8df1a3-0383-4979-89b8-8dd79c5272be
begin
	pullback_logpdf2 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf2, pullback_trimap2, fine_grid_pullback_mesh_mat)
	pullback_logpdf2 = reshape(pullback_logpdf2, ntuple(Returns(N_pullback_1d), dim))
	marginals_1d_pullback2, marginals_2d_pullback2 = Utils.get_all_marginal_densities(exp.(pullback_logpdf2))
end

# ╔═╡ 15bdf595-4d90-4f9a-8646-33c48c969138
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_evals2", img_prefix, title=L"\overline{S}^\sharp_2\eta", hidedecorations=true)

# ╔═╡ 74d6d989-e07a-4bdb-bf40-7f8e47b634fe
target_plot(fidelity2, temper_beta2, 2)

# ╔═╡ 6f89efd6-eb60-4c55-a680-c62917ba4a90
begin
	kl_2_to_end = calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_2^\sharp\eta\|\pi_6) = %$kl_2_to_end"
end

# ╔═╡ 2db5c949-d693-4893-8eef-d943472423b4
pullback_samples(trimap2_comp, fidelity2, 2)

# ╔═╡ 08968bd6-8226-4d8e-bbb9-3fbac446175e
# begin
# 	N_pullback2 = 5000
# 	pullback_samps2 = Inverse(trimap2_comp, zeros(0,N_pullback2), rand(Xoshiro(280248), dim, N_pullback2))
# 	pullback_quad2 = Inverse(trimap2_comp, zeros(0, length(reference_quad_weights[fidelity2])), reference_quad_points[fidelity2])
# 	pullback_quads[2] = pullback_quad2
# end

# ╔═╡ f5df0f99-9bfe-4ad5-b03c-b8ac220a6ed6
# Utils.scattermat(pullback_samps2, opacity=0.2, markersize=4, lims=(0.,1.))

# ╔═╡ 554f6b74-c564-4020-92bc-fdf5b96d9d9f
begin
	N_eval3 = 100
	fidelity3 = 3
	Random.seed!(rng, 7578572) #TODO: Remove, just needed for now
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3)
	pts3_targ = Inverse(trimap2_comp, zeros(0,N_eval3), pts3_ref)
	logpdf_pts3 = zeros(N_eval3)
	logpdf!(logpdf_pts3, pullback_trimap2, pts3_targ)
	pde_eval_dict3 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval3
		pde_eval = observe(obs_interfaces[fidelity2], pts3_targ[:,j])
		pde_eval_dict3[pts3_targ[:,j]] = (pde_eval, logpdf_pts3[j])
	end
	push!(biasing_dists[fidelity3], pullback_trimap2)
	push!(eval_dicts[fidelity3], pde_eval_dict3)
end

# ╔═╡ ba6bd178-cdee-4ead-a8c2-b38b88edbd0e
begin
	temper_beta3 = 0.55
	pts3_final, wts3_final = Utils.multiple_importance_sampling(dim, temper_beta3, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3])
	@info "Total evaluations, step 3: $(length(wts3_final))"
end

# ╔═╡ 372d3efe-41e5-4799-96aa-0c8b92f624e1
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ 9d970a78-3593-4c27-af6d-3fcc7a91ca63
begin
	total_order_3 = 4
	L2_3 = 1e-1
	maxiters_3 = 500
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
end

# ╔═╡ 367e0455-666c-4e1d-b7b9-1bff5bd594df
begin
	trimap3_comp = ComposedMap([trimap3, trimap2_comp]) #ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 5ba922c8-2d98-42be-8b8d-0078451859df
begin
	pullback_logpdf3 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf3, pullback_trimap3, fine_grid_pullback_mesh_mat)
	pullback_logpdf3 = reshape(pullback_logpdf3, ntuple(Returns(N_pullback_1d), dim))
	marginals_1d_pullback3, marginals_2d_pullback3 = Utils.get_all_marginal_densities(exp.(pullback_logpdf3))
end

# ╔═╡ e13c3ed4-03cf-49a7-8b46-5485b05ef82d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_evals3", img_prefix, title=L"\overline{S}^\sharp_3\eta", hidedecorations=true)

# ╔═╡ d8881047-8adf-4dc8-9f45-65668711a08c
target_plot(fidelity3, temper_beta3, 3)

# ╔═╡ 58849336-1ec1-4085-9cf7-fdcd3b9563ed
pullback_samples(trimap3_comp, fidelity3, 3)

# ╔═╡ 91e6271f-23a1-4885-bc9e-8e3b1285e869
begin
	kl_3_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_6) = %$kl_3_to_end"
end

# ╔═╡ 7f371bbc-e924-415d-a290-194d04af1d7d
# begin
# 	N_pullback3 = 5000
# 	pullback_samps3 = Inverse(trimap3_comp, zeros(0, N_pullback3), rand(Xoshiro(280248), dim, N_pullback3))
# 	pullback_quad3 = Inverse(trimap3_comp, zeros(0, length(reference_quad_weights[fidelity3])), reference_quad_points[fidelity3])
# 	pullback_quads[3] = pullback_quad3
# end

# ╔═╡ 0c161ddb-2a1e-4ab8-b2f8-c33c959f6e44
# Utils.scattermat(pullback_samps3, opacity=0.2, markersize=4, lims=(0.,1.))

# ╔═╡ b2b5050b-6414-48cf-9cd2-4ee3971a17d8
begin
	N_eval4 = 75
	fidelity4 = 3
	Random.seed!(rng, 626491) #TODO: Remove, just needed for now
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4)
	pts4_targ = Inverse(trimap3_comp, zeros(0,N_eval4), pts4_ref)
	logpdf_pts4 = zeros(N_eval4)
	logpdf!(logpdf_pts4, pullback_trimap3, pts4_targ)
	pde_eval_dict4 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval4
		pde_eval = observe(obs_interfaces[fidelity4], pts4_targ[:,j])
		pde_eval_dict4[pts4_targ[:,j]] = (pde_eval, logpdf_pts4[j])
	end
	push!(biasing_dists[fidelity4], pullback_trimap3)
	push!(eval_dicts[fidelity4], pde_eval_dict4)
end

# ╔═╡ a4710459-8cae-442c-8023-1ecc38ee077d
begin
	temper_beta4 = 0.75
	pts4_final, wts4_final = Utils.multiple_importance_sampling(dim, temper_beta4, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4])
	@info "Total evaluations, step 4: $(length(wts4_final))"
end

# ╔═╡ 5cb2cd8e-68b9-455f-a260-870c4b9febb6
create_quad_fig(pts4_final, wts4_final, 4)

# ╔═╡ 3d62c797-da94-4c89-aac0-c8833e27825a
begin
	total_order_4 = 5
	L2_4 = 1e-2
	maxiters_4 = 1000
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
end

# ╔═╡ 2e2cda05-7323-4e90-9cb0-7f742006e459
begin
	trimap4_comp = trimap4 #ComposedMap([trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Now we create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ 124792a4-d6f1-4ddb-98d1-c970affdb126
begin
	pullback_logpdf4 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf4, pullback_trimap4, fine_grid_pullback_mesh_mat)
	pullback_logpdf4 = reshape(pullback_logpdf4, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback4, marginals_2d_pullback4 = Utils.get_all_marginal_densities(exp.(pullback_logpdf4))
end

# ╔═╡ 4c690818-98eb-4253-a0f1-69065c7962e6
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback4, marginals_2d_pullback4, "pullback_evals4", img_prefix, title=L"\overline{S}^\sharp_4\eta", hidedecorations=true)

# ╔═╡ eab00444-53e7-4aca-8292-3594a63666db
target_plot(fidelity4, temper_beta4, 4)

# ╔═╡ 0db43618-5483-48ba-bea1-33e84448667e
pullback_samples(trimap4_comp, fidelity4, 4)

# ╔═╡ f1f4e966-3d77-47bf-8472-85c50e7283d4
# begin
# 	N_pullback4 = 5000
# 	pullback_samps4 = Inverse(trimap4_comp, zeros(0, N_pullback4), rand(Xoshiro(280248), dim, N_pullback4))
# 	pullback_quad4 = Inverse(trimap4_comp, zeros(0, length(reference_quad_weights[fidelity4])), reference_quad_points[fidelity4])
# 	pullback_quads[4] = pullback_quad4
# end

# ╔═╡ 21bb9d9a-6269-497f-a1be-0948e6ded6c4
# Utils.scattermat(pullback_samps4, opacity=0.2, markersize=4, lims=(0.,1.))

# ╔═╡ 1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
begin
	kl_4_to_end = calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_6) = %$kl_4_to_end"
end

# ╔═╡ 2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
begin
	N_eval5 = 50
	fidelity5 = 3
	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
	pts5_ref = Utils.qmc_points(rng, dim, N_eval5)
	pts5_targ = Inverse(trimap4_comp, zeros(0,N_eval5), pts5_ref)
	logpdf_pts5 = zeros(N_eval5)
	logpdf!(logpdf_pts5, pullback_trimap4, pts5_targ)
	pde_eval_dict5 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval5
		pde_eval = observe(obs_interfaces[fidelity5], pts5_targ[:,j])
		pde_eval_dict5[pts5_targ[:,j]] = (pde_eval, logpdf_pts5[j])
	end
	push!(biasing_dists[fidelity5], pullback_trimap4)
	push!(eval_dicts[fidelity5], pde_eval_dict5)
end

# ╔═╡ 8e46a10f-e193-4d84-87b8-5037bced98e6
begin
	temper_beta5 = 0.85
	pts5_final, wts5_final = Utils.multiple_importance_sampling(dim, temper_beta5, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5])
	@info "Total evaluations, step 5: $(length(wts5_final))"
end

# ╔═╡ c0accf21-63bb-4e78-8998-8aca6ad87eca
create_quad_fig(pts5_final, wts5_final, 5)

# ╔═╡ bf9b8786-2ef2-4b7e-97b2-27922a5c2578
begin
	total_order_5 = 6
	L2_5 = 1e-3
	maxiters_5 = 1_000
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
end

# ╔═╡ 7a11d5bb-ec5d-4a43-9ac2-38859f3b71fd
length(wts5_final), Int(numCoeffs(trimap5))

# ╔═╡ f1a09fd3-1005-4108-8458-9c3085f99a57
begin
	trimap5_comp = trimap5 # ComposedMap([trimap5, trimap4_comp])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Now we create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ a8eccd02-4573-4a57-aff4-172d29018c27
begin
	pullback_logpdf5 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf5, pullback_trimap5, fine_grid_pullback_mesh_mat)
	pullback_logpdf5 = reshape(pullback_logpdf5, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback5, marginals_2d_pullback5 = Utils.get_all_marginal_densities(exp.(pullback_logpdf5))
end

# ╔═╡ abad2a4d-5603-449b-8d15-0f8c60438c4d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback5, marginals_2d_pullback5, "pullback_evals5", img_prefix, title=L"\overline{S}^\sharp_5\eta", hidedecorations=true)

# ╔═╡ cbf82fe9-e1d5-4aea-9136-73756395c336
target_plot(fidelity5, temper_beta5, 5)

# ╔═╡ b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
begin
	kl_5_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_6) = %$kl_5_to_end"
end

# ╔═╡ ee62006e-3b5e-4fa6-90ad-842dcfc90717
pullback_samples(trimap5_comp, fidelity5, 5)

# ╔═╡ b613f064-800f-4d7c-acd4-2341e7337c34
# begin
# 	N_pullback5 = 5000
# 	pullback_samps5 = Inverse(trimap5_comp, zeros(0, N_pullback5), rand(Xoshiro(280248), dim, N_pullback5))
# 	pullback_quad5 = Inverse(trimap5_comp, zeros(0, length(reference_quad_weights[fidelity5])), reference_quad_points[fidelity5])
# 	pullback_quads[5] = pullback_quad5
# end

# ╔═╡ 48da0f52-6cae-4236-a81c-19f66158f0c9
# Utils.scattermat(pullback_samps4, opacity=0.2, markersize=4, lims=(0.,1.))

# ╔═╡ 025c6e16-1879-4457-a0de-e0cf5b969bc8
begin
	N_eval6 = 100
	fidelity6 = 3
	Random.seed!(rng, 56218562) #TODO: Remove, just needed for now
	pts6_ref = Utils.qmc_points(rng, dim, N_eval6)
	pts6_targ = Inverse(trimap5_comp, zeros(0,N_eval6), pts6_ref)
	logpdf_pts6 = zeros(N_eval6)
	logpdf!(logpdf_pts6, pullback_trimap5, pts6_targ)
	pde_eval_dict6 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval6
		pde_eval = observe(obs_interfaces[fidelity6], pts6_targ[:,j])
		pde_eval_dict6[pts6_targ[:,j]] = (pde_eval, logpdf_pts6[j])
	end
	push!(biasing_dists[fidelity6], pullback_trimap5)
	push!(eval_dicts[fidelity6], pde_eval_dict6)
end

# ╔═╡ 735133f0-61a6-45ab-9e72-66f9ee97c442
begin
	temper_beta6 = 0.95
	pts6_final, wts6_final = Utils.multiple_importance_sampling(dim, temper_beta6, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6])
	@info "Total evaluations, step 6: $(length(wts6_final))"
end

# ╔═╡ f0218058-d1a4-4b70-b1dd-0aa0375bf47c
create_quad_fig(pts6_final, wts6_final, 6)

# ╔═╡ 1c29244f-b0dc-4278-98c3-08ab03b02130
# begin
# 	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
# 	integral_fcn6 = create_integral_fcn(temper_beta6, obs_interfaces[3], trimap5_comp, pullback_trimap5)
	
# 	pts6 = Utils.qmc_points(rng, dim, N_eval6)
# 	eval_dict6 = Dict{Vector{Float64},Float64}()
# 	@progress for j in axes(pts6,2)
# 		eval_dict6[pts6[:,j]] = integral_fcn6(pts6[:,j])
# 	end
	
# 	wts6_final = [eval_dict6[pts6[:,j]] for j in axes(pts6,2)]
# 	wts6_final ./= sum(wts6_final)
# 	pts6_final = Inverse(trimap5_comp, zeros(0, N_eval6), pts6)
	
# 	@info "Level 6 total evaluations: $(length(eval_dict6))"
# end

# ╔═╡ 7b21a62a-b0c9-4fd5-9fab-4a4b20dd2c30
begin
	total_order_6 = 6
	L2_6 = 1e-3
	maxiters_6 = 1_000
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	trimap6,_ = Utils.TrainTransport_UniformRef(total_order_6, pts6_final, wts6_final, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
end

# ╔═╡ 61e98f1b-0068-46d4-a804-253eb6625009
begin
	trimap6_comp = trimap6 #ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Now we create $\overline{S}_6 = \overline{S}_5\circ S_6$"
end

# ╔═╡ 21091000-6167-4488-a6c1-866435daa91e
begin
	pullback_logpdf6 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf6, pullback_trimap6, fine_grid_pullback_mesh_mat)
	pullback_logpdf6 = reshape(pullback_logpdf6, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback6, marginals_2d_pullback6 = Utils.get_all_marginal_densities(exp.(pullback_logpdf6))
end

# ╔═╡ e1840887-3764-465a-90cb-f3cc81f18808
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback6, marginals_2d_pullback6, "pullback_evals6", img_prefix, title=L"\overline{S}^\sharp_6\eta", hidedecorations=true)

# ╔═╡ a138715c-1821-4864-b350-7cd1465a47ae
target_plot(fidelity6, temper_beta6, 6)

# ╔═╡ c0d863ba-68db-443a-8970-556cc7b6374a
begin
	kl_6_to_end = calculate_reverse_KL(pullback_trimap6, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_M) = %$kl_6_to_end"
end

# ╔═╡ 280e278d-5ff2-4bd7-abc8-a501cb298667
pullback_samples(trimap6_comp, fidelity6, 6)

# ╔═╡ 8f461eaf-4ecf-4941-a18b-40591aa002a4
# begin
# 	S_6_pr, S_M_6, S_6_tri6, S_M_tri6, loss_str6 = print_distances(trimap6_comp, temper_beta6, fidelity6, 6, maxiter=10_000)
# 	loss_str6
# end

# ╔═╡ 753f9309-4176-4f0f-b17c-c74189183bb5
# begin
# 	N_pullback6 = 5000
# 	pullback_samps6 = Inverse(trimap6_comp, zeros(0, N_pullback6), rand(Xoshiro(280248), dim, N_pullback6))
# 	pullback_quad6 = Inverse(trimap6_comp, zeros(0, length(reference_quad_weights[fidelity6])), reference_quad_points[fidelity6])
# 	pullback_quads[6] = pullback_quad6
# end

# ╔═╡ 7b6965de-2621-4cec-bea5-5a6f3afd2e18
# Utils.scattermat(pullback_samps6, lims=(0.,1.), opacity=0.1, markersize=5)

# ╔═╡ e7cb5f4d-7a35-4910-8a17-5fa868e63ce6
begin
	N_eval7 = 50
	fidelity7 = 3
	Random.seed!(rng, 656572) #TODO: Remove, just needed for now
	pts7_ref = Utils.qmc_points(rng, dim, N_eval7)
	pts7_targ = Inverse(trimap6_comp, zeros(0,N_eval7), pts7_ref)
	logpdf_pts7 = zeros(N_eval7)
	logpdf!(logpdf_pts7, pullback_trimap6, pts7_targ)
	pde_eval_dict7 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval7
		pde_eval = observe(obs_interfaces[fidelity7], pts7_targ[:,j])
		pde_eval_dict7[pts7_targ[:,j]] = (pde_eval, logpdf_pts7[j])
	end
	push!(biasing_dists[fidelity7], pullback_trimap6)
	push!(eval_dicts[fidelity7], pde_eval_dict7)
end

# ╔═╡ e67982f5-4007-453d-a619-8ca125de303e
begin
	temper_beta7 = 1.0
	pts7_final, wts7_final = Utils.multiple_importance_sampling(dim, temper_beta7, obs_noise_var, biasing_dists[fidelity7], eval_dicts[fidelity7])
	@info "Total evaluations, step 7: $(length(wts7_final))"
end

# ╔═╡ 83d3aac7-1d1b-4936-9548-92b1fae16bd8
create_quad_fig(pts7_final, wts7_final, 7)

# ╔═╡ 4d2f3729-9d38-486a-8ce5-b7a301b1aa67
begin
	total_order_7 = 6
	L2_7 = 1e-3
	maxiters_7 = 2000
	serialize_prefix_7 = joinpath(img_prefix, "serial/7/")
	trimap7,_ = Utils.TrainTransport_UniformRef(total_order_7, pts7_final, wts7_final, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
end

# ╔═╡ 0119441a-c37c-490a-a565-dcbf940c4ce3
Int(numCoeffs(trimap7)), length(wts7_final)

# ╔═╡ 5b1a9a1f-2bc2-4262-8b16-946b08023938
begin
	trimap7_comp = trimap7 #ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap7 = Utils.PullbackDistribution(trimap7_comp, ref_distribution)
	md"Now we create $\overline{S}_7$"
end

# ╔═╡ 18330db4-ea04-42ff-85ac-2dc8d397c90c
begin
	pullback_logpdf7 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf7, pullback_trimap7, fine_grid_pullback_mesh_mat)
	pullback_logpdf7 = reshape(pullback_logpdf7, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback7, marginals_2d_pullback7 = Utils.get_all_marginal_densities(exp.(pullback_logpdf7))
end

# ╔═╡ 7d07dca1-617f-4f12-bf2f-88dd9d021d19
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback7, marginals_2d_pullback7, "pullback_evals7", img_prefix, title=L"\overline{S}^\sharp_7\eta", hidedecorations=true, plot_type=:heatmap)

# ╔═╡ 3c3072b5-9a9a-4095-b990-c55f111c635e
target_plot(fidelity7, temper_beta7, 7, plot_type=:contourf)

# ╔═╡ 02696131-2bee-42e0-929d-fbbb7ea825e5
pullback_samples(trimap7_comp, fidelity7, 7)

# ╔═╡ ab5db279-636d-441c-ac74-f0eb38d087b3
_,MAP_idx = findmax(pullback_logpdf7)

# ╔═╡ 99ed27dc-1d21-4d0c-9399-452610ea6fc6
begin
	MAP_dict = Dict(name[[1,end]]=>fine_grid_pullback[MAP_idx[j]] for (j,name) in enumerate(params))
end

# ╔═╡ 09e4d3e9-0c71-4a79-862b-e7bffc67aa69
md"""The actual initial condition source locations are

``(x_1,y_1) = (0.45, 0.80),\quad(x_2,y_2) = (0.20,0.55)``
"""

# ╔═╡ 9a4f238a-8a5a-4adf-a44f-9fe8884f4d6d
begin
	kl_7_to_end = calculate_reverse_KL(pullback_trimap7, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_7^\sharp\eta\|\pi_M) = %$kl_7_to_end"
end

# ╔═╡ a5d1bfed-8781-4aa4-9628-2881b2d99cb0
# begin
# 	N_pullback7 = 5000
# 	pullback_samps7 = Inverse(trimap7_comp, zeros(0, N_pullback7), rand(Xoshiro(280248), dim, N_pullback7))
# 	pullback_quad7 = Inverse(trimap7_comp, zeros(0, length(reference_quad_weights[fidelity7])), reference_quad_points[fidelity7])
# 	pullback_quads[7] = pullback_quad7
# end

# ╔═╡ b6d1242d-e468-4eaf-b3b2-305e16b85587
# Utils.scattermat(pullback_samps7, lims=(0.,1.), opacity=0.1, markersize=5)

# ╔═╡ dae7a0f7-4edd-424e-9368-9dddefb8aa93
# mean(pullback_samps7, dims=2)[:]

# ╔═╡ fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
N_eval_total = N_eval0+N_eval1+N_eval2+N_eval3+N_eval4+N_eval5+N_eval6+N_eval7

# ╔═╡ e01ef9f5-9129-47b1-a0bb-04343c8804fe
begin
	likelihood_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var))
	posterior_wts = likelihood_wts .* reference_quad_weights[3]
	posterior_wts ./= sum(posterior_wts)
	posterior_pts = reference_quad_points[3][[3,4,1,2],:]
	ref_mean = posterior_pts*posterior_wts
	ref_cov = sum(1:length(posterior_wts)) do i
		posterior_wts[i]*(posterior_pts[:,i] - ref_mean)*((posterior_pts[:,i]-ref_mean)')
	end/(1-sum(x->x^2,posterior_wts))
	@info "" ref_mean ref_cov
end

# ╔═╡ bb780121-62bf-4c10-a3f2-1429fc798973
heatmap(ref_cov, axis=(;aspect=1))

# ╔═╡ 0d4066b1-2268-4fb6-9885-7cf7c124c2a4
function simple_marginalize(pts, wts)
	margin_pts = []
	margin_wts = []
	for (j,(pt, wt)) in enumerate(zip(eachcol(pts), wts))
		pt = collect(pt)
		margin_idx = findfirst(isequal(pt), margin_pts)
		if isnothing(margin_idx)
			push!(margin_pts, pt)
			push!(margin_wts, wt)
		end
	end
	reduce(hcat, margin_pts), margin_wts
end

# ╔═╡ f7ee6b75-6950-4d0a-a934-f2e0555bfaa1
# posterior1_pts, posterior1_wts = simple_marginalize(posterior_pts[1:2,:], posterior_wts)

# ╔═╡ ad13269e-0195-48e4-bcb1-ca9b4ad66a7d
# scatter(posterior1_pts, markersize=15posterior1_wts/maximum(posterior1_wts), axis=(;aspect=1., limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))

# ╔═╡ 29de8828-33d5-4b15-a37c-de1830cdd12e
# scatter(posterior1_pts, color=(:blue, 0.3), markersize=12sqrt.(posterior1_wts/maximum(posterior1_wts)), axis=(;aspect=1., limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))

# ╔═╡ 9f6cfedb-61db-4e5c-9dee-61e2df901ce0
p_mean = (posterior_pts*posterior_wts); p_var = ((posterior_pts .- p_mean).^2 * posterior_wts); p_mean, p_var

# ╔═╡ 2f1891b7-b583-44b1-9371-bb0331f11b9b
IS_p7_mean = pts7_final*wts7_final; IS_p7_var = (pts7_final .- IS_p7_mean).^2 * wts7_final; IS_p7_mean, IS_p7_var

# ╔═╡ b615ec08-0f17-4971-9326-e0972df7139f
# TM_p7_mean = mean(pullback_samps7, dims=2)[:]; TM_p7_var = var(pullback_samps7, dims=2)[:]; TM_p7_mean, TM_p7_var

# ╔═╡ a3020a36-3746-4299-9b47-1dfc9e33890d
# (;IS_mean_err=norm(IS_p7_mean - p_mean)/norm(p_mean), IS_var_err=norm(IS_p7_var - p_var)/norm(p_var), TM_mean_err=norm(TM_p7_mean - p_mean)/norm(p_mean), TM_var_err=norm(TM_p7_var - p_var)/norm(p_var))

# ╔═╡ bcd3ce1b-fb0a-411c-9874-00c7a38b5c50
begin
	pts_final = [pts0_final, pts1_final, pts2_final, pts3_final, pts4_final, pts5_final, pts6_final, pts7_final]
	wts_final = [wts0_final, wts1_final, wts2_final, wts3_final, wts4_final, wts5_final, wts6_final, wts7_final]
	moments_errors = [Utils.get_moments_error(quad..., ref_mean, ref_cov) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ d821b37b-d4bd-43db-a1dc-35c1d9f64606
# begin
# 	length_scale = 5e-2
# 	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[end], posterior_pts, posterior_wts, reference_quad_points[end], reference_quad_weights[end])[5:6]
# end

# ╔═╡ 1c32b2bc-51e1-4fd2-879f-e68580c0e9d9
# begin
# 	length_scale = 1e-1
# 	sqe_kernel = SquaredExponentialKernel(;length_scale)
# 	mat_kernel = MaternKernel(;length_scale)
# 	sqe_mmd, mat_mmd = [(pts,wts)->mmd(k, pts, wts, posterior_pts, posterior_wts) for k in [sqe_kernel, mat_kernel]]
# 	sqe_prior, mat_prior = [k_mmd(reference_quad_points[1], reference_quad_weights[1]) for k_mmd in [sqe_mmd, mat_mmd]]
# 	@progress sqe_mmds = [sqe_mmd(pullback_quads[j-1], reference_quad_weights[1]) for j in 1:length(pullback_quads)]
# 	@progress mat_mmds = [mat_mmd(pullback_quads[j-1], reference_quad_weights[1]) for j in 1:length(pullback_quads)]
# end

# ╔═╡ 09387c8b-89c4-4106-9f52-221961171fb4
begin
	length_scale = 1e-1
	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[end], posterior_pts, posterior_wts, reference_quad_points[end], reference_quad_weights[end])[5:6]
end

# ╔═╡ 51e7e9e7-1654-4f68-b197-60d4b23bdc05
# rel_sqe_mmd, rel_mat_mmd = sqe_mmds / sqe_prior, mat_mmds / mat_prior

# ╔═╡ 6321c45b-3ebb-4e2f-9662-f3facf4db438
# begin
# 	N_steps, N_metrics = length(pts_final), 4
# 	cols = Makie.wong_colors()
# 	mmd_table = (;
# 		N_metrics=N_metrics,
# 		metric_names = ["RMSE", "Forstner", "Squared Exponential MMD", "Matern-1.5 MMD"],
# 		value=reduce(hcat, [IS_mean_errs,IS_cov_errs,rel_mat_mmd,rel_sqe_mmd]), 
# 		group=reduce(hcat, fill(j,N_steps) for j in 1:N_metrics),
# 		category=reduce(hcat, 0:N_steps-1 for _ in 1:N_metrics)
# 	)
# 	fig_mmd = Figure(size=(800,600))
# 	ax_mmd = Axis(fig_mmd[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\frac{d(\hat{\pi}_j,\pi_M)}{d(\pi_\theta,\pi_M)}$")
# 	barplot!(mmd_table.category[:], mmd_table.value[:], dodge=mmd_table.group[:], color=cols[mmd_table.group[:]])
# 	fig_mmd_labels = [L"\mathbb{E}[X]", L"\mathbb{C}\mathrm{ov}[X]", L"MMD, $M_{1.5}$ kernel", L"MMD, $G$ kernel"]
# 	fig_mmd_elements = [PolyElement(polycolor = cols[i]) for i in 1:length(fig_mmd_labels)]
# 	legend_mmd = Legend(fig_mmd[1,1], fig_mmd_elements, fig_mmd_labels, L"Error metric$ $",
#         tellheight = false,
#         tellwidth = false,
#         margin = (10, 10, 10, 10),
#         halign = :right, valign = :top, orientation = :vertical)
# 	legend_mmd.nbanks=2
# 	fig_mmd
# end

# ╔═╡ ccf308f4-387e-4009-8a31-98cbb7875d80
begin
	error_table, fig_errors = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
	fig_errors
end

# ╔═╡ e4b47b8c-8e64-4753-8740-5308616c53de
Utils.print_markdown_table(error_table)

# ╔═╡ 1eedd38e-34cb-4abb-99ed-402acd6388b6
Utils.print_latex_table(error_table)

# ╔═╡ 3778e110-e29f-44de-ae88-42ab053ae49e
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	function hyperparam_vector(j, prefixes=["fidelity", "temper_beta", "N_eval", "L2_", "total_order_", "maxiters_"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ bf2cd189-874c-45d5-a645-3e5da0a22e73
begin
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", raw"$n_j$", "TM Order", raw"$\lambda_j$", "Opt. steps"],
		values=reduce(vcat, hyperparam_vector(k)' for k in 0:7)
	)
	Utils.print_latex_table(hyperparam_table)
end

# ╔═╡ f8289393-2c1e-48dc-bacb-908754e8c58b
# KDE approximation from samples
function KDE_from_samples(samples::AbstractMatrix, weights::AbstractVector, bandwidth::Real)
    d,n = size(samples)
    inv_sigma_sq = -1/(2(bandwidth^2))
    function eval_KDE(x::AbstractMatrix)
        d_x, n_x = size(x)
        @assert d_x == d "Dimension mismatch: expected $d, got $d_x"
        out = zeros(n_x)
		@inbounds begin
	        Threads.@threads for i in 1:n_x
	            x_i = @view x[:,i]
	            out[i] = sum(1:n) do j
	                norm_sq = 0.
	                for k in 1:d
	                    norm_sq += (x_i[k] - samples[k,j])^2
	                end
	                exp(norm_sq * inv_sigma_sq)*weights[j]
	            end / (bandwidth * sqrt(2 * pi))^d
	        end
		end
        out
    end
    eval_KDE
end

# ╔═╡ 594a07d2-1567-40a3-be99-0c69de1adc3f
function KDE_marginals(samples, weights, bandwidth, grid_pts1d = nothing; layout_handle = nothing, N_levels=10, fig_size=(550,500), title=nothing, plot_kwargs...)
	d, N = size(samples)
    if isnothing(grid_pts1d)
        grid_pts1d = range(0., 1., length=100)
    end
    grid_pts2d = reduce(hcat, [g1, g2] for g1 in grid_pts1d, g2 in grid_pts1d)
	@assert N == length(weights) "samples and weights must match dimensions. Expected $N, got $(length(weights))"
	ticks=([0.,0.5,1.],["0","0.5","1"])
	min_val_1d, max_val_1d = Inf, -Inf
	min_val_2d, max_val_2d = Inf, -Inf
    kde_vals_1d = Matrix{Float64}(undef, d, length(grid_pts1d))
    kde_vals_2d = []
    # Calculate all the KDEs before doing a plotting loop
    for row in 1:d
        for col in 1:row-1
            kde_row_col = KDE_from_samples(samples[[col,row],:], weights, bandwidth)
            push!(kde_vals_2d,kde_row_col(grid_pts2d))
            min_val_2d = min(min_val_2d, minimum(kde_vals_2d[end]))
            max_val_2d = max(max_val_2d, maximum(kde_vals_2d[end]))
        end
        kde_row = KDE_from_samples(samples[row:row,:], weights, bandwidth)
        kde_vals_1d[row,:] = kde_row(grid_pts1d')
        min_val_1d = min(min_val_1d, minimum(@view(kde_vals_1d[row,:])))
        max_val_1d = max(max_val_1d, maximum(@view(kde_vals_1d[row,:])))
    end
    # Plot the KDEs
	fig = nothing
	if isnothing(layout_handle)
		fig = Figure(size=fig_size)
		layout_handle = fig[1,1] = GridLayout()
	end
	gl = layout_handle # alias
    levels = range(min_val_2d, max_val_2d, length=N_levels)
    row_col_idx = 1
	for row in 1:d
		for col in 1:row-1
			xlabel = row == d ? L"\theta_%$col" : ""
			ylabel = col == 1 ? L"\theta_%$row" : ""
            ax_row_col = Axis(gl[row,col],
				xticks=ticks, yticks=ticks;
				xlabel, ylabel, limits=(0.,1.,0.,1.)
			)
			row != d && hidexdecorations!(ax_row_col)
			col != 1 && hideydecorations!(ax_row_col)
            density_row_col = kde_vals_2d[row_col_idx]
            contourf!(ax_row_col, grid_pts2d[1,:], grid_pts2d[2,:], density_row_col; levels)
            row_col_idx += 1
		end
        # Create 1d KDE density at fig[row,row]
		xlabel = row == d ? L"\theta_%$4" : ""
        ax_row = Axis(gl[row,row], xticks=ticks, limits=(0.,1.,0.,1.05max_val_1d); xlabel)
		hideydecorations!(ax_row, ticks=(row!=1), ticklabels=(row!=1))
		hidexdecorations!(ax_row, ticks=(row!=d), ticklabels=(row!=d), label=(row!=d))
        density_row = kde_vals_1d[row,:]
        lines!(ax_row, grid_pts1d, density_row, color=:blue, linewidth=2)
	end
	Colorbar(gl[:,end+1], colorrange=(min_val_2d,max_val_2d))
    if !isnothing(title)
        Label(gl[0, :], title, fontsize=20)
    end
    colgap!(gl, 13)
    rowgap!(gl, 13)
    fig
end

# ╔═╡ 13a0969b-73d7-4e4b-a924-08341f68d5ac
begin
	fig = Figure(size=(1000,1000))
	for ell in 1:length(obs_interfaces)
		pts_ell, wts_ell, evals_ell = reference_quad_points[ell], reference_quad_weights[ell], reference_quad_evals[ell]
		pts_ell = pts_ell[[3,4,1,2],:] # Reorder
		rewts_ell = wts_ell .* exp.(-evals_ell/(2obs_noise_var))
		rewts_ell ./= sum(rewts_ell)
		_, cov_ell = Utils.weighted_moments(pts_ell, rewts_ell)
		bandwidth_ell = mean(sqrt.(diag(cov_ell)))*(length(rewts_ell)^(-1/6))
		gl_rows = (1:2) .+ 2(ell>2)
		gl_cols = ell == 1 ? (1:2) : ell == 2 ? (3:4) : (2:3)
		gl = fig[gl_rows, gl_cols] = GridLayout()
		ell_level = ell - 1
		KDE_marginals(pts_ell, rewts_ell, bandwidth_ell; layout_handle=gl, title=L"\pi^{\mathbf{y}^*}_%$ell_level")
	end
	saveFigure("density_KDE", fig)
	fig
end

# ╔═╡ Cell order:
# ╠═25ce2fb0-6648-11ef-3117-4f9b1e0c843d
# ╟─74d79cee-b1e6-42da-b9cb-3a3e1fa4e93d
# ╠═d1458acf-bbe5-4ec4-a352-94f31faf2c0e
# ╠═db34c892-49c5-41e8-a8c2-f410a7c24409
# ╠═baf4a341-c305-4408-adf0-7c16d581b857
# ╠═f3367696-08b2-4f42-b08f-7927e66cf69b
# ╠═5df5085e-c8ed-4df6-8836-26c10cb0b74b
# ╟─11a5299d-dad8-4007-9374-ed9bc2352276
# ╟─898059fd-fa4f-40c6-a2eb-8401608c6eda
# ╠═2644a831-d7a3-4623-a1f0-3ea20b255b8a
# ╟─7b0fc6f2-8590-4467-b584-3dc0bbfbab93
# ╠═06db06c0-ff82-4f67-8621-f40ecada6717
# ╟─379888b9-ea65-4b36-ae75-811a622bc573
# ╟─ce2c4fa9-76fb-4820-b867-35ac98c20b4c
# ╠═ac267cda-a9f8-4a1b-8526-0115a18d534c
# ╠═c9e6ad4e-5eca-4a86-9bbe-da93a7cf377b
# ╟─8910481c-c767-426b-a2ae-723be0b1bb97
# ╠═52124005-c74a-47f9-9f52-c55ca8f52da5
# ╠═67f01c1c-0d21-43fa-a496-ce2f28a4961a
# ╠═e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
# ╟─07390648-cfa1-4605-8c83-afdf44eb77f0
# ╠═ab90d04f-2129-484e-9579-1d9a670862ed
# ╟─94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
# ╠═bd176b0f-2ad0-48db-b64e-7297492de0dc
# ╟─a83dfaa0-3f6c-4129-9d93-f201d7ac947f
# ╟─c273ad21-8d9d-4363-bb81-f8317132dc82
# ╠═72c5fbc9-3305-48d3-b534-f99a4fa8e05b
# ╠═d3f8b91d-2cf0-4a5e-b28b-aefd456e4eca
# ╟─9a9b30e7-e671-4c7d-b49e-f03b45207393
# ╠═ca85129d-b642-4615-ab48-63c183733fa2
# ╠═70d965db-90a7-48a2-a4a9-312e8255eb18
# ╠═1e14bdd4-bb10-42c4-8c5c-101edbe001fe
# ╟─3d8dc5fe-1829-46db-9217-18ca44bbd186
# ╟─513cfda0-4736-4428-96ab-6bb326e6beee
# ╟─26beb364-5048-4780-831c-bb058ab5cdd1
# ╟─58726836-ab3e-4ee6-8a74-faf23d0cfcf6
# ╟─54254796-c289-4e89-9f3e-0b3bc82c425d
# ╟─da4dc58d-3e6e-4b2c-a889-a446d4327cf8
# ╠═5bb4379d-7167-4953-b837-43e5464d02a8
# ╠═5d0f90ba-268e-4691-9146-2ba87313341c
# ╟─c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
# ╠═06dea2c7-f47a-4205-8956-9bdbaf45b2ca
# ╠═4c29437a-ce14-4c4f-8aa2-63b1010d24ed
# ╠═64cd9031-cf69-423e-b16e-6af8fbfbeb70
# ╠═fc8df1a3-0383-4979-89b8-8dd79c5272be
# ╟─15bdf595-4d90-4f9a-8646-33c48c969138
# ╟─74d6d989-e07a-4bdb-bf40-7f8e47b634fe
# ╟─6f89efd6-eb60-4c55-a680-c62917ba4a90
# ╟─2db5c949-d693-4893-8eef-d943472423b4
# ╟─08968bd6-8226-4d8e-bbb9-3fbac446175e
# ╟─f5df0f99-9bfe-4ad5-b03c-b8ac220a6ed6
# ╠═554f6b74-c564-4020-92bc-fdf5b96d9d9f
# ╠═ba6bd178-cdee-4ead-a8c2-b38b88edbd0e
# ╟─372d3efe-41e5-4799-96aa-0c8b92f624e1
# ╠═9d970a78-3593-4c27-af6d-3fcc7a91ca63
# ╠═367e0455-666c-4e1d-b7b9-1bff5bd594df
# ╠═5ba922c8-2d98-42be-8b8d-0078451859df
# ╟─e13c3ed4-03cf-49a7-8b46-5485b05ef82d
# ╟─d8881047-8adf-4dc8-9f45-65668711a08c
# ╟─58849336-1ec1-4085-9cf7-fdcd3b9563ed
# ╟─91e6271f-23a1-4885-bc9e-8e3b1285e869
# ╟─7f371bbc-e924-415d-a290-194d04af1d7d
# ╟─0c161ddb-2a1e-4ab8-b2f8-c33c959f6e44
# ╠═b2b5050b-6414-48cf-9cd2-4ee3971a17d8
# ╠═a4710459-8cae-442c-8023-1ecc38ee077d
# ╟─5cb2cd8e-68b9-455f-a260-870c4b9febb6
# ╠═3d62c797-da94-4c89-aac0-c8833e27825a
# ╠═2e2cda05-7323-4e90-9cb0-7f742006e459
# ╠═124792a4-d6f1-4ddb-98d1-c970affdb126
# ╟─4c690818-98eb-4253-a0f1-69065c7962e6
# ╟─eab00444-53e7-4aca-8292-3594a63666db
# ╟─0db43618-5483-48ba-bea1-33e84448667e
# ╟─f1f4e966-3d77-47bf-8472-85c50e7283d4
# ╟─21bb9d9a-6269-497f-a1be-0948e6ded6c4
# ╟─1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
# ╠═2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
# ╠═8e46a10f-e193-4d84-87b8-5037bced98e6
# ╟─c0accf21-63bb-4e78-8998-8aca6ad87eca
# ╠═bf9b8786-2ef2-4b7e-97b2-27922a5c2578
# ╠═7a11d5bb-ec5d-4a43-9ac2-38859f3b71fd
# ╠═f1a09fd3-1005-4108-8458-9c3085f99a57
# ╠═a8eccd02-4573-4a57-aff4-172d29018c27
# ╟─abad2a4d-5603-449b-8d15-0f8c60438c4d
# ╟─cbf82fe9-e1d5-4aea-9136-73756395c336
# ╟─b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
# ╟─ee62006e-3b5e-4fa6-90ad-842dcfc90717
# ╟─b613f064-800f-4d7c-acd4-2341e7337c34
# ╟─48da0f52-6cae-4236-a81c-19f66158f0c9
# ╠═025c6e16-1879-4457-a0de-e0cf5b969bc8
# ╠═735133f0-61a6-45ab-9e72-66f9ee97c442
# ╟─f0218058-d1a4-4b70-b1dd-0aa0375bf47c
# ╟─1c29244f-b0dc-4278-98c3-08ab03b02130
# ╠═7b21a62a-b0c9-4fd5-9fab-4a4b20dd2c30
# ╠═61e98f1b-0068-46d4-a804-253eb6625009
# ╠═21091000-6167-4488-a6c1-866435daa91e
# ╠═e1840887-3764-465a-90cb-f3cc81f18808
# ╟─a138715c-1821-4864-b350-7cd1465a47ae
# ╟─c0d863ba-68db-443a-8970-556cc7b6374a
# ╟─280e278d-5ff2-4bd7-abc8-a501cb298667
# ╟─8f461eaf-4ecf-4941-a18b-40591aa002a4
# ╟─753f9309-4176-4f0f-b17c-c74189183bb5
# ╟─7b6965de-2621-4cec-bea5-5a6f3afd2e18
# ╠═e7cb5f4d-7a35-4910-8a17-5fa868e63ce6
# ╠═e67982f5-4007-453d-a619-8ca125de303e
# ╠═83d3aac7-1d1b-4936-9548-92b1fae16bd8
# ╠═4d2f3729-9d38-486a-8ce5-b7a301b1aa67
# ╠═0119441a-c37c-490a-a565-dcbf940c4ce3
# ╠═5b1a9a1f-2bc2-4262-8b16-946b08023938
# ╠═18330db4-ea04-42ff-85ac-2dc8d397c90c
# ╠═7d07dca1-617f-4f12-bf2f-88dd9d021d19
# ╟─3c3072b5-9a9a-4095-b990-c55f111c635e
# ╟─02696131-2bee-42e0-929d-fbbb7ea825e5
# ╠═ab5db279-636d-441c-ac74-f0eb38d087b3
# ╠═99ed27dc-1d21-4d0c-9399-452610ea6fc6
# ╟─09e4d3e9-0c71-4a79-862b-e7bffc67aa69
# ╟─9a4f238a-8a5a-4adf-a44f-9fe8884f4d6d
# ╟─a5d1bfed-8781-4aa4-9628-2881b2d99cb0
# ╟─b6d1242d-e468-4eaf-b3b2-305e16b85587
# ╠═dae7a0f7-4edd-424e-9368-9dddefb8aa93
# ╠═fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
# ╠═e01ef9f5-9129-47b1-a0bb-04343c8804fe
# ╠═bb780121-62bf-4c10-a3f2-1429fc798973
# ╟─0d4066b1-2268-4fb6-9885-7cf7c124c2a4
# ╟─f7ee6b75-6950-4d0a-a934-f2e0555bfaa1
# ╟─ad13269e-0195-48e4-bcb1-ca9b4ad66a7d
# ╟─29de8828-33d5-4b15-a37c-de1830cdd12e
# ╠═9f6cfedb-61db-4e5c-9dee-61e2df901ce0
# ╠═2f1891b7-b583-44b1-9371-bb0331f11b9b
# ╟─b615ec08-0f17-4971-9326-e0972df7139f
# ╟─a3020a36-3746-4299-9b47-1dfc9e33890d
# ╠═bcd3ce1b-fb0a-411c-9874-00c7a38b5c50
# ╟─34005596-a2bf-4a65-8b01-04d0108a7b38
# ╠═d821b37b-d4bd-43db-a1dc-35c1d9f64606
# ╠═1c32b2bc-51e1-4fd2-879f-e68580c0e9d9
# ╠═09387c8b-89c4-4106-9f52-221961171fb4
# ╟─51e7e9e7-1654-4f68-b197-60d4b23bdc05
# ╟─6321c45b-3ebb-4e2f-9662-f3facf4db438
# ╠═ccf308f4-387e-4009-8a31-98cbb7875d80
# ╠═e4b47b8c-8e64-4753-8740-5308616c53de
# ╠═1eedd38e-34cb-4abb-99ed-402acd6388b6
# ╠═3778e110-e29f-44de-ae88-42ab053ae49e
# ╠═bf2cd189-874c-45d5-a645-3e5da0a22e73
# ╟─f8289393-2c1e-48dc-bacb-908754e8c58b
# ╟─594a07d2-1567-40a3-be99-0c69de1adc3f
# ╟─13a0969b-73d7-4e4b-a924-08341f68d5ac
