### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 87b364a6-42e5-11ef-2c20-0908d93340b4
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, JLD2, ProgressLogging, SparseQuadrature; import MultiIndexing

# ╔═╡ b0fd5474-620f-47c5-905b-21f1aaeec745
begin
	img_prefix = "/root/figs/helmholtz/"
	serial_prefix = joinpath(img_prefix,"serial/")
	include("../utils.jl")
	ureal = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
end

# ╔═╡ 5a93d456-557c-4613-a73a-d2c0877e870f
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
</style>
"""

# ╔═╡ 1f51d7be-c753-4e82-b16f-192640a3e42b
begin
	fig_states = Figure(size=(500,500))
	ax_real = Axis(fig_states[1,end], title=L"Solution $u$", aspect=1., titlesize=18)
	hreal = heatmap!(ax_real, sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1])
	scatter!(ax_real, [0.3], [0.3], markersize=18, color=:red)
	Colorbar(fig_states[1,end+1], hreal)
	saveFigure("true_soln", fig_states)
	fig_states
end

# ╔═╡ 80a21c45-8c80-4588-bd3a-e305a41e3efe
begin
	pde_params = ["t0", "t1"]
	rng = Xoshiro(2840282)
	obs_interface = ObservationInterface("input.yaml", pde_params)
	# pde_solver = Utils.MrHyDEPool("input.yaml", pde_params)
	dim = length(pde_params)
	use_serialized=true
	reference_quad_points, reference_quad_weights, reference_quad_evals = Utils.get_reference_quad(serial_prefix)
	obs_vars = reshape([0.1/(4^j) for j in 0:3], 2, 2)
	obs_noise_var = obs_vars[end]
	ref_distribution = product_distribution(fill(Uniform(),dim))
end

# ╔═╡ 4a692257-2328-43d2-9604-cf888e1deabd
begin
	grid_1d = grid_2d = obs_grid = nothing
	observation_grid_fname = joinpath(img_prefix,"observation_grid.jld2")
	if 	use_serialized
		@load observation_grid_fname grid_1d grid_2d obs_grid
	else
		grid_1d = 0:0.025:1.0
		grid_2d = reduce(hcat, [g1,g2] for g1 in grid_1d, g2 in grid_1d)
		obs_grid = Vector{Float64}(undef, size(grid_2d,2))
		@progress for j in eachindex(obs_grid)
			obs_grid[j] = observe(obs_interface, grid_2d[:,j])
		end
		@save observation_grid_fname grid_1d grid_2d obs_grid
	end
	obs_grid_mat = reshape(obs_grid, length(grid_1d), :)
	md"### Evaluate the PDEs on a fine grid"
end

# ╔═╡ e095d43b-388c-4367-b1b8-d1fd50e1e640
begin
	create_quad_plot2d(args...) = Utils.create_quad_plot2d(saveFigure, args...)
	function create_comparison_plot(pullback, temper_beta, level, args...)
		norm_const = Utils.create_norm_const_true(reference_quad_weights, reference_quad_evals, temper_beta, obs_noise_var)
		Utils.create_comparison_plot2d(saveFigure, grid_1d, grid_2d, pullback, temper_beta, obs_grid_mat, obs_noise_var, level, norm_const, args...)
	end
	md"### Create plot arguments"
end

# ╔═╡ 3590be8d-c70a-4e36-b731-414af888e1eb
# begin
# 	function error_metric(trimap, temper_beta, error_type::Symbol; N_quad_trimap = 50^2, kwargs...)
# 		@assert error_type in [:to_target, :current_level] "Unexpected error type $error_type"
# 		left_temper_beta, right_temper_beta = nothing, nothing
# 		if error_type == :to_target
# 			left_temper_beta = 1.
# 			right_temper_beta = temper_beta
# 		elseif error_type == :current_level
# 			left_temper_beta = temper_beta
# 			right_temper_beta = 0.
# 		else
# 			throw(InvalidStateException())
# 		end
		
# 		absolute_error = Utils.quadrature_trimap_sinkhorn_div2(dim, N_quad_trimap, trimap,
# 			reference_quad_points, vec(reference_quad_weights), vec(reference_quad_evals), left_temper_beta, obs_noise_var; kwargs...)
		
# 		comp_error = Utils.quadrature_sinkhorn_div2(
# 			reference_quad_points, vec(reference_quad_weights), vec(reference_quad_evals), left_temper_beta, 
# 			reference_quad_points, vec(reference_quad_weights), vec(reference_quad_evals), right_temper_beta,
# 			obs_noise_var; kwargs...)
		
# 		absolute_error, comp_error
# 	end
	
# 	function print_distances(trimap, temper_beta, level; kwargs...)
# 		j = level # alias
# 		targ_abs, targ_comp = error_metric(trimap, temper_beta, :to_target; kwargs...)
# 		curr_abs, curr_comp = error_metric(trimap, temper_beta, :current_level; kwargs...)
# 		ell_str = L"S_\varepsilon(\pi_%$j, \pi_\theta) = %$curr_comp,\;S_\varepsilon(\pi_M,\pi_%$j) = %$targ_comp,\;S_\varepsilon(\pi_%$j,S_%$j^\sharp\eta_%$j) = %$curr_abs,\;S_\varepsilon(\pi_M, S_%$j^\sharp\eta_%$j) = %$targ_abs"
# 		curr_comp, targ_comp, curr_abs, targ_abs, ell_str
# 	end
# 	md"### Add sinkhorn divergences"
# end

# ╔═╡ 640521d7-86a2-41a7-b23a-fdc9f1bc011e
# begin
# 	abstract type AbstractKernel end

# 	function (k::AbstractKernel)(x,y)
# 		kernel_eval(k, x, y)
# 	end
	
# 	## Kernel examples: Matern and Gaussian
# 	function euclidean_dist(x,y)
# 	    d = length(x)
# 	    sq_dist = sum(1:d) do i
# 	        abs2(x[i]-y[i])
# 	    end
# 	    sqrt(sq_dist)
# 	end
	
# 	struct MaternKernel{D} <: AbstractKernel
# 		length_scale::Float64
# 		length_scale_bounds::Tuple{Float64,Float64}
# 		nu::Float64
# 		dist::D
# 		function MaternKernel(;length_scale=1.0,length_scale_bounds=(1e-5,1e5),nu=1.5,dist::_D=euclidean_dist) where {_D}
# 			new{_D}(length_scale, length_scale_bounds, nu, dist)
# 		end
# 	end
	
# 	# Replicated from scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/8a2d5ffa0512873a75da608eb14832253979ec44/sklearn/gaussian_process/kernels.py#L1682
# 	function kernel_eval(k::MaternKernel, x1::AbstractVector, x2::AbstractVector)
# 		d = max(k.dist(x1,x2)/k.length_scale, eps())
# 		if k.nu == 0.5
# 			return exp(-d)
# 		elseif k.nu == 1.5
# 			scaled_dist = sqrt(3)*d
# 			return (1 + scaled_dist)*exp(-scaled_dist)
# 		elseif k.nu == 2.5
# 			scaled_dist = sqrt(5)*d
# 			return (1 + scaled_dist + scaled_dist^2/3)*exp(-scaled_dist)
# 		elseif k.nu == Inf
# 			return exp(-d^2/2)
# 		else
# 			nu_scale = sqrt(2*k.nu)
# 			scaled_dist = d*nu_scale
# 			nu_exp = (2. ^(1. - k.nu)) / gamma(k.nu)
# 			raised_dist = (scaled_dist) ^ nu_exp
# 			try
# 				return besselk(k.nu, scaled_dist)*raised_dist
# 			catch e
# 				@info "" x1
# 				@info "" x2
# 				@info "" d k.nu nu_scale scaled_dist nu_exp raised_dist
# 				rethrow(e)
# 			end
# 		end
# 	end
	
# 	struct SquaredExponentialKernel <: AbstractKernel
# 		scale::Float64
# 		function SquaredExponentialKernel(;length_scale=1.)
# 			new(1/(2length_scale))
# 		end
# 	end
	
# 	function kernel_eval(k::SquaredExponentialKernel, x1::AbstractVector, x2::AbstractVector)
# 		d = length(x1)
# 		dist2 = sum(1:d) do i
# 			abs2(x1[i]-x2[i])
# 		end
# 		exp(-dist2*k.scale)
# 	end
	
	
# 	function mmd(kernel_fcn, pts_X::AbstractMatrix, wts_X::AbstractVector, pts_Y::AbstractMatrix, wts_Y::AbstractVector)
# 	    N_X, N_Y = length(wts_X), length(wts_Y)
# 	    k_xx = sum(CartesianIndices((1:N_X, 1:N_X))) do ij
# 	        @inbounds begin
# 	            i, j = ij[1], ij[2]
# 	            x_i, x_j = @views pts_X[:, i], pts_X[:, j]
# 	            wts_X[i] * wts_X[j] * kernel_fcn(x_i, x_j)
# 	        end
# 	    end
# 	    k_yy = sum(CartesianIndices((1:N_Y, 1:N_Y))) do ij
# 	        @inbounds begin
# 	            i, j = ij[1], ij[2]
# 	            y_i, y_j = @views pts_Y[:, i], pts_Y[:, j]
# 	            wts_Y[i] * wts_Y[j] * kernel_fcn(y_i, y_j)
# 	        end
# 	    end
# 	    k_xy = sum(CartesianIndices((1:N_X, 1:N_Y))) do ij
# 	        @inbounds begin    
# 	            i, j = ij[1], ij[2]
# 	            x_i, y_j = @views pts_X[:, i], pts_Y[:, j]
# 	            wts_X[i] * wts_Y[j] * kernel_fcn(x_i, y_j)
# 	        end
# 	    end
# 	    k_xx + k_yy - 2k_xy
# 	end
# 	md"### Add MMD"
# end

# ╔═╡ a8ba4228-0f81-4edb-86a9-cc84b77057f3
begin
	likelihood_evals = Matrix{Vector{Float64}}(undef, size(obs_vars))
	fig_likelihoods = Figure(size=ntuple(j->500*size(obs_vars,j),ndims(obs_vars)))
	for idx in CartesianIndices(obs_vars)
		obs_var = obs_vars[idx]
		likelihood_evals[idx] = exp.(-obs_grid/(2*obs_var))
		ax = Axis(fig_likelihoods[idx[2],idx[1]], aspect=1.0) # Flip axes to give left->right, top->bottom grid
		contourf!(grid_1d, grid_1d,
			reshape(likelihood_evals[idx]/maximum(likelihood_evals[idx]),
				length(grid_1d), :
			)
		)
		scatter!([0.3],[0.3], markersize=18,color=:red)
	end
	Colorbar(fig_likelihoods[:,end+1], colorrange=(0.,1.))
	Label(fig_likelihoods[0,:], L"$ $Tempered likelihoods", fontsize=18)
	saveFigure("tempered_likelihoods", fig_likelihoods)
	fig_likelihoods
end

# ╔═╡ bb287d09-8abe-4c54-933d-56fa415eba2d
begin
	markersize_refquad = exp.(-reference_quad_evals[:]/(4obs_noise_var)) .* reference_quad_weights[:]
	markersize_refquad *= 15/maximum(markersize_refquad)
	scatter(reference_quad_points, markersize = markersize_refquad, axis=(;title=L"High-fidelity quadrature for $\pi_M$", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2"), figure=(;size=(500,500)))
end

# ╔═╡ 1448ab46-0c05-4141-b53c-cecbda115031
optimizer = Utils.Nesterov()

# ╔═╡ 47018995-c9bc-4cdd-bae0-fa8c23e9e77a
begin
	biasing_dists = Distribution[]
	eval_dicts = Utils.pde_eval_dict_T[]
	pullback_quads = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820))
		pullback_samps = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[:])), reference_quad_points)
		pullback_quads[level] = pullback_quad
		fig_pullback_samps,_,_ = scatter(pullback_samps, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $S_%$level^\sharp\eta_%$level$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
end

# ╔═╡ 62c3c76c-d671-4705-95cf-2cbc02b752ee
begin
	N_eval0 = 75
	pts0 = Utils.qmc_points(rng, dim, N_eval0)
	pde_eval_dict_T = Dict{Vector{Float64},Tuple{Float64,Float64}}
	pde_eval_dict0 = pde_eval_dict_T()
	@progress for j in axes(pts0,2)
		pde_eval = observe(obs_interface,pts0[:,j])
		pde_eval_dict0[pts0[:,j]] = (pde_eval,0.)
	end
	push!(biasing_dists, ref_distribution)
	push!(eval_dicts, pde_eval_dict0)
end

# ╔═╡ 9e609ed7-4ec1-4602-83e1-7f2c7f8344b2
begin
	temper_beta0 = 0.15
	pts0_final, wts0_final = Utils.multiple_importance_sampling(dim, temper_beta0, obs_noise_var, biasing_dists, eval_dicts)
	@info "Total evaluations, step 0: $(length(pde_eval_dict0))"
end

# ╔═╡ 06873f6e-12cf-4f03-a2e4-ec57e81978f9
create_quad_plot2d(pts0_final, wts0_final, 0)

# ╔═╡ e66ee6fc-28e1-4212-a847-81a381092158
begin
	total_order_0 = 5
	maxiters_0 = 1000
	L2_0 = 1e-1
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0), serialize_prefix=serialize_prefix_0)
end

# ╔═╡ 57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
begin
	pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)
end;

# ╔═╡ 6ed68e02-c856-43d6-a386-58c67153181d
create_comparison_plot(pullback_trimap0, temper_beta0, 0)

# ╔═╡ 2894de28-faf8-462b-927a-46eab13699fd
pullback_samples(trimap0, 0)

# ╔═╡ d3e922b1-5ddb-4588-bad0-3ded1ae0912b
# begin
# 	S_0_pr, S_M_0, S_0_tri0, S_M_tri0, loss_str0 = print_distances(trimap0, temper_beta0, 0, maxiter=10_000)
# 	loss_str0
# end

# ╔═╡ f3fc3850-b8ab-413b-9ce6-6ce16037ea29
begin
	N_eval1 = 75
	Random.seed!(rng, 28402834) # TODO: Remove. Just need reproducibility for now
	pts1_ref = Utils.qmc_points(rng, dim, N_eval1)
	pts1_targ = Inverse(trimap0, zeros(0,N_eval1), pts1_ref)
	logpdf_pts1 = zeros(N_eval1)
	logpdf!(logpdf_pts1, pullback_trimap0, pts1_targ)
	pde_eval_dict1 = pde_eval_dict_T()
	@progress for j in 1:N_eval1
		pde_eval = observe(obs_interface,pts1_targ[:,j])
		pde_eval_dict1[pts1_targ[:,j]] = (pde_eval,logpdf_pts1[j])
	end
	push!(biasing_dists, pullback_trimap0)
	push!(eval_dicts, pde_eval_dict1)
end

# ╔═╡ 9edcbe2a-e9e9-4464-b9f5-70ed3ab9d21d
begin
	temper_beta1 = 0.25
	pts1_final, wts1_final = Utils.multiple_importance_sampling(dim, temper_beta1, obs_noise_var, biasing_dists, eval_dicts)
end

# ╔═╡ 98527fac-d3eb-4254-b003-0ccc774a652f
create_quad_plot2d(pts1_final, wts1_final, 1)

# ╔═╡ a1bae642-57fa-4458-9ba2-17992e7665d0
begin
	total_order_1 = 7
	maxiters_1 = 1000
	L2_1 = 1e-3
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	trimap1,_ = Utils.TrainTransport_UniformRef(total_order_1, pts1_final, wts1_final, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
end

# ╔═╡ 15184ec6-5fe9-42e2-b9b9-5fe4139108cc
begin
	trimap1_comp = trimap1 #ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 7e5f00a3-5104-47b8-8a1b-97de35ea85c5
create_comparison_plot(pullback_trimap1, temper_beta1, 1)

# ╔═╡ 93bc1651-eceb-4cd1-89c2-fc58bb991e38
pullback_samples(trimap1_comp, 1)

# ╔═╡ 7931178e-2d0c-471f-92bd-b78051eacda0
begin
	N_eval2 = 30
	Random.seed!(rng, 2948204) #TODO: Remove, just needed for now
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2)
	pts2_targ = Inverse(trimap1, zeros(0,N_eval2), pts2_ref)
	logpdf_pts2 = zeros(N_eval2)
	logpdf!(logpdf_pts2, pullback_trimap1, pts2_targ)
	pde_eval_dict2 = pde_eval_dict_T()
	@progress for j in 1:N_eval2
		pde_eval = observe(obs_interface,pts2_targ[:,j])
		pde_eval_dict2[pts2_targ[:,j]] = (pde_eval,logpdf_pts2[j])
	end
	push!(biasing_dists, pullback_trimap1)
	push!(eval_dicts, pde_eval_dict2)
end

# ╔═╡ 30483c16-0ac3-4c39-a0cb-87c7a0c813e6
begin
	temper_beta2 = 0.4
	pts2_final, wts2_final = Utils.multiple_importance_sampling(dim, temper_beta2, obs_noise_var, biasing_dists, eval_dicts)
end

# ╔═╡ e5af4b83-6827-48fe-bd3d-e91607775c8c
create_quad_plot2d(pts2_final, wts2_final, 2)

# ╔═╡ 88b1d58c-34a8-4727-bb69-112296778dc8
begin
	total_order_2 = 9
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	maxiters_2 = 2000
	L2_2 = 1e-3
	trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
end

# ╔═╡ cdfe3be8-d57a-4a61-a214-2ca4e760d80a
begin
	trimap2_comp = trimap2 #ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_0\circ S_1 \circ S_2$"
end

# ╔═╡ ed31b76c-4603-4ae5-9df6-477c14ee037a
create_comparison_plot(pullback_trimap2, temper_beta2, 2)

# ╔═╡ e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
pullback_samples(trimap2, 2)

# ╔═╡ 2e104720-53f9-4cba-a00a-ca1cebdd65cd
begin
	N_eval3 = 20
	Random.seed!(rng, 7637827532) #TODO: Remove, just needed for now
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3)
	pts3_targ = Inverse(trimap2, zeros(0,N_eval3), pts3_ref)
	logpdf_pts3 = zeros(N_eval3)
	logpdf!(logpdf_pts3, pullback_trimap2, pts3_targ)
	pde_eval_dict3 = pde_eval_dict_T()
	@progress for j in 1:N_eval3
		pde_eval = observe(obs_interface, pts3_targ[:,j])
		pde_eval_dict3[pts3_targ[:,j]] = (pde_eval, logpdf_pts3[j])
	end
	push!(biasing_dists, pullback_trimap2)
	push!(eval_dicts, pde_eval_dict3)
end

# ╔═╡ d7962734-6a06-47a3-a1f2-98d896148462
begin
	temper_beta3 = 0.65
	pts3_final, wts3_final = Utils.multiple_importance_sampling(dim, temper_beta3, obs_noise_var, biasing_dists, eval_dicts)
	@info "Total evaluations, step 3: $(length(wts3_final))"
end

# ╔═╡ a228215d-0ebe-4368-b674-335f9fc2d3ca
create_quad_plot2d(pts3_final, wts3_final, 3)

# ╔═╡ 91510436-b538-4609-a7e3-ab1c3ad3e254
begin
	total_order_3 = 10
	maxiters_3 = 2000
	L2_3 = 1e-3
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	trimap3,_ = Utils.TrainTransport_UniformRef(total_order_3, pts3_final, wts3_final, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
end

# ╔═╡ 6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
begin
	trimap3_comp = trimap3 #ComposedMap([trimap3, trimap2])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 4dbd32f8-5065-4aaf-83a1-1856accdd507
create_comparison_plot(pullback_trimap3, temper_beta3, 3)

# ╔═╡ c60fd84c-edef-469b-821e-ce48e6b775da
pullback_samples(trimap3_comp, 3)

# ╔═╡ b5683001-fa63-4fa0-a129-a846e4960996
begin
	N_eval4 = 10
	Random.seed!(rng, 626491) #TODO: Remove, just needed for now
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4)
	pts4_targ = Inverse(trimap3_comp, zeros(0,N_eval4), pts4_ref)
	logpdf_pts4 = zeros(N_eval4)
	logpdf!(logpdf_pts4, pullback_trimap3, pts4_targ)
	pde_eval_dict4 = pde_eval_dict_T()
	@progress for j in 1:N_eval4
		pde_eval = observe(obs_interface, pts4_targ[:,j])
		pde_eval_dict4[pts4_targ[:,j]] = (pde_eval, logpdf_pts4[j])
	end
	push!(biasing_dists, pullback_trimap3)
	push!(eval_dicts, pde_eval_dict4)
end

# ╔═╡ ad6f6c23-b7c5-4b08-8af2-a7329686974e
begin
	temper_beta4 = 0.85
	pts4_final, wts4_final = Utils.multiple_importance_sampling(dim, temper_beta4, obs_noise_var, biasing_dists, eval_dicts)
	@info "Total evaluations, step 4: $(length(wts4_final))"
end

# ╔═╡ 92e72947-c781-4400-8934-77ad38661b80
create_quad_plot2d(pts4_final, wts4_final, 4)

# ╔═╡ dc53c313-ebee-4f43-98fb-61a780b461cc
begin
	total_order_4 = 10
	maxiters_4 = 4000
	L2_4 = 1e-5
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
end

# ╔═╡ 34fe6fc4-82fa-4360-ba99-d9d735f1790f
begin
	trimap4_comp = trimap4 #ComposedMap([trimap4, trimap3])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ ffd41857-f4ec-40fa-8be4-0f7d177a114d
create_comparison_plot(pullback_trimap4, temper_beta4, 4, :heatmap)

# ╔═╡ 827a23a9-5d58-469c-9bae-bdbbd61eb384
pullback_samples(trimap4_comp, 4)

# ╔═╡ 7d479468-0795-4cf9-849c-3156fdf5762d
begin
	N_eval5 = 5
	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
	pts5_ref = Utils.qmc_points(rng, dim, N_eval5)
	pts5_targ = Inverse(trimap4_comp, zeros(0,N_eval5), pts5_ref)
	logpdf_pts5 = zeros(N_eval5)
	logpdf!(logpdf_pts5, pullback_trimap4, pts5_targ)
	pde_eval_dict5 = pde_eval_dict_T()
	@progress for j in 1:N_eval5
		pde_eval = observe(obs_interface, pts5_targ[:,j])
		pde_eval_dict5[pts5_targ[:,j]] = (pde_eval, logpdf_pts5[j])
	end
	push!(biasing_dists, pullback_trimap4)
	push!(eval_dicts, pde_eval_dict5)
end

# ╔═╡ 94672527-3c88-4270-92a6-c69b0989ebbe
begin
	temper_beta5 = 1.0
	pts5_final, wts5_final = Utils.multiple_importance_sampling(dim, temper_beta5, obs_noise_var, biasing_dists, eval_dicts)
	@info "Total evaluations, step 5: $(length(pde_eval_dict5))"
end

# ╔═╡ 5d0b2002-5dd8-4a29-913a-fa7529bd4517
create_quad_plot2d(pts5_final, wts5_final, 5)

# ╔═╡ 0d63c285-ace0-42e8-8562-0eb13c23c883
begin
	total_order_5 = 10
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	maxiters_5 = 5000
	L2_5 = 1e-5
	trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
end

# ╔═╡ 0c147255-7d56-4f0a-874b-5024ff8e1277
Int(numCoeffs(trimap5)), length(wts5_final)

# ╔═╡ 12f8fa73-8dbc-4db5-95de-205dbe009f9c
begin
	trimap5_comp = trimap5 #ComposedMap([trimap5, trimap4_comp])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 5e6dda1d-913c-45cf-b859-65c100fef7fa
create_comparison_plot(pullback_trimap5, temper_beta5, 5, :heatmap)

# ╔═╡ b6eaff1b-30b9-436c-80ff-c61ec39218b6
pullback_samples(trimap5_comp, 5)

# ╔═╡ f1dd84f2-5b9c-43e5-a228-0b287c901850
begin
	kl_5_to_end = Utils.calculate_reverse_KL(pullback_trimap5, reference_quad_points, reference_quad_weights, reference_quad_evals, 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_M) = %$kl_5_to_end"
end

# ╔═╡ 47241b64-15f8-4c84-bda0-f8436d17b5f2
md"### This costs us $(length(wts5_final)) evaluations"

# ╔═╡ 3af5eb72-a1f0-4f1c-a085-8286b6b55538
# begin
# 	using Printf
# 	_r = x->@sprintf("%.2E",x)
# 	exp10_str = x->Markdown.parse("``10^{$(round(log10(x),sigdigits=2))}``")
# end;

# ╔═╡ 1fa27a01-ad12-4055-a4f0-b07efd17d455
# md"""
# | ``j`` |  ``\beta_j``  |  PDE Evals  |    TM Order    |   ``\lambda_j``    |  Opt steps  |
# |-------| ------------- | ----------- | -------------- | ------------------ | ----------- |
# |   0   | $temper_beta0 |  $N_eval0   | $total_order_0 | $(exp10_str(L2_0)) | $maxiters_0 |
# |   1   | $temper_beta1 |  $N_eval1   | $total_order_1 | $(exp10_str(L2_1)) | $maxiters_1 |
# |   2   | $temper_beta2 |  $N_eval2   | $total_order_2 | $(exp10_str(L2_2)) | $maxiters_2 |
# |   3   | $temper_beta3 |  $N_eval3   | $total_order_3 | $(exp10_str(L2_3)) | $maxiters_3 |
# |   4   | $temper_beta4 |  $N_eval4   | $total_order_4 | $(exp10_str(L2_4)) | $maxiters_4 |
# |   5   | $temper_beta5 |  $N_eval5   | $total_order_5 | $(exp10_str(L2_5)) | $maxiters_5 |
# """

# ╔═╡ 728504ac-0860-4812-af65-6a0f03cc66c6
# md"""
# | ``j`` | ``S_\varepsilon(\pi_j, \pi_\theta)``  |  ``S_\varepsilon(\pi_M, \pi_j)``  |  ``S_\varepsilon(\pi_j, S_j^\sharp\eta_j)``  |  ``S_\varepsilon(\pi_M, S_j^\sharp\eta_j)``  |  ``E_j(S_j^\sharp\eta_j)``  |  ``E_M(S_j^\sharp\eta_j)``  |
# | ----- | ------------- | ------------ | --------------- | --------------- | ---------------------- | ---------------------- |
# |  0    | $(_r(S_0_pr)) | $(_r(S_M_0)) | $(_r(S_0_tri0)) | $(_r(S_M_tri0)) | $(_r(S_0_tri0/S_0_pr)) | $(_r(S_M_tri0/S_5_pr)) |
# |  1    | $(_r(S_1_pr)) | $(_r(S_M_1)) | $(_r(S_1_tri1)) | $(_r(S_M_tri1)) | $(_r(S_1_tri1/S_1_pr)) | $(_r(S_M_tri1/S_5_pr)) |
# |  2    | $(_r(S_2_pr)) | $(_r(S_M_2)) | $(_r(S_2_tri2)) | $(_r(S_M_tri2)) | $(_r(S_2_tri2/S_2_pr)) | $(_r(S_M_tri2/S_5_pr)) |
# |  3    | $(_r(S_3_pr)) | $(_r(S_M_3)) | $(_r(S_3_tri3)) | $(_r(S_M_tri3)) | $(_r(S_3_tri3/S_3_pr)) | $(_r(S_M_tri3/S_5_pr)) |
# |  4    | $(_r(S_4_pr)) | $(_r(S_M_4)) | $(_r(S_4_tri4)) | $(_r(S_M_tri4)) | $(_r(S_4_tri4/S_4_pr)) | $(_r(S_M_tri4/S_5_pr)) |
# |  5    | $(_r(S_5_pr)) | $(_r(S_M_5)) | $(_r(S_5_tri5)) | $(_r(S_M_tri5)) | $(_r(S_5_tri5/S_5_pr)) | $(_r(S_M_tri5/S_5_pr)) |
# """

# ╔═╡ f66276d6-eacd-498b-9a4a-141cf31e6d7f
# begin
# 	pullback_mean = mean(pullback_samps5, dims=2)[:]
# 	pullback_std = std(pullback_samps5, dims=2)[:]
# 	@info "" pullback_mean pullback_std
# end

# ╔═╡ 03a8612e-ab94-42f8-aefb-46aff068d68c
# begin
# 	IS_mean = pts5_final*wts5_final
# 	N_pts5 = length(wts5_final)
# 	IS_cov = sum(1:N_pts5) do i
# 		wts5_final[i]*(pts5_final[:,i] - IS_mean)*((pts5_final[:,i]-IS_mean)')
# 	end/(1-sum(x->x^2,wts5_final))
# 	@info "" IS_mean IS_cov
# end

# ╔═╡ 1357e94e-2e09-4c82-a063-d41cdf5bf4f4
# begin
# 	logpdf_target = -reference_quad_evals/(2*obs_noise_var)
# 	target_quad_weights = map(zip(logpdf_target, reference_quad_weights)) do (pp, ww)
# 		exp(pp) * ww
# 	end[:]
	
# 	normalizing_const = sum(target_quad_weights)
# 	target_quad_weights ./= normalizing_const
# 	ref_mean = reference_quad_points*target_quad_weights
# 	ref_cov = sum(1:length(target_quad_weights)) do i
# 		target_quad_weights[i]*(reference_quad_points[:,i] - ref_mean)*((reference_quad_points[:,i]-ref_mean)')
# 	end/(1-sum(x->x^2,target_quad_weights))
# 	@info "" ref_mean ref_cov
# end

# ╔═╡ 874908b8-caad-4bfb-93d3-8f0268371a02
# function forstner_dist(A, B)
#     gen_evals = eigvals(A, B)
#     forstner = sum(x->log(x)^2, gen_evals)
#     sqrt(forstner)
# end

# ╔═╡ d335d379-427b-4f9b-9f19-30ff758c6f67
# begin
# 	IS_mean_err = norm(IS_mean - ref_mean)/norm(ref_mean)
# 	IS_cov_err = forstner_dist(IS_cov, ref_cov)
# 	IS_mean_err, IS_cov_err
# end

# ╔═╡ 0323d55c-caa8-4368-a477-807ebc563987
# IS_mean_err^(-2), IS_cov_err^(-2)

# ╔═╡ c6e5e093-a9a4-461c-89f9-c09245a0b702
# begin
# 	function get_IS_err(pts,wts)
# 		mu = pts*wts
# 		sigma = sum(1:length(wts)) do i
# 			wts[i]*(pts[:,i] - mu)*((pts[:,i]-mu)')
# 		end/(1-sum(x->x^2,wts))
# 		mu_err = norm(mu - ref_mean)/norm(ref_mean .- 0.5)
# 		sigma_err = forstner_dist(sigma, ref_cov)/forstner_dist(I(2)/12, ref_cov)
# 		mu, sigma, mu_err, sigma_err
# 	end
# 	get_IS_err(pts5_final, wts5_final)[3:4].^(-2)
# end

# ╔═╡ 5193b4d7-a021-4abe-8947-ce5e2565aa05
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	function hyperparam_vector(j, prefixes=["temper_beta", "N_eval", "L2_", "total_order_", "maxiters_"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ d5340539-c0f6-4cd4-8935-1fc98826948f
begin
	likelihood_wts = exp.(-reference_quad_evals[:]/(2obs_noise_var))
	posterior_wts = likelihood_wts .* reference_quad_weights[:]
	posterior_wts ./= sum(posterior_wts)
	posterior_pts = reference_quad_points
	ref_mean = posterior_pts*posterior_wts
	ref_cov = sum(1:length(posterior_wts)) do i
		posterior_wts[i]*(posterior_pts[:,i] - ref_mean)*((posterior_pts[:,i]-ref_mean)')
	end/(1-sum(x->x^2,posterior_wts))
	@info "" ref_mean ref_cov
end

# ╔═╡ 66ad760f-7c3d-4a71-b368-69c71cf0c8c5
begin
	pts_final = [pts0_final, pts1_final, pts2_final, pts3_final, pts4_final, pts5_final]
	wts_final = [wts0_final, wts1_final, wts2_final, wts3_final, wts4_final, wts5_final]
	moments_errors = [Utils.get_moments_error(quad..., ref_mean, ref_cov) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ d761407b-8c2f-4127-af43-a2696207a089
pullback_quads

# ╔═╡ b1663e7f-2db8-44e9-9197-eecacd601f7b
begin
	length_scale = 5e-2
	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[:], posterior_pts, posterior_wts, reference_quad_points, reference_quad_weights[:])[5:6]
end

# ╔═╡ 3e62167d-6715-4939-a867-6c6e3db842d1
begin
	error_table, fig_errors = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
	fig_errors
end

# ╔═╡ 97469670-41d6-4e46-bc36-a93e9a7b7017
# begin
# 	length_scale = 5e-2
# 	sqe_kernel = SquaredExponentialKernel(;length_scale)
# 	mat_kernel = MaternKernel(;length_scale)
# 	sqe_mmd, mat_mmd = [(pts,wts)->mmd(k, pts, wts, reference_quad_points, target_quad_weights) for k in [sqe_kernel, mat_kernel]]
# 	sqe_prior, mat_prior = [k_mmd(reference_quad_points, reference_quad_weights[:]) for k_mmd in [sqe_mmd, mat_mmd]]
# 	@progress sqe_mmds = [sqe_mmd(pullback_quads[j], reference_quad_weights[:]) for j in 1:length(pullback_quads)]
# 	@progress mat_mmds = [mat_mmd(pullback_quads[j], reference_quad_weights[:]) for j in 1:length(pullback_quads)]
# end

# ╔═╡ b30be9e5-30fe-42cc-bb0e-b15028c1bfff
# rel_sqe_mmd, rel_mat_mmd = sqe_mmds / sqe_prior, mat_mmds / mat_prior

# ╔═╡ db09cbec-b9a6-4b79-a9a7-0159a367db68
begin
	hyperparam_table = (;
		column_names=[raw"$\beta_j$", raw"$n_j$", "TM Order", raw"$\lambda_j$", "Opt. steps"],
		values=reduce(vcat, hyperparam_vector(k)' for k in 0:5)
	)
	Utils.print_latex_table(hyperparam_table)
end

# ╔═╡ 52a3b51a-0df4-4b18-82c1-f528cbae8757
Utils.print_latex_table(error_table)

# ╔═╡ 0e8b01b6-ff14-4ee4-a033-e87237b95022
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
# 	ax_mmd = Axis(fig_mmd[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\frac{d(\hat{\pi}_j,\pi_M)}{d(\pi_\theta,\pi_M)}$", xticks=0:5)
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

# ╔═╡ 670743d2-1e89-4910-ae89-ef4150e4ab53
# begin
# 	function print_metric_table(table)
# 	    table_io = IOBuffer()
# 	    N_metrics = table.N_metrics
# 	    print(table_io, "| j | ")
# 	    for metric_name in table.metric_names
# 	        print(table_io, metric_name)
# 	        print(table_io, " | ")
# 	    end
# 	    print(table_io, "\n"*prod("|"*prod("-" for _ in 1:5) for _ in 1:N_metrics+1)*"|")
# 	    values = table.value
# 	    for level in axes(values,1)
# 	        print(table_io, "\n| $(level-1) | ")
# 	        for metric in axes(values,2)
# 	            @printf(table_io, "%.4E |", values[level,metric])
# 	        end
# 	    end
# 	    Markdown.parse(seekstart(table_io))
# 	end
# 	print_metric_table(mmd_table)
# end

# ╔═╡ 93496fdb-329f-4aed-910d-9e25e192a308
begin
	num_evals = length.([pde_eval_dict0, pde_eval_dict1, pde_eval_dict2, pde_eval_dict3, pde_eval_dict4, pde_eval_dict5])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ ff5d1032-5616-43cb-b6bd-d59dad3d6321
log2(64)

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╠═b0fd5474-620f-47c5-905b-21f1aaeec745
# ╟─1f51d7be-c753-4e82-b16f-192640a3e42b
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╟─e095d43b-388c-4367-b1b8-d1fd50e1e640
# ╟─4a692257-2328-43d2-9604-cf888e1deabd
# ╟─3590be8d-c70a-4e36-b731-414af888e1eb
# ╟─640521d7-86a2-41a7-b23a-fdc9f1bc011e
# ╟─a8ba4228-0f81-4edb-86a9-cc84b77057f3
# ╟─bb287d09-8abe-4c54-933d-56fa415eba2d
# ╠═1448ab46-0c05-4141-b53c-cecbda115031
# ╠═47018995-c9bc-4cdd-bae0-fa8c23e9e77a
# ╠═62c3c76c-d671-4705-95cf-2cbc02b752ee
# ╠═9e609ed7-4ec1-4602-83e1-7f2c7f8344b2
# ╟─06873f6e-12cf-4f03-a2e4-ec57e81978f9
# ╠═e66ee6fc-28e1-4212-a847-81a381092158
# ╠═57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
# ╟─6ed68e02-c856-43d6-a386-58c67153181d
# ╠═2894de28-faf8-462b-927a-46eab13699fd
# ╟─d3e922b1-5ddb-4588-bad0-3ded1ae0912b
# ╠═f3fc3850-b8ab-413b-9ce6-6ce16037ea29
# ╠═9edcbe2a-e9e9-4464-b9f5-70ed3ab9d21d
# ╟─98527fac-d3eb-4254-b003-0ccc774a652f
# ╠═a1bae642-57fa-4458-9ba2-17992e7665d0
# ╠═15184ec6-5fe9-42e2-b9b9-5fe4139108cc
# ╟─7e5f00a3-5104-47b8-8a1b-97de35ea85c5
# ╠═93bc1651-eceb-4cd1-89c2-fc58bb991e38
# ╠═7931178e-2d0c-471f-92bd-b78051eacda0
# ╠═30483c16-0ac3-4c39-a0cb-87c7a0c813e6
# ╟─e5af4b83-6827-48fe-bd3d-e91607775c8c
# ╠═88b1d58c-34a8-4727-bb69-112296778dc8
# ╠═cdfe3be8-d57a-4a61-a214-2ca4e760d80a
# ╟─ed31b76c-4603-4ae5-9df6-477c14ee037a
# ╠═e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
# ╠═2e104720-53f9-4cba-a00a-ca1cebdd65cd
# ╠═d7962734-6a06-47a3-a1f2-98d896148462
# ╟─a228215d-0ebe-4368-b674-335f9fc2d3ca
# ╠═91510436-b538-4609-a7e3-ab1c3ad3e254
# ╠═6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
# ╠═4dbd32f8-5065-4aaf-83a1-1856accdd507
# ╠═c60fd84c-edef-469b-821e-ce48e6b775da
# ╠═b5683001-fa63-4fa0-a129-a846e4960996
# ╠═ad6f6c23-b7c5-4b08-8af2-a7329686974e
# ╟─92e72947-c781-4400-8934-77ad38661b80
# ╠═dc53c313-ebee-4f43-98fb-61a780b461cc
# ╠═34fe6fc4-82fa-4360-ba99-d9d735f1790f
# ╟─ffd41857-f4ec-40fa-8be4-0f7d177a114d
# ╠═827a23a9-5d58-469c-9bae-bdbbd61eb384
# ╠═7d479468-0795-4cf9-849c-3156fdf5762d
# ╠═94672527-3c88-4270-92a6-c69b0989ebbe
# ╟─5d0b2002-5dd8-4a29-913a-fa7529bd4517
# ╠═0d63c285-ace0-42e8-8562-0eb13c23c883
# ╠═0c147255-7d56-4f0a-874b-5024ff8e1277
# ╠═12f8fa73-8dbc-4db5-95de-205dbe009f9c
# ╠═5e6dda1d-913c-45cf-b859-65c100fef7fa
# ╠═b6eaff1b-30b9-436c-80ff-c61ec39218b6
# ╟─f1dd84f2-5b9c-43e5-a228-0b287c901850
# ╟─47241b64-15f8-4c84-bda0-f8436d17b5f2
# ╟─3af5eb72-a1f0-4f1c-a085-8286b6b55538
# ╟─1fa27a01-ad12-4055-a4f0-b07efd17d455
# ╟─728504ac-0860-4812-af65-6a0f03cc66c6
# ╠═f66276d6-eacd-498b-9a4a-141cf31e6d7f
# ╠═03a8612e-ab94-42f8-aefb-46aff068d68c
# ╠═1357e94e-2e09-4c82-a063-d41cdf5bf4f4
# ╠═874908b8-caad-4bfb-93d3-8f0268371a02
# ╠═d335d379-427b-4f9b-9f19-30ff758c6f67
# ╠═0323d55c-caa8-4368-a477-807ebc563987
# ╠═c6e5e093-a9a4-461c-89f9-c09245a0b702
# ╠═5193b4d7-a021-4abe-8947-ce5e2565aa05
# ╠═d5340539-c0f6-4cd4-8935-1fc98826948f
# ╠═66ad760f-7c3d-4a71-b368-69c71cf0c8c5
# ╠═d761407b-8c2f-4127-af43-a2696207a089
# ╠═b1663e7f-2db8-44e9-9197-eecacd601f7b
# ╠═3e62167d-6715-4939-a867-6c6e3db842d1
# ╠═97469670-41d6-4e46-bc36-a93e9a7b7017
# ╠═b30be9e5-30fe-42cc-bb0e-b15028c1bfff
# ╠═db09cbec-b9a6-4b79-a9a7-0159a367db68
# ╠═52a3b51a-0df4-4b18-82c1-f528cbae8757
# ╟─0e8b01b6-ff14-4ee4-a033-e87237b95022
# ╟─670743d2-1e89-4910-ae89-ef4150e4ab53
# ╠═93496fdb-329f-4aed-910d-9e25e192a308
# ╠═ff5d1032-5616-43cb-b6bd-d59dad3d6321
