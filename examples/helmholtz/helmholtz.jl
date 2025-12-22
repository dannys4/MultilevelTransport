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
	my_theme = theme_latexfonts()
	update_theme!(my_theme, backgroundcolor = (:white,0), fontsize=24, Axis=(backgroundcolor = (:white,0),titlesize=25, xlabelsize=23, ylabelsize=23, limits=(0.,1.,0.,1.), rightspinevisible=false, topspinevisible=false), Colorbar=(;spinewidth=0,ticksvisible=false,ticklabelpad=5))
	set_theme!(my_theme)
	md"### Create plot arguments"
end

# ╔═╡ 1f51d7be-c753-4e82-b16f-192640a3e42b
with_theme(my_theme) do
	fig_states = Figure(size=(600,500))
	ax_real = Axis(fig_states[1,1], aspect=1., titlesize=18, xlabel=L"x", ylabel=L"y")
	hreal = contourf!(ax_real, sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1])
	scatter!(ax_real, [0.3], [0.3], markersize=25, color=:black)
	scatter!(ax_real, [0.3], [0.3], markersize=18, color=:red)
	Colorbar(fig_states[1,2], hreal, label=L"u(x,y)", tellheight=true)
	resize_to_layout!(fig_states)
	saveFigure("true_soln", fig_states)
	fig_states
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
	pullback_samps = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820))
		pullback_samp = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[:])), reference_quad_points)
		pullback_quads[level] = pullback_quad
		pullback_samps[level] = pullback_samp
		fig_pullback_samps,_,_ = scatter(pullback_samp, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $S_%$level^\sharp\eta_%$level$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
end

# ╔═╡ 180dce47-6461-4a5a-ac01-1a9f75a9c64b
begin
	rESS_discount = 0.8
	GLOBAL_MIN_R_ESS = 0.50
	temper_candidates = [1e-3, 1e-2, (0.025:0.025:1.0)...]
	temper_thresholds = [0., 0.5, 0.8, 1.0]
	function get_next_fidelity(prev_fidelity, prev_temper, temper_thresholds)
		prev_fidelity == length(temper_thresholds) && return length(temper_thresholds)
		prev_fidelity + (prev_temper >= temper_thresholds[prev_fidelity+1])
	end
	md"## Initialize parameters for adapting the inverse temperature ``\beta``"
end

# ╔═╡ f3145d38-9813-4063-ae53-7f518cbe9f5d
function find_beta(dim, obs_noise_var, biasing_dist, eval_dict, start_temper, temper_candidates, min_rESS, max_temper = 1.; min_rESS_global=GLOBAL_MIN_R_ESS)
	min_rESS = max(min_rESS, min_rESS_global)
	@assert start_temper <= 1.
	tmp_pts, tmp_wts = Utils.multiple_importance_sampling(dim, start_temper, obs_noise_var, biasing_dist, eval_dict)
	rESS = 1 / (length(tmp_wts)*sum(abs2,tmp_wts))
	if rESS < min_rESS
		@warn "Starting temper param $start_temper has rESS < min_rESS, $rESS < $min_rESS"
	end
	pts, wts = tmp_pts, tmp_wts
	tmp_rESS = rESS
	srt_candidates = sort(temper_candidates[temper_candidates .> start_temper])
	temper_idx, temper = 1, start_temper
	while tmp_rESS > min_rESS && temper_idx <= length(srt_candidates)
		temper = srt_candidates[temper_idx]
		tmp_pts, tmp_wts = Utils.multiple_importance_sampling(dim, temper, obs_noise_var, biasing_dist, eval_dict)
		tmp_rESS = 1 / (length(tmp_wts)*sum(abs2,tmp_wts))
		tmp_rESS < min_rESS && break
		pts, wts, rESS = tmp_pts, tmp_wts, tmp_rESS
		temper_idx += 1
	end
	return min(temper, max_temper), pts, wts, rESS
end

# ╔═╡ 62c3c76c-d671-4705-95cf-2cbc02b752ee
begin
	empty!(biasing_dists)
	empty!(eval_dicts)
	N_eval0 = 25
	rng0 = Xoshiro(28302832)
	pts0 = Utils.qmc_points(rng0, dim, N_eval0)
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
	temper_beta0, pts0_final, wts0_final, rESS0 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, 0., temper_candidates, rESS_discount)
	@info "Level 0: $(sum(length, eval_dicts)) total evaluations, inv. temp $temper_beta0, rESS $rESS0"
end

# ╔═╡ 06873f6e-12cf-4f03-a2e4-ec57e81978f9
create_quad_plot2d(pts0_final, wts0_final, 0)

# ╔═╡ e66ee6fc-28e1-4212-a847-81a381092158
begin
	total_order_0 = 4
	maxiters_0 = 1000
	L2_0 = 1e-3
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0), serialize_prefix=serialize_prefix_0)
end

# ╔═╡ 57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
begin
	pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)
end;

# ╔═╡ 6ed68e02-c856-43d6-a386-58c67153181d
create_comparison_plot(pullback_trimap0, temper_beta0, 0)

# ╔═╡ 15aa2029-6b6a-40b5-b13b-62a3ca4d6fc9
Int(numCoeffs(trimap0)), length(wts0_final)

# ╔═╡ 2894de28-faf8-462b-927a-46eab13699fd
pullback_samples(trimap0, 0)

# ╔═╡ d3e922b1-5ddb-4588-bad0-3ded1ae0912b
# begin
# 	S_0_pr, S_M_0, S_0_tri0, S_M_tri0, loss_str0 = print_distances(trimap0, temper_beta0, 0, maxiter=10_000)
# 	loss_str0
# end

# ╔═╡ f3fc3850-b8ab-413b-9ce6-6ce16037ea29
begin
	N_eval1 = 25
	while length(biasing_dists) > 2
		pop!(biasing_dists)
		pop!(biasing_dists)
	end
	rng1 = copy(rng0)
	pts1_ref = Utils.qmc_points(rng1, dim, N_eval1)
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

# ╔═╡ 0d474893-da66-447e-af86-c5e8cb11d34f
begin
	temper_beta1, pts1_final, wts1_final, rESS1 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta0, temper_candidates, rESS_discount*rESS0)
	@info "Level 1:total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta1, rESS $rESS1"
end

# ╔═╡ 98527fac-d3eb-4254-b003-0ccc774a652f
create_quad_plot2d(pts1_final, wts1_final, 1)

# ╔═╡ a1bae642-57fa-4458-9ba2-17992e7665d0
begin
	total_order_1 = 5
	maxiters_1 = 1000
	L2_1 = 1e-3
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	trimap1,_ = Utils.TrainTransport_UniformRef(total_order_1, pts1_final, wts1_final, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
end

# ╔═╡ 15184ec6-5fe9-42e2-b9b9-5fe4139108cc
begin
	trimap1_comp = trimap1
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\tilde{\pi}_1 = S_1^\sharp\eta$"
end

# ╔═╡ 7e5f00a3-5104-47b8-8a1b-97de35ea85c5
create_comparison_plot(pullback_trimap1, temper_beta1, 1)

# ╔═╡ 93bc1651-eceb-4cd1-89c2-fc58bb991e38
pullback_samples(trimap1_comp, 1)

# ╔═╡ 7931178e-2d0c-471f-92bd-b78051eacda0
begin
	while length(biasing_dists) > 2
		pop!(biasing_dists)
		pop!(biasing_dists)
	end
	N_eval2 = 25
	rng2 = copy(rng1)
	pts2_ref = Utils.qmc_points(rng2, dim, N_eval2)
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

# ╔═╡ b280f2f4-299e-4486-bf7e-89e45a95ee90
begin
	temper_beta2, pts2_final, wts2_final, rESS2 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta1, temper_candidates, rESS_discount*rESS1)
	@info "Level 2: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta2, rESS $rESS2"
end

# ╔═╡ e5af4b83-6827-48fe-bd3d-e91607775c8c
create_quad_plot2d(pts2_final, wts2_final, 2)

# ╔═╡ 88b1d58c-34a8-4727-bb69-112296778dc8
begin
	total_order_2 = 5
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	maxiters_2 = 1000
	L2_2 = 1e-3
	trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
end

# ╔═╡ cdfe3be8-d57a-4a61-a214-2ca4e760d80a
begin
	trimap2_comp = trimap2
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\tilde{\pi}_2 = S_2^\sharp\eta$"
end

# ╔═╡ ed31b76c-4603-4ae5-9df6-477c14ee037a
create_comparison_plot(pullback_trimap2, temper_beta2, 2)

# ╔═╡ e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
pullback_samples(trimap2, 2)

# ╔═╡ 2e104720-53f9-4cba-a00a-ca1cebdd65cd
begin
	while length(biasing_dists) > 3
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval3 = 25
	rng3 = copy(rng2)
	pts3_ref = Utils.qmc_points(rng3, dim, N_eval3)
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
	temper_beta3, pts3_final, wts3_final, rESS3 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta2, temper_candidates, rESS_discount*rESS2)
	@info "Level 3: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta3, rESS $rESS3"
end

# ╔═╡ a228215d-0ebe-4368-b674-335f9fc2d3ca
create_quad_plot2d(pts3_final, wts3_final, 3)

# ╔═╡ 91510436-b538-4609-a7e3-ab1c3ad3e254
begin
	total_order_3 = 5
	maxiters_3 = 1000
	L2_3 = 1e-3
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	trimap3,_ = Utils.TrainTransport_UniformRef(total_order_3, pts3_final, wts3_final, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
end

# ╔═╡ 62798e7d-a14e-4305-ac77-d02cc623e1cb
Int(numCoeffs(trimap3)), length(wts3_final)

# ╔═╡ 6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
begin
	trimap3_comp = trimap3
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\tilde{\pi}_3 = S_3^\sharp\eta$"
end

# ╔═╡ 4dbd32f8-5065-4aaf-83a1-1856accdd507
create_comparison_plot(pullback_trimap3, temper_beta3, 3)

# ╔═╡ c60fd84c-edef-469b-821e-ce48e6b775da
pullback_samples(trimap3_comp, 3)

# ╔═╡ b5683001-fa63-4fa0-a129-a846e4960996
begin
	while length(biasing_dists) > 0 && biasing_dists[end] === pullback_trimap3
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval4 = 25
	rng4 = copy(rng3)
	pts4_ref = Utils.qmc_points(rng4, dim, N_eval4)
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

# ╔═╡ 3881eab3-70fd-4f01-b743-026c5a53a282
begin
	temper_beta4, pts4_final, wts4_final, rESS4 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta3, temper_candidates, rESS_discount*rESS3)
	@info "Level 4: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta4, rESS $rESS4"
end

# ╔═╡ ad6f6c23-b7c5-4b08-8af2-a7329686974e
# begin
# 	temper_beta4 = 0.85
# 	pts4_final, wts4_final = Utils.multiple_importance_sampling(dim, temper_beta4, obs_noise_var, biasing_dists, eval_dicts)
# 	@info "Total evaluations, step 4: $(length(wts4_final))"
# end

# ╔═╡ 92e72947-c781-4400-8934-77ad38661b80
create_quad_plot2d(pts4_final, wts4_final, 4)

# ╔═╡ dc53c313-ebee-4f43-98fb-61a780b461cc
begin
	total_order_4 = 6
	maxiters_4 = 1000
	L2_4 = 1e-3
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
end

# ╔═╡ 516b05cc-abf3-4673-b66f-a574f1aabc1c
Int(numCoeffs(trimap4)), length(wts4_final)

# ╔═╡ 34fe6fc4-82fa-4360-ba99-d9d735f1790f
begin
	trimap4_comp = trimap4
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Create $\tilde{\pi}_4 = S_4^\sharp\eta$"
end

# ╔═╡ ffd41857-f4ec-40fa-8be4-0f7d177a114d
create_comparison_plot(pullback_trimap4, temper_beta4, 4, :heatmap)

# ╔═╡ 827a23a9-5d58-469c-9bae-bdbbd61eb384
pullback_samples(trimap4_comp, 4)

# ╔═╡ 7d479468-0795-4cf9-849c-3156fdf5762d
begin
	while length(biasing_dists) > 5
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval5 = 25
	rng5 = copy(rng4)
	pts5_ref = Utils.qmc_points(rng5, dim, N_eval5)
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
	temper_beta5, pts5_final, wts5_final, rESS5 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta4, temper_candidates, rESS_discount*rESS4)
	@info "Level 5: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta5, rESS $rESS5"
end

# ╔═╡ 5d0b2002-5dd8-4a29-913a-fa7529bd4517
create_quad_plot2d(pts5_final, wts5_final, 5)

# ╔═╡ 0d63c285-ace0-42e8-8562-0eb13c23c883
begin
	total_order_5 = 7
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	maxiters_5 = 1000
	L2_5 = 1e-3
	trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
end

# ╔═╡ 0c147255-7d56-4f0a-874b-5024ff8e1277
Int(numCoeffs(trimap5)), length(wts5_final)

# ╔═╡ 12f8fa73-8dbc-4db5-95de-205dbe009f9c
begin
	trimap5_comp = trimap5
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 5e6dda1d-913c-45cf-b859-65c100fef7fa
create_comparison_plot(pullback_trimap5, temper_beta5, 5, :heatmap)

# ╔═╡ b6eaff1b-30b9-436c-80ff-c61ec39218b6
pullback_samples(trimap5_comp, 5)

# ╔═╡ 69b935fa-9c77-4317-9c39-9fef2e18f9c0
begin
	while length(biasing_dists) > 0 && biasing_dists[end] === pullback_trimap5
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval6 = 25
	rng6 = copy(rng5)
	pts6_ref = Utils.qmc_points(rng6, dim, N_eval6)
	pts6_targ = Inverse(trimap5_comp, zeros(0,N_eval6), pts6_ref)
	logpdf_pts6 = zeros(N_eval6)
	logpdf!(logpdf_pts6, pullback_trimap5, pts6_targ)
	pde_eval_dict6 = pde_eval_dict_T()
	@progress for j in 1:N_eval6
		pde_eval = observe(obs_interface, pts6_targ[:,j])
		pde_eval_dict6[pts6_targ[:,j]] = (pde_eval, logpdf_pts6[j])
	end
	push!(biasing_dists, pullback_trimap5)
	push!(eval_dicts, pde_eval_dict6)
end

# ╔═╡ d32f30e3-3dbd-49fb-a2ce-7b261b14f4e5
begin
	temper_beta6, pts6_final, wts6_final, rESS6 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta5, temper_candidates, rESS_discount*rESS5)
	@info "Level 6: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta6, rESS $rESS6"
end

# ╔═╡ b2240531-6f82-459d-96dd-9c46db511aa0


# ╔═╡ 8e6d796a-5903-4369-9a94-b8104516c5fb
create_quad_plot2d(pts6_final, wts6_final, 6)

# ╔═╡ 7c9cb5bb-6da4-4be2-afb1-9c0618d03f0a
begin
	total_order_6 = 8
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	maxiters_6 = 1000
	L2_6 = 1e-3
	trimap6,_ = Utils.TrainTransport_UniformRef(total_order_6, pts6_final, wts6_final, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
end

# ╔═╡ b608cff0-0415-470a-b0b3-385ad877254b
Int(numCoeffs(trimap6)), length(wts6_final)

# ╔═╡ 4d03cd47-e442-49eb-a2d5-ba38f3eebe05
begin
	trimap6_comp = trimap6
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Create $\tilde{\pi}_6 = S_6^\sharp\eta$"
end

# ╔═╡ 4af167ab-a537-4b02-a4f8-5fb4854fa226
create_comparison_plot(pullback_trimap6, temper_beta6, 6, :heatmap)

# ╔═╡ affb9766-923d-4352-8f3c-15c76375ee6b
pullback_samples(trimap6_comp, 6)

# ╔═╡ f1dd84f2-5b9c-43e5-a228-0b287c901850
# begin
# 	kl_5_to_end = Utils.calculate_reverse_KL(pullback_trimap5, reference_quad_points, reference_quad_weights, reference_quad_evals, 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_M) = %$kl_5_to_end"
# end

# ╔═╡ d7282794-8848-4303-96f0-fb1f144fa6e2
begin
	while length(biasing_dists) > 7
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval7 = 25
	rng7 = copy(rng6)
	pts7_ref = Utils.qmc_points(rng7, dim, N_eval7)
	pts7_targ = Inverse(trimap6_comp, zeros(0,N_eval7), pts7_ref)
	logpdf_pts7 = zeros(N_eval7)
	logpdf!(logpdf_pts7, pullback_trimap6, pts7_targ)
	pde_eval_dict7 = pde_eval_dict_T()
	@progress for j in 1:N_eval7
		pde_eval = observe(obs_interface, pts7_targ[:,j])
		pde_eval_dict7[pts7_targ[:,j]] = (pde_eval, logpdf_pts7[j])
	end
	push!(biasing_dists, pullback_trimap6)
	push!(eval_dicts, pde_eval_dict7)
end

# ╔═╡ ce46fe2a-9c19-4c8e-bcc7-bc7302031c97
begin
	temper_beta7, pts7_final, wts7_final, rESS7 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta6, temper_candidates, rESS_discount*rESS6)
	@info "Level 7: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta7, rESS $rESS7, $(length(wts7_final))"
end

# ╔═╡ d2f6375e-8bb3-4458-b4d0-78755eac4793
create_quad_plot2d(pts7_final, wts7_final, 7)

# ╔═╡ df551f2b-1e46-4aa2-b24f-226ad0f72aaa
begin
	total_order_7 = 8
	serialize_prefix_7 = joinpath(img_prefix, "serial/7/")
	maxiters_7 = 1000
	L2_7 = 1e-3
	trimap7,_ = Utils.TrainTransport_UniformRef(total_order_7, pts7_final, wts7_final, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
end

# ╔═╡ ae9e13c0-c9bd-47ad-9846-8a2c08f9ab60
Int(numCoeffs(trimap7)), length(wts7_final)

# ╔═╡ 96c4aff5-046c-4dbb-bec5-f26ed0dc692d
begin
	trimap7_comp = trimap7
	pullback_trimap7 = Utils.PullbackDistribution(trimap7_comp, ref_distribution)
	md"Create $\tilde{\pi}_7 = S_7^\sharp\eta$"
end

# ╔═╡ 2165787c-ed3c-421b-91d2-f45800a29525
create_comparison_plot(pullback_trimap7, temper_beta7, 7, :heatmap)

# ╔═╡ cf9425ed-6a46-4c44-a12e-504fd3000993
pullback_samples(trimap7_comp, 7)

# ╔═╡ a8c0e329-f176-4a3c-863b-e20a32c84999
begin
	while length(biasing_dists) > 8
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval8 = 25
	rng8 = copy(rng7)
	pts8_ref = Utils.qmc_points(rng8, dim, N_eval8)
	pts8_targ = Inverse(trimap7_comp, zeros(0,N_eval8), pts8_ref)
	logpdf_pts8 = zeros(N_eval8)
	logpdf!(logpdf_pts8, pullback_trimap7, pts8_targ)
	pde_eval_dict8 = pde_eval_dict_T()
	@progress for j in 1:N_eval8
		pde_eval = observe(obs_interface, pts8_targ[:,j])
		pde_eval_dict8[pts8_targ[:,j]] = (pde_eval, logpdf_pts8[j])
	end
	push!(biasing_dists, pullback_trimap7)
	push!(eval_dicts, pde_eval_dict8)
end

# ╔═╡ 7cfda540-6716-4b1e-a76e-1f606c5b42b3
begin
	temper_beta8, pts8_final, wts8_final, rESS8 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta7, temper_candidates, rESS_discount*rESS7)
	@info "Level 8: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta8, rESS $rESS8"
end

# ╔═╡ bb8a93e2-ea03-46f6-a03a-e5b4bac9a467
length(wts8_final)

# ╔═╡ 8412aeaf-6577-44db-8a04-f7b64d4e3867
create_quad_plot2d(pts8_final, wts8_final, 8)

# ╔═╡ f305ede8-1290-46ad-99b0-391ffdf301fa
begin
	total_order_8 = 9
	serialize_prefix_8 = joinpath(img_prefix, "serial/8/")
	maxiters_8 = 1000
	L2_8 = 1e-3
	trimap8,_ = Utils.TrainTransport_UniformRef(total_order_8, pts8_final, wts8_final, maxiters=maxiters_8, solver=optimizer, L2_penalty=Returns(L2_8), serialize_prefix=serialize_prefix_8)
end

# ╔═╡ 8c860aef-4495-4fb8-a603-b652d838d5de
begin
	trimap8_comp = trimap8
	pullback_trimap8 = Utils.PullbackDistribution(trimap8_comp, ref_distribution)
	md"Create $\tilde{\pi}_8 = S_8^\sharp\eta$"
end

# ╔═╡ febe36bb-0c68-455e-8ee6-b8e035f22f13
create_comparison_plot(pullback_trimap8, temper_beta8, 8, :heatmap)

# ╔═╡ 9aedc322-e385-4208-8c7e-8f32ad1914d2
pullback_samples(trimap8_comp, 8)

# ╔═╡ 523d7717-83c6-4ee0-9782-cb63f76e4949
begin
	while length(biasing_dists) > 9
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval9 = 25
	rng9 = copy(rng8)
	pts9_ref = Utils.qmc_points(rng9, dim, N_eval9)
	pts9_targ = Inverse(trimap8_comp, zeros(0,N_eval9), pts9_ref)
	logpdf_pts9 = zeros(N_eval9)
	logpdf!(logpdf_pts9, pullback_trimap8, pts9_targ)
	pde_eval_dict9 = pde_eval_dict_T()
	@progress for j in 1:N_eval9
		pde_eval = observe(obs_interface, pts9_targ[:,j])
		pde_eval_dict9[pts9_targ[:,j]] = (pde_eval, logpdf_pts9[j])
	end
	push!(biasing_dists, pullback_trimap8)
	push!(eval_dicts, pde_eval_dict9)
end

# ╔═╡ 89cbe51c-c070-40c7-a947-5cf92fa0e186
begin
	temper_beta9, pts9_final, wts9_final, rESS9 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta8, temper_candidates, rESS_discount*rESS8)
	@info "Level 9: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta9, rESS $rESS9"
end

# ╔═╡ 05c2dc34-97b9-4e93-8bd2-d7af13a7406b
create_quad_plot2d(pts9_final, wts9_final, 9)

# ╔═╡ 13ea65c1-98f8-4b9a-90aa-a75ade5667ef
begin
	total_order_9 = 9
	serialize_prefix_9 = joinpath(img_prefix, "serial/9/")
	maxiters_9 = 1000
	L2_9 = 1e-3
	trimap9,_ = Utils.TrainTransport_UniformRef(total_order_9, pts9_final, wts9_final, maxiters=maxiters_9, solver=optimizer, L2_penalty=Returns(L2_9), serialize_prefix=serialize_prefix_9)
end

# ╔═╡ 10a8f897-37ce-4715-8ed5-e14c75d151f9
begin
	trimap9_comp = trimap9
	pullback_trimap9 = Utils.PullbackDistribution(trimap9_comp, ref_distribution)
	md"Create $\tilde{\pi}_9 = S_9^\sharp\eta$"
end

# ╔═╡ d3c52396-5535-4bad-9bf3-92bcf9af1044
create_comparison_plot(pullback_trimap9, temper_beta9, 9, :heatmap)

# ╔═╡ dd8ef96c-08a0-4897-a60a-815dba9af73c
pullback_samples(trimap9_comp, 9)

# ╔═╡ 63931d7a-33ef-4ea9-8cb4-06d5cb281f22
begin
	while length(biasing_dists) > 10
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval10 = 25
	rng10 = copy(rng9)
	pts10_ref = Utils.qmc_points(rng10, dim, N_eval10)
	pts10_targ = Inverse(trimap9_comp, zeros(0,N_eval10), pts10_ref)
	logpdf_pts10 = zeros(N_eval10)
	logpdf!(logpdf_pts10, pullback_trimap9, pts10_targ)
	pde_eval_dict10 = pde_eval_dict_T()
	@progress for j in 1:N_eval10
		pde_eval = observe(obs_interface, pts10_targ[:,j])
		pde_eval_dict10[pts10_targ[:,j]] = (pde_eval, logpdf_pts10[j])
	end
	push!(biasing_dists, pullback_trimap9)
	push!(eval_dicts, pde_eval_dict10)
end

# ╔═╡ ad7f4d91-73af-44b1-a9c8-5da515936533
begin
	temper_beta10, pts10_final, wts10_final, rESS10 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta9, temper_candidates, rESS_discount*rESS9)
	@info "Level 10: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta10, rESS $rESS10"
end

# ╔═╡ b404b412-9758-41d5-b1b5-417404e578cf
create_quad_plot2d(pts10_final, wts10_final, 10)

# ╔═╡ 47b6b30a-e36e-4e1a-88e0-1b52d08160ff
begin
	total_order_10 = 10
	serialize_prefix_10 = joinpath(img_prefix, "serial/10/")
	maxiters_10 = 1000
	L2_10 = 1e-3
	trimap10,_ = Utils.TrainTransport_UniformRef(total_order_10, pts10_final, wts10_final, maxiters=maxiters_10, solver=optimizer, L2_penalty=Returns(L2_10), serialize_prefix=serialize_prefix_10)
end

# ╔═╡ 50703bfc-ffa3-445a-9602-fea0c41914e1
begin
	trimap10_comp = trimap10
	pullback_trimap10 = Utils.PullbackDistribution(trimap10_comp, ref_distribution)
	md"Create $\tilde{\pi}_{10} = S_{10}^\sharp\eta$"
end

# ╔═╡ 6534b2f0-5927-4842-a0f1-5b01a76e696e
create_comparison_plot(pullback_trimap10, temper_beta10, 10, :heatmap)

# ╔═╡ 42bcf07f-62e1-4510-b50d-b91ced08b2d1
pullback_samples(trimap10_comp, 10)

# ╔═╡ acad23d4-43bf-4292-9b36-5e27154af047
begin
	while length(biasing_dists) > 0 && biasing_dists[end] === pullback_trimap10
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval11 = 25
	rng11 = copy(rng10)
	pts11_ref = Utils.qmc_points(rng11, dim, N_eval11)
	pts11_targ = Inverse(trimap10_comp, zeros(0,N_eval11), pts11_ref)
	logpdf_pts11 = zeros(N_eval11)
	logpdf!(logpdf_pts11, pullback_trimap10, pts11_targ)
	pde_eval_dict11 = pde_eval_dict_T()
	@progress for j in 1:N_eval11
		pde_eval = observe(obs_interface, pts11_targ[:,j])
		pde_eval_dict11[pts11_targ[:,j]] = (pde_eval, logpdf_pts11[j])
	end
	push!(biasing_dists, pullback_trimap10)
	push!(eval_dicts, pde_eval_dict11)
end

# ╔═╡ 1734d7e2-1ea3-42fd-bc48-57ad416c54f7
begin
	temper_beta11, pts11_final, wts11_final, rESS11 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta10, temper_candidates, rESS_discount*rESS10)
	@info "Level 11: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta11, rESS $rESS11"
end

# ╔═╡ 11909d51-5d3e-4775-978a-b70461c0191f
create_quad_plot2d(pts11_final, wts11_final, 11)

# ╔═╡ e49d8597-9dd4-4ce5-9f50-d0f109ad56e9
begin
	total_order_11 = 10
	serialize_prefix_11 = joinpath(img_prefix, "serial/11/")
	maxiters_11 = 1000
	L2_11 = 1e-3
	trimap11,_ = Utils.TrainTransport_UniformRef(total_order_11, pts11_final, wts11_final, maxiters=maxiters_11, solver=optimizer, L2_penalty=Returns(L2_11), serialize_prefix=serialize_prefix_11)
end

# ╔═╡ 00a19499-c972-4831-81a9-1fd0406c6c70
begin
	trimap11_comp = trimap11
	pullback_trimap11 = Utils.PullbackDistribution(trimap11_comp, ref_distribution)
	md"Create $\tilde{\pi}_{11} = S_{11}^\sharp\eta$"
end

# ╔═╡ a1bd87fa-3ae3-494d-a8f9-0e850e6dcded
create_comparison_plot(pullback_trimap11, temper_beta11, 11, :heatmap)

# ╔═╡ cb72a088-e4d2-4977-b74a-d648dcd78aca
pullback_samples(trimap11_comp, 11)

# ╔═╡ c4357229-a7d5-4a64-9c6c-1c5f7e38e108
begin
	while length(biasing_dists) > 12
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval12 = 25
	rng12 = copy(rng11)
	pts12_ref = Utils.qmc_points(rng12, dim, N_eval12)
	pts12_targ = Inverse(trimap11_comp, zeros(0,N_eval12), pts12_ref)
	logpdf_pts12 = zeros(N_eval12)
	logpdf!(logpdf_pts12, pullback_trimap11, pts12_targ)
	pde_eval_dict12 = pde_eval_dict_T()
	@progress for j in 1:N_eval12
		pde_eval = observe(obs_interface, pts12_targ[:,j])
		pde_eval_dict12[pts12_targ[:,j]] = (pde_eval, logpdf_pts12[j])
	end
	push!(biasing_dists, pullback_trimap11)
	push!(eval_dicts, pde_eval_dict12)
end

# ╔═╡ 3c73135a-f79a-4edb-b5cd-e03da1d79627
begin
	temper_beta12, pts12_final, wts12_final, rESS12 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta11, temper_candidates, rESS_discount*rESS11)
	@info "Level 12: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta12, rESS $rESS12"
end

# ╔═╡ 9c28c47a-f4ab-4add-af70-c7a94cfcc9f1
create_quad_plot2d(pts12_final, wts12_final, 12)

# ╔═╡ c1157603-e83d-4ea3-a7e2-eeaef63d8e71
begin
	total_order_12 = 11
	serialize_prefix_12 = joinpath(img_prefix, "serial/12/")
	maxiters_12 = 1000
	L2_12 = 1e-3
	trimap12,_ = Utils.TrainTransport_UniformRef(total_order_12, pts12_final, wts12_final, maxiters=maxiters_12, solver=optimizer, L2_penalty=Returns(L2_12), serialize_prefix=serialize_prefix_12)
end

# ╔═╡ 5e008dcb-c919-4e65-8eaf-bf0ec3b67055
begin
	trimap12_comp = trimap12
	pullback_trimap12 = Utils.PullbackDistribution(trimap12_comp, ref_distribution)
	md"Create $\tilde{\pi}_{12} = S_{12}^\sharp\eta$"
end

# ╔═╡ e71beba6-1ad4-48fb-b777-601790688382
create_comparison_plot(pullback_trimap12, temper_beta12, 12, :heatmap)

# ╔═╡ 6b7ead62-4356-4eca-8fa7-e4819a227d84
pullback_samples(trimap12_comp, 12)

# ╔═╡ 463b8ff0-893c-4254-a949-2e7c686dc65f
begin
	while length(biasing_dists) > 13
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval13 = 25
	rng13 = copy(rng12)
	pts13_ref = Utils.qmc_points(rng13, dim, N_eval13)
	pts13_targ = Inverse(trimap12_comp, zeros(0,N_eval13), pts13_ref)
	logpdf_pts13 = zeros(N_eval13)
	logpdf!(logpdf_pts13, pullback_trimap12, pts13_targ)
	pde_eval_dict13 = pde_eval_dict_T()
	@progress for j in 1:N_eval13
		pde_eval = observe(obs_interface, pts13_targ[:,j])
		pde_eval_dict13[pts13_targ[:,j]] = (pde_eval, logpdf_pts13[j])
	end
	push!(biasing_dists, pullback_trimap12)
	push!(eval_dicts, pde_eval_dict13)
end

# ╔═╡ 9f12dedb-bf6b-4844-b65b-a9fc8396d387
begin
	temper_beta13, pts13_final, wts13_final, rESS13 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta12, temper_candidates, rESS_discount*rESS12)
	@info "Level 13: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta13, rESS $rESS13"
end

# ╔═╡ 08a01185-687a-43b9-88f0-75dc4e3104aa
create_quad_plot2d(pts13_final, wts13_final, 13)

# ╔═╡ 8fe4583e-de66-4b81-908d-700a44cbf323
begin
	total_order_13 = 12
	serialize_prefix_13 = joinpath(img_prefix, "serial/13/")
	maxiters_13 = 1000
	L2_13 = 1e-3
	trimap13,_ = Utils.TrainTransport_UniformRef(total_order_13, pts13_final, wts13_final, maxiters=maxiters_13, solver=optimizer, L2_penalty=Returns(L2_13), serialize_prefix=serialize_prefix_13)
end

# ╔═╡ f652b201-5d49-48ab-b16e-edd4c33f2c9a
begin
	trimap13_comp = trimap13
	pullback_trimap13 = Utils.PullbackDistribution(trimap13_comp, ref_distribution)
	md"Create $\tilde{\pi}_{13} = S_{13}^\sharp\eta$"
end

# ╔═╡ 34086432-7267-48f5-8471-d9bf4e22b9c6
create_comparison_plot(pullback_trimap13, temper_beta13, 13, :heatmap)

# ╔═╡ 6c09f4b7-f3d6-4e7f-a01c-233e8a1f6d99
pullback_samples(trimap13_comp, 13)

# ╔═╡ 115dbfc7-6b75-46c3-a579-784af85e01ef
begin
	while length(biasing_dists) > 0 && biasing_dists[end] === pullback_trimap13
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval14 = 25
	rng14 = copy(rng13)
	pts14_ref = Utils.qmc_points(rng14, dim, N_eval14)
	pts14_targ = Inverse(trimap13_comp, zeros(0,N_eval14), pts14_ref)
	logpdf_pts14 = zeros(N_eval14)
	logpdf!(logpdf_pts14, pullback_trimap13, pts14_targ)
	pde_eval_dict14 = pde_eval_dict_T()
	@progress for j in 1:N_eval14
		pde_eval = observe(obs_interface, pts14_targ[:,j])
		pde_eval_dict14[pts14_targ[:,j]] = (pde_eval, logpdf_pts14[j])
	end
	push!(biasing_dists, pullback_trimap13)
	push!(eval_dicts, pde_eval_dict14)
end

# ╔═╡ 76b6491a-29d7-4096-b780-44b2a3f7f1e8
begin
	temper_beta14, pts14_final, wts14_final, rESS14 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta13, temper_candidates, rESS_discount*rESS13)
	@info "Level 14: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta14, rESS $rESS14"
end

# ╔═╡ d0ba6354-a286-4ad7-b63a-a7700ddbf833
create_quad_plot2d(pts14_final, wts14_final, 14)

# ╔═╡ 53e3aa02-e05e-4f5e-ba4b-e0f124b93914
begin
	total_order_14 = 12
	serialize_prefix_14 = joinpath(img_prefix, "serial/14/")
	maxiters_14 = 1000
	L2_14 = 1e-3
	trimap14,_ = Utils.TrainTransport_UniformRef(total_order_14, pts14_final, wts14_final, maxiters=maxiters_14, solver=optimizer, L2_penalty=Returns(L2_14), serialize_prefix=serialize_prefix_14)
end

# ╔═╡ b30b046e-fe7c-4bc6-8716-af799dc7047d
begin
	trimap14_comp = trimap14
	pullback_trimap14 = Utils.PullbackDistribution(trimap14_comp, ref_distribution)
	md"Create $\tilde{\pi}_{14} = S_{14}^\sharp\eta$"
end

# ╔═╡ 4596bfa4-389f-4eda-b5c9-26562e9dbf1d
create_comparison_plot(pullback_trimap14, temper_beta14, 14, :heatmap)

# ╔═╡ b92f0419-7cbc-41be-9b10-10a8d8f88c8b
pullback_samples(trimap14_comp, 14)

# ╔═╡ c3a1a137-1f8e-4fd8-9b09-312efe0ac404
begin
	while length(biasing_dists) > 0 && biasing_dists[end] === pullback_trimap14
		pop!(biasing_dists)
		pop!(eval_dicts)
	end
	N_eval15 = 25
	rng15 = copy(rng14)
	pts15_ref = Utils.qmc_points(rng15, dim, N_eval15)
	pts15_targ = Inverse(trimap14_comp, zeros(0,N_eval15), pts15_ref)
	logpdf_pts15 = zeros(N_eval15)
	logpdf!(logpdf_pts15, pullback_trimap14, pts15_targ)
	pde_eval_dict15 = pde_eval_dict_T()
	@progress for j in 1:N_eval15
		pde_eval = observe(obs_interface, pts15_targ[:,j])
		pde_eval_dict15[pts15_targ[:,j]] = (pde_eval, logpdf_pts15[j])
	end
	push!(biasing_dists, pullback_trimap14)
	push!(eval_dicts, pde_eval_dict15)
end

# ╔═╡ a5d9009e-6e94-442c-95f5-0ebb4a371c6c
begin
	temper_beta15, pts15_final, wts15_final, rESS15 = find_beta(dim, obs_noise_var, biasing_dists, eval_dicts, temper_beta14, temper_candidates, rESS_discount*rESS14)
	@info "Level 15: total evaluations $(sum(length, eval_dicts)), inv. temp $temper_beta15, rESS $rESS15"
end

# ╔═╡ 79a6989f-cf8a-47a0-8e23-8bb7932fe397
create_quad_plot2d(pts15_final, wts15_final, 15)

# ╔═╡ 77105f13-9a24-42b0-b60a-982efee5616a
begin
	total_order_15 = 12
	serialize_prefix_15 = joinpath(img_prefix, "serial/15/")
	maxiters_15 = 1000
	L2_15 = 1e-3
	trimap15,_ = Utils.TrainTransport_UniformRef(total_order_15, pts15_final, wts15_final, maxiters=maxiters_15, solver=optimizer, L2_penalty=Returns(L2_15), serialize_prefix=serialize_prefix_15)
end

# ╔═╡ 4a7b03d9-794f-474a-a02a-a4e0fd39be36
begin
	trimap15_comp = trimap15
	pullback_trimap15 = Utils.PullbackDistribution(trimap15_comp, ref_distribution)
	md"Create $\tilde{\pi}_{15} = S_{15}^\sharp\eta$"
end

# ╔═╡ 379e3ec4-44e7-4dba-af1e-f9d18f044640
create_comparison_plot(pullback_trimap15, temper_beta15, 15, :heatmap)

# ╔═╡ 7ab1be35-bec6-48ea-95d5-6969cce27f93
pullback_samples(trimap15_comp, 15)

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

# ╔═╡ 47241b64-15f8-4c84-bda0-f8436d17b5f2
md"### This costs us $(sum(length, eval_dicts)) evaluations"

# ╔═╡ 5193b4d7-a021-4abe-8947-ce5e2565aa05
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	num_coeffs_0, num_coeffs_1, num_coeffs_2, num_coeffs_3, num_coeffs_4, num_coeffs_5, num_coeffs_6, num_coeffs_7, num_coeffs_8, num_coeffs_9, num_coeffs_10, num_coeffs_11, num_coeffs_12, num_coeffs_13, num_coeffs_14, num_coeffs_15 = map(numCoeffs, [trimap0, trimap1, trimap2, trimap3, trimap4, trimap5, trimap6, trimap7, trimap8, trimap9, trimap10, trimap11, trimap12, trimap13, trimap14, trimap15])
	function hyperparam_vector(j, prefixes=["temper_beta", "N_eval", "num_coeffs_", "maxiters_"])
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
	pts_final = [pts0_final, pts1_final, pts2_final, pts3_final, pts4_final, pts5_final, pts6_final, pts7_final, pts8_final, pts9_final, pts10_final, pts11_final, pts12_final, pts13_final, pts14_final, pts15_final]
	wts_final = [wts0_final, wts1_final, wts2_final, wts3_final, wts4_final, wts5_final, wts6_final, wts7_final, wts8_final, wts9_final, wts10_final, wts11_final, wts12_final, wts13_final, wts14_final, wts15_final]
	moments_errors = [Utils.get_moments_error(quad..., ref_mean, ref_cov) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ b1663e7f-2db8-44e9-9197-eecacd601f7b
begin
	length_scale = 5e-2
	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[:], posterior_pts, posterior_wts, reference_quad_points, reference_quad_weights[:])[5:6]
end

# ╔═╡ 3e62167d-6715-4939-a867-6c6e3db842d1
begin
	error_table, fig_errors = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd[1:length(IS_mean_errs)], rel_sqe_mmd[1:length(IS_mean_errs)], halign=:left)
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
		column_names=[raw"$\beta_j$", raw"$n_j$", raw"$p_j$", raw"$\mathrm{rESS}$"],
		values=reduce(vcat, hyperparam_vector(k, ["temper_beta", "N_eval", "num_coeffs_", "rESS"])' for k in 0:length(pts_final)-1)
	)
	Utils.print_latex_table(hyperparam_table)
	Utils.print_markdown_table(hyperparam_table)
end

# ╔═╡ 52a3b51a-0df4-4b18-82c1-f528cbae8757
Utils.print_latex_table(error_table); Utils.print_markdown_table(error_table)

# ╔═╡ 19ca1be6-373c-4ab7-9036-1cfe07df0d00
begin
	full_table = (;
		column_names = [hyperparam_table.column_names..., error_table.column_names...],
		values = hcat(hyperparam_table.values, error_table.values)
	)
	Utils.print_latex_table(full_table)
	Utils.print_markdown_table(full_table)
end

# ╔═╡ 7d27868e-688e-49cc-baee-4ac4bd1186f5
function clip(t,a,b)
	@assert a < b
	min(max(a,t),b)
end

# ╔═╡ 88be29d4-a45b-48d6-bb5b-4c7c286213b5
with_theme(my_theme, Axis=(;limits=(0.,1.,0.,1.), aspect=1., titlesize=25), fontsize=20) do
	j, num_levels, logratio_cmap = 15, 10, :balance
	c = x->clip(x,-50,50)
	ptsj, wtsj = pts15_final, wts15_final
	fine_grid, fine_grid_mesh_mat, fine_grid_obs = grid_1d, grid_2d, obs_grid_mat
	px_size = 400
	fig = Figure(size=(2.8*px_size, 2.3*px_size))
	gl_dens = fig[1,1] = GridLayout()
	gl_other = fig[2,1] = GridLayout()
	
	# DENSITY PLOTS
	temper_beta_j, pullback_trimap_j = hyperparam_vector(j, ["temper_beta", "pullback_trimap"])
	norm_const_j = Utils.create_norm_const_true(vec(reference_quad_weights), vec(reference_quad_evals), temper_beta_j, obs_noise_var)
	pullback_logpdf = zeros(size(fine_grid_mesh_mat, 2))
	logpdf!(pullback_logpdf, pullback_trimap_j, fine_grid_mesh_mat)
	logpdf_pullback = reshape(pullback_logpdf, length(fine_grid), :)
	logpdf_true = -temper_beta_j * fine_grid_obs / (2obs_noise_var) .- log(norm_const_j)
	pdf_true = exp.(logpdf_true)
	pdf_pullback = exp.(logpdf_pullback)
	logratio = pdf_true .* exp.(logpdf_true - logpdf_pullback)
	logratio_max = c(quantile(vec(logratio), 0.98))
	logratio[(logratio .> logratio_max) .| (logratio .== Inf)] .= logratio_max
	@info "" size(fine_grid) size(pdf_true) size(pdf_pullback) size(logratio)
	colorrange_pdf = [c(m((m(pdf_true), m(pdf_pullback)))) for m in (minimum, maximum)]
	levels_pdf = range(colorrange_pdf[1], colorrange_pdf[2], length=num_levels)
	colorrange_logratio = (-c(logratio_max), c(logratio_max))
	@info "" colorrange_logratio
	levels_logratio = range(colorrange_logratio[1], colorrange_logratio[2], length=20)
	ax_true = Axis(gl_dens[1,1], title=L"\pi_{%$j}")
	ax_pullback = Axis(gl_dens[1,2], title=L"\tilde{\pi}_{%$j}")
	ax_logratio = Axis(gl_dens[1,3], title=L"\pi_{%$j}\,\log\,\frac{\pi_{%$j}}{\tilde{\pi}_{%$j}}")
	heatmap!(ax_true, fine_grid, fine_grid, pdf_true, colorrange=colorrange_pdf)
	heatmap!(ax_pullback, fine_grid, fine_grid, pdf_pullback, colorrange=colorrange_pdf)
	heatmap!(ax_logratio, fine_grid, fine_grid, logratio, colormap = logratio_cmap, colorrange=colorrange_logratio)
	map(hideydecorations!, (ax_true, ax_pullback, ax_logratio))
	map(hidexdecorations!, (ax_true, ax_pullback, ax_logratio))
	Colorbar(gl_dens[2,1:2], colorrange=colorrange_pdf, vertical=false, flipaxis=false)
	Colorbar(gl_dens[2,3], colorrange=extrema(levels_logratio), colormap = logratio_cmap, vertical=false, flipaxis=false)
	colgap!(gl_dens,18)

	# SCATTER PLOTS
	gl_quad = gl_other[1,1] = GridLayout()
	ax_quad_j = Axis(gl_quad[1,1], title=L"(\theta_{%$j},N_{%$j}w_{%$j})\sim \pi_{%$j}", xlabel=L"x", ylabel=L"y")
	quad_sc = scatter!(ptsj, markersize = 30*sqrt.(wtsj/maximum(wtsj)), color=wtsj*length(wtsj))
	cb_quad = Colorbar(gl_quad[1,2], quad_sc)
	gl_quad_left_pad = px_size*(1/8)
	ax_quad_j.alignmode = Mixed(left=gl_quad_left_pad)
	colsize!(gl_quad, 1, gl_quad_left_pad + px_size)
	colsize!(gl_quad, 2, px_size/20)
	colgap!(gl_quad, 0)
	gl_samps = gl_other[1,2] = GridLayout()
	ax_pullback_samps = Axis(gl_samps[1,1], title=L"\tilde{\theta}_{%$j}\sim\tilde{\pi}_{%$j}", xlabel=L"x", ylabel=L"y")
	ax_pullback_samps.alignmode = Mixed(left=gl_quad_left_pad)
	scatter!(pullback_samps[j], color=(:black, 0.15))
	colsize!(gl_samps, 1, gl_quad_left_pad+px_size)
	resize_to_layout!(fig)
	saveFigure("pullback_composite", fig)
	fig
end

# ╔═╡ 111e801c-b94d-4b09-a9b8-0beeac17bd21
rESS_table = (;column_names = vcat(error_table.column_names,["rESS"]), metric_labels=vcat(error_table.metric_labels, ["rESS"]),values=hcat(error_table.values,rESS_vals), group=hcat(error_table.group, 5*ones(Int,5)), category=hcat(error_table.category, 0:4))

# ╔═╡ 0e8b01b6-ff14-4ee4-a033-e87237b95022
begin
	N_steps, N_metrics = length(pts_final), 4
	cols = Makie.wong_colors()
	fig_mmd = Figure(size=(800,600))
	ax_mmd = Axis(fig_mmd[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\frac{d(\hat{\pi}_j,\pi_M)}{d(\pi_\theta,\pi_M)}$", xticks=0:12)
	barplot!(rESS_table.category[:], rESS_table.values[:], dodge=rESS_table.group[:], color=cols[rESS_table.group[:]])
	fig_mmd_labels = rESS_table.metric_labels
	fig_mmd_elements = [PolyElement(polycolor = cols[i]) for i in 1:length(fig_mmd_labels)]
	legend_mmd = Legend(fig_mmd[1,1], fig_mmd_elements, fig_mmd_labels, L"Error metric$ $",
        tellheight = false,
        tellwidth = false,
        margin = (10, 10, 10, 10),
        halign = :right, valign = :top, orientation = :vertical)
	legend_mmd.nbanks=2
	fig_mmd
end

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
# begin
# 	num_evals = length.([pde_eval_dict0, pde_eval_dict1, pde_eval_dict2, pde_eval_dict3, pde_eval_dict4, pde_eval_dict5])
# 	num_evals_str = join(string.(num_evals), " + ")
# 	num_evals_total = sum(num_evals)
# 	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
# end

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╠═b0fd5474-620f-47c5-905b-21f1aaeec745
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╠═e095d43b-388c-4367-b1b8-d1fd50e1e640
# ╠═1f51d7be-c753-4e82-b16f-192640a3e42b
# ╟─4a692257-2328-43d2-9604-cf888e1deabd
# ╟─3590be8d-c70a-4e36-b731-414af888e1eb
# ╟─640521d7-86a2-41a7-b23a-fdc9f1bc011e
# ╟─a8ba4228-0f81-4edb-86a9-cc84b77057f3
# ╟─bb287d09-8abe-4c54-933d-56fa415eba2d
# ╠═1448ab46-0c05-4141-b53c-cecbda115031
# ╠═47018995-c9bc-4cdd-bae0-fa8c23e9e77a
# ╠═180dce47-6461-4a5a-ac01-1a9f75a9c64b
# ╠═f3145d38-9813-4063-ae53-7f518cbe9f5d
# ╠═62c3c76c-d671-4705-95cf-2cbc02b752ee
# ╠═9e609ed7-4ec1-4602-83e1-7f2c7f8344b2
# ╟─06873f6e-12cf-4f03-a2e4-ec57e81978f9
# ╠═e66ee6fc-28e1-4212-a847-81a381092158
# ╠═57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
# ╟─6ed68e02-c856-43d6-a386-58c67153181d
# ╠═15aa2029-6b6a-40b5-b13b-62a3ca4d6fc9
# ╠═2894de28-faf8-462b-927a-46eab13699fd
# ╟─d3e922b1-5ddb-4588-bad0-3ded1ae0912b
# ╠═f3fc3850-b8ab-413b-9ce6-6ce16037ea29
# ╠═0d474893-da66-447e-af86-c5e8cb11d34f
# ╟─98527fac-d3eb-4254-b003-0ccc774a652f
# ╠═a1bae642-57fa-4458-9ba2-17992e7665d0
# ╠═15184ec6-5fe9-42e2-b9b9-5fe4139108cc
# ╟─7e5f00a3-5104-47b8-8a1b-97de35ea85c5
# ╠═93bc1651-eceb-4cd1-89c2-fc58bb991e38
# ╠═7931178e-2d0c-471f-92bd-b78051eacda0
# ╠═b280f2f4-299e-4486-bf7e-89e45a95ee90
# ╟─e5af4b83-6827-48fe-bd3d-e91607775c8c
# ╠═88b1d58c-34a8-4727-bb69-112296778dc8
# ╠═cdfe3be8-d57a-4a61-a214-2ca4e760d80a
# ╟─ed31b76c-4603-4ae5-9df6-477c14ee037a
# ╠═e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
# ╠═2e104720-53f9-4cba-a00a-ca1cebdd65cd
# ╠═d7962734-6a06-47a3-a1f2-98d896148462
# ╠═a228215d-0ebe-4368-b674-335f9fc2d3ca
# ╠═91510436-b538-4609-a7e3-ab1c3ad3e254
# ╠═62798e7d-a14e-4305-ac77-d02cc623e1cb
# ╠═6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
# ╠═4dbd32f8-5065-4aaf-83a1-1856accdd507
# ╠═c60fd84c-edef-469b-821e-ce48e6b775da
# ╠═b5683001-fa63-4fa0-a129-a846e4960996
# ╠═3881eab3-70fd-4f01-b743-026c5a53a282
# ╟─ad6f6c23-b7c5-4b08-8af2-a7329686974e
# ╟─92e72947-c781-4400-8934-77ad38661b80
# ╠═dc53c313-ebee-4f43-98fb-61a780b461cc
# ╠═516b05cc-abf3-4673-b66f-a574f1aabc1c
# ╠═34fe6fc4-82fa-4360-ba99-d9d735f1790f
# ╟─ffd41857-f4ec-40fa-8be4-0f7d177a114d
# ╠═827a23a9-5d58-469c-9bae-bdbbd61eb384
# ╠═7d479468-0795-4cf9-849c-3156fdf5762d
# ╠═94672527-3c88-4270-92a6-c69b0989ebbe
# ╟─5d0b2002-5dd8-4a29-913a-fa7529bd4517
# ╠═0d63c285-ace0-42e8-8562-0eb13c23c883
# ╠═0c147255-7d56-4f0a-874b-5024ff8e1277
# ╠═12f8fa73-8dbc-4db5-95de-205dbe009f9c
# ╟─5e6dda1d-913c-45cf-b859-65c100fef7fa
# ╠═b6eaff1b-30b9-436c-80ff-c61ec39218b6
# ╠═69b935fa-9c77-4317-9c39-9fef2e18f9c0
# ╠═d32f30e3-3dbd-49fb-a2ce-7b261b14f4e5
# ╠═b2240531-6f82-459d-96dd-9c46db511aa0
# ╟─8e6d796a-5903-4369-9a94-b8104516c5fb
# ╠═7c9cb5bb-6da4-4be2-afb1-9c0618d03f0a
# ╠═b608cff0-0415-470a-b0b3-385ad877254b
# ╠═4d03cd47-e442-49eb-a2d5-ba38f3eebe05
# ╠═4af167ab-a537-4b02-a4f8-5fb4854fa226
# ╟─affb9766-923d-4352-8f3c-15c76375ee6b
# ╟─f1dd84f2-5b9c-43e5-a228-0b287c901850
# ╠═d7282794-8848-4303-96f0-fb1f144fa6e2
# ╠═ce46fe2a-9c19-4c8e-bcc7-bc7302031c97
# ╟─d2f6375e-8bb3-4458-b4d0-78755eac4793
# ╠═df551f2b-1e46-4aa2-b24f-226ad0f72aaa
# ╠═ae9e13c0-c9bd-47ad-9846-8a2c08f9ab60
# ╠═96c4aff5-046c-4dbb-bec5-f26ed0dc692d
# ╟─2165787c-ed3c-421b-91d2-f45800a29525
# ╟─cf9425ed-6a46-4c44-a12e-504fd3000993
# ╠═a8c0e329-f176-4a3c-863b-e20a32c84999
# ╠═7cfda540-6716-4b1e-a76e-1f606c5b42b3
# ╠═bb8a93e2-ea03-46f6-a03a-e5b4bac9a467
# ╟─8412aeaf-6577-44db-8a04-f7b64d4e3867
# ╠═f305ede8-1290-46ad-99b0-391ffdf301fa
# ╠═8c860aef-4495-4fb8-a603-b652d838d5de
# ╠═febe36bb-0c68-455e-8ee6-b8e035f22f13
# ╠═9aedc322-e385-4208-8c7e-8f32ad1914d2
# ╠═523d7717-83c6-4ee0-9782-cb63f76e4949
# ╠═89cbe51c-c070-40c7-a947-5cf92fa0e186
# ╟─05c2dc34-97b9-4e93-8bd2-d7af13a7406b
# ╠═13ea65c1-98f8-4b9a-90aa-a75ade5667ef
# ╠═10a8f897-37ce-4715-8ed5-e14c75d151f9
# ╠═d3c52396-5535-4bad-9bf3-92bcf9af1044
# ╠═dd8ef96c-08a0-4897-a60a-815dba9af73c
# ╠═63931d7a-33ef-4ea9-8cb4-06d5cb281f22
# ╠═ad7f4d91-73af-44b1-a9c8-5da515936533
# ╠═b404b412-9758-41d5-b1b5-417404e578cf
# ╠═47b6b30a-e36e-4e1a-88e0-1b52d08160ff
# ╠═50703bfc-ffa3-445a-9602-fea0c41914e1
# ╠═6534b2f0-5927-4842-a0f1-5b01a76e696e
# ╠═42bcf07f-62e1-4510-b50d-b91ced08b2d1
# ╠═acad23d4-43bf-4292-9b36-5e27154af047
# ╠═1734d7e2-1ea3-42fd-bc48-57ad416c54f7
# ╟─11909d51-5d3e-4775-978a-b70461c0191f
# ╠═e49d8597-9dd4-4ce5-9f50-d0f109ad56e9
# ╠═00a19499-c972-4831-81a9-1fd0406c6c70
# ╠═a1bd87fa-3ae3-494d-a8f9-0e850e6dcded
# ╠═cb72a088-e4d2-4977-b74a-d648dcd78aca
# ╠═c4357229-a7d5-4a64-9c6c-1c5f7e38e108
# ╠═3c73135a-f79a-4edb-b5cd-e03da1d79627
# ╠═9c28c47a-f4ab-4add-af70-c7a94cfcc9f1
# ╠═c1157603-e83d-4ea3-a7e2-eeaef63d8e71
# ╠═5e008dcb-c919-4e65-8eaf-bf0ec3b67055
# ╠═e71beba6-1ad4-48fb-b777-601790688382
# ╟─6b7ead62-4356-4eca-8fa7-e4819a227d84
# ╠═463b8ff0-893c-4254-a949-2e7c686dc65f
# ╠═9f12dedb-bf6b-4844-b65b-a9fc8396d387
# ╠═08a01185-687a-43b9-88f0-75dc4e3104aa
# ╠═8fe4583e-de66-4b81-908d-700a44cbf323
# ╠═f652b201-5d49-48ab-b16e-edd4c33f2c9a
# ╠═34086432-7267-48f5-8471-d9bf4e22b9c6
# ╠═6c09f4b7-f3d6-4e7f-a01c-233e8a1f6d99
# ╠═115dbfc7-6b75-46c3-a579-784af85e01ef
# ╠═76b6491a-29d7-4096-b780-44b2a3f7f1e8
# ╟─d0ba6354-a286-4ad7-b63a-a7700ddbf833
# ╠═53e3aa02-e05e-4f5e-ba4b-e0f124b93914
# ╠═b30b046e-fe7c-4bc6-8716-af799dc7047d
# ╠═4596bfa4-389f-4eda-b5c9-26562e9dbf1d
# ╠═b92f0419-7cbc-41be-9b10-10a8d8f88c8b
# ╠═c3a1a137-1f8e-4fd8-9b09-312efe0ac404
# ╠═a5d9009e-6e94-442c-95f5-0ebb4a371c6c
# ╠═79a6989f-cf8a-47a0-8e23-8bb7932fe397
# ╠═77105f13-9a24-42b0-b60a-982efee5616a
# ╠═4a7b03d9-794f-474a-a02a-a4e0fd39be36
# ╟─379e3ec4-44e7-4dba-af1e-f9d18f044640
# ╟─7ab1be35-bec6-48ea-95d5-6969cce27f93
# ╟─3af5eb72-a1f0-4f1c-a085-8286b6b55538
# ╟─1fa27a01-ad12-4055-a4f0-b07efd17d455
# ╟─728504ac-0860-4812-af65-6a0f03cc66c6
# ╟─f66276d6-eacd-498b-9a4a-141cf31e6d7f
# ╟─03a8612e-ab94-42f8-aefb-46aff068d68c
# ╟─1357e94e-2e09-4c82-a063-d41cdf5bf4f4
# ╟─874908b8-caad-4bfb-93d3-8f0268371a02
# ╟─d335d379-427b-4f9b-9f19-30ff758c6f67
# ╟─0323d55c-caa8-4368-a477-807ebc563987
# ╟─c6e5e093-a9a4-461c-89f9-c09245a0b702
# ╟─47241b64-15f8-4c84-bda0-f8436d17b5f2
# ╠═5193b4d7-a021-4abe-8947-ce5e2565aa05
# ╠═d5340539-c0f6-4cd4-8935-1fc98826948f
# ╠═66ad760f-7c3d-4a71-b368-69c71cf0c8c5
# ╠═b1663e7f-2db8-44e9-9197-eecacd601f7b
# ╠═3e62167d-6715-4939-a867-6c6e3db842d1
# ╟─97469670-41d6-4e46-bc36-a93e9a7b7017
# ╟─b30be9e5-30fe-42cc-bb0e-b15028c1bfff
# ╠═db09cbec-b9a6-4b79-a9a7-0159a367db68
# ╟─52a3b51a-0df4-4b18-82c1-f528cbae8757
# ╠═19ca1be6-373c-4ab7-9036-1cfe07df0d00
# ╠═7d27868e-688e-49cc-baee-4ac4bd1186f5
# ╟─88be29d4-a45b-48d6-bb5b-4c7c286213b5
# ╠═111e801c-b94d-4b09-a9b8-0beeac17bd21
# ╠═0e8b01b6-ff14-4ee4-a033-e87237b95022
# ╟─670743d2-1e89-4910-ae89-ef4150e4ab53
# ╟─93496fdb-329f-4aed-910d-9e25e192a308
