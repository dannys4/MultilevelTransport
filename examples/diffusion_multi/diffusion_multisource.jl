### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 22fb1cb2-332b-11ef-017d-e75635663ecc
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ c0c4dd23-9938-48e8-9a93-4151576b9e53
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2, OptimalTransport

# ╔═╡ f9f99715-eb62-4303-ac4c-8c76b2b70461
begin
	rng = Xoshiro(8230482)
	img_prefix = "/root/figs/diffusion_multi/"
	serial_prefix = joinpath(img_prefix, "serial/")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
	use_serialized = true
	include("../utils.jl")
	md"### Setup"
end

# ╔═╡ 36e48dcb-4e03-4653-b339-5329f5d60cec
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

# ╔═╡ 6031cacc-768a-47ae-af70-91a1785cf7b6
md"### Make sure MrHyDE and MParT initialized"

# ╔═╡ 99613610-fe5f-4da9-a8c4-5023ab3d7f41
MrHyDE.Concurrency(), MParT.Concurrency()

# ╔═╡ 96bf75e7-c382-4300-9cb3-1dd755f58df6
begin
	observation_setup_prefix = "/root/examples/diffusion_multi/input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos", "ypos"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.2^2
	dim = length(params)
	ref_distribution = product_distribution(fill(Uniform(), dim))
	md"### Initialize MrHyDE models"
end

# ╔═╡ d42b8f6a-323e-4b69-a1c3-d0ec0455f3ad
begin
	my_theme = theme_latexfonts()
	update_theme!(my_theme)
	update_theme!(my_theme, backgroundcolor = (:white,0), fontsize=24, Axis=(backgroundcolor = (:white,0),titlesize=25, xlabelsize=23, ylabelsize=23, limits=(0.,1.,0.,1.), rightspinevisible=false, topspinevisible=false), Colorbar=(;spinewidth=0,ticksvisible=false,ticklabelpad=5))
	Makie.set_theme!(my_theme)
end

# ╔═╡ 83c58e85-e1a6-43ac-9d32-d0eeb389f27e
begin
	fine_grid = 0.:0.025:1.
	fine_grid_obs = Vector{Matrix{Float64}}(undef, length(obs_interfaces))
	fine_grid_mesh = [fine_grid[[idx[1],idx[2]]] for idx in CartesianIndices((1:length(fine_grid),1:length(fine_grid)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	if use_serialized
		@load joinpath(serial_prefix, "fine_grid_obs.jld2") fine_grid_obs fine_grid fine_grid_mesh_mat
	else
		fine_grid_obs = [zeros(length(fine_grid_mesh)) for _ in eachindex(obs_interfaces)]
		@progress for idx in CartesianIndices((1:length(fine_grid_mesh), 1:length(obs_interfaces)))
			fine_grid_obs[idx[2]][idx[1]] = observe(obs_interfaces[idx[2]], fine_grid_mesh[idx[1]])
		end
		fine_grid_obs = map(m->reshape(m,length(fine_grid),:),fine_grid_obs)
		@save joinpath(serial_prefix, "fine_grid_obs.jld2") fine_grid_obs fine_grid fine_grid_mesh_mat
	end
	md"### Evaluate the likelihoods on a fine grid"
end

# ╔═╡ 76cae162-ab31-422e-a5d8-fa250f5b86c7
begin
	N_pts_mean_ref_1d = 15
	pts_quad_mean, wts_quad_mean = Utils.CreateTensorQuadrature(N_pts_mean_ref_1d, dim)
	ref_observe_evals = zeros(size(pts_quad_mean,2))
	if use_serialized
		@load joinpath(serial_prefix, "ref_observe_evals.jld2") ref_observe_evals
	else
		@progress for j in axes(pts_quad_mean,2)
			ref_observe_evals[j] = observe(obs_interface_hi, pts_quad_mean[:,j])
		end
		@save joinpath(serial_prefix, "ref_observe_evals.jld2") ref_observe_evals
	end
	log_wts_quad_post = map(j-> -ref_observe_evals[j]/(2*obs_noise_var) + log(wts_quad_mean[j]), eachindex(wts_quad_mean))
	wts_quad_post = exp.(log_wts_quad_post .- log(sum(exp.(log_wts_quad_post))))
	ref_mean = pts_quad_mean*wts_quad_post
	md"Mean of hi-fidelity likelihood is ($(ref_mean[1]), $(ref_mean[2]))"
end

# ╔═╡ 63668ca0-98b1-4206-b9c6-44e16cdf85ec
begin
	fine_grid_logdens = map(x->(-x/(2obs_noise_var)) .- log(mean(exp.(-x/(2obs_noise_var)))), fine_grid_obs)
	fine_grid_dens = [fine_grid_logdens[1], fine_grid_logdens[2]-fine_grid_logdens[1], fine_grid_logdens[3]-fine_grid_logdens[2]]
	map(x->exp(maximum(x)-minimum(x)), fine_grid_dens)
end

# ╔═╡ 73edbc2e-c75a-4b4e-aacc-6e73d5982387
with_theme(my_theme, Axis=(;aspect=1.,limits=(0.,1.,0.,1.), xticks=0:0.2:0.8, yticks=0:0.2:1, xlabel=L"x", ylabel=L"y")) do
	px_size=500
	fig = Figure(size=(2.5*px_size, px_size))
	gl = fig[1,1] = GridLayout()
	contour_levels = 30
	colorrange = [exp.(m(map(m, fine_grid_dens))) for m in (minimum, maximum)]
	levels = range(colorrange..., length=contour_levels)
	ax_j = nothing
	for j in eachindex(obs_interfaces)
		title = j == 1 ? L"\,\pi_0" : L"\,\pi_{%$(j-1)}/\pi_{%$(j-2)}"
		ax_j = Axis(gl[1,j]; title)
		j!=1 && hideydecorations!(ax_j)
		contourf!(ax_j, fine_grid, fine_grid, exp.(fine_grid_dens[j]); levels)
	end
	colgap!(gl, 0)
	gl_cb = fig[1,2] = GridLayout()
	Colorbar(gl_cb[1,1]; colorrange, tellheight=true)
	rowsize!(gl_cb, 1, size(ax_j.scene)[2])
	resize_to_layout!(fig)
	saveFigure("likelihoods", fig)
	fig
end

# ╔═╡ b7599481-2041-46a1-8622-8dd775adbca9
md"""### Ratio of minimum to maximum density values

Represents roughly how close each density is to uniform
"""

# ╔═╡ fc443363-c799-4e1b-9820-14daa68b7274
# map(x->minimum(x)/maximum(x), fine_grid_dens)

# ╔═╡ 698c4aee-bafb-461b-825f-7d7a756fa0e8
optimizer = Utils.Nesterov()

# ╔═╡ eee86cb6-a57a-4ba2-bd62-2176dbadf19f
begin
	reference_quad_points = Matrix{Float64}[]
	reference_quad_weights = Vector{Float64}[]
	reference_quad_evals = Vector{Float64}[]
	for j in 0:2
		pts_j, wts_j, evals_j = Utils.get_reference_quad(joinpath(serial_prefix, string(j)))
		push!(reference_quad_points, pts_j)
		push!(reference_quad_weights, wts_j[:])
		push!(reference_quad_evals, evals_j[:])
	end
	md"### Create the reference quadrature for calculating KL divergence"
end

# ╔═╡ 798a18fc-3a75-47e2-9290-673887b5e7f4
begin
	function error_metric(trimap, temper_beta, fidelity, error_type::Symbol; N_quad_trimap = 50^2, kwargs...)
		@assert error_type in [:to_target, :current_level] "Unexpected error type $error_type"
		left_idx, right_idx, left_temper_beta, right_temper_beta = nothing, nothing, nothing, nothing
		if error_type == :to_target
			left_idx, left_temper_beta = length(obs_interfaces), 1.
			right_idx, right_temper_beta = fidelity, temper_beta
		elseif error_type == :current_level
			left_idx, left_temper_beta = fidelity, temper_beta
			right_idx, right_temper_beta = 1, 0. # Doesn't matter which index, we just take beta=0 to get prior
		else
			throw(InvalidStateException())
		end
		absolute_error = Utils.quadrature_trimap_sinkhorn_div2(dim, N_quad_trimap, trimap,
			reference_quad_points[left_idx], reference_quad_weights[left_idx], reference_quad_evals[left_idx], left_temper_beta, obs_noise_var; kwargs...)
		
		comp_error = Utils.quadrature_sinkhorn_div2(
			reference_quad_points[left_idx], reference_quad_weights[left_idx], reference_quad_evals[left_idx], left_temper_beta, 
			reference_quad_points[right_idx], reference_quad_weights[right_idx], reference_quad_evals[right_idx], right_temper_beta,
			obs_noise_var; kwargs...)
		
		absolute_error, comp_error
	end
	
	function print_distances(trimap, temper_beta, fidelity, level; kwargs...)
		j = level # alias
		targ_abs, targ_comp = error_metric(trimap, temper_beta, fidelity, :to_target; kwargs...)
		curr_abs, curr_comp = error_metric(trimap, temper_beta, fidelity, :current_level; kwargs...)
		ell_str = L"S_\varepsilon(\pi_%$j, \pi_\theta) = %$curr_comp,\;S_\varepsilon(\pi_M,\pi_%$j) = %$targ_comp,\;S_\varepsilon(\pi_%$j,S_%$j^\sharp\eta_%$j) = %$curr_abs,\;S_\varepsilon(\pi_M, S_%$j^\sharp\eta_%$j) = %$targ_abs"
		curr_comp, targ_comp, curr_abs, targ_abs, ell_str
	end
	md"### Add sinkhorn divergences"
end;

# ╔═╡ 839cefae-8c1c-4e14-8574-5a36a8d9a56d
begin
	create_quad_plot2d(args...) = Utils.create_quad_plot2d(saveFigure, args...)
	function create_comparison_plot(pullback, temper_beta, fidelity, level, args...)
		norm_const = Utils.create_norm_const_true(reference_quad_weights[fidelity], reference_quad_evals[fidelity], temper_beta, obs_noise_var)
		Utils.create_comparison_plot2d(saveFigure, fine_grid, fine_grid_mesh_mat, pullback, temper_beta, fine_grid_obs[fidelity], obs_noise_var, level, norm_const, args...)
	end
	md"### Add assorted plotting functions"
end

# ╔═╡ 8751282e-e1f7-466f-bc49-5d00484cd770
begin
	biasing_dists = [Distribution[] for _ in eachindex(obs_interfaces)]
	eval_dicts = [Utils.pde_eval_dict_T[] for _ in eachindex(obs_interfaces)]
	pullback_quads = Dict{Int,Matrix{Float64}}()
	pullback_samps = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, fidelity, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820))
		pullback_samp = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[fidelity])), reference_quad_points[fidelity])
		pullback_quads[level] = pullback_quad
		pullback_samps[level] = pullback_samp
		fig_pullback_samps,_,_ = scatter(pullback_samp, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $S_%$level^\sharp\eta_%$level$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
end

# ╔═╡ dd8e2de8-838e-494a-9bb9-712cfcc5b238
begin
	rESS_discount = 0.80
	GLOBAL_MIN_R_ESS = 0.50
	temper_candidates = [1e-3, 1e-2, (0.025:0.025:1.0)...]
	temper_thresholds = [0., 0.5, 0.8, 1.0]
	function get_next_fidelity(prev_fidelity, prev_temper, temper_thresholds)
		prev_fidelity+1 == length(temper_thresholds) && return prev_fidelity
		prev_fidelity + (prev_temper >= temper_thresholds[prev_fidelity+1])
	end
	md"## Initialize parameters for adapting the inverse temperature ``\beta``"
end

# ╔═╡ 330c3985-5c17-4ed6-bfce-8a626a97adb4
function find_beta(dim, obs_noise_var, biasing_dist, eval_dict, start_temper, temper_candidates, min_rESS, max_temper; min_rESS_global=GLOBAL_MIN_R_ESS)
	min_rESS = max(min_rESS, min_rESS_global)
	@assert start_temper <= 1.
	tmp_pts, tmp_wts = Utils.multiple_importance_sampling(dim, start_temper, obs_noise_var, biasing_dist, eval_dict)
	rESS = 1 / (length(tmp_wts)*sum(abs2,tmp_wts))
	start_temper >= 1.0 && return start_temper, tmp_pts, tmp_wts, rESS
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

# ╔═╡ fe8356ae-7bc2-424d-9013-6cbc687f2065
begin
	fidelity0 = 1
	empty!(biasing_dists[fidelity0])
	empty!(eval_dicts[fidelity0])
	
	N_eval0 = 25
	rng0 = Xoshiro(204820152)
	pts0 = Utils.qmc_points(rng0, dim, N_eval0)
	pde_eval_dict0 = Utils.pde_eval_dict_T()
	@progress for j in axes(pts0,2)
		pde_eval = observe(obs_interfaces[fidelity0], pts0[:,j])
		pde_eval_dict0[pts0[:,j]] = (pde_eval,0.)
	end
	push!(biasing_dists[fidelity0], ref_distribution)
	push!(eval_dicts[fidelity0], pde_eval_dict0)
end

# ╔═╡ 5060bbe4-ab64-42e4-b10d-caae8c7a0eb1
begin
	temper_beta0, pts0_final, wts0_final, rESS0 = find_beta(dim, obs_noise_var, biasing_dists[fidelity0], eval_dicts[fidelity0], 0., temper_candidates, rESS_discount, temper_thresholds[fidelity0+1])
	@info "Level 0: $(length(wts0_final)) total evaluations, inv. temp $temper_beta0"
end

# ╔═╡ e5f3cd93-5372-4603-8f30-d177aca1a5b0
create_quad_plot2d(pts0_final, wts0_final, 0)

# ╔═╡ 9fbadf9b-934f-4752-acbc-6f26884fd1fe
begin
	total_order_0 = 4
	L2_0 = 1e-3
	maxiters_0 = 1000
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0))
end;

# ╔═╡ 3b15c20e-7196-48bd-a312-e0061d25b7dc
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)

# ╔═╡ 3d538505-063d-4af6-827c-a4e3d94c5838
create_comparison_plot(pullback_trimap0, temper_beta0, fidelity0, 0)

# ╔═╡ 5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
# begin
# 	kl_0_to_0 = Utils.calculate_reverse_KL(pullback_trimap0, reference_quad_points[1], reference_quad_weights[fidelity0], reference_quad_evals[fidelity0], temper_beta0, obs_noise_var)
# 	kl_0_to_end = Utils.calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
# end

# ╔═╡ 5b437ad9-d58b-4252-a1cb-9211ae0e49db
# begin
# 	S_0_pr, S_M_0, S_0_tri0, S_M_tri0, loss_str0 = print_distances(trimap0, temper_beta0, fidelity0, 0)
# 	loss_str0
# end

# ╔═╡ dd736bb3-78c2-48bf-a3e5-a7c0b69f3cb1
pullback_samples(trimap0, fidelity0, 0)

# ╔═╡ bf3ca160-5de3-4de7-aa83-73ecf68a4d60
begin
	fidelity1 = get_next_fidelity(fidelity0, temper_beta0, temper_thresholds)
	while length(biasing_dists[fidelity1]) > 0 && biasing_dists[fidelity1][end] === pullback_trimap0
		pop!(biasing_dists[fidelity1])
		pop!(eval_dicts[fidelity1])
	end
	N_eval1 = 25
	rng1 = copy(rng0)
	pts1_ref = Utils.qmc_points(rng1, dim, N_eval1)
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

# ╔═╡ d6810a22-d2ed-46fa-8434-b460592f6dd6
begin
	temper_beta1, pts1_final, wts1_final, rESS1 = find_beta(dim, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1], temper_beta0, temper_candidates, rESS_discount*rESS0, temper_thresholds[fidelity1+1])
	@info "Level 1: fidelity $fidelity1, total evaluations $(length(wts1_final)), inv. temp $temper_beta1"
end

# ╔═╡ a1201aac-48fe-4195-ba14-6a7b9fa453cf
# begin
# 	mset1 = MultiIndexing.CreateTotalOrder(dim, 1)
# 	asg1 = AdaptiveSparseGrid(mset1, leja01_closed_nested_new, tol=tol1, max_fcn_evals=N_quad1)
# 	result1, eval_dict1, final_pts1_ref, final_wts1_ref = adaptiveIntegrate!(asg1, integral_fcn1, verbose=true)
# 	@info "" length(eval_dict1)
# 	wts1_adapt = [identity(eval_dict1[final_pts1_ref[:,j]])*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
# 	wts1_adapt /= sum(wts1_adapt)
# 	pts1_adapt = Inverse(trimap0_adapt, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
# 	# pts1_adapt, wts1_adapt = Utils.quadratureESSThresh(pts1_adapt, wts1_adapt)
# 	@info "We keep $(length(wts1_adapt)) quadrature points"
# end

# ╔═╡ 452ed946-746d-484d-b732-5738378d91ab
create_quad_plot2d(pts1_final, wts1_final, 1)

# ╔═╡ 62637eb1-41d3-4daa-8a6c-078301a0ee78
begin
	total_order_1 = 6
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	L2_1 = 1e-3
	maxiters_1 = 1_000
	trimap1 = nothing
	if fidelity1 == fidelity0
		trimap1,_ = Utils.TrainTransport_UniformRef(total_order_1, pts1_final, wts1_final, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ cdaac40f-8f56-4e98-a4ff-17c415a51e57
begin
	trimap1_comp = nothing
	if fidelity1 == fidelity0
		trimap1_comp = trimap1
	else
		trimap1_comp = ComposedMap([trimap1, trimap0])
	end
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 3bc30339-01a0-4752-9f37-d4626fea575d
create_comparison_plot(pullback_trimap1, temper_beta1, fidelity1, 1)

# ╔═╡ 45225b92-8718-4e51-926e-62ab0c453a93
# begin
# 	kl_1_to_1 = Utils.calculate_reverse_KL(pullback_trimap1, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta1, obs_noise_var, target_zero_tol=Inf)
# 	kl_1_to_end = Utils.calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_1) = %$kl_1_to_1,\quad\quad D_{KL}(\overline{S}_1^\sharp\eta\|\pi_M) = %$kl_1_to_end$"
# end

# ╔═╡ 70317ab7-51b9-47ec-8f0b-7c786a3b6d9d
# begin
# 	S_1_pr, S_M_1, S_1_tri1, S_M_tri1, loss_str1 = print_distances(trimap1, temper_beta1, fidelity1, 1)
# 	loss_str1
# end

# ╔═╡ 04d34442-ceab-47d0-9db5-729268d6514f
# begin
# 	tol2 = 1e-3
# 	temper_beta2 = 0.7
# 	N_quad2 = 100
# 	function integral_fcn2(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap1_comp_adapt, prefix, x_mat)
# 		log_likelihood = -temper_beta2*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap1_adapt, pullback_x)
# 		exp(log_likelihood - log_pullback[])
# 	end
# 	mset2 = MultiIndexing.CreateTotalOrder(dim, 2)
# 	asg2 = AdaptiveSparseGrid(mset2, gausspatterson01_nested, tol=tol2, max_fcn_evals=N_quad2)
# 	result2, eval_dict2, final_pts2_ref, final_wts2_ref = adaptiveIntegrate!(asg2, integral_fcn2, verbose=true)
# 	@info "" length(eval_dict2)
# end

# ╔═╡ 6bd6dc18-eb27-42bc-bfd2-9b94c2710267
pullback_samples(trimap1_comp, fidelity1, 1)

# ╔═╡ cef32097-7b5b-4b21-aa7d-d175f1143b96
begin
	fidelity2 = get_next_fidelity(fidelity1, temper_beta1, temper_thresholds)
	while length(biasing_dists[fidelity2]) > 0 && biasing_dists[fidelity2][end] === pullback_trimap1
		pop!(biasing_dists[fidelity2])
		pop!(eval_dicts[fidelity2])
	end
	N_eval2 = 25
	rng2 = copy(rng1)
	pts2_ref = Utils.qmc_points(rng2, dim, N_eval2)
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

# ╔═╡ fc9ea862-08b0-47aa-9e08-16dece44dcf2
begin
	temper_beta2, pts2_final, wts2_final, rESS2 = find_beta(dim, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2], temper_beta1, temper_candidates, rESS_discount*rESS1, temper_thresholds[fidelity2+1])
	@info "Level 2: fidelity $fidelity2, total evaluations $(length(wts2_final)), inv. temp $temper_beta2, rESS $rESS2"
end

# ╔═╡ efab3887-e629-4b9b-9508-7a4162663267
create_quad_plot2d(pts2_final, wts2_final, 2)

# ╔═╡ f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
begin
	total_order_2 = 6
	maxiters_2 = 1_000
	L2_2 = 1e-3
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	
	if fidelity2 == fidelity1
		trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ 4e525af4-dd6d-4425-94ca-9c675bee9620
begin
	trimap2_comp = nothing
	if fidelity2 == fidelity1
		trimap2_comp = trimap2
	else
		trimap2_comp = ComposedMap([trimap2, trimap1_comp])
	end
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
create_comparison_plot(pullback_trimap2, temper_beta2, fidelity2, 2)

# ╔═╡ 5e153e56-72f1-4e66-ae04-3d7373ee19fd
# begin
# 	kl_2_to_2 = Utils.calculate_reverse_KL(pullback_trimap2, reference_quad_points[fidelity2], reference_quad_weights[fidelity2], reference_quad_evals[fidelity2], temper_beta2, obs_noise_var, target_zero_tol=Inf)
# 	kl_2_to_end = Utils.calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
# end

# ╔═╡ 139c95f5-80e7-411e-bae0-90004cce72b2
# begin
# 	S_2_pr, S_M_2, S_2_tri2, S_M_tri2, loss_str2 = print_distances(trimap2_comp, temper_beta2, fidelity2, 2; maxiter=10_000)
# 	loss_str2
# end

# ╔═╡ 6432adb5-306a-40bc-a3b3-0ad69634fc27
pullback_samples(trimap2_comp, fidelity2, 2)

# ╔═╡ 7bbb21af-80e5-4e35-a466-66fb58efc30a
begin
	fidelity3 = get_next_fidelity(fidelity2, temper_beta2, temper_thresholds)
	while length(biasing_dists[fidelity3]) > 0 && biasing_dists[fidelity3][end] === pullback_trimap2
		pop!(biasing_dists[fidelity3])
		pop!(eval_dicts[fidelity3])
	end
	N_eval3 = 25
	rng3 = copy(rng2)
	pts3_ref = Utils.qmc_points(rng3, dim, N_eval3)
	pts3_targ = Inverse(trimap2_comp, zeros(0,N_eval3), pts3_ref)
	logpdf_pts3 = zeros(N_eval3)
	logpdf!(logpdf_pts3, pullback_trimap2, pts3_targ)
	pde_eval_dict3 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval3
		pde_eval = observe(obs_interfaces[fidelity3],pts3_targ[:,j])
		pde_eval_dict3[pts3_targ[:,j]] = (pde_eval,logpdf_pts3[j])
	end
	push!(biasing_dists[fidelity3], pullback_trimap2)
	push!(eval_dicts[fidelity3], pde_eval_dict3)
end

# ╔═╡ 626da30f-8413-49eb-8c8e-5c958a829530
begin
	temper_beta3, pts3_final, wts3_final, rESS3 = find_beta(dim, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3], temper_beta2, temper_candidates, rESS_discount*rESS2, temper_thresholds[fidelity3+1])
	@info "Level 3: fidelity $fidelity3, total evaluations $(length(wts3_final)), inv. temp $temper_beta3, rESS $rESS3"
end

# ╔═╡ eb27cdb1-a832-4d19-9c88-5567763f0f4f
# begin
# 	tol3 = 1e-6
# 	temper_beta3 = 0.7
# 	N_quad3=300 #typemax(Int)
# 	function integral_fcn3(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap2_comp_adapt, prefix, x_mat)
# 		log_likelihood = -temper_beta3*observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap2_adapt, pullback_x)
# 		# exp(log_pullback[]) < 1e-5 && return 0.
# 		exp(log_likelihood - log_pullback[])
# 	end
# 	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
# 	asg3 = AdaptiveSparseGrid(mset3, leja01_closed_nested_new, tol=tol3, max_fcn_evals=N_quad3)
# 	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
# 	wts3_adapt = [identity(eval_dict3[final_pts3_ref[:,j]])*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
# 	wts3_adapt /= sum(wts3_adapt)
# 	pts3_adapt = Inverse(trimap2_comp_adapt, zeros(0,length(wts3_adapt)), final_pts3_ref)
# 	@info "" length(eval_dict3)
# end

# ╔═╡ 636d8358-60a0-4e8b-88a9-049597c218c7
# begin
# 	maxIndices3 = mset3.maxDegrees .+ 1
# 	mset_vis3 = fill(NaN, maxIndices3...)
# 	for (j, midx) in enumerate(mset3)
# 		mset_vis3[(midx .+ 1)...] = j
# 	end
# 	fig_mset3 = Figure(size=(600,500))
# 	ax_mset3 = Axis(fig_mset3[1,1], aspect=1., title=L"Multi-index set for $\ell(3)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
# 	hm_mset3 = heatmap!(0:maxIndices3[1]-1, 0:maxIndices3[2]-1, mset_vis3)
# 	hidedecorations!(ax_mset3,label=false,ticklabels=false)
# 	Colorbar(fig_mset3[1,2], hm_mset3, label=L"k", labelrotation=0, labelsize=16)
# 	saveFigure("mset_vis3", fig_mset3)
# 	fig_mset3
# end

# ╔═╡ 502e320c-ebfe-476f-94a7-6997e938eb45
create_quad_plot2d(pts3_final, wts3_final, 3)

# ╔═╡ 62496bbe-095e-4acf-8023-4a96633e7ac2
begin
	total_order_3 = 3
	L2_3 = 1e-3
	maxiters_3 = 1000
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	
	if fidelity3 == fidelity2
		trimap3,_ = Utils.TrainTransport_UniformRef(total_order_3, pts3_final, wts3_final, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 5e236f5b-54ab-4e42-837b-61464579a52d
begin
	trimap3_comp = nothing
	if fidelity3 == fidelity2
		trimap3_comp = trimap3
	else
		trimap3_comp = ComposedMap([trimap3, trimap2_comp])
	end
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_4"
end

# ╔═╡ ad901b42-bee4-4d79-a101-13c34ce220e9
create_comparison_plot(pullback_trimap3, temper_beta3, fidelity3, 3, :heatmap)

# ╔═╡ 796f33d1-edce-48a4-b0f6-107c0a395b84
# begin
# 	kl_3_to_3 = Utils.calculate_reverse_KL(pullback_trimap3, reference_quad_points[fidelity3], reference_quad_weights[fidelity3], reference_quad_evals[fidelity3], temper_beta3, obs_noise_var, target_zero_tol=Inf)
# 	kl_3_to_end = Utils.calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_3^\sharp\eta_3\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
# end

# ╔═╡ 761fbafb-f30b-40de-b2fc-da31c40d2dbe
# begin
# 	S_3_pr, S_M_3, S_3_tri3, S_M_tri3, loss_str3 = print_distances(trimap3_comp, temper_beta3, fidelity3, 3, maxiter=10_000)
# 	loss_str3
# end

# ╔═╡ ff0c99a9-d61c-4dcc-8eaa-1ca4c74d2c41
pullback_samples(trimap3_comp, fidelity3, 3)

# ╔═╡ 03589c91-54c2-4cee-84bb-aca82708aad1
# ╠═╡ disabled = true
#=╠═╡
begin
	using Interpolations
	function bisect_inverse01(f, y; tol=1e-5)
		lo, hi = 0., 1.
		yprev, ynew = -Inf, Inf
	    while hi - lo > tol && abs(yprev - ynew) > tol
			yprev = ynew
	        mid = (lo + hi) / 2
			ynew = f(mid)
	        ynew < y ? lo = mid : hi = mid
	    end
	    return (lo + hi) / 2
	end;
	true3 = exp.(log_true3)
	true3_m1 = cumsum(sum(true3, dims=2)[:])
	true3_m1 ./= true3_m1[end]
	
	true3_c1 = reduce(hcat, cumsum(true3[:,j])/sum(true3[:,j]) for j in axes(true3,2))
	# true3_c1' ./= true3_c1[end,:]

	_ff = Figure(size=(1100,500))
	_ax1 = Axis(_ff[1,1], title=L"S_1")
	_ax2 = Axis(_ff[1,2], title=L"S_2")
	_NN = length(true3_m1)
	lines!(_ax1, fine_grid, true3_m1)
	_hh = heatmap!(_ax2, fine_grid, fine_grid, true3_c1)
	Colorbar(_ff[1,3], _hh)
	_ff
	# lines(true3_c1[:,end-8])
end;
  ╠═╡ =#

# ╔═╡ e98ecbb8-ad87-474c-b496-b81b6f85122a
# ╠═╡ disabled = true
#=╠═╡
begin
	_S1_interp = interpolate(fine_grid, true3_m1, SteffenMonotonicInterpolation())
	_S2_interps = [interpolate(fine_grid, true3_c1[:,j], SteffenMonotonicInterpolation()) for j in 1:_NN]
	function _S2_interp(x)
		x1,x2 = x
		cubic_spline_interpolation(fine_grid, map(int->int(x2), _S2_interps))(x1)
	end
	function _S2_interp_dx2(x)
		x1,x2 = x
		cubic_spline_interpolation(fine_grid, map(int->Interpolations.gradient(int,x2)[], _S2_interps))(x1)
	end
	_S_logdet = x->log(Interpolations.gradient(_S1_interp, x[1])[]) + log(_S2_interp_dx2(x))
	_S_interp = x-> [_S1_interp(x[1]), _S2_interp(x)]
	function _S_interp_inv(y)
		x1 = bisect_inverse01(_S1_interp, y[1])
		j1 = findmin(j->abs(fine_grid[j]-x1), 1:_NN)[2]
		_S2_interp_x1 = _S2_interps[j1]
		x2 = bisect_inverse01(_S2_interp_x1, y[2])
		[x1, x2]
	end
	# _ref = rand(2,10000)
	# _pullbacktrue = reduce(hcat, _S_interp_inv(_ref[:,j]) for j in axes(_ref,2))
	# scatter(_pullbacktrue, color=(:red,0.1), axis=(;aspect=1., limits=(-0.01,1.01,-0.01,1.01)))
	_S_pullback_eval = reshape(exp.(reduce(hcat, _S_logdet(x) for x in eachcol(fine_grid_mesh_mat))), :, _NN)
	_fig_pullback = Figure(size=(1000,500))
	_ax_pullback = Axis(_fig_pullback[1,1], aspect=1.)
	_ax_eval = Axis(_fig_pullback[1,2], aspect=1.)
	contourf!(_ax_eval, fine_grid, fine_grid, exp.(log_true3))
	contourf!(_ax_pullback, fine_grid, fine_grid, _S_pullback_eval)
	_fig_pullback
end;
  ╠═╡ =#

# ╔═╡ 835eb14f-a094-4e71-a3e0-65085a254d89
# ╠═╡ disabled = true
#=╠═╡
begin
	_log_diff_S1_interp = cubic_spline_interpolation(fine_grid, log.(sum(true3,dims=2)/sum(true3))[:])
	_log_diff_S2_interps = [cubic_spline_interpolation(fine_grid, log.(true3[:,j]/sum(true3[:,j]))) for j in 1:_NN]
	function _log_diff_S_interp(x)
		x1, x2 = x
		y1 = _log_diff_S1_interp(x1)
		y2s = [int(x2) for int in _log_diff_S2_interps]
		y2_int = cubic_spline_interpolation(fine_grid, y2s)
		y2 = y2_int(x1)
		y1 + y2
	end
	approx_log_pullback_interp = reduce(hcat, _log_diff_S_interp(x) for x in eachcol(fine_grid_mesh_mat))
	approx_log_pullback_interp = reshape(approx_log_pullback_interp, _NN, _NN)
	contourf(fine_grid, fine_grid, approx_log_pullback_interp)
end;
  ╠═╡ =#

# ╔═╡ a011be1b-bd07-4a65-9424-0e9a35b54cd9
begin
	fidelity4 = get_next_fidelity(fidelity3, temper_beta3, temper_thresholds)
	if fidelity3 != fidelity4
		empty!(biasing_dists[fidelity4])
		empty!(eval_dicts[fidelity4])
	end
	while length(biasing_dists[fidelity4]) > 0 && biasing_dists[fidelity4][end] === pullback_trimap3
		pop!(biasing_dists[fidelity4])
		pop!(eval_dicts[fidelity4])
	end
	N_eval4 = 25
	rng4 = copy(rng3)
	pts4_ref = Utils.qmc_points(rng4, dim, N_eval4)
	pts4_targ = Inverse(trimap3_comp, zeros(0,N_eval4), pts4_ref)
	logpdf_pts4 = zeros(N_eval4)
	logpdf!(logpdf_pts4, pullback_trimap3, pts4_targ)
	pde_eval_dict4 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval4
		pde_eval = observe(obs_interfaces[fidelity4],pts4_targ[:,j])
		pde_eval_dict4[pts4_targ[:,j]] = (pde_eval,logpdf_pts4[j])
	end
	push!(biasing_dists[fidelity4], pullback_trimap3)
	push!(eval_dicts[fidelity4], pde_eval_dict4)
end

# ╔═╡ 632ce14b-f8e3-430a-9981-72d461968eab
begin
	temper_beta4, pts4_final, wts4_final, rESS4 = find_beta(dim, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4], temper_beta3, temper_candidates, rESS_discount*rESS3, temper_thresholds[fidelity4+1])
	@info "Level 4: fidelity $fidelity4, total evaluations $(length(wts4_final)), inv. temp $temper_beta4, rESS $rESS4"
end

# ╔═╡ 4e7b22b8-6546-4588-9c17-855a4df40e1f
create_quad_plot2d(pts4_final, wts4_final, 4)

# ╔═╡ aa93088d-0247-4526-badf-d41c07fff63f
begin
	total_order_4 = 3
	L2_4 = 1e-3
	maxiters_4 = 1000
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	
	if fidelity4 == fidelity3
		trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
	else
		trimap4,_ = Utils.TrainTransport_UniformPullbackRef(total_order_4, pts4_final, wts4_final, trimap3_comp, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
	end
end

# ╔═╡ db3adbb8-a22e-41d0-a58b-217a89a24dec
begin
	trimap4_comp = nothing
	if fidelity4 == fidelity3
		trimap4_comp = trimap4
	else
		trimap4_comp = ComposedMap([trimap4, trimap3_comp])
	end
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Now we create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ b8e3206b-03e5-48aa-9584-68a3a3086103
create_comparison_plot(pullback_trimap4, temper_beta4, fidelity4, 4)

# ╔═╡ 08569c17-79b9-4b88-b4ee-9c17c1442318
# begin
# 	kl_4_to_4 = Utils.calculate_reverse_KL(pullback_trimap4, reference_quad_points[fidelity4], reference_quad_weights[fidelity4], reference_quad_evals[fidelity4], temper_beta4, obs_noise_var, target_zero_tol=Inf)
# 	kl_4_to_end = Utils.calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_4) = %$kl_4_to_4,\quad\quad D_{KL}(\overline{S}_4^\sharp\|\pi_M) = %$kl_4_to_end$"
# end

# ╔═╡ e13c2ca6-38ce-4d84-ae39-3b88f6cf6db2
# begin
# 	S_4_pr, S_M_4, S_4_tri4, S_M_tri4, loss_str4 = print_distances(trimap4_comp, temper_beta4, fidelity4, 4, maxiter=10000)
# 	loss_str4
# end

# ╔═╡ e0edff95-95c3-4a05-a3da-d2c4a5cc1c35
pullback_samples(trimap4_comp, fidelity4, 4)

# ╔═╡ 5b18341c-5d53-458d-a126-34e317d12ea7
begin
	fidelity5 = 3
	while length(biasing_dists[fidelity5]) > 0 && biasing_dists[fidelity5][end] === pullback_trimap4
		pop!(biasing_dists[fidelity5])
		pop!(eval_dicts[fidelity5])
	end
	N_eval5 = 25
	rng5 = copy(rng4)
	pts5_ref = Utils.qmc_points(rng5, dim, N_eval5)
	pts5_targ = Inverse(trimap4_comp, zeros(0,N_eval5), pts5_ref)
	logpdf_pts5 = zeros(N_eval5)
	logpdf!(logpdf_pts5, pullback_trimap4, pts5_targ)
	pde_eval_dict5 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval5
		pde_eval = observe(obs_interfaces[fidelity5],pts5_targ[:,j])
		pde_eval_dict5[pts5_targ[:,j]] = (pde_eval,logpdf_pts5[j])
	end
	push!(biasing_dists[fidelity5], pullback_trimap4)
	push!(eval_dicts[fidelity5], pde_eval_dict5)
end

# ╔═╡ 3e722869-824d-47c5-859b-191c07c96e56
begin
	temper_beta5, pts5_final, wts5_final, rESS5 = find_beta(dim, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5], temper_beta4, temper_candidates, rESS_discount*rESS4, temper_thresholds[fidelity5+1])
	@info "Level 5: Fidelity $fidelity5, total evaluations $(length(wts5_final)), inv. temp $temper_beta5, rESS $rESS5"
end

# ╔═╡ 424f3e62-19a9-4b1a-a87b-ba2443542a74
create_quad_plot2d(pts5_final, wts5_final, 5)

# ╔═╡ ffd91623-553f-41ed-9be5-59d437d0c021
begin
	total_order_5 = 6
	L2_5 = 1e-3
	maxiters_5 = 1_000
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if fidelity5 == fidelity4
		trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_final, wts5_final, trimap4_comp, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ 60505e88-140d-415f-a32e-597c5c18d08c
begin
	trimap5_comp = nothing
	if fidelity5 == fidelity4
		trimap5_comp = trimap5
	else
		trimap5_comp = ComposedMap([trimap5, trimap4_comp])
	end
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Now we create $\overline{S}_5$"
end

# ╔═╡ 1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
create_comparison_plot(pullback_trimap5, temper_beta5, fidelity5, 5)

# ╔═╡ 263c3878-be6f-4efc-83eb-2c80f784bd83
pullback_samples(trimap5_comp, fidelity5, 5)

# ╔═╡ 2627bfc7-8674-4069-bc4b-ed4cd6c6473d
# begin
# 	kl_5_to_5 = Utils.calculate_reverse_KL(pullback_trimap5, reference_quad_points[fidelity3], reference_quad_weights[fidelity3], reference_quad_evals[fidelity3], temper_beta5, obs_noise_var, target_zero_tol=Inf)
# 	kl_5_to_end = Utils.calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_5) = %$kl_5_to_5,\quad\quad D_{KL}(\overline{S}_5^\sharp\|\pi_M) = %$kl_5_to_end$"
# end

# ╔═╡ f864ff0e-8b72-4cdd-9a22-f4e45220b3d3
# begin
# 	S_5_pr, S_M_5, S_5_tri5, S_M_tri5, loss_str5 = print_distances(trimap5_comp, temper_beta5, fidelity5, 5, maxiter=10_000)
# 	loss_str5
# end

# ╔═╡ 825308f4-9e57-4846-a487-c1214a9b370b
begin
	fidelity6 = 3
	while length(biasing_dists[fidelity6]) > 0 && biasing_dists[fidelity6][end] === pullback_trimap5
		pop!(biasing_dists[fidelity6])
		pop!(eval_dicts[fidelity6])
	end
	N_eval6 = 25
	rng6 = copy(rng5)
	pts6_ref = Utils.qmc_points(rng6, dim, N_eval6)
	pts6_targ = Inverse(trimap5_comp, zeros(0,N_eval6), pts6_ref)
	logpdf_pts6 = zeros(N_eval6)
	logpdf!(logpdf_pts6, pullback_trimap5, pts6_targ)
	pde_eval_dict6 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval6
		pde_eval = observe(obs_interfaces[fidelity6],pts6_targ[:,j])
		pde_eval_dict6[pts6_targ[:,j]] = (pde_eval,logpdf_pts6[j])
	end
	push!(biasing_dists[fidelity6], pullback_trimap5)
	push!(eval_dicts[fidelity6], pde_eval_dict6)
end

# ╔═╡ 1feb784c-aa14-4f63-bd9f-7cb03fe8957e
begin
	temper_beta6, pts6_final, wts6_final, rESS6 = find_beta(dim, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6], temper_beta5, temper_candidates, rESS_discount*rESS5, temper_thresholds[fidelity6+1])
	@info "Level 6: Fidelity $fidelity6, total evaluations $(length(wts6_final)), inv. temp $temper_beta6, rESS $rESS6"
end

# ╔═╡ c30d43de-f1e6-42b3-97d6-608b019002f0
create_quad_plot2d(pts6_final, wts6_final, 6)

# ╔═╡ d20fe413-4225-4fe0-8670-f5dfedc4fefc
begin
	total_order_6 = 7
	L2_6 = 1e-3
	maxiters_6 = 1_000
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	if fidelity6 == fidelity5
		trimap6,_ = Utils.TrainTransport_UniformRef(total_order_6, pts6_final, wts6_final, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
	else
		trimap6,_ = Utils.TrainTransport_UniformPullbackRef(total_order_6, pts6_final, wts6_final, trimap5_comp, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
	end
end

# ╔═╡ 504cc904-f58c-4821-ab30-bea802a4cbc9
begin
	trimap6_comp = nothing
	if fidelity6 == fidelity5
		trimap6_comp = trimap6
	else
		trimap6_comp = ComposedMap([trimap6, trimap5_comp])
	end
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Now we create $\overline{S}_6$"
end

# ╔═╡ 25a6a806-e46a-4c3d-8a1b-07c8554d0796
create_comparison_plot(pullback_trimap6, temper_beta6, fidelity6, 6)

# ╔═╡ 7ea7e383-b23a-44f1-a657-daa4114ff3dc
pullback_samples(trimap6_comp, fidelity6, 6)

# ╔═╡ d842acff-06b4-4011-8c75-fbfd0aeebe6b
# begin
# 	kl_6_to_6 = Utils.calculate_reverse_KL(pullback_trimap6, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta6, obs_noise_var, target_zero_tol=Inf)
# 	kl_6_to_end = Utils.calculate_reverse_KL(pullback_trimap6, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
# 	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_6) = %$kl_6_to_6,\quad\quad D_{KL}(\overline{S}_6^\sharp\|\pi_M) = %$kl_6_to_end$"
# end

# ╔═╡ 4f83bd1e-4af2-45e5-b532-14470f31744d
# @info "" S_M_tri0/S_6_pr S_M_tri1/S_6_pr S_M_tri2/S_6_pr S_M_tri3/S_6_pr S_M_tri4/S_6_pr S_M_tri5/S_6_pr S_M_tri6/S_6_pr

# ╔═╡ 582e5fca-9a4d-4d28-8d3f-69ed45570de2
# approx_sample = Inverse(trimap5_comp, zeros(0,5000), rand(rng, 2, 5000)); approx_mean = mean(approx_sample, dims=2)

# ╔═╡ 0ef7f805-9146-4ead-91a5-ff60849044df
# ╠═╡ disabled = true
#=╠═╡
# begin
# 	my_theme = theme_minimal()
# 	update_theme!(my_theme, axis=(;limits=(0.,1.,0.,1.), aspect=1.), size=(500,500), fontsize=16)
# end
  ╠═╡ =#

# ╔═╡ 14c18e8c-859e-4247-bdcb-9db24b38b031
# begin
# 	all_trimaps = [trimap0, trimap1_comp, trimap2_comp, trimap3_comp, trimap4_comp]#, trimap5_comp]
# 	generated_samps_figs = []
# 	N_samps_pullback = 5_000
# 	for j in eachindex(all_trimaps)
# 		approx_sample_j = Inverse(all_trimaps[j], zeros(0,N_samps_pullback), rand(rng, dim, N_samps_pullback))
# 		fig_generated_samps_fcn = ()->scatter(approx_sample_j, color=(:black,0.1), markersize=12, axis=(;aspect=1., title=L"Samples of $S_%$(j-1)^\sharp\eta_%$(j-1)$", limits=(0.,1.,0.,1.)))
# 		fig_generated_samps = with_theme(fig_generated_samps_fcn, my_theme)
# 		saveFigure("pullback_samples$(j-1)", fig_generated_samps)
# 		push!(generated_samps_figs, fig_generated_samps)
# 	end
# end

# ╔═╡ b5388f20-7554-48c8-a814-a7741515cbcc
begin
	quad_true_pts = reference_quad_points[end]
	quad_true_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var)) .* reference_quad_weights[end]
	quad_true_wts ./= sum(quad_true_wts)
	mean_true, cov_true = Utils.weighted_moments(quad_true_pts, quad_true_wts)
end

# ╔═╡ 987d0761-7b8b-4adc-966d-f63de15bc86d
# function get_moments_error(pts, wts, mean_true, cov_true; tol=1e-6)
#     dim = size(pts,1)
#     mu, sigma = Utils.weighted_moments(pts, wts)
#     prior_mean, prior_cov = fill(0.5,dim), I(dim)/12
#     prior_mean_dist = norm(prior_mean - mean_true)
#     prior_cov_dist = Utils.forstner_dist(prior_cov, cov_true)
#     mu_err = norm(mu - mean_true)
#     mu_err /= prior_mean_dist > tol ? prior_mean_dist : 1.
#     sigma_err = Utils.forstner_dist(sigma, cov_true)
#     sigma_err /= prior_cov_dist > tol ? prior_cov_dist : 1.
#     mu, sigma, mu_err, sigma_err
# end

# ╔═╡ 6734df86-81dd-4f6b-a7e9-66bea637876a
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	num_param_0, num_param_1, num_param_2, num_param_3, num_param_4, num_param_5, num_param_6 = map(numCoeffs, [trimap0, trimap1, trimap2, trimap3, trimap4, trimap5, trimap6])
	function hyperparam_vector(j, prefixes=["fidelity", "temper_beta", "N_eval", "num_param_", "maxiters_"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ 22290f32-f679-4dce-ae73-0cf79e2c3f5a
# begin
# 	rel_err=(x,y)->sqrt(sum(abs2, x-y)/sum(abs2, y))
# 	adapt_quad_mean = pts5_final*wts5_final
# 	adapt_mc_mean = approx_mean[:]
# 	ref_var = ((pts_quad_mean .- ref_mean).^2)*wts_quad_mean
# 	adapt_quad_var = ((pts5_final .- adapt_quad_mean).^2)*wts5_final
# 	adapt_mc_var = mean((approx_sample .- adapt_mc_mean).^2, dims=2)[:]
# 	@info "" rel_err(adapt_quad_mean, ref_mean) rel_err(adapt_mc_mean, ref_mean)
# 	@info "" ref_var adapt_quad_var adapt_mc_var rel_err(adapt_quad_var, ref_var) rel_err(adapt_mc_var, ref_var)
# end

# ╔═╡ fa9e3b79-b581-4872-9b12-ca9df8ea5677
begin
	pts_final, wts_final = [[@eval(@iteration_value($j,$pre,"_final")) for j in 0:6] for pre in ("pts","wts")]
	moments_errors = [Utils.get_moments_error(quad..., mean_true, cov_true) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ 09826f86-7043-4ad0-8b88-0b83fb33d98b
with_theme(my_theme, Axis=(;limits=(0.,1.,0.,1.), aspect=1.), fontsize=20) do
	j, num_levels, logratio_cmap = 6, 10, :balance
	px_size = 400
	fig = Figure(size=(2.63*px_size, 2.3*px_size))
	gl_dens = fig[1,1] = GridLayout()
	gl_other = fig[2,1] = GridLayout()
	
	# DENSITY PLOTS
	fidelity_j, temper_beta_j, pullback_trimap_j = hyperparam_vector(j, ["fidelity", "temper_beta", "pullback_trimap"])
	pts_plot, wts_plot = pts_final[end], wts_final[end]
	norm_const_j = Utils.create_norm_const_true(reference_quad_weights[fidelity_j], reference_quad_evals[fidelity_j], temper_beta_j, obs_noise_var)
	pullback_logpdf = zeros(size(fine_grid_mesh_mat, 2))
	logpdf!(pullback_logpdf, pullback_trimap_j, fine_grid_mesh_mat)
	logpdf_pullback = reshape(pullback_logpdf, length(fine_grid), :)
	logpdf_true = -temper_beta_j * fine_grid_obs[fidelity_j] / (2obs_noise_var) .- log(norm_const_j)
	pdf_true = exp.(logpdf_true)
	pdf_pullback = exp.(logpdf_pullback)
	logratio = pdf_true .* exp.(logpdf_true - logpdf_pullback)
	logratio_max = quantile(vec(logratio), 0.942)
	logratio[logratio .> logratio_max] .= logratio_max
	colorrange_pdf = [m((m(pdf_true), m(pdf_pullback))) for m in (minimum, maximum)]
	levels_pdf = range(colorrange_pdf[1], colorrange_pdf[2], length=num_levels)
	levels_logratio = range(-logratio_max, logratio_max, length=20)
	ax_true = Axis(gl_dens[1,1], title=L"\pi_{%$j}")
	ax_pullback = Axis(gl_dens[1,2], title=L"\tilde{\pi}_{%$j}")
	ax_logratio = Axis(gl_dens[1,3], title=L"\pi_{%$j}\,\log\,\frac{\pi_{%$j}}{\tilde{\pi}_{%$j}}")
	contourf!(ax_true, fine_grid, fine_grid, pdf_true, levels=levels_pdf)
	contourf!(ax_pullback, fine_grid, fine_grid, pdf_pullback, levels=levels_pdf)
	contourf!(ax_logratio, fine_grid, fine_grid, logratio, colormap = logratio_cmap, levels=levels_logratio, extendhigh=:black)
	map(hideydecorations!, (ax_true, ax_pullback, ax_logratio))
	map(hidexdecorations!, (ax_true, ax_pullback, ax_logratio))
	Colorbar(gl_dens[2,1:2], colorrange=colorrange_pdf, vertical=false, flipaxis=false)
	Colorbar(gl_dens[2,3], colorrange=extrema(levels_logratio), colormap = logratio_cmap, vertical=false, flipaxis=false)
	colgap!(gl_dens,10)

	# SCATTER PLOTS
	gl_quad = gl_other[1,1] = GridLayout()
	ax_quad_j = Axis(gl_quad[1,1], title=L"(\theta_{%$j},N_{%$j}w_{%$j})\sim \pi_{%$j}", xlabel=L"x", ylabel=L"y")
	quad_sc = scatter!(pts_plot, markersize = 30*sqrt.(wts_plot/maximum(wts_plot)), color=wts_plot*length(wts_plot))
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
	saveFigure("pullback_composite", fig)
	fig
end

# ╔═╡ 55ba1513-3a0d-4b93-9de0-b2137077083c
function relative_MMDs(length_scale, all_pullbacks_quad_pts, pullback_quad_wts, pts_true, wts_true, pts_prior, wts_prior;
    sqe_kernel=Utils.SquaredExponentialKernel(;length_scale), mat_kernel=Utils.MaternKernel(;length_scale), )

    sqe_mmd, mat_mmd = [(pts,wts)->Utils.mmd(k, pts, wts, pts_true, wts_true) for k in [sqe_kernel, mat_kernel]]
    sqe_prior, mat_prior = [k_mmd(pts_prior, wts_prior) for k_mmd in [sqe_mmd, mat_mmd]]
    @progress sqe_mmds = [sqe_mmd(all_pullbacks_quad_pts[j-1], pullback_quad_wts) for j in 1:length(all_pullbacks_quad_pts)]
    @progress mat_mmds = [mat_mmd(all_pullbacks_quad_pts[j-1], pullback_quad_wts) for j in 1:length(all_pullbacks_quad_pts)]
    sqe_rel_mmds = sqe_mmds/sqe_prior
    mat_rel_mmds = mat_mmds/mat_prior
    sqe_mmd, mat_mmd, sqe_prior, mat_prior, sqe_rel_mmds, mat_rel_mmds
end

# ╔═╡ 6b691de3-7139-4151-a394-91a8a29acb87
begin
	length_scale = 5e-2
	rel_sqe_mmd, rel_mat_mmd = relative_MMDs(length_scale, pullback_quads, reference_quad_weights[end], quad_true_pts, quad_true_wts, reference_quad_points[end], reference_quad_weights[end])[5:6]
end

# ╔═╡ 57d06e1a-1271-4ae1-adff-9c0ddb0c47d2
# function make_table_figure(save_fig_handle, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd; cols = Makie.wong_colors(), halign=:left, valign=:top, legend_nbanks=2)
# 	N_METRICS = 4

#     N_steps = length(IS_mean_errs)
#     @assert N_steps == length(IS_cov_errs) "Expected same number of steps for all metrics"
#     @assert N_steps == length(rel_mat_mmd) "Expected same number of steps for all metrics"
#     @assert N_steps == length(rel_sqe_mmd) "Expected same number of steps for all metrics"

#     error_table = (;
# 		N_metrics=N_METRICS,
# 		metric_names = ["RMSE", "Forstner", "Squared Exponential MMD", "Matern-1.5 MMD"],
# 		metric_labels = [L"\mathbb{E}[X]", L"\mathbb{C}\mathrm{ov}[X]", L"\mathrm{MMD}_{M_{1.5}}", L"\mathrm{MMD}_G"],
# 		value=reduce(hcat, [IS_mean_errs,IS_cov_errs,rel_mat_mmd,rel_sqe_mmd]),
# 		group=reduce(hcat, fill(j,N_steps) for j in 1:N_METRICS),
# 		category=reduce(hcat, 0:N_steps-1 for _ in 1:N_METRICS)
# 	)

# 	fig = Figure(size=(800,600))
# 	ax = Axis(fig[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\frac{d(\hat{\pi}_j,\pi_M)}{d(\pi_\theta,\pi_M)}$")

# 	barplot!(error_table.category[:], error_table.value[:], dodge=error_table.group[:], color=cols[error_table.group[:]])
# 	elements = [PolyElement(polycolor = cols[i]) for i in 1:N_METRICS]
# 	legend = Legend(fig[1,1], elements, error_table.metric_labels, L"Error metric$ $",
#         tellheight = false, tellwidth = false,
#         margin = (10, 10, 10, 10),
#         orientation = :vertical; halign, valign)
    
# 	legend.nbanks = legend_nbanks
# 	save_fig_handle("error_metrics", fig)
# 	error_table, fig
# end

# ╔═╡ 56f2b973-c4c3-476f-9417-2ca2dea225cc
# begin
# 	error_table, fig_errors = Utils.make_table_figure(saveFigure, 0*IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
# 	fig_errors
# end

# ╔═╡ 3d5bca96-7276-4956-94f6-db6eb8e16361
function make_table_figure(save_fig_handle, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd; cols = Makie.wong_colors(), halign=:left, valign=:top, legend_nbanks=2, exclude=nothing, legend_orientation=:vertical)
	METRICS = [:mean, :cov, :sq_mmd, :mat_mmd]
    N_METRICS = length(METRICS)
    N_steps = length(IS_mean_errs)
    @assert N_steps == length(IS_cov_errs) "Expected same number of steps for all metrics"
    @assert N_steps == length(rel_mat_mmd) "Expected same number of steps for all metrics"
    @assert N_steps == length(rel_sqe_mmd) "Expected same number of steps for all metrics"

    keep_idxs = (1:N_METRICS)[METRICS .!= exclude]
    column_names = ["RMSE", "Forstner", "Squared Exponential MMD", "Matern-1.5 MMD"][keep_idxs]
    metric_labels = [L"\mathbb{E}[X]", L"\mathbb{C}\mathrm{ov}[X]", L"\mathrm{MMD}_{M_{1.5}}", L"\mathrm{MMD}_G"][keep_idxs]
    values = reduce(hcat, [IS_mean_errs,IS_cov_errs,rel_mat_mmd,rel_sqe_mmd][keep_idxs])
    group = reduce(hcat, fill(j,N_steps) for j in keep_idxs)
    category = reduce(hcat, 0:N_steps-1 for _ in keep_idxs)

    error_table = (;
		column_names,
		metric_labels,
		values,
		group,
		category
	)

	fig = Figure(size=(800,600))
	ax = Axis(fig[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\tilde{d}(\hat{\pi}_j,\pi_M)$")

	barplot!(error_table.category[:], error_table.values[:], dodge=error_table.group[:], color=cols[error_table.group[:]])
	elements = [PolyElement(polycolor = cols[i]) for i in keep_idxs]
	legend = Legend(fig[1,1], elements, error_table.metric_labels, L"Error metric$ $",
        tellheight = false, tellwidth = false,
        margin = (10, 10, 10, 10),
        orientation = legend_orientation; halign, valign)
    
	legend.nbanks = legend_nbanks
	save_fig_handle("error_metrics", fig)
	error_table, fig
end

# ╔═╡ 3cda6a39-3e27-486a-9ca1-d1630b72495e
begin
	error_table, fig_errors = make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right, exclude=:mean, legend_orientation=:horizontal, legend_nbanks=1)
	fig_errors
end

# ╔═╡ 7609a0e5-14a2-4310-a40f-fd77377a064f
Utils.print_latex_table(error_table); Utils.print_markdown_table(error_table)

# ╔═╡ da727f1b-f620-4be0-9982-06c49ad9dfca
begin
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", raw"$n_j$", raw"$p_j$", raw"$\mathrm{rESS}$"],
		values=reduce(vcat, hyperparam_vector(k, ["fidelity", "temper_beta", "N_eval", "num_param_", "rESS"])' for k in 0:length(pts_final)-1)
	)
	Utils.print_latex_table(hyperparam_table)
	Utils.print_markdown_table(hyperparam_table)
end

# ╔═╡ 402fd019-fbac-4b84-bd67-0775c7044621
begin
	full_table = (;
		column_names = [hyperparam_table.column_names..., error_table.column_names...],
		values = hcat(hyperparam_table.values, error_table.values)
	)
	Utils.print_latex_table(full_table)
	Utils.print_markdown_table(full_table)
end

# ╔═╡ cc154981-dae7-4f58-afef-d36dfba56a3e
begin
	num_evals = map(x->sum(length,x), eval_dicts)
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ a22eb4f1-db48-4f55-bda2-78afbff8c5a5
# begin
# 	using Printf
# 	_r = x->@sprintf("%.2E",x)
# 	exp10_str = x->Markdown.parse("``10^{$(round(log10(x),sigdigits=2))}``")
# end;

# ╔═╡ 8d65e5c4-3fdd-478e-a459-8929e19a3a82
# md"""
# | ``j`` |   ``L_j``    |  ``\beta_j``  |  PDE Evals  |    TM Order    |  ``\lambda_j``  |  Opt steps  |
# |-------|--------------| ------------- | ----------- | -------------- | --------------- | ----------- |
# |   0   |  $fidelity0  | $temper_beta0 |  $N_eval0   | $total_order_0 |      $(exp10_str(L2_0))      | $maxiters_0 |
# |   1   |  $fidelity1  | $temper_beta1 |  $N_eval1   | $total_order_1 |      $(exp10_str(L2_1))      | $maxiters_1 |
# |   2   |  $fidelity2  | $temper_beta2 |  $N_eval2   | $total_order_2 |      $(exp10_str(L2_2))      | $maxiters_2 |
# |   3   |  $fidelity3  | $temper_beta3 |  $N_eval3   | $total_order_3 |      $(exp10_str(L2_3))      | $maxiters_3 |
# |   4   |  $fidelity4  | $temper_beta4 |  $N_eval4   | $total_order_4 |      $(exp10_str(L2_4))      | $maxiters_4 |
# |   5   |  $fidelity5  | $temper_beta5 |  $N_eval5   | $total_order_5 |      $(exp10_str(L2_5))      | $maxiters_5 |
# |   6   |  $fidelity6  | $temper_beta6 |  $N_eval6   | $total_order_6 |      $(exp10_str(L2_6))      | $maxiters_6 |
# """

# ╔═╡ afd10de1-cdca-480b-95ab-73eebf53d1df
# md"""
# | ``j`` | ``S_\varepsilon(\pi_j, \pi_\theta)``  |  ``S_\varepsilon(\pi_M, \pi_j)``  |  ``S_\varepsilon(\pi_j, S_j^\sharp\eta_j)``  |  ``S_\varepsilon(\pi_M, S_j^\sharp\eta_j)``  |  ``E_j(S_j^\sharp\eta_j)``  |  ``E_M(S_j^\sharp\eta_j)``  |
# | ----- | ------- | ------ | --------- | --------- | ------------------ | ------------------ |
# |  0    | $(_r(S_0_pr)) | $(_r(S_M_0)) | $(_r(S_0_tri0)) | $(_r(S_M_tri0)) | $(_r(S_0_tri0/S_0_pr)) | $(_r(S_M_tri0/S_4_pr)) |
# |  1    | $(_r(S_1_pr)) | $(_r(S_M_1)) | $(_r(S_1_tri1)) | $(_r(S_M_tri1)) | $(_r(S_1_tri1/S_1_pr)) | $(_r(S_M_tri1/S_4_pr)) |
# |  2    | $(_r(S_2_pr)) | $(_r(S_M_2)) | $(_r(S_2_tri2)) | $(_r(S_M_tri2)) | $(_r(S_2_tri2/S_2_pr)) | $(_r(S_M_tri2/S_4_pr)) |
# |  3    | $(_r(S_3_pr)) | $(_r(S_M_3)) | $(_r(S_3_tri3)) | $(_r(S_M_tri3)) | $(_r(S_3_tri3/S_3_pr)) | $(_r(S_M_tri3/S_4_pr)) |
# |  4    | $(_r(S_4_pr)) | $(_r(S_M_4)) | $(_r(S_4_tri4)) | $(_r(S_M_tri4)) | $(_r(S_4_tri4/S_4_pr)) | $(_r(S_M_tri4/S_4_pr)) |
# |  5    | $(_r(S_5_pr)) | $(_r(S_M_5)) | $(_r(S_5_tri5)) | $(_r(S_M_tri5)) | $(_r(S_5_tri5/S_5_pr)) | $(_r(S_M_tri5/S_5_pr)) |
# |  6    | $(_r(S_6_pr)) | $(_r(S_M_6)) | $(_r(S_6_tri6)) | $(_r(S_M_tri6)) | $(_r(S_6_tri6/S_6_pr)) | $(_r(S_M_tri6/S_6_pr)) |
# """

# ╔═╡ Cell order:
# ╟─22fb1cb2-332b-11ef-017d-e75635663ecc
# ╟─36e48dcb-4e03-4653-b339-5329f5d60cec
# ╠═c0c4dd23-9938-48e8-9a93-4151576b9e53
# ╠═f9f99715-eb62-4303-ac4c-8c76b2b70461
# ╟─6031cacc-768a-47ae-af70-91a1785cf7b6
# ╠═99613610-fe5f-4da9-a8c4-5023ab3d7f41
# ╟─96bf75e7-c382-4300-9cb3-1dd755f58df6
# ╠═d42b8f6a-323e-4b69-a1c3-d0ec0455f3ad
# ╟─83c58e85-e1a6-43ac-9d32-d0eeb389f27e
# ╟─76cae162-ab31-422e-a5d8-fa250f5b86c7
# ╠═63668ca0-98b1-4206-b9c6-44e16cdf85ec
# ╠═73edbc2e-c75a-4b4e-aacc-6e73d5982387
# ╟─b7599481-2041-46a1-8622-8dd775adbca9
# ╠═fc443363-c799-4e1b-9820-14daa68b7274
# ╠═698c4aee-bafb-461b-825f-7d7a756fa0e8
# ╟─eee86cb6-a57a-4ba2-bd62-2176dbadf19f
# ╟─798a18fc-3a75-47e2-9290-673887b5e7f4
# ╟─839cefae-8c1c-4e14-8574-5a36a8d9a56d
# ╟─8751282e-e1f7-466f-bc49-5d00484cd770
# ╠═dd8e2de8-838e-494a-9bb9-712cfcc5b238
# ╠═330c3985-5c17-4ed6-bfce-8a626a97adb4
# ╠═fe8356ae-7bc2-424d-9013-6cbc687f2065
# ╠═5060bbe4-ab64-42e4-b10d-caae8c7a0eb1
# ╠═e5f3cd93-5372-4603-8f30-d177aca1a5b0
# ╠═9fbadf9b-934f-4752-acbc-6f26884fd1fe
# ╠═3b15c20e-7196-48bd-a312-e0061d25b7dc
# ╟─3d538505-063d-4af6-827c-a4e3d94c5838
# ╟─5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
# ╠═5b437ad9-d58b-4252-a1cb-9211ae0e49db
# ╠═dd736bb3-78c2-48bf-a3e5-a7c0b69f3cb1
# ╠═bf3ca160-5de3-4de7-aa83-73ecf68a4d60
# ╠═d6810a22-d2ed-46fa-8434-b460592f6dd6
# ╟─a1201aac-48fe-4195-ba14-6a7b9fa453cf
# ╟─452ed946-746d-484d-b732-5738378d91ab
# ╠═62637eb1-41d3-4daa-8a6c-078301a0ee78
# ╠═cdaac40f-8f56-4e98-a4ff-17c415a51e57
# ╟─3bc30339-01a0-4752-9f37-d4626fea575d
# ╟─45225b92-8718-4e51-926e-62ab0c453a93
# ╟─70317ab7-51b9-47ec-8f0b-7c786a3b6d9d
# ╟─04d34442-ceab-47d0-9db5-729268d6514f
# ╟─6bd6dc18-eb27-42bc-bfd2-9b94c2710267
# ╠═cef32097-7b5b-4b21-aa7d-d175f1143b96
# ╠═fc9ea862-08b0-47aa-9e08-16dece44dcf2
# ╟─efab3887-e629-4b9b-9508-7a4162663267
# ╠═f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
# ╠═4e525af4-dd6d-4425-94ca-9c675bee9620
# ╠═54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
# ╟─5e153e56-72f1-4e66-ae04-3d7373ee19fd
# ╟─139c95f5-80e7-411e-bae0-90004cce72b2
# ╠═6432adb5-306a-40bc-a3b3-0ad69634fc27
# ╠═7bbb21af-80e5-4e35-a466-66fb58efc30a
# ╠═626da30f-8413-49eb-8c8e-5c958a829530
# ╟─eb27cdb1-a832-4d19-9c88-5567763f0f4f
# ╟─636d8358-60a0-4e8b-88a9-049597c218c7
# ╠═502e320c-ebfe-476f-94a7-6997e938eb45
# ╠═62496bbe-095e-4acf-8023-4a96633e7ac2
# ╠═5e236f5b-54ab-4e42-837b-61464579a52d
# ╟─ad901b42-bee4-4d79-a101-13c34ce220e9
# ╟─796f33d1-edce-48a4-b0f6-107c0a395b84
# ╟─761fbafb-f30b-40de-b2fc-da31c40d2dbe
# ╠═ff0c99a9-d61c-4dcc-8eaa-1ca4c74d2c41
# ╟─03589c91-54c2-4cee-84bb-aca82708aad1
# ╟─e98ecbb8-ad87-474c-b496-b81b6f85122a
# ╟─835eb14f-a094-4e71-a3e0-65085a254d89
# ╠═a011be1b-bd07-4a65-9424-0e9a35b54cd9
# ╠═632ce14b-f8e3-430a-9981-72d461968eab
# ╟─4e7b22b8-6546-4588-9c17-855a4df40e1f
# ╠═aa93088d-0247-4526-badf-d41c07fff63f
# ╠═db3adbb8-a22e-41d0-a58b-217a89a24dec
# ╠═b8e3206b-03e5-48aa-9584-68a3a3086103
# ╟─08569c17-79b9-4b88-b4ee-9c17c1442318
# ╟─e13c2ca6-38ce-4d84-ae39-3b88f6cf6db2
# ╟─e0edff95-95c3-4a05-a3da-d2c4a5cc1c35
# ╠═5b18341c-5d53-458d-a126-34e317d12ea7
# ╠═3e722869-824d-47c5-859b-191c07c96e56
# ╠═424f3e62-19a9-4b1a-a87b-ba2443542a74
# ╠═ffd91623-553f-41ed-9be5-59d437d0c021
# ╠═60505e88-140d-415f-a32e-597c5c18d08c
# ╠═1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
# ╠═263c3878-be6f-4efc-83eb-2c80f784bd83
# ╟─2627bfc7-8674-4069-bc4b-ed4cd6c6473d
# ╟─f864ff0e-8b72-4cdd-9a22-f4e45220b3d3
# ╠═825308f4-9e57-4846-a487-c1214a9b370b
# ╠═1feb784c-aa14-4f63-bd9f-7cb03fe8957e
# ╠═c30d43de-f1e6-42b3-97d6-608b019002f0
# ╠═d20fe413-4225-4fe0-8670-f5dfedc4fefc
# ╠═504cc904-f58c-4821-ab30-bea802a4cbc9
# ╠═25a6a806-e46a-4c3d-8a1b-07c8554d0796
# ╠═7ea7e383-b23a-44f1-a657-daa4114ff3dc
# ╟─d842acff-06b4-4011-8c75-fbfd0aeebe6b
# ╟─4f83bd1e-4af2-45e5-b532-14470f31744d
# ╟─582e5fca-9a4d-4d28-8d3f-69ed45570de2
# ╟─0ef7f805-9146-4ead-91a5-ff60849044df
# ╟─14c18e8c-859e-4247-bdcb-9db24b38b031
# ╠═b5388f20-7554-48c8-a814-a7741515cbcc
# ╟─987d0761-7b8b-4adc-966d-f63de15bc86d
# ╠═6734df86-81dd-4f6b-a7e9-66bea637876a
# ╟─22290f32-f679-4dce-ae73-0cf79e2c3f5a
# ╠═09826f86-7043-4ad0-8b88-0b83fb33d98b
# ╠═fa9e3b79-b581-4872-9b12-ca9df8ea5677
# ╟─55ba1513-3a0d-4b93-9de0-b2137077083c
# ╠═6b691de3-7139-4151-a394-91a8a29acb87
# ╟─57d06e1a-1271-4ae1-adff-9c0ddb0c47d2
# ╟─56f2b973-c4c3-476f-9417-2ca2dea225cc
# ╟─3d5bca96-7276-4956-94f6-db6eb8e16361
# ╟─3cda6a39-3e27-486a-9ca1-d1630b72495e
# ╟─7609a0e5-14a2-4310-a40f-fd77377a064f
# ╟─da727f1b-f620-4be0-9982-06c49ad9dfca
# ╠═402fd019-fbac-4b84-bd67-0775c7044621
# ╟─cc154981-dae7-4f58-afef-d36dfba56a3e
# ╟─a22eb4f1-db48-4f55-bda2-78afbff8c5a5
# ╟─8d65e5c4-3fdd-478e-a459-8929e19a3a82
# ╟─afd10de1-cdca-480b-95ab-73eebf53d1df
