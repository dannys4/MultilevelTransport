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
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2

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
with_theme(my_theme, Axis=(;aspect=1.,limits=(0.,1.,0.,1.), xticks=0:0.2:0.8, yticks=0:0.2:1, xlabel=L"\theta_1", ylabel=L"\theta_2")) do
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

# ╔═╡ ff0c99a9-d61c-4dcc-8eaa-1ca4c74d2c41
pullback_samples(trimap3_comp, fidelity3, 3)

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

# ╔═╡ b5388f20-7554-48c8-a814-a7741515cbcc
begin
	quad_true_pts = reference_quad_points[end]
	quad_true_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var)) .* reference_quad_weights[end]
	quad_true_wts ./= sum(quad_true_wts)
	mean_true, cov_true = Utils.weighted_moments(quad_true_pts, quad_true_wts)
end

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
	ax_quad_j = Axis(gl_quad[1,1], title=L"(\theta,N_{%$j}w_{%$j})\sim \pi_{%$j}", xlabel=L"\theta_1", ylabel=L"\theta_2")
	quad_sc = scatter!(pts_plot, markersize = 30*sqrt.(wts_plot/maximum(wts_plot)), color=wts_plot*length(wts_plot))
	cb_quad = Colorbar(gl_quad[1,2], quad_sc)
	gl_quad_left_pad = px_size*(1/8)
	ax_quad_j.alignmode = Mixed(left=gl_quad_left_pad)
	colsize!(gl_quad, 1, gl_quad_left_pad + px_size)
	colsize!(gl_quad, 2, px_size/20)
	colgap!(gl_quad, 0)
	gl_samps = gl_other[1,2] = GridLayout()
	ax_pullback_samps = Axis(gl_samps[1,1], title=L"\tilde{\theta}\sim\tilde{\pi}_{%$j}", xlabel=L"\theta_1", ylabel=L"\theta_2")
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

# ╔═╡ da727f1b-f620-4be0-9982-06c49ad9dfca
begin
	error_table, _ = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd)
	error_keys = keys(error_table)
	error_table = NamedTuple{error_keys}(map(t -> ndims(t) == 2 ? t[:,2:end] : t[2:end], getindex.((error_table,),error_keys)))
	means = reduce(hcat, p*w for (p,w) in zip(pts_final, wts_final))
	means_1, means_2 = means[1,:], means[2,:]
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", raw"$n_j$", raw"$p_j$", raw"$\mathrm{rESS}$"],
		values=reduce(vcat, hyperparam_vector(k, ["fidelity", "temper_beta", "N_eval", "num_param_", "rESS"])' for k in 0:length(pts_final)-1)
	)
	full_table = (;
		column_names = [hyperparam_table.column_names..., L"[\tilde{\mu}_1]_j", L"[\tilde{\mu}_2]_j", error_table.column_names...],
		values = hcat(hyperparam_table.values, means_1, means_2, error_table.values)
	)
	Utils.print_latex_table(full_table)
	Utils.print_markdown_table(full_table)
end

# ╔═╡ dc455453-286e-4f95-9f5f-bf288f961e2e
begin
	pts_dict = Dict(j-1=>pts_final[j] for j in 1:length(pts_final))
	wts_dict = Dict(j-1=>wts_final[j] for j in 1:length(wts_final))
	@save joinpath(serial_prefix, "all_pullback_quads.jld2") pts_dict wts_dict
end

# ╔═╡ cc154981-dae7-4f58-afef-d36dfba56a3e
begin
	num_evals = map(x->sum(length,x), eval_dicts)
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ 5f666810-1a82-4a2b-a785-68294691d7a9
mc_err1,mc_err2 = round.(sqrt.(diag(cov_true)/ num_evals[end]),digits=5); md"### Monte Carlo standard error is ($mc_err1, $mc_err2)"

# ╔═╡ 688b56ed-830c-44e3-aec1-0c499375715a
begin
	# quad_true_pts, quad_true_wts
	sig_sq = sum(zip(eachcol(quad_true_pts), quad_true_wts)) do (x, w)
		abs2.(x - mean_true)*w
	end
	abs_third_moment = (abs.((quad_true_pts)).^3) * quad_true_wts
	n_mc = 75
	sig_cubed = sqrt(sig_sq[1])^3
	rho3 = abs_third_moment[1] / sig_cubed
	# rho3, 1.286*sig_cubed
	# 0.3328 * (rho3 + 0.429 * sig_cubed) / (sig_cubed * sqrt(75))
	# sqrt_cov_true = sqrt(cov_true)
	# gamma_term = sum(zip(quad_true_wts, eachcol(quad_true_pts))) do (w,x)
	# 	xn = sqrt_cov_true \ x
	# 	w * abs.(xn).^(1.5)
	# end
	# gamma_term / sqrt(n_mc)
	BE1 = 0.3328*(rho3 + 0.429) / sqrt(n_mc)
	BE2 = 0.33554*(rho3 + 0.415) / sqrt(n_mc)
	BE1, BE2, rho3
end

# ╔═╡ 9fbef155-9310-4715-a006-2972e124ec67


# ╔═╡ 8d65e5c4-3fdd-478e-a459-8929e19a3a82
pts_final[end]*wts_final[end]

# ╔═╡ 1d9a5db1-6ce2-4b3b-9a27-f073ed3758ee
println(join(reduce(vcat, hyperparam_vector(k-1, ["total_order_"]) for k in eachindex(pts_final)), " & "))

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
# ╟─73edbc2e-c75a-4b4e-aacc-6e73d5982387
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
# ╟─dd736bb3-78c2-48bf-a3e5-a7c0b69f3cb1
# ╠═bf3ca160-5de3-4de7-aa83-73ecf68a4d60
# ╠═d6810a22-d2ed-46fa-8434-b460592f6dd6
# ╟─452ed946-746d-484d-b732-5738378d91ab
# ╠═62637eb1-41d3-4daa-8a6c-078301a0ee78
# ╠═cdaac40f-8f56-4e98-a4ff-17c415a51e57
# ╟─3bc30339-01a0-4752-9f37-d4626fea575d
# ╟─6bd6dc18-eb27-42bc-bfd2-9b94c2710267
# ╠═cef32097-7b5b-4b21-aa7d-d175f1143b96
# ╠═fc9ea862-08b0-47aa-9e08-16dece44dcf2
# ╟─efab3887-e629-4b9b-9508-7a4162663267
# ╠═f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
# ╠═4e525af4-dd6d-4425-94ca-9c675bee9620
# ╟─54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
# ╟─6432adb5-306a-40bc-a3b3-0ad69634fc27
# ╠═7bbb21af-80e5-4e35-a466-66fb58efc30a
# ╠═626da30f-8413-49eb-8c8e-5c958a829530
# ╟─502e320c-ebfe-476f-94a7-6997e938eb45
# ╠═62496bbe-095e-4acf-8023-4a96633e7ac2
# ╠═5e236f5b-54ab-4e42-837b-61464579a52d
# ╟─ad901b42-bee4-4d79-a101-13c34ce220e9
# ╠═ff0c99a9-d61c-4dcc-8eaa-1ca4c74d2c41
# ╠═a011be1b-bd07-4a65-9424-0e9a35b54cd9
# ╠═632ce14b-f8e3-430a-9981-72d461968eab
# ╟─4e7b22b8-6546-4588-9c17-855a4df40e1f
# ╠═aa93088d-0247-4526-badf-d41c07fff63f
# ╠═db3adbb8-a22e-41d0-a58b-217a89a24dec
# ╟─b8e3206b-03e5-48aa-9584-68a3a3086103
# ╟─e0edff95-95c3-4a05-a3da-d2c4a5cc1c35
# ╠═5b18341c-5d53-458d-a126-34e317d12ea7
# ╠═3e722869-824d-47c5-859b-191c07c96e56
# ╠═424f3e62-19a9-4b1a-a87b-ba2443542a74
# ╠═ffd91623-553f-41ed-9be5-59d437d0c021
# ╠═60505e88-140d-415f-a32e-597c5c18d08c
# ╠═1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
# ╠═263c3878-be6f-4efc-83eb-2c80f784bd83
# ╠═825308f4-9e57-4846-a487-c1214a9b370b
# ╠═1feb784c-aa14-4f63-bd9f-7cb03fe8957e
# ╠═c30d43de-f1e6-42b3-97d6-608b019002f0
# ╠═d20fe413-4225-4fe0-8670-f5dfedc4fefc
# ╠═504cc904-f58c-4821-ab30-bea802a4cbc9
# ╠═25a6a806-e46a-4c3d-8a1b-07c8554d0796
# ╠═7ea7e383-b23a-44f1-a657-daa4114ff3dc
# ╠═b5388f20-7554-48c8-a814-a7741515cbcc
# ╠═6734df86-81dd-4f6b-a7e9-66bea637876a
# ╟─09826f86-7043-4ad0-8b88-0b83fb33d98b
# ╠═fa9e3b79-b581-4872-9b12-ca9df8ea5677
# ╟─55ba1513-3a0d-4b93-9de0-b2137077083c
# ╠═6b691de3-7139-4151-a394-91a8a29acb87
# ╟─3d5bca96-7276-4956-94f6-db6eb8e16361
# ╠═da727f1b-f620-4be0-9982-06c49ad9dfca
# ╠═dc455453-286e-4f95-9f5f-bf288f961e2e
# ╠═cc154981-dae7-4f58-afef-d36dfba56a3e
# ╠═5f666810-1a82-4a2b-a785-68294691d7a9
# ╠═688b56ed-830c-44e3-aec1-0c499375715a
# ╠═9fbef155-9310-4715-a006-2972e124ec67
# ╠═8d65e5c4-3fdd-478e-a459-8929e19a3a82
# ╠═1d9a5db1-6ce2-4b3b-9a27-f073ed3758ee
