### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ 114e666a-42fe-4aff-89aa-64ec6ca28b71
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2, Markdown, Printf

# ╔═╡ 722ac585-5bac-4194-8677-534be9b914bc
begin
	rng = Xoshiro(2840284)
	img_prefix = "/root/figs/diffusion_single/"
	serial_prefix = joinpath(img_prefix,"serial/")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
	use_serialized = true
	include("../utils.jl")
	md"### Setup"
end

# ╔═╡ 10024cae-208d-4f82-805c-57dfa7c02394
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
	    width: 50vw;
	}
</style>
"""

# ╔═╡ 06e468f2-0d57-4528-b567-3ce0e48f7d67
md"""
### Make sure MrHyDE and MParT are started
"""

# ╔═╡ 605d4221-3fe1-4e6a-9ab3-5b8f2970194e
MrHyDE.Concurrency(), MParT.Concurrency()

# ╔═╡ 44ac39ea-213f-4283-ab88-1a8967f4d507
begin
	observation_setup_prefix = "/root/examples/diffusion_single/input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos", "ypos"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.2^2
	dim = length(params)
	ref_distribution = product_distribution(fill(Uniform(),dim))
	md"### Initialize MrHyDE models"
end

# ╔═╡ c062f0ea-4a7c-4148-95dd-2944b1aae86c
begin
	fine_grid = 0.:0.025:1.
	fine_grid_obs = Vector{Matrix{Float64}}(undef, length(obs_interfaces))
	fine_grid_mesh = [fine_grid[[idx[1],idx[2]]] for idx in CartesianIndices((1:length(fine_grid),1:length(fine_grid)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	if use_serialized
		@load joinpath(serial_prefix,"fine_grid_obs.jld2") fine_grid_obs
	else
		fine_grid_obs = [zeros(length(fine_grid_mesh)) for _ in eachindex(obs_interfaces)]
		@progress for idx in CartesianIndices((1:length(fine_grid_mesh), 1:length(obs_interfaces)))
			fine_grid_obs[idx[2]][idx[1]] = observe(obs_interfaces[idx[2]], fine_grid_mesh[idx[1]])
		end
		fine_grid_obs = map(mat->reshape(mat, length(fine_grid), length(fine_grid)), fine_grid_obs)
		@save joinpath(serial_prefix,"fine_grid_obs.jld2") fine_grid_obs
	end
	md"""### Evaluate the likelihoods on a fine grid"""
end

# ╔═╡ 3efe2ea4-fc2f-4da4-8b80-d6bac6142b2c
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

# ╔═╡ 5c706bdf-f03d-433a-83c7-d61da8fc9d98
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
			reference_quad_points[left_idx], reference_quad_weights[left_idx], reference_quad_evals[left_idx], left_temper_beta, obs_noise_var)
		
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

# ╔═╡ d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
begin
	N_pts_mean_ref_1d = 20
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

# ╔═╡ 7c673a44-64b0-4ba6-b408-9145f853886a
begin
	my_theme = theme_latexfonts()
	update_theme!(my_theme, backgroundcolor = (:white,0), fontsize=24, Axis=(backgroundcolor = (:white,0),titlesize=25, xlabelsize=23, ylabelsize=23, limits=(0.,1.,0.,1.)))
	Makie.set_theme!(my_theme)
end

# ╔═╡ 4915dfd6-5c16-4b9c-a70f-c85c674baab2
md"""### Ratio of minimum to maximum density values

Represents roughly how close each posterior is to the previous fidelity (where $\pi_{-1}=U(0,1)^2$)
"""

# ╔═╡ 3e5fc0cb-c9e0-4e52-abe7-efebe1c6ea7f
begin
	fine_grid_logdens = map(x->(-x/(2obs_noise_var)) .- log(mean(exp.(-x/(2obs_noise_var)))), fine_grid_obs)
	fine_grid_dens = [fine_grid_logdens[1], fine_grid_logdens[2]-fine_grid_logdens[1], fine_grid_logdens[3]-fine_grid_logdens[2]]
	map(x->exp(maximum(x)-minimum(x)), fine_grid_dens)
end

# ╔═╡ af0986d7-4fd2-4c7a-aeee-2cee66093916
with_theme(my_theme, fontsize=24) do
	px_size=500
	fig = Figure(size=(2.5*px_size, px_size))
	gl = fig[1,1] = GridLayout()
	contour_levels = 20
	colorrange = exp.([minimum(map(minimum, fine_grid_dens)), maximum(map(maximum, fine_grid_dens))])
	cf = nothing
	levels = range(colorrange..., length=contour_levels)
	ax_j = nothing
	for j in eachindex(obs_interfaces)
		title = j == 1  ? L"\pi_0" : L"\pi_{%$(j-1)}/\pi_{%$(j-2)}"
		xlabel = L"\theta_1"
		ylabel = j == 1 ? L"\theta_2" : ""
		ax_j = Axis(gl[1,j], aspect=1.; xlabel, ylabel, title, xticks=(0.0:0.2:0.8))
		xlims!(ax_j, 0.,1.)
		ylims!(ax_j, 0.,1.)
		cf = contourf!(ax_j, fine_grid, fine_grid, exp.(fine_grid_dens[j]); levels)
		j != 1 && hideydecorations!(ax_j)
	end
	colgap!(gl, 0)
	gl_cb = fig[1,2] = GridLayout()
	Colorbar(gl_cb[1,1]; colorrange=colorrange, tellheight=true)
	rowsize!(gl_cb, 1, size(ax_j.scene)[2])
	resize_to_layout!(fig)
	saveFigure("likelihoods", fig)
	fig
end

# ╔═╡ c057d2b6-6792-4d39-b663-58f0216fa819
begin
	create_quad_plot2d(args...) = Utils.create_quad_plot2d(saveFigure, args...)
	function create_comparison_plot(pullback, temper_beta, fidelity, level, args...)
		norm_const = Utils.create_norm_const_true(reference_quad_weights[fidelity], reference_quad_evals[fidelity], temper_beta, obs_noise_var)
		Utils.create_comparison_plot2d(saveFigure, fine_grid, fine_grid_mesh_mat, pullback, temper_beta, fine_grid_obs[fidelity], obs_noise_var, level, norm_const, args...)
	end
	md"### Add assorted plotting functions"
end

# ╔═╡ 6b5d27e3-3b36-4955-ae1b-da69442fa285
optimizer = Utils.Nesterov()

# ╔═╡ 14cc76ab-3aee-4430-96e9-7543a7d87667
begin
	pullback_quads = Dict{Int,Matrix{Float64}}()
	pullback_samps = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, fidelity, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820), opacity=0.15)
		pullback_samp = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[fidelity])), reference_quad_points[fidelity])
		pullback_quads[level] = pullback_quad
		pullback_samps[level] = pullback_samp
		fig_pullback_samp,_,_ = scatter(pullback_samp, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $S_%$level^\sharp\eta_%$level$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
		saveFigure("pullback$(level)_samps", fig_pullback_samp)
		fig_pullback_samp
	end
end

# ╔═╡ ce7d4947-ae05-43e7-af77-468030c3a502
begin
	rESS_discount = 0.80
	GLOBAL_MIN_R_ESS = 0.50
	temper_candidates = [1e-3, 1e-2, (0.025:0.025:1.0)...]
	temper_thresholds = [0., 0.5, 0.8, 1.0]
	function get_next_fidelity(prev_fidelity, prev_temper, temper_thresholds)
		prev_fidelity == length(temper_thresholds)-1 && return prev_fidelity
		prev_fidelity + (prev_temper >= temper_thresholds[prev_fidelity+1])
	end
	md"## Initialize parameters for adapting the inverse temperature ``\beta``"
end

# ╔═╡ 3690c442-0c1b-4f85-8dbb-9e958211bd35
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

# ╔═╡ df15eef9-07eb-40aa-8fac-b795cc76aa55
begin
	biasing_dists = [Distribution[] for _ in eachindex(obs_interfaces)] 
	eval_dicts = [Utils.pde_eval_dict_T[] for _ in eachindex(obs_interfaces)]
end

# ╔═╡ 65903c87-a609-4aaa-ba74-f2b8b721dce1
md"## Level 0"

# ╔═╡ a3202323-c805-40fd-bb73-0e5856a30d90
md"""
### Perform quadrature on $\ell(0)$
Create points $\{\theta^{(k)}_0\}_{k=1}^{N_0}$ to estimate the loss function

```math
	\mathcal{L}_0(U) = -\int\log U^\sharp\eta\ [\pi^{\mathbf{y}^*}_{L_0}]^{\beta_0} d\pi_\theta \approx -\sum_{k=1}^{N_0} \log U^\sharp\eta(\theta^{(k)}_0) w_0^{(k)},\quad w_0^{(k)} = [\pi_{L_0}^{\mathbf{y}^*}(\theta_0^{(k)})]^{\beta_0} = \exp\left[-\frac{\beta_0}{2\sigma^2}\|\mathcal{G}_{L_0}(\theta) - \mathbf{y}^*\|^2\right],
```
where $\beta_0$ is a tempering parameter, $\mathcal{G}$ is the forward operator, and $\mathbf{y}^*$ is the observation of the forward operator at the sensor locations.
"""

# ╔═╡ 23c83de1-6166-40f6-b43c-7a34a09bbc24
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

# ╔═╡ 7dad45d8-5d23-4d78-b2e0-8e31659f43e7
begin
	temper_beta0, pts0_final, wts0_final, rESS0 = find_beta(dim, obs_noise_var, biasing_dists[fidelity0], eval_dicts[fidelity0], 0., temper_candidates, rESS_discount, temper_thresholds[fidelity0+1])
	@info "Level 0: $(length(wts0_final)) total evaluations, inv. temp $temper_beta0"
end

# ╔═╡ 3aabd722-a04f-4089-a9b8-ec06180a1120
create_quad_plot2d(pts0_final, wts0_final, 0)

# ╔═╡ fda76597-8902-4a0c-9698-9ba2c86529ab
begin
	total_order_0 = 4
	L2_0 = 1e-3
	maxiters_0 = 1000
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0))
end;

# ╔═╡ 5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)

# ╔═╡ 3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
create_comparison_plot(pullback_trimap0, temper_beta0, fidelity0, 0)

# ╔═╡ f56f74e5-0e04-4346-994f-1b4817d18d08
pullback_samples(trimap0, fidelity0, 0)

# ╔═╡ 5ba15b51-b350-49c4-af5d-53161ae3f22c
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

# ╔═╡ 0169ee06-decf-4a5a-9fd2-4e2654aab317
begin
	temper_beta1, pts1_final, wts1_final, rESS1 = find_beta(dim, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1], temper_beta0, temper_candidates, rESS_discount*rESS0, temper_thresholds[fidelity1+1])
	@info "Level 1: fidelity $fidelity1, total evaluations $(length(wts1_final)), inv. temp $temper_beta1"
end

# ╔═╡ ef5f4b76-1222-4d84-8290-285daee67bae
create_quad_plot2d(pts1_final, wts1_final, 1)

# ╔═╡ 7ad25e82-6f64-4b46-8613-c06423fbde4f
begin
	total_order_1 = 4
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

# ╔═╡ 479af009-36a9-4a05-9ba7-1a74ab75396e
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

# ╔═╡ 623ca954-8ab4-43ec-8970-f799c77762ab
create_comparison_plot(pullback_trimap1, temper_beta1, fidelity1, 1)

# ╔═╡ 0ad9fee5-e801-49da-87af-f6de0ef5708c
pullback_samples(trimap1_comp, fidelity1, 1)

# ╔═╡ e8433f66-8b97-4f98-8886-05ceb30f6fab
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

# ╔═╡ bb3bacbb-ea19-48fa-a9e9-abdcda89c6e2
begin
	temper_beta2, pts2_final, wts2_final, rESS2 = find_beta(dim, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2], temper_beta1, temper_candidates, rESS_discount*rESS1, temper_thresholds[fidelity2+1])
	@info "Level 2: fidelity $fidelity2, total evaluations $(length(wts2_final)), inv. temp $temper_beta2, rESS $rESS2"
end

# ╔═╡ 4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
create_quad_plot2d(pts2_final, wts2_final, 2)

# ╔═╡ dabbbf28-e5bb-4789-b256-3e47674fbc16
begin
	total_order_2 = 5
	maxiters_2 = 1_000
	L2_2 = 1e-3
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	
	if fidelity2 == fidelity1
		trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ ac671b80-b949-4987-a473-5b9034b0dfcb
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

# ╔═╡ 419c401d-fbaf-437a-8331-2d167bea05bd
create_comparison_plot(pullback_trimap2, temper_beta2, fidelity2, 2)

# ╔═╡ de09ea81-a94c-4277-b45a-bcabba020a12
pullback_samples(trimap2_comp, fidelity2, 2)

# ╔═╡ 7c84ca3b-e610-4693-85c8-b73b68e36c09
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

# ╔═╡ 146a1c45-d211-4542-a4c6-2787484200d9
begin
	temper_beta3, pts3_final, wts3_final, rESS3 = find_beta(dim, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3], temper_beta2, temper_candidates, rESS_discount*rESS2, temper_thresholds[fidelity3+1])
	@info "Level 3: fidelity $fidelity3, total evaluations $(length(wts3_final)), inv. temp $temper_beta3, rESS $rESS3"
end

# ╔═╡ c91b996a-f601-459e-a671-61a0cf857479
create_quad_plot2d(pts3_final, wts3_final, 3)

# ╔═╡ 9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
begin
	total_order_3 = 5
	L2_3 = 1e-3
	maxiters_3 = 1000
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	
	if fidelity3 == fidelity2
		trimap3,_ = Utils.TrainTransport_UniformRef(total_order_3, pts3_final, wts3_final, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 41b2417b-2a99-426e-80f4-7cdb8dc33449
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

# ╔═╡ 84b5e086-001a-4ebd-953f-8f20f2efcb84
create_comparison_plot(pullback_trimap3, temper_beta3, fidelity3, 3)

# ╔═╡ 77871589-ec12-4adc-82d2-9ffe899f37eb
pullback_samples(trimap3_comp, fidelity3, 3)

# ╔═╡ a978871a-01e1-40e8-87a8-81800e94a1d9
begin
	fidelity4 = get_next_fidelity(fidelity3, temper_beta3, temper_thresholds)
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

# ╔═╡ c8808050-e0db-421f-acbb-6e4274d2177f
begin
	temper_beta4, pts4_final, wts4_final, rESS4 = find_beta(dim, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4], temper_beta3, temper_candidates, rESS_discount*rESS3, temper_thresholds[fidelity4+1])
	@info "Level 4: fidelity $fidelity4, total evaluations $(length(wts4_final)), inv. temp $temper_beta4, rESS $rESS4"
end

# ╔═╡ 0a642710-c304-4451-9051-678e2d39b8d1
create_quad_plot2d(pts4_final, wts4_final, 4)

# ╔═╡ ef1813a1-c624-40db-a00d-e1bafa784e08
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

# ╔═╡ 4d009830-5021-40c3-8662-f7e4f3cbddb7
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

# ╔═╡ 042377a0-dfe2-460b-8fd8-8c33121c8e5f
create_comparison_plot(pullback_trimap4, temper_beta4, fidelity4, 4)

# ╔═╡ 632bc5bb-66fd-45e8-aec5-45f7cdc3792b
pullback_samples(trimap4_comp, fidelity4, 4)

# ╔═╡ 3f213815-d6d9-4c70-8bc4-eaf34b4b526a
begin
	fidelity5 = get_next_fidelity(fidelity4, temper_beta4, temper_thresholds)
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

# ╔═╡ 9882c138-e931-4912-8593-58e825393650
begin
	temper_beta5, pts5_final, wts5_final, rESS5 = find_beta(dim, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5], temper_beta4, temper_candidates, rESS_discount*rESS4, temper_thresholds[fidelity5+1])
	@info "Level 5: Fidelity $fidelity5, total evaluations $(length(wts5_final)), inv. temp $temper_beta5, rESS $rESS5"
end

# ╔═╡ 378258d7-ce9b-4049-916c-ff1b5540bd44
create_quad_plot2d(pts5_final, wts5_final, 5)

# ╔═╡ b2b10691-75ff-4843-b883-0ef10dfea97a
begin
	total_order_5 = 3
	L2_5 = 1e-3
	maxiters_5 = 1_000
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if fidelity5 == fidelity4
		trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_final, wts5_final, trimap4_comp, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ 24bb1cc4-5eb0-4a41-9cd9-1ea7e45266e6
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

# ╔═╡ 9caba457-ffa3-481b-8198-c4c52d591cbf
create_comparison_plot(pullback_trimap5, temper_beta5, fidelity5, 5)

# ╔═╡ 1c0dc57f-8447-48f8-aafd-819b1f0a172d
pullback_samples(trimap5_comp, fidelity5, 5)

# ╔═╡ 7259e32c-e793-4174-b091-22a5e51086d2
begin
	fidelity6 = get_next_fidelity(fidelity5, temper_beta5, temper_thresholds)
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

# ╔═╡ 79ce613a-8dc6-49d7-97a0-ac444ce162cd
begin
	temper_beta6, pts6_final, wts6_final, rESS6 = find_beta(dim, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6], temper_beta5, temper_candidates, rESS_discount*rESS5, temper_thresholds[fidelity6+1])
	@info "Level 6: Fidelity $fidelity6, total evaluations $(length(wts6_final)), inv. temp $temper_beta6, rESS $rESS6"
end

# ╔═╡ b3a37c6e-f3b2-45ef-92d1-e24c43ff046c
create_quad_plot2d(pts6_final, wts6_final, 6)

# ╔═╡ 699428d1-f532-405a-a55d-c1c59ba1239b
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

# ╔═╡ d462a417-8176-4d0a-bf0d-bc2f44674cba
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

# ╔═╡ a0dd3cda-6a14-4413-ac07-43f2f3648151
create_comparison_plot(pullback_trimap6, temper_beta6, fidelity6, 6)

# ╔═╡ fba1f3cf-235e-42fa-bf7d-0c5cc3a486ca
pullback_samples(trimap6_comp, fidelity6, 6)

# ╔═╡ c4e561fc-a145-4e6e-bf67-d93e9dbd61ea
begin
	fidelity7 = get_next_fidelity(fidelity6, temper_beta6, temper_thresholds)
	while length(biasing_dists[fidelity7]) > 0 && biasing_dists[fidelity7][end] === pullback_trimap6
		pop!(biasing_dists[fidelity7])
		pop!(eval_dicts[fidelity7])
	end
	N_eval7 = 25
	rng7 = copy(rng5)
	pts7_ref = Utils.qmc_points(rng7, dim, N_eval7)
	pts7_targ = Inverse(trimap6_comp, zeros(0,N_eval7), pts7_ref)
	logpdf_pts7 = zeros(N_eval7)
	logpdf!(logpdf_pts7, pullback_trimap6, pts7_targ)
	pde_eval_dict7 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval7
		pde_eval = observe(obs_interfaces[fidelity7],pts7_targ[:,j])
		pde_eval_dict7[pts7_targ[:,j]] = (pde_eval,logpdf_pts7[j])
	end
	push!(biasing_dists[fidelity7], pullback_trimap6)
	push!(eval_dicts[fidelity7], pde_eval_dict7)
end

# ╔═╡ 572c782a-5303-4ef0-b366-c66810c89258
begin
	temper_beta7, pts7_final, wts7_final, rESS7 = find_beta(dim, obs_noise_var, biasing_dists[fidelity7], eval_dicts[fidelity7], temper_beta6, temper_candidates, rESS_discount*rESS6, temper_thresholds[fidelity7+1])
	@info "Level 7: Fidelity $fidelity7, total evaluations $(length(wts7_final)), inv. temp $temper_beta7, rESS $rESS7"
end

# ╔═╡ 0bd7a8e4-80c2-44f0-9b8c-732a52374e35
create_quad_plot2d(pts7_final, wts7_final, 7)

# ╔═╡ efca3064-aa63-454d-b21a-83efce177996
begin
	total_order_7 = 6
	L2_7 = 1e-3
	maxiters_7 = 1_000
	serialize_prefix_7 = joinpath(img_prefix, "serial/7/")
	if fidelity7 == fidelity6
		trimap7,_ = Utils.TrainTransport_UniformRef(total_order_7, pts7_final, wts7_final, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
	else
		trimap7,_ = Utils.TrainTransport_UniformPullbackRef(total_order_7, pts7_final, wts7_final, trimap6_comp, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
	end
end

# ╔═╡ 5aa9608b-fca2-46e5-a859-7f3b79f27e93
begin
	trimap7_comp = nothing
	if fidelity7 == fidelity6
		trimap7_comp = trimap7
	else
		trimap7_comp = ComposedMap([trimap7, trimap6_comp])
	end
	pullback_trimap7 = Utils.PullbackDistribution(trimap7_comp, ref_distribution)
	md"Now we create $\overline{S}_7$"
end

# ╔═╡ 8e57a3bb-7be9-49a6-8fc6-c61494c42506
create_comparison_plot(pullback_trimap7, temper_beta7, fidelity7, 7)

# ╔═╡ 87ca1923-4f9c-45ae-861b-a54c32d9508d
pullback_samples(trimap7_comp, fidelity7, 7)

# ╔═╡ 0cef5dc9-5385-481a-86f0-69b5fa3f5f62
begin
	macro iteration_value(j, prefix, suffix)
		quote
			x = Symbol($prefix * string($j) * $suffix)
			eval(x)
		end
	end
	num_coeff_0, num_coeff_1, num_coeff_2, num_coeff_3, num_coeff_4, num_coeff_5, num_coeff_6, num_coeff_7 = map(numCoeffs, [trimap0, trimap1, trimap2, trimap3, trimap4, trimap5, trimap6, trimap7])
	function hyperparam_vector(j, prefixes=["fidelity", "temper_beta", "N_eval", "num_coeff_", "maxiters_"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ 4872931a-ffd0-4289-ad55-5f62598070ee
begin
	num_evals = map(x->sum(length,x), eval_dicts)
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ 0f6bacbb-7ce1-4fc1-8712-5006012d85b4
begin
	_r = x->Utils.@sprintf("%.3E",x)
	exp10_str = x->Markdown.parse("``10^{$(round(log10(x),sigdigits=2))}``")
end;

# ╔═╡ c8d65056-9ffb-46c9-941e-18417f4f0d0d
begin
	quad_true_pts = reference_quad_points[end]
	quad_true_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var)) .* reference_quad_weights[end]
	quad_true_wts ./= sum(quad_true_wts)
	mean_true, cov_true = Utils.weighted_moments(quad_true_pts, quad_true_wts)
end

# ╔═╡ 78a65061-5754-47a9-9303-1b81162f9101
begin
	pts_final, wts_final = [[@eval(@iteration_value($j,$pre,"_final")) for j in 0:7] for pre in ("pts","wts")]
	moments_errors = [Utils.get_moments_error(quad..., mean_true, cov_true) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ df94eab7-9959-45b2-8d85-4162dc71059c
with_theme(my_theme, Axis=(;rightspinevisible=false, topspinevisible=false), Colorbar=(;spinewidth=0,ticksvisible=false,ticklabelpad=5), fontsize=24) do
	px_scale = 500
	which_idx = [0,4,6]
	fig = Figure(size=(2.6*px_scale,px_scale))
	gl = fig[1,1] = GridLayout()
	all_plot_pts, all_plot_wts = pts_final[which_idx .+ 1], wts_final[which_idx .+ 1]
	all_plot_wts = map(x->x*length(x), all_plot_wts)
	all_wts_extrema = [m(map(x -> m(x), all_plot_wts)) for m in [minimum, maximum]]
	fidelities, tempers = eachrow(reduce(hcat, hyperparam_vector(j, ["fidelity", "temper_beta"]) for j in which_idx))
	pts_wts = zip(which_idx, all_plot_pts, all_plot_wts, fidelities, tempers)
	yticks=0:0.2:1
	xticks=0:0.2:0.8
	colorrange=log.(all_wts_extrema)
	ax_j = nothing
	for (j,(ell,pts,wts,f, beta)) in enumerate(pts_wts)
		xlabel = L"\theta_1"
		ylabel = j == 1 ? L"\theta_2" : ""
		ax_j = Axis(gl[1,j], title=L"(\theta_{%$ell},\;\log (N_{%$ell}w_{%$ell}))\sim\pi_{%$ell}\propto[\pi^{\mathbf{y}^*}_{%$(f-1)}]^{%$beta}\pi_\theta"; xlabel, ylabel, xticks, yticks)
		j > 1 && hideydecorations!(ax_j,grid=false)
		scatter!(pts, color=log.(wts), markersize=6*(log.(wts/all_wts_extrema[1]) .+ 1e-7); colorrange)
	end
	colgap!(gl,0)
	gl_cb = fig[1,2] = GridLayout()
	Colorbar(gl_cb[1,1]; colorrange, label=L"\log(N_j w_j)", tellheight=true)
	rowsize!(gl_cb, 1, size(ax_j.scene)[2])
	resize_to_layout!(fig)
	saveFigure("quadrule_"*join(string.(which_idx),""), fig)
	fig
end

# ╔═╡ c8c8e701-e9d1-41f5-9adb-9351ac0ec2f9
with_theme(my_theme, Axis=(;aspect=1.0, limits=(0.,1.,0.,1.), ylabelrotation=0), fontsize=24) do
	which_j = [0,4,6]
	px_size = 250
    fig = Figure(size=(0.865*4*px_size, 3*px_size))
	gl = fig[1:3,1:4] = GridLayout()
	eval_tuple = []
	logratio_cmap = :balance
	pullbacks = [pullback_trimap0,pullback_trimap1,pullback_trimap2,pullback_trimap3,pullback_trimap4,pullback_trimap5,pullback_trimap6]
	for j in which_j
		fidelity_j, temper_beta_j, pullback_trimap_j = hyperparam_vector(j, ["fidelity", "temper_beta", "pullback_trimap"])
		norm_const_j = Utils.create_norm_const_true(reference_quad_weights[fidelity_j], reference_quad_evals[fidelity_j], temper_beta_j, obs_noise_var)
	    pullback_logpdf = zeros(size(fine_grid_mesh_mat, 2))
	    logpdf!(pullback_logpdf, pullback_trimap_j, fine_grid_mesh_mat)
	    pullback_logpdf = reshape(pullback_logpdf, length(fine_grid), :)
	    log_true = -temper_beta_j * fine_grid_obs[fidelity_j] / (2obs_noise_var) .- log(norm_const_j)
		push!(eval_tuple, (j, exp.(pullback_logpdf), exp.(log_true), (log_true - pullback_logpdf) .* exp.(log_true)))
	end
	colorrange_pdf = [m(m(m(p[p .< Inf]) for p in (p1,p2)) for (_,p1,p2,_) in eval_tuple) for m in [minimum, maximum]]
	absmax_logratio = maximum(maximum(abs.(t[end][t[end] .< Inf])) for t in eval_tuple)
	num_levels = 10
	levels_pdf = range(colorrange_pdf[1], colorrange_pdf[2], length=num_levels)
	levels_logratio = range(-absmax_logratio, absmax_logratio, length=num_levels)
	for (row, (j, pullback_pdf, dens_true, logratio)) in enumerate(eval_tuple)
		gl_j = gl[row,1] = GridLayout()
		title1 = row == 1 ? L"\pi_j" : ""
		title2 = row == 1 ? L"\tilde{\pi}_j" : ""
		title_logratio = row == 1 ? L"\pi_j\ \log \frac{\pi_j}{\tilde{\pi}_j}" : ""
		title_samps = row == 1 ? L"\tilde{\theta}\sim\tilde{\pi}_j" : ""
	    ax1 = Axis(gl_j[1, 1], ylabel=L"j=%$j", title=title1)
	    ax2 = Axis(gl_j[1, 2], title=title2)
	    ax_samps = Axis(gl_j[1, 3], title=title_samps)
	    ax_logratio = Axis(gl_j[1, 4], title=title_logratio)
		map(hidexdecorations!, [ax1,ax2,ax_logratio,ax_samps])
		map(a->hideydecorations!(a,label=false), [ax1,ax2,ax_logratio,ax_samps])
	    contourf!(ax1, fine_grid, fine_grid, dens_true, levels=levels_pdf)
	    contourf!(ax2, fine_grid, fine_grid, pullback_pdf, levels=levels_pdf)
		logratio[logratio .== Inf] .= 10000
	    contourf!(ax_logratio, fine_grid, fine_grid, logratio, colormap = logratio_cmap, levels=levels_logratio, extendhigh=:black)
		scatter!(ax_samps, pullback_samps[j], markersize=7, color=(:black, 0.08))
		colgap!(gl_j, 0)
	end
	rowgap!(gl, 0)
	gl_cb1 = fig[4,1:2] = GridLayout()
	Colorbar(gl_cb1[1,1], colorrange=colorrange_pdf, vertical=false, flipaxis=false)
	gl_cb2 = fig[4,4] = GridLayout()
	Colorbar(gl_cb2[1,1], colorrange=(-absmax_logratio,absmax_logratio), colormap = logratio_cmap, vertical=false, flipaxis=false)
	resize_to_layout!(fig)
    saveFigure("compact_pullback", fig)
    fig
end

# ╔═╡ b7a4656e-a9a8-41cb-9658-eda76c8de870
with_theme(my_theme, fontsize=20, Axis=(;limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", aspect=1.)) do
	which_j = [0,4,6]
	px_size=500
	fig = Figure(size=(2.5*px_size,px_size))
	gl = fig[1,1] = GridLayout()
	for (col,j) in enumerate(which_j)
		ax_j = Axis(gl[1,col], title=L"\tilde{\theta}\sim \tilde{\pi}_{%$j}", xticks=0:0.2:0.8, yticks=0:0.2:0.8)
		col > 1 && hideydecorations!(ax_j, grid=false)
		scatter!(pullback_samps[j], color=(:black,0.1))
	end
	colgap!(gl, 0)
	saveFigure("pullback_samps_024", fig)
	fig
end

# ╔═╡ c5edd549-34de-4aae-9976-13c1615b7a15
begin
	length_scale = 0.05
	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[end], quad_true_pts, quad_true_wts, reference_quad_points[end], reference_quad_weights[end])[5:6]
end

# ╔═╡ 4dca6b54-a0ea-4884-b42f-35b6b0a8d256
begin
	error_table, _ = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", raw"$n_j$", raw"$p_j$", raw"$\mathrm{rESS}$"],
		values=reduce(vcat, hyperparam_vector(k, ["fidelity", "temper_beta", "N_eval", "num_coeff_", "rESS"])' for k in 0:7)
	)
	full_table = (;
		column_names = [hyperparam_table.column_names..., error_table.column_names...],
		values = hcat(hyperparam_table.values, error_table.values)
	)
	Utils.print_latex_table(full_table)
	Utils.print_markdown_table(full_table)
end

# ╔═╡ e91e4025-77ec-4b5e-887e-f3742735c732
println(join(reduce(vcat, hyperparam_vector(k, ["total_order_"]) for k in 0:6), " & "))

# ╔═╡ Cell order:
# ╟─9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
# ╟─10024cae-208d-4f82-805c-57dfa7c02394
# ╠═114e666a-42fe-4aff-89aa-64ec6ca28b71
# ╟─722ac585-5bac-4194-8677-534be9b914bc
# ╟─06e468f2-0d57-4528-b567-3ce0e48f7d67
# ╠═605d4221-3fe1-4e6a-9ab3-5b8f2970194e
# ╠═44ac39ea-213f-4283-ab88-1a8967f4d507
# ╟─c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╟─3efe2ea4-fc2f-4da4-8b80-d6bac6142b2c
# ╟─5c706bdf-f03d-433a-83c7-d61da8fc9d98
# ╟─d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╠═7c673a44-64b0-4ba6-b408-9145f853886a
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╠═3e5fc0cb-c9e0-4e52-abe7-efebe1c6ea7f
# ╠═af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╠═c057d2b6-6792-4d39-b663-58f0216fa819
# ╠═6b5d27e3-3b36-4955-ae1b-da69442fa285
# ╠═14cc76ab-3aee-4430-96e9-7543a7d87667
# ╠═ce7d4947-ae05-43e7-af77-468030c3a502
# ╠═3690c442-0c1b-4f85-8dbb-9e958211bd35
# ╠═df15eef9-07eb-40aa-8fac-b795cc76aa55
# ╟─65903c87-a609-4aaa-ba74-f2b8b721dce1
# ╟─a3202323-c805-40fd-bb73-0e5856a30d90
# ╠═23c83de1-6166-40f6-b43c-7a34a09bbc24
# ╠═7dad45d8-5d23-4d78-b2e0-8e31659f43e7
# ╟─3aabd722-a04f-4089-a9b8-ec06180a1120
# ╠═fda76597-8902-4a0c-9698-9ba2c86529ab
# ╠═5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
# ╟─3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
# ╟─f56f74e5-0e04-4346-994f-1b4817d18d08
# ╠═5ba15b51-b350-49c4-af5d-53161ae3f22c
# ╠═0169ee06-decf-4a5a-9fd2-4e2654aab317
# ╟─ef5f4b76-1222-4d84-8290-285daee67bae
# ╠═7ad25e82-6f64-4b46-8613-c06423fbde4f
# ╠═479af009-36a9-4a05-9ba7-1a74ab75396e
# ╟─623ca954-8ab4-43ec-8970-f799c77762ab
# ╟─0ad9fee5-e801-49da-87af-f6de0ef5708c
# ╠═e8433f66-8b97-4f98-8886-05ceb30f6fab
# ╠═bb3bacbb-ea19-48fa-a9e9-abdcda89c6e2
# ╟─4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
# ╠═dabbbf28-e5bb-4789-b256-3e47674fbc16
# ╠═ac671b80-b949-4987-a473-5b9034b0dfcb
# ╟─419c401d-fbaf-437a-8331-2d167bea05bd
# ╟─de09ea81-a94c-4277-b45a-bcabba020a12
# ╠═7c84ca3b-e610-4693-85c8-b73b68e36c09
# ╠═146a1c45-d211-4542-a4c6-2787484200d9
# ╟─c91b996a-f601-459e-a671-61a0cf857479
# ╠═9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
# ╠═41b2417b-2a99-426e-80f4-7cdb8dc33449
# ╟─84b5e086-001a-4ebd-953f-8f20f2efcb84
# ╟─77871589-ec12-4adc-82d2-9ffe899f37eb
# ╠═a978871a-01e1-40e8-87a8-81800e94a1d9
# ╠═c8808050-e0db-421f-acbb-6e4274d2177f
# ╟─0a642710-c304-4451-9051-678e2d39b8d1
# ╠═ef1813a1-c624-40db-a00d-e1bafa784e08
# ╠═4d009830-5021-40c3-8662-f7e4f3cbddb7
# ╟─042377a0-dfe2-460b-8fd8-8c33121c8e5f
# ╟─632bc5bb-66fd-45e8-aec5-45f7cdc3792b
# ╠═3f213815-d6d9-4c70-8bc4-eaf34b4b526a
# ╠═9882c138-e931-4912-8593-58e825393650
# ╟─378258d7-ce9b-4049-916c-ff1b5540bd44
# ╠═b2b10691-75ff-4843-b883-0ef10dfea97a
# ╠═24bb1cc4-5eb0-4a41-9cd9-1ea7e45266e6
# ╟─9caba457-ffa3-481b-8198-c4c52d591cbf
# ╠═1c0dc57f-8447-48f8-aafd-819b1f0a172d
# ╠═7259e32c-e793-4174-b091-22a5e51086d2
# ╠═79ce613a-8dc6-49d7-97a0-ac444ce162cd
# ╟─b3a37c6e-f3b2-45ef-92d1-e24c43ff046c
# ╠═699428d1-f532-405a-a55d-c1c59ba1239b
# ╠═d462a417-8176-4d0a-bf0d-bc2f44674cba
# ╟─a0dd3cda-6a14-4413-ac07-43f2f3648151
# ╟─fba1f3cf-235e-42fa-bf7d-0c5cc3a486ca
# ╠═c4e561fc-a145-4e6e-bf67-d93e9dbd61ea
# ╠═572c782a-5303-4ef0-b366-c66810c89258
# ╟─0bd7a8e4-80c2-44f0-9b8c-732a52374e35
# ╠═efca3064-aa63-454d-b21a-83efce177996
# ╠═5aa9608b-fca2-46e5-a859-7f3b79f27e93
# ╟─8e57a3bb-7be9-49a6-8fc6-c61494c42506
# ╟─87ca1923-4f9c-45ae-861b-a54c32d9508d
# ╠═0cef5dc9-5385-481a-86f0-69b5fa3f5f62
# ╠═78a65061-5754-47a9-9303-1b81162f9101
# ╟─df94eab7-9959-45b2-8d85-4162dc71059c
# ╟─4872931a-ffd0-4289-ad55-5f62598070ee
# ╟─0f6bacbb-7ce1-4fc1-8712-5006012d85b4
# ╠═c8d65056-9ffb-46c9-941e-18417f4f0d0d
# ╟─c8c8e701-e9d1-41f5-9adb-9351ac0ec2f9
# ╟─b7a4656e-a9a8-41cb-9658-eda76c8de870
# ╠═c5edd549-34de-4aae-9976-13c1615b7a15
# ╠═4dca6b54-a0ea-4884-b42f-35b6b0a8d256
# ╠═e91e4025-77ec-4b5e-887e-f3742735c732
