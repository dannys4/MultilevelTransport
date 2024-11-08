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
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2, OptimalTransport, Markdown, Printf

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

# ╔═╡ af0986d7-4fd2-4c7a-aeee-2cee66093916
begin
	fig_models = Figure(size=(1600,600))
	contour_levels = 15
	fine_grid_dens = map(x->exp.(-x/(2*obs_noise_var)), [fine_grid_obs[1], fine_grid_obs[2]-fine_grid_obs[1], fine_grid_obs[3]-fine_grid_obs[2]])
	for j in eachindex(obs_interfaces)
		ax_j = Axis(fig_models[1,j], title=L"L_{%$(j-1)}", titlesize=20, aspect=1.)
		contourf!(ax_j, fine_grid, fine_grid, fine_grid_dens[j], levels=contour_levels)
		scatter!(ax_j, ref_mean[1:1], ref_mean[2:2], color=:red, markersize=18)
	end
	Label(fig_models[0,:], "Unnormalized hierarchy of likelihoods", font=:bold, fontsize=20)
	saveFigure("likelihoods", fig_models)
	fig_models
end

# ╔═╡ 4915dfd6-5c16-4b9c-a70f-c85c674baab2
md"""### Ratio of minimum to maximum density values

Represents roughly how close each density is to uniform
"""

# ╔═╡ 7f85d410-223b-43ea-88e1-bb71be855143
minimum.(fine_grid_dens) ./ maximum.(fine_grid_dens)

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

	function pullback_samples(trimap, fidelity, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820), opacity=0.15)
		pullback_samps = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[fidelity])), reference_quad_points[fidelity])
		pullback_quads[level] = pullback_quad
		fig_pullback_samps,_,_ = scatter(pullback_samps, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $S_%$level^\sharp\eta_%$level$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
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
	N_eval0 = 25
	fidelity0 = 1
	Random.seed!(rng, 55558882)
	pts0 = Utils.qmc_points(rng, dim, N_eval0)
	pde_eval_dict0 = Utils.pde_eval_dict_T()
	@progress for j in axes(pts0,2)
		pde_eval = observe(obs_interfaces[fidelity0],pts0[:,j])
		pde_eval_dict0[pts0[:,j]] = (pde_eval,0.)
	end
end

# ╔═╡ 34d57ee4-2e6d-498c-929e-8fd30d334c68
begin
	temper_beta0 = 0.25
	pts0_final, wts0_final = Utils.multiple_importance_sampling(dim, temper_beta0, obs_noise_var, [ref_distribution], [pde_eval_dict0])
	@info "Total evaluations, step 0: $(length(wts0_final))"
end

# ╔═╡ 3aabd722-a04f-4089-a9b8-ec06180a1120
create_quad_plot2d(pts0_final, wts0_final, 0)

# ╔═╡ fda76597-8902-4a0c-9698-9ba2c86529ab
begin
	total_order_0 = 4
	L2_0 = 1e-1
	maxiters_0 = 1000
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0))
end;

# ╔═╡ 5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)

# ╔═╡ 3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
create_comparison_plot(pullback_trimap0, temper_beta0, fidelity0, 0)

# ╔═╡ 131f4954-9433-4929-8010-713ded498180
begin
	kl_0_to_0 = Utils.calculate_reverse_KL(pullback_trimap0, reference_quad_points[fidelity0], reference_quad_weights[fidelity0], reference_quad_evals[fidelity0], temper_beta0, obs_noise_var)
	kl_0_to_end = Utils.calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
end

# ╔═╡ 22cb6dec-4044-4a28-be7b-dc391efb0971
md"""
### Sinkhorn Divergences
For posterior a postiori error estimation, we measure the error from one density $\nu$ to another $\mu$ via the *Sinkhorn divergence* (discussed in, e.g., [[Feydy et. al. 2018](https://arxiv.org/pdf/1810.08278)]). This is reflected by

$$W_{2,\varepsilon}(\mu,\nu) = \min_{\gamma\in\Gamma(\mu,\nu)} \int \|x-y\|^2 d\gamma(x,y) + \varepsilon D_{KL}(\gamma,\ \mu\otimes\nu),\quad S_\varepsilon(\mu,\nu) = W_{2,\varepsilon}(\mu,\nu) - \frac{1}{2}W_{2,\varepsilon}(\mu,\mu) - \frac{1}{2}W_{2,\varepsilon}(\nu,\nu).$$

We use $W_{2,\varepsilon}$ as a regularized version of the Wasserstein metric to define the divergence, as $W_2$ has undesirable properties when $\mu,\nu$ are empirical approximations of some true density (e.g., samples); we must use the shift of the regularized Wasserstein when defining $S_\varepsilon$ to ensure that $S_\varepsilon(\mu\|\mu)\equiv 0$. Then, this defines a symmetric positive definite distance between two densities. How $W_{2,\varepsilon}$ is calculated is out of scope of this, but one can view, e.g., [[Peyré and Cuturi, 2018](https://arxiv.org/pdf/1803.00567)].

At each annealed posterior $\pi_j = [\pi_{L_j}]^{\beta_j}$, there are four divergences of interest:
- How far $\pi_j$ is from the prior $\pi_\theta$, or $S_\varepsilon(\pi_j,\pi_{\theta})$
- How far $\pi_j$ is from the true posterior $\pi_M = [\pi_{L_M}]^1$, or $S_\varepsilon(\pi_M,\pi_j)$
- How far $S_j^\sharp\eta_j$ is from the current posterior $\pi_j$, or $S_\varepsilon(\pi_j, S_j^\sharp\eta_j)$
- How far $S_j^\sharp\eta_j$ is from the final posterior $\pi_M$, or $S_\varepsilon(\pi_M,S_j^\sharp\eta_j)$

Here we use the convention of $S_\varepsilon(\mu,\nu)$ meaning "measure the distance from $\nu$ to $\mu$" (even though $S_\varepsilon$ is symmetric). By default, we will use $\varepsilon =0.05$
"""

# ╔═╡ 34b314ba-b1b8-4ed2-8a63-2868544b0492
# begin
# 	S_0_pr, S_M_0, S_0_tri0, S_M_tri0, loss_str0 = print_distances(trimap0, temper_beta0, fidelity0, 0)
# 	loss_str0
# end

# ╔═╡ f56f74e5-0e04-4346-994f-1b4817d18d08
pullback_samples(trimap0, fidelity0, 0)

# ╔═╡ 5ba15b51-b350-49c4-af5d-53161ae3f22c
begin
	N_eval1 = 25
	fidelity1 = 1
	pts1_ref = Utils.qmc_points(rng, dim, N_eval1)
	pts1_targ = Inverse(trimap0, zeros(0,N_eval1), pts1_ref)
	logpdf_pts1 = zeros(N_eval1)
	logpdf!(logpdf_pts1, pullback_trimap0, pts1_targ)
	pde_eval_dict1 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval1
		pde_eval = observe(obs_interfaces[fidelity1],pts1_targ[:,j])
		pde_eval_dict1[pts1_targ[:,j]] = (pde_eval,logpdf_pts1[j])
	end
end

# ╔═╡ 54c73e65-5b5b-468c-a824-02bad91fe98e
begin
	temper_beta1 = 0.5
	pts1_final, wts1_final = Utils.multiple_importance_sampling(dim, temper_beta1, obs_noise_var, [ref_distribution, pullback_trimap0], [pde_eval_dict0, pde_eval_dict1])
end

# ╔═╡ ef5f4b76-1222-4d84-8290-285daee67bae
create_quad_plot2d(pts1_final, wts1_final, 1)

# ╔═╡ 7ad25e82-6f64-4b46-8613-c06423fbde4f
begin
	total_order_1 = 5
	L2_1 = 1e-3
	maxiters_1 = 1000
	trimap1,_ = Utils.TrainTransport_UniformRef(total_order_1, pts1_final, wts1_final, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1))
end

# ╔═╡ 479af009-36a9-4a05-9ba7-1a74ab75396e
begin
	trimap1_comp = trimap1 #ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 623ca954-8ab4-43ec-8970-f799c77762ab
create_comparison_plot(pullback_trimap1, temper_beta1, fidelity1, 1)

# ╔═╡ 9cf24957-0938-433c-9b3a-b59595715194
begin
	kl_1_to_1 = Utils.calculate_reverse_KL(pullback_trimap1, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta1, obs_noise_var, target_zero_tol=1e-1)
	kl_1_to_end = Utils.calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=1e-1)
	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_1) = %$kl_1_to_1,\quad\quad D_{KL}(\overline{S}_1^\sharp\eta\|\pi_M) = %$kl_1_to_end$"
end

# ╔═╡ cb5a93ea-cb89-46c5-818f-9023204f9f98
begin
	trimap1_evals = Evaluate(trimap1, fine_grid_mesh_mat)
	trimap1_evals1, trimap1_evals2 = [reshape(rr, length(fine_grid), :) for rr in eachrow(trimap1_evals)]
	reshape(trimap1_evals1, length(fine_grid), :)
	fig_trimap1 = Figure(size=(1000, 500))
	ax_trimap1_1 = Axis(fig_trimap1[1,1], title=L"Action of $S_1^{(1)}$", xlabel=L"\theta_1", ylabel=L"S_1^{(1)}(\theta_1)", aspect=1.)
	lines!(fine_grid, trimap1_evals1[:,1], linewidth=3)
	ax_trimap1_2 = Axis(fig_trimap1[1,2], title=L"Action of $S_1^{(2)}$", xlabel=L"\theta_1", ylabel=L"\theta_2", aspect=1.)
	cf_trimap1_2 = contourf!(fine_grid, fine_grid, trimap1_evals2)
	Colorbar(fig_trimap1[1,3], cf_trimap1_2, label=L"S_1^{(2)}(\theta_1,\theta_2)")
	fig_trimap1
end

# ╔═╡ 5d5e2158-2104-4387-9b14-db674a7a8b63
begin
	S_1_pr, S_M_1, S_1_tri1, S_M_tri1, loss_str1 = print_distances(trimap1, temper_beta1, fidelity1, 1)
	loss_str1
end

# ╔═╡ bee08053-4023-48c9-9350-c64ce7426a29
# @info "" S_M_tri0 S_M_tri1

# ╔═╡ 0ad9fee5-e801-49da-87af-f6de0ef5708c
pullback_samples(trimap1_comp, fidelity1, 1)

# ╔═╡ e8433f66-8b97-4f98-8886-05ceb30f6fab
begin
	N_eval2 = 35
	fidelity2 = 2
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2)
	pts2_targ = Inverse(trimap1_comp, zeros(0,N_eval2), pts2_ref)
	logpdf_pts2 = zeros(N_eval2)
	logpdf!(logpdf_pts2, pullback_trimap1, pts2_targ)
	pde_eval_dict2 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval2
		pde_eval = observe(obs_interfaces[fidelity2],pts2_targ[:,j])
		pde_eval_dict2[pts2_targ[:,j]] = (pde_eval,logpdf_pts2[j])
	end
end

# ╔═╡ 344555dc-81f1-4058-8d1e-67ceb028ca35
begin
	temper_beta2 = 0.75
	pts2_final, wts2_final = Utils.multiple_importance_sampling(dim, temper_beta2, obs_noise_var, [pullback_trimap1], [pde_eval_dict2])
end

# ╔═╡ 4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
create_quad_plot2d(pts2_final, wts2_final, 2)

# ╔═╡ dabbbf28-e5bb-4789-b256-3e47674fbc16
begin
	total_order_2 = 5
	L2_2 = 1e-1
	maxiters_2 = 1000
	trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1_comp, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2))
end;

# ╔═╡ ac671b80-b949-4987-a473-5b9034b0dfcb
begin
	trimap2_comp = ComposedMap([trimap2, trimap1])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 419c401d-fbaf-437a-8331-2d167bea05bd
create_comparison_plot(pullback_trimap2, temper_beta2, fidelity2, 2)

# ╔═╡ 3f9e5dba-49e7-4d38-9489-e6b120a5fb1c
begin
	kl_2_to_2 = Utils.calculate_reverse_KL(pullback_trimap2, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta2, obs_noise_var, target_zero_tol=0.)
	kl_2_to_end = Utils.calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=0.)
	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
end

# ╔═╡ 2ad774c1-324e-4544-be2d-05df06bac5a8
# begin
# 	S_2_pr, S_M_2, S_2_tri2, S_M_tri2, loss_str2 = print_distances(trimap2_comp, temper_beta2, fidelity2, 2)
# 	loss_str2
# end

# ╔═╡ 68465646-fc94-41a6-97ac-c826fea33765
# @info "" S_M_tri0 S_M_tri1 S_M_tri2

# ╔═╡ 325b75fb-f444-4c3d-a034-f39c85e2d51c
# @info "" S_0_tri0/S_0_pr S_1_tri1/S_1_pr S_2_tri2/S_2_pr

# ╔═╡ de09ea81-a94c-4277-b45a-bcabba020a12
pullback_samples(trimap2_comp, fidelity2, 2)

# ╔═╡ 7c84ca3b-e610-4693-85c8-b73b68e36c09
begin
	N_eval3 = 25
	fidelity3 = 3
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3)
	pts3_targ = Inverse(trimap2_comp, zeros(0,N_eval3), pts3_ref)
	logpdf_pts3 = zeros(N_eval3)
	logpdf!(logpdf_pts3, pullback_trimap2, pts3_targ)
	pde_eval_dict3 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval3
		pde_eval = observe(obs_interfaces[fidelity3], pts3_targ[:,j])
		pde_eval_dict3[pts3_targ[:,j]] = (pde_eval, logpdf_pts3[j])
	end
end

# ╔═╡ 159abd79-e653-49c2-8789-f58862e345fa
begin
	temper_beta3 = 0.9
	pts3_final, wts3_final = Utils.multiple_importance_sampling(dim, temper_beta3, obs_noise_var, [pullback_trimap2], [pde_eval_dict3])
	@info "Total evaluations, step 3: $(length(wts3_final))"
end

# ╔═╡ c91b996a-f601-459e-a671-61a0cf857479
create_quad_plot2d(pts3_final, wts3_final, 3)

# ╔═╡ 9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
begin
	total_order_3 = 4
	L2_3 = 1e-1
	maxiters_3 = 250
	trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3))
end;

# ╔═╡ 41b2417b-2a99-426e-80f4-7cdb8dc33449
begin
	trimap3_comp = ComposedMap([trimap3, trimap2_comp])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 84b5e086-001a-4ebd-953f-8f20f2efcb84
create_comparison_plot(pullback_trimap3, temper_beta3, fidelity3, 3)

# ╔═╡ 99334089-148f-4aa3-b003-28a851181b1a
begin
	kl_3_to_3 = Utils.calculate_reverse_KL(pullback_trimap3, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta3, obs_noise_var, target_zero_tol=0.)
	kl_3_to_end = Utils.calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=0.)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
end

# ╔═╡ 04689b9e-6eb6-4f86-8ecd-580899e428ad
# begin
# 	S_3_pr, S_M_3, S_3_tri3, S_M_tri3, loss_str3 = print_distances(trimap3_comp, temper_beta3, fidelity3, 3)
# 	loss_str3
# end

# ╔═╡ 77871589-ec12-4adc-82d2-9ffe899f37eb
pullback_samples(trimap3_comp, fidelity3, 3)

# ╔═╡ a978871a-01e1-40e8-87a8-81800e94a1d9
begin
	N_eval4 = 20
	fidelity4 = 3
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4)
	pts4_targ = Inverse(trimap3_comp, zeros(0,N_eval4), pts4_ref)
	logpdf_pts4 = zeros(N_eval4)
	logpdf!(logpdf_pts4, pullback_trimap3, pts4_targ)
	pde_eval_dict4 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval4
		pde_eval = observe(obs_interfaces[fidelity4], pts4_targ[:,j])
		pde_eval_dict4[pts4_targ[:,j]] = (pde_eval, logpdf_pts4[j])
	end
end

# ╔═╡ c8808050-e0db-421f-acbb-6e4274d2177f
begin
	temper_beta4 = 1.0
	pts4_final, wts4_final = Utils.multiple_importance_sampling(dim, temper_beta4, obs_noise_var, [pullback_trimap2, pullback_trimap3], [pde_eval_dict3, pde_eval_dict4])
	@info "Total evaluations, step 4: $(length(wts4_final))"
end

# ╔═╡ 0a642710-c304-4451-9051-678e2d39b8d1
create_quad_plot2d(pts4_final, wts4_final, 4)

# ╔═╡ ef1813a1-c624-40db-a00d-e1bafa784e08
begin
	total_order_4 = 7
	L2_4 = 1e-3
	maxiters_4 = 2000
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
end

# ╔═╡ 4d009830-5021-40c3-8662-f7e4f3cbddb7
begin
	trimap4_comp = trimap4 #ComposedMap([trimap4, trimap3])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ 042377a0-dfe2-460b-8fd8-8c33121c8e5f
create_comparison_plot(pullback_trimap4, temper_beta4, fidelity4, 4)

# ╔═╡ c726cab8-066d-4b4a-bbce-371148107b2d
begin
	kl_4_to_4 = Utils.calculate_reverse_KL(pullback_trimap4, reference_quad_points[fidelity4], reference_quad_weights[fidelity4], reference_quad_evals[fidelity4], temper_beta4, obs_noise_var)
	kl_4_to_end = Utils.calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_4^\sharp\eta\|\pi_4) = %$kl_4_to_4,\quad\quad D_{KL}(S_4^\sharp\eta\|\pi_M) = %$kl_4_to_end$"
end

# ╔═╡ 050e83af-ea43-4c98-a26f-bae357b146de
# begin
# 	S_4_pr, S_M_4, S_4_tri4, S_M_tri4, loss_str4 = print_distances(trimap4_comp, temper_beta4, fidelity4, 4)
# 	loss_str4
# end

# ╔═╡ 632bc5bb-66fd-45e8-aec5-45f7cdc3792b
pullback_samples(trimap4_comp, fidelity4, 4)

# ╔═╡ 9b80e7ae-fca8-456a-a2dd-5a868422354c
# @info "" S_0_tri0 S_1_tri1 S_2_tri2 S_3_tri3 S_4_tri4

# ╔═╡ f541905f-fe01-429b-acf9-17f54499278d
# @info "" S_M_tri0 S_M_tri1 S_M_tri2 S_M_tri3 S_M_tri4

# ╔═╡ bbd1b05e-7ca6-488e-9929-2003f6589622
@info "" kl_0_to_0 kl_1_to_1 kl_2_to_2 kl_3_to_3 kl_4_to_4

# ╔═╡ 98273f46-13b1-4226-8727-4754accfa6bd
@info "" kl_0_to_end kl_1_to_end kl_2_to_end kl_3_to_end kl_4_to_end

# ╔═╡ 693055bc-07bb-43e3-93cf-70da7b8cdefe
begin
	contourf(fine_grid, fine_grid, exp.(-fine_grid_obs[end]/(2obs_noise_var)), axis=(;xlabel=L"\theta_1",ylabel=L"\theta_2",title=L"True posterior $\pi$"))
end

# ╔═╡ 4872931a-ffd0-4289-ad55-5f62598070ee
begin
	num_evals = length.([pde_eval_dict0, pde_eval_dict1, pde_eval_dict2, pde_eval_dict3, pde_eval_dict4])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ 0f6bacbb-7ce1-4fc1-8712-5006012d85b4
begin
	_r = x->Utils.@sprintf("%.3E",x)
	exp10_str = x->Markdown.parse("``10^{$(round(log10(x),sigdigits=2))}``")
end;

# ╔═╡ c63e23d9-93ac-48cf-abe5-0851e294978a
md"""
| ``j`` |   ``L_j``    |  ``\beta_j``  |  PDE Evals  |    TM Order    |  ``\lambda_j``  |  Opt steps  |
|-------|--------------| ------------- | ----------- | -------------- | --------------- | ----------- |
|   0   |  $fidelity0  | $temper_beta0 |  $N_eval0   | $total_order_0 |      $(exp10_str(L2_0))      | $maxiters_0 |
|   1   |  $fidelity1  | $temper_beta1 |  $N_eval1   | $total_order_1 |      $(exp10_str(L2_1))      | $maxiters_1 |
|   2   |  $fidelity2  | $temper_beta2 |  $N_eval2   | $total_order_2 |      $(exp10_str(L2_2))      | $maxiters_2 |
|   3   |  $fidelity3  | $temper_beta3 |  $N_eval3   | $total_order_3 |      $(exp10_str(L2_3))      | $maxiters_3 |
|   4   |  $fidelity4  | $temper_beta4 |  $N_eval4   | $total_order_4 |      $(exp10_str(L2_4))      | $maxiters_4 |
"""

# ╔═╡ 1dbda751-822e-4b77-801c-04b1ee4b2eab
# md"""
# | ``j`` | ``S_\varepsilon(\pi_j, \pi_\theta)``  |  ``S_\varepsilon(\pi_M, \pi_j)``  |  ``S_\varepsilon(\pi_j, S_j^\sharp\eta_j)``  |  ``S_\varepsilon(\pi_M, S_j^\sharp\eta_j)``  |  ``E_j(S_j^\sharp\eta_j)``  |  ``E_M(S_j^\sharp\eta_j)``  |
# | ----- | ------- | ------ | --------- | --------- | ------------------ | ------------------ |
# |  0    | $(_r(S_0_pr)) | $(_r(S_M_0)) | $(_r(S_0_tri0)) | $(_r(S_M_tri0)) | $(_r(S_0_tri0/S_0_pr)) | $(_r(S_M_tri0/S_4_pr)) |
# |  1    | $(_r(S_1_pr)) | $(_r(S_M_1)) | $(_r(S_1_tri1)) | $(_r(S_M_tri1)) | $(_r(S_1_tri1/S_1_pr)) | $(_r(S_M_tri1/S_4_pr)) |
# |  2    | $(_r(S_2_pr)) | $(_r(S_M_2)) | $(_r(S_2_tri2)) | $(_r(S_M_tri2)) | $(_r(S_2_tri2/S_2_pr)) | $(_r(S_M_tri2/S_4_pr)) |
# |  3    | $(_r(S_3_pr)) | $(_r(S_M_3)) | $(_r(S_3_tri3)) | $(_r(S_M_tri3)) | $(_r(S_3_tri3/S_3_pr)) | $(_r(S_M_tri3/S_4_pr)) |
# |  4    | $(_r(S_4_pr)) | $(_r(S_M_4)) | $(_r(S_4_tri4)) | $(_r(S_M_tri4)) | $(_r(S_4_tri4/S_4_pr)) | $(_r(S_M_tri4/S_4_pr)) |
# """

# ╔═╡ c8d65056-9ffb-46c9-941e-18417f4f0d0d
begin
	quad_true_pts = reference_quad_points[end]
	quad_true_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var)) .* reference_quad_weights[end]
	quad_true_wts ./= sum(quad_true_wts)
	mean_true, cov_true = Utils.weighted_moments(quad_true_pts, quad_true_wts)
	mean_4, cov_4 = Utils.weighted_moments(pts4_final, wts4_final)
end

# ╔═╡ cf4ca9b1-cbb7-4cce-ada7-077db8ef899a

# function get_moments_error(pts, wts, mean_true, cov_true)
#     dim = size(pts,1)
#     prior_mean, prior_cov = fill(0.5,dim), I(dim)/12
#     prior_mean_dist = norm(prior_mean - mean_true)
#     prior_cov_dist = Utils.forstner_dist(prior_cov, cov_true)
#     mu, sigma = Utils.weighted_moments(pts, wts)
#     mu_err = norm(mu - mean_true)
#     mu_err /= prior_mean_dist > 100eps() ? prior_mean_dist : 1.
#     sigma_err = Utils.forstner_dist(sigma, cov_true)
#     sigma_err /= prior_cov_dist > 100eps() ? prior_cov_dist : 1.
#     mu, sigma, mu_err, sigma_err
# end


# ╔═╡ 0cef5dc9-5385-481a-86f0-69b5fa3f5f62
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	function hyperparam_vector(j, prefixes=["fidelity", "temper_beta", "N_eval", "total_order_", "L2_", "maxiters_"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ 78a65061-5754-47a9-9303-1b81162f9101
begin
	pts_final, wts_final = [[@eval(@iteration_value($j,$pre,"_final")) for j in 0:4] for pre in ("pts","wts")]
	moments_errors = [Utils.get_moments_error(quad..., mean_true, cov_true) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ 2a31cc06-05b6-4992-9637-d25db84c5f05
begin
	length_scale = 5e-2
	sqe_kernel = Utils.SquaredExponentialKernel(;length_scale)
	mat_kernel = Utils.MaternKernel(;length_scale)
	sqe_mmd, mat_mmd = [(pts,wts)->Utils.mmd(k, pts, wts, reference_quad_points[end], quad_true_wts) for k in [sqe_kernel, mat_kernel]]
	sqe_prior, mat_prior = [k_mmd(reference_quad_points[1], reference_quad_weights[1]) for k_mmd in [sqe_mmd, mat_mmd]]
	@progress sqe_mmds = [sqe_mmd(pullback_quads[j-1], reference_quad_weights[1]) for j in 1:length(pullback_quads)]
	@progress mat_mmds = [mat_mmd(pullback_quads[j-1], reference_quad_weights[1]) for j in 1:length(pullback_quads)]
end

# ╔═╡ 1ad3a902-deea-4c91-8031-f17f346678b0
rel_sqe_mmd, rel_mat_mmd = sqe_mmds / sqe_prior, mat_mmds / mat_prior

# ╔═╡ 7f71dc43-c794-47c2-9b9e-893c667096f9
begin
	error_table, fig_errors = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
	fig_errors
end

# ╔═╡ 5ebc06fe-32ef-4512-be57-0bb9372a7b96
Utils.print_markdown_table(error_table)

# ╔═╡ 53ba2c08-9096-4426-ba26-8409ea4d72cd
Utils.print_latex_table(error_table)

# ╔═╡ e9d5c7f7-b3ae-4f06-a984-60c91908dfc5
begin
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", "PDE evals", "TM Order", raw"$\lambda_j$", "Opt. steps"],
		values=reduce(vcat, hyperparam_vector(k)' for k in 0:4)
	)
	Utils.print_latex_table(hyperparam_table)
end

# ╔═╡ 52687e66-a231-4a98-85ef-068415bd07a2
md"""
### Create $S_0$
Use the quadrature rule to minimize

```math
\begin{align*}
\mathcal{L}_0[S_0] &= D_{KL}(\pi_0\|S_0^\sharp\eta)\\
&= \int \log\frac{\pi_0}{S_0^\sharp\eta}\ d\pi_0\\
&= C_0 - \int \log S_0^\sharp\eta(\theta)\ \pi_0^{\mathbf{y}}(\theta)\ d\eta(\theta)\\
&\sim -\int [\log\eta(S_0(\theta))+\log|\nabla S_0(\theta)|]\pi_0^{\mathbf{y}^*}(\theta)\ d\eta(\theta) \\
\widetilde{\mathcal{L}}_0(\mathbf{c}_0) &= -\sum_{k=1}^{N_0} \log|\nabla S_0(\theta_0^{(k)};\mathbf{c}_0)|w_0^{(k),\mathbf{y}^*},
\end{align*}
```

The last expression reflects the facts that 1) $\log\eta\equiv 0$, 2) we use the discretization of the integral given by the adaptive quadrature, 3) we use a finite-dimensional representation of $S_0$ parameterized by $\mathbf{c}_0\in\mathbb{R}^{T_0}$, and 4) $w_0^{(k),\mathbf{y}^*}\propto w_0^{(k)}\pi_0^{\mathbf{y}^*}$

The actual minimization procedure is given by

```math
\mathbf{c}_0 = \arg\min_{\mathbf{c}\in\mathbb{R}^{T_0}}\widetilde{L}_0(\mathbf{c}) + \sum_{\ell=1}^{T_0} (\lambda(\|\vec{\alpha}_\ell\|_1)c_\ell)^2,
```
where we include a squared penalization on the coefficients $\mathbf{c}_0$ according to the ``complexity'' of the basis function they represent. Here $\lambda$ is a constant. Since the quadrature rule is relatively small, we use a fairly small approximation class for $S_0$ as a total-order 3 map. That means, in two dimensions, any polynomial $f_{\vec{\alpha}}(\theta_1,\theta_2) = \theta_1^{\alpha_1}\theta_2^{\alpha_2}$ within the map parameterization must have that $\alpha_1+\alpha_2\leq 3$.
"""

# ╔═╡ 4bf0ff98-c4b4-42e1-bc1d-0b119f392178
md"""
### Plot $S_0^\sharp\eta$
Below, we see seemingly unimpressive results. However, using the tempering, the point is to _reduce future iterations_. While the pullback density is technically incorrect, it concentrates on the correct region of the domain, making the following quadrature rules increasingly competent.
"""

# ╔═╡ aacb85f8-eb52-4c97-af7e-8e7656f0316c
# begin
# 	kl_0_to_0 = calculate_reverse_KL(pullback_trimap0_adapt, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta, obs_noise_var)
# 	kl_0_to_end = calculate_reverse_KL(pullback_trimap0_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
# end

# ╔═╡ 537dba0f-13b1-4fc7-8797-65c6de2f743a
md"""
## Level 1
Now we try to adaptively create a quadrature rule $\{(z^{(k)}_1,w^{(k)}_1)\}$ to integrate the first importance density ratio

```math
\int f_1(\theta)\ d\overline{S}_0^\sharp\eta\approx \sum_{k=1}^{N_1} f_1(\theta_1^{(k)})w^{(k)}_1,\quad \theta_1^{(k)} = \overline{S}_0^{-1}(z_1^{(k)}),\quad f_1(\theta) = \frac{\pi_1}{\overline{S}_0^\sharp\eta(\theta)} = \frac{\exp(-\frac{1}{2\sigma^2}\|\mathcal{G}_1(\theta) - \mathbf{y}^*\|^2)\eta(\theta)}{\eta(\overline{S}_0(\theta))|\nabla \overline{S}_0(\theta)|}
```
In this scenario, we have $\overline{S}_0\equiv S_0$ supposed to represent the composition of previous maps; this will make the extension to the next level very clear.

We set the tolerance closer to zero now that we think that the area of concentration is found.
"""

# ╔═╡ e91e4025-77ec-4b5e-887e-f3742735c732
# md"""
# ### Composed loss:
# We use reference distribution $\eta_1 = S_0^\sharp\eta$. Then our loss function becomes
# ```math
# \begin{align*}
# \mathcal{L}_1[S_1] &= \int\log\frac{\pi_1}{S_1^\sharp\eta_1}\ d\pi_1\\
# &= C - \int \log[S^\sharp_1 \eta_1]\ d\pi_1\\
# &= C - \int \log[\eta_1(S_1(x))]+\log|\nabla S_1|\ d\pi_1\\
# &= C - \int \log[\overline{S}_0^\sharp\eta](S_1(x)) + \log|\nabla S_1|\ d\pi_1\\
# &= C - \int \log\eta(\overline{S}_0(S_1(x))) + \log|\nabla S_0(S_1(x))| + \log|\nabla S_1(x)|\ d\pi_1\\
# &\sim -\int \left[\log|\nabla \overline{S}_0(S_1(x))| + \log|\nabla S_1(x)|\right]\ \frac{\pi^{\mathbf{y}}_1(x)}{\overline{S}_0^\sharp\eta(x)}\ d\overline{S}_0^\sharp\eta(x),
# \end{align*}
# ```
# where the last step ignores the constant $C$ and notes that $\log\eta(\cdot)\equiv 0$. Then, if $S_j$ is parameterized by the vector $\mathbf{c}_j\in\mathbb{R}^{T_j}$, we get
# ```math
# \nabla_{\mathbf{c}_1} \mathcal{L}_1[S_1] = -\int\nabla_{\mathbf{c}_1}(\log|\nabla \overline{S}_0(S_1(x;\mathbf{c}_1)) + \log|\nabla S_1(x;\mathbf{c}_1)|)\ \frac{\pi^{\mathbf{y}}_1(x)}{\overline{S}_0(\cdot)^\sharp\eta(x)}\ d\overline{S}_0(\cdot)^\sharp\eta(x)
# ```

# The trick here is calculating
# ```math
# \nabla_{\mathbf{c}_1} \log|\nabla \overline{S}_0(S_1(x;\mathbf{c}_1))| = \Big[\nabla_1 \log|\nabla \overline{S}_0(t)|\Big]^\top_{t=S_1(x;\mathbf{c}_1)}\nabla_2 S_1(x;\mathbf{c}_1),
# ```
# where $\nabla_1\log|\nabla \overline{S}_0(\cdot)|:\mathbb{R}^d\to\mathbb{R}^d$ and $\nabla_2 S_1(\cdot;\mathbf{c}_1):\mathbb{R}^d\to\mathbb{R}^{d\times T_1}$

# The discretization and penalization is similar to finding $\mathbf{c}_0$.
# """

# ╔═╡ Cell order:
# ╟─9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
# ╟─10024cae-208d-4f82-805c-57dfa7c02394
# ╠═114e666a-42fe-4aff-89aa-64ec6ca28b71
# ╠═722ac585-5bac-4194-8677-534be9b914bc
# ╟─06e468f2-0d57-4528-b567-3ce0e48f7d67
# ╠═605d4221-3fe1-4e6a-9ab3-5b8f2970194e
# ╠═44ac39ea-213f-4283-ab88-1a8967f4d507
# ╟─c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╟─3efe2ea4-fc2f-4da4-8b80-d6bac6142b2c
# ╟─5c706bdf-f03d-433a-83c7-d61da8fc9d98
# ╟─d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╟─af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╟─7f85d410-223b-43ea-88e1-bb71be855143
# ╟─c057d2b6-6792-4d39-b663-58f0216fa819
# ╠═6b5d27e3-3b36-4955-ae1b-da69442fa285
# ╠═14cc76ab-3aee-4430-96e9-7543a7d87667
# ╟─65903c87-a609-4aaa-ba74-f2b8b721dce1
# ╟─a3202323-c805-40fd-bb73-0e5856a30d90
# ╠═23c83de1-6166-40f6-b43c-7a34a09bbc24
# ╠═34d57ee4-2e6d-498c-929e-8fd30d334c68
# ╟─3aabd722-a04f-4089-a9b8-ec06180a1120
# ╠═fda76597-8902-4a0c-9698-9ba2c86529ab
# ╠═5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
# ╟─3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
# ╟─131f4954-9433-4929-8010-713ded498180
# ╟─22cb6dec-4044-4a28-be7b-dc391efb0971
# ╟─34b314ba-b1b8-4ed2-8a63-2868544b0492
# ╠═f56f74e5-0e04-4346-994f-1b4817d18d08
# ╠═5ba15b51-b350-49c4-af5d-53161ae3f22c
# ╠═54c73e65-5b5b-468c-a824-02bad91fe98e
# ╟─ef5f4b76-1222-4d84-8290-285daee67bae
# ╠═7ad25e82-6f64-4b46-8613-c06423fbde4f
# ╠═479af009-36a9-4a05-9ba7-1a74ab75396e
# ╟─623ca954-8ab4-43ec-8970-f799c77762ab
# ╟─9cf24957-0938-433c-9b3a-b59595715194
# ╟─cb5a93ea-cb89-46c5-818f-9023204f9f98
# ╟─5d5e2158-2104-4387-9b14-db674a7a8b63
# ╠═bee08053-4023-48c9-9350-c64ce7426a29
# ╟─0ad9fee5-e801-49da-87af-f6de0ef5708c
# ╠═e8433f66-8b97-4f98-8886-05ceb30f6fab
# ╠═344555dc-81f1-4058-8d1e-67ceb028ca35
# ╟─4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
# ╠═dabbbf28-e5bb-4789-b256-3e47674fbc16
# ╠═ac671b80-b949-4987-a473-5b9034b0dfcb
# ╟─419c401d-fbaf-437a-8331-2d167bea05bd
# ╟─3f9e5dba-49e7-4d38-9489-e6b120a5fb1c
# ╠═2ad774c1-324e-4544-be2d-05df06bac5a8
# ╠═68465646-fc94-41a6-97ac-c826fea33765
# ╠═325b75fb-f444-4c3d-a034-f39c85e2d51c
# ╟─de09ea81-a94c-4277-b45a-bcabba020a12
# ╠═7c84ca3b-e610-4693-85c8-b73b68e36c09
# ╠═159abd79-e653-49c2-8789-f58862e345fa
# ╟─c91b996a-f601-459e-a671-61a0cf857479
# ╠═9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
# ╠═41b2417b-2a99-426e-80f4-7cdb8dc33449
# ╟─84b5e086-001a-4ebd-953f-8f20f2efcb84
# ╟─99334089-148f-4aa3-b003-28a851181b1a
# ╠═04689b9e-6eb6-4f86-8ecd-580899e428ad
# ╟─77871589-ec12-4adc-82d2-9ffe899f37eb
# ╠═a978871a-01e1-40e8-87a8-81800e94a1d9
# ╠═c8808050-e0db-421f-acbb-6e4274d2177f
# ╟─0a642710-c304-4451-9051-678e2d39b8d1
# ╠═ef1813a1-c624-40db-a00d-e1bafa784e08
# ╠═4d009830-5021-40c3-8662-f7e4f3cbddb7
# ╟─042377a0-dfe2-460b-8fd8-8c33121c8e5f
# ╟─c726cab8-066d-4b4a-bbce-371148107b2d
# ╟─050e83af-ea43-4c98-a26f-bae357b146de
# ╟─632bc5bb-66fd-45e8-aec5-45f7cdc3792b
# ╠═9b80e7ae-fca8-456a-a2dd-5a868422354c
# ╠═f541905f-fe01-429b-acf9-17f54499278d
# ╠═bbd1b05e-7ca6-488e-9929-2003f6589622
# ╠═98273f46-13b1-4226-8727-4754accfa6bd
# ╟─693055bc-07bb-43e3-93cf-70da7b8cdefe
# ╟─4872931a-ffd0-4289-ad55-5f62598070ee
# ╟─0f6bacbb-7ce1-4fc1-8712-5006012d85b4
# ╟─c63e23d9-93ac-48cf-abe5-0851e294978a
# ╟─1dbda751-822e-4b77-801c-04b1ee4b2eab
# ╠═c8d65056-9ffb-46c9-941e-18417f4f0d0d
# ╟─cf4ca9b1-cbb7-4cce-ada7-077db8ef899a
# ╠═0cef5dc9-5385-481a-86f0-69b5fa3f5f62
# ╠═78a65061-5754-47a9-9303-1b81162f9101
# ╠═2a31cc06-05b6-4992-9637-d25db84c5f05
# ╠═1ad3a902-deea-4c91-8031-f17f346678b0
# ╠═7f71dc43-c794-47c2-9b9e-893c667096f9
# ╠═5ebc06fe-32ef-4512-be57-0bb9372a7b96
# ╠═53ba2c08-9096-4426-ba26-8409ea4d72cd
# ╠═e9d5c7f7-b3ae-4f06-a984-60c91908dfc5
# ╟─52687e66-a231-4a98-85ef-068415bd07a2
# ╟─4bf0ff98-c4b4-42e1-bc1d-0b119f392178
# ╟─aacb85f8-eb52-4c97-af7e-8e7656f0316c
# ╟─537dba0f-13b1-4fc7-8797-65c6de2f743a
# ╟─e91e4025-77ec-4b5e-887e-f3742735c732
