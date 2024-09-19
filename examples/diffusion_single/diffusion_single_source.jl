### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ 114e666a-42fe-4aff-89aa-64ec6ca28b71
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2, SparseQuadrature; import MultiIndexing

# ╔═╡ 8da63a30-82a8-434a-b690-bc88b7d5558e
include("../utils.jl")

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
</style>
"""

# ╔═╡ 722ac585-5bac-4194-8677-534be9b914bc
begin
	rng = Xoshiro(2840284)
	img_prefix = "/root/figs/diffusion_single/"
	serial_prefix = joinpath(img_prefix,"serial/")
end

# ╔═╡ 7d57ea04-3918-40a5-812d-3366e5a2b01c
function saveFigure(fname::AbstractString, figure)
	save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
end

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
	use_serialized = true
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
	md"### Create the reference quadrature for calculating KL divergence"
end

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
	function create_mset_plot(mset, level::Int)
		maxIndices = mset.maxDegrees .+ 1
		mset_vis = fill(NaN, maxIndices...)
		for (j, midx) in enumerate(mset)
			mset_vis[(midx .+ 1)...] = j
		end
		fig = Figure(size=(600,500))
		ax = Axis(fig[1,1], aspect=1., title=L"Multi-index set for $\ell(%$level)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
		hm = heatmap!(0:maxIndices[1]-1, 0:maxIndices[2]-1, mset_vis)
		hidedecorations!(ax,label=false,ticklabels=false)
		Colorbar(fig[1,2], hm, label=L"k", labelrotation=0, labelsize=16)
		saveFigure("mset_vis$level", fig)
		fig
	end
	function create_quad_fig(pts, wts, level::Int, markerscale=30)
		fig = Figure(size=(600,500))
		ax = Axis(fig[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(%$level)$", aspect=1.)
		sc = scatter!(pts, color=wts, markersize=markerscale*sqrt.(abs.(wts)/maximum(abs.(wts))))
		Colorbar(fig[1,2], sc)
		saveFigure("quad$level", fig)
		fig
	end
	function create_comparison_plot(grid1d, grid_mesh, pullback_dist, temper_beta, grid_obs, noise_var, level)
		pullback_logpdf = zeros(size(grid_mesh,2))
		logpdf!(pullback_logpdf, pullback_dist, grid_mesh)
		pullback_logpdf = reshape(pullback_logpdf, length(grid1d), :)
		log_true = -temper_beta*grid_obs/(2noise_var)
	
		fig = Figure(size=(1400,500))
		default_kwargs = (;aspect=1., limits = (0.,1.,0.,1.), xlabel = L"\theta_1")
		ax1 = Axis(fig[1,1], title=L"\overline{S}_%$level^\sharp\eta", ylabel=L"\theta_2"; default_kwargs...)
		ax2 = Axis(fig[1,2], title=L"\pi_%$level"; default_kwargs...)
		ax_logratio = Axis(fig[1,3], title=L"\log\pi_%$level - \log\overline{S}_%$level^\sharp\eta"; default_kwargs...)
		contourf!(ax1, grid1d, grid1d, exp.(pullback_logpdf))
		contourf!(ax2, grid1d, grid1d, exp.(log_true))
		contourf!(ax_logratio, grid1d, grid1d, log_true - pullback_logpdf)
		saveFigure("pullback$level", fig)
		fig
	end
	md"### Add assorted plotting functions"
end

# ╔═╡ bbeaa96d-0a03-44ee-9992-a8dff7dc05aa
function create_integral_fcn(temper_beta, obs_interface, prev_trimap, prev_trimap_pullback)
	x -> begin
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(prev_trimap, prefix, x_mat)
		log_likelihood = -temper_beta*observe(obs_interface, pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, prev_trimap_pullback, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
end

# ╔═╡ 6b5d27e3-3b36-4955-ae1b-da69442fa285
optimizer = Utils.Nesterov()

# ╔═╡ 65903c87-a609-4aaa-ba74-f2b8b721dce1
md"## Level 0"

# ╔═╡ a3202323-c805-40fd-bb73-0e5856a30d90
md"""
### Perform adaptive quadrature on $\ell(0)$
Create points and weights $\{(\theta^{(j)}_0, w^{(j)}_0)\}$ that accurately estimate

```math
	\int f_0(\theta)\ d\eta(\theta) \approx \sum_{k=1}^{N_0} f_0(\theta^{(k)}_0)w^{(k)}_0,\quad f_0(\theta) = \pi^{\mathbf{y}^*}_0(\theta) = \exp\left[-\frac{\beta_0}{2\sigma^2}\|\mathcal{G}(\theta) - \mathbf{y}^*\|^2\right],
```
where $\beta_0$ is a tempering parameter, $\mathcal{G}$ is the forward operator, and $\mathbf{y}^*$ is the observation of the forward operator at the sensor locations.
"""

# ╔═╡ dbdf4ace-6704-4406-a1d9-a2bcae4f5fb2
# begin
# 	temper_beta=0.2
# 	tol0 = 1e-6
# 	function integral_fcn0(x)
# 		-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var)
# 	end
# 	mset0 = MultiIndexing.CreateTotalOrder(dim, 5)
# 	asg0 = AdaptiveSparseGrid(mset0, leja01_open_nested, tol=tol0)
# 	result0, eval_dict0, final_pts0, final_wts0 = adaptiveIntegrate!(asg0, integral_fcn0, verbose=true)
# 	@info "" length(eval_dict0)
# end

# ╔═╡ 4c0cdc57-1e20-4f7d-9d79-6ede363d0194
begin
	temper_beta0 = 0.25
	N_eval0 = 25
	function integral_fcn0(x)
		likelihood = -temper_beta0*observe(obs_interfaces[1], collect(x))/(2obs_noise_var)
		exp(likelihood)
	end
end

# ╔═╡ 23c83de1-6166-40f6-b43c-7a34a09bbc24
begin
	pts0 = Utils.qmc_points(rng, dim, N_eval0, false)
	eval_dict0 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts0,2)
		eval_dict0[pts0[:,j]] = integral_fcn0(pts0[:,j])
	end
	wts0_final = [eval_dict0[pts0[:,j]] for j in axes(pts0,2)]
	wts0_final ./= sum(wts0_final)
	pts0_final = pts0

	@info "Total evaluations, step 0: $(length(eval_dict0))"
end

# ╔═╡ 3aabd722-a04f-4089-a9b8-ec06180a1120
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ fda76597-8902-4a0c-9698-9ba2c86529ab
begin
	total_order_0 = 4
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=100, solver=optimizer, L2_penalty=Returns(1e-1))
end;

# ╔═╡ 5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)

# ╔═╡ 3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap0, temper_beta0, fine_grid_obs[1], obs_noise_var, 0)

# ╔═╡ 131f4954-9433-4929-8010-713ded498180
begin
	kl_0_to_0 = calculate_reverse_KL(pullback_trimap0, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta0, obs_noise_var)
	kl_0_to_end = calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
end

# ╔═╡ 5ba15b51-b350-49c4-af5d-53161ae3f22c
begin
	tol1 = 1e-6
	temper_beta1 = 0.5
	N_eval1 = 20
	integral_fcn1 = create_integral_fcn(temper_beta1, obs_interfaces[1], trimap0, pullback_trimap0)
end

# ╔═╡ ea03c974-5062-40d4-9ec1-202d5e8cca87
begin
	Random.seed!(rng, 28402834) # TODO: Remove. Just need reproducibility for now
	
	pts1 = Utils.qmc_points(rng, dim, N_eval1, false)
	eval_dict1 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts1,2)
		eval_dict1[pts1[:,j]] = integral_fcn1(pts1[:,j])
	end
	wts1_final = [eval_dict1[pts1[:,j]] for j in axes(pts1,2)]
	wts1_final ./= sum(wts1_final)
	pts1_final = Inverse(trimap0, zeros(0, N_eval1), pts1)
	
	@info "Level 1 total evaluations: $(length(eval_dict1))"
end

# ╔═╡ ef5f4b76-1222-4d84-8290-285daee67bae
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ 7ad25e82-6f64-4b46-8613-c06423fbde4f
begin
	total_order_1 = 4
	trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=100, solver=optimizer, L2_penalty=Returns(1e-3))
end

# ╔═╡ 479af009-36a9-4a05-9ba7-1a74ab75396e
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 623ca954-8ab4-43ec-8970-f799c77762ab
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap1, temper_beta1, fine_grid_obs[1], obs_noise_var, 1)

# ╔═╡ 9cf24957-0938-433c-9b3a-b59595715194
begin
	kl_1_to_1 = calculate_reverse_KL(pullback_trimap1, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta1, obs_noise_var, target_zero_tol=1e-1)
	kl_1_to_end = calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=1e-1)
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

# ╔═╡ 9a8d0c3b-96fb-4557-b718-76f5a77d1e86
begin
	N_eval2 = 50
	temper_beta2 = 0.75
	Random.seed!(rng, 2948204) #TODO: Remove, just needed for now
	integral_fcn2 = create_integral_fcn(temper_beta2, obs_interfaces[2], trimap1_comp, pullback_trimap1)
	
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2, false)
	pts2_ref = pts2_ref[:, map(j->all(abs.(pts2_ref[:,j] .- 0.5) .< 0.5-10eps()), axes(pts2_ref,2))]
	N_eval2 = size(pts2_ref,2)
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_ref,2)
		eval_dict2[pts2_ref[:,j]] = integral_fcn2(pts2_ref[:,j])
	end

	wts2_final = [eval_dict2[pts2_ref[:,j]] for j in axes(pts2_ref,2)]
	wts2_final ./= sum(wts2_final)
	pts2_final = Inverse(trimap1_comp, zeros(0, N_eval2), pts2_ref)

	@info "Level 2 total evaluations: $(length(eval_dict2))"
end

# ╔═╡ 4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ dabbbf28-e5bb-4789-b256-3e47674fbc16
begin
	total_order_2 = 5
	trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1_comp, maxiters=100, solver=optimizer, L2_penalty=Returns(1e-5))
end;

# ╔═╡ ac671b80-b949-4987-a473-5b9034b0dfcb
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 419c401d-fbaf-437a-8331-2d167bea05bd
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap2, temper_beta2, fine_grid_obs[2], obs_noise_var, 2)

# ╔═╡ 3f9e5dba-49e7-4d38-9489-e6b120a5fb1c
begin
	kl_2_to_2 = calculate_reverse_KL(pullback_trimap2, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta2, obs_noise_var, target_zero_tol=Inf)
	kl_2_to_end = calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
end

# ╔═╡ ae2ef2f3-1147-4857-bcfe-47b75028768d
function leja01_open_nested_new(level)
	leja01_open(level+1+(level>0)*4)
end

# ╔═╡ 7c9c74ec-7584-4f0c-b868-a424757923a9
# begin
# 	tol3 = 1e-7
# 	N_eval3 = 200
# 	temper_beta3 = 1.0
# 	integral_fcn3 = create_integral_fcn(temper_beta3, obs_interfaces[3], trimap2_comp, pullback_trimap2)
# 	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
# 	asg3 = AdaptiveSparseGrid(mset3, gausspatterson01_nested, tol=tol3, max_fcn_evals=N_eval3)
# 	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
# 	@info "" length(eval_dict3)
# end

# ╔═╡ de09ea81-a94c-4277-b45a-bcabba020a12
# begin
# 	wts3_adapt = [exp(eval_dict3[final_pts3_ref[:,j]])*final_wts3_ref[j] for j in axes(final_pts3_ref,2)]
# 	wts3_adapt /= sum(wts3_adapt)
# 	pts3_adapt = Inverse(trimap2_comp, zeros(0, length(eval_dict3)), final_pts3_ref)
# end;

# ╔═╡ d0b11e46-7db8-4b00-a49a-75431a669756
begin
	N_eval3 = 100
	temper_beta3 = 1.
	Random.seed!(rng, 2854917392) #TODO: Remove, just needed for now
	integral_fcn3 = create_integral_fcn(temper_beta3, obs_interfaces[3], trimap2_comp, pullback_trimap2)
	
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3, false)
	eval_dict3 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts3_ref,2)
		eval_dict3[pts3_ref[:,j]] = integral_fcn3(pts3_ref[:,j])
	end

	wts3_final = [eval_dict3[pts3_ref[:,j]] for j in axes(pts3_ref,2)]
	wts3_final ./= sum(wts3_final)
	pts3_final = Inverse(trimap2_comp, zeros(0, N_eval3), pts3_ref)

	@info "Level 2 total evaluations: $(length(eval_dict3))"
end

# ╔═╡ c91b996a-f601-459e-a671-61a0cf857479
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ 9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
begin
	total_order_3 = 7
	trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=100, solver=optimizer, L2_penalty=Returns(0.))
end;

# ╔═╡ 41b2417b-2a99-426e-80f4-7cdb8dc33449
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 84b5e086-001a-4ebd-953f-8f20f2efcb84
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap3, temper_beta3, fine_grid_obs[3], obs_noise_var, 3)

# ╔═╡ 99334089-148f-4aa3-b003-28a851181b1a
begin
	kl_3_to_3 = calculate_reverse_KL(pullback_trimap3, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta3, obs_noise_var, target_zero_tol=Inf)
	kl_3_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
end

# ╔═╡ 318f8409-9ac0-4989-ae61-a9649f07517f
N_pullback3 = 2000; samples_pullback3 = Inverse(trimap3_comp, zeros(0, N_pullback3), rand(rng, dim, N_pullback3))

# ╔═╡ 6c6227eb-3717-44e0-b415-03716f1d4b6b
scatter(samples_pullback3, color=(:black, 0.1), markersize=14, axis=(;aspect=1.,limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Samples of pullback $\overline{S}_3^\sharp\eta$"), figure=(;size=(500,500)))

# ╔═╡ eaaddd88-fe1d-4c70-9995-51eea31a8ac7
mean(x->x.^2, samples_pullback3, dims=2)[:], (pts3_final.^2)*wts3_final, ref_mean

# ╔═╡ 4872931a-ffd0-4289-ad55-5f62598070ee
begin
	num_evals = length.([eval_dict0, eval_dict1, eval_dict2, eval_dict3])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ f368576f-86e5-4b7b-90b6-c77719329c1a
md"""### Visualizing the adapted quadrature's multi-index set

The color roughly corresponds to which step of the adaptive quadrature the multi-index was added in"""

# ╔═╡ 35421772-751f-4d29-869a-d7f0ddf86638
begin
	maxIndices0 = mset0.maxDegrees .+ 1
	mset_vis0 = fill(NaN, maxIndices0...)
	for (j, midx) in enumerate(mset0)
		mset_vis0[(midx .+ 1)...] = j
	end
	fig_mset0 = Figure(size=(600,500))
	ax_mset0 = Axis(fig_mset0[1,1], aspect=1., title=L"Multi-index set for $\ell(0)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
	hm_mset0 = heatmap!(0:maxIndices0[1]-1, 0:maxIndices0[2]-1, mset_vis0)
	hidedecorations!(ax_mset0,label=false,ticklabels=false)
	Colorbar(fig_mset0[1,2], hm_mset0, label=L"k", labelrotation=0, labelsize=16)
	saveFigure("mset_vis0", fig_mset0)
	fig_mset0
end

# ╔═╡ a21d0607-abdc-457a-9cfe-8656c7854f67
md"""
### Adjust the points and weights according to ESS
A common metric in importance sampling (and other techniques like MCMC) is calculating the Effective Sample Size (ESS). For weighted samples $\{(z^{(k)},w^{(k)})\}_{k=1}^N$ where $\sum_{k=1}^N w^{(k)} \equiv 1$, this is defined as

```math
\mathrm{ESS}[\mathbf{w}] = \frac{1}{\|\mathbf{w}\|_2^2}
```
where $\|\cdot\|_2$ is the Euclidean norm. In sampling, this is ideally 1. However, this may not be the case in quadrature rules; for instance, one can see empirically the a one-dimensional Gauss-Legendre quadrature rule tends toward 81.46...

As a diagnostic for "outliers" in the quadrature scheme, we sort the quadrature rule such that $|w^{(k)}| > |w^{(k+1)}|$ for all $k=1,\ldots,N-1$. Then, we calculate $\widetilde{E}_k = \mathrm{ESS}[\mathbf{w}_{1:k}]$ as the ESS for the largest $k$ weights. Then, we calculate $E_k = \widetilde{E}_k/E_N$ as the effective sample size for the first $k$ weights relative to using the entire quadrature rule. Finally, we define a $\varepsilon_{\mathrm{ESS}}$ and take the smallest $N_{\mathrm{ESS}}\leq N$ such that $|1-E_{N_{\mathrm{ESS}}}|<\varepsilon_{\mathrm{ESS}}$. Define a new quadrature rule as the $N_{\mathrm{ESS}}$ points and weights with largest weight (note that any negative weights are squares, so this is just about magnitude).
"""

# ╔═╡ 2169a9ee-8894-4793-a6e1-1d4e1f403973
begin
	wts0_adapt = [exp(eval_dict0[final_pts0[:,j]])*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt = final_pts0
	# pts0_adapt, wts0_adapt = Utils.quadratureESSThresh(final_pts0, wts0_adapt)
end;

# ╔═╡ 4d88b7f1-7a7e-4ba8-a2a6-a77b899da795
md"The remaining points and weights are shown below"

# ╔═╡ da926f8f-0498-47a1-982d-e0d72033c132
begin
	fig_0_quad_adapt = Figure(size=(600,500))
	ax_0_quad_adapt = Axis(fig_0_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(0)$", aspect=1.)
	sc_0_quad_adapt = scatter!(pts0_adapt, color=wts0_adapt, markersize=30sqrt.(abs.(wts0_adapt)/maximum(abs.(wts0_adapt))))
	Colorbar(fig_0_quad_adapt[1,2], sc_0_quad_adapt)
	saveFigure("quad0_adaptive", fig_0_quad_adapt)
	fig_0_quad_adapt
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

# ╔═╡ 9670e222-929b-48e7-8f7e-068614197ef8
# begin
# 	total_order_0 = 3
# 	trimap0_adapt,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=500, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1))
# end;

# ╔═╡ a8e6e05e-3b92-42bb-80ee-6007500c4641
pullback_trimap0_adapt = Utils.PullbackDistribution(trimap0_adapt, ref_distribution)

# ╔═╡ 4bf0ff98-c4b4-42e1-bc1d-0b119f392178
md"""
### Plot $S_0^\sharp\eta$
Below, we see seemingly unimpressive results. However, using the tempering, the point is to _reduce future iterations_. While the pullback density is technically incorrect, it concentrates on the correct region of the domain, making the following quadrature rules increasingly competent.
"""

# ╔═╡ a2fc8d73-73cb-4db9-9e74-9d46497ef7d4
begin
	pullback_logpdf0_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf0_adapt, pullback_trimap0_adapt, fine_grid_mesh_mat)
	pullback_logpdf0_adapt = reshape(pullback_logpdf0_adapt, length(fine_grid),:)
	log_true0 = -temper_beta*fine_grid_obs[1]/(2obs_noise_var)
	
	fig_adapt0 = Figure(size=(1400,500))
	ax_adapt01 = Axis(fig_adapt0[1,1], title=L"\overline{S}_0^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt02 = Axis(fig_adapt0[1,2], title=L"\pi_0", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt_ratio0 = Axis(fig_adapt0[1,3], title=L"\log\pi_0 - \log\overline{S}_0^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	contourf!(ax_adapt01, fine_grid, fine_grid, exp.(pullback_logpdf0_adapt))
	contourf!(ax_adapt02, fine_grid, fine_grid, exp.(log_true0))
	contourf!(ax_adapt_ratio0, fine_grid, fine_grid, log_true0 - pullback_logpdf0_adapt)
	saveFigure("adapted_pullback0", fig_adapt0)
	fig_adapt0
end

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

# ╔═╡ d1dc3c42-e44d-4cc5-848f-d1067e01e762
# begin
# 	tol1 = 1e-3
# 	function integral_fcn1(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap0_adapt, prefix, x_mat)
# 		log_likelihood = -observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
# 		log_pullback = [0.]
# 		# if exp(log_likelihood) < density_floor1
# 		# 	return 0.
# 		# end
# 		Distributions.logpdf!(log_pullback, pullback_trimap0_adapt, pullback_x)
# 		log_likelihood - log_pullback[]
# 	end
# 	mset1 = MultiIndexing.CreateTotalOrder(dim, 5)
# 	asg1 = AdaptiveSparseGrid(mset1, leja01_open_nested, tol=tol1)
# 	result1, eval_dict1, final_pts1_ref, final_wts1_ref = adaptiveIntegrate!(asg1, integral_fcn1, verbose=true)
# 	@info "" length(eval_dict1)
# end

# ╔═╡ 1ca4db81-1bac-4663-abfe-ebff574d506e
begin
	maxIndices1 = mset1.maxDegrees .+ 1
	mset_vis1 = fill(NaN, maxIndices1...)
	for (j, midx) in enumerate(mset1)
		mset_vis1[(midx .+ 1)...] = j
	end
	fig_mset1 = Figure(size=(600,500))
	ax_mset1 = Axis(fig_mset1[1,1], aspect=1., title=L"Multi-index set for $\ell(1)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
	hm_mset1 = heatmap!(0:maxIndices1[1]-1, 0:maxIndices1[2]-1, mset_vis1)
	hidedecorations!(ax_mset1,label=false,ticklabels=false)
	Colorbar(fig_mset1[1,2], hm_mset1, label=L"k", labelrotation=0, labelsize=16)
	saveFigure("mset_vis1", fig_mset1)
	fig_mset1
end

# ╔═╡ 2ae3b0ff-b264-413e-98f9-265118b39a39
md"Now we apply our ESS criterion to the found quadrature points"

# ╔═╡ 07a5e36d-641f-4029-a507-deadb5ed90fb
begin
	wts1_adapt = [exp(eval_dict1[final_pts1_ref[:,j]])*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0_adapt, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
	# pts1_adapt, wts1_adapt = Utils.quadratureESSThresh(pts1_adapt, wts1_adapt)
	@info "We keep $(length(wts1_adapt)) quadrature points"
end

# ╔═╡ c6fa5047-ceff-4560-b49e-8819284479fa
begin
	fig_1_quad_adapt = Figure(size=(600,500))
	ax_1_quad_adapt = Axis(fig_1_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(1)$", aspect=1.)
	sc_1_quad_adapt = scatter!(pts1_adapt, color=wts1_adapt, markersize=30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt))))
	Colorbar(fig_1_quad_adapt[1,2], sc_1_quad_adapt)
	saveFigure("quad1_adaptive", fig_1_quad_adapt)
	fig_1_quad_adapt
end

# ╔═╡ e91e4025-77ec-4b5e-887e-f3742735c732
md"""
### Composed loss:
We use reference distribution $\eta_1 = S_0^\sharp\eta$. Then our loss function becomes
```math
\begin{align*}
\mathcal{L}_1[S_1] &= \int\log\frac{\pi_1}{S_1^\sharp\eta_1}\ d\pi_1\\
&= C - \int \log[S^\sharp_1 \eta_1]\ d\pi_1\\
&= C - \int \log[\eta_1(S_1(x))]+\log|\nabla S_1|\ d\pi_1\\
&= C - \int \log[\overline{S}_0^\sharp\eta](S_1(x)) + \log|\nabla S_1|\ d\pi_1\\
&= C - \int \log\eta(\overline{S}_0(S_1(x))) + \log|\nabla S_0(S_1(x))| + \log|\nabla S_1(x)|\ d\pi_1\\
&\sim -\int \left[\log|\nabla \overline{S}_0(S_1(x))| + \log|\nabla S_1(x)|\right]\ \frac{\pi^{\mathbf{y}}_1(x)}{\overline{S}_0^\sharp\eta(x)}\ d\overline{S}_0^\sharp\eta(x),
\end{align*}
```
where the last step ignores the constant $C$ and notes that $\log\eta(\cdot)\equiv 0$. Then, if $S_j$ is parameterized by the vector $\mathbf{c}_j\in\mathbb{R}^{T_j}$, we get
```math
\nabla_{\mathbf{c}_1} \mathcal{L}_1[S_1] = -\int\nabla_{\mathbf{c}_1}(\log|\nabla \overline{S}_0(S_1(x;\mathbf{c}_1)) + \log|\nabla S_1(x;\mathbf{c}_1)|)\ \frac{\pi^{\mathbf{y}}_1(x)}{\overline{S}_0(\cdot)^\sharp\eta(x)}\ d\overline{S}_0(\cdot)^\sharp\eta(x)
```

The trick here is calculating
```math
\nabla_{\mathbf{c}_1} \log|\nabla \overline{S}_0(S_1(x;\mathbf{c}_1))| = \Big[\nabla_1 \log|\nabla \overline{S}_0(t)|\Big]^\top_{t=S_1(x;\mathbf{c}_1)}\nabla_2 S_1(x;\mathbf{c}_1),
```
where $\nabla_1\log|\nabla \overline{S}_0(\cdot)|:\mathbb{R}^d\to\mathbb{R}^d$ and $\nabla_2 S_1(\cdot;\mathbf{c}_1):\mathbb{R}^d\to\mathbb{R}^{d\times T_1}$

The discretization and penalization is similar to finding $\mathbf{c}_0$.
"""

# ╔═╡ aa0513cf-386f-4d42-a92e-b57f68b31e7b
# begin
# 	total_order_1 = 3
# 	trimap1_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0_adapt, maxiters=500, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1))
# end

# ╔═╡ 4f1e4b8d-e65c-40fe-9a98-4fa251f38909
begin
	trimap1_comp_adapt = ComposedMap([trimap1_adapt, trimap0_adapt])
	pullback_trimap1_adapt = Utils.PullbackDistribution(trimap1_comp_adapt, ref_distribution)
end; md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"

# ╔═╡ 3ee0b2c9-bd4f-476e-adfc-7a71731951ba
md"""
### Plot $\overline{S}_1^\sharp \eta$
The below plots show that we contract our posterior to the correct distribution somewhat, but we still have far too much variance.
"""

# ╔═╡ 83dfa25e-9bf8-4bc2-8842-0a86a119feaa
begin
	pullback_logpdf1_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf1_adapt, pullback_trimap1_adapt, fine_grid_mesh_mat)
	pullback_logpdf1_adapt = reshape(pullback_logpdf1_adapt, length(fine_grid),:)
	log_true1 = log.(fine_grid_dens[1])
	
	fig_adapt1 = Figure(size=(1400,500))
	ax_adapt11 = Axis(fig_adapt1[1,1], title=L"\overline{S}_1^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt12 = Axis(fig_adapt1[1,2], title=L"\pi_1", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt_logratio = Axis(fig_adapt1[1,3], title=L"\log\pi_1 - \log\overline{S}_1^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	contourf!(ax_adapt11, fine_grid, fine_grid, exp.(pullback_logpdf1_adapt))
	contourf!(ax_adapt12, fine_grid, fine_grid, exp.(log_true1))
	contourf!(ax_adapt_logratio, fine_grid, fine_grid, log_true1-pullback_logpdf1_adapt)
	saveFigure("adapted_pullback1", fig_adapt1)
	fig_adapt1
end

# ╔═╡ df48e3f6-c1b6-4fc4-a5e1-abc958b40031
# begin
# 	kl_1_to_1 = calculate_reverse_KL(pullback_trimap1_adapt, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], 1., obs_noise_var, target_zero_tol=1e-3)
# 	kl_1_to_end = calculate_reverse_KL(pullback_trimap1_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=1e-3)
# 	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_1) = %$kl_1_to_1,\quad\quad D_{KL}(\overline{S}_1^\sharp\eta\|\pi_M) = %$kl_1_to_end$"
# end

# ╔═╡ c0d4b66f-b249-4dee-8f29-4e6da8aeee78
md"""## Level 2

We decrease the tolerance further on the adaptive quadrature since we may believe $\overline{S}_1$ is correct. This is somewhat heuristic of a belief, but founded in the knowledge that problems inverting for a source in a linear-elliptic PDE are fairly smooth.
"""

# ╔═╡ f629af4a-5e54-4333-b138-e7599a6216d8
# begin
# 	tol2 = 1e-3
# 	temper_beta2 = 0.5
# 	function integral_fcn2(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap1_comp_adapt, prefix, x_mat)
# 		log_likelihood = -temper_beta2*observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
# 		# if exp(log_likelihood) < density_floor2
# 		# 	return 0.
# 		# end
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap1_adapt, pullback_x)
# 		log_likelihood - log_pullback[]
# 	end
# 	mset2 = MultiIndexing.CreateTotalOrder(dim, 5)
# 	asg2 = AdaptiveSparseGrid(mset2, leja01_open_nested, tol=tol2)
# 	result2, eval_dict2, final_pts2_ref, final_wts2_ref = adaptiveIntegrate!(asg2, integral_fcn2, verbose=true)
# 	@info "" length(eval_dict2)
# end

# ╔═╡ 3bf55c7b-0010-4cde-9861-1396c6b16d78
md"We visualize the multi-index set for quadrature on $\pi_2$"

# ╔═╡ ecec7c1c-ceca-42af-a3f5-51e023de5e66
begin
	maxIndices2 = mset2.maxDegrees .+ 1
	mset_vis2 = fill(NaN, maxIndices2...)
	for (j, midx) in enumerate(mset2)
		mset_vis2[(midx .+ 1)...] = j
	end
	fig_mset2 = Figure(size=(600,500))
	ax_mset2 = Axis(fig_mset2[1,1], aspect=1., title=L"Multi-index set for $\ell(2)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
	hm_mset2 = heatmap!(0:maxIndices2[1]-1, 0:maxIndices2[2]-1, mset_vis2)
	hidedecorations!(ax_mset2,label=false,ticklabels=false)
	Colorbar(fig_mset2[1,2], hm_mset2, label=L"k", labelrotation=0, labelsize=16)
	saveFigure("mset_vis2", fig_mset2)
	fig_mset2
end

# ╔═╡ 1b6cbf7d-993a-4993-ad5b-ac2c804fd5e5
md"Now apply the ESS criterion..."

# ╔═╡ 6ba1e78f-6671-4cc3-b273-85fa878c4bc9
begin
	wts2_adapt = [exp(eval_dict2[final_pts2_ref[:,j]])*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp_adapt, zeros(0,length(wts2_adapt)), final_pts2_ref)
	# pts2_adapt, wts2_adapt = Utils.quadratureESSThresh(pts2_adapt, wts2_adapt)
	@info "We keep $(length(wts2_adapt)) quadrature points"
end

# ╔═╡ e949e43f-960a-40ae-91f7-16fee520777c
begin
	fig_2_quad_adapt = Figure(size=(600,500))
	ax_2_quad_adapt = Axis(fig_2_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(2)$", aspect=1.)
	sc_2_quad_adapt = scatter!(pts2_adapt, color=wts2_adapt, markersize=30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt))))
	Colorbar(fig_2_quad_adapt[1,2], sc_2_quad_adapt)
	saveFigure("quad2_adaptive", fig_2_quad_adapt)
	fig_2_quad_adapt
end

# ╔═╡ 203468c2-31c7-4c00-a30f-17d67da084c2
md"""
### Learning $S_2$
Luckily, the optimization procedure is identical to learning $S_1$; now we just substitute $\overline{S}_1$ every time the previous place said $S_0$. Since the plot of the quadrature points looks less sparse and more complicated, we use higher-order approximation here.
"""

# ╔═╡ 83f9da7c-d929-4db4-9839-162ce0f881b0
# begin
# 	total_order_2 = 3
# 	trimap2_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp_adapt, maxiters=500, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1))
# end;

# ╔═╡ 30cc6ba2-1824-4e52-b27c-d7b53970f3b3
begin
	trimap2_comp_adapt = ComposedMap([trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap2_adapt = Utils.PullbackDistribution(trimap2_comp_adapt, ref_distribution)
end; md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"

# ╔═╡ 34fa02cb-61a9-4181-81e2-fa5c0defedd8
begin
	pullback_logpdf2_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf2_adapt, pullback_trimap2_adapt, fine_grid_mesh_mat)
	pullback_logpdf2_adapt = reshape(pullback_logpdf2_adapt, length(fine_grid),:)
	
	log_true2 = -(fine_grid_obs[2] .- maximum(fine_grid_obs[2]))/(2obs_noise_var)
	fig_adapt2 = Figure(size=(1400,500))
	ax_adapt21 = Axis(fig_adapt2[1,1], title=L"\overline{S}_2^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt22 = Axis(fig_adapt2[1,2], title=L"\pi_2", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt_ratio = Axis(fig_adapt2[1,3], title=L"\log\pi_2 - \log \overline{S}_2^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	contourf!(ax_adapt21, fine_grid, fine_grid, exp.(pullback_logpdf2_adapt))
	contourf!(ax_adapt22, fine_grid, fine_grid, exp.(temper_beta2*log_true2))
	contourf!(ax_adapt_ratio, fine_grid, fine_grid, log_true2 - pullback_logpdf2_adapt)
	saveFigure("adapted_pullback2", fig_adapt2)
	fig_adapt2
end

# ╔═╡ 127c6018-39e0-49a8-a363-b5d0c9aee5ad
# begin
# 	kl_2_to_2 = calculate_reverse_KL(pullback_trimap2_adapt, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta2, obs_noise_var, target_zero_tol=2e-2)
# 	kl_2_to_end = calculate_reverse_KL(pullback_trimap2_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=2e-2)
# 	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
# end

# ╔═╡ e706bac5-27eb-4b0a-b640-5e3d6ffa3d4e
md"""
## Level 3
As our final level, we try to only make small adjustments to our model and so the tolerance is increased again
"""

# ╔═╡ a8021b36-510c-42ff-9c35-7d017e0223e6
# begin
# 	tol3 = 1e-4
# 	temper_beta3 = 0.8
# 	function integral_fcn3(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap2_comp_adapt, prefix, x_mat)
# 		log_likelihood = -temper_beta3*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
# 		# exp(log_likelihood) < density_floor3 && return 0.
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap2_adapt, pullback_x)
# 		log_likelihood - log_pullback[]
# 	end
# 	mset3 = MultiIndexing.CreateTotalOrder(dim, 4)
# 	asg3 = AdaptiveSparseGrid(mset3, leja01_open_nested, tol=tol3)
# 	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
# 	@info "" length(eval_dict3)
# end

# ╔═╡ e6ca72c6-c29b-4492-9a84-bad6a87343a2
begin
	maxIndices3 = mset3.maxDegrees .+ 1
	mset_vis3 = fill(NaN, maxIndices3...)
	for (j, midx) in enumerate(mset3)
		mset_vis3[(midx .+ 1)...] = j
	end
	fig_mset3 = Figure(size=(600,500))
	ax_mset3 = Axis(fig_mset3[1,1], aspect=1., title=L"Multi-index set for $\ell(3)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
	hm_mset3 = heatmap!(0:maxIndices3[1]-1, 0:maxIndices3[2]-1, mset_vis3)
	hidedecorations!(ax_mset3,label=false,ticklabels=false)
	Colorbar(fig_mset3[1,2], hm_mset3, label=L"k", labelrotation=0, labelsize=16)
	saveFigure("mset_vis3", fig_mset3)
	fig_mset3
end

# ╔═╡ 359610a8-0057-4d0d-b08b-e06fb68d3700
md"We use the ESS criterion to filter out less-important samples."

# ╔═╡ 39909e20-6d1c-412a-93c0-4bf83d01a72e
# begin
# 	wts3_adapt = [exp(eval_dict3[final_pts3_ref[:,j]])*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
# 	wts3_adapt /= sum(wts3_adapt)
# 	pts3_adapt = Inverse(trimap2_comp_adapt, zeros(0,length(wts3_adapt)), final_pts3_ref)
# 	# pts3_adapt, wts3_adapt = Utils.quadratureESSThresh(final_pts3, wts3_adapt)
# 	@info "We keep $(length(wts3_adapt)) quadrature points"
# end

# ╔═╡ 8958149d-f85a-46ab-b257-2a527285f87f
begin
	fig_3_quad_adapt = Figure(size=(600,500))
	ax_3_quad_adapt = Axis(fig_3_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(3)$", aspect=1.)
	sc_3_quad_adapt = scatter!(pts3_adapt, color=wts3_adapt, markersize=30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt))))
	Colorbar(fig_3_quad_adapt[1,2], sc_3_quad_adapt)
	saveFigure("quad3_adaptive", fig_3_quad_adapt)
	fig_3_quad_adapt
end

# ╔═╡ cd973bd2-aaa5-4fc2-bb3d-f5a49ae3f3ca
md"""## Train $S_3$
As before, the training is virtually the same. Since we only have a few accepted samples, we constrain the transport map to a very low degree"""

# ╔═╡ 33b5b049-e6ed-40a0-9b97-cc3c8b69fe89
trimap3_adapt, res3_adapt = Utils.TrainTransport_UniformPullbackRef(5, pts3_adapt, wts3_adapt, trimap2_comp_adapt, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-3))

# ╔═╡ bae6c245-9bb9-4632-8b45-1094934a3609
begin
	trimap3_comp_adapt = ComposedMap([trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap3_adapt = Utils.PullbackDistribution(trimap3_comp_adapt, ref_distribution)
end; md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"

# ╔═╡ d9bf626e-0eda-4996-b2aa-cfc656719be9
md"""## Plotting $\overline{S}_3^\sharp\eta$
Now that we've found the density via annealing, we plot and compare output to the true posterior $\pi_3$
"""

# ╔═╡ c7e3894e-1cbf-4686-9980-79810b726c43
begin
	pullback_logpdf3_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf3_adapt, pullback_trimap3_adapt, fine_grid_mesh_mat)
	pullback_logpdf3_adapt = reshape(pullback_logpdf3_adapt, length(fine_grid),:)
	
	fig_adapt3 = Figure(size=(1400,500))
	ax_adapt31 = Axis(fig_adapt3[1,1], title=L"\overline{S}_3^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt32 = Axis(fig_adapt3[1,2], title=L"\pi_3", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt3_ratio = Axis(fig_adapt3[1,3], title=L"\log\pi_3 - \log\overline{S}_3^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	log_true3 = -(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2obs_noise_var)
	contourf!(ax_adapt31, fine_grid, fine_grid, exp.(pullback_logpdf3_adapt))
	contourf!(ax_adapt32, fine_grid, fine_grid, exp.(temper_beta3*log_true3))
	contourf!(ax_adapt3_ratio, fine_grid, fine_grid, log_true3 - pullback_logpdf3_adapt)
	saveFigure("adapted_pullback3", fig_adapt3)
	fig_adapt3
end

# ╔═╡ afb2546b-b41f-4f7f-a67c-ab624060cae2
# begin
# 	kl_3_to_3 = calculate_reverse_KL(pullback_trimap3_adapt, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta3, obs_noise_var, target_zero_tol=2e-2)
# 	kl_3_to_end = calculate_reverse_KL(pullback_trimap3_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=2e-2)
# 	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
# end

# ╔═╡ aab6259f-6cfa-4e40-8397-3e88be7d94ad
begin
	tol4 = 1e-3
	function integral_fcn4(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap3_comp_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap3_adapt, pullback_x)
		log_likelihood - log_pullback[]
	end
	mset4 = MultiIndexing.CreateTotalOrder(dim, 3)
	asg4 = AdaptiveSparseGrid(mset4, leja01_open_nested, tol=tol4)
	result4, eval_dict4, final_pts4_ref, final_wts4_ref = adaptiveIntegrate!(asg4, integral_fcn4, verbose=true)
	@info "Level 4: $(length(eval_dict4)) evaluations"
end

# ╔═╡ 00de7618-805b-4639-96f3-16b845ae9c9d
begin
	wts4_adapt = [exp(eval_dict4[final_pts4_ref[:,j]])*final_wts4_ref[j] for j in eachindex(final_wts4_ref)]
	wts4_adapt /= sum(wts4_adapt)
	pts4_adapt = Inverse(trimap3_comp_adapt, zeros(0,length(wts4_adapt)), final_pts4_ref)
	@info "We keep $(length(wts4_adapt)) quadrature points"
end

# ╔═╡ 7cc4c10d-70d1-4ae4-8a6f-bbe2583a79e2
begin
	fig_4_quad_adapt = Figure(size=(600,500))
	ax_4_quad_adapt = Axis(fig_4_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(4)$", aspect=1.)
	sc_4_quad_adapt = scatter!(pts4_adapt, color=wts4_adapt, markersize=30sqrt.(abs.(wts4_adapt)/maximum(abs.(wts4_adapt))))
	Colorbar(fig_4_quad_adapt[1,2], sc_4_quad_adapt)
	saveFigure("quad4_adaptive", fig_4_quad_adapt)
	fig_4_quad_adapt
end

# ╔═╡ 8c24e03a-af94-4964-8e87-8fbb62432bdf
trimap4_adapt, res4_adapt = Utils.TrainTransport_UniformPullbackRef(3, pts4_adapt, wts4_adapt, trimap3_comp_adapt, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-3))

# ╔═╡ 1ae05b29-b20d-4d7a-9cc8-ad524ff65f63
begin
	trimap4_comp_adapt = ComposedMap([trimap4_adapt, trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap4_adapt = Utils.PullbackDistribution(trimap4_comp_adapt, ref_distribution)
end; md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"

# ╔═╡ d318f081-7eab-4755-b3d5-60b36ce63228
begin
	pullback_logpdf4_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf4_adapt, pullback_trimap4_adapt, fine_grid_mesh_mat)
	pullback_logpdf4_adapt = reshape(pullback_logpdf4_adapt, length(fine_grid),:)
	
	fig_adapt4 = Figure(size=(1400,500))
	ax_adapt41 = Axis(fig_adapt4[1,1], title=L"\overline{S}_4^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt42 = Axis(fig_adapt4[1,2], title=L"\pi_3", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt4_ratio = Axis(fig_adapt4[1,3], title=L"\log\pi_3 - \log\overline{S}_4^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	log_true4 = -(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2obs_noise_var)
	contourf!(ax_adapt41, fine_grid, fine_grid, exp.(pullback_logpdf4_adapt))
	contourf!(ax_adapt42, fine_grid, fine_grid, exp.(log_true4))
	contourf!(ax_adapt4_ratio, fine_grid, fine_grid, log_true4 - pullback_logpdf4_adapt)
	saveFigure("adapted_pullback4", fig_adapt4)
	fig_adapt4
end

# ╔═╡ ad307cb1-ceaa-4647-8b90-2ad3d8a599fa
begin
	kl_4_to_end = calculate_reverse_KL(pullback_trimap4_adapt, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], 1., obs_noise_var, target_zero_tol=2e-2)
	L"$D_{KL}(\overline{S}_M^\sharp\eta\|\pi_M) = %$kl_4_to_end"
end

# ╔═╡ 1a3336f6-5a57-4ba6-b961-267c11cc3786
md"""## Results
We now see very good posterior estimation, and we have only used $(length(eval_dict0)) + $(length(eval_dict1)) + $(length(eval_dict2)) + $(length(eval_dict3)) + $(length(eval_dict4)) = $(length(eval_dict0)+length(eval_dict1)+length(eval_dict2)+length(eval_dict3)+length(eval_dict4)) PDE evaluations
"""

# ╔═╡ Cell order:
# ╟─9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
# ╟─10024cae-208d-4f82-805c-57dfa7c02394
# ╠═114e666a-42fe-4aff-89aa-64ec6ca28b71
# ╠═8da63a30-82a8-434a-b690-bc88b7d5558e
# ╠═722ac585-5bac-4194-8677-534be9b914bc
# ╠═7d57ea04-3918-40a5-812d-3366e5a2b01c
# ╟─06e468f2-0d57-4528-b567-3ce0e48f7d67
# ╠═605d4221-3fe1-4e6a-9ab3-5b8f2970194e
# ╟─44ac39ea-213f-4283-ab88-1a8967f4d507
# ╟─c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╟─3efe2ea4-fc2f-4da4-8b80-d6bac6142b2c
# ╟─d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╟─af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╟─7f85d410-223b-43ea-88e1-bb71be855143
# ╟─c057d2b6-6792-4d39-b663-58f0216fa819
# ╟─bbeaa96d-0a03-44ee-9992-a8dff7dc05aa
# ╠═6b5d27e3-3b36-4955-ae1b-da69442fa285
# ╟─65903c87-a609-4aaa-ba74-f2b8b721dce1
# ╟─a3202323-c805-40fd-bb73-0e5856a30d90
# ╠═dbdf4ace-6704-4406-a1d9-a2bcae4f5fb2
# ╠═4c0cdc57-1e20-4f7d-9d79-6ede363d0194
# ╠═23c83de1-6166-40f6-b43c-7a34a09bbc24
# ╟─3aabd722-a04f-4089-a9b8-ec06180a1120
# ╠═fda76597-8902-4a0c-9698-9ba2c86529ab
# ╠═5cbb280a-6cdd-44d1-b719-92c86ec6ce1d
# ╟─3b2fcfe8-8ecc-4e43-a143-68482a6cd9cd
# ╟─131f4954-9433-4929-8010-713ded498180
# ╠═5ba15b51-b350-49c4-af5d-53161ae3f22c
# ╠═ea03c974-5062-40d4-9ec1-202d5e8cca87
# ╟─ef5f4b76-1222-4d84-8290-285daee67bae
# ╠═7ad25e82-6f64-4b46-8613-c06423fbde4f
# ╠═479af009-36a9-4a05-9ba7-1a74ab75396e
# ╟─623ca954-8ab4-43ec-8970-f799c77762ab
# ╟─9cf24957-0938-433c-9b3a-b59595715194
# ╟─cb5a93ea-cb89-46c5-818f-9023204f9f98
# ╠═9a8d0c3b-96fb-4557-b718-76f5a77d1e86
# ╟─4e2240d9-cfb7-402a-9cf5-f0f63f1a0cb0
# ╠═dabbbf28-e5bb-4789-b256-3e47674fbc16
# ╠═ac671b80-b949-4987-a473-5b9034b0dfcb
# ╟─419c401d-fbaf-437a-8331-2d167bea05bd
# ╟─3f9e5dba-49e7-4d38-9489-e6b120a5fb1c
# ╠═ae2ef2f3-1147-4857-bcfe-47b75028768d
# ╠═7c9c74ec-7584-4f0c-b868-a424757923a9
# ╠═de09ea81-a94c-4277-b45a-bcabba020a12
# ╠═d0b11e46-7db8-4b00-a49a-75431a669756
# ╠═c91b996a-f601-459e-a671-61a0cf857479
# ╠═9f0b22ae-6d19-4b01-98d8-ee6a0ad53999
# ╠═41b2417b-2a99-426e-80f4-7cdb8dc33449
# ╟─84b5e086-001a-4ebd-953f-8f20f2efcb84
# ╟─99334089-148f-4aa3-b003-28a851181b1a
# ╠═318f8409-9ac0-4989-ae61-a9649f07517f
# ╟─6c6227eb-3717-44e0-b415-03716f1d4b6b
# ╠═eaaddd88-fe1d-4c70-9995-51eea31a8ac7
# ╟─4872931a-ffd0-4289-ad55-5f62598070ee
# ╟─f368576f-86e5-4b7b-90b6-c77719329c1a
# ╟─35421772-751f-4d29-869a-d7f0ddf86638
# ╟─a21d0607-abdc-457a-9cfe-8656c7854f67
# ╠═2169a9ee-8894-4793-a6e1-1d4e1f403973
# ╟─4d88b7f1-7a7e-4ba8-a2a6-a77b899da795
# ╠═da926f8f-0498-47a1-982d-e0d72033c132
# ╟─52687e66-a231-4a98-85ef-068415bd07a2
# ╠═9670e222-929b-48e7-8f7e-068614197ef8
# ╠═a8e6e05e-3b92-42bb-80ee-6007500c4641
# ╟─4bf0ff98-c4b4-42e1-bc1d-0b119f392178
# ╟─a2fc8d73-73cb-4db9-9e74-9d46497ef7d4
# ╟─aacb85f8-eb52-4c97-af7e-8e7656f0316c
# ╟─537dba0f-13b1-4fc7-8797-65c6de2f743a
# ╠═d1dc3c42-e44d-4cc5-848f-d1067e01e762
# ╟─1ca4db81-1bac-4663-abfe-ebff574d506e
# ╟─2ae3b0ff-b264-413e-98f9-265118b39a39
# ╠═07a5e36d-641f-4029-a507-deadb5ed90fb
# ╟─c6fa5047-ceff-4560-b49e-8819284479fa
# ╟─e91e4025-77ec-4b5e-887e-f3742735c732
# ╠═aa0513cf-386f-4d42-a92e-b57f68b31e7b
# ╠═4f1e4b8d-e65c-40fe-9a98-4fa251f38909
# ╟─3ee0b2c9-bd4f-476e-adfc-7a71731951ba
# ╟─83dfa25e-9bf8-4bc2-8842-0a86a119feaa
# ╟─df48e3f6-c1b6-4fc4-a5e1-abc958b40031
# ╟─c0d4b66f-b249-4dee-8f29-4e6da8aeee78
# ╠═f629af4a-5e54-4333-b138-e7599a6216d8
# ╟─3bf55c7b-0010-4cde-9861-1396c6b16d78
# ╟─ecec7c1c-ceca-42af-a3f5-51e023de5e66
# ╟─1b6cbf7d-993a-4993-ad5b-ac2c804fd5e5
# ╠═6ba1e78f-6671-4cc3-b273-85fa878c4bc9
# ╟─e949e43f-960a-40ae-91f7-16fee520777c
# ╟─203468c2-31c7-4c00-a30f-17d67da084c2
# ╠═83f9da7c-d929-4db4-9839-162ce0f881b0
# ╠═30cc6ba2-1824-4e52-b27c-d7b53970f3b3
# ╟─34fa02cb-61a9-4181-81e2-fa5c0defedd8
# ╟─127c6018-39e0-49a8-a363-b5d0c9aee5ad
# ╟─e706bac5-27eb-4b0a-b640-5e3d6ffa3d4e
# ╠═a8021b36-510c-42ff-9c35-7d017e0223e6
# ╟─e6ca72c6-c29b-4492-9a84-bad6a87343a2
# ╟─359610a8-0057-4d0d-b08b-e06fb68d3700
# ╠═39909e20-6d1c-412a-93c0-4bf83d01a72e
# ╟─8958149d-f85a-46ab-b257-2a527285f87f
# ╟─cd973bd2-aaa5-4fc2-bb3d-f5a49ae3f3ca
# ╠═33b5b049-e6ed-40a0-9b97-cc3c8b69fe89
# ╠═bae6c245-9bb9-4632-8b45-1094934a3609
# ╟─d9bf626e-0eda-4996-b2aa-cfc656719be9
# ╟─c7e3894e-1cbf-4686-9980-79810b726c43
# ╟─afb2546b-b41f-4f7f-a67c-ab624060cae2
# ╠═aab6259f-6cfa-4e40-8397-3e88be7d94ad
# ╠═00de7618-805b-4639-96f3-16b845ae9c9d
# ╟─7cc4c10d-70d1-4ae4-8a6f-bbe2583a79e2
# ╠═8c24e03a-af94-4964-8e87-8fbb62432bdf
# ╠═1ae05b29-b20d-4d7a-9cc8-ad524ff65f63
# ╟─d318f081-7eab-4755-b3d5-60b36ce63228
# ╟─ad307cb1-ceaa-4647-8b90-2ad3d8a599fa
# ╟─1a3336f6-5a57-4ba6-b961-267c11cc3786
