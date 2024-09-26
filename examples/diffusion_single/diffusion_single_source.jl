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
	function calculate_reverse_KL_targets(ref_quad_wts, model_evals_num, model_evals_den, temper_beta)
	md"### Create the reference quadrature for calculating KL divergence"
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
		ax = Axis(fig[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, $\ell(%$level)$", aspect=1.)
		sc = scatter!(pts, color=wts, markersize=markerscale*sqrt.(abs.(wts)/maximum(abs.(wts))))
		Colorbar(fig[1,2], sc)
		saveFigure("quad$level", fig)
		fig
	end
	function get_normalizing_const(quad_evals, quad_weights, temper_beta, noise_var)
		sum(quad_weights .* exp.(-temper_beta*quad_evals/(2noise_var)))
	end
	function create_comparison_plot(grid1d, grid_mesh, pullback_dist, temper_beta, grid_obs, noise_var, level, normalizing_const; levels = 15)
		pullback_logpdf = zeros(size(grid_mesh,2))
		logpdf!(pullback_logpdf, pullback_dist, grid_mesh)
		pullback_logpdf = reshape(pullback_logpdf, length(grid1d), :)
		log_true = -temper_beta*grid_obs/(2noise_var) .- log(normalizing_const)
	
		fig = Figure(size=(1400,500))
		default_kwargs = (;aspect=1., limits = (0.,1.,0.,1.), xlabel = L"\theta_1")
		ax1 = Axis(fig[1,1], title=L"\overline{S}_%$level^\sharp\eta", ylabel=L"\theta_2"; default_kwargs...)
		ax2 = Axis(fig[1,2], title=L"\pi_%$level"; default_kwargs...)
		ax_logratio = Axis(fig[1,3], title=L"\log\pi_%$level - \log\overline{S}_%$level^\sharp\eta"; default_kwargs...)
		pullback_pdf = exp.(pullback_logpdf)
		true_pdf = exp.(log_true)
		colorrange = extrema(reduce(vcat, [extrema(p)...] for p in [true_pdf, pullback_pdf]))
		log_ratio = log_true - pullback_logpdf
		log_ratio_01 = -(log_ratio .- minimum(log_ratio))/(-(extrema(log_ratio)...))
		log_ratio = -log_ratio_01*-(colorrange...) .+ colorrange[1]
		levels = range(colorrange..., length=levels)
		Colorbar(fig[1,4]; colorrange)
		contourf!(ax1, grid1d, grid1d, pullback_pdf; levels)
		contourf!(ax2, grid1d, grid1d, true_pdf; levels)
		contourf!(ax_logratio, grid1d, grid1d, log_ratio; levels)
		saveFigure("pullback$level", fig)
		fig
	end
	md"### Add assorted plotting functions"
end

# ╔═╡ bd496180-7033-4126-ace8-10a39f82057f
begin
	_tt = (1,2,3)
	extrema(_tt)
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
begin
	norm_const0 = get_normalizing_const(reference_quad_evals[1], reference_quad_weights[1], temper_beta0, obs_noise_var)
	create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap0, temper_beta0, fine_grid_obs[1], obs_noise_var, 0, norm_const0)
end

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
begin
	norm_const1 = get_normalizing_const(reference_quad_evals[1], reference_quad_weights[1], temper_beta1, obs_noise_var)
	create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap1, temper_beta1, fine_grid_obs[1], obs_noise_var, 1, norm_const1)
end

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
begin
	norm_const2 = get_normalizing_const(reference_quad_evals[2], reference_quad_weights[2], temper_beta2, obs_noise_var)
	create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap2, temper_beta2, fine_grid_obs[2], obs_noise_var, 2, norm_const2)
end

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
begin
	norm_const3 = get_normalizing_const(reference_quad_evals[3], reference_quad_weights[3], temper_beta3, obs_noise_var)
	create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap3, temper_beta3, fine_grid_obs[3], obs_noise_var, 3, norm_const3)
end

# ╔═╡ a44ccd5f-6f4e-4c19-95db-179788551888
begin
	log_truth3 = (-fine_grid_obs[3]/obs_noise_var)[:] .- log(norm_const3)
	log_pullback3 = zeros(size(fine_grid_mesh_mat,2))
	logpdf!(log_pullback3, pullback_trimap3, fine_grid_mesh_mat)
	kl_pointwise3 = reshape((log_truth3 - log_pullback3).*exp.(log_truth3), length(fine_grid),:)
	_ff,_,_cf = contourf(fine_grid, fine_grid, kl_pointwise3, axis=(;aspect=1.))
	Colorbar(_ff[1,2], _cf)
	_ff
end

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
mean(x->x, samples_pullback3, dims=2)[:], (pts3_final)*wts3_final, ref_mean

# ╔═╡ 4872931a-ffd0-4289-ad55-5f62598070ee
begin
	num_evals = length.([eval_dict0, eval_dict1, eval_dict2, eval_dict3])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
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

# ╔═╡ 4d88b7f1-7a7e-4ba8-a2a6-a77b899da795
md"The remaining points and weights are shown below"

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

# ╔═╡ 3ee0b2c9-bd4f-476e-adfc-7a71731951ba
md"""
### Plot $\overline{S}_1^\sharp \eta$
The below plots show that we contract our posterior to the correct distribution somewhat, but we still have far too much variance.
"""

# ╔═╡ c0d4b66f-b249-4dee-8f29-4e6da8aeee78
md"""## Level 2

We decrease the tolerance further on the adaptive quadrature since we may believe $\overline{S}_1$ is correct. This is somewhat heuristic of a belief, but founded in the knowledge that problems inverting for a source in a linear-elliptic PDE are fairly smooth.
"""

# ╔═╡ 203468c2-31c7-4c00-a30f-17d67da084c2
md"""
### Learning $S_2$
Luckily, the optimization procedure is identical to learning $S_1$; now we just substitute $\overline{S}_1$ every time the previous place said $S_0$. Since the plot of the quadrature points looks less sparse and more complicated, we use higher-order approximation here.
"""

# ╔═╡ e706bac5-27eb-4b0a-b640-5e3d6ffa3d4e
md"""
## Level 3
As our final level, we try to only make small adjustments to our model and so the tolerance is increased again
"""

# ╔═╡ cd973bd2-aaa5-4fc2-bb3d-f5a49ae3f3ca
md"""## Train $S_3$
As before, the training is virtually the same. Since we only have a few accepted samples, we constrain the transport map to a very low degree"""

# ╔═╡ d9bf626e-0eda-4996-b2aa-cfc656719be9
md"""## Plotting $\overline{S}_3^\sharp\eta$
Now that we've found the density via annealing, we plot and compare output to the true posterior $\pi_3$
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
# ╠═3efe2ea4-fc2f-4da4-8b80-d6bac6142b2c
# ╟─c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╟─d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╠═af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╟─7f85d410-223b-43ea-88e1-bb71be855143
# ╟─c057d2b6-6792-4d39-b663-58f0216fa819
# ╠═bd496180-7033-4126-ace8-10a39f82057f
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
# ╠═84b5e086-001a-4ebd-953f-8f20f2efcb84
# ╠═a44ccd5f-6f4e-4c19-95db-179788551888
# ╠═99334089-148f-4aa3-b003-28a851181b1a
# ╠═318f8409-9ac0-4989-ae61-a9649f07517f
# ╟─6c6227eb-3717-44e0-b415-03716f1d4b6b
# ╠═eaaddd88-fe1d-4c70-9995-51eea31a8ac7
# ╟─4872931a-ffd0-4289-ad55-5f62598070ee
# ╟─a21d0607-abdc-457a-9cfe-8656c7854f67
# ╟─4d88b7f1-7a7e-4ba8-a2a6-a77b899da795
# ╟─52687e66-a231-4a98-85ef-068415bd07a2
# ╟─4bf0ff98-c4b4-42e1-bc1d-0b119f392178
# ╟─aacb85f8-eb52-4c97-af7e-8e7656f0316c
# ╟─537dba0f-13b1-4fc7-8797-65c6de2f743a
# ╟─e91e4025-77ec-4b5e-887e-f3742735c732
# ╟─3ee0b2c9-bd4f-476e-adfc-7a71731951ba
# ╟─c0d4b66f-b249-4dee-8f29-4e6da8aeee78
# ╟─203468c2-31c7-4c00-a30f-17d67da084c2
# ╟─e706bac5-27eb-4b0a-b640-5e3d6ffa3d4e
# ╟─cd973bd2-aaa5-4fc2-bb3d-f5a49ae3f3ca
# ╟─d9bf626e-0eda-4996-b2aa-cfc656719be9
