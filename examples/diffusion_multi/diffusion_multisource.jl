### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 22fb1cb2-332b-11ef-017d-e75635663ecc
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ c0c4dd23-9938-48e8-9a93-4151576b9e53
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, ProgressLogging, LinearAlgebra, JLD2, SparseQuadrature; import MultiIndexing

# ╔═╡ fb60ce7c-5f68-4d0c-956f-6261645d3adc
using Interpolations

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
end; md"### Initialize MrHyDE models"

# ╔═╡ 83c58e85-e1a6-43ac-9d32-d0eeb389f27e
begin
	fine_grid = 0.:0.05:1.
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
end;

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
end; md"Mean of hi-fidelity likelihood is ($(ref_mean[1]), $(ref_mean[2]))"

# ╔═╡ 73edbc2e-c75a-4b4e-aacc-6e73d5982387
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

# ╔═╡ b7599481-2041-46a1-8622-8dd775adbca9
md"""### Ratio of minimum to maximum density values

Represents roughly how close each density is to uniform
"""

# ╔═╡ fc443363-c799-4e1b-9820-14daa68b7274
map(x->minimum(x)/maximum(x), fine_grid_dens)

# ╔═╡ 708134dc-526c-4166-bbb8-a9732a52ec41
function leja01_open_nested_new(level)
	leja01_open(level+1+(level>0)*4)
end

# ╔═╡ a8f6a85a-3b70-4cee-80c5-1b81b13d1e6a
function leja01_closed_nested_new(level)
	leja01_closed_nested(level+(level>1))
end

# ╔═╡ 698c4aee-bafb-461b-825f-7d7a756fa0e8
optimizer = Utils.Nesterov()

# ╔═╡ f5c7c3e4-9c30-4176-b308-191124eba90c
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

# ╔═╡ 839cefae-8c1c-4e14-8574-5a36a8d9a56d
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

# ╔═╡ bde8d934-6085-46cb-9f46-6dac468e678a
function max_ESS(pts, wts, rev=true)
	sp_wts = sortperm(wts; rev)
	wts_view = j->@view(wts[sp_wts[j:end]])
	ESS_calcs = map(j->sum(wts_view(j))^2/sum(abs2, wts_view(j)), 1:length(wts))
	j_start = findmax(ESS_calcs)[2]
	pts_final = pts[:,sp_wts[j_start:end]]
	wts_final = wts[  sp_wts[j_start:end]]
	pts_final, wts_final
end

# ╔═╡ fe8356ae-7bc2-424d-9013-6cbc687f2065
begin
	temper_beta0 = 0.9
	N_eval0 = 300
	function integral_fcn0(x)
		likelihood = -temper_beta0*observe(obs_interfaces[1], collect(x))/(2obs_noise_var)
		exp(likelihood)
	end
end

# ╔═╡ 5060bbe4-ab64-42e4-b10d-caae8c7a0eb1
begin
	pts0 = Utils.qmc_points(rng, dim, N_eval0)
	eval_dict0 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts0,2)
		eval_dict0[pts0[:,j]] = integral_fcn0(pts0[:,j])
	end
	wts0_final = [eval_dict0[pts0[:,j]] for j in axes(pts0,2)]
	wts0_final ./= sum(wts0_final)
	pts0_final = pts0

	@info "Total evaluations, step 0: $(length(eval_dict0))"
end

# ╔═╡ 62817e4d-d1dc-4fda-8309-5bf73e69b39f
# begin
# 	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
# 	asg0 = AdaptiveSparseGrid(mset0, gausspatterson01_nested, tol=tol0)
# 	result0, eval_dict0, final_pts0, final_wts0 = adaptiveIntegrate!(asg0, integral_fcn0, verbose=true)
# 	@info "" length(eval_dict0)
# 	create_mset_plot(mset0, 0)
# end

# ╔═╡ e5f3cd93-5372-4603-8f30-d177aca1a5b0
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ 9fbadf9b-934f-4752-acbc-6f26884fd1fe
begin
	total_order_0 = 8
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=500, solver=optimizer, L2_penalty=Returns(1e-8))
end;

# ╔═╡ 3b15c20e-7196-48bd-a312-e0061d25b7dc
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)

# ╔═╡ 3d538505-063d-4af6-827c-a4e3d94c5838
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap0, temper_beta0, fine_grid_obs[1], obs_noise_var, 0)

# ╔═╡ 5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
begin
	kl_0_to_0 = calculate_reverse_KL(pullback_trimap0, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta0, obs_noise_var)
	kl_0_to_end = calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
end

# ╔═╡ 5b437ad9-d58b-4252-a1cb-9211ae0e49db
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

# ╔═╡ bf3ca160-5de3-4de7-aa83-73ecf68a4d60
begin
	tol1 = 1e-6
	temper_beta1 = 0.95
	N_eval1 = 100
	integral_fcn1 = create_integral_fcn(temper_beta1, obs_interfaces[1], trimap0, pullback_trimap0)
end

# ╔═╡ d6810a22-d2ed-46fa-8434-b460592f6dd6
begin
	Random.seed!(rng, 28402834) # TODO: Remove. Just need reproducibility for now
	
	pts1 = Utils.qmc_points(rng, dim, N_eval1)
	eval_dict1 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts1,2)
		eval_dict1[pts1[:,j]] = integral_fcn1(pts1[:,j])
	end
	wts1_final = [eval_dict1[pts1[:,j]] for j in axes(pts1,2)]
	wts1_final ./= sum(wts1_final)
	pts1_final = Inverse(trimap0, zeros(0, N_eval1), pts1)
	
	@info "Level 1 total evaluations: $(length(eval_dict1))"
end

# ╔═╡ 452ed946-746d-484d-b732-5738378d91ab
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ 62637eb1-41d3-4daa-8a6c-078301a0ee78
begin
	total_order_1 = 5
	trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=50, solver=optimizer, L2_penalty=Returns(1e-7))
end

# ╔═╡ cdaac40f-8f56-4e98-a4ff-17c415a51e57
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 3bc30339-01a0-4752-9f37-d4626fea575d
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap1, temper_beta1, fine_grid_obs[1], obs_noise_var, 1)

# ╔═╡ 45225b92-8718-4e51-926e-62ab0c453a93
begin
	kl_1_to_1 = calculate_reverse_KL(pullback_trimap1, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta1, obs_noise_var, target_zero_tol=Inf)
	kl_1_to_end = calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_1) = %$kl_1_to_1,\quad\quad D_{KL}(\overline{S}_1^\sharp\eta\|\pi_M) = %$kl_1_to_end$"
end

# ╔═╡ cef32097-7b5b-4b21-aa7d-d175f1143b96
begin
	N_eval2 = 75
	temper_beta2 = 1.0
end

# ╔═╡ fc9ea862-08b0-47aa-9e08-16dece44dcf2
begin
	Random.seed!(rng, 2948204) #TODO: Remove, just needed for now
	integral_fcn2 = create_integral_fcn(temper_beta2, obs_interfaces[1], trimap1_comp, pullback_trimap1)
	
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2)
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_ref,2)
		eval_dict2[pts2_ref[:,j]] = integral_fcn2(pts2_ref[:,j])
	end

	wts2 = [eval_dict2[pts2_ref[:,j]] for j in axes(pts2_ref,2)]
	pts2 = Inverse(trimap1_comp, zeros(0, N_eval2), pts2_ref)

	@info "Level 2 total evaluations: $(length(eval_dict2))"
end

# ╔═╡ f43daf73-5611-4d4f-863a-f93f3839cce6
pts2_final, wts2_final = max_ESS(pts2, wts2)

# ╔═╡ efab3887-e629-4b9b-9508-7a4162663267
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ 7791fca0-12a0-463b-a11b-81295269e1ea
create_quad_fig(pts2, wts2, 2)

# ╔═╡ f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
begin
	total_order_2 = 4
	trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1_comp, maxiters=50, solver=optimizer, L2_penalty=Returns(1e-3))
end;

# ╔═╡ 4e525af4-dd6d-4425-94ca-9c675bee9620
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap2, temper_beta2, fine_grid_obs[2], obs_noise_var, 2)

# ╔═╡ 5e153e56-72f1-4e66-ae04-3d7373ee19fd
begin
	kl_2_to_2 = calculate_reverse_KL(pullback_trimap2, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta2, obs_noise_var, target_zero_tol=Inf)
	kl_2_to_end = calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
end

# ╔═╡ 7bbb21af-80e5-4e35-a466-66fb58efc30a
begin
	tol3 = 1e-2
	temper_beta3 = 1.0
	N_eval3 = 75
end

# ╔═╡ efd98244-40f0-48d7-8b59-f1392007147c
begin
	Random.seed!(rng, 745826) #TODO: Remove, just needed for now
	integral_fcn3 = create_integral_fcn(temper_beta3, obs_interfaces[2], trimap2_comp, pullback_trimap2)
	
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3)
	eval_dict3 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts3_ref,2)
		eval_dict3[pts3_ref[:,j]] = integral_fcn3(pts3_ref[:,j])
	end
	
	wts3 = [eval_dict3[pts3_ref[:,j]] for j in axes(pts3_ref,2)]
	pts3 = Inverse(trimap2_comp, zeros(0, N_eval3), pts3_ref)
	@info "Level 3 total evaluations: $(length(eval_dict3))"
end

# ╔═╡ adc6f75f-c0ba-443d-8b5e-f0b49bd8302e
pts3_final, wts3_final = max_ESS(pts3, wts3)

# ╔═╡ 502e320c-ebfe-476f-94a7-6997e938eb45
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ 62496bbe-095e-4acf-8023-4a96633e7ac2
trimap3, res3 = Utils.TrainTransport_UniformPullbackRef(4, pts3_final, wts3_final, trimap2_comp, solver=optimizer, maxiters=20, L2_penalty=Returns(1e-1))

# ╔═╡ 5e236f5b-54ab-4e42-837b-61464579a52d
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ abf62fed-9bcc-4d72-8cbc-0fba90009a95
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap3, temper_beta3, fine_grid_obs[2], obs_noise_var, 3)

# ╔═╡ 796f33d1-edce-48a4-b0f6-107c0a395b84
begin
	kl_3_to_3 = calculate_reverse_KL(pullback_trimap3, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta3, obs_noise_var, target_zero_tol=Inf)
	kl_3_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
end

# ╔═╡ 8a31fffa-2f2e-4f17-8d8f-05489ab636c0
begin
	log_true_dist = -reference_quad_evals[end]/(2obs_noise_var)
	true_dist = exp.(log_true_dist)
	normalizing_const_true_dist = true_dist'*reference_quad_weights[end]
	true_dist .*= reference_quad_weights[end]/normalizing_const_true_dist
	reshape_ref_quad = A->reshape(A, Int(sqrt(length(reference_quad_evals[end]))),:)
	ref_quad_pts_1,ref_quad_pts_2 = [reshape_ref_quad(reference_quad_points[end][j,:]) for j in 1:2]
	ref_quad_true_dist_wts_mat = reshape_ref_quad(true_dist)
	ref_quad_wts = reshape_ref_quad(reference_quad_weights[end])
	ref_quad_pts_1d = ref_quad_pts_1[:,1]
	ref_quad_true_dist_wts_1d = sum(ref_quad_true_dist_wts_mat, dims=2)[:]
	ref_quad_cdf_1d = cumsum(ref_quad_true_dist_wts_1d)
	ref_quad_cdf_2d = cumsum(ref_quad_true_dist_wts_mat, dims=1)
	ref_quad_cdf_2d = reduce(hcat, col/col[end] for col in eachcol(ref_quad_cdf_2d))
end;

# ╔═╡ 03589c91-54c2-4cee-84bb-aca82708aad1
function bisect_inverse01(f, y; tol=1e-5, _min = 0., _max = 1.)
	lo, hi = 0., 1.
	yprev, ynew = -Inf, Inf
	while hi - lo > tol && abs(yprev - ynew) > tol
		yprev = ynew
		mid = (lo + hi) / 2
		
		if mid < _min || mid > _max
			return mid
		end
		
		ynew = f(mid)
		if ynew < y
			lo = mid
		elseif ynew > y
			hi = mid
		else
			break
		end
	end
	(lo + hi) / 2
end

# ╔═╡ a011be1b-bd07-4a65-9424-0e9a35b54cd9
begin
	tol4 = 1e-2
	temper_beta4 = 1.0
	N_eval4 = 30
end

# ╔═╡ 632ce14b-f8e3-430a-9981-72d461968eab
begin
	Random.seed!(rng, 626491) #TODO: Remove, just needed for now
	integral_fcn4 = create_integral_fcn(temper_beta4, obs_interfaces[2], trimap3_comp, pullback_trimap3)
	
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4)
	eval_dict4 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts4_ref,2)
		eval_dict4[pts4_ref[:,j]] = integral_fcn4(pts4_ref[:,j])
	end
	
	wts4 = [eval_dict4[pts4_ref[:,j]] for j in axes(pts4_ref,2)]
	pts4 = Inverse(trimap3_comp, zeros(0, N_eval4), pts4_ref)
	@info "Level 4 total evaluations: $(length(eval_dict4))"
end

# ╔═╡ d4f7d6a6-a401-4f39-bb65-67a3bfe9f972
begin
	pts4_final, wts4_final = max_ESS(pts4, wts4)
end

# ╔═╡ 4e7b22b8-6546-4588-9c17-855a4df40e1f
create_quad_fig(pts4_final, wts4_final, 4)

# ╔═╡ aa93088d-0247-4526-badf-d41c07fff63f
trimap4, res4 = Utils.TrainTransport_UniformPullbackRef(4, pts4_final, wts4_final, trimap3_comp, solver=optimizer, maxiters=100, L2_penalty=Returns(1e-3))

# ╔═╡ db3adbb8-a22e-41d0-a58b-217a89a24dec
begin
	trimap4_comp = ComposedMap([trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ b8e3206b-03e5-48aa-9584-68a3a3086103
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap4, temper_beta4, fine_grid_obs[2], obs_noise_var, 4)

# ╔═╡ 08569c17-79b9-4b88-b4ee-9c17c1442318
begin
	kl_4_to_4 = calculate_reverse_KL(pullback_trimap4, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta4, obs_noise_var, target_zero_tol=Inf)
	kl_4_to_end = calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_4) = %$kl_4_to_4,\quad\quad D_{KL}(\overline{S}_4^\sharp\|\pi_M) = %$kl_4_to_end$"
end

# ╔═╡ e4e7c574-50bd-4709-8df8-f0696d23357f
# begin
# 	tol5 = 1e-6
# 	temper_beta5 = 1.0
# 	function integral_fcn5(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap4_comp_adapt, prefix, x_mat)
# 		log_likelihood = -temper_beta5*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap4_adapt, pullback_x)
# 		exp(log_likelihood - log_pullback[])
# 	end
# 	mset5 = MultiIndexing.CreateTotalOrder(dim, 2)
# 	asg5 = AdaptiveSparseGrid(mset5, leja01_closed_nested_new, tol=tol5)
# 	result5, eval_dict5, final_pts5_ref, final_wts5_ref = adaptiveIntegrate!(asg5, integral_fcn5, verbose=true)
# 	wts5_adapt = [eval_dict5[final_pts5_ref[:,j]]*final_wts5_ref[j] for j in eachindex(final_wts5_ref)]
# 	wts5_adapt /= sum(wts5_adapt)
# 	pts5_adapt = Inverse(trimap4_comp_adapt, zeros(0,length(wts5_adapt)), final_pts5_ref)
# 	@info "" length(eval_dict5)
# end

# ╔═╡ 5b18341c-5d53-458d-a126-34e317d12ea7
begin
	temper_beta5 = 1.0
	N_eval5 = 50
	tol5=1e-2
end

# ╔═╡ 1bff57d5-fdb2-478d-90c0-13ccf13bd7aa
begin
	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
	integral_fcn5 = create_integral_fcn(temper_beta5, obs_interfaces[2], trimap4_comp, pullback_trimap4)
	
	pts5_ref = Utils.qmc_points(rng, dim, N_eval5)
	eval_dict5 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts5_ref,2)
		eval_dict5[pts5_ref[:,j]] = integral_fcn5(pts5_ref[:,j])
	end
	
	wts5 = [eval_dict5[pts5_ref[:,j]] for j in axes(pts5_ref,2)]
	wts5 ./= sum(wts5)
	pts5 = Inverse(trimap4_comp, zeros(0, N_eval5), pts5_ref)

	@info "Level 5 total evaluations: $(length(eval_dict5))"
end

# ╔═╡ fd17bc39-5327-4db7-ac92-061cc847661a
pts5_final, wts5_final = max_ESS(pts5, wts5)

# ╔═╡ 0e4caf50-7ad0-4d04-8b7f-7f4f7c48e520
begin
	sp_ww = sortperm(wts5, rev=true)
	map(j->sum(wts5[sp_ww[j:end]])^2/sum(abs2,wts5[sp_ww[j:end]]), 1:N_eval5)
end

# ╔═╡ 424f3e62-19a9-4b1a-a87b-ba2443542a74
create_quad_fig(pts5_final, wts5_final, 5)

# ╔═╡ ffd91623-553f-41ed-9be5-59d437d0c021
trimap5, res5 = Utils.TrainTransport_UniformPullbackRef(5, pts5_final, wts5_final, trimap4_comp, solver=optimizer, maxiters=50, L2_penalty=Returns(1e-3))

# ╔═╡ 60505e88-140d-415f-a32e-597c5c18d08c
begin
	trimap5_comp = ComposedMap([trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap5, temper_beta5, fine_grid_obs[2], obs_noise_var, 5)

# ╔═╡ 2627bfc7-8674-4069-bc4b-ed4cd6c6473d
begin
	kl_5_to_5 = calculate_reverse_KL(pullback_trimap5, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta5, obs_noise_var, target_zero_tol=Inf)
	kl_5_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_5) = %$kl_5_to_5,\quad\quad D_{KL}(\overline{S}_5^\sharp\|\pi_M) = %$kl_5_to_end$"
end

# ╔═╡ 448046bd-2359-40ec-8a33-3bdf98d4cb12
begin
	tol6 = 1e-4
	temper_beta6 = 1.0
	function integral_fcn6(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap5_comp, prefix, x_mat)
		log_likelihood = -temper_beta6*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap5, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset6 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg6 = AdaptiveSparseGrid(mset6, gausspatterson01_nested, tol=tol6)
	result6, eval_dict6, final_pts6_ref, final_wts6_ref = adaptiveIntegrate!(asg6, integral_fcn6, verbose=true)
	@info "" length(eval_dict6)
end

# ╔═╡ 9cc4e6b2-caac-4182-aa12-2637698b5e38
begin
	wts6_adapt = [eval_dict6[final_pts6_ref[:,j]]*final_wts6_ref[j] for j in eachindex(final_wts6_ref)]
	wts6_adapt /= sum(wts6_adapt)
	pts6_adapt = Inverse(trimap5_comp, zeros(0,length(wts6_adapt)), final_pts6_ref)
end

# ╔═╡ c30d43de-f1e6-42b3-97d6-608b019002f0
create_quad_fig(pts6_adapt, wts6_adapt, 6)

# ╔═╡ d20fe413-4225-4fe0-8670-f5dfedc4fefc
trimap6, res6 = Utils.TrainTransport_UniformPullbackRef(5, pts6_adapt, wts6_adapt, trimap5_comp, solver=optimizer, maxiters=100, L2_penalty=Returns(1e-5))

# ╔═╡ 504cc904-f58c-4821-ab30-bea802a4cbc9
begin
	trimap6_comp = ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Create $\overline{S}_6 = \overline{S}_5\circ S_6$"
end

# ╔═╡ 8893e8c5-978f-4fc1-80ca-1be215fcca5e
begin
	trimap6_evals_1d = Evaluate(trimap6_comp, [ref_quad_pts_1d'; zeros(1,length(ref_quad_pts_1d))])[1,:]
	trimap6_evals_2d = reshape(Evaluate(trimap6_comp, reference_quad_points[end])[2,:], length(ref_quad_cdf_1d),:)
end;

# ╔═╡ 6831b9d1-0477-44f1-9048-774c5015aa3f
begin
	_ff = Figure(size=(1500,500))
	_ax_1d = Axis(_ff[1,1], title=L"Evaluation of first map component$ $", xlabel=L"\theta_1", aspect=1., limits=(0.,1.,0.,1.))
	_NN = length(ref_quad_cdf_1d)
	lines!(_ax_1d, ref_quad_pts_1d, ref_quad_cdf_1d, linewidth=3, label=L"[S_{itp}]_1(\theta_1)")
	lines!(_ax_1d, ref_quad_pts_1d, trimap6_evals_1d, linewidth=3, linestyle=:dash, label=L"[S_{rat}]_1(\theta_1)")
	axislegend(position=:lt)
	
	_ax_2d_itp = Axis(_ff[1,2], title=L"Evaluation of $[S_{itp}]_2$", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	_hh_itp = contourf!(_ax_2d_itp, ref_quad_pts_1d, ref_quad_pts_1d, ref_quad_cdf_2d')
	hlines!(_ax_2d_itp, 0.5, linestyle=:dot, linewidth=4, color=:white)
	Colorbar(_ff[1,3], _hh_itp, label=L"[S_{itp}]_2")
	
	_ax_2d_rat = Axis(_ff[1,4], title=L"Evaluation of $[S_{rat}]_2$", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	_hh_rat = contourf!(_ax_2d_rat, ref_quad_pts_1d, ref_quad_pts_1d, trimap6_evals_2d)
	hlines!(_ax_2d_rat, 0.5, linestyle=:dot, linewidth=4, color=:white)
	Colorbar(_ff[1,5], _hh_rat, label=L"[S_{rat}]_2")
	_ff
end

# ╔═╡ e98ecbb8-ad87-474c-b496-b81b6f85122a
begin
	extend_pts = a->[0.;a;1.]
	pts_1d_ext = extend_pts(ref_quad_pts_1d)
	_S1_interp = interpolate(ref_quad_pts_1d, ref_quad_cdf_1d, SteffenMonotonicInterpolation())
	_S2_interps = [interpolate(ref_quad_pts_1d, ref_quad_cdf_2d[:,j], SteffenMonotonicInterpolation()) for j in 1:_NN]
	function _S2_interp(x)
		x1,x2 = x
		x1, x2 = clamp.(x, extrema(ref_quad_pts_1d)...)
		itp2 = interpolate((ref_quad_pts_1d,), map(itp->itp(x2), _S2_interps), Gridded(Linear()))
		itp2(x1)
	end
	function _S2_interp_dx2(x)
		x1, x2 = clamp.(x, extrema(ref_quad_pts_1d)...)
		grad_interp_points = map(itp->Interpolations.gradient(itp,x2)[], _S2_interps)
		interpolate((ref_quad_pts_1d,), grad_interp_points, Gridded(Linear()))(x1)
	end
	_S_logdet = x->log(Interpolations.gradient(_S1_interp, x[1])[]) + log(_S2_interp_dx2(x))
	_S_interp = x-> [_S1_interp(x[1]), _S2_interp(x)]
	function _S_interp_inv(y)
		_min, _max = extrema(ref_quad_pts_1d)
		x1 = bisect_inverse01(_S1_interp, y[1]; _min, _max)
		_S2_interp_x1 = x2 -> _S2_interp([x1, x2])
		x2 = bisect_inverse01(_S2_interp_x1, y[2]; _min, _max)
		[x1, x2]
	end
end

# ╔═╡ bf772304-c0b1-4dc3-bb59-17168c7749c6
ff,_,_ = lines(ref_quad_pts_1d, ref_quad_cdf_2d[end÷2,:], label=L"[S_{itp}(\theta_1,\ 0.5)]_2", linewidth=3, axis=(;aspect=1., xlabel=L"\theta_1", title=L"Slice of second map components$ $"), figure=(;size=(500,500))); lines!(ref_quad_pts_1d, trimap6_evals_2d[:,end÷2], linewidth=3, linestyle=:dash, label=L"[S_{rat}(\theta_1,\ 0.5)]_2"); axislegend();ff

# ╔═╡ af6181cc-d933-4926-a7a6-4e39f201b99c
begin
	_S_pullback_eval = exp.(reduce(hcat, _S_logdet(x) for x in eachcol(reference_quad_points[end])))[:]
	_trimap6_pullback_eval = zero(reference_quad_weights[end])
	Distributions.pdf!(_trimap6_pullback_eval, pullback_trimap6, reference_quad_points[end])
	_fig_pullback = Figure(size=(1000,1000))
	_ax_pullback = Axis(_fig_pullback[1,1], aspect=1., title=L"Pullback $S_{itp}^\sharp\eta$", xlabel=L"\theta_1", ylabel=L"\theta_2")
	_ax_pullback6 = Axis(_fig_pullback[2,1], aspect=1., title=L"Pullback $S_{rat}^\sharp\eta$", xlabel=L"\theta_1", ylabel=L"\theta_2")
	_ax_eval = Axis(_fig_pullback[1,2], aspect=1., title=L"True distribution$ $", xlabel=L"\theta_1", ylabel=L"\theta_2")
	_ax_fine_grid = Axis(_fig_pullback[2,2], aspect=1., title=L"True distribution on uniform grid$ $", xlabel=L"\theta_1", ylabel=L"\theta_2")
	reference_quad_points_x,reference_quad_points_y = collect.(eachrow(reference_quad_points[end]))
	contourf!(_ax_eval, reference_quad_points_x, reference_quad_points_y, exp.(true_dist))
	contourf!(_ax_pullback, reference_quad_points_x, reference_quad_points_y, _S_pullback_eval)
	contourf!(_ax_pullback6, reference_quad_points_x, reference_quad_points_y, _trimap6_pullback_eval)
	contourf!(_ax_fine_grid, fine_grid_mesh_mat[1,:], fine_grid_mesh_mat[2,:], exp.(-fine_grid_obs[end][:]/(2obs_noise_var)))
	_fig_pullback
end

# ╔═╡ 25a6a806-e46a-4c3d-8a1b-07c8554d0796
create_comparison_plot(fine_grid, fine_grid_mesh_mat, pullback_trimap6, temper_beta6, fine_grid_obs[3], obs_noise_var, 6)

# ╔═╡ d842acff-06b4-4011-8c75-fbfd0aeebe6b
begin
	kl_6_to_6 = calculate_reverse_KL(pullback_trimap6, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta6, obs_noise_var, target_zero_tol=0.)
	kl_6_to_end = calculate_reverse_KL(pullback_trimap6, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=0.)
	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_6) = %$kl_6_to_6,\quad\quad D_{KL}(\overline{S}_6^\sharp\|\pi_M) = %$kl_6_to_end$"
end

# ╔═╡ 582e5fca-9a4d-4d28-8d3f-69ed45570de2
approx_sample = Inverse(trimap6_comp, zeros(0,5000), rand(rng, 2, 5000)); approx_mean = mean(approx_sample, dims=2)

# ╔═╡ 17909d38-c42b-4215-874b-1b929405655a
begin
	interp_samps_ref = rand(rng, dim, 5000)
	interp_samps_pullback = reduce(hcat, _S_interp_inv(s) for s in eachcol(interp_samps_ref))
	fig_itp_rat_pullback = Figure(size=(1000,500))
	ax_itp_rat_pullback_itp = Axis(fig_itp_rat_pullback[1,1], aspect=1., limits=(0.,1.,0.,1.), title=L"Sampling $S_{itp}^\sharp\eta$", xlabel=L"\theta_1", ylabel=L"\theta_2")
	scatter!(interp_samps_pullback, color=(:red,0.2))
	ax_itp_rat_pullback_rat = Axis(fig_itp_rat_pullback[1,2], aspect=1., limits=(0.,1.,0.,1.), title=L"Sampling $S_{rat}^\sharp\eta$", xlabel=L"\theta_1", ylabel=L"\theta_2")
	scatter!(approx_sample, color=(:blue,0.2))
	fig_itp_rat_pullback
end

# ╔═╡ 22290f32-f679-4dce-ae73-0cf79e2c3f5a
begin
	rel_err=(x,y)->sqrt(sum(abs2, x-y)/sum(abs2, y))
	adapt_quad_mean = pts6_adapt*wts6_adapt
	adapt_mc_mean = approx_mean[:]
	ref_var = ((pts_quad_mean .- ref_mean).^2)*wts_quad_mean
	adapt_quad_var = ((pts6_adapt .- adapt_quad_mean).^2)*wts6_adapt
	adapt_mc_var = mean((approx_sample .- adapt_mc_mean).^2, dims=2)[:]
	@info "" rel_err(adapt_quad_mean, ref_mean) rel_err(adapt_mc_mean, ref_mean)
	@info "" ref_var adapt_quad_var adapt_mc_var rel_err(adapt_quad_var, ref_var) rel_err(adapt_mc_var, ref_var)
end

# ╔═╡ 14c18e8c-859e-4247-bdcb-9db24b38b031
begin
	fig_generated_samps6 = scatter(approx_sample, color=(:red,0.15), axis=(;aspect=1., title=L"Samples of $\overline{S}_6^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback_samples6", fig_generated_samps6)
	fig_generated_samps6
end

# ╔═╡ 3e976b48-491c-4554-96e2-35cf13197c5b
begin
	num_evals = length.([eval_dict0, eval_dict1, eval_dict2, eval_dict3, eval_dict4, eval_dict5, eval_dict6])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ Cell order:
# ╠═22fb1cb2-332b-11ef-017d-e75635663ecc
# ╟─36e48dcb-4e03-4653-b339-5329f5d60cec
# ╠═c0c4dd23-9938-48e8-9a93-4151576b9e53
# ╠═f9f99715-eb62-4303-ac4c-8c76b2b70461
# ╟─6031cacc-768a-47ae-af70-91a1785cf7b6
# ╠═99613610-fe5f-4da9-a8c4-5023ab3d7f41
# ╟─96bf75e7-c382-4300-9cb3-1dd755f58df6
# ╟─83c58e85-e1a6-43ac-9d32-d0eeb389f27e
# ╠═76cae162-ab31-422e-a5d8-fa250f5b86c7
# ╟─73edbc2e-c75a-4b4e-aacc-6e73d5982387
# ╟─b7599481-2041-46a1-8622-8dd775adbca9
# ╠═fc443363-c799-4e1b-9820-14daa68b7274
# ╠═708134dc-526c-4166-bbb8-a9732a52ec41
# ╠═a8f6a85a-3b70-4cee-80c5-1b81b13d1e6a
# ╠═698c4aee-bafb-461b-825f-7d7a756fa0e8
# ╟─f5c7c3e4-9c30-4176-b308-191124eba90c
# ╟─839cefae-8c1c-4e14-8574-5a36a8d9a56d
# ╠═bde8d934-6085-46cb-9f46-6dac468e678a
# ╠═fe8356ae-7bc2-424d-9013-6cbc687f2065
# ╠═5060bbe4-ab64-42e4-b10d-caae8c7a0eb1
# ╠═62817e4d-d1dc-4fda-8309-5bf73e69b39f
# ╠═e5f3cd93-5372-4603-8f30-d177aca1a5b0
# ╠═9fbadf9b-934f-4752-acbc-6f26884fd1fe
# ╠═3b15c20e-7196-48bd-a312-e0061d25b7dc
# ╠═3d538505-063d-4af6-827c-a4e3d94c5838
# ╟─5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
# ╠═5b437ad9-d58b-4252-a1cb-9211ae0e49db
# ╠═bf3ca160-5de3-4de7-aa83-73ecf68a4d60
# ╠═d6810a22-d2ed-46fa-8434-b460592f6dd6
# ╟─452ed946-746d-484d-b732-5738378d91ab
# ╠═62637eb1-41d3-4daa-8a6c-078301a0ee78
# ╠═cdaac40f-8f56-4e98-a4ff-17c415a51e57
# ╠═3bc30339-01a0-4752-9f37-d4626fea575d
# ╟─45225b92-8718-4e51-926e-62ab0c453a93
# ╠═cef32097-7b5b-4b21-aa7d-d175f1143b96
# ╠═fc9ea862-08b0-47aa-9e08-16dece44dcf2
# ╠═f43daf73-5611-4d4f-863a-f93f3839cce6
# ╠═efab3887-e629-4b9b-9508-7a4162663267
# ╠═7791fca0-12a0-463b-a11b-81295269e1ea
# ╠═f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
# ╠═4e525af4-dd6d-4425-94ca-9c675bee9620
# ╠═54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
# ╟─5e153e56-72f1-4e66-ae04-3d7373ee19fd
# ╠═7bbb21af-80e5-4e35-a466-66fb58efc30a
# ╠═efd98244-40f0-48d7-8b59-f1392007147c
# ╠═adc6f75f-c0ba-443d-8b5e-f0b49bd8302e
# ╟─502e320c-ebfe-476f-94a7-6997e938eb45
# ╠═62496bbe-095e-4acf-8023-4a96633e7ac2
# ╠═5e236f5b-54ab-4e42-837b-61464579a52d
# ╠═abf62fed-9bcc-4d72-8cbc-0fba90009a95
# ╟─796f33d1-edce-48a4-b0f6-107c0a395b84
# ╠═fb60ce7c-5f68-4d0c-956f-6261645d3adc
# ╠═8a31fffa-2f2e-4f17-8d8f-05489ab636c0
# ╠═8893e8c5-978f-4fc1-80ca-1be215fcca5e
# ╠═03589c91-54c2-4cee-84bb-aca82708aad1
# ╠═e98ecbb8-ad87-474c-b496-b81b6f85122a
# ╟─6831b9d1-0477-44f1-9048-774c5015aa3f
# ╟─bf772304-c0b1-4dc3-bb59-17168c7749c6
# ╟─af6181cc-d933-4926-a7a6-4e39f201b99c
# ╟─17909d38-c42b-4215-874b-1b929405655a
# ╠═a011be1b-bd07-4a65-9424-0e9a35b54cd9
# ╠═632ce14b-f8e3-430a-9981-72d461968eab
# ╠═d4f7d6a6-a401-4f39-bb65-67a3bfe9f972
# ╟─4e7b22b8-6546-4588-9c17-855a4df40e1f
# ╠═aa93088d-0247-4526-badf-d41c07fff63f
# ╠═db3adbb8-a22e-41d0-a58b-217a89a24dec
# ╟─b8e3206b-03e5-48aa-9584-68a3a3086103
# ╟─08569c17-79b9-4b88-b4ee-9c17c1442318
# ╟─e4e7c574-50bd-4709-8df8-f0696d23357f
# ╠═5b18341c-5d53-458d-a126-34e317d12ea7
# ╠═1bff57d5-fdb2-478d-90c0-13ccf13bd7aa
# ╠═fd17bc39-5327-4db7-ac92-061cc847661a
# ╠═0e4caf50-7ad0-4d04-8b7f-7f4f7c48e520
# ╟─424f3e62-19a9-4b1a-a87b-ba2443542a74
# ╠═ffd91623-553f-41ed-9be5-59d437d0c021
# ╠═60505e88-140d-415f-a32e-597c5c18d08c
# ╟─1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
# ╟─2627bfc7-8674-4069-bc4b-ed4cd6c6473d
# ╠═448046bd-2359-40ec-8a33-3bdf98d4cb12
# ╠═9cc4e6b2-caac-4182-aa12-2637698b5e38
# ╟─c30d43de-f1e6-42b3-97d6-608b019002f0
# ╠═d20fe413-4225-4fe0-8670-f5dfedc4fefc
# ╠═504cc904-f58c-4821-ab30-bea802a4cbc9
# ╟─25a6a806-e46a-4c3d-8a1b-07c8554d0796
# ╟─d842acff-06b4-4011-8c75-fbfd0aeebe6b
# ╠═582e5fca-9a4d-4d28-8d3f-69ed45570de2
# ╠═22290f32-f679-4dce-ae73-0cf79e2c3f5a
# ╟─14c18e8c-859e-4247-bdcb-9db24b38b031
# ╟─3e976b48-491c-4554-96e2-35cf13197c5b
