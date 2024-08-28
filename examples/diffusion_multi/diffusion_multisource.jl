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

# ╔═╡ ddcb2217-2fac-4995-bc09-af04387cc025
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
		@load joinpath(serial_prefix, "fine_grid_obs.jld2") fine_grid_obs
	else
		fine_grid_obs = [zeros(length(fine_grid_mesh)) for _ in eachindex(obs_interfaces)]
		@progress for idx in CartesianIndices((1:length(fine_grid_mesh), 1:length(obs_interfaces)))
			fine_grid_obs[idx[2]][idx[1]] = observe(obs_interfaces[idx[2]], fine_grid_mesh[idx[1]])
		end
		@save joinpath(serial_prefix, "fine_grid_obs.jld2") fine_grid_obs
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

# ╔═╡ 62817e4d-d1dc-4fda-8309-5bf73e69b39f
begin
	temper_beta=0.1
	tol0 = 1e-2
	function integral_fcn0(x)
		likelihood = -temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var)
		exp(likelihood)
	end
	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg0 = AdaptiveSparseGrid(mset0, gausspatterson01_nested, tol=tol0)
	result0, eval_dict0, final_pts0, final_wts0 = adaptiveIntegrate!(asg0, integral_fcn0, verbose=true)
	@info "" length(eval_dict0)
end

# ╔═╡ 6a9d39e0-7dd2-48f6-9390-167869ff5a1d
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

# ╔═╡ 9aa53683-e1fd-40c6-a936-c7f536284653
begin
	wts0_adapt = [identity(eval_dict0[final_pts0[:,j]])*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt = final_pts0
end;

# ╔═╡ e2b36cbb-f3c2-44fc-804d-38623fa13079
begin
	fig_0_quad_adapt = Figure(size=(600,500))
	ax_0_quad_adapt = Axis(fig_0_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(0)$", aspect=1.)
	sc_0_quad_adapt = scatter!(pts0_adapt, color=wts0_adapt, markersize=30sqrt.(abs.(wts0_adapt)/maximum(abs.(wts0_adapt))))
	Colorbar(fig_0_quad_adapt[1,2], sc_0_quad_adapt)
	saveFigure("quad0_adaptive", fig_0_quad_adapt)
	fig_0_quad_adapt
end

# ╔═╡ 9fbadf9b-934f-4752-acbc-6f26884fd1fe
begin
	total_order_0 = 7
	trimap0_adapt,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(0.))
end;

# ╔═╡ 3b15c20e-7196-48bd-a312-e0061d25b7dc
pullback_trimap0_adapt = Utils.PullbackDistribution(trimap0_adapt, ref_distribution)

# ╔═╡ 470a933b-999e-4b38-88bf-0003888c1363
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

# ╔═╡ 5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
begin
	kl_0_to_0 = calculate_reverse_KL(pullback_trimap0_adapt, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta, obs_noise_var)
	kl_0_to_end = calculate_reverse_KL(pullback_trimap0_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_0^\sharp\eta\|\pi_0) = %$kl_0_to_0,\quad\quad D_{KL}(S_0^\sharp\eta\|\pi_M) = %$kl_0_to_end$"
end

# ╔═╡ bf3ca160-5de3-4de7-aa83-73ecf68a4d60
begin
	tol1 = 1e-6
	temper_beta1 = 0.5
	N_quad1 = 100
	function integral_fcn1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0_adapt, prefix, x_mat)
		log_likelihood = -temper_beta1*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap0_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset1 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg1 = AdaptiveSparseGrid(mset1, leja01_closed_nested_new, tol=tol1, max_fcn_evals=N_quad1)
	result1, eval_dict1, final_pts1_ref, final_wts1_ref = adaptiveIntegrate!(asg1, integral_fcn1, verbose=true)
	@info "" length(eval_dict1)
end

# ╔═╡ a2e9cac1-1890-4dd9-a8d8-0431c3f2967a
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

# ╔═╡ a1201aac-48fe-4195-ba14-6a7b9fa453cf
begin
	wts1_adapt = [identity(eval_dict1[final_pts1_ref[:,j]])*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0_adapt, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
	# pts1_adapt, wts1_adapt = Utils.quadratureESSThresh(pts1_adapt, wts1_adapt)
	@info "We keep $(length(wts1_adapt)) quadrature points"
end

# ╔═╡ 452ed946-746d-484d-b732-5738378d91ab
begin
	fig_1_quad_adapt = Figure(size=(600,500))
	ax_1_quad_adapt = Axis(fig_1_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(1)$", aspect=1.)
	sc_1_quad_adapt = scatter!(pts1_adapt, color=wts1_adapt, markersize=30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt))))
	Colorbar(fig_1_quad_adapt[1,2], sc_1_quad_adapt)
	saveFigure("quad1_adaptive", fig_1_quad_adapt)
	fig_1_quad_adapt
end

# ╔═╡ 62637eb1-41d3-4daa-8a6c-078301a0ee78
begin
	total_order_1 = 5
	trimap1_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0_adapt, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(0.))
end

# ╔═╡ cdaac40f-8f56-4e98-a4ff-17c415a51e57
begin
	trimap1_comp_adapt = ComposedMap([trimap1_adapt, trimap0_adapt])
	pullback_trimap1_adapt = Utils.PullbackDistribution(trimap1_comp_adapt, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 3bc30339-01a0-4752-9f37-d4626fea575d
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
	contourf!(ax_adapt12, fine_grid, fine_grid, exp.(temper_beta1*log_true1))
	contourf!(ax_adapt_logratio, fine_grid, fine_grid, temper_beta1*log_true1-pullback_logpdf1_adapt)
	saveFigure("adapted_pullback1", fig_adapt1)
	fig_adapt1
end

# ╔═╡ 45225b92-8718-4e51-926e-62ab0c453a93
begin
	kl_1_to_1 = calculate_reverse_KL(pullback_trimap1_adapt, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], 1., obs_noise_var, target_zero_tol=Inf)
	kl_1_to_end = calculate_reverse_KL(pullback_trimap1_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_1) = %$kl_1_to_1,\quad\quad D_{KL}(\overline{S}_1^\sharp\eta\|\pi_M) = %$kl_1_to_end$"
end

# ╔═╡ 04d34442-ceab-47d0-9db5-729268d6514f
begin
	tol2 = 1e-3
	temper_beta2 = 0.7
	N_quad2 = 100
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp_adapt, prefix, x_mat)
		log_likelihood = -temper_beta2*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset2 = MultiIndexing.CreateTotalOrder(dim, 2)
	asg2 = AdaptiveSparseGrid(mset2, gausspatterson01_nested, tol=tol2, max_fcn_evals=N_quad2)
	result2, eval_dict2, final_pts2_ref, final_wts2_ref = adaptiveIntegrate!(asg2, integral_fcn2, verbose=true)
	@info "" length(eval_dict2)
end

# ╔═╡ cba78a96-c8eb-4382-bb12-81b4bbfdbea5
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

# ╔═╡ 8fc54afe-ee28-416c-9b38-1e7ebf3dfc94
begin
	wts2_adapt = [identity(eval_dict2[final_pts2_ref[:,j]])*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp_adapt, zeros(0,length(wts2_adapt)), final_pts2_ref)
end

# ╔═╡ efab3887-e629-4b9b-9508-7a4162663267
begin
	fig_2_quad_adapt = Figure(size=(600,500))
	ax_2_quad_adapt = Axis(fig_2_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(2)$", aspect=1.)
	sc_2_quad_adapt = scatter!(pts2_adapt, color=wts2_adapt, markersize=30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt))))
	Colorbar(fig_2_quad_adapt[1,2], sc_2_quad_adapt)
	saveFigure("quad2_adaptive", fig_2_quad_adapt)
	fig_2_quad_adapt
end

# ╔═╡ f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
begin
	total_order_2 = 5
	trimap2_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp_adapt, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(0.))
end;

# ╔═╡ 4e525af4-dd6d-4425-94ca-9c675bee9620
begin
	trimap2_comp_adapt = ComposedMap([trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap2_adapt = Utils.PullbackDistribution(trimap2_comp_adapt, ref_distribution)
	md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
begin
	pullback_logpdf2_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf2_adapt, pullback_trimap2_adapt, fine_grid_mesh_mat)
	pullback_logpdf2_adapt = reshape(pullback_logpdf2_adapt, length(fine_grid),:)
	
	log_true2 = -(fine_grid_obs[1] .- maximum(fine_grid_obs[1]))/(2obs_noise_var)
	fig_adapt2 = Figure(size=(1400,500))
	ax_adapt21 = Axis(fig_adapt2[1,1], title=L"\overline{S}_2^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt22 = Axis(fig_adapt2[1,2], title=L"\pi_2", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt_ratio = Axis(fig_adapt2[1,3], title=L"\log\pi_2 - \log \overline{S}_2^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	contourf!(ax_adapt21, fine_grid, fine_grid, exp.(pullback_logpdf2_adapt))
	contourf!(ax_adapt22, fine_grid, fine_grid, exp.(temper_beta2*log_true2))
	contourf!(ax_adapt_ratio, fine_grid, fine_grid, temper_beta2*log_true2 - pullback_logpdf2_adapt)
	saveFigure("adapted_pullback2", fig_adapt2)
	fig_adapt2
end

# ╔═╡ 5e153e56-72f1-4e66-ae04-3d7373ee19fd
begin
	kl_2_to_2 = calculate_reverse_KL(pullback_trimap2_adapt, reference_quad_points[1], reference_quad_weights[1], reference_quad_evals[1], temper_beta2, obs_noise_var, target_zero_tol=Inf)
	kl_2_to_end = calculate_reverse_KL(pullback_trimap2_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_2) = %$kl_2_to_2,\quad\quad D_{KL}(\overline{S}_2^\sharp\|\pi_M) = %$kl_2_to_end$"
end

# ╔═╡ eb27cdb1-a832-4d19-9c88-5567763f0f4f
begin
	tol3 = 1e-6
	temper_beta3 = 0.7
	N_quad3=300 #typemax(Int)
	function integral_fcn3(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap2_comp_adapt, prefix, x_mat)
		log_likelihood = -temper_beta3*observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap2_adapt, pullback_x)
		# exp(log_pullback[]) < 1e-5 && return 0.
		exp(log_likelihood - log_pullback[])
	end
	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg3 = AdaptiveSparseGrid(mset3, leja01_closed_nested_new, tol=tol3, max_fcn_evals=N_quad3)
	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
	@info "" length(eval_dict3)
end

# ╔═╡ 6ab68642-3163-488a-9fb2-0546c52d991e
extrema(values(eval_dict3))

# ╔═╡ 636d8358-60a0-4e8b-88a9-049597c218c7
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

# ╔═╡ 18f03727-9552-4c8d-a82e-97bb44be38ed
begin
	wts3_adapt = [identity(eval_dict3[final_pts3_ref[:,j]])*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	pts3_adapt = Inverse(trimap2_comp_adapt, zeros(0,length(wts3_adapt)), final_pts3_ref)
end

# ╔═╡ 502e320c-ebfe-476f-94a7-6997e938eb45
begin
	fig_3_quad_adapt = Figure(size=(600,500))
	ax_3_quad_adapt = Axis(fig_3_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(3)$", aspect=1.)
	sc_3_quad_adapt = scatter!(pts3_adapt, color=wts3_adapt, markersize=30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt))))
	Colorbar(fig_3_quad_adapt[1,2], sc_3_quad_adapt)
	saveFigure("quad3_adaptive", fig_3_quad_adapt)
	fig_3_quad_adapt
end

# ╔═╡ 62496bbe-095e-4acf-8023-4a96633e7ac2
trimap3_adapt, res3_adapt = Utils.TrainTransport_UniformPullbackRef(3, pts3_adapt, wts3_adapt, trimap2_comp_adapt, solver=Utils.AdaBelief(), maxiters=100, L2_penalty=Returns(1e-3))

# ╔═╡ 5e236f5b-54ab-4e42-837b-61464579a52d
begin
	trimap3_comp_adapt = ComposedMap([trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap3_adapt = Utils.PullbackDistribution(trimap3_comp_adapt, ref_distribution)
	md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ abf62fed-9bcc-4d72-8cbc-0fba90009a95
begin
	pullback_logpdf3_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf3_adapt, pullback_trimap3_adapt, fine_grid_mesh_mat)
	pullback_logpdf3_adapt = reshape(pullback_logpdf3_adapt, length(fine_grid),:)
	
	fig_adapt3 = Figure(size=(1400,500))
	ax_adapt31 = Axis(fig_adapt3[1,1], title=L"\overline{S}_3^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt32 = Axis(fig_adapt3[1,2], title=L"\pi_3", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt3_ratio = Axis(fig_adapt3[1,3], title=L"\log\pi_3 - \log\overline{S}_3^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	log_true3 = -(fine_grid_obs[2] .- minimum(fine_grid_obs[2]))/(2obs_noise_var)
	contourf!(ax_adapt31, fine_grid, fine_grid, exp.(pullback_logpdf3_adapt))
	contourf!(ax_adapt32, fine_grid, fine_grid, exp.(temper_beta3*log_true3))
	contourf!(ax_adapt3_ratio, fine_grid, fine_grid, temper_beta3*log_true3 - pullback_logpdf3_adapt)
	saveFigure("adapted_pullback3", fig_adapt3)
	fig_adapt3
end

# ╔═╡ 796f33d1-edce-48a4-b0f6-107c0a395b84
begin
	kl_3_to_3 = calculate_reverse_KL(pullback_trimap3_adapt, reference_quad_points[2], reference_quad_weights[2], reference_quad_evals[2], temper_beta3, obs_noise_var, target_zero_tol=Inf)
	kl_3_to_end = calculate_reverse_KL(pullback_trimap3_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_3) = %$kl_3_to_3,\quad\quad D_{KL}(\overline{S}_3^\sharp\|\pi_M) = %$kl_3_to_end$"
end

# ╔═╡ 03589c91-54c2-4cee-84bb-aca82708aad1
# ╠═╡ disabled = true
#=╠═╡
begin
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

# ╔═╡ 860b9ade-da8d-412b-b31c-2188095a79be
begin
	tol4 = 1e-3
	temper_beta4 = 0.9
	function integral_fcn4(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap3_comp_adapt, prefix, x_mat)
		log_likelihood = -temper_beta4*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap3_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset4 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg4 = AdaptiveSparseGrid(mset4, gausspatterson01_nested, tol=tol4)
	result4, eval_dict4, final_pts4_ref, final_wts4_ref = adaptiveIntegrate!(asg4, integral_fcn4, verbose=true)
	@info "" length(eval_dict4)
end

# ╔═╡ a011be1b-bd07-4a65-9424-0e9a35b54cd9
begin
	wts4_adapt = [eval_dict4[final_pts4_ref[:,j]]*final_wts4_ref[j] for j in eachindex(final_wts4_ref)]
	wts4_adapt /= sum(wts4_adapt)
	pts4_adapt = Inverse(trimap3_comp_adapt, zeros(0,length(wts4_adapt)), final_pts4_ref)
end

# ╔═╡ 4e7b22b8-6546-4588-9c17-855a4df40e1f
begin
	fig_4_quad_adapt = Figure(size=(600,500))
	ax_4_quad_adapt = Axis(fig_4_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(4)$", aspect=1.)
	sc_4_quad_adapt = scatter!(pts4_adapt, color=wts4_adapt, markersize=30sqrt.(abs.(wts4_adapt)/maximum(abs.(wts4_adapt))))
	Colorbar(fig_4_quad_adapt[1,2], sc_4_quad_adapt)
	saveFigure("quad4_adaptive", fig_4_quad_adapt)
	fig_4_quad_adapt
end

# ╔═╡ aa93088d-0247-4526-badf-d41c07fff63f
trimap4_adapt, res4_adapt = Utils.TrainTransport_UniformPullbackRef(3, pts4_adapt, wts4_adapt, trimap3_comp_adapt, solver=Utils.AdaBelief(), maxiters=100, L2_penalty=Returns(1e-3))

# ╔═╡ db3adbb8-a22e-41d0-a58b-217a89a24dec
begin
	trimap4_comp_adapt = ComposedMap([trimap4_adapt, trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap4_adapt = Utils.PullbackDistribution(trimap4_comp_adapt, ref_distribution)
	md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ b8e3206b-03e5-48aa-9584-68a3a3086103
begin
	pullback_logpdf4_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf4_adapt, pullback_trimap4_adapt, fine_grid_mesh_mat)
	pullback_logpdf4_adapt = reshape(pullback_logpdf4_adapt, length(fine_grid),:)
	
	fig_adapt4 = Figure(size=(1400,500))
	ax_adapt41 = Axis(fig_adapt4[1,1], title=L"\overline{S}_4^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt42 = Axis(fig_adapt4[1,2], title=L"\pi_4", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt4_ratio = Axis(fig_adapt4[1,3], title=L"\log\pi_4 - \log\overline{S}_4^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	log_true4 = -(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2obs_noise_var)
	contourf!(ax_adapt41, fine_grid, fine_grid, exp.(pullback_logpdf4_adapt))
	contourf!(ax_adapt42, fine_grid, fine_grid, exp.(temper_beta4*log_true4))
	contourf!(ax_adapt4_ratio, fine_grid, fine_grid, temper_beta4*log_true4 - pullback_logpdf4_adapt)
	saveFigure("adapted_pullback4", fig_adapt4)
	fig_adapt4
end

# ╔═╡ 08569c17-79b9-4b88-b4ee-9c17c1442318
begin
	kl_4_to_4 = calculate_reverse_KL(pullback_trimap4_adapt, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta4, obs_noise_var, target_zero_tol=Inf)
	kl_4_to_end = calculate_reverse_KL(pullback_trimap4_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_4) = %$kl_4_to_4,\quad\quad D_{KL}(\overline{S}_4^\sharp\|\pi_M) = %$kl_4_to_end$"
end

# ╔═╡ e4e7c574-50bd-4709-8df8-f0696d23357f
begin
	tol5 = 1e-7
	temper_beta5 = 1.0
	function integral_fcn5(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap4_comp_adapt, prefix, x_mat)
		log_likelihood = -temper_beta5*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap4_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset5 = MultiIndexing.CreateTotalOrder(dim, 2)
	asg5 = AdaptiveSparseGrid(mset5, leja01_closed_nested_new, tol=tol5)
	result5, eval_dict5, final_pts5_ref, final_wts5_ref = adaptiveIntegrate!(asg5, integral_fcn5, verbose=true)
	@info "" length(eval_dict5)
end

# ╔═╡ 5b18341c-5d53-458d-a126-34e317d12ea7
begin
	wts5_adapt = [eval_dict5[final_pts5_ref[:,j]]*final_wts5_ref[j] for j in eachindex(final_wts5_ref)]
	wts5_adapt /= sum(wts5_adapt)
	pts5_adapt = Inverse(trimap4_comp_adapt, zeros(0,length(wts5_adapt)), final_pts5_ref)
end

# ╔═╡ 424f3e62-19a9-4b1a-a87b-ba2443542a74
begin
	fig_5_quad_adapt = Figure(size=(600,500))
	ax_5_quad_adapt = Axis(fig_5_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(5)$", aspect=1.)
	sc_5_quad_adapt = scatter!(pts5_adapt, color=wts5_adapt, markersize=30sqrt.(abs.(wts5_adapt)/maximum(abs.(wts5_adapt))))
	Colorbar(fig_5_quad_adapt[1,2], sc_5_quad_adapt)
	saveFigure("quad5_adaptive", fig_5_quad_adapt)
	fig_5_quad_adapt
end

# ╔═╡ ffd91623-553f-41ed-9be5-59d437d0c021
# trimap5_adapt, res5_adapt = Utils.TrainTransport_UniformPullbackRef(5, pts5_adapt, wts5_adapt, trimap4_comp_adapt, solver=Utils.AdaBelief(), maxiters=100, L2_penalty=order-> 1e-1)

# ╔═╡ eb842398-3d98-4f70-88f0-caa54dcd5536
begin
	AA = AffineMap(Float64[0 1;1 0])
	_xx = rand(2,100)
	_yy = Inverse(AA, zeros(0,100), _xx)
	_yy == _xx[[2,1],:]
end

# ╔═╡ 60505e88-140d-415f-a32e-597c5c18d08c
begin
	trimap5_comp_adapt = ComposedMap([trimap5_adapt, trimap4_adapt, trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap5_adapt = Utils.PullbackDistribution(trimap5_comp_adapt, ref_distribution)
	md"Create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
begin
	pullback_logpdf5_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf5_adapt, pullback_trimap5_adapt, fine_grid_mesh_mat)
	pullback_logpdf5_adapt = reshape(pullback_logpdf5_adapt, length(fine_grid),:)
	
	fig_adapt5 = Figure(size=(1400,500))
	ax_adapt51 = Axis(fig_adapt5[1,1], title=L"\overline{S}_5^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	ax_adapt52 = Axis(fig_adapt5[1,2], title=L"\pi_5", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	ax_adapt5_ratio = Axis(fig_adapt5[1,3], title=L"\log\pi_5 - \log\overline{S}_5^\sharp\eta", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1")
	log_true5 = -(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2obs_noise_var)
	contourf!(ax_adapt51, fine_grid, fine_grid, exp.(pullback_logpdf5_adapt))
	contourf!(ax_adapt52, fine_grid, fine_grid, exp.(temper_beta5*log_true5))
	contourf!(ax_adapt5_ratio, fine_grid, fine_grid, temper_beta5*log_true5 - pullback_logpdf5_adapt)
	saveFigure("adapted_pullback5", fig_adapt5)
	fig_adapt5
end

# ╔═╡ 2627bfc7-8674-4069-bc4b-ed4cd6c6473d
begin
	kl_5_to_5 = calculate_reverse_KL(pullback_trimap5_adapt, reference_quad_points[3], reference_quad_weights[3], reference_quad_evals[3], temper_beta5, obs_noise_var, target_zero_tol=Inf)
	kl_5_to_end = calculate_reverse_KL(pullback_trimap5_adapt, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_5) = %$kl_5_to_5,\quad\quad D_{KL}(\overline{S}_5^\sharp\|\pi_M) = %$kl_5_to_end$"
end

# ╔═╡ 582e5fca-9a4d-4d28-8d3f-69ed45570de2
# approx_sample = Inverse(trimap4_comp_adapt, zeros(0,5000), rand(rng, 2, 5000)); approx_mean = mean(approx_sample, dims=2)

# ╔═╡ 22290f32-f679-4dce-ae73-0cf79e2c3f5a
begin
	rel_err=(x,y)->sqrt(sum(abs2, x-y)/sum(abs2, y))
	adapt_quad_mean = pts3_adapt*wts3_adapt
	adapt_mc_mean = approx_mean[:]
	ref_var = ((pts_quad_mean .- ref_mean).^2)*wts_quad_mean
	adapt_quad_var = ((pts3_adapt .- adapt_quad_mean).^2)*wts3_adapt
	adapt_mc_var = mean((approx_sample .- adapt_mc_mean).^2, dims=2)[:]
	@info "" rel_err(adapt_quad_mean, ref_mean) rel_err(adapt_mc_mean, ref_mean)
	@info "" ref_var adapt_quad_var adapt_mc_var rel_err(adapt_quad_var, ref_var) rel_err(adapt_mc_var, ref_var)
end

# ╔═╡ 14c18e8c-859e-4247-bdcb-9db24b38b031
begin
	fig_generated_samps3 = scatter(approx_sample, color=(:red,0.15), axis=(;aspect=1., title=L"Samples of $\overline{S}_4^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback_samples4", fig_generated_samps3)
	fig_generated_samps3
end

# ╔═╡ 541e71d5-6135-4cf5-81c2-2b834a467696
cov(approx_sample,dims=2)

# ╔═╡ 3e976b48-491c-4554-96e2-35cf13197c5b
md"""## Results
We now see very good posterior estimation, and we have only used $(length(eval_dict0)) + $(length(eval_dict1)) + $(length(eval_dict2)) + $(length(eval_dict3)) + $(length(eval_dict4)) = $(length(eval_dict0)+length(eval_dict1)+length(eval_dict2)+length(eval_dict3)+length(eval_dict4)) PDE evaluations
"""

# ╔═╡ Cell order:
# ╠═22fb1cb2-332b-11ef-017d-e75635663ecc
# ╟─36e48dcb-4e03-4653-b339-5329f5d60cec
# ╠═c0c4dd23-9938-48e8-9a93-4151576b9e53
# ╠═f9f99715-eb62-4303-ac4c-8c76b2b70461
# ╟─6031cacc-768a-47ae-af70-91a1785cf7b6
# ╠═99613610-fe5f-4da9-a8c4-5023ab3d7f41
# ╠═96bf75e7-c382-4300-9cb3-1dd755f58df6
# ╠═83c58e85-e1a6-43ac-9d32-d0eeb389f27e
# ╠═76cae162-ab31-422e-a5d8-fa250f5b86c7
# ╟─73edbc2e-c75a-4b4e-aacc-6e73d5982387
# ╟─b7599481-2041-46a1-8622-8dd775adbca9
# ╠═fc443363-c799-4e1b-9820-14daa68b7274
# ╠═708134dc-526c-4166-bbb8-a9732a52ec41
# ╠═a8f6a85a-3b70-4cee-80c5-1b81b13d1e6a
# ╟─f5c7c3e4-9c30-4176-b308-191124eba90c
# ╠═62817e4d-d1dc-4fda-8309-5bf73e69b39f
# ╟─6a9d39e0-7dd2-48f6-9390-167869ff5a1d
# ╠═9aa53683-e1fd-40c6-a936-c7f536284653
# ╟─e2b36cbb-f3c2-44fc-804d-38623fa13079
# ╠═9fbadf9b-934f-4752-acbc-6f26884fd1fe
# ╠═3b15c20e-7196-48bd-a312-e0061d25b7dc
# ╟─470a933b-999e-4b38-88bf-0003888c1363
# ╟─5d3c4cee-c9e9-4d71-9b06-90f7c9cefffb
# ╠═bf3ca160-5de3-4de7-aa83-73ecf68a4d60
# ╟─a2e9cac1-1890-4dd9-a8d8-0431c3f2967a
# ╠═a1201aac-48fe-4195-ba14-6a7b9fa453cf
# ╟─452ed946-746d-484d-b732-5738378d91ab
# ╠═62637eb1-41d3-4daa-8a6c-078301a0ee78
# ╠═cdaac40f-8f56-4e98-a4ff-17c415a51e57
# ╟─3bc30339-01a0-4752-9f37-d4626fea575d
# ╠═45225b92-8718-4e51-926e-62ab0c453a93
# ╠═04d34442-ceab-47d0-9db5-729268d6514f
# ╟─cba78a96-c8eb-4382-bb12-81b4bbfdbea5
# ╠═8fc54afe-ee28-416c-9b38-1e7ebf3dfc94
# ╟─efab3887-e629-4b9b-9508-7a4162663267
# ╠═f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
# ╠═4e525af4-dd6d-4425-94ca-9c675bee9620
# ╟─54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
# ╟─5e153e56-72f1-4e66-ae04-3d7373ee19fd
# ╠═eb27cdb1-a832-4d19-9c88-5567763f0f4f
# ╠═6ab68642-3163-488a-9fb2-0546c52d991e
# ╟─636d8358-60a0-4e8b-88a9-049597c218c7
# ╠═18f03727-9552-4c8d-a82e-97bb44be38ed
# ╟─502e320c-ebfe-476f-94a7-6997e938eb45
# ╠═62496bbe-095e-4acf-8023-4a96633e7ac2
# ╠═5e236f5b-54ab-4e42-837b-61464579a52d
# ╟─abf62fed-9bcc-4d72-8cbc-0fba90009a95
# ╟─796f33d1-edce-48a4-b0f6-107c0a395b84
# ╟─ddcb2217-2fac-4995-bc09-af04387cc025
# ╟─03589c91-54c2-4cee-84bb-aca82708aad1
# ╟─e98ecbb8-ad87-474c-b496-b81b6f85122a
# ╟─835eb14f-a094-4e71-a3e0-65085a254d89
# ╠═860b9ade-da8d-412b-b31c-2188095a79be
# ╠═a011be1b-bd07-4a65-9424-0e9a35b54cd9
# ╟─4e7b22b8-6546-4588-9c17-855a4df40e1f
# ╠═aa93088d-0247-4526-badf-d41c07fff63f
# ╠═db3adbb8-a22e-41d0-a58b-217a89a24dec
# ╟─b8e3206b-03e5-48aa-9584-68a3a3086103
# ╟─08569c17-79b9-4b88-b4ee-9c17c1442318
# ╠═e4e7c574-50bd-4709-8df8-f0696d23357f
# ╠═5b18341c-5d53-458d-a126-34e317d12ea7
# ╟─424f3e62-19a9-4b1a-a87b-ba2443542a74
# ╠═ffd91623-553f-41ed-9be5-59d437d0c021
# ╠═eb842398-3d98-4f70-88f0-caa54dcd5536
# ╠═60505e88-140d-415f-a32e-597c5c18d08c
# ╟─1d7be8ff-f175-4a44-bc7d-034ef2dbcfaf
# ╟─2627bfc7-8674-4069-bc4b-ed4cd6c6473d
# ╠═582e5fca-9a4d-4d28-8d3f-69ed45570de2
# ╠═22290f32-f679-4dce-ae73-0cf79e2c3f5a
# ╠═14c18e8c-859e-4247-bdcb-9db24b38b031
# ╠═541e71d5-6135-4cf5-81c2-2b834a467696
# ╟─3e976b48-491c-4554-96e2-35cf13197c5b
