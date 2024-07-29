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
	serial_prefix = img_prefix*"serial/"
end

# ╔═╡ 06e468f2-0d57-4528-b567-3ce0e48f7d67
md"""
### Make sure MrHyDE and MParT are started
"""

# ╔═╡ 605d4221-3fe1-4e6a-9ab3-5b8f2970194e
MrHyDE.Concurrency(), MParT.Concurrency()

# ╔═╡ 148b7ffe-cdaa-400e-bd73-4a5f79ba2a67
md"""
### Initialize MrHyDE models
"""

# ╔═╡ 44ac39ea-213f-4283-ab88-1a8967f4d507
begin
	observation_setup_prefix = "/root/examples/diffusion_single/input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos", "ypos"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.2^2
	dim = length(params)
	use_serialized = true
end; md"### Initialize MrHyDE models"

# ╔═╡ 48cc8ea1-b70b-4558-ba13-6fe72dfc1297
md"""
### Show what the likelihoods look like on a fine grid
"""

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
end;

# ╔═╡ d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
begin
	N_pts_mean_ref_1d = 20
	pts_quad_mean, wts_quad_mean = Utils.CreateTensorQuadrature(N_pts_mean_ref_1d, dim)
	ref_observe_evals = zeros(size(pts_quad_mean,2))
	if use_serialized
		@load img_prefix*"serial/ref_observe_evals.jld2" ref_observe_evals
	else
		@progress for j in axes(pts_quad_mean,2)
			ref_observe_evals[j] = observe(obs_interface_hi, pts_quad_mean[:,j])
		end
		@save img_prefix*"serial/ref_observe_evals.jld2" ref_observe_evals
	end
	log_wts_quad_post = map(j-> -ref_observe_evals[j]/(2*obs_noise_var) + log(wts_quad_mean[j]), eachindex(wts_quad_mean))
	wts_quad_post = exp.(log_wts_quad_post .- log(sum(exp.(log_wts_quad_post))))
	ref_mean = pts_quad_mean*wts_quad_post
end; md"Mean of hi-fidelity likelihood is ($(ref_mean[1]), $(ref_mean[2]))"

# ╔═╡ af0986d7-4fd2-4c7a-aeee-2cee66093916
begin
	fig_models = Figure(size=(1800,600))
	contour_levels = 15
	fine_grid_dens = map(x->exp.(-x/(2*obs_noise_var)), [fine_grid_obs[1], fine_grid_obs[2]-fine_grid_obs[1], fine_grid_obs[3]-fine_grid_obs[2]])
	for j in eachindex(obs_interfaces)
		ax_j = Axis(fig_models[1,j], title=L"L_{%$(j-1)}", titlesize=20)
		contourf!(ax_j, fine_grid, fine_grid, fine_grid_dens[j], levels=contour_levels)
		scatter!(ax_j, ref_mean[1:1], ref_mean[2:2], color=:red, markersize=18)
	end
	Label(fig_models[0,:], "Unnormalized hierarchy of likelihoods", font=:bold, fontsize=20)
	save(img_prefix*"likelihoods_$(now()).pdf", fig_models)
	fig_models
end

# ╔═╡ 4915dfd6-5c16-4b9c-a70f-c85c674baab2
md"""### Ratio of minimum to maximum density values

Represents roughly how close each density is to uniform
"""

# ╔═╡ 7f85d410-223b-43ea-88e1-bb71be855143
minimum.(fine_grid_dens) ./ maximum.(fine_grid_dens)

# ╔═╡ a3202323-c805-40fd-bb73-0e5856a30d90
md"""
### Choose training points and calculate weights for those points
"""

# ╔═╡ 631051ae-1544-41db-b8d5-d0172ff86a05
function GetTrainingPoints(sample_method::Symbol, N_samps, dim)
	if sample_method == :quad
		N_pts_1d = floor(Int, sqrt(N_samps))
		return Utils.CreateTensorQuadrature(N_pts_1d, dim)
	elseif sample_method == :qmc
		train_pts, train_wts = QuasiMonteCarlo.sample(N_samps, dim, SobolSample()), fill(1/N_fromsamps, N_fromsamps)
		train_pts = eachcol(train_pts)
		return train_pts, train_wts
	elseif sample_method == :mc
		train_pts, train_wts = rand(rng, dim, N_samps), fill(1/N_samps, N_samps)
		train_pts = eachcol(train_pts)
		return train_pts, train_wts
	else
		@error "Unrecognized argument $sample_method"
	end
end

# ╔═╡ dc140caf-99eb-488f-914e-40ad79b03883
begin
	N_samps = 13^2
	Random.seed!(rng, 29482048)
	reference_dist = product_distribution([Uniform(),Uniform()])
	
	sample_method = :quad

	# Setup training points and weights
	train_pts, train_wts = GetTrainingPoints(sample_method, N_samps, dim)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts)

	# Observe each of the mesh sizes
	neg_log_likelihood1 = nothing
	if use_serialized
		neg_log_likelihood1_fname = Utils.find_most_recent_files(["neg_log_likelihood1"], readdir(serial_prefix), "jld2")
		@load joinpath(serial_prefix,neg_log_likelihood1_fname[]) neg_log_likelihood1
	else
		neg_log_likelihood1 = [observe(obs_interfaces[1], train_pts[:,j]) for j in axes(train_pts,2)]
		@save joinpath(serial_prefix,"neg_log_likelihood1_$(now()).jld2") neg_log_likelihood1
	end
end

# ╔═╡ 16763584-6bfd-4d36-a793-50eab0e25111
begin
	train_log_wts1 = -neg_log_likelihood1/(2*obs_noise_var) + log.(train_wts)
	train_wts1_first = exp.(train_log_wts1 .- log(sum(exp,train_log_wts1)))
	train_pts1, train_wts1 = Utils.quadratureESSThresh(train_pts, train_wts1_first)
	train_pts1*train_wts1
end

# ╔═╡ c989d3a9-0ec6-499f-8fb3-41d146dd73a3
begin
	fig_1_quad = Figure(size=(600,500))
	ax_1_quad = Axis(fig_1_quad[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, $\ell(0)$", aspect=1.)
	sc_1_quad = scatter!(train_pts1, color=train_wts1, markersize=20sqrt.(train_wts1/maximum(train_wts1)))
	Colorbar(fig_1_quad[1,2], sc_1_quad)
	save(img_prefix*"quad1_$(now()).pdf", fig_1_quad)
	fig_1_quad
end

# ╔═╡ dbdf4ace-6704-4406-a1d9-a2bcae4f5fb2
begin
	temper_beta=0.2
	integral_fcn = x-> exp(-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	mset = MultiIndexing.CreateTotalOrder(dim, 2)
	asg = AdaptiveSparseGrid(mset, (leja01_nested,leja01_nested), tol=1e-6, neg_tol=-1e-11)
	result, eval_dict, final_pts, final_wts = adaptiveIntegrate!(asg, integral_fcn, verbose=true)
	@info "" length(eval_dict)
end

# ╔═╡ 2169a9ee-8894-4793-a6e1-1d4e1f403973
begin
	wts1_adapt = [eval_dict[final_pts[:,j]]*final_wts[j] for j in axes(final_pts,2)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt, wts1_adapt = Utils.quadratureESSThresh(final_pts, wts1_adapt)
end

# ╔═╡ da926f8f-0498-47a1-982d-e0d72033c132
begin
	fig_1_quad_adapt = Figure(size=(600,500))
	ax_1_quad_adapt = Axis(fig_1_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(0)$", aspect=1.)
	sc_1_quad_adapt = scatter!(pts1_adapt, color=abs.(wts1_adapt), markersize=30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt))))
	Colorbar(fig_1_quad_adapt[1,2], sc_1_quad_adapt)
	save(img_prefix*"quad1_adaptive_$(now()).pdf", fig_1_quad_adapt)
	fig_1_quad_adapt
end

# ╔═╡ 9670e222-929b-48e7-8f7e-068614197ef8
trimap1_adapt, res1_adapt = Utils.TrainTransport_UniformRef(3, pts1_adapt, wts1_adapt, maxiters=500, nugget=1e-3)

# ╔═╡ a2fc8d73-73cb-4db9-9e74-9d46497ef7d4
begin
	pullback_trimap1_adapt = Utils.PullbackDistribution(trimap1_adapt, product_distribution([Uniform(), Uniform()]))
	pullback_pdf1_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf1_adapt, pullback_trimap1_adapt, fine_grid_mesh_mat)
	pullback_pdf1_adapt = reshape(pullback_pdf1_adapt, length(fine_grid),:)
	# scatter(Inverse(trimap1_adapt, zeros(0,5_000), rand(rng, 2, 5000)), color=(:red,0.2), axis=(;limits=(0.,1.,0.,1.)))
	fig_adapt1 = Figure(size=(800,500))
	ax_adapt1 = Axis(fig_adapt1[1,1], title="trimap", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt2 = Axis(fig_adapt1[1,2], title="ratio", aspect=1., limits=(0.,1.,0.,1.))
	contourf!(ax_adapt1, fine_grid, fine_grid, pullback_pdf1_adapt)
	cf_1 = contourf!(ax_adapt2, fine_grid, fine_grid, exp.(-(fine_grid_obs[1] .- minimum(fine_grid_obs[1]))/(2obs_noise_var)) ./ pullback_pdf1_adapt )
	Colorbar(fig_adapt1[1,3], cf_1, label="Ratio colorbar")
	fig_adapt1
end

# ╔═╡ d1dc3c42-e44d-4cc5-848f-d1067e01e762
begin
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		if exp(log_likelihood) < 1e-8
			return 0.
		end
		Distributions.logpdf!(log_pullback, pullback_trimap1_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	# integral_fcn2 = x-> exp(-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	mset2 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg2 = AdaptiveSparseGrid(mset2, (leja01_nested,leja01_nested), tol=1e-8, neg_tol=-5e-9)
	result2, eval_dict2, final_pts2_ref, final_wts2_ref = adaptiveIntegrate!(asg2, integral_fcn2, verbose=true)
	@info "" length(eval_dict2)
end

# ╔═╡ 07a5e36d-641f-4029-a507-deadb5ed90fb
begin
	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	final_pts2 = Inverse(trimap1_adapt, zeros(0,size(final_pts2_ref,2)), final_pts2_ref)
	pts2_adapt, wts2_adapt = Utils.quadratureESSThresh(final_pts2, wts2_adapt)
end

# ╔═╡ c6fa5047-ceff-4560-b49e-8819284479fa
begin
	fig_2_quad_adapt = Figure(size=(600,500))
	ax_2_quad_adapt = Axis(fig_2_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(1)$", aspect=1.)
	sc_2_quad_adapt = scatter!(pts2_adapt, color=abs.(wts2_adapt), markersize=30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt))))
	Colorbar(fig_2_quad_adapt[1,2], sc_2_quad_adapt)
	save(img_prefix*"quad2_adaptive_$(now()).pdf", fig_2_quad_adapt)
	fig_2_quad_adapt
end

# ╔═╡ aa0513cf-386f-4d42-a92e-b57f68b31e7b
trimap2_adapt, res2_adapt = Utils.TrainTransport_UniformPullbackRef(8, pts2_adapt, wts2_adapt, trimap1_adapt, maxiters=100, L2_penalty=order->1e-3*(order-1)^2, nugget=1e-2)

# ╔═╡ 2e78c84c-035d-49c9-b5cc-fb59279d8ffb
md"### Set up transport map training"

# ╔═╡ 02e4fd60-3f70-4f1b-aa6b-83c958b9c7d5
begin
	maxOrder = 8
	trimap1, res1 = Utils.TrainTransport_UniformRef(maxOrder, train_pts1, train_wts1)
end

# ╔═╡ c4244d9b-78d7-4c7d-a612-65e9c992da84
begin
	ref_distribution = product_distribution([Uniform(), Uniform()])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1, ref_distribution)
end

# ╔═╡ 4f1e4b8d-e65c-40fe-9a98-4fa251f38909
begin
	trimap2_comp_adapt = ComposedMap([trimap2_adapt, trimap1_adapt])
	pullback_trimap2_adapt = Utils.PullbackDistribution(trimap2_comp_adapt, ref_distribution)
end

# ╔═╡ 83dfa25e-9bf8-4bc2-8842-0a86a119feaa
begin
	pullback_logpdf2_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf2_adapt, pullback_trimap2_adapt, fine_grid_mesh_mat)
	pullback_logpdf2_adapt = reshape(pullback_logpdf2_adapt, length(fine_grid),:)
	logratio_plot2 = pullback_logpdf2_adapt - log.(fine_grid_dens[1])
	fig_adapt2 = Figure(size=(1400,500))
	ax_adapt21 = Axis(fig_adapt2[1,1], title="trimap", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt22 = Axis(fig_adapt2[1,2], title="true", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt_logratio = Axis(fig_adapt2[1,3], title="log-ratio", aspect=1., limits=(0.,1.,0.,1.))
	contourf!(ax_adapt21, fine_grid, fine_grid, exp.(pullback_logpdf2_adapt))
	contourf!(ax_adapt22, fine_grid, fine_grid, fine_grid_dens[1])
	contourf!(ax_adapt_logratio, fine_grid, fine_grid, logratio_plot2)
	fig_adapt2
end

# ╔═╡ f629af4a-5e54-4333-b138-e7599a6216d8
begin
	density_floor = 1e-5
	function integral_fcn3(x)
		# global border_count3
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		# @info "" x
		pullback_x = Inverse(trimap2_comp_adapt, prefix, x_mat)
		# @info "" pullback_x
		log_likelihood = -observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		
		if exp(log_likelihood) < density_floor
			# border_count3 += 1
			return 0.
		end
		# @info "" log_likelihood
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap2_adapt, pullback_x)
		# @info "" log_pullback[]
		exp(log_likelihood - log_pullback[])
	end
	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg3 = AdaptiveSparseGrid(mset3, (leja01_nested,leja01_nested), tol=1e-6, neg_tol=-5e-7)
	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
	# final_pts3_ref, final_wts3_ref = SmolyakQuadrature(mset3, leja01_nested)
	@info "" length(eval_dict3)
end

# ╔═╡ 6ba1e78f-6671-4cc3-b273-85fa878c4bc9
begin
	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	final_pts3 = Inverse(trimap2_comp_adapt, zeros(0,length(wts3_adapt)), final_pts3_ref)
	pts3_adapt, wts3_adapt = Utils.quadratureESSThresh(final_pts3, wts3_adapt)
end

# ╔═╡ e949e43f-960a-40ae-91f7-16fee520777c
begin
	fig_3_quad_adapt = Figure(size=(600,500))
	ax_3_quad_adapt = Axis(fig_3_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(2)$", aspect=1.)
	sc_3_quad_adapt = scatter!(pts3_adapt, color=abs.(wts3_adapt), markersize=30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt))))
	Colorbar(fig_3_quad_adapt[1,2], sc_3_quad_adapt)
	save(img_prefix*"quad3_adaptive_$(now()).pdf", fig_3_quad_adapt)
	fig_3_quad_adapt
end

# ╔═╡ 83f9da7c-d929-4db4-9839-162ce0f881b0
trimap3_adapt, res3_adapt = Utils.TrainTransport_UniformPullbackRef(4, pts3_adapt, wts3_adapt, trimap2_comp_adapt, maxiters=100, L2_penalty=order->1e-3)

# ╔═╡ 30cc6ba2-1824-4e52-b27c-d7b53970f3b3
begin
	trimap3_comp_adapt = ComposedMap([trimap3_adapt, trimap2_adapt, trimap1_adapt])
	pullback_trimap3_adapt = Utils.PullbackDistribution(trimap3_comp_adapt, ref_distribution)
end

# ╔═╡ 34fa02cb-61a9-4181-81e2-fa5c0defedd8
begin
	pullback_logpdf3_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf3_adapt, pullback_trimap3_adapt, fine_grid_mesh_mat)
	pullback_logpdf3_adapt = reshape(pullback_logpdf3_adapt, length(fine_grid),:)
	log_true3 = -(fine_grid_obs[2] .- maximum(fine_grid_obs[2]))/(2obs_noise_var)
	fig_adapt3 = Figure(size=(1400,500))
	ax_adapt31 = Axis(fig_adapt3[1,1], title="trimap", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt32 = Axis(fig_adapt3[1,2], title="true", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt_ratio = Axis(fig_adapt3[1,3], title="log-ratio", aspect=1., limits=(0.,1.,0.,1.))
	contourf!(ax_adapt31, fine_grid, fine_grid, exp.(pullback_logpdf3_adapt))
	contourf!(ax_adapt32, fine_grid, fine_grid, exp.(log_true3))
	contourf!(ax_adapt_ratio, fine_grid, fine_grid, pullback_logpdf3_adapt-log_true3)
	fig_adapt3
end

# ╔═╡ a8021b36-510c-42ff-9c35-7d017e0223e6
begin
	border_count = 0
	function integral_fcn4(x)
		global border_count
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap3_comp_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		if exp(log_likelihood) < density_floor
			return 0.
		end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap3_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset4 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg4 = AdaptiveSparseGrid(mset4, (leja01_nested,leja01_nested), tol=1e-6, neg_tol=-5e-7)
	result4, eval_dict4, final_pts4_ref, final_wts4_ref = adaptiveIntegrate!(asg4, integral_fcn4, verbose=true)
	@info "" length(eval_dict4) border_count
end

# ╔═╡ 39909e20-6d1c-412a-93c0-4bf83d01a72e
begin
	wts4_adapt = [eval_dict4[final_pts4_ref[:,j]]*final_wts4_ref[j] for j in eachindex(final_wts4_ref)]
	wts4_adapt /= sum(wts4_adapt)
	final_pts4 = Inverse(trimap3_comp_adapt, zeros(0,length(wts4_adapt)), final_pts4_ref)
	pts4_adapt, wts4_adapt = Utils.quadratureESSThresh(final_pts4, wts4_adapt)
end

# ╔═╡ 8958149d-f85a-46ab-b257-2a527285f87f
begin
	fig_4_quad_adapt = Figure(size=(600,500))
	ax_4_quad_adapt = Axis(fig_4_quad_adapt[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Adapted Training Quadrature, $\ell(3)$", aspect=1.)
	sc_4_quad_adapt = scatter!(pts4_adapt, color=abs.(wts4_adapt), markersize=30sqrt.(abs.(wts4_adapt)/maximum(abs.(wts4_adapt))))
	Colorbar(fig_4_quad_adapt[1,2], sc_4_quad_adapt)
	save(img_prefix*"quad4_adaptive_$(now()).pdf", fig_4_quad_adapt)
	fig_4_quad_adapt
end

# ╔═╡ 33b5b049-e6ed-40a0-9b97-cc3c8b69fe89
trimap4_adapt, res4_adapt = Utils.TrainTransport_UniformPullbackRef(2, pts4_adapt, wts4_adapt, trimap3_comp_adapt, maxiters=100, L2_penalty=order->1e-3)

# ╔═╡ bae6c245-9bb9-4632-8b45-1094934a3609
begin
	trimap4_comp_adapt = ComposedMap([trimap4_adapt, trimap3_adapt, trimap2_adapt, trimap1_adapt])
	pullback_trimap4_adapt = Utils.PullbackDistribution(trimap4_comp_adapt, ref_distribution)
end

# ╔═╡ c7e3894e-1cbf-4686-9980-79810b726c43
begin
	pullback_logpdf4_adapt = zeros(size(fine_grid_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf4_adapt, pullback_trimap4_adapt, fine_grid_mesh_mat)
	pullback_logpdf4_adapt = reshape(pullback_logpdf4_adapt, length(fine_grid),:)
	fig_adapt4 = Figure(size=(1400,500))
	ax_adapt41 = Axis(fig_adapt4[1,1], title="trimap", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt42 = Axis(fig_adapt4[1,2], title="true", aspect=1., limits=(0.,1.,0.,1.))
	ax_adapt4_ratio = Axis(fig_adapt4[1,3], title="log-ratio", aspect=1., limits=(0.,1.,0.,1.))
	log_true4 = -(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2obs_noise_var)
	contourf!(ax_adapt41, fine_grid, fine_grid, exp.(pullback_logpdf4_adapt))
	contourf!(ax_adapt42, fine_grid, fine_grid, exp.(log_true4))
	ratio_plot4 = pullback_logpdf4_adapt - log_true4
	contourf!(ax_adapt4_ratio, fine_grid, fine_grid, ratio_plot4)
	fig_adapt4
end

# ╔═╡ 97915b5b-9442-436d-9b92-6242f5858ec5
begin
	fig_contour1 = Figure(size=(900,500))
	ax_contour_pullback1 = Axis(fig_contour1[1,1], title= L"Pullback density $S^\sharp_0\eta(\theta_1, \theta_2)$", xlabel=L"\theta_1", ylabel=L"\theta_2", aspect=1.)
	ax_contour_true1 = Axis(fig_contour1[1,2], title=L"True density $\pi_0(\theta_1,\theta_2)$", xlabel=L"\theta_1", aspect=1.)
	pullback_pdf1 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf1, pullback_trimap1, fine_grid_mesh_mat)
	pullback_pdf1 = reshape(pullback_pdf1, length(fine_grid),:)
	contourf!(ax_contour_pullback1, fine_grid, fine_grid, pullback_pdf1)
	contourf!(ax_contour_true1, fine_grid, fine_grid, fine_grid_dens[1])
	save("/root/figs/diffusion_single/pullback1_$(now()).pdf", fig_contour1)
	fig_contour1
end

# ╔═╡ 83de010c-738f-4b3d-945a-423a1803da77
begin
	N_samps_2 = 5^2
	train_pts2_ref, train_wts2_ref = GetTrainingPoints(sample_method, N_samps_2, dim)
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps_2 = length(train_wts2_ref)

	train_pts2_first = Inverse(trimap1, zeros(0, N_samps_2), train_pts2_ref)
	
	# Observe each of the mesh sizes
	log_likelihood2_lo = zeros(size(train_pts2_first,2))
	logpdf!(log_likelihood2_lo, pullback_trimap1, train_pts2_first)
	log_likelihood2_hi = [-observe(obs_interfaces[2], train_pts2_first[:,j])/(2*obs_noise_var) for j in axes(train_pts2_first,2)]
	log_likelihood2 = log_likelihood2_hi - log_likelihood2_lo
end

# ╔═╡ 274a3b32-95f7-4b30-9154-e532cf38c39c
begin # Only train on wts that contribute more than x% of total mass
	train_log_wts2 = log_likelihood2 + log.(train_wts2_ref)
	train_wts2_first = exp.(train_log_wts2 .- log(sum(exp,train_log_wts2)))
	train_pts2, train_wts2 = Utils.quadratureESSThresh(train_pts2_first, train_wts2_first)	
end

# ╔═╡ 5f6aa032-3ec3-4c7f-94ea-6faf43d1a4ad
begin
	fig_2_quad = Figure(size=(600,500))
	ax_2_quad = Axis(fig_2_quad[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, $\ell(1)$", aspect=1.)
	sc_2_quad = scatter!(train_pts2, color=train_wts2, markersize=20sqrt.(train_wts2/maximum(train_wts2)))
	Colorbar(fig_2_quad[1,2], sc_2_quad)
	save("/root/figs/diffusion_single/quad2_$(now()).pdf", fig_2_quad)
	fig_2_quad
end

# ╔═╡ e91e4025-77ec-4b5e-887e-f3742735c732
md"""
### Composed loss:
We use reference distribution $\eta_2 = S_1^\sharp\eta_1$. Then our loss function becomes
```math
\begin{align*}
\mathcal{L}_2[S_2] &= \int\log\frac{\pi}{S_2^\sharp\eta_2}d\pi\\
&= C - \int \log[S^\sharp_2 \eta_2]\ d\pi\\
&= C - \int \log[\eta_2(S_2(x))]+\log|\nabla S_2|d\pi\\
&= C - \int \log[S_1^\sharp\eta](S_2(x)) + \log|\nabla S_2|\ d\pi\\
&= C - \int \log\eta(S_1(S_2(x))) + \log|\nabla S_1(S_2(x))| + \log|\nabla S_2(x)|\ d\pi\\
&\sim -\int \left[\log|\nabla S_1(S_2(x))| + \log|\nabla S_2(x)|\right]\ \frac{\pi_2(y|x)}{\pi_1(y|x)}S_1^\sharp\eta(x),
\end{align*}
```
where the last step ignores the constant $C$ and notes that $\log\eta(\cdot)\equiv 0$. Then,
```math
\nabla_\theta \mathcal{L}_2[S_2] = -\int\nabla_\theta(\log|\nabla S_1(S_2(x;\theta)) + \log|\nabla S_2(x;\theta)|)\ \frac{\pi_2(y|x)}{\pi_1(y|x)}S_1^\sharp\eta(x)
```

The trick here is calculating
```math
\nabla_\theta \log|\nabla S_1(S_2(x;\theta))| = \Big[\nabla \log|\nabla S_1(t)|\Big]^\top_{t=S_2(x;\theta)}\nabla_\theta S_2(x;\theta),
```
where $\nabla\log|\nabla S_1(\cdot)|:\mathbb{R}^d\to\mathbb{R}^d$ and $\nabla_\theta S_2:\mathbb{R}^d\times\mathbb{R}^T\to\mathbb{R}^{d\times T}$
"""

# ╔═╡ e7e192b2-fcd5-4e40-a5b9-82cdc9bc441b
trimap2, res2 = Utils.TrainTransport_UniformPullbackRef(3, train_pts2, train_wts2, trimap1, L2_penalty=order->1e-1*(order-1)^2)

# ╔═╡ 3bd48d91-09a4-496f-a139-2c7a75db1e75
begin
	trimap2_comp = ComposedMap([trimap2, trimap1])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
end

# ╔═╡ 1aaf4f48-7dab-4c83-aa32-f617909bba76
begin
	fig_contour2 = Figure(size=(900,500))
	ax_contour_pullback2 = Axis(fig_contour2[1,1], title= L"Pullback density $(S_1\circ S_0)^\sharp\eta$", aspect=1.)
	ax_contour_true2 = Axis(fig_contour2[1,2], title=L"True density $\pi_1(\theta_1,\theta_2)$", aspect=1.)
	pullback_pdf2 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf2, pullback_trimap2, fine_grid_mesh_mat)
	pullback_pdf2 = reshape(pullback_pdf2, length(fine_grid),:)
	contourf!(ax_contour_pullback2, fine_grid, fine_grid, pullback_pdf2)
	contourf!(ax_contour_true2, fine_grid, fine_grid, exp.(-fine_grid_obs[2]/(obs_noise_var*2)))
	save("/root/figs/diffusion_single/pullback2_$(now()).pdf", fig_contour2)
	fig_contour2
end

# ╔═╡ f5d2b2c0-13eb-4f18-9252-c4e7b472b1f0
begin
	prefix_mean = zeros(0, length(wts_quad_mean))
	coarse_pullback = Inverse(trimap1, prefix_mean, pts_quad_mean)
	fine_pullback = Inverse(trimap2, prefix_mean, coarse_pullback)
	eval_mean1 = coarse_pullback*wts_quad_mean
	eval_mean2 = fine_pullback*wts_quad_mean
	relerr = (est, tru)->sqrt(sum(abs2, est-tru)/sum(abs2,tru))
	importance_mean1 = train_pts1*train_wts1
	importance_mean2 = train_pts2*train_wts2
	quad_err1, quad_err2, importance_error2, importance_error1 = relerr.((eval_mean1, eval_mean2, importance_mean2, importance_mean1), (ref_mean,))
	(;true_mean = ref_mean, eval_mean1, quad_err1, eval_mean2, quad_err2, importance_error1, importance_error2)
end

# ╔═╡ 2fff920e-f270-4c73-b834-db2ac7265c8e
begin
	N_samps_3 = 3^2
	train_pts3_ref, train_wts3_ref = GetTrainingPoints(sample_method, N_samps_3, 2)
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps_3 = length(train_wts3_ref)

	train_pts3_first = Inverse(trimap2_comp, zeros(0, N_samps_3), train_pts3_ref)
	
	# Observe each of the mesh sizes
	log_likelihood3_lo = zeros(N_samps_3)
	logpdf!(log_likelihood3_lo, pullback_trimap2, train_pts3_first)
	log_likelihood3_hi = [-observe(obs_interfaces[3], train_pts3_first[:,j])/(2*obs_noise_var) for j in 1:N_samps_3]
	log_likelihood3 = log_likelihood3_hi - log_likelihood3_lo
end

# ╔═╡ 44da59f5-b8e5-4366-92a5-650bc0b11395
begin # Only train on wts that contribute more than x% of total mass
	train_log_wts3 = log_likelihood3 + log.(train_wts3_ref)
	train_wts3_first = exp.(train_log_wts3 .- log(sum(exp,train_log_wts3)))
	train_pts3, train_wts3 = Utils.quadratureESSThresh(train_pts3_first, train_wts3_first)
end

# ╔═╡ 4e37ce43-1701-415e-b18b-2e93f1500f1c
begin
	fig_3_quad = Figure(size=(600,500))
	ax_3_quad = Axis(fig_3_quad[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, $\ell(2)$", aspect=1.)
	sc_3_quad = scatter!(train_pts3, color=train_wts3, markersize=20sqrt.(train_wts3/maximum(train_wts3)))
	Colorbar(fig_3_quad[1,2], sc_3_quad)
	save("/root/figs/diffusion_single/quad3_$(now()).pdf", fig_3_quad)
	fig_3_quad
end

# ╔═╡ 425ed916-f72e-44fa-83d5-9f4516193b57
trimap3, res3 = Utils.TrainTransport_UniformPullbackRef(1, train_pts3, train_wts3, trimap2_comp)

# ╔═╡ d81545cc-0430-482c-817b-194f1f6b2032
begin
	### Create composed transport map $\overline{S}_2$ and its pullback distribution
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
end

# ╔═╡ c188801b-527b-4079-adfd-2fd91da86c56
begin
	fig_contour3 = Figure(size=(900,500))
	ax_contour_pullback3 = Axis(fig_contour3[1,1], title= L"Pullback density $(S_2\circ S_1\circ S_0)^\sharp\eta(\theta_1,\theta_2)$", xlabel=L"\theta_1", ylabel=L"\theta_2", aspect=1.)
	ax_contour_true3 = Axis(fig_contour3[1,2], title=L"True density $\pi_2(\theta_1,\theta_2)$", xlabel=L"\theta_1", aspect=1.)
	pullback_pdf3 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf3, pullback_trimap3, fine_grid_mesh_mat)
	pullback_pdf3 = reshape(pullback_pdf3, length(fine_grid),:)
	contourf!(ax_contour_pullback3, fine_grid, fine_grid, pullback_pdf3)
	contourf!(ax_contour_true3, fine_grid, fine_grid, exp.(-fine_grid_obs[3]/(obs_noise_var*2)))
	save("/root/figs/diffusion_single/pullback3_$(now()).pdf", fig_contour3)
	fig_contour3
end

# ╔═╡ 23152e1d-263e-4697-a3ea-1a65132d2027
begin
	finest_pullback = Inverse(trimap3, prefix_mean, fine_pullback)
	eval_mean3 = finest_pullback*wts_quad_mean
	importance_mean3 = train_pts3*train_wts3
	quad_err3, importance_error3 = relerr.((eval_mean3, importance_mean3), (ref_mean,))
	(;true_mean = ref_mean, eval_mean1, eval_mean2, eval_mean3, importance_error1, importance_error2, importance_error3, quad_err1, quad_err2, quad_err3)
end

# ╔═╡ 5c6ad117-82f2-457c-8519-a2fae033f1d0
md"""
Quadrature error of $\overline{S}_0^\sharp\eta$ on reference mean grid: $(round(quad_err1, sigdigits=6))

Quadrature error of $\overline{S}_1^\sharp\eta$ on reference mean grid: $(round(quad_err2, sigdigits=6))

Quadrature error of $\overline{S}_2^\sharp\eta$ on reference mean grid: $(round(quad_err3, sigdigits=6))
"""

# ╔═╡ Cell order:
# ╠═9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
# ╟─10024cae-208d-4f82-805c-57dfa7c02394
# ╠═114e666a-42fe-4aff-89aa-64ec6ca28b71
# ╠═8da63a30-82a8-434a-b690-bc88b7d5558e
# ╠═722ac585-5bac-4194-8677-534be9b914bc
# ╟─06e468f2-0d57-4528-b567-3ce0e48f7d67
# ╠═605d4221-3fe1-4e6a-9ab3-5b8f2970194e
# ╟─148b7ffe-cdaa-400e-bd73-4a5f79ba2a67
# ╠═44ac39ea-213f-4283-ab88-1a8967f4d507
# ╟─48cc8ea1-b70b-4558-ba13-6fe72dfc1297
# ╠═c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╠═d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╟─af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╠═7f85d410-223b-43ea-88e1-bb71be855143
# ╟─a3202323-c805-40fd-bb73-0e5856a30d90
# ╠═631051ae-1544-41db-b8d5-d0172ff86a05
# ╠═dc140caf-99eb-488f-914e-40ad79b03883
# ╠═16763584-6bfd-4d36-a793-50eab0e25111
# ╟─c989d3a9-0ec6-499f-8fb3-41d146dd73a3
# ╠═dbdf4ace-6704-4406-a1d9-a2bcae4f5fb2
# ╠═2169a9ee-8894-4793-a6e1-1d4e1f403973
# ╠═da926f8f-0498-47a1-982d-e0d72033c132
# ╠═9670e222-929b-48e7-8f7e-068614197ef8
# ╠═a2fc8d73-73cb-4db9-9e74-9d46497ef7d4
# ╠═d1dc3c42-e44d-4cc5-848f-d1067e01e762
# ╠═07a5e36d-641f-4029-a507-deadb5ed90fb
# ╠═c6fa5047-ceff-4560-b49e-8819284479fa
# ╠═aa0513cf-386f-4d42-a92e-b57f68b31e7b
# ╠═4f1e4b8d-e65c-40fe-9a98-4fa251f38909
# ╠═83dfa25e-9bf8-4bc2-8842-0a86a119feaa
# ╠═f629af4a-5e54-4333-b138-e7599a6216d8
# ╠═6ba1e78f-6671-4cc3-b273-85fa878c4bc9
# ╠═e949e43f-960a-40ae-91f7-16fee520777c
# ╠═83f9da7c-d929-4db4-9839-162ce0f881b0
# ╠═30cc6ba2-1824-4e52-b27c-d7b53970f3b3
# ╠═34fa02cb-61a9-4181-81e2-fa5c0defedd8
# ╠═a8021b36-510c-42ff-9c35-7d017e0223e6
# ╠═39909e20-6d1c-412a-93c0-4bf83d01a72e
# ╠═8958149d-f85a-46ab-b257-2a527285f87f
# ╠═33b5b049-e6ed-40a0-9b97-cc3c8b69fe89
# ╠═bae6c245-9bb9-4632-8b45-1094934a3609
# ╠═c7e3894e-1cbf-4686-9980-79810b726c43
# ╟─2e78c84c-035d-49c9-b5cc-fb59279d8ffb
# ╠═02e4fd60-3f70-4f1b-aa6b-83c958b9c7d5
# ╠═c4244d9b-78d7-4c7d-a612-65e9c992da84
# ╠═97915b5b-9442-436d-9b92-6242f5858ec5
# ╠═83de010c-738f-4b3d-945a-423a1803da77
# ╠═274a3b32-95f7-4b30-9154-e532cf38c39c
# ╟─5f6aa032-3ec3-4c7f-94ea-6faf43d1a4ad
# ╟─e91e4025-77ec-4b5e-887e-f3742735c732
# ╠═e7e192b2-fcd5-4e40-a5b9-82cdc9bc441b
# ╠═3bd48d91-09a4-496f-a139-2c7a75db1e75
# ╟─1aaf4f48-7dab-4c83-aa32-f617909bba76
# ╠═f5d2b2c0-13eb-4f18-9252-c4e7b472b1f0
# ╠═2fff920e-f270-4c73-b834-db2ac7265c8e
# ╠═44da59f5-b8e5-4366-92a5-650bc0b11395
# ╟─4e37ce43-1701-415e-b18b-2e93f1500f1c
# ╠═425ed916-f72e-44fa-83d5-9f4516193b57
# ╠═d81545cc-0430-482c-817b-194f1f6b2032
# ╠═c188801b-527b-4079-adfd-2fd91da86c56
# ╠═23152e1d-263e-4697-a3ea-1a65132d2027
# ╟─5c6ad117-82f2-457c-8519-a2fae033f1d0
