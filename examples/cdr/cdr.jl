### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 71b6f868-34b5-11ef-169a-615ede727cae
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ 5d8d3bf4-aaef-491c-8575-ca3755d5d020
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, PlutoUI, JLD2, SparseQuadrature; import MultiIndexing

# ╔═╡ c51f8c9d-2177-47a3-a978-f38d32865d5b
using KernelDensity

# ╔═╡ 3dee34b6-7e91-4223-bfad-6125c88212ae
begin
	rng = Xoshiro(8230482)
	img_prefix = "/root/figs/cdr/"
	include("../utils.jl")
end;

# ╔═╡ 4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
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

# ╔═╡ 0bc40561-68a6-4aaf-a8c6-522e293e591c
serial_prefix = joinpath(img_prefix,"serial/"); function saveFigure(fname::AbstractString, figure)
	save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
end

# ╔═╡ 65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
begin
	sensor_data = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
end;

# ╔═╡ f5af1a6b-4da7-43f8-b8db-7dd6b53ee1ef
md"## Actual solution observed on grid"

# ╔═╡ 03beb814-a82d-4f4b-8857-55d3ef6040d1
begin
	time = Observable(1)
	data_t = @lift sensor_data[2:end,$time]
	fig, ax, pl = heatmap(sensor_loc[:,1], sensor_loc[:,2], data_t, figure=(;size=(300,250)))
	Colorbar(fig[1,2], pl)
	soln_recording_fname = img_prefix*"true_soln_$(now()).mp4"
	record(fig, soln_recording_fname, 1:size(sensor_data,2), framerate=5) do i
		time[] = i
	end
	PlutoUI.LocalResource(soln_recording_fname)
end

# ╔═╡ d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos1", "ypos1","xpos2", "ypos2"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	# obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.4^2
	dim = length(params)
	use_serialized = true
end; md"### Initialize variables and MrHyDE models"

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	N_fine_grid_1d = 6
	fine_grid = range(0, 1, length=N_fine_grid_1d)
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid),length(params)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	if use_serialized
		fine_grid_obs_fname = Utils.find_most_recent_files(["fine_grid_obs"], readdir(img_prefix), "jld2")
		@load img_prefix*fine_grid_obs_fname[] fine_grid_obs
	else
		fine_grid_obs_fname = img_prefix*"fine_grid_obs_$(now()).jld2"
		fine_grid_obs = [map( Base.Fix1(observe, interface), fine_grid_mesh) for interface in obs_interfaces]
		@save fine_grid_obs_fname fine_grid_obs
	end
end;

# ╔═╡ 7fa2073b-7703-4b06-aac1-9d385a31715e
marginals_1d_evals, marginals_2d_evals = Utils.get_all_marginal_densities(exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))/(2*obs_noise_var)))

# ╔═╡ b13d7a69-854f-4011-9b74-c29673c5b6d5
density_plot_0 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals, marginals_2d_evals, "density_evals_1", img_prefix, title=L"True likelihood, $\pi_0$", hidedecorations=true)

# ╔═╡ 52333d77-8b3d-49a9-8c73-6c7948b4daa1
begin
	diff_obs_2 = fine_grid_obs[2] - fine_grid_obs[1]
	ratio_dens_2 = exp.(-(diff_obs_2 .- minimum(diff_obs_2))/(2*obs_noise_var))
	marginals_1d_evals_ratio2, marginals_2d_evals_ratio2 = Utils.get_all_marginal_densities(ratio_dens_2)
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_ratio2, marginals_2d_evals_ratio2, "density_evals_ratio2", img_prefix, title=L"True likelihood ratio, $\pi_1/\pi_0$")
end

# ╔═╡ 28b20fc2-488b-425c-a27b-dba40a8ae1e3
begin
	dens_2 = exp.(-(fine_grid_obs[2] .- minimum(fine_grid_obs[2]))/(2*obs_noise_var))
	marginals_1d_evals_2, marginals_2d_evals_2 = Utils.get_all_marginal_densities(dens_2)
	density_plot_2 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_2, marginals_2d_evals_2, "density_evals_2", img_prefix, title=L"True likelihood $\pi_1$", hidedecorations=true)
end

# ╔═╡ d3bcfe30-91e9-4bf1-bf3d-6e817a835ab6
begin
	diff_obs_3 = fine_grid_obs[3] - fine_grid_obs[2]
	ratio_dens_3 = exp.(-(diff_obs_3 .- minimum(diff_obs_3))/(2*obs_noise_var))
	marginals_1d_evals_ratio3, marginals_2d_evals_ratio3 = Utils.get_all_marginal_densities(ratio_dens_3)
	density_ratio3_plot = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_ratio3, marginals_2d_evals_ratio3, "density_evals_ratio3", img_prefix, title=L"True likelihood ratio, $\pi_2/\pi_1$")
end

# ╔═╡ c59883e5-aefd-464c-af01-5742c0210ad1
begin
	dens_3 = exp.(-(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2*obs_noise_var))
	marginals_1d_evals_3, marginals_2d_evals_3 = Utils.get_all_marginal_densities(dens_3)
	density_plot_3 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_3, marginals_2d_evals_3, "density_evals_3", img_prefix, title=L"True likelihood $\pi_2$", hidedecorations=true)
end

# ╔═╡ d0921384-1ee5-4f0c-9c2e-387a1f5a1292
begin
	temper_beta=0.2
	tol0 = 1e-4
	function integral_fcn0(x)
		exp(-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	end
	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg0 = AdaptiveSparseGrid(mset0, (leja01_nested,leja01_nested,leja01_nested,leja01_nested), tol=tol0, neg_tol=-tol0)
	result0, eval_dict0, final_pts0, final_wts0 = adaptiveIntegrate!(asg0, integral_fcn0, verbose=true)
	@info "" length(eval_dict0)
end

# ╔═╡ 98ba7d89-4512-40a6-9982-c0626b233714
begin
	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt, wts0_adapt = Utils.quadratureESSThresh(final_pts0, wts0_adapt)
	@info "We keep $(length(wts0_adapt)) quadrature points"
end

# ╔═╡ 0e89d55c-ca6d-4ec5-b254-8975c3ccaf2e
begin
	fig_adapt_quad0 = Figure(size=(800,850))
	gl_adapt_quad0 = fig_adapt_quad0[1,1] = GridLayout()
	pts0_markersize = 30sqrt.(abs.(wts0_adapt)/maximum(abs.(wts0_adapt)))
	Utils.scattermat(pts0_adapt, color=wts0_adapt, add_hist=false, markersize = pts0_markersize, lims=(-0.05,1.05), title="ASG Points+weights", gridlayout = gl_adapt_quad0)
	Colorbar(fig_adapt_quad0[1,2], colorrange=extrema(wts0_adapt))
	fig_adapt_quad0
end

# ╔═╡ 2999ce0e-8cf6-481e-8f6d-f26900d6633e
begin
	max_order_0 = 3
	trimap0, _ = Utils.TrainTransport_UniformRef(max_order_0, pts0_adapt, wts0_adapt, maxiters=100, L2_penalty=order->1e-1*(order-1)^2)
end

# ╔═╡ fea5d9dc-b45e-401e-9ac0-d1442ba380e6
pullback_trimap0 = Utils.PullbackDistribution(trimap0, product_distribution(fill(Uniform(), dim)))

# ╔═╡ de3e8007-0c67-4548-98c8-c32287abbed1
Inverse(trimap0, zeros(0,1), fill(0.5,4,1))

# ╔═╡ f4b7667d-cf74-4e47-9765-37b367d9e0ce
begin
	fine_grid_pullback = 0:0.2:1.0
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid_pullback),dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	pullback_logpdf0 = nothing
	if !use_serialized
		pullback_logpdf0_fname = find_most_recent_files(["pullback_logpdf0"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf0_fname[]) pullback_logpdf0
	else
		pullback_logpdf0 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf0, pullback_trimap0, fine_grid_pullback_mesh_mat)
		pullback_logpdf0 = reshape(pullback_logpdf0, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf0_fname = joinpath(img_prefix,"pullback_logpdf0_$(now()).jld2")
		@save pullback_logpdf0_fname pullback_logpdf0
	end
	marginals_1d_pullback0, marginals_2d_pullback0 = Utils.get_all_marginal_densities(exp.(pullback_logpdf0))
end

# ╔═╡ f052f450-53f3-4a01-8f8a-9f178b0b9592
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback0, marginals_2d_pullback0, "pullback_evals0", img_prefix, title=L"S^\sharp_0\eta", hidedecorations=true)

# ╔═╡ 0bedc3f8-7dce-4fe5-a029-82b29854f5e3
begin
	marginals_1d_evals_0, marginals_2d_evals_0 = Utils.get_all_marginal_densities(exp.(-temper_beta*(fine_grid_obs[1].-minimum(fine_grid_obs[1]))/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_0, marginals_2d_evals_0, "target_evals0", img_prefix, title=L"\pi_0", hidedecorations=true)
end

# ╔═╡ f9ffc80f-a7a9-4fc7-a135-10b069e05b37
density_plot_0

# ╔═╡ 0763fb9c-a76a-4076-87a9-3f34a0b3970e
# ╠═╡ disabled = true
#=╠═╡
begin
	N_samps = 8^4
	Random.seed!(rng, 29482048)
	reference_dist = product_distribution([Uniform(),Uniform()])
	
	sample_method = :quad

	# Setup training points and weights
	train_pts1_first, train_wts1_prior = GetTrainingPoints(sample_method, N_samps)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts1_prior)
end;
  ╠═╡ =#

# ╔═╡ 0d966d69-ceb5-4a3a-8914-36c1db16c8d4
#=╠═╡
train_pts1 = train_wts1 = nothing; if !use_serialized # Only train on wts that contribute more than x% of total mass
	# Observe each of the mesh sizes
	neg_log_likelihood1 = [observe(obs_interfaces[1], train_pts1_first[:,j]) for j in axes(train_pts1_first,2)]
	
	train_log_wts1_first = -neg_log_likelihood1/(2*obs_noise_var) + log.(train_wts1_prior)
	train_wts1_first = exp.(train_log_wts1_first .- log(sum(exp,train_log_wts1_first)))
	
	wt_thresh = 1e-4
	keep_wts1 = train_wts1_first .> wt_thresh
	train_wts1 = train_wts1_first[keep_wts1]
	train_pts1 = train_pts1_first[:,keep_wts1]
	
	relerr = m->sqrt(sum(abs2, m - ref_mean)/sum(abs2, ref_mean))
	train_pts1_mat = train_pts1
	level1_prior_mean = train_pts1_mat*train_wts1
end
  ╠═╡ =#

# ╔═╡ de6ccf81-ec1c-49eb-b3ca-e54a473f601d
#=╠═╡
begin
	maxOrder = 6
	serialize_prefix_1 = img_prefix*"serial/1/"
	trimap1, res1 = nothing, nothing
	if use_serialized
		trimap1 = deserialize_map(dim, serialize_prefix_1)
	else
		trimap1, res1 = TrainTransport(maxOrder, train_pts1, train_wts1, maxiters=1000, L2_penalty=order->1e-2*(order-1), serialize_prefix=serialize_prefix_1)
	end
end
  ╠═╡ =#

# ╔═╡ acdc6f25-ae8a-404c-9705-af6e8adcc875
#=╠═╡
begin
	fine_grid_pullback = 0:0.05:1.0
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid_pullback),dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	pullback_trimap1 = PullbackDistribution(trimap1, product_distribution(fill(Uniform(), dim)))
	pullback_pdf1 = nothing
	if use_serialized
		pullback_pdf1_fname = find_most_recent_files(["pullback_pdf1"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf1_fname[] pullback_pdf1
	else
		pullback_pdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.pdf!(pullback_pdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
		pullback_pdf1 = reshape(pullback_pdf1, ntuple(_->length(fine_grid_pullback), dim))
		pullback_pdf1_fname = img_prefix*"pullback_pdf1_$(now()).jld2"
		@save pullback_pdf1_fname pullback_pdf1
	end
	marginals_1d_pullback, marginals_2d_pullback = get_all_marginal_densities(pullback_pdf1)
end
  ╠═╡ =#

# ╔═╡ fcb97fa1-1689-4b59-a494-5f6526dba07e
#=╠═╡
CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback, marginals_2d_pullback, "pullback_marginals", title=L"Pullback $S_0^\sharp\eta$, %$N_samps samples")
  ╠═╡ =#

# ╔═╡ 31330d72-d4da-4cbc-8484-b3e0fe098060
#=╠═╡
trimap1_qmc = nothing; if use_serialized
	trimap1_qmc = deserialize_map(dim, img_prefix*"serial/1/", prefix="qmc_")
else
	Random.seed!(rng, 29402820)
	train_pts_qmc1_first, train_wts_qmc1_prior = GetTrainingPoints(:qmc, 500; rng)
	neg_log_likelihood_qmc1 = [observe(obs_interfaces[1], train_pts_qmc1_first[:,j]) for j in axes(train_pts_qmc1_first,2)]
	
	train_log_wts1_qmc_first = -neg_log_likelihood_qmc1/(2*obs_noise_var)
	train_wts_qmc1_first = exp.(train_log_wts1_qmc_first .- log(sum(exp,train_log_wts1_qmc_first)))

	wt_thresh_qmc = 1e-4
	keep_wts_qmc1 = train_wts_qmc1_first .> wt_thresh_qmc
	train_wts_qmc1 = train_wts_qmc1_first[keep_wts_qmc1]
	train_pts_qmc1 = train_pts_qmc1_first[:,keep_wts_qmc1]
	
	level1_prior_mean_qmc = train_pts_qmc1*train_wts_qmc1
	
	@info "" level1_prior_mean_qmc
	qmc_markersize = 30sqrt.(train_wts_qmc1/maximum(train_wts_qmc1))
	fig_qmc_quad1 = scattermat(train_pts_qmc1, color=train_wts_qmc1, add_hist=false, markersize = qmc_markersize, lims=(0.,1.), title="QMC Points+weights")
	trimap1_qmc, res1_qmc = TrainTransport(maxOrder, train_pts_qmc1, train_wts_qmc1, maxiters=100, L2_penalty=order->1e-1*(order-1)^2, serialize_prefix=img_prefix*"serial/1/qmc_")
	fig_qmc_quad1
end
  ╠═╡ =#

# ╔═╡ 7ee9e83d-3773-494a-acfc-6d134e524556
#=╠═╡
begin
	fine_grid_pullback_tt = 0:0.1:1.0
	fine_grid_pullback_tt_mesh = [fine_grid_pullback_tt[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid_pullback_tt),dim))]
	fine_grid_pullback_tt_mesh_mat = reduce(hcat, fine_grid_pullback_tt_mesh)
	pullback_trimap_qmc1 = PullbackDistribution(trimap1_qmc, product_distribution(fill(Uniform(), dim)))
	pullback_pdf_qmc1 = nothing
	if use_serialized
		pullback_pdf_qmc1_fname = find_most_recent_files(["pullback_pdf_qmc1"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf_qmc1_fname[] pullback_pdf_qmc1
	else
		pullback_pdf_qmc1 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf_qmc1, pullback_trimap_qmc1, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf_qmc1 = reshape(pullback_pdf_qmc1, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf_qmc1_fname = img_prefix*"pullback_pdf_qmc1_$(now()).jld2"
		@save pullback_pdf_qmc1_fname pullback_pdf_qmc1
	end
	marginals_1d_pullback_qmc, marginals_2d_pullback_qmc = get_all_marginal_densities(pullback_pdf_qmc1)
end;
  ╠═╡ =#

# ╔═╡ e36480ea-36a7-4156-a664-bb67f92266c1
#=╠═╡
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback_qmc, marginals_2d_pullback_qmc, "pullback_marginals_qmc", title="QMC training map")
  ╠═╡ =#

# ╔═╡ ec70827c-39a1-4719-936e-29cdea31b901
#=╠═╡
trimap2 = nothing; if !use_serialized
	trimap2 = deserialize_map(dim, img_prefix*"serial/2/")
else
	Random.seed!(rng, 29402820)
	N_level2 = 500
	train_pts2_ref, train_wts2_prior = GetTrainingPoints(:qmc, N_level2; rng)
	train_pts2_first = Inverse(trimap1_qmc, zeros(0, N_level2), train_pts2_ref)
	neg_log_likelihood2_hi = [observe(obs_interfaces[2], train_pts2_first[:,j]) for j in axes(train_pts2_first,2)]
	# neg_log_likelihood2_lo = [observe(obs_interfaces[1], train_pts2_first[:,j]) for j in axes(train_pts2_first,2)]
	logpdf_trimap1 = zeros(N_level2)
	Distributions.logpdf!(logpdf_trimap1, pullback_trimap_qmc1, train_pts2_first)
	
	train_log_wts2_first = -(neg_log_likelihood2_hi)/(2*obs_noise_var) - logpdf_trimap1 + log.(train_wts2_prior)
	train_wts2_first = exp.(train_log_wts2_first .- log(sum(exp,train_log_wts2_first)))

	wt_thresh2 = 1e-4
	keep_wts2 = train_wts2_first .> wt_thresh2
	train_wts2 = train_wts2_first[keep_wts2]
	train_pts2 = train_pts2_first[:,keep_wts2]
	train_wts2 /= sum(train_wts2)
	
	level2_prior_mean = train_pts2*train_wts2
	
	@info "" level2_prior_mean
	level2_markersize = 30sqrt.(train_wts2/maximum(train_wts2))
	fig_level2_quad = scattermat(train_pts2, color=train_wts2/maximum(train_wts2), add_hist=false, markersize = level2_markersize, lims=(0.,1.), title="Level 2 Points+weights")
	trimap2, res2 = TrainTransport_ML(4, train_pts2, train_wts2, trimap1_qmc, maxiters=100, L2_penalty=order->1e-3*(order-1)^2, serialize_prefix=img_prefix*"serial/2/")
	fig_level2_quad
end
  ╠═╡ =#

# ╔═╡ e3eda953-3803-4c58-8134-6e545f0c4812
#=╠═╡
trimap2_comp = ComposedMap([trimap1_qmc, trimap2])
  ╠═╡ =#

# ╔═╡ 86862c9d-a845-4244-bede-9f41cf3f3e84
#=╠═╡
begin
	pullback_trimap2 = PullbackDistribution(trimap2_comp, product_distribution(fill(Uniform(), 4)))
	pullback_pdf2 = nothing
	if !use_serialized
		pullback_pdf2_fname = find_most_recent_files(["pullback_pdf2"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf2_fname[] pullback_pdf2
	else
		pullback_pdf2 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf2, pullback_trimap2, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf2 = reshape(pullback_pdf2, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf2_fname = img_prefix*"pullback_pdf2_$(now()).jld2"
		@save pullback_pdf2_fname pullback_pdf2
	end
	marginals_1d_pullback2, marginals_2d_pullback2 = get_all_marginal_densities(pullback_pdf2)
end;
  ╠═╡ =#

# ╔═╡ b781b6f6-0fdc-4be9-875f-2d44fc5b8520
#=╠═╡
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_marginals2", title="Level 2 map")
  ╠═╡ =#

# ╔═╡ 0d1fef46-9356-43d4-9545-49638216533c
density_plot_2

# ╔═╡ 38f69945-b919-4fff-a8f4-ba6e35f69e98
#=╠═╡
begin
	Random.seed!(rng, 30401830)
	N_level3 = 3^4
	train_pts3_ref, train_wts3_prior = GetTrainingPoints(:quad, N_level3; rng)
	train_pts3_first = Inverse(trimap2_comp, zeros(0, N_level3), train_pts3_ref)
	neg_log_likelihood3_hi = [observe(obs_interfaces[3], train_pts3_first[:,j]) for j in axes(train_pts3_first,2)]
	# neg_log_likelihood3_lo = [observe(obs_interfaces[2], train_pts3_first[:,j]) for j in axes(train_pts3_first,2)]
	logpdf_trimap2 = zeros(N_level3)
	Distributions.logpdf!(logpdf_trimap2, pullback_trimap2, train_pts3_first)
	
	train_log_wts3_first = -(neg_log_likelihood3_hi)/(2*obs_noise_var) - logpdf_trimap2 + log.(train_wts3_prior)
	train_wts3_first = exp.(train_log_wts3_first .- log(sum(exp,train_log_wts3_first)))

	wt_thresh3 = 1e-4
	keep_wts3 = train_wts3_first .> wt_thresh3
	train_wts3 = train_wts3_first[keep_wts3]
	train_pts3 = train_pts3_first[:,keep_wts3]
	train_wts3 /= sum(train_wts3)
	
	level3_prior_mean = train_pts3*train_wts3
	
	@info "" level3_prior_mean
	level3_markersize = 30sqrt.(train_wts3/maximum(train_wts3))
	scattermat(train_pts3, color=train_wts3/maximum(train_wts3), add_hist=false, markersize = level3_markersize, lims=(0.,1.), title="Level 3 Points+weights")
end
  ╠═╡ =#

# ╔═╡ 7154b8af-8c4d-489d-bdfc-48dc740654c3
#=╠═╡
trimap3 = nothing; if use_serialized
	trimap3 = deserialize_map(dim, img_prefix*"serial/3/")
else
	trimap3, res3 = TrainTransport_ML(2, train_pts3, train_wts3, trimap2_comp, maxiters=100, L2_penalty=order->1e-1*(order-1)^2, serialize_prefix=img_prefix*"serial/3/")
end
  ╠═╡ =#

# ╔═╡ 2c9e30b1-6019-4a60-a3c4-c11527591c1b
#=╠═╡
begin
	pullback_trimap3 = PullbackDistribution(trimap3, pullback_trimap2)
	pullback_pdf3 = nothing
	if use_serialized
		pullback_pdf3_fname = find_most_recent_files(["pullback_pdf3"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf3_fname[] pullback_pdf3
	else
		pullback_pdf3 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf3, pullback_trimap3, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf3 = reshape(pullback_pdf3, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf3_fname = img_prefix*"pullback_pdf3_$(now()).jld2"
		@save pullback_pdf3_fname pullback_pdf3
	end
	marginals_1d_pullback3, marginals_2d_pullback3 = get_all_marginal_densities(pullback_pdf3)
end;
  ╠═╡ =#

# ╔═╡ b03072aa-b0d2-4b27-b86f-1852736a43d7
# ╠═╡ disabled = true
#=╠═╡
begin
	trimap3_comp = ComposedMap([trimap1_qmc, trimap2, trimap3])
	N_3 = 5000
	Random.seed!(rng,20402384)
	samp_pts = Inverse(trimap3_comp, zeros(0,N_3), rand(rng, dim, N_3))
end
  ╠═╡ =#

# ╔═╡ e7b97222-c0bf-4e2c-84f4-5ea19d2de1fc
# ╠═╡ disabled = true
#=╠═╡
begin
	fig_kdes = Figure()
	for i in 2:dim
		for j in 1:i-1
			kde_ij = @views kde((samp_pts[i,:], samp_pts[j,:]), boundary=((0.,1.),(0.,1.)), bandwidth=(5e-2,5e-2))
			ax = Axis(fig_kdes[i-1,j], limits=(0.,1.,0.,1.), aspect=1.)
			hidedecorations!(ax)
			contourf!(ax, kde_ij.x, kde_ij.y, kde_ij.density)
		end
	end
	fig_kdes
end
  ╠═╡ =#

# ╔═╡ d303e8c8-52b4-4b91-bd74-ed2251622922
density_plot_3

# ╔═╡ 0b589987-d053-4810-9ee1-f13e5c32b974
#=╠═╡
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_marginals3", title="Level 3 map")
  ╠═╡ =#

# ╔═╡ Cell order:
# ╠═71b6f868-34b5-11ef-169a-615ede727cae
# ╟─4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
# ╠═5d8d3bf4-aaef-491c-8575-ca3755d5d020
# ╠═3dee34b6-7e91-4223-bfad-6125c88212ae
# ╠═0bc40561-68a6-4aaf-a8c6-522e293e591c
# ╠═65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
# ╟─f5af1a6b-4da7-43f8-b8db-7dd6b53ee1ef
# ╠═03beb814-a82d-4f4b-8857-55d3ef6040d1
# ╟─d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
# ╠═57e45b60-86c9-4a4d-b136-095a81078a5b
# ╠═7fa2073b-7703-4b06-aac1-9d385a31715e
# ╠═b13d7a69-854f-4011-9b74-c29673c5b6d5
# ╟─52333d77-8b3d-49a9-8c73-6c7948b4daa1
# ╟─28b20fc2-488b-425c-a27b-dba40a8ae1e3
# ╟─d3bcfe30-91e9-4bf1-bf3d-6e817a835ab6
# ╟─c59883e5-aefd-464c-af01-5742c0210ad1
# ╠═d0921384-1ee5-4f0c-9c2e-387a1f5a1292
# ╠═98ba7d89-4512-40a6-9982-c0626b233714
# ╠═0e89d55c-ca6d-4ec5-b254-8975c3ccaf2e
# ╠═2999ce0e-8cf6-481e-8f6d-f26900d6633e
# ╠═fea5d9dc-b45e-401e-9ac0-d1442ba380e6
# ╠═de3e8007-0c67-4548-98c8-c32287abbed1
# ╠═f4b7667d-cf74-4e47-9765-37b367d9e0ce
# ╟─f052f450-53f3-4a01-8f8a-9f178b0b9592
# ╟─0bedc3f8-7dce-4fe5-a029-82b29854f5e3
# ╠═f9ffc80f-a7a9-4fc7-a135-10b069e05b37
# ╠═0763fb9c-a76a-4076-87a9-3f34a0b3970e
# ╠═0d966d69-ceb5-4a3a-8914-36c1db16c8d4
# ╠═de6ccf81-ec1c-49eb-b3ca-e54a473f601d
# ╠═acdc6f25-ae8a-404c-9705-af6e8adcc875
# ╟─fcb97fa1-1689-4b59-a494-5f6526dba07e
# ╠═31330d72-d4da-4cbc-8484-b3e0fe098060
# ╠═7ee9e83d-3773-494a-acfc-6d134e524556
# ╠═e36480ea-36a7-4156-a664-bb67f92266c1
# ╠═ec70827c-39a1-4719-936e-29cdea31b901
# ╠═e3eda953-3803-4c58-8134-6e545f0c4812
# ╠═86862c9d-a845-4244-bede-9f41cf3f3e84
# ╟─b781b6f6-0fdc-4be9-875f-2d44fc5b8520
# ╟─0d1fef46-9356-43d4-9545-49638216533c
# ╠═38f69945-b919-4fff-a8f4-ba6e35f69e98
# ╠═7154b8af-8c4d-489d-bdfc-48dc740654c3
# ╠═2c9e30b1-6019-4a60-a3c4-c11527591c1b
# ╠═b03072aa-b0d2-4b27-b86f-1852736a43d7
# ╠═c51f8c9d-2177-47a3-a978-f38d32865d5b
# ╠═e7b97222-c0bf-4e2c-84f4-5ea19d2de1fc
# ╟─d303e8c8-52b4-4b91-bd74-ed2251622922
# ╠═0b589987-d053-4810-9ee1-f13e5c32b974
