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
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, PlutoUI, JLD2, SparseQuadrature, ProgressLogging; import MultiIndexing

# ╔═╡ 699edad9-ae79-4510-98d6-c6155ce266aa
using QuasiMonteCarlo

# ╔═╡ 3dee34b6-7e91-4223-bfad-6125c88212ae
begin
	use_serialized = false
	img_prefix = "/root/figs/cdr/"
	serial_prefix = joinpath(img_prefix,"serial/")
	include("../utils.jl")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
	sensor_data = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
	md"### Assorted script-wide variables"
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
	params = ["xpos2", "ypos2","xpos1", "ypos1"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_noise_var = 0.4^2
	dim = length(params)
	md"### Initialize variables and MrHyDE models"
end

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	N_fine_grid_1d = 6
	fine_grid = range(0, 1, length=N_fine_grid_1d)
	cartesian_idxs_fine_grid = CartesianIndices(ntuple(_->1:length(fine_grid),dim))
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:dim]] for idx in cartesian_idxs_fine_grid]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	
	if use_serialized
		fine_grid_obs_fname = Utils.find_most_recent_files(["fine_grid_obs"], readdir(img_prefix), "jld2")
		@load img_prefix*fine_grid_obs_fname[] fine_grid_obs
	else
		fine_grid_obs_fname = joinpath(img_prefix,"fine_grid_obs_$(now()).jld2")
		fine_grid_obs = map(_->zeros(size(cartesian_idxs_fine_grid)), eachindex(obs_interfaces))
		@progress for idx in CartesianIndices( (eachindex(fine_grid_mesh),eachindex(obs_interfaces)) )
			pt_idx, interface_idx = idx[1], idx[2]
			arr_idx = cartesian_idxs_fine_grid[pt_idx]
			interface = obs_interfaces[interface_idx]
			fine_grid_obs[interface_idx][arr_idx] = observe(interface, fine_grid_mesh[pt_idx])
		end
		@save fine_grid_obs_fname fine_grid_obs
	end
end;

# ╔═╡ b13d7a69-854f-4011-9b74-c29673c5b6d5
begin
	marginals_1d_evals, marginals_2d_evals = Utils.get_all_marginal_densities(exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))/(2*obs_noise_var)));
	density_plot_0 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals, marginals_2d_evals, "density_evals_1", img_prefix, title=L"True likelihood, $\pi_0$", hidedecorations=true)
end

# ╔═╡ 28b20fc2-488b-425c-a27b-dba40a8ae1e3
begin
	dens_2 = exp.(-(fine_grid_obs[2] .- minimum(fine_grid_obs[2]))/(2*obs_noise_var))
	marginals_1d_evals_2, marginals_2d_evals_2 = Utils.get_all_marginal_densities(dens_2)
	density_plot_2 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_2, marginals_2d_evals_2, "density_evals_2", img_prefix, title=L"True likelihood $\pi_1$", hidedecorations=true)
end

# ╔═╡ c59883e5-aefd-464c-af01-5742c0210ad1
begin
	dens_3 = exp.(-(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2*obs_noise_var))
	marginals_1d_evals_3, marginals_2d_evals_3 = Utils.get_all_marginal_densities(dens_3)
	density_plot_3 = Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_3, marginals_2d_evals_3, "density_evals_3", img_prefix, title=L"True likelihood $\pi_2$", hidedecorations=true)
end

# ╔═╡ 5d795265-8b3a-4996-b7c0-ef907901b2c4
function qmc_points(rng, dim, N_pts; scramble_method=OwenScramble, sample_method=SobolSample)
	base = QuasiMonteCarlo.nextprime(dim)
	pad = ceil(Int, log(base, N_pts))
	scr = scramble_method(;base, pad, rng)
	N_samps = base^pad
	qmc_sample = QuasiMonteCarlo.sample(N_samps, dim, sample_method())
	qmc_sample = randomize(qmc_sample, scr)
	qmc_sample[:,1:N_pts]
end

# ╔═╡ efb3c6b1-e055-4ed7-8d8f-66fc934be845
begin
	rng = Xoshiro(8230482)
	N_pullback_1d = 9
	density_floor = 1e-7
	ref_distribution = product_distribution(fill(Uniform(),dim))
	
	fine_grid_pullback = range(0,1,length=N_pullback_1d)
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:N_pullback_1d,dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	md"### Variables for transport maps"
end

# ╔═╡ d0921384-1ee5-4f0c-9c2e-387a1f5a1292
begin
	temper_beta=0.5
	N_qmc0 = 150
	pts0_qmc = qmc_points(rng, dim, N_qmc0)
	function integral_fcn0(x)
		exp(-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	end
	eval_dict0 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts0_qmc,2)
		eval_dict0[pts0_qmc[:,j]] = integral_fcn0(pts0_qmc[:,j])
	end
	qmc_est0 = mean(values(eval_dict0))
end

# ╔═╡ 89f11f95-7004-4d95-9ba3-9508dc5cf5d8
begin
	tol0 = 1e-5
	N_quad0 = 10000
	function integral_fcn0_adapt(x)
		eval_x = integral_fcn0(x)
		eval_dict0[x] = eval_x
		(eval_x - qmc_est0)^2
	end
	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg0 = AdaptiveSparseGrid(mset0, leja01_open_nested, tol=tol0, max_fcn_evals=N_quad0)
	result0, eval_dict0_adapt, final_pts0_adapt, final_wts0_adapt = adaptiveIntegrate!(asg0, integral_fcn0_adapt, verbose=true)

	final_pts0 = hcat(final_pts0_adapt, pts0_qmc)
	final_wts0 = vcat(length(final_wts0_adapt)*final_wts0_adapt, ones(N_qmc0))
	@info "" length(eval_dict0)
end

# ╔═╡ 98ba7d89-4512-40a6-9982-c0626b233714
begin
	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt, wts0_adapt = final_pts0, wts0_adapt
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
	total_order_0 = 3
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	if use_serialized
		trimap0 = Utils.deserialize_map(dim, serialize_prefix_0)
	else
		trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=100, solver=Utils.AdaGrad(), L2_penalty=order->1e-3, serialize_prefix=serialize_prefix_0)
	end
end

# ╔═╡ fea5d9dc-b45e-401e-9ac0-d1442ba380e6
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution);

# ╔═╡ f4b7667d-cf74-4e47-9765-37b367d9e0ce
begin
	pullback_logpdf0 = nothing
	if use_serialized
		pullback_logpdf0_fname = Utils.find_most_recent_files(["pullback_logpdf0"], readdir(img_prefix), "jld2")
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
	marginals_1d_evals_0, marginals_2d_evals_0 = Utils.get_all_marginal_densities(exp.(-temper_beta*fine_grid_obs[1]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_0, marginals_2d_evals_0, "target_evals0", img_prefix, title=L"\pi_0", hidedecorations=true)
end

# ╔═╡ 329be179-8f0f-4598-acfc-a9f8b73a762d
begin
	N_qmc1 = 50
	pts1_qmc = qmc_points(rng, dim, N_qmc1)
	eval_dict1 = Dict{Vector{Float64},Float64}()
	function integral_fcn1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		if exp(log_likelihood) < density_floor
			return 0.
		end
		Distributions.logpdf!(log_pullback, pullback_trimap0, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	@progress for j in axes(pts1_qmc,2)
		eval_dict1[pts1_qmc[:,j]] = integral_fcn1(pts1_qmc[:,j])
	end
	qmc_est1 = mean(values(eval_dict1))
end

# ╔═╡ c95d65ea-fc66-48f1-919f-9c673299929f
begin
	tol1 = 1e-5
	N_quad1 = 1000
	function integral_fcn1_adapt(x)
		eval_x = integral_fcn1(x)
		eval_dict1[x] = eval_x
		(eval_x - qmc_est1)^2
	end
	mset1 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg1 = AdaptiveSparseGrid(mset1, leja01_open_nested, tol=tol1, max_fcn_evals=N_quad1)
	result1, eval_dict1_adapt, final_pts1_ref_adapt, final_wts1_ref_adapt = adaptiveIntegrate!(asg1, integral_fcn1_adapt, verbose=true)	
	
	final_pts1_ref = hcat(final_pts1_ref_adapt, pts1_qmc)
	final_wts1_ref = vcat(length(final_wts1_ref_adapt)*final_wts1_ref_adapt, ones(N_qmc1))
	# final_pts1_ref = final_pts1_ref_adapt
	# final_wts1_ref = final_wts1_ref_adapt
	# eval_dict1 = eval_dict1_adapt
	@info "" length(eval_dict1)
end

# ╔═╡ 8160d884-5b93-4f24-9061-77b6f7ec0900
begin
	wts1_adapt = [eval_dict1[final_pts1_ref[:,j]]*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
	keep_wts1 = wts1_adapt .!= 0.
	wts1_adapt = wts1_adapt[keep_wts1]
	pts1_adapt = pts1_adapt[:,keep_wts1]
	@info "We keep $(length(wts1_adapt)) quadrature points"
end

# ╔═╡ 03a14e1a-78ca-4fa0-a20c-4047465b054f
begin
	fig_adapt_quad1 = Figure(size=(800,850))
	gl_adapt_quad1 = fig_adapt_quad1[1,1] = GridLayout()
	pts1_markersize = 30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt)))
	Utils.scattermat(pts1_adapt, color=wts1_adapt, add_hist=false, markersize = pts1_markersize, lims=(-0.05,1.05), title="ASG Points+weights", gridlayout = gl_adapt_quad1)
	Colorbar(fig_adapt_quad1[1,2], colorrange=extrema(wts1_adapt))
	fig_adapt_quad1
end

# ╔═╡ 7a04be13-7077-4d99-a0c8-3eb18ebe338a
begin
	total_order_1 = 3
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	if use_serialized
		trimap1 = Utils.deserialize_map(dim, serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0, maxiters=100, solver=Utils.AdaGrad(), L2_penalty=order->1e-3, serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ 9630153f-1fc5-4e5a-b37d-8f122e051d05
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ ac177f7a-4539-4e54-96d4-556136819ffd
begin
	pullback_logpdf1 = nothing
	if use_serialized
		pullback_logpdf1_fname = Utils.find_most_recent_files(["pullback_logpdf1"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf1_fname[]) pullback_logpdf1
	else
		pullback_logpdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
		pullback_logpdf1 = reshape(pullback_logpdf1, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf1_fname = joinpath(img_prefix,"pullback_logpdf1_$(now()).jld2")
		@save pullback_logpdf1_fname pullback_logpdf1
	end
	marginals_1d_pullback1, marginals_2d_pullback1 = Utils.get_all_marginal_densities(exp.(pullback_logpdf1))
end;

# ╔═╡ f9ffc80f-a7a9-4fc7-a135-10b069e05b37
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback1, marginals_2d_pullback1, "pullback_evals1", img_prefix, title=L"\overline{S}^\sharp_1\eta", hidedecorations=true)

# ╔═╡ 99f9c8d9-adec-47d3-98a6-4fd1344376c0
density_plot_2

# ╔═╡ d493b869-0eaf-4976-a53e-7b6b3cd6fb0c
begin
	tol2 = 1e-5
	N_quad2, N_qmc2 = 10000, 50
	pts2_qmc = qmc_points(rng, dim, N_qmc2)
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		if exp(log_likelihood) < density_floor
			return 0.
		end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_qmc,2)
		eval_dict2[pts2_qmc[:,j]] = integral_fcn2(pts2_qmc[:,j])
	end
	
	qmc_est2 = mean(values(eval_dict2))
	
	function adapt_quad_integral_fcn2(x)
		eval_x = integral_fcn2(x)
		eval_dict2[x] = eval_x
		(eval_x-qmc_est2)^2
	end
	mset2 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg2 = AdaptiveSparseGrid(mset2, leja01_open_nested, tol=tol2, max_fcn_evals=N_quad2)
	result2, eval_dict_adapt2, final_pts2_ref_quad, final_wts2_ref_quad = adaptiveIntegrate!(asg2, adapt_quad_integral_fcn2, verbose=true)

	final_pts2_ref = hcat(final_pts2_ref_quad, pts2_qmc)
	final_wts2_ref = vcat(length(final_wts2_ref_quad)*final_wts2_ref_quad, ones(N_qmc2))
	@info "" length(eval_dict2)
end

# ╔═╡ 78381852-5420-4db5-a5d0-fc2b9379cdb8
# ╠═╡ disabled = true
#=╠═╡
begin
	tol2 = 1e-2
	N_quad2 = 1000
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		if exp(log_likelihood) < density_floor
			return 0.
		end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset2 = MultiIndexing.CreateTotalOrder(dim, 2)
	asg2 = AdaptiveSparseGrid(mset2, leja01_open_nested, tol=tol2, max_fcn_evals=N_quad2)
	result2, eval_dict_adapt2, final_pts2_ref_quad, final_wts2_ref_quad = adaptiveIntegrate!(asg2, integral_fcn2, verbose=true)

	final_pts2_ref = final_pts2_ref_quad
	final_wts2_ref = final_wts2_ref_quad
	eval_dict2 = eval_dict_adapt2
end
  ╠═╡ =#

# ╔═╡ 905ca806-53bc-4072-ba77-616ad153d8d5
begin
	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp, zeros(0,size(final_pts2_ref,2)), final_pts2_ref)
	keep_wts2 = wts2_adapt .!= 0. #.& (abs.(wts2_adapt) .< 20/length(wts2_adapt))
	wts2_adapt = wts2_adapt[keep_wts2]
	pts2_adapt = pts2_adapt[:, keep_wts2]
	# pts2_adapt, wts2_adapt = Utils.quadratureESSThresh(pts2_adapt, wts2_adapt, eps())
	@info "We keep $(length(wts2_adapt)) quadrature points"
end

# ╔═╡ ba9d6670-c30f-4f65-a27c-ab264d2f33c1
begin
	fig_adapt_quad2 = Figure(size=(800,850))
	gl_adapt_quad2 = fig_adapt_quad2[1,1] = GridLayout()
	pts2_markersize = 30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt)))
	Utils.scattermat(pts2_adapt, color=wts2_adapt, add_hist=false, markersize = pts2_markersize, lims=(-0.05,1.05), title="ASG Points+weights", gridlayout = gl_adapt_quad2)
	Colorbar(fig_adapt_quad2[1,2], colorrange=extrema(wts2_adapt))
	fig_adapt_quad2
end

# ╔═╡ 8c84c3df-4bad-4eb9-9222-fabf01de847c
begin
	total_order_2 = 3
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	if use_serialized
		trimap2 = Utils.deserialize_map(dim, serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp, maxiters=100, solver=Utils.AdaGrad(), L2_penalty=order->1e-2, serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ 26094616-f85d-4d91-9a81-a64f7e455200
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_0\circ S_1 \circ S_2$"
end

# ╔═╡ 28191a50-9a21-474a-9a90-e4dc93705749
begin
	pullback_logpdf2 = nothing
	if use_serialized
		pullback_logpdf2_fname = Utils.find_most_recent_files(["pullback_logpdf2"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf2_fname[]) pullback_logpdf2
	else
		pullback_logpdf2 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf2, pullback_trimap2, fine_grid_pullback_mesh_mat)
		pullback_logpdf2 = reshape(pullback_logpdf2, ntuple(Returns(N_pullback_1d), dim))
		pullback_logpdf2_fname = joinpath(img_prefix,"pullback_logpdf2_$(now()).jld2")
		@save pullback_logpdf2_fname pullback_logpdf2
	end
	marginals_1d_pullback2, marginals_2d_pullback2 = Utils.get_all_marginal_densities(exp.(pullback_logpdf2))
end

# ╔═╡ f9ef2244-cce3-4652-9cdf-42f6deef262d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_evals2", img_prefix, title=L"\overline{S}^\sharp_2\eta", hidedecorations=true)

# ╔═╡ c1e7b5b2-07bd-47d7-b778-30309ea3a16a
density_plot_3

# ╔═╡ 0f389681-3005-4a76-b6fa-d6020edd6944
begin
	tol3 = 1e-5
	N_qmc3 = 50
	pts3_qmc = qmc_points(rng, dim, N_qmc3)
	function integral_fcn3(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap2_comp, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		if exp(log_likelihood) < density_floor
			return 0.
		end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap2, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	
	eval_dict3 = Dict{Vector{Float64},Float64}()
	@progress for j in 1:N_qmc3
		eval_dict3[pts3_qmc[:,j]] = integral_fcn3(pts3_qmc[:,j])
	end
	qmc_est3 = mean(values(eval_dict3))
end

# ╔═╡ 1a340220-ea4b-401b-959c-c20c1f3028dd
begin
	function integral_fcn3_adapt(x)
		eval_x = integral_fcn3(x)
		eval_dict3[x] = eval_x
		(eval_x-qmc_est3)^2
	end
	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg3 = AdaptiveSparseGrid(mset3, leja01_open_nested, tol=tol3)
	result3, eval_dict3_adapt, final_pts3_ref_adapt, final_wts3_ref_adapt = adaptiveIntegrate!(asg3, integral_fcn3_adapt, verbose=true)
	final_pts3_ref = hcat(final_pts3_ref_adapt, pts3_qmc)
	final_wts3_ref = vcat(length(final_wts3_ref_adapt)*final_wts3_ref_adapt, ones(N_qmc3))
	@info "" length(eval_dict3)
end

# ╔═╡ a6265e02-fb83-45b8-a896-ba688e1eaa4a
begin
	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	pts3_adapt = Inverse(trimap2_comp, zeros(0,size(final_pts3_ref,2)), final_pts3_ref)
	keep_wts3 = (wts3_adapt .!= 0.) .& (abs.(wts3_adapt) .< 10/length(wts3_adapt))
	wts3_adapt = wts3_adapt[keep_wts3]
	pts3_adapt = pts3_adapt[:, keep_wts3]
	@info "We keep $(length(wts3_adapt)) quadrature points"
end

# ╔═╡ 8ba2d67e-e6b6-43bc-b20b-dac2e0e443ed
begin
	fig_adapt_quad3 = Figure(size=(800,850))
	gl_adapt_quad3 = fig_adapt_quad3[1,1] = GridLayout()
	pts3_markersize = 30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt)))
	Utils.scattermat(pts3_adapt, color=wts3_adapt, add_hist=false, markersize = pts3_markersize, lims=(-0.05,1.05), title="ASG Points+weights", gridlayout = gl_adapt_quad3)
	Colorbar(fig_adapt_quad3[1,2], colorrange=extrema(wts3_adapt))
	fig_adapt_quad3
end

# ╔═╡ 9e7d4022-c170-4689-bbef-738c8674696e
begin
	total_order_3 = 3
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	if use_serialized
		trimap3 = Utils.deserialize_map(dim, serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_adapt, wts3_adapt, trimap2_comp, maxiters=100, solver=Utils.AdaGrad(), L2_penalty=order->1e-3, serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ b82ae736-166b-4c9c-ba5b-f776d1144750
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ e257f41a-4c22-4414-9b14-71feeabd6aee
begin
	pullback_logpdf3 = nothing
	if use_serialized
		pullback_logpdf3_fname = Utils.find_most_recent_files(["pullback_logpdf3"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf3_fname[]) pullback_logpdf3
	else
		pullback_logpdf3 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf3, pullback_trimap3, fine_grid_pullback_mesh_mat)
		pullback_logpdf3 = reshape(pullback_logpdf3, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf3_fname = joinpath(img_prefix,"pullback_logpdf3_$(now()).jld2")
		@save pullback_logpdf3_fname pullback_logpdf3
	end
	marginals_1d_pullback3, marginals_2d_pullback3 = Utils.get_all_marginal_densities(exp.(pullback_logpdf3))
end

# ╔═╡ fa834087-2a83-4edc-b48b-e0457d0e6062
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_evals3", img_prefix, title=L"\overline{S}^\sharp_3\eta", hidedecorations=true)

# ╔═╡ ccca3d0c-78d9-4e4d-b894-f1d5ec4ae058
density_plot_3

# ╔═╡ 8c0a1886-abc2-4de6-bc38-0d72f61a7159
begin
	N_pullback_samps = 5000
	ref_pullback_samps = rand(rng, dim, N_pullback_samps)
end

# ╔═╡ d2ebb451-c086-42cb-9672-33ba93d50018
pullback_samps = Inverse(trimap2_comp, zeros(0, N_pullback_samps), ref_pullback_samps)

# ╔═╡ 732b6e9c-55d6-47d5-ae62-80a081c365f5
Utils.scattermat(pullback_samps, lims=(-0.05,1.05), color=(:red,0.2))

# ╔═╡ 5b2ab875-b55d-4c71-86b3-091c1e34f263
begin
	num_evals_total = length(eval_dict0)+length(eval_dict1)+length(eval_dict2)+length(eval_dict3)
	@info "We've used a total of $num_evals_total PDE evaluations"
end

# ╔═╡ Cell order:
# ╠═71b6f868-34b5-11ef-169a-615ede727cae
# ╟─4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
# ╠═5d8d3bf4-aaef-491c-8575-ca3755d5d020
# ╠═3dee34b6-7e91-4223-bfad-6125c88212ae
# ╟─f5af1a6b-4da7-43f8-b8db-7dd6b53ee1ef
# ╟─03beb814-a82d-4f4b-8857-55d3ef6040d1
# ╠═d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
# ╠═57e45b60-86c9-4a4d-b136-095a81078a5b
# ╟─b13d7a69-854f-4011-9b74-c29673c5b6d5
# ╟─28b20fc2-488b-425c-a27b-dba40a8ae1e3
# ╟─c59883e5-aefd-464c-af01-5742c0210ad1
# ╠═699edad9-ae79-4510-98d6-c6155ce266aa
# ╠═5d795265-8b3a-4996-b7c0-ef907901b2c4
# ╠═efb3c6b1-e055-4ed7-8d8f-66fc934be845
# ╠═d0921384-1ee5-4f0c-9c2e-387a1f5a1292
# ╠═89f11f95-7004-4d95-9ba3-9508dc5cf5d8
# ╠═98ba7d89-4512-40a6-9982-c0626b233714
# ╠═0e89d55c-ca6d-4ec5-b254-8975c3ccaf2e
# ╠═2999ce0e-8cf6-481e-8f6d-f26900d6633e
# ╠═fea5d9dc-b45e-401e-9ac0-d1442ba380e6
# ╠═f4b7667d-cf74-4e47-9765-37b367d9e0ce
# ╟─f052f450-53f3-4a01-8f8a-9f178b0b9592
# ╠═0bedc3f8-7dce-4fe5-a029-82b29854f5e3
# ╠═329be179-8f0f-4598-acfc-a9f8b73a762d
# ╠═c95d65ea-fc66-48f1-919f-9c673299929f
# ╠═8160d884-5b93-4f24-9061-77b6f7ec0900
# ╟─03a14e1a-78ca-4fa0-a20c-4047465b054f
# ╠═7a04be13-7077-4d99-a0c8-3eb18ebe338a
# ╠═9630153f-1fc5-4e5a-b37d-8f122e051d05
# ╠═ac177f7a-4539-4e54-96d4-556136819ffd
# ╟─f9ffc80f-a7a9-4fc7-a135-10b069e05b37
# ╟─99f9c8d9-adec-47d3-98a6-4fd1344376c0
# ╠═d493b869-0eaf-4976-a53e-7b6b3cd6fb0c
# ╠═78381852-5420-4db5-a5d0-fc2b9379cdb8
# ╠═905ca806-53bc-4072-ba77-616ad153d8d5
# ╟─ba9d6670-c30f-4f65-a27c-ab264d2f33c1
# ╠═8c84c3df-4bad-4eb9-9222-fabf01de847c
# ╠═26094616-f85d-4d91-9a81-a64f7e455200
# ╠═28191a50-9a21-474a-9a90-e4dc93705749
# ╟─f9ef2244-cce3-4652-9cdf-42f6deef262d
# ╟─c1e7b5b2-07bd-47d7-b778-30309ea3a16a
# ╠═0f389681-3005-4a76-b6fa-d6020edd6944
# ╠═1a340220-ea4b-401b-959c-c20c1f3028dd
# ╠═a6265e02-fb83-45b8-a896-ba688e1eaa4a
# ╟─8ba2d67e-e6b6-43bc-b20b-dac2e0e443ed
# ╠═9e7d4022-c170-4689-bbef-738c8674696e
# ╠═b82ae736-166b-4c9c-ba5b-f776d1144750
# ╠═e257f41a-4c22-4414-9b14-71feeabd6aee
# ╟─fa834087-2a83-4edc-b48b-e0457d0e6062
# ╟─ccca3d0c-78d9-4e4d-b894-f1d5ec4ae058
# ╠═8c0a1886-abc2-4de6-bc38-0d72f61a7159
# ╠═d2ebb451-c086-42cb-9672-33ba93d50018
# ╠═732b6e9c-55d6-47d5-ae62-80a081c365f5
# ╠═5b2ab875-b55d-4c71-86b3-091c1e34f263
