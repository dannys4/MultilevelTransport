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

# ╔═╡ c010ae91-f86e-44f5-a53f-ddb8336de5bb
using OptimizationOptimJL

# ╔═╡ 3dee34b6-7e91-4223-bfad-6125c88212ae
begin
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
pluto-helpbox {
    width: 40vw;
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
	use_serialized = true
	md"### Initialize variables and MrHyDE models"
end

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	N_fine_grid_1d = 7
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
	density_plot_2 = Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens_2)..., "density_evals_1", img_prefix, title=L"True likelihood $\pi_1$", hidedecorations=true)
end

# ╔═╡ c59883e5-aefd-464c-af01-5742c0210ad1
begin
	dens_3 = exp.(-(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2*obs_noise_var))
	density_plot_3 = Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens_3)..., "density_evals_2", img_prefix, title=L"True likelihood $\pi_2$", hidedecorations=true)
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

# ╔═╡ 577a7e13-d11c-459a-a1d0-35e2458684d9
use_QMC=false

# ╔═╡ 7eb811e6-0321-4ba2-b9b9-c4d32fce7d5e
begin
	"Create nested leja rule on [0,1] without zero weights"
	function leja01_closed_nested_new(level)
		leja01_closed_nested(level+(level>1))
	end

	"Create nested leja rule on (0,1) without zero weights"
	function leja01_open_nested_new(level)
		leja01_open(level+1+(level>0)*4)
	end
end

# ╔═╡ b7df8946-220f-4be2-a5a0-b40ccf1cd30b
# begin
# 	"""
# 		leja01_closed_new_exactness_map(midx)
# 	Simple mapping for leja01_closed_nested_new to map from quadrature multi-index `midx` to the total-order polynomial it approximates quadrature on
# 	"""
# 	function leja01_closed_new_exactness_map(midx)
# 		midx + (midx .> 0) + (midx .> 1)
# 	end
# 	"""
# 		create_tensor_product_mset(midx)
# 	Creates a set of multi-indices that enumerates every multi-index α satisfying 0 <= α[j] <= midx[j]
# 	"""
# 	function create_tensor_product_mset(midx::SVector{d,Int}) where {d}
# 		iter_space = CartesianIndices(ntuple(j->0:midx[j], d))
# 		mset = Vector{SVector{d,Int}}(undef, length(iter_space))
# 		for (j,idx) in enumerate(iter_space)
# 			mset[j] = SVector{d,Int}(Tuple(idx))
# 		end
# 		mset
# 	end
# 	"""
# 		backfill_mset(frontier_midxs)
# 	Given a list of multi-indices `frontier_midxs`, create a multi-index set where the reduced frontier is exactly the input to this function
# 	"""
# 	function backfill_mset(frontier_midxs::Vector{SVector{d,Int}}) where {d}
# 		mset = Set{SVector{d,Int}}()
# 		for midx in frontier_midxs
# 			tpm = create_tensor_product_mset(midx)
# 			push!.((mset,), tpm)
# 		end
# 		collect(mset)
# 	end
	
# 	struct MVE_1{d,I,B}
# 		fmset::MultiIndexing.FixedMultiIndexSet{d,I}
# 		basis::B
# 		coeffs::Vector{Float64}
# 	end
# 	MVE = MVE_1
# 	function (mve::MVE{d})(pts::AbstractMatrix) where {d}
# 		@assert size(pts,2) == d "Expected input to have $d columns"
# 		univariate_evals = MultivariateExpansions.Evaluate(Tuple(mve.fmset.max_orders), mve.basis, pts)
# 		mve_basis_evals = MultivariateExpansions.Evaluate(mve.fmset, univariate_evals)
# 		mve_basis_evals'mve.coeffs
# 	end

# 	"""
# 		LegendreInterpolant_LejaQuad(mset, pts, evals)
# 	Create Legendre interpolant of some function `f` satisfying `f(pts[j,:]) = evals[j]`, where `mset` is the multi-index set representing the `pts`, coming from adaptive sparse quadrature with `leja01_closed_new`
# 	"""
# 	function LegendreInterpolant_LejaQuad(mset::MultiIndexing.MultiIndexSet{d}, pts::AbstractMatrix, evals::AbstractVector) where {d}
# 		@assert size(pts,1) == length(evals) && size(pts,2) == d "Expected pts to be of size (num_evals, dim) = ($(length(evals)),$d)"
# 		frontier_midxs = mset[MultiIndexing.findReducedFrontier(mset)]
# 		mset_interp_rf = leja01_closed_new_exactness_map.(frontier_midxs)
# 		mset_interp = MultiIndexing.MultiIndexSet(backfill_mset(mset_interp_rf))
# 		max_degree = Tuple(mset_interp.maxDegrees)
# 		fmset_interp = MultiIndexing.FixedMultiIndexSet(mset_interp)
# 		mve_basis = MultivariateExpansions.MultivariateBasis(ntuple(_->LegendrePolynomial(),d)...)
# 		univariate_evals = MultivariateExpansions.Evaluate(max_degree, mve_basis, pts)
# 		fmset_interp_evals = MultivariateExpansions.Evaluate(fmset_interp, univariate_evals)
# 		interp_coeffs = (fmset_interp_evals')\evals
# 		MVE(fmset_interp, mve_basis, interp_coeffs)
# 	end
# end;

# ╔═╡ 05c10208-3d6e-45cc-a017-021953e9322f
function control_variate_quadrature(rng::AbstractRNG, dim::Int, log_density, N_MC::Int, N_QMC::Int, quad_tol::Float64;
	mset=nothing, quad_rule=leja01_closed_nested_new, max_quad_evals::Int=typemax(Int))

	# Perform querying of function using MC and QMC
	points_MC = rand(rng, dim, N_MC)
	points_QMC = Utils.qmc_points(rng, dim, N_QMC)
	evals_MC = zeros(N_MC)
	evals_QMC = zeros(N_QMC)
	eval_dict = Dict{Vector{Float64},Float64}()
	@progress name="MC Evals" for j in eachindex(evals_MC)
		pt_mc_j = points_MC[:,j]
		evals_MC[j] = log_density(pt_mc_j)
		eval_dict[pt_mc_j] = evals_MC[j]
	end
	@progress name="QMC Evals" for j in eachindex(evals_QMC)
		evals_QMC[j] = log_density(points_QMC[:,j])
	end
	
	# Calculate evidence estimates
	KL_est = mean(evals_MC)
	Z_MC, Z_QMC = mean.((exp,), (evals_MC,evals_QMC))

	# Perform adaptive quadrature and create sparse interpolant
	function quadrature_integrand(x)
		log_density_eval = log_density(x)
		eval_dict[x] = log_density_eval
		(log_density_eval - KL_est)^2
	end

	isnothing(mset) && (mset = MultiIndexing.CreateTotalOrder(dim, mset_start_order))
	asg = AdaptiveSparseGrid(mset, quad_rule, tol=quad_tol, max_fcn_evals=max_quad_evals)
	_, _, points_adapt, weights_adapt = adaptiveIntegrate!(asg, quadrature_integrand, verbose=true)
	evals_quad = map(pt->eval_dict[pt], eachcol(points_adapt))
	density_interpolant = LegendreInterpolant_LejaQuad(mset, points_adapt', exp.(evals_quad))
	Z_quad = exp.(evals_quad)'weights_adapt

	# Evaluate interpolant at MC and QMC points
	joint_points = [points_MC points_QMC]
	joint_interp_evals = density_interpolant(joint_points')
	interp_MC, interp_QMC = joint_interp_evals[1:N_MC], joint_interp_evals[N_MC+1:end]
	
	# Create control variate constant
	Z_interp_QMC = mean(interp_QMC)
	var_interp_QMC = mean((interp_QMC .- Z_interp_QMC).^2)
	cov_interp_integrand_QMC = mean((interp_QMC .- Z_interp_QMC).*(exp.(evals_QMC) .- Z_QMC))
	control_variate_coeff = cov_interp_integrand_QMC / var_interp_QMC
	@info "" control_variate_coeff

	# Create quadrature rule
	weights_MC = (exp.(evals_MC) - control_variate_coeff*interp_MC)/N_MC
	weights_quad = control_variate_coeff*weights_adapt.*exp.(evals_quad)
	weights_quad_CV = [weights_MC;weights_quad]
	weights_quad_CV ./= sum(weights_quad_CV)
	points_quad_CV = [points_MC points_adapt]
	
	points_quad_CV, weights_quad_CV
end;

# ╔═╡ eb34d4ee-b448-4711-81a7-5209e7c60732
begin
	temper_beta0=0.05
	tol0 = 1e-2
	N_quad0 = 200#typemax(Int)
end

# ╔═╡ d0921384-1ee5-4f0c-9c2e-387a1f5a1292
begin
	function integral_fcn0(x)
		exp(-temper_beta0*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	end
	
	if use_QMC
		N_qmc0 = 50
		pts0_qmc = Utils.qmc_points(rng, dim, N_qmc0)
		eval_dict0 = Dict{Vector{Float64},Float64}()
		@progress for j in axes(pts0_qmc,2)
			eval_dict0[pts0_qmc[:,j]] = integral_fcn0(pts0_qmc[:,j])
		end
		qmc_est0 = mean(values(eval_dict0))
		function integral_fcn0_adapt(x)
			eval_x = integral_fcn0(x)
			eval_dict0[x] = eval_x
			(eval_x - qmc_est0)^2
		end
	end
	
	quad_fcn = use_QMC ? integral_fcn0_adapt : integral_fcn0
	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg0 = AdaptiveSparseGrid(mset0, gausspatterson01_nested, tol=tol0, max_fcn_evals=N_quad0)
	result0, eval_dict0_adapt, final_pts0_adapt, final_wts0_adapt = adaptiveIntegrate!(asg0, quad_fcn, verbose=true)

	final_pts0 = use_QMC ? hcat(final_pts0_adapt, pts0_qmc) : final_pts0_adapt
	final_wts0 = use_QMC ? vcat(length(final_wts0_adapt)*final_wts0_adapt, ones(N_qmc0)) : final_wts0_adapt
	use_QMC || (eval_dict0 = eval_dict0_adapt)
	@info "Total evaluations, step 0: $(length(eval_dict0))"
end

# ╔═╡ 98ba7d89-4512-40a6-9982-c0626b233714
begin
	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt, wts0_adapt = final_pts0, wts0_adapt
	# @info "We keep $(length(wts0_adapt)) quadrature points"
end;

# ╔═╡ 906d71a0-9554-4062-809d-5254346f6b0a
# begin
# 	true_evals0 = [eval_dict0[pt] for pt in eachcol(final_pts0)]
# 	mve_interp = LegendreInterpolant_LejaQuad(mset0, final_pts0', true_evals0)
# 	interp0_evals_test = mve_interp(final_pts0')
# 	@info "Error in evaluations" norm(interp0_evals_test - true_evals0)/norm(true_evals0)
# 	@info "Error in quadrature" abs((interp0_evals_test'final_wts0 - result0)/result0)
# end

# ╔═╡ 15bd5763-27be-4898-a3e1-45438db8f2fd
# ╠═╡ disabled = true
#=╠═╡
begin
	# rng0 = Xoshiro(2048202)
	# function log_integral_fcn0(x)
	# 	-temper_beta0*observe(obs_interfaces[1], collect(x))/(2obs_noise_var)
	# end
	# pts, wts = control_variate_quadrature(rng0, dim, log_integral_fcn0, 100, 25, tol0, mset=MultiIndexing.CreateTotalOrder(dim, 2))
	# size(pts)
end
  ╠═╡ =#

# ╔═╡ eef94def-1812-4a30-b90d-3552602413eb
# ╠═╡ disabled = true
#=╠═╡
begin
	# fig_quad0 = Figure(size=(800,850))
	# gl_quad0 = fig_quad0[1,1] = GridLayout()
	# pts_markersize = 30sqrt.(abs.(wts)/maximum(abs.(wts)))
	# Utils.scattermat(pts, color=wts, add_hist=false, markersize = pts_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $0$", gridlayout = gl_quad0)
	# Colorbar(fig_quad0[1,2], colorrange=extrema(wts))
	# # saveFigure("quad0", fig_adapt_quad0)
	# fig_quad0
end
  ╠═╡ =#

# ╔═╡ 0e89d55c-ca6d-4ec5-b254-8975c3ccaf2e
begin
	fig_adapt_quad0 = Figure(size=(800,850))
	gl_adapt_quad0 = fig_adapt_quad0[1,1] = GridLayout()
	pts0_markersize = 30sqrt.(abs.(wts0_adapt)/maximum(abs.(wts0_adapt)))
	Utils.scattermat(pts0_adapt, color=wts0_adapt, add_hist=false, markersize = pts0_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $0$", gridlayout = gl_adapt_quad0)
	Colorbar(fig_adapt_quad0[1,2], colorrange=extrema(wts0_adapt))
	saveFigure("quad0", fig_adapt_quad0)
	fig_adapt_quad0
end

# ╔═╡ 2999ce0e-8cf6-481e-8f6d-f26900d6633e
begin
	total_order_0 = 5
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	if use_serialized
		trimap0 = Utils.deserialize_map(dim, serialize_prefix_0)
	else
		trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-3), serialize_prefix=serialize_prefix_0)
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
	marginals_1d_evals_0, marginals_2d_evals_0 = Utils.get_all_marginal_densities(exp.(-temper_beta0*fine_grid_obs[1]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_0, marginals_2d_evals_0, "target_evals0", img_prefix, title=L"\pi_0", hidedecorations=true)
end

# ╔═╡ cde4d710-0cee-4ee6-a865-d68cd4fb3af9
begin
	temper_beta1 = 0.15
	tol1 = 1e-2
	N_quad1 = 200 #typemax(Int)
end

# ╔═╡ 329be179-8f0f-4598-acfc-a9f8b73a762d
begin
	function integral_fcn1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0, prefix, x_mat)
		log_likelihood = -temper_beta1*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap0, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	
	if use_QMC
		N_qmc1 = 50
		pts1_qmc = Utils.qmc_points(rng, dim, N_qmc1)
		eval_dict1 = Dict{Vector{Float64},Float64}()
		@progress for j in axes(pts1_qmc,2)
			eval_dict1[pts1_qmc[:,j]] = integral_fcn1(pts1_qmc[:,j])
		end
		qmc_est1 = mean(values(eval_dict1))
		function integral_fcn1_adapt(x)
			eval_x = integral_fcn1(x)
			eval_dict1[x] = eval_x
			(eval_x - qmc_est1)^2
		end
	end

	quad_fcn1 = use_QMC ? integral_fcn1_adapt : integral_fcn1
	mset1 = MultiIndexing.CreateTotalOrder(dim, 2)
	asg1 = AdaptiveSparseGrid(mset1, leja01_closed_nested_new, tol=tol1, max_fcn_evals=N_quad1)
	result1, eval_dict1_adapt, final_pts1_ref_adapt, final_wts1_ref_adapt = adaptiveIntegrate!(asg1, quad_fcn1, verbose=true)

	use_QMC || (eval_dict1 = eval_dict1_adapt)
	final_pts1_ref = use_QMC ? hcat(final_pts1_ref_adapt, pts1_qmc) : final_pts1_ref_adapt
	final_wts1_ref = use_QMC ? vcat(length(final_wts1_ref_adapt)*final_wts1_ref_adapt, ones(N_qmc1)) : final_wts1_ref_adapt

	@info "Level 1 total evaluations: $(length(eval_dict1))"
end;

# ╔═╡ 8160d884-5b93-4f24-9061-77b6f7ec0900
begin
	wts1_adapt = [eval_dict1[final_pts1_ref[:,j]]*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
end;

# ╔═╡ 03a14e1a-78ca-4fa0-a20c-4047465b054f
begin
	fig_adapt_quad1 = Figure(size=(800,850))
	gl_adapt_quad1 = fig_adapt_quad1[1,1] = GridLayout()
	pts1_markersize = 30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt)))
	Utils.scattermat(pts1_adapt, color=wts1_adapt, add_hist=false, markersize = pts1_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $1$", gridlayout = gl_adapt_quad1)
	Colorbar(fig_adapt_quad1[1,2], colorrange=extrema(wts1_adapt))
	saveFigure("quad1", fig_adapt_quad1)
	fig_adapt_quad1
end

# ╔═╡ 3dbc44d9-5027-4187-a6c1-53011c8c8eb3
# ╠═╡ disabled = true
#=╠═╡
begin
	rng1 = Xoshiro(2048204)
	function log_integrand1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0, prefix, x_mat)
		log_likelihood = -temper_beta1*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap0, pullback_x)
		log_likelihood - log_pullback[]
	end
	pts1_ref, wts1 = control_variate_quadrature(rng1, dim, log_integrand1, 100, 25, tol1, mset=MultiIndexing.CreateTotalOrder(dim, 2))
	pts1 = Inverse(trimap0, zeros(0,length(wts1)), pts1_ref)
end
  ╠═╡ =#

# ╔═╡ e0863f32-1092-4afc-95a4-549e06fcc2e4
#=╠═╡
begin
	fig_quad1 = Figure(size=(800,850))
	gl_quad1 = fig_quad1[1,1] = GridLayout()
	cv_pts1_markersize = 30sqrt.(abs.(wts1)/maximum(abs.(wts1)))
	Utils.scattermat(pts1, color=wts1, add_hist=false, markersize = cv_pts1_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $1$", gridlayout = gl_quad1)
	Colorbar(fig_quad1[1,2], colorrange=extrema(wts1))
	# saveFigure("quad1", fig_adapt_quad1)
	fig_quad1
end
  ╠═╡ =#

# ╔═╡ 7a04be13-7077-4d99-a0c8-3eb18ebe338a
begin
	total_order_1 = 4
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	if use_serialized
		trimap1 = Utils.deserialize_map(dim, serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(0.), serialize_prefix=serialize_prefix_1)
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
begin
	marginals_1d_evals_1, marginals_2d_evals_1 = Utils.get_all_marginal_densities(exp.(-temper_beta1*fine_grid_obs[1]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_1, marginals_2d_evals_1, "target_evals1", img_prefix, title=L"\pi_1", hidedecorations=true)
end

# ╔═╡ c527878d-75e0-4a4b-beec-80818c0696d6
begin
	tol2 = 1e-2
	temper_beta2 = 0.4
	N_quad2 = 200 #typemax(Int)
end

# ╔═╡ 7b149471-72dd-45ef-a59c-7ef80552d52d
# ╠═╡ disabled = true
#=╠═╡
begin
	# rng2 = Xoshiro(47295472)
	# function log_integrand2(x)
	# 	prefix = zeros(0,1)
	# 	x_mat = collect(reshape(x, :, 1))
	# 	pullback_x = Inverse(trimap1_comp, prefix, x_mat)
	# 	log_likelihood = -temper_beta2*observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
	# 	log_pullback = [0.]
	# 	Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
	# 	log_likelihood - log_pullback[]
	# end
	# pts2_ref, wts2 = control_variate_quadrature(rng2, dim, log_integrand2, 100, 50, tol1, mset=MultiIndexing.CreateTotalOrder(dim, 3))
	# pts2 = Inverse(trimap1_comp, zeros(0,length(wts2)), pts2_ref)
end
  ╠═╡ =#

# ╔═╡ d493b869-0eaf-4976-a53e-7b6b3cd6fb0c
begin
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp, prefix, x_mat)
		log_likelihood = -temper_beta2*observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	if use_QMC
		N_qmc2 = 50
		pts2_qmc = Utils.qmc_points(rng, dim, N_qmc2)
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
	end

	quad_fcn2 = use_QMC ? adapt_quad_integral_fcn2 : integral_fcn2
	mset2 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg2 = AdaptiveSparseGrid(mset2, gausspatterson01_nested, tol=tol2, max_fcn_evals=N_quad2)
	result2, eval_dict_adapt2, final_pts2_ref_quad, final_wts2_ref_quad = adaptiveIntegrate!(asg2, quad_fcn2, verbose=true)

	use_QMC || (eval_dict2 = eval_dict_adapt2)
	final_pts2_ref = use_QMC ? hcat(final_pts2_ref_quad, pts2_qmc) : final_pts2_ref_quad
	final_wts2_ref = use_QMC ? vcat(length(final_wts2_ref_quad)*final_wts2_ref_quad, ones(N_qmc2)) : final_wts2_ref_quad
	@info "Level 2: $(length(eval_dict2)) evaluations"
end;

# ╔═╡ 905ca806-53bc-4072-ba77-616ad153d8d5
begin
	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp, zeros(0,size(final_pts2_ref,2)), final_pts2_ref)
	@info "We keep $(length(wts2_adapt)) quadrature points"
end

# ╔═╡ ba9d6670-c30f-4f65-a27c-ab264d2f33c1
begin
	fig_adapt_quad2 = Figure(size=(800,850))
	gl_adapt_quad2 = fig_adapt_quad2[1,1] = GridLayout()
	pts2_markersize = 30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt)))
	Utils.scattermat(pts2_adapt, color=wts2_adapt, add_hist=false, markersize = pts2_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $2$", gridlayout = gl_adapt_quad2)
	Colorbar(fig_adapt_quad2[1,2], colorrange=extrema(wts2_adapt))
	saveFigure("quad2", fig_adapt_quad2)
	fig_adapt_quad2
end

# ╔═╡ eff4d04c-aa64-40de-843b-fe752548c1b3
begin
	# fig_quad2 = Figure(size=(800,850))
	# gl_quad2 = fig_quad2[1,1] = GridLayout()
	# cv_pts2_markersize = 30sqrt.(abs.(wts2)/maximum(abs.(wts2)))
	# Utils.scattermat(pts2, color=wts2, add_hist=false, markersize = cv_pts2_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $2$", gridlayout = gl_quad2)
	# Colorbar(fig_quad2[1,2], colorrange=extrema(wts2))
	# # saveFigure("quad1", fig_adapt_quad1)
	# fig_quad2
end

# ╔═╡ 8c84c3df-4bad-4eb9-9222-fabf01de847c
begin
	total_order_2 = 4
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	if !use_serialized
		trimap2 = Utils.deserialize_map(dim, serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-5), serialize_prefix=serialize_prefix_2)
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
	if !use_serialized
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
begin
	marginals_1d_evals_2, marginals_2d_evals_2 = Utils.get_all_marginal_densities(exp.(-temper_beta2*fine_grid_obs[2]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_2, marginals_2d_evals_2, "target_evals2", img_prefix, title=L"\pi_2", hidedecorations=true)
end

# ╔═╡ 31371330-556a-4fd3-a460-7dfad1241fe6
begin
	tol3 = 1e-2
	temper_beta3 = 0.6
	N_quad3 = 300 #typemax(Int)#-1000
end

# ╔═╡ 0f389681-3005-4a76-b6fa-d6020edd6944
begin
	function integral_fcn3(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap2_comp, prefix, x_mat)
		log_likelihood = -temper_beta3*observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap2, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	if use_QMC
		N_qmc3 = 50
		pts3_qmc = Utils.qmc_points(rng, dim, N_qmc3)
		eval_dict3 = Dict{Vector{Float64},Float64}()
		@progress for j in 1:N_qmc3
			eval_dict3[pts3_qmc[:,j]] = integral_fcn3(pts3_qmc[:,j])
		end
		qmc_est3 = mean(values(eval_dict3))
		function integral_fcn3_adapt(x)
			eval_x = integral_fcn3(x)
			eval_dict3[x] = eval_x
			(eval_x-qmc_est3)^2
		end
	end

	quad_fcn3 = use_QMC ? integral_fcn3_adapt : integral_fcn3
	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg3 = AdaptiveSparseGrid(mset3, leja01_closed_nested_new, tol=tol3, max_fcn_evals=N_quad3)
	result3, eval_dict3_adapt, final_pts3_ref_adapt, final_wts3_ref_adapt = adaptiveIntegrate!(asg3, quad_fcn3, verbose=true)

	use_QMC || (eval_dict3 = eval_dict3_adapt)
	
	final_pts3_ref = use_QMC ? hcat(final_pts3_ref_adapt, pts3_qmc) : final_pts3_ref_adapt
	final_wts3_ref = use_QMC ? vcat(length(final_wts3_ref_adapt)*final_wts3_ref_adapt, ones(N_qmc3)) : final_wts3_ref_adapt
	@info "" length(eval_dict3)
end

# ╔═╡ a6265e02-fb83-45b8-a896-ba688e1eaa4a
begin
	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	pts3_adapt = Inverse(trimap2_comp, zeros(0,size(final_pts3_ref,2)), final_pts3_ref)
	@info "We keep $(length(wts3_adapt)) quadrature points"
end

# ╔═╡ 8ba2d67e-e6b6-43bc-b20b-dac2e0e443ed
begin
	fig_adapt_quad3 = Figure(size=(800,850))
	gl_adapt_quad3 = fig_adapt_quad3[1,1] = GridLayout()
	pts3_markersize = 30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt)))
	Utils.scattermat(pts3_adapt, color=wts3_adapt, add_hist=false, markersize = pts3_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $3$", gridlayout = gl_adapt_quad3)
	Colorbar(fig_adapt_quad3[1,2], colorrange=extrema(wts3_adapt))
	saveFigure("quad3", fig_adapt_quad3)
	fig_adapt_quad3
end

# ╔═╡ 9e7d4022-c170-4689-bbef-738c8674696e
begin
	total_order_3 = 3
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	if !use_serialized
		trimap3 = Utils.deserialize_map(dim, serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_adapt, wts3_adapt, trimap2_comp, maxiters=50, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_3)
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
	if !use_serialized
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
begin
	marginals_1d_evals_3, marginals_2d_evals_3 = Utils.get_all_marginal_densities(exp.(-temper_beta3*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_3, marginals_2d_evals_3, "target_evals3", img_prefix, title=L"\pi_3", hidedecorations=true)
end

# ╔═╡ 9159c475-58ba-4cbb-b3c0-70f7e9fbbd7c
begin
	tol4 = 1e-2
	temper_beta4 = 0.6
	N_quad4 = 300
end

# ╔═╡ 1d1f75af-5177-428f-9158-ccd36295ae04
begin
	function integral_fcn4(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap3_comp, prefix, x_mat)
		log_likelihood = -temper_beta4*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap3, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	if use_QMC
		N_qmc4 = 50
		pts4_qmc = Utils.qmc_points(rng, dim, N_qmc4)
		eval_dict4 = Dict{Vector{Float64},Float64}()
		@progress for j in 1:N_qmc4
			eval_dict4[pts4_qmc[:,j]] = integral_fcn4(pts4_qmc[:,j])
		end
		qmc_est4 = mean(values(eval_dict4))
		function integral_fcn4_adapt(x)
			eval_x = integral_fcn4(x)
			eval_dict4[x] = eval_x
			(eval_x-qmc_est4)^2
		end
	end

	quad_fcn4 = use_QMC ? integral_fcn4_adapt : integral_fcn4
	mset4 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg4 = AdaptiveSparseGrid(mset4, gausspatterson01_nested, tol=tol4, max_fcn_evals=N_quad4)
	result4, eval_dict4_adapt, final_pts4_ref_adapt, final_wts4_ref_adapt = adaptiveIntegrate!(asg4, quad_fcn4, verbose=true)

	use_QMC || (eval_dict4 = eval_dict4_adapt)
	
	final_pts4_ref = use_QMC ? hcat(final_pts4_ref_adapt, pts4_qmc) : final_pts4_ref_adapt
	final_wts4_ref = use_QMC ? vcat(length(final_wts4_ref_adapt)*final_wts4_ref_adapt, ones(N_qmc4)) : final_wts4_ref_adapt
	@info "" length(eval_dict4)
end

# ╔═╡ 268ce481-e7a9-4f02-aa21-cb7bccc54246
begin
	wts4_adapt = [eval_dict4[final_pts4_ref[:,j]]*final_wts4_ref[j] for j in eachindex(final_wts4_ref)]
	wts4_adapt /= sum(wts4_adapt)
	pts4_adapt = Inverse(trimap3_comp, zeros(0,size(final_pts4_ref,2)), final_pts4_ref)
	keep_wts4 = (wts4_adapt .!= 0.) #.& (abs.(wts3_adapt) .< 10/length(wts3_adapt))
	wts4_adapt = wts4_adapt[keep_wts4]
	pts4_adapt = pts4_adapt[:, keep_wts4]
	@info "We keep $(length(wts4_adapt)) quadrature points"
end

# ╔═╡ 27b27253-18b2-42b8-837d-60b376c82444
begin
	fig_adapt_quad4 = Figure(size=(800,850))
	gl_adapt_quad4 = fig_adapt_quad4[1,1] = GridLayout()
	pts4_markersize = 30sqrt.(abs.(wts4_adapt)/maximum(abs.(wts4_adapt)))
	Utils.scattermat(pts4_adapt, color=wts4_adapt, add_hist=false, markersize = pts4_markersize, lims=(-0.01,1.01), title=L"Quadrature, level $4$", gridlayout = gl_adapt_quad4)
	Colorbar(fig_adapt_quad4[1,2], colorrange=extrema(wts4_adapt))
	saveFigure("quad4", fig_adapt_quad4)
	fig_adapt_quad4
end

# ╔═╡ 6b2cb90a-8e8b-4f2a-b29a-26deb798636e
begin
	total_order_4 = 5
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	if !use_serialized
		trimap4 = Utils.deserialize_map(dim, serialize_prefix_4)
	else
		trimap4,_ = Utils.TrainTransport_UniformPullbackRef(total_order_4, pts4_adapt, wts4_adapt, trimap3_comp, maxiters=50, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_4)
	end
end

# ╔═╡ a7597e15-97c6-43ea-9713-1efaac71a6ca
begin
	trimap4_comp = ComposedMap([trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Now we create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ 7a668f28-b3ab-49fb-ba94-dd17f9309a34
begin
	pullback_logpdf4 = nothing
	if !use_serialized
		pullback_logpdf4_fname = Utils.find_most_recent_files(["pullback_logpdf4"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf4_fname[]) pullback_logpdf4
	else
		pullback_logpdf4 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf4, pullback_trimap4, fine_grid_pullback_mesh_mat)
		pullback_logpdf4 = reshape(pullback_logpdf4, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf4_fname = joinpath(img_prefix,"pullback_logpdf4_$(now()).jld2")
		@save pullback_logpdf4_fname pullback_logpdf4
	end
	marginals_1d_pullback4, marginals_2d_pullback4 = Utils.get_all_marginal_densities(exp.(pullback_logpdf4))
end

# ╔═╡ c6b93aaf-a60d-4ade-93a1-f010df5d3810
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback4, marginals_2d_pullback4, "pullback_evals4", img_prefix, title=L"\overline{S}^\sharp_4\eta", hidedecorations=true)

# ╔═╡ 2efe2735-b183-41a6-917b-eedb096e221e
begin
	marginals_1d_evals_4, marginals_2d_evals_4 = Utils.get_all_marginal_densities(exp.(-temper_beta4*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_4, marginals_2d_evals_4, "target_evals4", img_prefix, title=L"\pi_4", hidedecorations=true)
end

# ╔═╡ 5616b1af-a47b-47ec-a760-f964f78a5ce8
begin
	tol5 = 1e-2
	temper_beta5 = 0.8
	N_quad5 = 300 #typemax(Int)
	function integral_fcn5(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap4_comp, prefix, x_mat)
		log_likelihood = -temper_beta5*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap4, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	if use_QMC
		N_qmc5 = 50
		pts5_qmc = Utils.qmc_points(rng, dim, N_qmc5)
		eval_dict5 = Dict{Vector{Float64},Float64}()
		@progress for j in 1:N_qmc5
			eval_dict5[pts5_qmc[:,j]] = integral_fcn5(pts5_qmc[:,j])
		end
		qmc_est5 = mean(values(eval_dict4))
		function integral_fcn5_adapt(x)
			eval_x = integral_fcn5(x)
			eval_dict5[x] = eval_x
			(eval_x-qmc_est5)^2
		end
	end

	quad_fcn5 = use_QMC ? integral_fcn5_adapt : integral_fcn5
	mset5 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg5 = AdaptiveSparseGrid(mset5, leja01_closed_nested_new, tol=tol5, max_fcn_evals=N_quad5)
	result5, eval_dict5_adapt, final_pts5_ref_adapt, final_wts5_ref_adapt = adaptiveIntegrate!(asg5, quad_fcn5, verbose=true)

	use_QMC || (eval_dict5 = eval_dict5_adapt)
	
	final_pts5_ref = use_QMC ? hcat(final_pts5_ref_adapt, pts5_qmc) : final_pts5_ref_adapt
	final_wts5_ref = use_QMC ? vcat(length(final_wts5_ref_adapt)*final_wts5_ref_adapt, ones(N_qmc5)) : final_wts5_ref_adapt
	@info "" length(eval_dict5)
end

# ╔═╡ ccc45e76-4ea3-455d-93f8-229c4ac82e91
begin
	wts5_adapt = [eval_dict5[final_pts5_ref[:,j]]*final_wts5_ref[j] for j in eachindex(final_wts5_ref)]
	wts5_adapt /= sum(wts5_adapt)
	pts5_adapt = Inverse(trimap4_comp, zeros(0,size(final_pts5_ref,2)), final_pts5_ref)
end

# ╔═╡ e17a210a-aef7-4453-b64a-7e49dca21cd6
begin
	fig_adapt_quad5 = Figure(size=(800,850))
	gl_adapt_quad5 = fig_adapt_quad5[1,1] = GridLayout()
	pts5_markersize = 30sqrt.(abs.(wts5_adapt)/maximum(abs.(wts5_adapt)))
	Utils.scattermat(pts5_adapt, color=wts5_adapt, add_hist=false, markersize = pts5_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $5$", gridlayout = gl_adapt_quad5)
	Colorbar(fig_adapt_quad5[1,2], colorrange=extrema(wts5_adapt))
	saveFigure("quad5", fig_adapt_quad5)
	fig_adapt_quad5
end

# ╔═╡ 236f423d-ca42-4069-afaf-9c8ed50b0a46
begin
	total_order_5 = 2
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if !use_serialized
		trimap5 = Utils.deserialize_map(dim, serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_adapt, wts5_adapt, trimap4_comp, maxiters=50, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ 76a0f815-8356-4a67-88d4-dcd2493057f5
begin
	trimap5_comp = ComposedMap([trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Now we create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ bf89d399-4e3b-4144-a798-3c29ec6fe5fa
begin
	pullback_logpdf5 = nothing
	if !use_serialized
		pullback_logpdf5_fname = Utils.find_most_recent_files(["pullback_logpdf5"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf5_fname[]) pullback_logpdf5
	else
		pullback_logpdf5 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf5, pullback_trimap5, fine_grid_pullback_mesh_mat)
		pullback_logpdf5 = reshape(pullback_logpdf5, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf5_fname = joinpath(img_prefix,"pullback_logpdf5_$(now()).jld2")
		@save pullback_logpdf5_fname pullback_logpdf5
	end
	marginals_1d_pullback5, marginals_2d_pullback5 = Utils.get_all_marginal_densities(exp.(pullback_logpdf5))
end

# ╔═╡ 305f8d7b-5588-443a-aeb7-c55a6371d257
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback5, marginals_2d_pullback5, "pullback_evals5", img_prefix, title=L"\overline{S}^\sharp_5\eta", hidedecorations=true)

# ╔═╡ b26ab1b0-20ad-4289-bd17-54e8d0d6d0b5
begin
	marginals_1d_evals_5, marginals_2d_evals_5 = Utils.get_all_marginal_densities(exp.(-temper_beta5*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_5, marginals_2d_evals_5, "target_evals5", img_prefix, title=L"\pi_5", hidedecorations=true)
end

# ╔═╡ 8c0a1886-abc2-4de6-bc38-0d72f61a7159
begin
	N_pullback_samps = 5000
	ref_pullback_samps = rand(rng, dim, N_pullback_samps)
end

# ╔═╡ d2ebb451-c086-42cb-9672-33ba93d50018
pullback_samps = Inverse(trimap5_comp, zeros(0, N_pullback_samps), ref_pullback_samps)

# ╔═╡ 732b6e9c-55d6-47d5-ae62-80a081c365f5
Utils.scattermat(pullback_samps, lims=(0.,1.), color=(:red,0.2), title=L"Samples of $\overline{S}_5^\sharp\eta$")

# ╔═╡ 498d7371-e92d-430e-b49e-cbbfc0ae6f1f
begin
	tol6 = 1e-3
	temper_beta6 = 1.0
	N_quad6 = 300 #typemax(Int)
	function integral_fcn6(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap5_comp, prefix, x_mat)
		log_likelihood = -temper_beta6*observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap5, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	# TODO
	# if use_QMC
	# 	N_qmc5 = 50
	# 	pts5_qmc = Utils.qmc_points(rng, dim, N_qmc5)
	# 	eval_dict5 = Dict{Vector{Float64},Float64}()
	# 	@progress for j in 1:N_qmc5
	# 		eval_dict5[pts5_qmc[:,j]] = integral_fcn5(pts5_qmc[:,j])
	# 	end
	# 	qmc_est5 = mean(values(eval_dict4))
	# 	function integral_fcn5_adapt(x)
	# 		eval_x = integral_fcn5(x)
	# 		eval_dict5[x] = eval_x
	# 		(eval_x-qmc_est5)^2
	# 	end
	# end

	quad_fcn6 = use_QMC ? integral_fcn6_adapt : integral_fcn6
	mset6 = MultiIndexing.CreateTotalOrder(dim, 2)
	asg6 = AdaptiveSparseGrid(mset6, gausspatterson01_nested, tol=tol6, max_fcn_evals=N_quad6)
	result6, eval_dict6_adapt, final_pts6_ref_adapt, final_wts6_ref_adapt = adaptiveIntegrate!(asg6, quad_fcn6, verbose=true)

	use_QMC || (eval_dict6 = eval_dict6_adapt)
	
	final_pts6_ref = use_QMC ? hcat(final_pts6_ref_adapt, pts5_qmc) : final_pts6_ref_adapt
	final_wts6_ref = use_QMC ? vcat(length(final_wts6_ref_adapt)*final_wts6_ref_adapt, ones(N_qmc6)) : final_wts6_ref_adapt
	@info "" length(eval_dict6)
end

# ╔═╡ e041c9fa-4e1e-46cc-be49-fc41489c9a8b
begin
	wts6_adapt = [eval_dict6[final_pts6_ref[:,j]]*final_wts6_ref[j] for j in eachindex(final_wts6_ref)]
	wts6_adapt /= sum(wts6_adapt)
	pts6_adapt = Inverse(trimap5_comp, zeros(0,size(final_pts6_ref,2)), final_pts6_ref)
end

# ╔═╡ 8aa7aa56-f151-45c7-be20-fc2d4b1be1ec
begin
	fig_adapt_quad6 = Figure(size=(800,850))
	gl_adapt_quad6 = fig_adapt_quad6[1,1] = GridLayout()
	pts6_markersize = 30sqrt.(abs.(wts6_adapt)/maximum(abs.(wts6_adapt)))
	Utils.scattermat(pts6_adapt, color=wts6_adapt, add_hist=false, markersize = pts6_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $6$", gridlayout = gl_adapt_quad6)
	Colorbar(fig_adapt_quad6[1,2], colorrange=extrema(wts6_adapt))
	saveFigure("quad6", fig_adapt_quad6)
	fig_adapt_quad6
end

# ╔═╡ 213aa455-dc29-4d1f-bb97-66026473d9dc
begin
	total_order_6 = 3
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	if !use_serialized
		trimap6 = Utils.deserialize_map(dim, serialize_prefix_6)
	else
		trimap6,_ = Utils.TrainTransport_UniformPullbackRef(total_order_6, pts6_adapt, wts6_adapt, trimap5_comp, maxiters=50, solver=Utils.Descent(), L2_penalty=Returns(1e-3), serialize_prefix=serialize_prefix_6)t
	end
end

# ╔═╡ 634a100a-a706-40c7-bf64-783a78c2b39e
begin
	trimap6_comp = ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Now we create $\overline{S}_6 = \overline{S}_5\circ S_6$"
end

# ╔═╡ cfb1ddcb-2620-424c-bf75-ebb6e41d4a58
begin
	pullback_logpdf6 = nothing
	if !use_serialized
		pullback_logpdf6_fname = Utils.find_most_recent_files(["pullback_logpdf6"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf6_fname[]) pullback_logpdf6
	else
		pullback_logpdf6 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf6, pullback_trimap6, fine_grid_pullback_mesh_mat)
		pullback_logpdf6 = reshape(pullback_logpdf6, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf6_fname = joinpath(img_prefix,"pullback_logpdf6_$(now()).jld2")
		@save pullback_logpdf6_fname pullback_logpdf6
	end
	marginals_1d_pullback6, marginals_2d_pullback6 = Utils.get_all_marginal_densities(exp.(pullback_logpdf6))
end

# ╔═╡ 8fdca1c5-5754-4b7b-a137-b477b925b598
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback6, marginals_2d_pullback6, "pullback_evals6", img_prefix, title=L"\overline{S}^\sharp_6\eta", hidedecorations=true)

# ╔═╡ dfb9bb43-719d-4a98-a163-8805b5d54a6d
begin
	marginals_1d_evals_6, marginals_2d_evals_6 = Utils.get_all_marginal_densities(exp.(-temper_beta6*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_6, marginals_2d_evals_6, "target_evals6", img_prefix, title=L"\pi_6", hidedecorations=true)
end

# ╔═╡ 12b406b4-491e-43a6-9f43-6bca17d10bf8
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

# ╔═╡ ba630ad3-9b4e-492c-a8d2-4da79b4d2c9e
begin
	# kls = [calculate_reverse_KL(pullback, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)]
	kl_end_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(S_6^\sharp\eta\|\pi_6) = %$kl_end_to_end"
end

# ╔═╡ 5b2ab875-b55d-4c71-86b3-091c1e34f263
begin
	num_evals_total = length(eval_dict0)+length(eval_dict1)+length(eval_dict2)+length(eval_dict3)+length(eval_dict4)+length(eval_dict5)
	md"### We've used a total of $num_evals_total PDE evaluations"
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
# ╠═c59883e5-aefd-464c-af01-5742c0210ad1
# ╟─efb3c6b1-e055-4ed7-8d8f-66fc934be845
# ╠═577a7e13-d11c-459a-a1d0-35e2458684d9
# ╠═7eb811e6-0321-4ba2-b9b9-c4d32fce7d5e
# ╟─b7df8946-220f-4be2-a5a0-b40ccf1cd30b
# ╟─05c10208-3d6e-45cc-a017-021953e9322f
# ╠═eb34d4ee-b448-4711-81a7-5209e7c60732
# ╠═d0921384-1ee5-4f0c-9c2e-387a1f5a1292
# ╠═98ba7d89-4512-40a6-9982-c0626b233714
# ╟─906d71a0-9554-4062-809d-5254346f6b0a
# ╟─15bd5763-27be-4898-a3e1-45438db8f2fd
# ╟─eef94def-1812-4a30-b90d-3552602413eb
# ╟─0e89d55c-ca6d-4ec5-b254-8975c3ccaf2e
# ╠═2999ce0e-8cf6-481e-8f6d-f26900d6633e
# ╠═fea5d9dc-b45e-401e-9ac0-d1442ba380e6
# ╠═f4b7667d-cf74-4e47-9765-37b367d9e0ce
# ╠═f052f450-53f3-4a01-8f8a-9f178b0b9592
# ╟─0bedc3f8-7dce-4fe5-a029-82b29854f5e3
# ╠═cde4d710-0cee-4ee6-a865-d68cd4fb3af9
# ╠═329be179-8f0f-4598-acfc-a9f8b73a762d
# ╠═8160d884-5b93-4f24-9061-77b6f7ec0900
# ╟─03a14e1a-78ca-4fa0-a20c-4047465b054f
# ╟─3dbc44d9-5027-4187-a6c1-53011c8c8eb3
# ╟─e0863f32-1092-4afc-95a4-549e06fcc2e4
# ╠═7a04be13-7077-4d99-a0c8-3eb18ebe338a
# ╠═9630153f-1fc5-4e5a-b37d-8f122e051d05
# ╠═ac177f7a-4539-4e54-96d4-556136819ffd
# ╟─f9ffc80f-a7a9-4fc7-a135-10b069e05b37
# ╟─99f9c8d9-adec-47d3-98a6-4fd1344376c0
# ╠═c527878d-75e0-4a4b-beec-80818c0696d6
# ╟─7b149471-72dd-45ef-a59c-7ef80552d52d
# ╠═d493b869-0eaf-4976-a53e-7b6b3cd6fb0c
# ╠═905ca806-53bc-4072-ba77-616ad153d8d5
# ╟─ba9d6670-c30f-4f65-a27c-ab264d2f33c1
# ╟─eff4d04c-aa64-40de-843b-fe752548c1b3
# ╠═8c84c3df-4bad-4eb9-9222-fabf01de847c
# ╠═26094616-f85d-4d91-9a81-a64f7e455200
# ╠═28191a50-9a21-474a-9a90-e4dc93705749
# ╠═f9ef2244-cce3-4652-9cdf-42f6deef262d
# ╟─c1e7b5b2-07bd-47d7-b778-30309ea3a16a
# ╠═31371330-556a-4fd3-a460-7dfad1241fe6
# ╠═0f389681-3005-4a76-b6fa-d6020edd6944
# ╠═a6265e02-fb83-45b8-a896-ba688e1eaa4a
# ╟─8ba2d67e-e6b6-43bc-b20b-dac2e0e443ed
# ╠═9e7d4022-c170-4689-bbef-738c8674696e
# ╠═b82ae736-166b-4c9c-ba5b-f776d1144750
# ╠═e257f41a-4c22-4414-9b14-71feeabd6aee
# ╠═fa834087-2a83-4edc-b48b-e0457d0e6062
# ╠═ccca3d0c-78d9-4e4d-b894-f1d5ec4ae058
# ╠═9159c475-58ba-4cbb-b3c0-70f7e9fbbd7c
# ╠═1d1f75af-5177-428f-9158-ccd36295ae04
# ╠═268ce481-e7a9-4f02-aa21-cb7bccc54246
# ╟─27b27253-18b2-42b8-837d-60b376c82444
# ╠═6b2cb90a-8e8b-4f2a-b29a-26deb798636e
# ╠═a7597e15-97c6-43ea-9713-1efaac71a6ca
# ╠═7a668f28-b3ab-49fb-ba94-dd17f9309a34
# ╠═c6b93aaf-a60d-4ade-93a1-f010df5d3810
# ╠═2efe2735-b183-41a6-917b-eedb096e221e
# ╠═5616b1af-a47b-47ec-a760-f964f78a5ce8
# ╠═ccc45e76-4ea3-455d-93f8-229c4ac82e91
# ╟─e17a210a-aef7-4453-b64a-7e49dca21cd6
# ╠═236f423d-ca42-4069-afaf-9c8ed50b0a46
# ╠═76a0f815-8356-4a67-88d4-dcd2493057f5
# ╠═bf89d399-4e3b-4144-a798-3c29ec6fe5fa
# ╠═305f8d7b-5588-443a-aeb7-c55a6371d257
# ╠═b26ab1b0-20ad-4289-bd17-54e8d0d6d0b5
# ╠═8c0a1886-abc2-4de6-bc38-0d72f61a7159
# ╠═d2ebb451-c086-42cb-9672-33ba93d50018
# ╟─732b6e9c-55d6-47d5-ae62-80a081c365f5
# ╠═498d7371-e92d-430e-b49e-cbbfc0ae6f1f
# ╠═e041c9fa-4e1e-46cc-be49-fc41489c9a8b
# ╟─8aa7aa56-f151-45c7-be20-fc2d4b1be1ec
# ╠═c010ae91-f86e-44f5-a53f-ddb8336de5bb
# ╠═213aa455-dc29-4d1f-bb97-66026473d9dc
# ╠═634a100a-a706-40c7-bf64-783a78c2b39e
# ╠═cfb1ddcb-2620-424c-bf75-ebb6e41d4a58
# ╟─8fdca1c5-5754-4b7b-a137-b477b925b598
# ╠═dfb9bb43-719d-4a98-a163-8805b5d54a6d
# ╠═12b406b4-491e-43a6-9f43-6bca17d10bf8
# ╠═ba630ad3-9b4e-492c-a8d2-4da79b4d2c9e
# ╟─5b2ab875-b55d-4c71-86b3-091c1e34f263
