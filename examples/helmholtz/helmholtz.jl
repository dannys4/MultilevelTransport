### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 87b364a6-42e5-11ef-2c20-0908d93340b4
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, PlutoUI, JLD2, ProgressLogging, SparseQuadrature; import MultiIndexing

# ╔═╡ b0fd5474-620f-47c5-905b-21f1aaeec745
begin
	img_prefix = "/root/figs/helmholtz/"
	serial_prefix = joinpath(img_prefix,"serial/")
	include("../utils.jl")
	ureal = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
end

# ╔═╡ 5a93d456-557c-4613-a73a-d2c0877e870f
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

# ╔═╡ 1f51d7be-c753-4e82-b16f-192640a3e42b
begin
	fig_states = Figure(size=(500,500))
	ax_real = Axis(fig_states[1,end], title=L"Solution $u$", aspect=1., titlesize=18)
	hreal = heatmap!(ax_real, sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1])
	scatter!(ax_real, [0.3], [0.3], markersize=18, color=:red)
	Colorbar(fig_states[1,end+1], hreal)
	saveFigure("true_soln", fig_states)
	fig_states
end

# ╔═╡ 80a21c45-8c80-4588-bd3a-e305a41e3efe
begin
	pde_params = ["t0", "t1"]
	rng = Xoshiro(2840282)
	obs_interface = ObservationInterface("input.yaml", pde_params)
	dim = length(pde_params)
	use_serialized=true
end

# ╔═╡ 4a692257-2328-43d2-9604-cf888e1deabd
begin
	grid_1d = grid_2d = obs_grid = nothing
	observation_grid_fname = joinpath(img_prefix,"observation_grid.jld2")
	if use_serialized
		@load observation_grid_fname grid_1d grid_2d obs_grid
	else
		grid_1d = 0:0.05:1.0
		grid_2d = reduce(hcat, [g1,g2] for g1 in grid_1d, g2 in grid_1d)
		obs_grid = Vector{Float64}(undef, size(grid_2d,2))
		@progress for j in eachindex(obs_grid)
			obs_grid[j] = observe(obs_interface, grid_2d[:,j])
		end
		@save observation_grid_fname grid_1d grid_2d obs_grid
	end
end

# ╔═╡ a8ba4228-0f81-4edb-86a9-cc84b77057f3
begin
	obs_vars = reshape([0.1/(4^j) for j in 0:3], 2, 2)
	likelihood_evals = Matrix{Vector{Float64}}(undef, size(obs_vars))
	fig_likelihoods = Figure(size=ntuple(j->500*size(obs_vars,j),ndims(obs_vars)))
	for idx in CartesianIndices(obs_vars)
		obs_var = obs_vars[idx]
		likelihood_evals[idx] = exp.(-obs_grid/(2*obs_var))
		ax = Axis(fig_likelihoods[idx[2],idx[1]], aspect=1.0) # Flip axes to give left->right, top->bottom grid
		heatmap!(grid_1d, grid_1d,
			reshape(likelihood_evals[idx]/maximum(likelihood_evals[idx]),
				length(grid_1d), :
			), colorrange=(0.,1.)
		)
		scatter!([0.3],[0.3], markersize=18,color=:red)
	end
	Colorbar(fig_likelihoods[:,end+1], colorrange=(0.,1.))
	Label(fig_likelihoods[0,:], L"$ $Tempered likelihoods", fontsize=18)
	saveFigure("tempered_likelihoods", fig_likelihoods)
	fig_likelihoods
end

# ╔═╡ eb76f011-8473-4a2a-a7c3-ab0e5a9eb8a2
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
		heatmap!(ax1, grid1d, grid1d, exp.(pullback_logpdf))
		heatmap!(ax2, grid1d, grid1d, exp.(log_true))
		heatmap!(ax_logratio, grid1d, grid1d, log_true - pullback_logpdf)
		saveFigure("pullback$level", fig)
		fig
	end
	md"### Add assorted plotting functions"
end

# ╔═╡ 9df0c4ee-b9ef-4468-9786-2da74d08d07a
begin
	reference_quad_points = Matrix{Float64}[]
	reference_quad_weights = Vector{Float64}[]
	reference_quad_evals = Vector{Float64}[]
	pattern = r"^quad_evals_ALL"
	all_quads = filter(filename -> occursin(pattern, filename), readdir(serial_prefix))
	# TODO CHOOSE MOST RECENT
	@load joinpath(serial_prefix, all_quads[1]) all_evals
	all_evals_nested = all_evals # Alias
	# Each eval: (index, point, weight, eval)
	all_evals = Tuple{Int64, Vector{Float64}, Float64, Float64}[]
	for core_evals in all_evals_nested
		for cache in core_evals
			append!(all_evals, cache)
		end
	end
	reference_quad_points, reference_quad_weights, reference_quad_evals = [reduce(hcat, t[j] for t in all_evals) for j in 2:4]

	function calculate_reverse_KL(trimap_pullback, ref_quad_pts, ref_quad_wts, model_evals, temper_param, obs_noise_var; trimap_zero_tol = 10eps(), target_zero_tol = 100eps(), verbose = false)
		N = length(ref_quad_wts)
		logpdf_trimap = zeros(length(ref_quad_wts))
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

# ╔═╡ cbea165c-0ae9-4424-b210-96a82a3d3049
function max_ESS(pts, wts, rev=true)
	sp_wts = sortperm(wts; rev)
	wts_view = j->@view(wts[sp_wts[j:end]])
	ESS_calcs = map(j->sum(wts_view(j))^2/sum(abs2, wts_view(j)), 1:length(wts))
	j_start = findmax(ESS_calcs)[2]
	pts_final = pts[:,sp_wts[j_start:end]]
	wts_final = wts[  sp_wts[j_start:end]]
	pts_final, wts_final
end

# ╔═╡ 61d3cf6e-6fe7-42e8-8250-5a9c5eb5000b
function create_integral_fcn(temper_beta, obs_interface, prev_trimap, prev_trimap_pullback, obs_noise_var)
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

# ╔═╡ c71d0a7d-a500-458c-bde9-963b834963bb
obs_noise_var = obs_vars[end]

# ╔═╡ bb287d09-8abe-4c54-933d-56fa415eba2d
begin
	markersize_refquad = exp.(-reference_quad_evals[:]/(4obs_noise_var)) .* reference_quad_weights[:]
	markersize_refquad *= 15/maximum(markersize_refquad)
	scatter(reference_quad_points, markersize = markersize_refquad, axis=(;title=L"High-fidelity quadrature for $\pi_M$", aspect=1., limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2"), figure=(;size=(500,500)))
end

# ╔═╡ 9e609ed7-4ec1-4602-83e1-7f2c7f8344b2
# begin
# 	temper_beta0 = 0.1
# 	N_eval0 = 50
# 	function integral_fcn0(x)
# 		likelihood = -temper_beta0*observe(obs_interface, collect(x))/(2obs_noise_var)
# 		exp(likelihood)
# 	end
# 	pts0 = Utils.qmc_points(rng, dim, N_eval0, false)
# 	eval_dict0 = Dict{Vector{Float64},Float64}()
# 	@progress for j in axes(pts0,2)
# 		eval_dict0[pts0[:,j]] = integral_fcn0(pts0[:,j])
# 	end
# 	wts0_final = [eval_dict0[pts0[:,j]] for j in axes(pts0,2)]
# 	wts0_final ./= sum(wts0_final)
# 	pts0_final = pts0

# 	@info "Total evaluations, step 0: $(length(eval_dict0))"
# end

# ╔═╡ 06873f6e-12cf-4f03-a2e4-ec57e81978f9
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ ad1dea55-09bd-4e98-8204-c2362f69b931
# begin
# 	Random.seed!(8402840)
# 	N_qmc0 = 150
# 	# pts0_qmc, wts0_qmc = Utils.CreateTensorQuadrature(Int(sqrt(N_qmc0)), dim)
# 	pts0_qmc = Utils.qmc_points(rng, dim, N_qmc0)
# 	wts0_qmc = fill(1/N_qmc0, N_qmc0)
# 	function integral_fcn0(x)
# 		exp(-observe(obs_interface, collect(x))/(2obs_vars[1]))
# 	end
# 	eval_dict0 = Dict{Vector{Float64},Float64}()
# 	qmc_est0 = []
# 	@progress for j in axes(pts0_qmc,2)
# 		eval_j = integral_fcn0(pts0_qmc[:,j])
# 		eval_dict0[pts0_qmc[:,j]] = eval_j
# 		push!(qmc_est0, eval_j*wts0_qmc[j])
# 	end
# 	qmc_est0 = sum(qmc_est0)
# end

# ╔═╡ d20767f7-4c34-4310-97ce-ea7e05bf7afc
# begin
# 	tol0 = 1e-3
# 	N_quad0 = 1000
# 	function integral_fcn0_adapt(x)
# 		eval_x = integral_fcn0(x)
# 		eval_dict0[x] = eval_x
# 		(eval_x - qmc_est0)^2
# 	end
# 	mset0 = MultiIndexing.CreateTotalOrder(dim, 3)
# 	asg0 = AdaptiveSparseGrid(mset0, leja01_open_nested, tol=tol0)
# 	result0, eval_dict0_adapt, final_pts0_adapt, final_wts0_adapt = adaptiveIntegrate!(asg0, integral_fcn0_adapt, verbose=true)
#
# 	final_pts0 = hcat(final_pts0_adapt, pts0_qmc)
# 	final_wts0 = vcat(length(final_wts0_adapt)*final_wts0_adapt, N_qmc0*wts0_qmc)
# 	@info "Total evaluations, step 0: $(length(eval_dict0))"
# 	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
# 	wts0_adapt /= sum(wts0_adapt)
# 	pts0_adapt, wts0_adapt = final_pts0, wts0_adapt
# 	@info "We keep $(length(wts0_adapt)) quadrature points"
# end

# ╔═╡ e66ee6fc-28e1-4212-a847-81a381092158
begin
	total_order_0 = 7
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	if !use_serialized
		trimap0 = Utils.deserialize_map(dim, serialize_prefix_0)
	else
		trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=1000, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_0)
	end
end

# ╔═╡ 57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
begin
	ref_distribution = product_distribution(fill(Uniform(),dim))
	pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)
end;

# ╔═╡ 6df2018f-6a2e-441c-9772-740f9a4026da
obs_grid_mat = reshape(obs_grid, length(grid_1d), :)

# ╔═╡ 6ed68e02-c856-43d6-a386-58c67153181d
create_comparison_plot(grid_1d, grid_2d, pullback_trimap0, temper_beta0, obs_grid_mat, obs_noise_var, 0)

# ╔═╡ 6ea5f81f-139b-4c1b-a319-c37180f7d97e
N_samples0 = 5000; scatter(Inverse(trimap0, zeros(0,N_samples0), rand(rng, dim, N_samples0)), axis=(;aspect=1., limits=(0.,1.,0.,1.)), color=(:red,0.2))

# ╔═╡ f3fc3850-b8ab-413b-9ce6-6ce16037ea29
begin
	tol1 = 1e-6
	temper_beta1 = 0.15
	N_eval1 = 100
	integral_fcn1 = create_integral_fcn(temper_beta1, obs_interface, trimap0, pullback_trimap0, obs_noise_var)
end

# ╔═╡ 42c23dfe-6d2a-4a34-90ce-7ae14fa5d8d1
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

# ╔═╡ 98527fac-d3eb-4254-b003-0ccc774a652f
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ 5fef6d35-8166-4efa-9f17-9ff6445f8784
begin
	total_order_1 = 5
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	if !use_serialized
		trimap1 = Utils.deserialize_map(dim, serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-4), serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ 15184ec6-5fe9-42e2-b9b9-5fe4139108cc
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 7e5f00a3-5104-47b8-8a1b-97de35ea85c5
create_comparison_plot(grid_1d, grid_2d, pullback_trimap1, temper_beta1, obs_grid_mat, obs_noise_var, 1)

# ╔═╡ 3dabf2f9-8df3-4713-a511-d27a6626cb74
N_samples1 = 5000; scatter(Inverse(trimap1_comp, zeros(0,N_samples1), rand(rng, dim, N_samples1)), axis=(;aspect=1., limits=(0.,1.,0.,1.)), color=(:red,0.2))

# ╔═╡ e4111b4d-ad2f-477b-9607-b5470a1f1a2a
# begin
# 	N_qmc1 = 25
# 	pts1_qmc = Utils.qmc_points(rng, dim, N_qmc1)
# 	eval_dict1 = Dict{Vector{Float64},Float64}()
# 	function integral_fcn1(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap0, prefix, x_mat)
# 		log_likelihood = -observe(obs_interface, pullback_x[:])/(obs_vars[2])
# 		log_pullback = [0.]
# 		# if exp(log_likelihood) < density_floor
# 		# 	return 0.
# 		# end
# 		Distributions.logpdf!(log_pullback, pullback_trimap0, pullback_x)
# 		exp(log_likelihood - log_pullback[])
# 	end
# 	@progress for j in axes(pts1_qmc,2)
# 		eval_dict1[pts1_qmc[:,j]] = integral_fcn1(pts1_qmc[:,j])
# 	end
# 	qmc_est1 = mean(values(eval_dict1))
# end

# ╔═╡ a82d0f89-f4de-4fe8-aec5-ec238e55e811
# begin
# 	tol1 = 1e-3
# 	N_quad1 = 1000
# 	function integral_fcn1_adapt(x)
# 		eval_x = integral_fcn1(x)
# 		eval_dict1[x] = eval_x
# 		(eval_x - qmc_est1)^2
# 	end
# 	mset1 = MultiIndexing.CreateTotalOrder(dim, 3)
# 	asg1 = AdaptiveSparseGrid(mset1, leja01_open_nested, tol=tol1, max_fcn_evals=N_quad1)
# 	result1, eval_dict1_adapt, final_pts1_ref_adapt, final_wts1_ref_adapt = adaptiveIntegrate!(asg1, integral_fcn1_adapt, verbose=true)	

# 	@info "Level 1 total evaluations: $(length(eval_dict1))"
# end

# ╔═╡ 437612bb-2175-4734-95d9-b1c43af98075
# begin	
# 	final_pts1_ref = hcat(final_pts1_ref_adapt, pts1_qmc)
# 	final_wts1_ref = vcat(length(final_wts1_ref_adapt)*final_wts1_ref_adapt, ones(N_qmc1))

# 	wts1_adapt = [eval_dict1[final_pts1_ref[:,j]]*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
# 	wts1_adapt /= sum(wts1_adapt)
# 	pts1_adapt = Inverse(trimap0, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
# 	keep_wts1 = wts1_adapt .!= 0.
# 	wts1_adapt = wts1_adapt[keep_wts1]
# 	pts1_adapt = pts1_adapt[:,keep_wts1]
# 	@info "We keep $(length(wts1_adapt)) quadrature points"
# end

# ╔═╡ 85208d54-555a-46ef-833c-240c47c182a9
# begin
# 	N_qmc2 = 75
# 	pts2_qmc = Utils.qmc_points(rng, dim, N_qmc2)
# 	function integral_fcn2(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap1_comp, prefix, x_mat)
# 		log_likelihood = -observe(obs_interface, pullback_x[:])/(2obs_vars[3])
# 		# if exp(log_likelihood) < density_floor
# 		# 	return 0.
# 		# end
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
# 		exp(log_likelihood - log_pullback[])
# 	end
# 	eval_dict2 = Dict{Vector{Float64},Float64}()
# 	@progress for j in axes(pts2_qmc,2)
# 		eval_dict2[pts2_qmc[:,j]] = integral_fcn2(pts2_qmc[:,j])
# 	end
	
# 	qmc_est2 = mean(values(eval_dict2))
# end

# ╔═╡ 31b3f909-9f13-4a3d-8895-b605419f8562
# begin
# 	tol2 = 1e-3
# 	N_quad2 = 1000
# 	function adapt_quad_integral_fcn2(x)
# 		eval_x = integral_fcn2(x)
# 		eval_dict2[x] = eval_x
# 		eval_x-qmc_est2
# 	end
# 	mset2 = MultiIndexing.CreateTotalOrder(dim, 3)
# 	asg2 = AdaptiveSparseGrid(mset2, leja01_open_nested, tol=tol2, max_fcn_evals=N_quad2)
# 	result2, eval_dict_adapt2, final_pts2_ref_quad, final_wts2_ref_quad = adaptiveIntegrate!(asg2, adapt_quad_integral_fcn2, verbose=true)

# 	final_pts2_ref = hcat(final_pts2_ref_quad, pts2_qmc)
# 	final_wts2_ref = vcat(length(final_wts2_ref_quad)*final_wts2_ref_quad, ones(N_qmc2))
# 	@info "Level 2: $(length(eval_dict2)) evaluations"
# end

# ╔═╡ 7931178e-2d0c-471f-92bd-b78051eacda0
begin
	N_eval2 = 50
	temper_beta2 = 0.3
end

# ╔═╡ d39e3bcf-b888-40a9-890f-dc8804f533f6
begin
	Random.seed!(rng, 2948204) #TODO: Remove, just needed for now
	integral_fcn2 = create_integral_fcn(temper_beta2, obs_interface, trimap1_comp, pullback_trimap1, obs_noise_var)
	
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2, false)
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_ref,2)
		eval_dict2[pts2_ref[:,j]] = integral_fcn2(pts2_ref[:,j])
	end

	wts2_final = [eval_dict2[pts2_ref[:,j]] for j in axes(pts2_ref,2)]
	wts2_final ./= sum(wts2_final)
	pts2_final = Inverse(trimap1_comp, zeros(0, N_eval2), pts2_ref)

	@info "Level 2 total evaluations: $(length(eval_dict2))"
end

# ╔═╡ e5af4b83-6827-48fe-bd3d-e91607775c8c
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ d9152505-63ab-4099-9564-695767497e5e
# begin
# 	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
# 	wts2_adapt /= sum(wts2_adapt)
# 	pts2_adapt = Inverse(trimap1_comp, zeros(0,size(final_pts2_ref,2)), final_pts2_ref)
# 	keep_wts2 = wts2_adapt .!= 0.
# 	wts2_adapt = wts2_adapt[keep_wts2]
# 	pts2_adapt = pts2_adapt[:, keep_wts2]
# 	@info "We keep $(length(wts2_adapt)) quadrature points"
# end

# ╔═╡ 93c6a882-0f6f-4aaa-a8d3-b66c8d924bc0
begin
	total_order_2 = 6
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	if !use_serialized
		trimap2 = Utils.deserialize_map(dim, serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1_comp, maxiters=20, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ cdfe3be8-d57a-4a61-a214-2ca4e760d80a
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_0\circ S_1 \circ S_2$"
end

# ╔═╡ ed31b76c-4603-4ae5-9df6-477c14ee037a
create_comparison_plot(grid_1d, grid_2d, pullback_trimap2, temper_beta2, obs_grid_mat, obs_noise_var, 2)

# ╔═╡ e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
pullback_samps2 = Inverse(trimap2_comp, zeros(0,5000), rand(rng, dim, 5000))

# ╔═╡ b0725333-cf97-4217-a21f-03f122816585
scatter(pullback_samps2, color=(:red,0.25), axis=(;aspect=1., limits=(0.,1.,0.,1.)))

# ╔═╡ 2e104720-53f9-4cba-a00a-ca1cebdd65cd
begin
	tol3 = 1e-2
	temper_beta3 = 0.5
	N_eval3 = 50
end

# ╔═╡ 4720580c-7ca1-495e-aa82-4f572cb426c8
begin
	Random.seed!(rng, 745826) #TODO: Remove, just needed for now
	integral_fcn3 = create_integral_fcn(temper_beta3, obs_interface, trimap2_comp, pullback_trimap2, obs_noise_var)
	
	pts3_ref = Utils.qmc_points(rng, dim, N_eval3, false)
	eval_dict3 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts3_ref,2)
		eval_dict3[pts3_ref[:,j]] = integral_fcn3(pts3_ref[:,j])
	end
	
	wts3_final = [eval_dict3[pts3_ref[:,j]] for j in axes(pts3_ref,2)]
	wts3_final ./= sum(wts3_final)
	pts3_final = Inverse(trimap2_comp, zeros(0, N_eval3), pts3_ref)
	@info "Level 3 total evaluations: $(length(eval_dict3))"
end

# ╔═╡ a228215d-0ebe-4368-b674-335f9fc2d3ca
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ c2a4f1d1-0158-4b58-86cf-f426d98dc526
# begin
# 	N_qmc3 = 50
# 	pts3_qmc = Utils.qmc_points(rng, dim, N_qmc3)
# 	function integral_fcn3(x)
# 		prefix = zeros(0,1)
# 		x_mat = collect(reshape(x, :, 1))
# 		pullback_x = Inverse(trimap2_comp, prefix, x_mat)
# 		log_likelihood = -observe(obs_interface, pullback_x[:])/(2obs_vars[4])
# 		# if exp(log_likelihood) < density_floor
# 		# 	return 0.
# 		# end
# 		log_pullback = [0.]
# 		Distributions.logpdf!(log_pullback, pullback_trimap2, pullback_x)
# 		exp(log_likelihood - log_pullback[])
# 	end
	
# 	eval_dict3 = Dict{Vector{Float64},Float64}()
# 	@progress for j in 1:N_qmc3
# 		eval_dict3[pts3_qmc[:,j]] = integral_fcn3(pts3_qmc[:,j])
# 	end
# 	qmc_est3 = mean(values(eval_dict3))
# end

# ╔═╡ 67107c4c-3961-4748-8763-4e70c0b88c56
# begin
# 	tol3 = 1e-3
# 	function integral_fcn3_adapt(x)
# 		eval_x = integral_fcn3(x)
# 		eval_dict3[x] = eval_x
# 		(eval_x-qmc_est3)^2
# 	end
# 	mset3 = MultiIndexing.CreateTotalOrder(dim, 3)
# 	asg3 = AdaptiveSparseGrid(mset3, leja01_open_nested, tol=tol3)
# 	result3, eval_dict3_adapt, final_pts3_ref_adapt, final_wts3_ref_adapt = adaptiveIntegrate!(asg3, integral_fcn3_adapt, verbose=true)
# 	final_pts3_ref = hcat(final_pts3_ref_adapt, pts3_qmc)
# 	final_wts3_ref = vcat(length(final_wts3_ref_adapt)*final_wts3_ref_adapt, ones(N_qmc3))
# 	@info "" length(eval_dict3)
# end

# ╔═╡ 00e35325-615b-4cae-863a-df586ab2d969
# begin
# 	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
# 	wts3_adapt /= sum(wts3_adapt)
# 	pts3_adapt = Inverse(trimap2_comp, zeros(0,size(final_pts3_ref,2)), final_pts3_ref)
# 	keep_wts3 = (wts3_adapt .!= 0.) #.& (abs.(wts3_adapt) .< 10/length(wts3_adapt))
# 	wts3_adapt = wts3_adapt[keep_wts3]
# 	pts3_adapt = pts3_adapt[:, keep_wts3]
# 	@info "We keep $(length(wts3_adapt)) quadrature points"
# end

# ╔═╡ 91510436-b538-4609-a7e3-ab1c3ad3e254
begin
	total_order_3 = 7
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	if !use_serialized
		trimap3 = Utils.deserialize_map(dim, serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=50, solver=Utils.AdaBelief(), L2_penalty=order->1e-1, serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 813cd038-e8b4-4006-a54f-5d41da7439cc
create_comparison_plot(grid_1d, grid_2d, pullback_trimap3, temper_beta3, obs_grid_mat, obs_noise_var, 3)

# ╔═╡ 204f2020-abe5-41df-80bd-9a1bc64804c3
pullback_samps3 = Inverse(trimap3_comp, zeros(0, 5000), rand(rng, dim, 5000))

# ╔═╡ b30e96af-c8ba-4330-b115-25cd8a053845
begin
	fig_pullback3_samps,_,_ = scatter(pullback_samps3, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_3^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback3_samps", fig_pullback3_samps)
	fig_pullback3_samps
end

# ╔═╡ b5683001-fa63-4fa0-a129-a846e4960996
begin
	tol4 = 1e-2
	temper_beta4 = 0.75
	N_eval4 = 50
end

# ╔═╡ 4242b03c-b50c-4ae4-92d0-33361b03d419
begin
	Random.seed!(rng, 626491) #TODO: Remove, just needed for now
	integral_fcn4 = create_integral_fcn(temper_beta4, obs_interface, trimap3_comp, pullback_trimap3, obs_noise_var)
	
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4, false)
	eval_dict4 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts4_ref,2)
		eval_dict4[pts4_ref[:,j]] = integral_fcn4(pts4_ref[:,j])
	end
	
	wts4_final = [eval_dict4[pts4_ref[:,j]] for j in axes(pts4_ref,2)]
	wts4_final ./= sum(wts4_final)
	pts4_final = Inverse(trimap3_comp, zeros(0, N_eval4), pts4_ref)
	@info "Level 4 total evaluations: $(length(eval_dict4))"
end

# ╔═╡ 92e72947-c781-4400-8934-77ad38661b80
create_quad_fig(pts4_final, wts4_final, 4)

# ╔═╡ dc53c313-ebee-4f43-98fb-61a780b461cc
begin
	total_order_4 = 7
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	if !use_serialized
		trimap4 = Utils.deserialize_map(dim, serialize_prefix_4)
	else
		trimap4,_ = Utils.TrainTransport_UniformPullbackRef(total_order_4, pts4_final, wts4_final, trimap3_comp, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-7), serialize_prefix=serialize_prefix_4)
	end
end

# ╔═╡ 34fe6fc4-82fa-4360-ba99-d9d735f1790f
begin
	trimap4_comp = ComposedMap([trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ ffd41857-f4ec-40fa-8be4-0f7d177a114d
create_comparison_plot(grid_1d, grid_2d, pullback_trimap4, temper_beta4, obs_grid_mat, obs_noise_var, 4)

# ╔═╡ a8201bfd-957e-4d90-8863-354697941d1e
pullback_samps4 = Inverse(trimap4_comp, zeros(0, 1000), rand(rng, dim, 1000))

# ╔═╡ daee0fbc-3e13-4e7b-a32a-e57aead16a6c
begin
	fig_pullback4_samps,_,_ = scatter(pullback_samps4, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_4^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback4_samps", fig_pullback4_samps)
	fig_pullback4_samps
end

# ╔═╡ 7d479468-0795-4cf9-849c-3156fdf5762d
begin
	temper_beta5 = 0.9
	N_eval5 = 75
	tol5=1e-2
end

# ╔═╡ edcd7b17-432a-4c9d-b6bb-d5e3395ab259
begin
	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
	integral_fcn5 = create_integral_fcn(temper_beta5, obs_interface, trimap4_comp, pullback_trimap4, obs_noise_var)
	
	pts5_ref = Utils.qmc_points(rng, dim, N_eval5, false)
	eval_dict5 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts5_ref,2)
		eval_dict5[pts5_ref[:,j]] = integral_fcn5(pts5_ref[:,j])
	end
	
	wts5_final = [eval_dict5[pts5_ref[:,j]] for j in axes(pts5_ref,2)]
	wts5_final ./= sum(wts5_final)
	pts5_final = Inverse(trimap4_comp, zeros(0, N_eval5), pts5_ref)

	@info "Level 5 total evaluations: $(length(eval_dict5))"
end

# ╔═╡ 5d0b2002-5dd8-4a29-913a-fa7529bd4517
create_quad_fig(pts5_final, wts5_final, 5)

# ╔═╡ 0d63c285-ace0-42e8-8562-0eb13c23c883
begin
	total_order_5 = 8
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if !use_serialized
		trimap5 = Utils.deserialize_map(dim, serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_final, wts5_final, trimap4_comp, maxiters=100, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ 12f8fa73-8dbc-4db5-95de-205dbe009f9c
begin
	trimap5_comp = ComposedMap([trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 5e6dda1d-913c-45cf-b859-65c100fef7fa
create_comparison_plot(grid_1d, grid_2d, pullback_trimap5, temper_beta5, obs_grid_mat, obs_noise_var, 5)

# ╔═╡ b6eaff1b-30b9-436c-80ff-c61ec39218b6
pullback_samps5 = Inverse(trimap5_comp, zeros(0, 5000), rand(rng, dim, 5000))

# ╔═╡ 714912d2-1390-42a2-ad72-f5e02ace9d89
begin
	fig_pullback5_samps,_,_ = scatter(pullback_samps5, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_5^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback5_samps", fig_pullback5_samps)
	fig_pullback5_samps
end

# ╔═╡ f1dd84f2-5b9c-43e5-a228-0b287c901850
begin
	kl_5_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points, reference_quad_weights, reference_quad_evals, 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_M) = %$kl_5_to_end"
end

# ╔═╡ 0e0c1542-cb8c-44eb-904b-8dd5c70f6ef3
begin
	temper_beta6 = 0.95
	N_eval6 = 75
end

# ╔═╡ cfc27acc-2ed9-455b-8c38-924458467d3d
begin
	Random.seed!(rng, 274853758) #TODO: Remove, just needed for now
	integral_fcn6 = create_integral_fcn(temper_beta6, obs_interface, trimap5_comp, pullback_trimap5, obs_noise_var)
	
	pts6_ref = Utils.qmc_points(rng, dim, N_eval6, false)
	eval_dict6 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts6_ref,2)
		eval_dict6[pts6_ref[:,j]] = integral_fcn6(pts6_ref[:,j])
	end
	
	wts6_final = [eval_dict6[pts6_ref[:,j]] for j in axes(pts6_ref,2)]
	wts6_final ./= sum(wts6_final)
	pts6_final = Inverse(trimap5_comp, zeros(0, N_eval6), pts6_ref)

	@info "Level 6 total evaluations: $(length(eval_dict6))"
end

# ╔═╡ fff6b68d-00a0-45a8-9cc0-867ef1c6cb7b
create_quad_fig(pts6_final, wts6_final, 6)

# ╔═╡ eebb45ba-7992-4323-8500-59024aa8d7b6
begin
	total_order_6 = 5
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	if !use_serialized
		trimap6 = Utils.deserialize_map(dim, serialize_prefix_6)
	else
		trimap6,_ = Utils.TrainTransport_UniformPullbackRef(total_order_6, pts6_final, wts6_final, trimap5_comp, maxiters=50, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_6)
	end
end

# ╔═╡ 16531de4-4f42-487f-857d-7ab6d0dfcf4e
begin
	trimap6_comp = ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Create $\overline{S}_6 = \overline{S}_5\circ S_6$"
end

# ╔═╡ e32a00b3-a157-45a1-bac4-096ce2fd6947
create_comparison_plot(grid_1d, grid_2d, pullback_trimap6, temper_beta6, obs_grid_mat, obs_noise_var, 6)

# ╔═╡ 770ca2fb-03d6-4e12-a102-ea76662de361
begin
	kl_6_to_end = calculate_reverse_KL(pullback_trimap6, reference_quad_points, reference_quad_weights, reference_quad_evals, 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_M) = %$kl_6_to_end"
end

# ╔═╡ 1edee63c-ceca-4f98-9147-ba7f514e8f16
pullback_samps6 = Inverse(trimap6_comp, zeros(0, 5000), rand(rng, dim, 5000))

# ╔═╡ 3986619c-7667-4e78-ba11-f2a7a7e617ed
begin
	fig_pullback6_samps,_,_ = scatter(pullback_samps6, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_6^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback6_samps", fig_pullback6_samps)
	fig_pullback6_samps
end

# ╔═╡ 8f61777d-0e93-4ea8-b534-417903c0a3ae
begin
	temper_beta7 = 1.0
	N_eval7 = 150
end

# ╔═╡ 6b33bd56-a4cd-465c-b653-01547e92ba77
begin
	Random.seed!(rng, 994058) #TODO: Remove, just needed for now
	integral_fcn7 = create_integral_fcn(temper_beta7, obs_interface, trimap6_comp, pullback_trimap6, obs_noise_var)
	
	pts7_ref = Utils.qmc_points(rng, dim, N_eval7, false)
	eval_dict7 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts7_ref,2)
		eval_dict7[pts7_ref[:,j]] = integral_fcn7(pts7_ref[:,j])
	end
	
	wts7_final = [eval_dict7[pts7_ref[:,j]] for j in axes(pts7_ref,2)]
	wts7_final ./= sum(wts7_final)
	pts7_final = Inverse(trimap6_comp, zeros(0, N_eval7), pts7_ref)

	@info "Level 7 total evaluations: $(length(eval_dict7))"
end

# ╔═╡ 73876d17-9587-4e17-9bde-c51c0d69ed78
create_quad_fig(pts7_final, wts7_final, 7)

# ╔═╡ c7c74088-e237-4a9e-b4b6-92e7db0c8961
begin
	total_order_7 = 7
	serialize_prefix_7 = joinpath(serial_prefix, "7/")
	if !use_serialized
		trimap7 = Utils.deserialize_map(dim, serialize_prefix_7)
	else
		trimap7,_ = Utils.TrainTransport_UniformPullbackRef(total_order_7, pts7_final, wts7_final, trimap6_comp, maxiters=250, solver=Utils.AdaBelief(), L2_penalty=Returns(1e-5), serialize_prefix=serialize_prefix_7)
	end
end

# ╔═╡ 74f1b659-3357-4981-bbd3-2fffbca9b1c3
begin
	trimap7_comp = ComposedMap([trimap7, trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap7 = Utils.PullbackDistribution(trimap7_comp, ref_distribution)
	md"Create $\overline{S}_7 = \overline{S}_6\circ S_7$"
end

# ╔═╡ 4b899025-6289-4ac5-b79a-eeedf7520c2a
create_comparison_plot(grid_1d, grid_2d, pullback_trimap7, temper_beta7, obs_grid_mat, obs_noise_var, 7)

# ╔═╡ 80d9b920-c005-4448-9086-64eae01fb166
begin
	kl_7_to_end = calculate_reverse_KL(pullback_trimap7, reference_quad_points, reference_quad_weights, reference_quad_evals, 1., obs_noise_var, target_zero_tol=Inf)
	L"$D_{KL}(\overline{S}_7^\sharp\eta\|\pi_M) = %$kl_7_to_end"
end

# ╔═╡ 141c75d6-3359-4dbe-96d4-81ec86f359ec
N_pullback7 = 2000; pullback_samps7 = Inverse(trimap7_comp, zeros(0, N_pullback7), rand(rng, dim, N_pullback7))

# ╔═╡ b98cb3b7-2013-4741-8f2d-06ae293d4448
begin
	fig_pullback7_samps,_,_ = scatter(pullback_samps7, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_7^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback7_samps", fig_pullback7_samps)
	fig_pullback7_samps
end

# ╔═╡ f66276d6-eacd-498b-9a4a-141cf31e6d7f
begin
	pullback_mean = mean(pullback_samps7, dims=2)[:]
	pullback_std = std(pullback_samps7, dims=2)[:]
	@info "" pullback_mean pullback_std
end

# ╔═╡ 03a8612e-ab94-42f8-aefb-46aff068d68c
begin
	IS_mean = pts7_final*wts7_final
	IS_std = sqrt.((pts7_final.^2)*wts7_final - IS_mean.^2)
	@info "" IS_mean IS_std
end

# ╔═╡ 1357e94e-2e09-4c82-a063-d41cdf5bf4f4
begin
	logpdf_target = -reference_quad_evals/(2*obs_noise_var)
	target_quad_weights = map(zip(logpdf_target, reference_quad_weights)) do (pp, ww)
		exp(pp) * ww
	end[:]
	
	normalizing_const = sum(target_quad_weights)
	target_quad_weights ./= normalizing_const
	ref_mean = reference_quad_points*target_quad_weights
	ref_std = sqrt.((reference_quad_points.^2)*target_quad_weights - ref_mean.^2)
	@info "" ref_mean ref_std
end

# ╔═╡ d335d379-427b-4f9b-9f19-30ff758c6f67
IS_mean_err = norm(IS_mean - ref_mean)/norm(ref_mean)

# ╔═╡ 874908b8-caad-4bfb-93d3-8f0268371a02
IS_std_err = norm(IS_std - ref_std)/norm(ref_std)

# ╔═╡ 0323d55c-caa8-4368-a477-807ebc563987
IS_mean_err^(-2), IS_std_err^(-2)

# ╔═╡ 60239b84-622c-4285-acda-679b5329df0e
begin
	temper_beta8 = 1.0
	N_eval8 = 150
	tol8=1e-4
end

# ╔═╡ 1fa1fe3b-e4e2-4535-ad72-d9b01d67401e
begin
	integral_fcn8 = create_integral_fcn(temper_beta8, obs_interface, trimap7_comp, pullback_trimap7, obs_noise_var)
	mset8 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg8 = AdaptiveSparseGrid(mset8, gausspatterson01_nested, tol=tol8)
	result8, eval_dict8, final_pts8_ref, final_wts8_ref = adaptiveIntegrate!(asg8, integral_fcn8, verbose=true, max_fcn_evals=N_eval8)
	@info "" length(eval_dict6)
end

# ╔═╡ 7af782ac-8242-4638-894f-7709222d480d
begin
	wts8_adapt = [eval_dict8[final_pts8_ref[:,j]]*final_wts8_ref[j] for j in eachindex(final_wts8_ref)]
	wts8_adapt /= sum(wts8_adapt)
	pts8_adapt = Inverse(trimap7_comp, zeros(0,length(wts8_adapt)), final_pts8_ref)
end

# ╔═╡ 93496fdb-329f-4aed-910d-9e25e192a308
begin
	num_evals = length.([eval_dict0, eval_dict1, eval_dict2, eval_dict3, eval_dict4, eval_dict5, eval_dict6, eval_dict7])
	num_evals_str = join(string.(num_evals), " + ")
	num_evals_total = sum(num_evals)
	md"### We use a total of $num_evals_str = $num_evals_total function evaluations"
end

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╠═b0fd5474-620f-47c5-905b-21f1aaeec745
# ╟─1f51d7be-c753-4e82-b16f-192640a3e42b
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╠═4a692257-2328-43d2-9604-cf888e1deabd
# ╟─a8ba4228-0f81-4edb-86a9-cc84b77057f3
# ╟─eb76f011-8473-4a2a-a7c3-ab0e5a9eb8a2
# ╟─9df0c4ee-b9ef-4468-9786-2da74d08d07a
# ╟─cbea165c-0ae9-4424-b210-96a82a3d3049
# ╟─61d3cf6e-6fe7-42e8-8250-5a9c5eb5000b
# ╠═c71d0a7d-a500-458c-bde9-963b834963bb
# ╠═bb287d09-8abe-4c54-933d-56fa415eba2d
# ╠═9e609ed7-4ec1-4602-83e1-7f2c7f8344b2
# ╟─06873f6e-12cf-4f03-a2e4-ec57e81978f9
# ╟─ad1dea55-09bd-4e98-8204-c2362f69b931
# ╟─d20767f7-4c34-4310-97ce-ea7e05bf7afc
# ╠═e66ee6fc-28e1-4212-a847-81a381092158
# ╠═57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
# ╠═6df2018f-6a2e-441c-9772-740f9a4026da
# ╟─6ed68e02-c856-43d6-a386-58c67153181d
# ╟─6ea5f81f-139b-4c1b-a319-c37180f7d97e
# ╠═f3fc3850-b8ab-413b-9ce6-6ce16037ea29
# ╠═42c23dfe-6d2a-4a34-90ce-7ae14fa5d8d1
# ╟─98527fac-d3eb-4254-b003-0ccc774a652f
# ╠═5fef6d35-8166-4efa-9f17-9ff6445f8784
# ╠═15184ec6-5fe9-42e2-b9b9-5fe4139108cc
# ╠═7e5f00a3-5104-47b8-8a1b-97de35ea85c5
# ╠═3dabf2f9-8df3-4713-a511-d27a6626cb74
# ╟─e4111b4d-ad2f-477b-9607-b5470a1f1a2a
# ╟─a82d0f89-f4de-4fe8-aec5-ec238e55e811
# ╟─437612bb-2175-4734-95d9-b1c43af98075
# ╟─85208d54-555a-46ef-833c-240c47c182a9
# ╟─31b3f909-9f13-4a3d-8895-b605419f8562
# ╠═7931178e-2d0c-471f-92bd-b78051eacda0
# ╠═d39e3bcf-b888-40a9-890f-dc8804f533f6
# ╟─e5af4b83-6827-48fe-bd3d-e91607775c8c
# ╟─d9152505-63ab-4099-9564-695767497e5e
# ╠═93c6a882-0f6f-4aaa-a8d3-b66c8d924bc0
# ╠═cdfe3be8-d57a-4a61-a214-2ca4e760d80a
# ╠═ed31b76c-4603-4ae5-9df6-477c14ee037a
# ╠═e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
# ╠═b0725333-cf97-4217-a21f-03f122816585
# ╠═2e104720-53f9-4cba-a00a-ca1cebdd65cd
# ╠═4720580c-7ca1-495e-aa82-4f572cb426c8
# ╟─a228215d-0ebe-4368-b674-335f9fc2d3ca
# ╟─c2a4f1d1-0158-4b58-86cf-f426d98dc526
# ╟─67107c4c-3961-4748-8763-4e70c0b88c56
# ╟─00e35325-615b-4cae-863a-df586ab2d969
# ╠═91510436-b538-4609-a7e3-ab1c3ad3e254
# ╠═6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
# ╟─813cd038-e8b4-4006-a54f-5d41da7439cc
# ╠═204f2020-abe5-41df-80bd-9a1bc64804c3
# ╠═b30e96af-c8ba-4330-b115-25cd8a053845
# ╠═b5683001-fa63-4fa0-a129-a846e4960996
# ╠═4242b03c-b50c-4ae4-92d0-33361b03d419
# ╠═92e72947-c781-4400-8934-77ad38661b80
# ╠═dc53c313-ebee-4f43-98fb-61a780b461cc
# ╠═34fe6fc4-82fa-4360-ba99-d9d735f1790f
# ╟─ffd41857-f4ec-40fa-8be4-0f7d177a114d
# ╠═a8201bfd-957e-4d90-8863-354697941d1e
# ╟─daee0fbc-3e13-4e7b-a32a-e57aead16a6c
# ╠═7d479468-0795-4cf9-849c-3156fdf5762d
# ╠═edcd7b17-432a-4c9d-b6bb-d5e3395ab259
# ╟─5d0b2002-5dd8-4a29-913a-fa7529bd4517
# ╠═0d63c285-ace0-42e8-8562-0eb13c23c883
# ╠═12f8fa73-8dbc-4db5-95de-205dbe009f9c
# ╠═5e6dda1d-913c-45cf-b859-65c100fef7fa
# ╠═b6eaff1b-30b9-436c-80ff-c61ec39218b6
# ╟─714912d2-1390-42a2-ad72-f5e02ace9d89
# ╟─f1dd84f2-5b9c-43e5-a228-0b287c901850
# ╠═0e0c1542-cb8c-44eb-904b-8dd5c70f6ef3
# ╠═cfc27acc-2ed9-455b-8c38-924458467d3d
# ╠═fff6b68d-00a0-45a8-9cc0-867ef1c6cb7b
# ╠═eebb45ba-7992-4323-8500-59024aa8d7b6
# ╠═16531de4-4f42-487f-857d-7ab6d0dfcf4e
# ╠═e32a00b3-a157-45a1-bac4-096ce2fd6947
# ╟─770ca2fb-03d6-4e12-a102-ea76662de361
# ╠═1edee63c-ceca-4f98-9147-ba7f514e8f16
# ╟─3986619c-7667-4e78-ba11-f2a7a7e617ed
# ╠═8f61777d-0e93-4ea8-b534-417903c0a3ae
# ╠═6b33bd56-a4cd-465c-b653-01547e92ba77
# ╠═73876d17-9587-4e17-9bde-c51c0d69ed78
# ╠═c7c74088-e237-4a9e-b4b6-92e7db0c8961
# ╠═74f1b659-3357-4981-bbd3-2fffbca9b1c3
# ╟─4b899025-6289-4ac5-b79a-eeedf7520c2a
# ╠═80d9b920-c005-4448-9086-64eae01fb166
# ╠═141c75d6-3359-4dbe-96d4-81ec86f359ec
# ╠═b98cb3b7-2013-4741-8f2d-06ae293d4448
# ╠═f66276d6-eacd-498b-9a4a-141cf31e6d7f
# ╠═03a8612e-ab94-42f8-aefb-46aff068d68c
# ╠═1357e94e-2e09-4c82-a063-d41cdf5bf4f4
# ╠═d335d379-427b-4f9b-9f19-30ff758c6f67
# ╠═874908b8-caad-4bfb-93d3-8f0268371a02
# ╠═0323d55c-caa8-4368-a477-807ebc563987
# ╠═60239b84-622c-4285-acda-679b5329df0e
# ╠═1fa1fe3b-e4e2-4535-ad72-d9b01d67401e
# ╠═7af782ac-8242-4638-894f-7709222d480d
# ╟─93496fdb-329f-4aed-910d-9e25e192a308
