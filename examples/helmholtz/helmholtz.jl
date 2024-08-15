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

# ╔═╡ 8d7a32a9-3643-45b6-9d12-f293881991fd
using FastGaussQuadrature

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

# ╔═╡ ad1dea55-09bd-4e98-8204-c2362f69b931
begin
	Random.seed!(8402840)
	N_qmc0 = 150
	# pts0_qmc, wts0_qmc = Utils.CreateTensorQuadrature(Int(sqrt(N_qmc0)), dim)
	pts0_qmc = Utils.qmc_points(rng, dim, N_qmc0)
	wts0_qmc = fill(1/N_qmc0, N_qmc0)
	function integral_fcn0(x)
		exp(-observe(obs_interface, collect(x))/(2obs_vars[1]))
	end
	eval_dict0 = Dict{Vector{Float64},Float64}()
	qmc_est0 = []
	@progress for j in axes(pts0_qmc,2)
		eval_j = integral_fcn0(pts0_qmc[:,j])
		eval_dict0[pts0_qmc[:,j]] = eval_j
		push!(qmc_est0, eval_j*wts0_qmc[j])
	end
	qmc_est0 = sum(qmc_est0)
end

# ╔═╡ d20767f7-4c34-4310-97ce-ea7e05bf7afc
begin
	tol0 = 1e-3
	N_quad0 = 1000
	function integral_fcn0_adapt(x)
		eval_x = integral_fcn0(x)
		eval_dict0[x] = eval_x
		(eval_x - qmc_est0)^2
	end
	mset0 = MultiIndexing.CreateTotalOrder(dim, 3)
	asg0 = AdaptiveSparseGrid(mset0, leja01_open_nested, tol=tol0)
	result0, eval_dict0_adapt, final_pts0_adapt, final_wts0_adapt = adaptiveIntegrate!(asg0, integral_fcn0_adapt, verbose=true)

	final_pts0 = hcat(final_pts0_adapt, pts0_qmc)
	final_wts0 = vcat(length(final_wts0_adapt)*final_wts0_adapt, N_qmc0*wts0_qmc)
	@info "Total evaluations, step 0: $(length(eval_dict0))"
end

# ╔═╡ eb76f011-8473-4a2a-a7c3-ab0e5a9eb8a2
begin
	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt, wts0_adapt = final_pts0, wts0_adapt
	@info "We keep $(length(wts0_adapt)) quadrature points"
end

# ╔═╡ 791b5f64-a7a2-4ed4-a1fc-886ad6102116
begin
	fig_quad0 = Figure(size=(800,850))
	ax_quad0 = Axis(fig_quad0[1,1], title=L"Quadrature, level $0$", limits=(-0.05,1.05,-0.05,1.05), titlesize=18)
	pts0_markersize = 30sqrt.(abs.(wts0_adapt)/maximum(abs.(wts0_adapt)))
	scatter!(pts0_adapt, color=wts0_adapt, markersize=pts0_markersize)
	Colorbar(fig_quad0[1,2], colorrange=extrema(wts0_adapt))
	saveFigure("quad0", fig_quad0)
	fig_quad0
end

# ╔═╡ e66ee6fc-28e1-4212-a847-81a381092158
begin
	total_order_0 = 7
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	if !use_serialized
		trimap0 = Utils.deserialize_map(dim, serialize_prefix_0)
	else
		trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=400, solver=Utils.AdaBelief(), L2_penalty=order->1e-1, serialize_prefix=serialize_prefix_0)
	end
end

# ╔═╡ 57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
begin
	ref_distribution = product_distribution(fill(Uniform(),dim))
	pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution)
end;

# ╔═╡ bace6d97-bc37-4182-bbec-d87eda57360a
begin
	fig_contour0 = Figure(size=(800,400))
	ax_contour_pullback0 = Axis(fig_contour0[1,1], title= L"Pullback density $S^\sharp_0\eta$")
	ax_contour_true0 = Axis(fig_contour0[1,2], title=L"True density $\pi_0(\theta_x,\theta_y)$")
	pullback_logpdf0 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_logpdf0, pullback_trimap0, grid_2d)
	pullback_logpdf0 = reshape(pullback_logpdf0, length(grid_1d),:)
	heatmap!(ax_contour_pullback0, grid_1d, grid_1d, exp.(pullback_logpdf0))
	heatmap!(ax_contour_true0, grid_1d, grid_1d, reshape(likelihood_evals[1], length(grid_1d),:))
	saveFigure("pullback0", fig_contour0)
	fig_contour0
end

# ╔═╡ 212f86e1-3bb0-41a1-af55-db2da6ffef3c
density_floor=1e-8

# ╔═╡ e4111b4d-ad2f-477b-9607-b5470a1f1a2a
begin
	N_qmc1 = 25
	pts1_qmc = Utils.qmc_points(rng, dim, N_qmc1)
	eval_dict1 = Dict{Vector{Float64},Float64}()
	function integral_fcn1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0, prefix, x_mat)
		log_likelihood = -observe(obs_interface, pullback_x[:])/(obs_vars[2])
		log_pullback = [0.]
		# if exp(log_likelihood) < density_floor
		# 	return 0.
		# end
		Distributions.logpdf!(log_pullback, pullback_trimap0, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	@progress for j in axes(pts1_qmc,2)
		eval_dict1[pts1_qmc[:,j]] = integral_fcn1(pts1_qmc[:,j])
	end
	qmc_est1 = mean(values(eval_dict1))
end

# ╔═╡ a82d0f89-f4de-4fe8-aec5-ec238e55e811
begin
	tol1 = 1e-3
	N_quad1 = 1000
	function integral_fcn1_adapt(x)
		eval_x = integral_fcn1(x)
		eval_dict1[x] = eval_x
		(eval_x - qmc_est1)^2
	end
	mset1 = MultiIndexing.CreateTotalOrder(dim, 3)
	asg1 = AdaptiveSparseGrid(mset1, leja01_open_nested, tol=tol1, max_fcn_evals=N_quad1)
	result1, eval_dict1_adapt, final_pts1_ref_adapt, final_wts1_ref_adapt = adaptiveIntegrate!(asg1, integral_fcn1_adapt, verbose=true)	

	@info "Level 1 total evaluations: $(length(eval_dict1))"
end

# ╔═╡ 437612bb-2175-4734-95d9-b1c43af98075
begin	
	final_pts1_ref = hcat(final_pts1_ref_adapt, pts1_qmc)
	final_wts1_ref = vcat(length(final_wts1_ref_adapt)*final_wts1_ref_adapt, ones(N_qmc1))

	wts1_adapt = [eval_dict1[final_pts1_ref[:,j]]*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
	keep_wts1 = wts1_adapt .!= 0.
	wts1_adapt = wts1_adapt[keep_wts1]
	pts1_adapt = pts1_adapt[:,keep_wts1]
	@info "We keep $(length(wts1_adapt)) quadrature points"
end

# ╔═╡ b0eb5bc6-1995-4299-a3c5-fc77e1724eb6
begin
	fig_quad1 = Figure(size=(800,850))
	ax_quad1 = Axis(fig_quad1[1,1], title=L"Quadrature rule, level $1$", titlesize=18, limits=(-0.05,1.05,-0.05,1.05))
	pts1_markersize = 30sqrt.(abs.(wts1_adapt)/maximum(abs.(wts1_adapt)))
	scatter!(pts1_adapt, color=wts1_adapt, markersize=pts1_markersize)
	Colorbar(fig_quad1[1,2], colorrange=extrema(wts1_adapt))
	saveFigure("quad1", fig_quad1)
	fig_quad1
end

# ╔═╡ 5fef6d35-8166-4efa-9f17-9ff6445f8784
begin
	total_order_1 = 2
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	if !use_serialized
		trimap1 = Utils.deserialize_map(dim, serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=order->1e-1, serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ 15184ec6-5fe9-42e2-b9b9-5fe4139108cc
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ c59c71b3-eaab-441c-adeb-b15b76d0ed02
begin
	fig_contour1 = Figure(size=(800,400))
	ax_contour_pullback1 = Axis(fig_contour1[1,1], title= L"Pullback density $S^\sharp_1\eta$")
	ax_contour_true1 = Axis(fig_contour1[1,2], title=L"True density $\pi_1(\theta_x,\theta_y)$")
	pullback_logpdf1 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_logpdf1, pullback_trimap1, grid_2d)
	pullback_logpdf1 = reshape(pullback_logpdf1, length(grid_1d),:)
	offset1 = 0
	heatmap!(ax_contour_pullback1, grid_1d[1+offset1:end-offset1], grid_1d[1+offset1:end-offset1], exp.(pullback_logpdf1)[1+offset1:end-offset1,1+offset1:end-offset1])
	heatmap!(ax_contour_true1, grid_1d, grid_1d, reshape(likelihood_evals[2], length(grid_1d),:))
	saveFigure("pullback1", fig_contour1)
	fig_contour1
end

# ╔═╡ 85208d54-555a-46ef-833c-240c47c182a9
begin
	N_qmc2 = 75
	pts2_qmc = Utils.qmc_points(rng, dim, N_qmc2)
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp, prefix, x_mat)
		log_likelihood = -observe(obs_interface, pullback_x[:])/(2obs_vars[3])
		# if exp(log_likelihood) < density_floor
		# 	return 0.
		# end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_qmc,2)
		eval_dict2[pts2_qmc[:,j]] = integral_fcn2(pts2_qmc[:,j])
	end
	
	qmc_est2 = mean(values(eval_dict2))
end

# ╔═╡ 31b3f909-9f13-4a3d-8895-b605419f8562
begin
	tol2 = 1e-3
	N_quad2 = 1000
	function adapt_quad_integral_fcn2(x)
		eval_x = integral_fcn2(x)
		eval_dict2[x] = eval_x
		eval_x-qmc_est2
	end
	mset2 = MultiIndexing.CreateTotalOrder(dim, 3)
	asg2 = AdaptiveSparseGrid(mset2, leja01_open_nested, tol=tol2, max_fcn_evals=N_quad2)
	result2, eval_dict_adapt2, final_pts2_ref_quad, final_wts2_ref_quad = adaptiveIntegrate!(asg2, adapt_quad_integral_fcn2, verbose=true)

	final_pts2_ref = hcat(final_pts2_ref_quad, pts2_qmc)
	final_wts2_ref = vcat(length(final_wts2_ref_quad)*final_wts2_ref_quad, ones(N_qmc2))
	@info "Level 2: $(length(eval_dict2)) evaluations"
end

# ╔═╡ d9152505-63ab-4099-9564-695767497e5e
begin
	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp, zeros(0,size(final_pts2_ref,2)), final_pts2_ref)
	keep_wts2 = wts2_adapt .!= 0.
	wts2_adapt = wts2_adapt[keep_wts2]
	pts2_adapt = pts2_adapt[:, keep_wts2]
	@info "We keep $(length(wts2_adapt)) quadrature points"
end

# ╔═╡ 7dec0f14-0506-475f-9f37-9b88da45d2ab
begin
	fig_quad2 = Figure(size=(800,850))
	ax_quad2 = Axis(fig_quad2[1,1], title=L"Quadrature rule, level $2$", titlesize=18, limits=(-0.05,1.05,-0.05,1.05))
	pts2_markersize = 30sqrt.(abs.(wts2_adapt)/maximum(abs.(wts2_adapt)))
	scatter!(pts2_adapt, color=wts2_adapt, markersize=pts2_markersize)
	Colorbar(fig_quad2[1,2], colorrange=extrema(wts2_adapt))
	saveFigure("quad2", fig_quad2)
	fig_quad2
end

# ╔═╡ 93c6a882-0f6f-4aaa-a8d3-b66c8d924bc0
begin
	total_order_2 = 6
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	if !use_serialized
		trimap2 = Utils.deserialize_map(dim, serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=order->1e-3, serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ cdfe3be8-d57a-4a61-a214-2ca4e760d80a
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_0\circ S_1 \circ S_2$"
end

# ╔═╡ ed31b76c-4603-4ae5-9df6-477c14ee037a
begin
	fig_contour2 = Figure(size=(800,400))
	ax_contour_pullback2 = Axis(fig_contour2[1,1], title= L"Pullback density $S^\sharp_2\eta$")
	ax_contour_true2 = Axis(fig_contour2[1,2], title=L"True density $\pi_2(\theta_x,\theta_y)$")
	pullback_logpdf2 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_logpdf2, pullback_trimap2, grid_2d)
	pullback_logpdf2 = reshape(pullback_logpdf2, length(grid_1d),:)
	offset2 = 0
	heatmap!(ax_contour_pullback2, grid_1d[1+offset2:end-offset2], grid_1d[1+offset2:end-offset2], exp.(pullback_logpdf2)[1+offset2:end-offset2,1+offset2:end-offset2])
	heatmap!(ax_contour_true2, grid_1d, grid_1d, reshape(likelihood_evals[3], length(grid_1d),:))
	saveFigure("pullback2", fig_contour2)
	fig_contour2
end

# ╔═╡ e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
pullback_samps2 = Inverse(trimap2_comp, zeros(0,5000), rand(rng, dim, 5000))

# ╔═╡ b0725333-cf97-4217-a21f-03f122816585
scatter(pullback_samps2, color=(:red,0.25), markersize=18, axis=(;aspect=1.), figure=(;size=(800,800)))

# ╔═╡ c2a4f1d1-0158-4b58-86cf-f426d98dc526
begin
	N_qmc3 = 50
	pts3_qmc = Utils.qmc_points(rng, dim, N_qmc3)
	function integral_fcn3(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap2_comp, prefix, x_mat)
		log_likelihood = -observe(obs_interface, pullback_x[:])/(2obs_vars[4])
		# if exp(log_likelihood) < density_floor
		# 	return 0.
		# end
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

# ╔═╡ 67107c4c-3961-4748-8763-4e70c0b88c56
begin
	tol3 = 1e-3
	function integral_fcn3_adapt(x)
		eval_x = integral_fcn3(x)
		eval_dict3[x] = eval_x
		(eval_x-qmc_est3)^2
	end
	mset3 = MultiIndexing.CreateTotalOrder(dim, 3)
	asg3 = AdaptiveSparseGrid(mset3, leja01_open_nested, tol=tol3)
	result3, eval_dict3_adapt, final_pts3_ref_adapt, final_wts3_ref_adapt = adaptiveIntegrate!(asg3, integral_fcn3_adapt, verbose=true)
	final_pts3_ref = hcat(final_pts3_ref_adapt, pts3_qmc)
	final_wts3_ref = vcat(length(final_wts3_ref_adapt)*final_wts3_ref_adapt, ones(N_qmc3))
	@info "" length(eval_dict3)
end

# ╔═╡ 00e35325-615b-4cae-863a-df586ab2d969
begin
	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	pts3_adapt = Inverse(trimap2_comp, zeros(0,size(final_pts3_ref,2)), final_pts3_ref)
	keep_wts3 = (wts3_adapt .!= 0.) #.& (abs.(wts3_adapt) .< 10/length(wts3_adapt))
	wts3_adapt = wts3_adapt[keep_wts3]
	pts3_adapt = pts3_adapt[:, keep_wts3]
	@info "We keep $(length(wts3_adapt)) quadrature points"
end

# ╔═╡ 55d38112-27ae-49c6-9728-d19b9e856411
begin
	fig_quad3 = Figure(size=(800,800))
	ax_quad3 = Axis(fig_quad3[1,1], title=L"Quadrature rule, level $3$", aspect=1., titlesize=18, limits=(-0.05,1.05,-0.05,1.05))
	pts3_markersize = 30sqrt.(abs.(wts3_adapt)/maximum(abs.(wts3_adapt)))
	scatter!(pts3_adapt, color=wts3_adapt, markersize=pts3_markersize)
	Colorbar(fig_quad3[1,2], colorrange=extrema(wts3_adapt))
	saveFigure("quad3", fig_quad3)
	fig_quad3
end

# ╔═╡ 91510436-b538-4609-a7e3-ab1c3ad3e254
begin
	total_order_3 = 7
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	if !use_serialized
		trimap3 = Utils.deserialize_map(dim, serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_adapt, wts3_adapt, trimap2_comp, maxiters=200, solver=Utils.AdaBelief(), L2_penalty=order->1e-3, serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 813cd038-e8b4-4006-a54f-5d41da7439cc
begin
	fig_contour3 = Figure(size=(800,400))
	ax_contour_pullback3 = Axis(fig_contour3[1,1], title= L"Pullback density $S^\sharp_3\eta$")
	ax_contour_true3 = Axis(fig_contour3[1,2], title=L"True density $\pi_3(\theta_x,\theta_y)$")
	pullback_logpdf3 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_logpdf3, pullback_trimap3, grid_2d)
	pullback_logpdf3 = reshape(pullback_logpdf3, length(grid_1d),:)
	offset3 = 0
	heatmap!(ax_contour_pullback3, grid_1d[1+offset3:end-offset3], grid_1d[1+offset3:end-offset3], exp.(pullback_logpdf2)[1+offset3:end-offset3,1+offset3:end-offset3])
	heatmap!(ax_contour_true3, grid_1d, grid_1d, reshape(likelihood_evals[4], length(grid_1d),:))
	saveFigure("pullback3", fig_contour3)
	fig_contour3
end

# ╔═╡ 204f2020-abe5-41df-80bd-9a1bc64804c3
pullback_samps3 = Inverse(trimap3_comp, zeros(0, 5000), rand(rng, dim, 5000))

# ╔═╡ b30e96af-c8ba-4330-b115-25cd8a053845
begin
	fig_pullback3_samps,_,_ = scatter(pullback_samps3, color=(:black, 0.2), markersize=15, axis=(;aspect=1., title=L"Samples from $\overline{S}_3^\sharp\eta$", titlesize=18, limits=(0.,1.,0.,1.)), figure=(;size=(500,500)))
	saveFigure("pullback3_samps", fig_pullback3_samps)
	fig_pullback3_samps
end

# ╔═╡ 0e0c1542-cb8c-44eb-904b-8dd5c70f6ef3
begin
	num_evals = length.([eval_dict0, eval_dict1, eval_dict2, eval_dict3])
	num_evals_cumulative = cumsum(num_evals)
	num_evals_qmc = cumsum([N_qmc0, N_qmc1, N_qmc2, N_qmc3])
	fig_viz_evals = Figure()
	cols = Makie.wong_colors()
	ax_viz_evals = Axis(fig_viz_evals[1,1], title=L"$ $Visualizing evaluation count", titlesize=18, xlabel=L"$ $Iteration", ylabel=L"$ $Total evals", limits=(0.,3.,0.,600))
	lines!(0:3, num_evals_cumulative, linewidth=3, label=L"$ $Total Cumulative evals", color=cols[1])
	band!(0:3, zeros(4), num_evals_cumulative, color=cols[1])
	lines!(0:3, num_evals_qmc, linewidth=3, label=L"$ $QMC Cumulative evals", color=cols[2])
	band!(0:3, zeros(4), num_evals_qmc, color=cols[2])
	axislegend(position=:lt)
	saveFigure("viz_eval_count", fig_viz_evals)
	fig_viz_evals
end

# ╔═╡ 93496fdb-329f-4aed-910d-9e25e192a308
begin
	num_evals_total = sum(num_evals)
	md"### We use a total of $(num_evals_total) function evaluations"
end

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╠═b0fd5474-620f-47c5-905b-21f1aaeec745
# ╠═1f51d7be-c753-4e82-b16f-192640a3e42b
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╠═4a692257-2328-43d2-9604-cf888e1deabd
# ╟─a8ba4228-0f81-4edb-86a9-cc84b77057f3
# ╠═8d7a32a9-3643-45b6-9d12-f293881991fd
# ╠═ad1dea55-09bd-4e98-8204-c2362f69b931
# ╠═d20767f7-4c34-4310-97ce-ea7e05bf7afc
# ╠═eb76f011-8473-4a2a-a7c3-ab0e5a9eb8a2
# ╟─791b5f64-a7a2-4ed4-a1fc-886ad6102116
# ╠═e66ee6fc-28e1-4212-a847-81a381092158
# ╠═57e4c0ca-d3f5-4e59-8bda-5e7812ade4de
# ╟─bace6d97-bc37-4182-bbec-d87eda57360a
# ╠═212f86e1-3bb0-41a1-af55-db2da6ffef3c
# ╠═e4111b4d-ad2f-477b-9607-b5470a1f1a2a
# ╠═a82d0f89-f4de-4fe8-aec5-ec238e55e811
# ╠═437612bb-2175-4734-95d9-b1c43af98075
# ╟─b0eb5bc6-1995-4299-a3c5-fc77e1724eb6
# ╠═5fef6d35-8166-4efa-9f17-9ff6445f8784
# ╠═15184ec6-5fe9-42e2-b9b9-5fe4139108cc
# ╠═c59c71b3-eaab-441c-adeb-b15b76d0ed02
# ╠═85208d54-555a-46ef-833c-240c47c182a9
# ╠═31b3f909-9f13-4a3d-8895-b605419f8562
# ╠═d9152505-63ab-4099-9564-695767497e5e
# ╟─7dec0f14-0506-475f-9f37-9b88da45d2ab
# ╠═93c6a882-0f6f-4aaa-a8d3-b66c8d924bc0
# ╠═cdfe3be8-d57a-4a61-a214-2ca4e760d80a
# ╠═ed31b76c-4603-4ae5-9df6-477c14ee037a
# ╠═e3ed6d0c-ff1f-44c4-9405-d61d4f17d78c
# ╠═b0725333-cf97-4217-a21f-03f122816585
# ╠═c2a4f1d1-0158-4b58-86cf-f426d98dc526
# ╠═67107c4c-3961-4748-8763-4e70c0b88c56
# ╠═00e35325-615b-4cae-863a-df586ab2d969
# ╟─55d38112-27ae-49c6-9728-d19b9e856411
# ╠═91510436-b538-4609-a7e3-ab1c3ad3e254
# ╠═6f2a4681-ce18-4f4e-9176-82d70a2e1f1f
# ╟─813cd038-e8b4-4006-a54f-5d41da7439cc
# ╠═204f2020-abe5-41df-80bd-9a1bc64804c3
# ╠═b30e96af-c8ba-4330-b115-25cd8a053845
# ╠═0e0c1542-cb8c-44eb-904b-8dd5c70f6ef3
# ╠═93496fdb-329f-4aed-910d-9e25e192a308
