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

# ╔═╡ 62817e4d-d1dc-4fda-8309-5bf73e69b39f
begin
	temper_beta=0.2
	tol0 = 1e-8
	function integral_fcn0(x)
		likelihood = exp(-temper_beta*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
		likelihood
	end
	mset0 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg0 = AdaptiveSparseGrid(mset0, (leja01_nested,leja01_nested), tol=tol0, neg_tol=-tol0/2)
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
	wts0_adapt = [eval_dict0[final_pts0[:,j]]*final_wts0[j] for j in axes(final_pts0,2)]
	wts0_adapt /= sum(wts0_adapt)
	pts0_adapt, wts0_adapt = Utils.quadratureESSThresh(final_pts0, wts0_adapt)
	@info "We keep $(length(wts0_adapt)) quadrature points"
end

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
	total_order_0 = 6
	trimap0_adapt,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_adapt, wts0_adapt, maxiters=100, L2_penalty=order->1e-3*(order-1)^2)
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

# ╔═╡ bf3ca160-5de3-4de7-aa83-73ecf68a4d60
begin
	tol1 = 1e-6
	density_floor1 = max(1e-3*minimum(values(eval_dict0)), 1e-8)
	@info "" density_floor1
	function integral_fcn1(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap0_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[1], pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		if exp(log_likelihood) < density_floor1
			return 0.
		end
		Distributions.logpdf!(log_pullback, pullback_trimap0_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset1 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg1 = AdaptiveSparseGrid(mset1, (leja01_nested,leja01_nested), tol=tol1, neg_tol=-tol1/2)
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
	wts1_adapt = [eval_dict1[final_pts1_ref[:,j]]*final_wts1_ref[j] for j in eachindex(final_wts1_ref)]
	wts1_adapt /= sum(wts1_adapt)
	pts1_adapt = Inverse(trimap0_adapt, zeros(0,size(final_pts1_ref,2)), final_pts1_ref)
	pts1_adapt, wts1_adapt = Utils.quadratureESSThresh(pts1_adapt, wts1_adapt)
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
	total_order_1 = 3
	trimap1_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_adapt, wts1_adapt, trimap0_adapt, maxiters=100, L2_penalty=order->1e-2*(order-1)^2)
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
	contourf!(ax_adapt12, fine_grid, fine_grid, exp.(log_true1))
	contourf!(ax_adapt_logratio, fine_grid, fine_grid, log_true1-pullback_logpdf1_adapt)
	saveFigure("adapted_pullback1", fig_adapt1)
	fig_adapt1
end

# ╔═╡ 04d34442-ceab-47d0-9db5-729268d6514f
begin
	tol2 = 1e-6
	density_floor2 = max(density_floor1, 1e-3*minimum(values(eval_dict1)))
	function integral_fcn2(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap1_comp_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[2], pullback_x[:])/(2obs_noise_var)
		if exp(log_likelihood) < density_floor2
			return 0.
		end
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap1_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset2 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg2 = AdaptiveSparseGrid(mset2, (leja01_nested,leja01_nested), tol=tol2, neg_tol=-tol2/2)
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
	wts2_adapt = [eval_dict2[final_pts2_ref[:,j]]*final_wts2_ref[j] for j in eachindex(final_wts2_ref)]
	wts2_adapt /= sum(wts2_adapt)
	pts2_adapt = Inverse(trimap1_comp_adapt, zeros(0,length(wts2_adapt)), final_pts2_ref)
	# pts2_adapt, wts2_adapt = Utils.quadratureESSThresh(pts2_adapt, wts2_adapt)
	@info "We keep $(length(wts2_adapt)) quadrature points"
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
	total_order_2 = 3
	trimap2_adapt,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_adapt, wts2_adapt, trimap1_comp_adapt, maxiters=100, L2_penalty=order->1e-3*(order-1)^2)
end;

# ╔═╡ 4e525af4-dd6d-4425-94ca-9c675bee9620
begin
	trimap2_comp_adapt = ComposedMap([trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap2_adapt = Utils.PullbackDistribution(trimap2_comp_adapt, ref_distribution)
end; md"Create $\overline{S}_2 = \overline{S}_1\circ S_2$"

# ╔═╡ 54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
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
	contourf!(ax_adapt22, fine_grid, fine_grid, exp.(log_true2))
	contourf!(ax_adapt_ratio, fine_grid, fine_grid, log_true2 - pullback_logpdf2_adapt)
	saveFigure("adapted_pullback2", fig_adapt2)
	fig_adapt2
end

# ╔═╡ eb27cdb1-a832-4d19-9c88-5567763f0f4f
begin
	tol3 = 1e-6
	density_floor3 = max(density_floor2, 1e-3minimum(values(eval_dict2)))
	function integral_fcn3(x)
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(trimap2_comp_adapt, prefix, x_mat)
		log_likelihood = -observe(obs_interfaces[3], pullback_x[:])/(2obs_noise_var)
		exp(log_likelihood) < density_floor3 && return 0.
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, pullback_trimap2_adapt, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
	mset3 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg3 = AdaptiveSparseGrid(mset3, (leja01_nested,leja01_nested), tol=tol3, neg_tol=-tol3/2)
	result3, eval_dict3, final_pts3_ref, final_wts3_ref = adaptiveIntegrate!(asg3, integral_fcn3, verbose=true)
	@info "" length(eval_dict3)
end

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
	wts3_adapt = [eval_dict3[final_pts3_ref[:,j]]*final_wts3_ref[j] for j in eachindex(final_wts3_ref)]
	wts3_adapt /= sum(wts3_adapt)
	pts3_adapt = Inverse(trimap2_comp_adapt, zeros(0,length(wts3_adapt)), final_pts3_ref)
	# pts3_adapt, wts3_adapt = Utils.quadratureESSThresh(pts3_adapt, wts3_adapt)
	@info "We keep $(length(wts3_adapt)) quadrature points"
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
trimap3_adapt, res3_adapt = Utils.TrainTransport_UniformPullbackRef(5, pts3_adapt, wts3_adapt, trimap2_comp_adapt, maxiters=100, L2_penalty=order->1e-1*(order-1)^2)

# ╔═╡ 5e236f5b-54ab-4e42-837b-61464579a52d
begin
	trimap3_comp_adapt = ComposedMap([trimap3_adapt, trimap2_adapt, trimap1_adapt, trimap0_adapt])
	pullback_trimap3_adapt = Utils.PullbackDistribution(trimap3_comp_adapt, ref_distribution)
end; md"Create $\overline{S}_3 = \overline{S}_2\circ S_3$"

# ╔═╡ abf62fed-9bcc-4d72-8cbc-0fba90009a95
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
	contourf!(ax_adapt32, fine_grid, fine_grid, exp.(log_true3))
	contourf!(ax_adapt3_ratio, fine_grid, fine_grid, log_true3 - pullback_logpdf3_adapt)
	saveFigure("adapted_pullback3", fig_adapt3)
	fig_adapt3
end

# ╔═╡ 582e5fca-9a4d-4d28-8d3f-69ed45570de2
approx_sample = Inverse(trimap3_adapt, zeros(0,5000), rand(rng, 2, 5000)); approx_mean = mean(approx_sample, dims=2)

# ╔═╡ 22290f32-f679-4dce-ae73-0cf79e2c3f5a
sqrt(sum(abs2, pts3_adapt*wts3_adapt .- ref_mean)/sum(abs2, ref_mean))

# ╔═╡ 14c18e8c-859e-4247-bdcb-9db24b38b031
scatter(approx_sample, axis=(;aspect=1.), color=(:red,0.15))

# ╔═╡ 3e976b48-491c-4554-96e2-35cf13197c5b
md"""## Results
We now see very good posterior estimation, and we have only used $(length(eval_dict0)) + $(length(eval_dict1)) + $(length(eval_dict2)) + $(length(eval_dict3)) = $(length(eval_dict0)+length(eval_dict1)+length(eval_dict2)+length(eval_dict3)) PDE evaluations
"""

# ╔═╡ 1bdeff2e-e4d1-4a4a-86ea-e3e49f48889f
# ╠═╡ disabled = true
#=╠═╡
begin
	N_samps = 8^2
	Random.seed!(rng, 29482048)
	reference_dist = product_distribution([Uniform(),Uniform()])
	
	sample_method = :quad

	# Setup training points and weights
	train_pts1_first, train_wts1_prior,_ = GetTrainingPoints(sample_method, N_samps)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts1_prior)

	# Observe each of the mesh sizes
	neg_log_likelihood1 = [observe(obs_interfaces[1], pt) for pt in train_pts1_first]
end
  ╠═╡ =#

# ╔═╡ 83c0fedc-d49c-4fb7-89be-85546c6c221b
#=╠═╡
begin # Only train on wts that contribute more than x% of total mass
	train_log_wts1_first = -neg_log_likelihood1/(2*obs_noise_var) + log.(train_wts1_prior)
	train_wts1_first = exp.(train_log_wts1_first .- log(sum(exp,train_log_wts1_first)))
	
	wt_thresh = 1e-4
	keep_wts1 = train_wts1_first .> wt_thresh
	train_wts1 = train_wts1_first[keep_wts1]
	train_pts1 = train_pts1_first[keep_wts1]
	
	relerr = m->sqrt(sum(abs2, m - ref_mean)/sum(abs2, ref_mean))
	train_pts1_mat = reduce(hcat, train_pts1)
	level1_prior_mean = train_pts1_mat*train_wts1
	@info "Training mean err: " relerr(level1_prior_mean)
end
  ╠═╡ =#

# ╔═╡ eb317fb3-0a97-4f3e-b28b-f6a4bb6ff02d
function CreatePenalty(penalty, mset)
	penalty_vec = zeros(size(mset))
	for j in 1:size(mset)
		midx = mset[j]
		order = sum(midx)
		penalty_vec[j] = penalty(order)
	end
	penalty_vec
end

# ╔═╡ 1c3ca69c-f294-40d2-bfda-92f9c2ed1d8e
#=╠═╡
begin
	fig_quad1 = scatter(train_pts1_mat, color=train_wts1[:], markersize=30train_wts1[:]/maximum(train_wts1), axis=(;title="Likelihood evaluations", aspect=1., limits=(0.,1.,0.,1.)))
	save(img_prefix*"quadrature1_$(now()).pdf", fig_quad1)
	fig_quad1
end
  ╠═╡ =#

# ╔═╡ c38a3fc0-ee71-4df4-977b-e7013f24568f
#=╠═╡
train_wts1
  ╠═╡ =#

# ╔═╡ 4ee0dc61-f204-43fe-8b27-0861f75e6ccb
function TrainTransport(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=4, quadPts=8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.))
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(d, maxOrder) for d in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm)
	comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
	trimap = TriangularMap(comps)
	L2_reg = Diagonal(reduce(vcat, CreatePenalty(L2_penalty, mset) for mset in msets))
	optim_params = (trimap, train_pts, train_wts, L2_reg)
	fcn = OptimizationFunction(unif_objective, grad=unif_objective_grad!)
	prob = OptimizationProblem(fcn, zeros(numCoeffs(trimap)), optim_params)
	res = solve(prob, solver; maxiters)
	SetCoeffs(trimap, res.u)
	trimap, res
end

# ╔═╡ 2eb21402-fb9a-452f-974a-07770d70ff2a
#=╠═╡
begin
	maxOrder = 6
	trimap1, res1 = TrainTransport(maxOrder, train_pts1_mat, train_wts1[:], maxiters=1000, L2_penalty=order->1e-2*(order>1))
end
  ╠═╡ =#

# ╔═╡ 79d7fb8b-16ed-415c-8810-f0faa4722eca
#=╠═╡
begin
	fig_contour1 = Figure(size=(800,400))
	ax_contour_pullback1 = Axis(fig_contour1[1,1], title= L"Pullback density $S^\sharp_1\eta$")
	ax_contour_true1 = Axis(fig_contour1[1,2], title=L"True density $\pi_1(\theta_x,\theta_y)$")
	pullback_trimap1 = PullbackDistribution(trimap1, product_distribution([Uniform(), Uniform()]))
	pullback_pdf1 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf1, pullback_trimap1, fine_grid_mesh_mat)
	pullback_pdf1 = reshape(pullback_pdf1, length(fine_grid),:)
	contourf!(ax_contour_pullback1, fine_grid, fine_grid, pullback_pdf1)
	contourf!(ax_contour_true1, fine_grid, fine_grid, fine_grid_dens[1])
	save(img_prefix*"pullback1_$(now()).pdf", fig_contour1)
	fig_contour1
end
  ╠═╡ =#

# ╔═╡ c424575b-c810-4fe4-bc37-e6f302e4162a
#=╠═╡
begin
	pullback1_mean_pts = Inverse(trimap1, zeros(0,N_pts_mean_ref), pts_quad_mean)
	level1_mean = pullback1_mean_pts*wts_quad_mean
	@info "Level 1" relerr(level1_mean)
end
  ╠═╡ =#

# ╔═╡ 54b74776-2d38-4676-9124-7554247e9c3d
#=╠═╡
begin
	N_samps2 = 5^2
	
	# Setup training points and weights
	train_pts2_prior, train_wts2_prior,_ = GetTrainingPoints(sample_method, N_samps2)
	N_samps2 = length(train_wts2_prior)
	train_pts2_first_mat = Inverse(trimap1, zeros(0,N_samps2), reduce(hcat, train_pts2_prior))
	
	# Observe each of the mesh sizes
	neg_log_likelihood2 = [observe(obs_interfaces[2], train_pts2_first_mat[:,j]) - observe(obs_interfaces[1], train_pts2_first_mat[:,j]) for j in 1:N_samps2]
	
	train_log_wts2_first = -neg_log_likelihood2/(2*obs_noise_var) + log.(train_wts2_prior[:])
	train_wts2_first = exp.(train_log_wts2_first .- log(sum(exp,train_log_wts2_first)))
end
  ╠═╡ =#

# ╔═╡ f2dd2408-499d-402b-b52b-ba9bc42551fe
#=╠═╡
scatter(train_pts2_first_mat, color=train_wts2_first, markersize=50sqrt.(train_wts2_first/maximum(train_wts2_first)), axis=(;limits=(0.,1.,0.,1.)))
  ╠═╡ =#

# ╔═╡ 3c41e6be-6e30-4260-bf3f-d3ae01d19f32
#=╠═╡
relerr(train_pts2_first_mat*train_wts2_first)
  ╠═╡ =#

# ╔═╡ 4d98c3f0-25e9-4137-a463-8583abc867df
begin
	function unif_multilevel_objective_KL(coeffs, params)
		trimap, samps, samp_wts, L2_reg, prev_trimap = params
		SetCoeffs(trimap, coeffs)
		eval_trimap = Evaluate(trimap, samps)
		logdet_trimap = LogDeterminant(trimap, samps)
		logdet_prev_trimap = LogDeterminant(prev_trimap, eval_trimap)
		logdet_trimap .+= logdet_prev_trimap
		integrand = logdet_trimap # alias
		obj = -(integrand' * samp_wts)
	    obj += 0.5(coeffs' * L2_reg * coeffs)
		obj
	end

	function unif_multilevel_objective_KL_grad!(grad, coeffs, params)
		trimap, samps, samp_wts, L2_reg, prev_trimap = params
		SetCoeffs(trimap, coeffs)
		eval_trimap = Evaluate(trimap, samps)
		logdet_input_grad_prev_trimap = MParT.LogDeterminantInputGrad(prev_trimap, eval_trimap)
		logdet_coeff_grad_prev_trimap = CoeffGrad(trimap, samps, logdet_input_grad_prev_trimap)
		grad_obj_tmp = logdet_coeff_grad_prev_trimap # alias
		grad_obj_tmp .+= LogDeterminantCoeffGrad(trimap, samps)
		grad .= grad_obj_tmp*samp_wts
		grad .*= -1
		grad .+= L2_reg*coeffs
		nothing
	end
end

# ╔═╡ 26481574-8dfb-450e-8276-c15e76914a00
function TrainTransport_ML(maxOrder, train_pts, train_wts, prev_map; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=4, quadPts=8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.))
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(j, maxOrder) for j in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm)
	comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
	trimap = TriangularMap(comps)
	diag_penalty = Diagonal(reduce(vcat, map(mset->CreatePenalty(L2_penalty, mset), msets)))
	optim_params = (trimap, train_pts, train_wts, diag_penalty, prev_map)
	fcn = OptimizationFunction(unif_multilevel_objective_KL, grad=unif_multilevel_objective_KL_grad!)
	u0 = numCoeffs(prev_map) == numCoeffs(trimap) ? CoeffMap(prev_map) : zeros(numCoeffs(trimap))
	prob = OptimizationProblem(fcn, u0, optim_params)
	res = solve(prob, solver; maxiters)
	SetCoeffs(trimap, res.u)
	trimap, res
end

# ╔═╡ 33a49f48-5bc5-45e3-a133-1a541cfea5a7
#=╠═╡
trimap2, res2 = TrainTransport_ML(3, train_pts2_first_mat, train_wts2_first, trimap1, L2_penalty=order->1e2*(exp(order-1)-1))
  ╠═╡ =#

# ╔═╡ cf7194d6-9d37-4670-b391-96fbc49f2c9b
#=╠═╡
begin
	fig_contour2 = Figure(size=(800,400))
	ax_contour_pullback2 = Axis(fig_contour2[1,1], title= L"Pullback density $S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true2 = Axis(fig_contour2[1,2], title=L"True density $\pi_2(\theta_x,\theta_y)$")
	pullback_trimap2 = PullbackDistribution(trimap2, pullback_trimap1)
	fine_grid2 = 0:0.01:1.
	fine_grid2_mesh_mat = reduce(hcat, [f1,f2] for f1 in fine_grid2, f2 in fine_grid2)
	pullback_pdf2 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf2, pullback_trimap2, fine_grid_mesh_mat)
	pullback_pdf2 = reshape(pullback_pdf2, length(fine_grid),:)
	contourf!(ax_contour_pullback2, fine_grid, fine_grid, pullback_pdf2, levels=15)
	contourf!(ax_contour_true2, fine_grid, fine_grid, exp.(-fine_grid_obs[2]/(obs_noise_var*2)), levels=15)
	save(img_prefix*"pullback2_$(now()).pdf", fig_contour2)
	fig_contour2
end
  ╠═╡ =#

# ╔═╡ c7329e90-32f5-4ffb-a850-a1fa65c54c0a
#=╠═╡
begin
	pullback2_mean_pts = Inverse(trimap2, zeros(0,N_pts_mean_ref), pullback1_mean_pts)
	level2_mean = pullback2_mean_pts*wts_quad_mean
	@info "Level 2" relerr(level2_mean)
end
  ╠═╡ =#

# ╔═╡ 1bd00d22-73c7-4e89-b870-cd12af6a9de1
#=╠═╡
trimap2_comp = ComposedMap([trimap1, trimap2])
  ╠═╡ =#

# ╔═╡ b5c3a2ba-134c-4698-a6b8-ad0f836c4138
#=╠═╡
begin
	N_samps3 = 3^2
	
	# Setup training points and weights
	train_pts3_prior, train_wts3_prior,_ = GetTrainingPoints(sample_method, N_samps3)
	N_samps3 = length(train_wts3_prior)
	train_pts3_first_mat = Inverse(trimap2_comp, zeros(0,N_samps3), reduce(hcat, train_pts3_prior))
	
	# Observe each of the mesh sizes
	neg_log_likelihood3 = [observe(obs_interfaces[3], train_pts3_first_mat[:,j]) - observe(obs_interfaces[2], train_pts3_first_mat[:,j]) for j in 1:N_samps3]
	
	train_log_wts3_first = -neg_log_likelihood3/(2*obs_noise_var) + log.(train_wts3_prior[:])
	train_wts3_first = exp.(train_log_wts3_first .- log(sum(exp,train_log_wts3_first)))
end
  ╠═╡ =#

# ╔═╡ ae6ec5e7-5699-4cb7-8205-c1800e3a98b6
#=╠═╡
trimap3, res3 = TrainTransport_ML(2, train_pts3_first_mat, train_wts3_first, trimap2_comp, L2_penalty=order->5e3*(order-1))
  ╠═╡ =#

# ╔═╡ 2c7979fe-1da3-4af7-968a-4de6ab5e942e
#=╠═╡
begin
	fig_contour3 = Figure(size=(800,400))
	ax_contour_pullback3 = Axis(fig_contour3[1,1], title= L"Pullback density $S^\sharp_3S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true3 = Axis(fig_contour3[1,2], title=L"True density $\pi_3(\theta_x,\theta_y)$")
	pullback_trimap3 = PullbackDistribution(trimap3, pullback_trimap2)
	pullback_pdf3 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf3, pullback_trimap3, fine_grid_mesh_mat)
	pullback_pdf3 = reshape(pullback_pdf3, length(fine_grid),:)
	contourf!(ax_contour_pullback3, fine_grid, fine_grid, pullback_pdf3)
	contourf!(ax_contour_true3, fine_grid, fine_grid, exp.(-fine_grid_obs[3]/(obs_noise_var*2)))
	save(img_prefix*"pullback3_$(now()).pdf", fig_contour3)
	fig_contour3
end
  ╠═╡ =#

# ╔═╡ 279bec4f-f208-4917-a3a0-93acb484a9ab
#=╠═╡
begin
	pullback3_mean_pts = Inverse(trimap3, zeros(0,N_pts_mean_ref), pullback2_mean_pts)
	level3_mean = pullback3_mean_pts*wts_quad_mean
	@info "Level 3" relerr(level3_mean)
end
  ╠═╡ =#

# ╔═╡ bab9c3f4-9cb7-4b82-b467-4ce46ce7c172
#=╠═╡
res3.objective
  ╠═╡ =#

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
# ╠═62817e4d-d1dc-4fda-8309-5bf73e69b39f
# ╟─6a9d39e0-7dd2-48f6-9390-167869ff5a1d
# ╠═9aa53683-e1fd-40c6-a936-c7f536284653
# ╟─e2b36cbb-f3c2-44fc-804d-38623fa13079
# ╠═9fbadf9b-934f-4752-acbc-6f26884fd1fe
# ╠═3b15c20e-7196-48bd-a312-e0061d25b7dc
# ╟─470a933b-999e-4b38-88bf-0003888c1363
# ╠═bf3ca160-5de3-4de7-aa83-73ecf68a4d60
# ╟─a2e9cac1-1890-4dd9-a8d8-0431c3f2967a
# ╠═a1201aac-48fe-4195-ba14-6a7b9fa453cf
# ╟─452ed946-746d-484d-b732-5738378d91ab
# ╠═62637eb1-41d3-4daa-8a6c-078301a0ee78
# ╠═cdaac40f-8f56-4e98-a4ff-17c415a51e57
# ╟─3bc30339-01a0-4752-9f37-d4626fea575d
# ╠═04d34442-ceab-47d0-9db5-729268d6514f
# ╟─cba78a96-c8eb-4382-bb12-81b4bbfdbea5
# ╠═8fc54afe-ee28-416c-9b38-1e7ebf3dfc94
# ╟─efab3887-e629-4b9b-9508-7a4162663267
# ╠═f0c59ffb-4aac-4fa4-bb0f-b15215a57cc0
# ╠═4e525af4-dd6d-4425-94ca-9c675bee9620
# ╟─54ea6bc2-a5ef-49fc-9d3a-a88954bc8078
# ╠═eb27cdb1-a832-4d19-9c88-5567763f0f4f
# ╟─636d8358-60a0-4e8b-88a9-049597c218c7
# ╠═18f03727-9552-4c8d-a82e-97bb44be38ed
# ╟─502e320c-ebfe-476f-94a7-6997e938eb45
# ╠═62496bbe-095e-4acf-8023-4a96633e7ac2
# ╠═5e236f5b-54ab-4e42-837b-61464579a52d
# ╟─abf62fed-9bcc-4d72-8cbc-0fba90009a95
# ╠═582e5fca-9a4d-4d28-8d3f-69ed45570de2
# ╠═22290f32-f679-4dce-ae73-0cf79e2c3f5a
# ╠═14c18e8c-859e-4247-bdcb-9db24b38b031
# ╟─3e976b48-491c-4554-96e2-35cf13197c5b
# ╠═1bdeff2e-e4d1-4a4a-86ea-e3e49f48889f
# ╠═83c0fedc-d49c-4fb7-89be-85546c6c221b
# ╠═eb317fb3-0a97-4f3e-b28b-f6a4bb6ff02d
# ╟─1c3ca69c-f294-40d2-bfda-92f9c2ed1d8e
# ╠═c38a3fc0-ee71-4df4-977b-e7013f24568f
# ╠═4ee0dc61-f204-43fe-8b27-0861f75e6ccb
# ╠═2eb21402-fb9a-452f-974a-07770d70ff2a
# ╠═79d7fb8b-16ed-415c-8810-f0faa4722eca
# ╠═c424575b-c810-4fe4-bc37-e6f302e4162a
# ╠═54b74776-2d38-4676-9124-7554247e9c3d
# ╠═f2dd2408-499d-402b-b52b-ba9bc42551fe
# ╠═3c41e6be-6e30-4260-bf3f-d3ae01d19f32
# ╠═4d98c3f0-25e9-4137-a463-8583abc867df
# ╠═26481574-8dfb-450e-8276-c15e76914a00
# ╠═33a49f48-5bc5-45e3-a133-1a541cfea5a7
# ╠═cf7194d6-9d37-4670-b391-96fbc49f2c9b
# ╠═c7329e90-32f5-4ffb-a850-a1fa65c54c0a
# ╠═1bd00d22-73c7-4e89-b870-cd12af6a9de1
# ╠═b5c3a2ba-134c-4698-a6b8-ad0f836c4138
# ╠═ae6ec5e7-5699-4cb7-8205-c1800e3a98b6
# ╠═2c7979fe-1da3-4af7-968a-4de6ab5e942e
# ╟─279bec4f-f208-4917-a3a0-93acb484a9ab
# ╠═bab9c3f4-9cb7-4b82-b467-4ce46ce7c172
