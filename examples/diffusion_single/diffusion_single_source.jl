### A Pluto.jl notebook ###
# v0.19.42

using Markdown
using InteractiveUtils

# ╔═╡ 9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ 114e666a-42fe-4aff-89aa-64ec6ca28b71
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates

# ╔═╡ 877695ea-c5db-4296-b4de-ab3c5af1267e
using Distributions: _rand!, sampler, _logpdf!, _logpdf; using Base: length, eltype

# ╔═╡ fc469761-5230-482f-967a-a7941e551b8b
using LinearAlgebra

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

# ╔═╡ 78267939-6f59-4595-b4c8-ce3d1e9ce6fe
struct PullbackDistribution_1{T,R} <: ContinuousMultivariateDistribution
	trimap::T
	reference::R
	function PullbackDistribution_1(trimap::_T, reference::_R) where {_T,_R}
		inDim = inputDim(trimap)
		@assert outputDim(trimap) == length(reference) "Map output must be same dimension as reference"
		new{_T,_R}(trimap, reference)
	end
end; md"### Creating a pullback distribution"

# ╔═╡ 8f6489ec-ee97-492e-a084-1e1ac451a89c
begin
	PullbackDistribution = PullbackDistribution_1
	Base.length(d::PullbackDistribution) = inputDim(d.trimap)
	Distributions.sampler(d::PullbackDistribution) = d
	Base.eltype(d::PullbackDistribution) = Float64
	function Distributions._rand!(rng::AbstractRNG, d::PullbackDistribution, x::AbstractMatrix{<:Real})
		n_pts = size(x,2)
		@assert inputDim(d.trimap) == outputDim(d.trimap) "Only square maps supported for pullback sampling right now"
		Distributions._rand!(rng, d.reference, x)
		prefix = Matrix{Float64}(undef, 0, n_pts)
		x .= Inverse(d.trimap, prefix, x)
	end
	function Distributions._logpdf!(r::AbstractArray{<:Real}, d::PullbackDistribution, x::AbstractMatrix{<:Real})
		n_pts = size(r,2)
		@assert length(r) == size(x,2) "out and pts must be the same dimension"
		targ_to_ref = Evaluate(d.trimap, x)
		out = LogDeterminant(d.trimap, x)
		if outputDim(d.trimap) == 1 && !isa(d.reference, PullbackDistribution)
			targ_to_ref = vec(targ_to_ref)
		end
		logpdf!(r, d.reference, targ_to_ref)
		r .+= out
	end
end

# ╔═╡ 69410225-83be-4434-87ad-a64b37cfc431
begin
	rng = Xoshiro(8230482)
	softmax(v) = exp.(v)/sum(exp.(v))

	" Helper function to create a two-dimensional tensor product quadrature "
	function CreateQuadratureSquare(N_pts, quad_fcn = gausslegendre, lbs=(0.,0.), ubs=(1.,1.))
		N_pts_1d = floor(Int, sqrt(N_pts))
		(N_pts_1d*N_pts_1d) != N_pts && @info "using $(N_pts_1d*N_pts_1d) points"
		pts, wts = quad_fcn(N_pts_1d)
		N_pts_1d = length(pts)
		@. pts = (pts + 1)/2
		wts ./= 2
		pts_x = repeat(pts*(ubs[1]-lbs[1]) .+ lbs[1], N_pts_1d)
		pts_y = repeat(pts*(ubs[2]-lbs[2]) .+ lbs[2], 1, N_pts_1d)'[:]
		quad_pts = vcat(pts_x', pts_y')
		wts_x = repeat(wts, N_pts_1d)
		wts_y = repeat(wts, 1, N_pts_1d)'[:]
		quad_wts = wts_x .* wts_y
		quad_pts, quad_wts
	end

	function CreateQuadratureSquare_vecs(N_pts, lbs=(0.,0.), ubs=(1.,1.), quad_fcn = gausslegendre)
		pts1d, wts_1d = gausslegendre(floor(Int, sqrt(N_pts)))
		@. pts1d = (pts1d + 1)/2
		pts1d_x = pts1d*(ubs[1]-lbs[1]) .+ lbs[1]
		pts1d_y = pts1d*(ubs[2]-lbs[2]) .+ lbs[2]
		wts_1d ./= 2
		train_pts = [[p1,p2] for p1 in pts1d_x, p2 in pts1d_y]
		train_pts1d = collect(pts1d_x')
		train_wts = [exp(log(w1)+log(w2)) for w1 in wts_1d, w2 in wts_1d]
		train_pts, train_wts, train_pts1d
	end

	" logpdf of a pullback distribution "
	function pullback_logpdf(trimap, grid, reference_dist)
		map_evals = Evaluate(trimap, grid)
		composed_logpdf = logpdf(reference_dist, map_evals)[:]
		map_logdets = LogDeterminant(trimap, grid)
		composed_logpdf + map_logdets
	end
	md"### Helper functions"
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
	observation_setup_prefix = "/git-repos/MParT/misc/diffusion_setups/input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos", "ypos"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.2^2
	dim = length(params)
end

# ╔═╡ 48cc8ea1-b70b-4558-ba13-6fe72dfc1297
md"""
### Show what the likelihoods look like on a fine grid
"""

# ╔═╡ c062f0ea-4a7c-4148-95dd-2944b1aae86c
begin
	fine_grid = 0.:0.05:1.
	fine_grid_obs = Vector{Matrix{Float64}}(undef, length(obs_interfaces))
	fine_grid_mesh = [fine_grid[[idx[1],idx[2]]] for idx in CartesianIndices((1:length(fine_grid),1:length(fine_grid)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = [map( Base.Fix1(observe, interface), fine_grid_mesh) for interface in obs_interfaces]
end;

# ╔═╡ d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
begin
	N_pts_mean_ref = 15^2
	pts_quad_mean, wts_quad_mean = CreateQuadratureSquare(N_pts_mean_ref)
	ref_observe_evals = reduce(hcat, observe(obs_interface_hi, pts_quad_mean[:,j]) for j in axes(pts_quad_mean,2))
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
	save("/git-repos/MParT/misc/diffusion_setups/likelihoods_$(now()).pdf", fig_models)
	fig_models
end

# ╔═╡ 4915dfd6-5c16-4b9c-a70f-c85c674baab2
md"""### Ratio of minimum to maximum density values

Represents roughly how close each density is to uniform
"""

# ╔═╡ 7f85d410-223b-43ea-88e1-bb71be855143
minimum.(fine_grid_dens) ./ maximum.(fine_grid_dens)

# ╔═╡ 9949b3f9-6601-421a-86ed-7395348c300c
md"""
### Loss functions for the transport map
"""

# ╔═╡ 34a3b850-b352-4255-b01a-78af5020f254
begin
	function unif_objective(coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    SetCoeffs(trimap, coeffs)
	    logdet_eval = LogDeterminant(trimap, samps)
	    obj_eval = -logdet_eval'wts
	    obj_eval += 0.5L2_reg*sum(abs2, coeffs)
	end
	
	function unif_objective_grad!(grad, coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    wts = length(params) > 2 ? params[3] : nothing
	    SetCoeffs(trimap, coeffs)
	    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
		grad .= -logdet_grad_eval*wts
		grad .+= coeffs*L2_reg
	    nothing
	end
end

# ╔═╡ a3202323-c805-40fd-bb73-0e5856a30d90
md"""
### Choose training points and calculate weights for those points
"""

# ╔═╡ 631051ae-1544-41db-b8d5-d0172ff86a05
function GetTrainingPoints(sample_method::Symbol, N_samps)
	if sample_method == :quad
		return CreateQuadratureSquare_vecs(N_samps)
	elseif sample_method == :qmc
		train_pts, train_wts = QuasiMonteCarlo.sample(N_samps, 2, SobolSample()), fill(1/N_fromsamps, N_fromsamps)
		train_pts_1d = train_pts[1,:]
		train_pts = eachcol(train_pts)
		return train_pts_1d, train_pts, train_wts
	elseif sample_method == :grid
		grid_train = range(0,1,length=floor(Int,sqrt(N_samps))+2)[2:end-1]
		train_pts = [[p1,p2] for p1 in grid_train, p2 in grid_train]
		train_wts = fill(1/N_samps, size(train_pts)...)
		return grid_train, train_pts, train_wts
	elseif sample_method == :mc
		train_pts, train_wts = rand(rng, 2, N_samps), fill(1/N_samps, N_samps)
		train_pts_1d = train_pts[1,:]
		train_pts = eachcol(train_pts)
		return train_pts_1d, train_pts, train_wts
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
	train_pts, train_wts, train_pts1_1d_first = GetTrainingPoints(sample_method, N_samps)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts)

	# Observe each of the mesh sizes
	neg_log_likelihood1 = [observe(obs_interfaces[1], pt) for pt in train_pts]
end

# ╔═╡ c989d3a9-0ec6-499f-8fb3-41d146dd73a3
scatter(reduce(hcat, train_pts), color=exp.(-neg_log_likelihood1)[:], markersize=15exp.(-neg_log_likelihood1 .-minimum(-neg_log_likelihood1))[:], axis=(;title="Likelihood evaluations"))

# ╔═╡ 16763584-6bfd-4d36-a793-50eab0e25111
begin
	train_log_wts1 = -neg_log_likelihood1/(2*obs_noise_var) + log.(train_wts)
	train_wts1_first = exp.(train_log_wts1 .- log(sum(exp,train_log_wts1)))
end

# ╔═╡ 923acc3f-3a16-43fe-9742-b3ac6e599534
begin # Only train on wts that contribute more than x% of total mass
	min_wt = 1e-3
	keep_idx = train_wts1_first .> min_wt
	train_pts1 = train_pts[keep_idx]
	train_wts1 = train_wts1_first[keep_idx]
	train_wts1 ./= sum(train_wts1)
	train_pts1_mat = reduce(hcat, train_pts1)
	sum(train_wts1 .* train_pts1)
end

# ╔═╡ 994c4048-ae6a-41b4-ac1e-363dc3a59a89
begin # Set up marginal quadrature for first dimension
	train_wts1_1d_first = sum(train_wts1_first, dims=2)[:]
	train_wts1_1d_first ./= sum(train_wts1_1d_first)
	keep_idx_1d = train_wts1_1d_first .> min_wt
	train_wts1_1d = train_wts1_1d_first[keep_idx_1d]
	train_pts1_1d = collect(train_pts1_1d_first[keep_idx_1d]')
end

# ╔═╡ 2e78c84c-035d-49c9-b5cc-fb59279d8ffb
md"### Set up transport map training"

# ╔═╡ 055fc77d-9929-4c53-b128-58afc5246147
function TrainTransportComponent(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=4, quadPts=8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_reg=0.)
	dim = size(train_pts,1)
	mset = MParT.CreateNonzeroDiagTotalOrder(dim, maxOrder)
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm)
	comp = CreateComponent(Fix(mset, true), map_opts)
	optim_params = (comp, train_pts, train_wts, L2_reg)
	fcn = OptimizationFunction(unif_objective, grad=unif_objective_grad!)
	prob = OptimizationProblem(fcn, zeros(numCoeffs(comp)), optim_params)
	res = solve(prob, solver; maxiters)
	SetCoeffs(comp, res.u)
	comp, res
end

# ╔═╡ 30e94dd2-f473-43d3-b685-731b70573a03
begin
	maxOrder = 8
	comp1_1d, res1_1d = TrainTransportComponent(maxOrder, train_pts1_1d, train_wts1_1d)
end

# ╔═╡ 94bb00bf-8941-4951-8f51-291f8fd966cd
begin
	fig_1_1d = Figure(size=(1000,500))
	ax_1_1d_quad = Axis(fig_1_1d[1,1], title="Training Quadrature rule")
	ax_1_1d_pullback = Axis(fig_1_1d[1,2], title="Pullback PDF")
	pullback1_1d_dist = PullbackDistribution(comp1_1d, Uniform())
	pullback1_1d = similar(fine_grid)
	Distributions.pdf!(pullback1_1d, pullback1_1d_dist, fine_grid_mat)
	stem!(ax_1_1d_quad, train_pts1_1d[:], train_wts1_1d)
	lines!(ax_1_1d_pullback, fine_grid, pullback1_1d, linewidth=3)
	fig_1_1d
end

# ╔═╡ 6d49f31c-ae7f-40b0-a5a7-04a8b6c2026f
comp1_2d, res1_2d = TrainTransportComponent(maxOrder, train_pts1_mat, train_wts1[:], L2_reg=1e-2)

# ╔═╡ 44ddda97-94b1-4c81-b0f6-01e770bfba88
begin
	fig_1_quad = Figure(size=(600,500))
	ax_1_quad = Axis(fig_1_quad[1,1], title=L"Training Quadrature, $\ell(1)$", limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2")
	sc = scatter!(ax_1_quad, train_pts1_mat, color=train_wts1[:], markersize=100sqrt.(train_wts1[:]/maximum(train_wts1)))
	Colorbar(fig_1_quad[1,2], sc)
	save("/git-repos/MParT/misc/diffusion_setups/quad1.pdf", fig_1_quad)
	fig_1_quad
end

# ╔═╡ e64d7e1e-b5c3-4633-8028-878b81dc1f13
md"### Create first map from components, show pullback, and show mapping of quadrature points"

# ╔═╡ bb1c171d-8c75-461b-94c8-8848a2018933
trimap1 = TriangularMap([comp1_1d, comp1_2d]);

# ╔═╡ 97915b5b-9442-436d-9b92-6242f5858ec5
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
	save("/git-repos/MParT/misc/diffusion_setups/pullback1_$(now()).pdf", fig_contour1)
	fig_contour1
end

# ╔═╡ 83de010c-738f-4b3d-945a-423a1803da77
begin
	N_samps_2 = 5^2
	train_pts2_ref, train_wts2_first, train_pts2_1d_first = GetTrainingPoints(sample_method, N_samps_2)
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps_2 = length(train_wts2_first)

	train_pts2_first = Inverse(trimap1, zeros(0, N_samps_2), reduce(hcat, train_pts2_ref))
	
	# Observe each of the mesh sizes
	neg_log_likelihood2_lo = [observe(obs_interfaces[1], pt) for pt in train_pts2_ref]
	neg_log_likelihood2_hi = [observe(obs_interfaces[2], pt) for pt in train_pts2_ref]
	neg_log_likelihood2 = neg_log_likelihood2_hi - neg_log_likelihood2_lo
end

# ╔═╡ 274a3b32-95f7-4b30-9154-e532cf38c39c
begin # Only train on wts that contribute more than x% of total mass
	train_log_wts2 = -neg_log_likelihood2/(2*obs_noise_var) + log.(train_wts2_first)
	train_pts2_mat = train_pts2_first
	train_wts2 = exp.(train_log_wts2 .- log(sum(exp,train_log_wts2)))
	train_wts2[:]
end

# ╔═╡ 5f6aa032-3ec3-4c7f-94ea-6faf43d1a4ad
begin
	fig_2_quad = Figure(size=(600,500))
	ax_2_quad = Axis(fig_2_quad[1,1], limits=(0.,1.,0.,1.), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, $\ell(2)$")
	sc_2_quad = scatter!(train_pts2_first, color=train_wts2[:], markersize=20sqrt.(train_wts2[:]/maximum(train_wts2)))
	Colorbar(fig_2_quad[1,2], sc_2_quad)
	save("/git-repos/MParT/misc/diffusion_setups/quad2_$(now()).pdf", fig_2_quad)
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

# ╔═╡ fda1fbb9-79e9-4df7-916c-65373fac1c6a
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

# ╔═╡ f96e13ca-08fb-4c8e-bb12-779eb3428fcc
# ╠═╡ disabled = true
#=╠═╡
begin
	train_pts2_1d = train_pts2_first[1:1,1:floor(Int,sqrt(N_samps_2))]
	train_wts2_1d = sum(train_wts2, dims=2)[:]
	train_wts2_1d ./= sum(train_wts2_1d)
	comp2_1d, res2_1d = TrainTransport_ML(maxOrder, train_pts2_1d, train_wts2_1d, comp1_1d)
end
  ╠═╡ =#

# ╔═╡ af0269eb-4c3a-4c97-850f-f675e255cf2d
function CreatePenalty(penalty, mset)
	penalty_vec = zeros(size(mset))
	for j in 1:size(mset)
		midx = mset[j]
		order = sum(midx)
		penalty_vec[j] = penalty(order)
	end
	penalty_vec
end

# ╔═╡ 3260bc23-9279-4dad-97c8-93bf473e68f0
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

# ╔═╡ e7e192b2-fcd5-4e40-a5b9-82cdc9bc441b
trimap2, res2 = TrainTransport_ML(3, train_pts2_mat, train_wts2[:], trimap1, L2_penalty=order->1e-1*(order-1)^2)

# ╔═╡ 1aaf4f48-7dab-4c83-aa32-f617909bba76
begin
	fig_contour2 = Figure(size=(800,400))
	ax_contour_pullback2 = Axis(fig_contour2[1,1], title= L"Pullback density $S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true2 = Axis(fig_contour2[1,2], title=L"True density $\pi_2(\theta_x,\theta_y)$")
	pullback_trimap2 = PullbackDistribution(trimap2, pullback_trimap1)
	pullback_pdf2 = zeros(size(fine_grid_mesh_mat,2))
	Distributions.pdf!(pullback_pdf2, pullback_trimap2, fine_grid_mesh_mat)
	pullback_pdf2 = reshape(pullback_pdf2, length(fine_grid),:)
	contourf!(ax_contour_pullback2, fine_grid, fine_grid, pullback_pdf2)
	contourf!(ax_contour_true2, fine_grid, fine_grid, exp.(-fine_grid_obs[2]/(obs_noise_var*2)))
	save("/git-repos/MParT/misc/diffusion_setups/pullback2_$(now()).pdf", fig_contour2)
	fig_contour2
end

# ╔═╡ f5d2b2c0-13eb-4f18-9252-c4e7b472b1f0
begin
	N_test_2 = 30^2
	pts_quad_mean_2, wts_quad_mean_2 = CreateQuadratureSquare(N_test_2)
	prefix_mean = zeros(0, N_test_2)
	coarse_pullback = Inverse(trimap1, prefix_mean, pts_quad_mean_2)
	fine_pullback = Inverse(trimap2, prefix_mean, coarse_pullback)
	coarse_mean = coarse_pullback*wts_quad_mean_2
	fine_mean = fine_pullback*wts_quad_mean_2
	relerr = (est, tru)->sqrt(sum(abs2, est-tru)/sum(abs2,tru))
	importance_mean2 = train_pts2_mat*train_wts2[:]
	coarse_err, fine_err, importance_error2 = relerr.((coarse_mean, fine_mean, importance_mean2), (ref_mean,))
	(;true_mean = ref_mean, coarse_mean, coarse_err, fine_mean, fine_err, importance_error2)
end

# ╔═╡ 2fff920e-f270-4c73-b834-db2ac7265c8e
begin
	N_samps_3 = 3^2
	train_pts3_ref, train_wts3_first, train_pts3_1d_first = GetTrainingPoints(sample_method, N_samps_3)
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps_3 = length(train_wts3_first)

	train_pts3_first = Inverse(trimap2, zeros(0, N_samps_3), Inverse(trimap1, zeros(0, N_samps_3), reduce(hcat, train_pts3_ref)))
	
	# Observe each of the mesh sizes
	neg_log_likelihood3_lo = [observe(obs_interfaces[2], pt) for pt in train_pts3_ref]
	neg_log_likelihood3_hi = [observe(obs_interfaces[3], pt) for pt in train_pts3_ref]
	neg_log_likelihood3 = neg_log_likelihood3_hi - neg_log_likelihood3_lo
end

# ╔═╡ d64ed81c-07a5-4811-8b20-4230ff778cae
trimap2_comp = ComposedMap([trimap1, trimap2])

# ╔═╡ 44da59f5-b8e5-4366-92a5-650bc0b11395
begin # Only train on wts that contribute more than x% of total mass
	train_log_wts3 = -neg_log_likelihood3/(2*obs_noise_var) + log.(train_wts3_first)
	train_pts3_mat = train_pts3_first
	train_wts3 = exp.(train_log_wts3 .- log(sum(exp,train_log_wts3)))
	train_wts3[:]
end

# ╔═╡ 425ed916-f72e-44fa-83d5-9f4516193b57
trimap3, res3 = TrainTransport_ML(1, train_pts3_mat, train_wts3[:], trimap2_comp)

# ╔═╡ c188801b-527b-4079-adfd-2fd91da86c56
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
	save("/git-repos/MParT/misc/diffusion_setups/pullback3_$(now()).pdf", fig_contour3)
	fig_contour3
end

# ╔═╡ 23152e1d-263e-4697-a3ea-1a65132d2027
begin
	finest_pullback = Inverse(trimap3, prefix_mean, fine_pullback)
	finest_mean = finest_pullback*wts_quad_mean_2
	importance_mean3 = train_pts3_mat*train_wts3[:]
	finest_err, importance_error3 = relerr.((finest_mean, importance_mean3), (ref_mean,))
	(;true_mean = ref_mean, coarse_mean, coarse_err, fine_mean, fine_err, importance_error2, finest_mean, finest_err, importance_error3)
end

# ╔═╡ 5c6ad117-82f2-457c-8519-a2fae033f1d0
coarse_err, fine_err, finest_err

# ╔═╡ Cell order:
# ╠═9eb45ed4-2fd6-11ef-270b-8bebde5f01ac
# ╟─10024cae-208d-4f82-805c-57dfa7c02394
# ╠═114e666a-42fe-4aff-89aa-64ec6ca28b71
# ╠═69410225-83be-4434-87ad-a64b37cfc431
# ╠═877695ea-c5db-4296-b4de-ab3c5af1267e
# ╠═78267939-6f59-4595-b4c8-ce3d1e9ce6fe
# ╠═8f6489ec-ee97-492e-a084-1e1ac451a89c
# ╟─06e468f2-0d57-4528-b567-3ce0e48f7d67
# ╠═605d4221-3fe1-4e6a-9ab3-5b8f2970194e
# ╟─148b7ffe-cdaa-400e-bd73-4a5f79ba2a67
# ╠═44ac39ea-213f-4283-ab88-1a8967f4d507
# ╟─48cc8ea1-b70b-4558-ba13-6fe72dfc1297
# ╠═c062f0ea-4a7c-4148-95dd-2944b1aae86c
# ╠═d3f44f09-1ca6-47c6-b649-a4bf0b1fa22b
# ╠═af0986d7-4fd2-4c7a-aeee-2cee66093916
# ╟─4915dfd6-5c16-4b9c-a70f-c85c674baab2
# ╠═7f85d410-223b-43ea-88e1-bb71be855143
# ╟─9949b3f9-6601-421a-86ed-7395348c300c
# ╠═34a3b850-b352-4255-b01a-78af5020f254
# ╟─a3202323-c805-40fd-bb73-0e5856a30d90
# ╠═631051ae-1544-41db-b8d5-d0172ff86a05
# ╠═dc140caf-99eb-488f-914e-40ad79b03883
# ╟─c989d3a9-0ec6-499f-8fb3-41d146dd73a3
# ╠═16763584-6bfd-4d36-a793-50eab0e25111
# ╠═923acc3f-3a16-43fe-9742-b3ac6e599534
# ╠═994c4048-ae6a-41b4-ac1e-363dc3a59a89
# ╟─2e78c84c-035d-49c9-b5cc-fb59279d8ffb
# ╠═055fc77d-9929-4c53-b128-58afc5246147
# ╠═30e94dd2-f473-43d3-b685-731b70573a03
# ╠═94bb00bf-8941-4951-8f51-291f8fd966cd
# ╠═6d49f31c-ae7f-40b0-a5a7-04a8b6c2026f
# ╟─44ddda97-94b1-4c81-b0f6-01e770bfba88
# ╟─e64d7e1e-b5c3-4633-8028-878b81dc1f13
# ╠═bb1c171d-8c75-461b-94c8-8848a2018933
# ╠═97915b5b-9442-436d-9b92-6242f5858ec5
# ╠═83de010c-738f-4b3d-945a-423a1803da77
# ╠═274a3b32-95f7-4b30-9154-e532cf38c39c
# ╟─5f6aa032-3ec3-4c7f-94ea-6faf43d1a4ad
# ╟─e91e4025-77ec-4b5e-887e-f3742735c732
# ╠═fda1fbb9-79e9-4df7-916c-65373fac1c6a
# ╠═3260bc23-9279-4dad-97c8-93bf473e68f0
# ╠═f96e13ca-08fb-4c8e-bb12-779eb3428fcc
# ╠═af0269eb-4c3a-4c97-850f-f675e255cf2d
# ╠═e7e192b2-fcd5-4e40-a5b9-82cdc9bc441b
# ╟─1aaf4f48-7dab-4c83-aa32-f617909bba76
# ╠═fc469761-5230-482f-967a-a7941e551b8b
# ╠═f5d2b2c0-13eb-4f18-9252-c4e7b472b1f0
# ╠═2fff920e-f270-4c73-b834-db2ac7265c8e
# ╠═d64ed81c-07a5-4811-8b20-4230ff778cae
# ╠═44da59f5-b8e5-4366-92a5-650bc0b11395
# ╠═425ed916-f72e-44fa-83d5-9f4516193b57
# ╠═c188801b-527b-4079-adfd-2fd91da86c56
# ╠═23152e1d-263e-4697-a3ea-1a65132d2027
# ╠═5c6ad117-82f2-457c-8519-a2fae033f1d0
