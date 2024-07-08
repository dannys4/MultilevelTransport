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
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates, LinearAlgebra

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

# ╔═╡ b4edf110-9772-4287-88ba-bb629500a5bc
begin
	struct PullbackDistribution_1{T,R} <: ContinuousMultivariateDistribution
		trimap::T
		reference::R
		function PullbackDistribution_1(trimap::_T, reference::_R) where {_T,_R}
			inDim = inputDim(trimap)
			@assert outputDim(trimap) == length(reference) "Map output must be same dimension as reference"
			new{_T,_R}(trimap, reference)
		end
	end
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
end; md"### Creating a pullback distribution"

# ╔═╡ f9f99715-eb62-4303-ac4c-8c76b2b70461
begin
	rng = Xoshiro(8230482)
	softmax(v) = exp.(v)/sum(exp.(v))
	img_prefix = "/root/figs/diffusion_multi/"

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
end; md"### Initialize MrHyDE models"

# ╔═╡ 83c58e85-e1a6-43ac-9d32-d0eeb389f27e
begin
	fine_grid = 0.:0.05:1.
	fine_grid_obs = Vector{Matrix{Float64}}(undef, length(obs_interfaces))
	fine_grid_mesh = [fine_grid[[idx[1],idx[2]]] for idx in CartesianIndices((1:length(fine_grid),1:length(fine_grid)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = [map( Base.Fix1(observe, interface), fine_grid_mesh) for interface in obs_interfaces]
end;

# ╔═╡ b57b8391-cc86-42d5-9997-a615cfe667d8
observe(obs_interface_hi, [0.25, 0.35])

# ╔═╡ 76cae162-ab31-422e-a5d8-fa250f5b86c7
begin
	N_pts_mean_ref = 15^2
	pts_quad_mean, wts_quad_mean = CreateQuadratureSquare(N_pts_mean_ref)
	ref_observe_evals = reduce(hcat, observe(obs_interface_hi, pts_quad_mean[:,j]) for j in axes(pts_quad_mean,2))
	log_wts_quad_post = map(j-> -ref_observe_evals[j]/(2*obs_noise_var) + log(wts_quad_mean[j]), eachindex(wts_quad_mean))
	wts_quad_post = exp.(log_wts_quad_post .- log(sum(exp.(log_wts_quad_post))))
	ref_mean = pts_quad_mean*wts_quad_post
end; md"Mean of hi-fidelity likelihood is ($(ref_mean[1]), $(ref_mean[2]))"

# ╔═╡ 73edbc2e-c75a-4b4e-aacc-6e73d5982387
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

# ╔═╡ fc443363-c799-4e1b-9820-14daa68b7274
map(x->minimum(x)/maximum(x), fine_grid_dens)

# ╔═╡ ff64a5f5-ab5d-4067-a183-c37d3de18f55
begin
	function unif_objective(coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    SetCoeffs(trimap, coeffs)
	    logdet_eval = LogDeterminant(trimap, samps)
	    obj_eval = -logdet_eval'wts
	    obj_eval += 0.5(coeffs'*L2_reg*coeffs)
	end
	
	function unif_objective_grad!(grad, coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    wts = length(params) > 2 ? params[3] : nothing
	    SetCoeffs(trimap, coeffs)
	    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
		grad .= -logdet_grad_eval*wts
		grad .+= L2_reg*coeffs
	    nothing
	end
end

# ╔═╡ 3fce6a57-ee63-4c40-a1a6-46e334bbc1b9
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

# ╔═╡ 1bdeff2e-e4d1-4a4a-86ea-e3e49f48889f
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

# ╔═╡ 83c0fedc-d49c-4fb7-89be-85546c6c221b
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
begin
	fig_quad1 = scatter(train_pts1_mat, color=train_wts1[:], markersize=30train_wts1[:]/maximum(train_wts1), axis=(;title="Likelihood evaluations", aspect=1., limits=(0.,1.,0.,1.)))
	save(img_prefix*"quadrature1_$(now()).pdf", fig_quad1)
	fig_quad1
end

# ╔═╡ c38a3fc0-ee71-4df4-977b-e7013f24568f
train_wts1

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
begin
	maxOrder = 6
	trimap1, res1 = TrainTransport(maxOrder, train_pts1_mat, train_wts1[:], maxiters=1000, L2_penalty=order->1e-2*(order>1))
end

# ╔═╡ 79d7fb8b-16ed-415c-8810-f0faa4722eca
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

# ╔═╡ c424575b-c810-4fe4-bc37-e6f302e4162a
begin
	pullback1_mean_pts = Inverse(trimap1, zeros(0,N_pts_mean_ref), pts_quad_mean)
	level1_mean = pullback1_mean_pts*wts_quad_mean
	@info "Level 1" relerr(level1_mean)
end

# ╔═╡ 54b74776-2d38-4676-9124-7554247e9c3d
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

# ╔═╡ f2dd2408-499d-402b-b52b-ba9bc42551fe
scatter(train_pts2_first_mat, color=train_wts2_first, markersize=50sqrt.(train_wts2_first/maximum(train_wts2_first)), axis=(;limits=(0.,1.,0.,1.)))

# ╔═╡ 3c41e6be-6e30-4260-bf3f-d3ae01d19f32
relerr(train_pts2_first_mat*train_wts2_first)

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
trimap2, res2 = TrainTransport_ML(3, train_pts2_first_mat, train_wts2_first, trimap1, L2_penalty=order->1e2*(exp(order-1)-1))

# ╔═╡ cf7194d6-9d37-4670-b391-96fbc49f2c9b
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

# ╔═╡ c7329e90-32f5-4ffb-a850-a1fa65c54c0a
begin
	pullback2_mean_pts = Inverse(trimap2, zeros(0,N_pts_mean_ref), pullback1_mean_pts)
	level2_mean = pullback2_mean_pts*wts_quad_mean
	@info "Level 2" relerr(level2_mean)
end

# ╔═╡ 1bd00d22-73c7-4e89-b870-cd12af6a9de1
trimap2_comp = ComposedMap([trimap1, trimap2])

# ╔═╡ b5c3a2ba-134c-4698-a6b8-ad0f836c4138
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

# ╔═╡ ae6ec5e7-5699-4cb7-8205-c1800e3a98b6
trimap3, res3 = TrainTransport_ML(2, train_pts3_first_mat, train_wts3_first, trimap2_comp, L2_penalty=order->5e3*(order-1))

# ╔═╡ 2c7979fe-1da3-4af7-968a-4de6ab5e942e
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

# ╔═╡ 279bec4f-f208-4917-a3a0-93acb484a9ab
begin
	pullback3_mean_pts = Inverse(trimap3, zeros(0,N_pts_mean_ref), pullback2_mean_pts)
	level3_mean = pullback3_mean_pts*wts_quad_mean
	@info "Level 3" relerr(level3_mean)
end

# ╔═╡ bab9c3f4-9cb7-4b82-b467-4ce46ce7c172
res3.objective

# ╔═╡ Cell order:
# ╠═22fb1cb2-332b-11ef-017d-e75635663ecc
# ╟─36e48dcb-4e03-4653-b339-5329f5d60cec
# ╠═c0c4dd23-9938-48e8-9a93-4151576b9e53
# ╠═f9f99715-eb62-4303-ac4c-8c76b2b70461
# ╠═b4edf110-9772-4287-88ba-bb629500a5bc
# ╠═99613610-fe5f-4da9-a8c4-5023ab3d7f41
# ╠═96bf75e7-c382-4300-9cb3-1dd755f58df6
# ╠═83c58e85-e1a6-43ac-9d32-d0eeb389f27e
# ╠═b57b8391-cc86-42d5-9997-a615cfe667d8
# ╠═76cae162-ab31-422e-a5d8-fa250f5b86c7
# ╠═73edbc2e-c75a-4b4e-aacc-6e73d5982387
# ╠═fc443363-c799-4e1b-9820-14daa68b7274
# ╠═ff64a5f5-ab5d-4067-a183-c37d3de18f55
# ╠═3fce6a57-ee63-4c40-a1a6-46e334bbc1b9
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
# ╟─2c7979fe-1da3-4af7-968a-4de6ab5e942e
# ╟─279bec4f-f208-4917-a3a0-93acb484a9ab
# ╠═bab9c3f4-9cb7-4b82-b467-4ce46ce7c172
