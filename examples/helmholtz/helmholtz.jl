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
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates, LinearAlgebra, PlutoUI, JLD2, QuasiMonteCarlo, ProgressLogging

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

# ╔═╡ ae0fac9c-ec70-4cdd-bede-d66f59aa01f6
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
		n_pts = length(r)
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

# ╔═╡ 21595e2c-fa8a-42a0-aefc-d015bbde71c0
begin
	struct PushforwardDistribution_1{T,R} <: ContinuousMultivariateDistribution
		trimap::T
		reference::R
		function PushforwardDistribution_1(trimap::_T, reference::_R) where {_T,_R}
			inDim = inputDim(trimap)
			@assert outputDim(trimap) == length(reference) "Map output must be same dimension as reference"
			new{_T,_R}(trimap, reference)
		end
	end
	PushforwardDistribution = PushforwardDistribution_1
	Base.length(d::PushforwardDistribution) = inputDim(d.trimap)
	Distributions.sampler(d::PushforwardDistribution) = d
	Base.eltype(d::PushforwardDistribution) = Float64
	function Distributions._rand!(rng::AbstractRNG, d::PushforwardDistribution, x::AbstractMatrix{<:Real})
		n_pts = size(x,2)
		@assert inputDim(d.trimap) == outputDim(d.trimap) "Only square maps supported for pullback sampling right now"
		Distributions._rand!(rng, d.reference, x)
		prefix = Matrix{Float64}(undef, 0, n_pts)
		x .= Evaluate(d.trimap, x)
	end
	function Distributions._logpdf!(r::AbstractArray{<:Real}, d::PushforwardDistribution, x::AbstractMatrix{<:Real})
		n_pts = length(r)
		@assert length(r) == size(x,2) "out and pts must be the same dimension"
		prefix = Matrix{Float64}(undef, 0, n_pts)
		targ_to_ref = Inverse(d.trimap, prefix, x)
		out = LogDeterminant(d.trimap, targ_to_ref)
		if outputDim(d.trimap) == 1 && !isa(d.reference, PushforwardDistribution)
			targ_to_ref = vec(targ_to_ref)
		end
		logpdf!(r, d.reference, targ_to_ref)
		r .-= out
	end
end; md"### Creating a pushforward distribution"

# ╔═╡ 5ea11840-054c-40ef-a575-82f93de7acd0
begin
	struct MrHyDELikelihood_3 <: ContinuousMultivariateDistribution
		obs::ObservationInterface
		obs_var::Float64
		dim::Int
	end
	MrHyDELikelihood = MrHyDELikelihood_3
	Base.length(d::MrHyDELikelihood) = d.dim
	function Distributions._logpdf!(r::AbstractArray{<:Real}, d::MrHyDELikelihood, x::AbstractMatrix{<:Real})
		@progress for j in axes(x,2)
			obs_j = observe(d.obs, x[:,j])
			r[j] = -obs_j/(2d.obs_var)
		end
		nothing
	end
end; md"### Creating a MrHyDE Gaussian likelihood"

# ╔═╡ 6a4bd4cb-508f-429b-b436-067462511bfe
begin
	function read_file_to_matrix(filename::String)
	    # Open the file for reading
	    open(filename, "r") do io
	        # Initialize an empty array to hold the data
	        data = Float64[]
	        
	        # Number of columns, will be determined from the first data row
	        ncols = 0
	        
	        # Read the rest of the file line by line
	        for line in eachline(io)
	            # Split the line
	            row_str = split(line)
	            
	            # Convert string array to Float64 array and append to data
	            row_float = parse.(Float64, row_str)
	            
	            # Determine the number of columns from the first row
	            if ncols == 0
	                ncols = length(row_float)
	            end
	            
	            append!(data, row_float)
	        end
	        
	        # Reshape the data into a matrix
	        nrows = length(data) ÷ ncols
	        matrix = reshape(data, ncols, nrows)'
	        
	        return matrix
	    end
	end
	function find_most_recent_files(prefixes, strings, suffix="mt")
	    # Initialize a dictionary to map each prefix to a tuple of (DateTime, full_string)
	    # Starting with the earliest possible DateTime for comparison
	    most_recent = fill((DateTime(1,1,1),""), length(prefixes))
		datetime_format = "yyyy-mm-ddTHH:MM:SS.sss"
	
	    for string in strings, (j,prefix) in enumerate(prefixes)
			# Skip any strings that don't start with prefix
			startswith(string, prefix) || continue
			
			# Extract the date-time part of the string, knowing it ends 3 characters from the end
			datetime_str = string[length(prefix)+2:end-(length(suffix)+1)]  # Adjusted to skip prefix and underscore
			
			length(datetime_str) != length(datetime_format) && continue
			
			# Parse the extracted string into a DateTime object
			datetime_obj = DateTime(datetime_str, datetime_format)
	
			# Check if this file is more recent than the current most recent for this prefix
			datetime_obj > most_recent[j][1] && (most_recent[j] = (datetime_obj, string))
	    end
	
	    # Extract the full strings from the tuples in the dictionary values
	    map(x->x[2], most_recent)
	end
	function Serialize(mset::MultiIndexSet, fname::String)
		mset_mat = reduce(vcat, vec(mset[j])' for j in 1:size(mset))
		@save fname mset_mat
	end
	function Deserialize_MultiIndexSet(fname::String)
		@load fname mset_mat
		MultiIndexSet(mset_mat)
	end
	function Serialize(map_opts::MParT.__MapOptions, fname::String)
		opts_str = String(string(map_opts))
		@save fname opts_str
	end
	function ParseOpt(key,s)
		ls = lowercase(s)
		key == "isCompact" && return ls == "1"
		for T in (Int, Bool, Float64)
			try; return parse(T, ls); catch; end;
		end
		s == "inf" && return Inf
		s == "-inf" && return -Inf
		String(s)
	end
	function Deserialize_MapOptions(fname::String)
		@load fname opts_str
		function createOpt(x)
			r = split(x, " = ")
			Symbol(r[1])=>ParseOpt(r[1],r[2])
		end
		each_opt = map(createOpt, split(strip(opts_str), "\n"))
		MapOptions(;each_opt...)
	end
end; md"### File IO"

# ╔═╡ 7caf7674-a1c9-4c23-ae22-c162100c28c0
begin
	function CreateTensorQuadrature(pts_1d::AbstractVector, wts_1d::AbstractVector, d)
		N = length(pts_1d)
		@assert N == length(wts_1d)
		log_wts_1d = log.(wts_1d)
		pts = Matrix{Float64}(undef, d, N^d)
		wts = Vector{Float64}(undef, N^d)
		for (pt_idx,idx) in enumerate(CartesianIndices(ntuple(_->1:N, d)))
			log_wt_pt = 0.
			@simd for dim in 1:d
				pts[dim,pt_idx] = pts_1d[idx[dim]]
				log_wt_pt += log_wts_1d[idx[dim]]
			end
			wts[pt_idx] = exp(log_wt_pt)
		end
		pts, wts
	end
	function CreateTensorQuadrature(N_1d::Int, d::Int, quad_fcn_m1_p1 = gausslegendre)
		pts_1d, wts_1d = quad_fcn_m1_p1(N_1d)
		@. pts_1d = (pts_1d + 1)/2
		wts_1d ./= 2
		CreateTensorQuadrature(pts_1d, wts_1d, d)
	end
end; md"### Create tensorized quadrature rules"

# ╔═╡ 5036d10c-cf6f-4ffd-b7fe-636e3f1bbdb2
begin
	## Map objectives
	function unif_objective(coeffs, params)
		# Objective for map with uniform reference
	    trimap, samps, wts, L2_reg = params
	    SetCoeffs(trimap, coeffs)
	    logdet_eval = LogDeterminant(trimap, samps)
	    obj_eval = -logdet_eval'wts
	    obj_eval += 0.5(coeffs'*L2_reg*coeffs)
	end
	
	function unif_objective_grad!(grad, coeffs, params)
		# Gradient w.r.t. map parameters of objective for map with uniform reference
	    trimap, samps, wts, L2_reg = params
	    wts = length(params) > 2 ? params[3] : nothing
	    SetCoeffs(trimap, coeffs)
	    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
		grad .= -logdet_grad_eval*wts
		grad .+= L2_reg*coeffs
	    nothing
	end
	function unif_multilevel_objective_KL(coeffs, params)
		# Objective for map with pullback reference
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
		# Gradient w.r.t. map parameters of objective for map with pullback reference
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

	"""
		GetTrainingPoints(sample_method, N_total, dim[; rng])
	Get a set of `N_total` points in dimension `dim` + weights using `sample_method`, from (:quad, :qmc, :grid, :mc)
	"""
	function GetTrainingPoints(sample_method::Symbol, N_total, dim, args...; rng=Random.GLOBAL_RNG)
		if sample_method == :quad
			N_1d = floor(Int, N_total ^ (1/dim))
			@assert N_total - N_1d^dim < 1 "N_total is not a power of d"
			return CreateTensorQuadrature(N_1d, dim, args...)
		elseif sample_method == :qmc
			base = QuasiMonteCarlo.nextprime(dim)
			pad = ceil(Int, log(base, N_total))
			N_sample = base^pad
			pts_all = QuasiMonteCarlo.sample(N_sample, dim, SobolSample(OwenScramble(;base, pad, rng)))
			pts = pts_all[:,1:N_total]
			wts = fill(1/N_total, N_total)
			return pts, wts
		elseif sample_method == :grid
			@error "Not Implemented Yet"
			grid_train = range(0,1,length=floor(Int,sqrt(N_total))+2)[2:end-1]
			train_pts = [[p1,p2] for p1 in grid_train, p2 in grid_train]
			train_wts = fill(1/N_total, size(train_pts)...)
			return grid_train, train_pts, train_wts
		elseif sample_method == :mc
			@error "Not Implemented Yet"
			train_pts, train_wts = rand(rng, 2, N_total), fill(1/N_total, N_total)
			train_pts_1d = train_pts[1,:]
			train_pts = eachcol(train_pts)
			return train_pts_1d, train_pts, train_wts
		else
			@error "Unrecognized argument $sample_method"
		end
	end

	"""
		CreatePenalty(penalty, mset)
	Takes `penalty`: `sum(midx) -> Float64` and applies it to `mset`
	"""
	function CreatePenalty(penalty, mset)
		penalty_vec = zeros(size(mset))
		for j in 1:size(mset)
			midx = mset[j]
			order = sum(midx)
			penalty_vec[j] = penalty(order)
		end
		penalty_vec
	end
	"Helper Functor for iteration-based optimization"
	mutable struct CallbackProgressFunctor_1
		it::Int
	end
	CallbackProgressFunctor=CallbackProgressFunctor_1
	function (cf::CallbackProgressFunctor)(args...)
		cf.it += 1
		@info "Iteration $(cf.it)"
		false
	end
end; md"### Map Training helpers"

# ╔═╡ 1f51d7be-c753-4e82-b16f-192640a3e42b
begin
	img_prefix="/root/figs/helmholtz/"
	fig_states = Figure(size=(500,500))
	ureal = read_file_to_matrix("true_soln.dat")
	sensor_loc = read_file_to_matrix("true_soln_grid.dat")
	ax_real = Axis(fig_states[1,end], title=L"Solution $u$", aspect=1., titlesize=18)
	hreal = heatmap!(ax_real, sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1])
	scatter!(ax_real, [0.3], [0.3], markersize=18, color=:red)
	Colorbar(fig_states[1,end+1], hreal)
	save(img_prefix*"true_soln_$(now()).pdf", fig_states)
	fig_states
end

# ╔═╡ 80a21c45-8c80-4588-bd3a-e305a41e3efe
begin
	pde_params = ["t0", "t1"]
	rng = Xoshiro(2840282)
	obs_interface = ObservationInterface("/root/examples/helmholtz/input.yaml", pde_params)
	dim = length(pde_params)
	use_serialized=true
end

# ╔═╡ 4a692257-2328-43d2-9604-cf888e1deabd
begin
	grid_1d = grid_2d = obs_grid = nothing
	observation_grid_fname = img_prefix*"observation_grid.jld2"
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
		heatmap!(grid_1d,grid_1d,reshape(likelihood_evals[idx]/maximum(likelihood_evals[idx]), length(grid_1d),:), colorrange=(0.,1.))
		scatter!([0.3],[0.3], markersize=18,color=:red)
	end
	Colorbar(fig_likelihoods[:,end+1], colorrange=(0.,1.))
	Label(fig_likelihoods[0,:], L"$ $Tempered likelihoods", fontsize=18)
	save(img_prefix*"tempered_likelihoods_$(now()).pdf", fig_likelihoods)
	fig_likelihoods
end

# ╔═╡ f181913a-51df-4a79-a95f-677089dd955a
begin
	N_samps = 13^2
	Random.seed!(rng, 29482048)
	reference_dist = product_distribution(fill(Uniform(),2))
	
	sample_method = :quad

	# Setup training points and weights
	train_pts1_first, train_wts1_prior = GetTrainingPoints(sample_method, N_samps, dim)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts1_prior)
	
	train_pts1 = train_wts1  = nothing
	if use_serialized # Only train on wts that contribute more than x% of total mass
		@load img_prefix*"serial/1/training.jld2" train_pts1_first train_wts1_prior neg_log_likelihood1
	else
		# Observe each of the mesh sizes
		neg_log_likelihood1 = Vector{Float64}(undef, size(train_pts1_first,2))
		@progress for j in axes(train_pts1_first,2)
			neg_log_likelihood1[j] = observe(obs_interface, train_pts1_first[:,j])
		end
		@save img_prefix*"serial/1/training.jld2" train_pts1_first train_wts1_prior neg_log_likelihood1
	end
	train_log_wts1_first = -neg_log_likelihood1/(2*obs_vars[1]) + log.(train_wts1_prior)
	train_wts1_first = exp.(train_log_wts1_first .- log(sum(exp,train_log_wts1_first)))
	
	wt_thresh = 1e-4
	keep_wts1 = train_wts1_first .> wt_thresh
	train_wts1 = train_wts1_first[keep_wts1]
	train_pts1 = train_pts1_first[:,keep_wts1]
	
	relerr = m->sqrt(sum(abs2, m - ref_mean)/sum(abs2, ref_mean))
	train_pts1_mat = train_pts1
	level1_prior_mean = train_pts1_mat*train_wts1
end

# ╔═╡ 48b3eccd-d151-4071-86cd-8c7bb4bf6103
begin
	fig_quadrule1 = Figure()
	ax_quadrule1 = Axis(fig_quadrule1[1,1], aspect=1., title=L"$ $First quadrature rule", titlesize=18, limits=(0.,1.,0.,1.))
	markersize_quadrule1 = 20sqrt.(train_wts1/maximum(train_wts1))
	scatter!(train_pts1, markersize=markersize_quadrule1, color=train_wts1)
	save(img_prefix*"quadrule1_$(now()).pdf", fig_quadrule1)
	fig_quadrule1
end

# ╔═╡ c4b01ac0-eefb-458e-826b-88104c1e13c1
function TrainTransport(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=5, quadPts=16, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing, nugget=0.)
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(d, maxOrder) for d in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm, nugget)
	if isa(serialize_prefix, String)
		for (j, mset_j) in enumerate(msets)
			Serialize(mset_j, serialize_prefix*"mset_$(j)_$(now()).mt")
		end
		Serialize(map_opts, serialize_prefix*"map_opts_$(now()).mt")
	end
	comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
	trimap = TriangularMap(comps)
	L2_reg = Diagonal(reduce(vcat, CreatePenalty(L2_penalty, mset) for mset in msets))
	optim_params = (trimap, train_pts, train_wts, L2_reg)
	fcn = OptimizationFunction(unif_objective, grad=unif_objective_grad!)
	prob = OptimizationProblem(fcn, zeros(numCoeffs(trimap)), optim_params)
	callback = CallbackProgressFunctor(0)
	res = solve(prob, solver; maxiters, callback)
	SetCoeffs(trimap, res.u)
	if isa(serialize_prefix, String)
		MParT.Serialize(trimap[], serialize_prefix*"trimap_$(now()).mt")
	end
	trimap, res
end

# ╔═╡ 78f8aed1-a565-4202-aedb-960ff98f35ad
function TrainTransport_ML(maxOrder, train_pts, train_wts, prev_map; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=5, quadPts=16, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing, nugget=0.)
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(j, maxOrder) for j in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm, nugget)
	if isa(serialize_prefix, String)
		for (j, mset_j) in enumerate(msets)
			Serialize(mset_j, serialize_prefix*"mset_$(j)_$(now()).mt")
		end
		Serialize(map_opts, serialize_prefix*"map_opts_$(now()).mt")
	end
	comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
	trimap = TriangularMap(comps)
	diag_penalty = Diagonal(reduce(vcat, map(mset->CreatePenalty(L2_penalty, mset), msets)))
	optim_params = (trimap, train_pts, train_wts, diag_penalty, prev_map)
	fcn = OptimizationFunction(unif_multilevel_objective_KL, grad=unif_multilevel_objective_KL_grad!)
	u0 = numCoeffs(prev_map) == numCoeffs(trimap) ? CoeffMap(prev_map) : zeros(numCoeffs(trimap))
	prob = OptimizationProblem(fcn, u0, optim_params)
	callback = CallbackProgressFunctor(0)
	res = solve(prob, solver; maxiters, callback)
	SetCoeffs(trimap, res.u)
	if isa(serialize_prefix, String)
		MParT.Serialize(trimap[], serialize_prefix*"trimap_$(now()).mt")
	end
	trimap, res
end

# ╔═╡ 2c1eef99-496b-4917-99df-a9cdae61dd3d
function deserialize_map(dim, serialize_prefix; serialized_files = nothing, prefix = "")
	if isnothing(serialized_files)
		mset_prefixes = ntuple(j->prefix*"mset_$j", dim)
		prefixes = (mset_prefixes..., prefix*"map_opts", prefix*"trimap")
		all_files = readdir(serialize_prefix)
		serialized_files = find_most_recent_files(prefixes, all_files)
	end
	mset_files = serialized_files[1:end-2]
	map_opts_file = serialized_files[end-1]
	trimap_file = serialized_files[end]
	msets = map(fname->Fix(Deserialize_MultiIndexSet(serialize_prefix*fname),true), mset_files)
	map_opts = Deserialize_MapOptions(serialize_prefix*map_opts_file)
	inDim, outDim, coeffs = DeserializeMap(serialize_prefix*trimap_file)
	trimap = TriangularMap(map(mset->CreateComponent(mset, map_opts), msets))
	SetCoeffs(trimap, coeffs)
	trimap
end

# ╔═╡ 9e3a18ab-2102-429c-b32e-5360a055d140
begin
	trimap1 = res1 = nothing
	serialize_prefix = img_prefix*"serial/1/"
	if use_serialized
		trimap1 = deserialize_map(dim, serialize_prefix)
	else
		maxOrder1 = 15
		trimap1, res1 = TrainTransport(maxOrder1, train_pts1, train_wts1, maxiters=1000, L2_penalty=order->1e-3*(order-1), serialize_prefix=img_prefix*"serial/1/", quadPts=16, solver=Optimisers.NAdam(0.01), nugget=1e-2)
	end
end

# ╔═╡ d431f0ce-ddf0-4059-8015-f6406d4bd957
begin
	fig_contour1 = Figure(size=(1200,400))
	ax_contour_pullback1 = Axis(fig_contour1[1,1], title= L"Pullback density $S^\sharp_1\eta$")
	ax_contour_true1 = Axis(fig_contour1[1,2], title=L"True density $\pi_1(\theta_x,\theta_y)$")
	ax_ratio1 = Axis(fig_contour1[1,3], title=L"Ratio $\pi_1/S^\sharp_1\eta$")
	pullback_trimap1 = PullbackDistribution(trimap1, reference_dist)
	pullback_pdf1 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_pdf1, pullback_trimap1, grid_2d)
	pullback_pdf1 = reshape(pullback_pdf1, length(grid_1d),:)
	pullback_pdf1[1,1] = 0
	# pullback_pdf1[end,end] = 0
	# pullback_pdf1[1,end] = 0
	# pullback_pdf1[end,1] = 0
	heatmap!(ax_contour_pullback1, grid_1d, grid_1d, pullback_pdf1)
	heatmap!(ax_contour_true1, grid_1d, grid_1d, reshape(likelihood_evals[1], length(grid_1d),:))
	heatmap!(ax_ratio1, grid_1d, grid_1d, reshape(likelihood_evals[1], length(grid_1d),:) ./ pullback_pdf1)
	save(img_prefix*"pullback1_$(now()).pdf", fig_contour1)
	fig_contour1
end

# ╔═╡ 112404ac-cc3d-44c7-a9fe-775fab993543
# ╠═╡ disabled = true
#=╠═╡
begin
	fig_contour1_push = Figure()
	pushforward_pdf1_fname = img_prefix*"serial/1/pushforward.jld2"
	ax_contour1_push = Axis(fig_contour1_push[1,1], title=L"Pushforward density $S_\sharp \pi_1$", aspect=1.)
	pushforward_pdf1 = nothing
	if use_serialized
		@load pushforward_pdf1_fname pushforward_pdf1
	else
		mrhyde_dist1 = MrHyDELikelihood(obs_interface, obs_vars[1], dim)
		pushforward_dist1 = PushforwardDistribution(trimap1, mrhyde_dist1)
		pushforward_pdf1 = zeros(size(grid_2d,2))
		Distributions.pdf!(pushforward_pdf1, pushforward_dist1, grid_2d)
		@save pushforward_pdf1_fname pushforward_pdf1
	end
	pushforward_pdf1 = reshape(pushforward_pdf1, length(grid_1d), :)
	hm_pushforward1 = heatmap!(grid_1d, grid_1d, pushforward_pdf1)
	Colorbar(fig_contour1_push[1,2], hm_pushforward1)
	fig_contour1_push
end
  ╠═╡ =#

# ╔═╡ d173c21d-ffd2-4f3f-8c3c-60de95e424d9
begin
	N_samps2 = 13^2
	Random.seed!(rng,28402)
	# Setup training points and weights
	train_pts2_prior, train_wts2_prior = GetTrainingPoints(:quad, N_samps2, dim; rng)
	N_samps2 = length(train_wts2_prior)
	train_pts2_first = Inverse(trimap1, zeros(0,N_samps2), train_pts2_prior)
	
	obs_samps2 = nothing
	obs_samps2_fname = img_prefix*"serial/2/obs_samps.jld2"
	if use_serialized
		@load obs_samps2_fname obs_samps2
	else
		obs_samps2 = Vector{Float64}(undef, N_samps2)
		@progress for j in axes(train_pts2_first,2)
			obs_samps2[j] = observe(obs_interface, train_pts2_first[:,j])
		end
		@save obs_samps2_fname obs_samps2
	end
	pullback_train_pts2 = Vector{Float64}(undef, N_samps2)
	Distributions.logpdf!(pullback_train_pts2, pullback_trimap1, train_pts2_first)
	train_log_wts2_first = -obs_samps2/obs_vars[2] - pullback_train_pts2 .+ log.(train_wts2_prior)
	train_wts2_first = exp.(train_log_wts2_first .- log(sum(exp, train_log_wts2_first)))
	keep_wts2 = train_wts2_first .> wt_thresh
	train_wts2 = train_wts2_first[keep_wts2]
	train_pts2 = train_pts2_first[:,keep_wts2]
end

# ╔═╡ 43a1612c-94ab-4ed3-9f98-2195ae387316
begin
	fig_quadrule2 = Figure()
	ax_quadrule2 = Axis(fig_quadrule2[1,1], aspect=1., title=L"$ $Second quadrature rule", titlesize=18, limits=(0.,1.,0.,1.))
	markersize_quadrule2 = 20sqrt.(train_wts2/maximum(train_wts2))
	scatter!(train_pts2, markersize=markersize_quadrule2, color=train_wts2)
	save(img_prefix*"quadrule2_$(now()).pdf", fig_quadrule2)
	fig_quadrule2
end

# ╔═╡ c081db9b-755a-4695-a128-28cb7689bd74
begin
	maxOrder2 = 10
	trimap2 = res2 = nothing
	serialize_prefix2 = img_prefix*"serial/2/"
	if use_serialized
		trimap2 = deserialize_map(dim, serialize_prefix2)
	else
		trimap2, res2 = TrainTransport_ML(maxOrder2, train_pts2, train_wts2, trimap1, maxiters=500, L2_penalty=order->1e-2*(order-1), serialize_prefix=serialize_prefix2, solver=Optimisers.NAdam(0.01), quadPts=16, nugget=1e-3)
	end
	trimap2_comp = ComposedMap([trimap2, trimap1])
end

# ╔═╡ 599edaa7-a913-45b1-b811-4ee51e4989cb
begin
	fig_contour2 = Figure(size=(1200,400))
	ax_contour_pullback2 = Axis(fig_contour2[1,1], title= L"Pullback density $S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true2 = Axis(fig_contour2[1,2], title=L"True density $\pi_1(\theta_x,\theta_y)$")
	ax_contour_ratio2 = Axis(fig_contour2[1,3], title=L"\pi_1(\theta_x,\theta_y)/S^\sharp_2S^\sharp_1\eta")
	pullback_trimap2 = PullbackDistribution(trimap2_comp, reference_dist)
	pullback_pdf2 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_pdf2, pullback_trimap2, grid_2d)
	pullback_pdf2 = reshape(pullback_pdf2, length(grid_1d),:)
	pullback_pdf2[1,:] .= 0.
	pullback_pdf2[end,:] .= 0.
	pullback_pdf2[:,end] .= 0.
	pullback_pdf2[:,1] .= 0.
	heatmap!(ax_contour_pullback2, grid_1d, grid_1d, pullback_pdf2)
	heatmap!(ax_contour_true2, grid_1d, grid_1d, reshape(likelihood_evals[2], length(grid_1d),:))
	heatmap!(ax_contour_ratio2, grid_1d, grid_1d, log.(reshape(likelihood_evals[2], length(grid_1d),:) ./ pullback_pdf2))
	save(img_prefix*"pullback2_$(now()).pdf", fig_contour2)
	fig_contour2
end

# ╔═╡ f5c4189d-38b8-4d4a-866e-083ff81b40c6
begin
	N_samps3 = 13^2
	Random.seed!(rng,28402)
	# Setup training points and weights
	train_pts3_prior, train_wts3_prior = GetTrainingPoints(:quad, N_samps3, dim; rng)
	N_samps3 = length(train_wts3_prior)
	train_pts3_first = Inverse(trimap2_comp, zeros(0,N_samps3), train_pts3_prior)
	
	obs_samps3 = nothing
	obs_samps3_fname = img_prefix*"serial/3/obs_samps.jld2"
	if use_serialized
		@load obs_samps3_fname obs_samps3
	else
		obs_samps3 = Vector{Float64}(undef, N_samps3)
		@progress for j in axes(train_pts3_first,2)
			obs_samps3[j] = observe(obs_interface, train_pts3_first[:,j])
		end
		@save obs_samps3_fname obs_samps3
	end
	pullback_train_pts3 = Vector{Float64}(undef, N_samps3)
	Distributions.logpdf!(pullback_train_pts3, pullback_trimap2, train_pts3_first)
	train_log_wts3_first = -obs_samps3/obs_vars[3] - pullback_train_pts3 .+ log.(train_wts3_prior)
	train_wts3_first = exp.(train_log_wts3_first .- log(sum(exp, train_log_wts3_first)))
	keep_wts3 = train_wts3_first .> 1e-5
	train_wts3 = train_wts3_first[keep_wts3]
	train_pts3 = train_pts3_first[:,keep_wts3]
end

# ╔═╡ f860bd67-2ee3-4168-8bc2-7f3512e277cb
begin
	fig_quadrule3 = Figure()
	ax_quadrule3 = Axis(fig_quadrule3[1,1], aspect=1., title=L"$ $Third quadrature rule", titlesize=18, limits=(0.,1.,0.,1.))
	markersize_quadrule3 = 20sqrt.(train_wts3/maximum(train_wts3))
	scatter!(train_pts3, markersize=markersize_quadrule3, color=train_wts3)
	save(img_prefix*"quadrule3_$(now()).pdf", fig_quadrule3)
	fig_quadrule3
end

# ╔═╡ fdb29cf6-5c2e-4967-938c-9a330c48d68d
begin
	maxOrder3 = 10
	trimap3 = res3 = nothing
	serialize_prefix3 = img_prefix*"serial/3/"
	if use_serialized
		trimap3 = deserialize_map(dim, serialize_prefix3)
	else
		trimap3, res3 = TrainTransport_ML(maxOrder3, train_pts3, train_wts3, trimap2_comp, maxiters=500, L2_penalty=order->1e-2*(order-1), serialize_prefix=serialize_prefix3, solver=Optimisers.NAdam(0.01), quadPts=16)
	end
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1])
end

# ╔═╡ 8a010bbf-deed-4a50-be77-14483e6e9e8c
Evaluate(trimap2_comp, [0.5;0.5;;])[:], Evaluate(trimap1, Evaluate(trimap2, [0.5;0.5;;]))[:]

# ╔═╡ 899caaf0-c082-4020-8b08-7f919d3f6482
begin
	fig_contour3 = Figure(size=(1200,400))
	ax_contour_pullback3 = Axis(fig_contour3[1,1], title= L"Pullback density $S^\sharp_3S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true3 = Axis(fig_contour3[1,2], title=L"True density $\pi_3(\theta_x,\theta_y)$")
	ax_ratio3 = Axis(fig_contour3[1,3], title=L"Ratio $\pi_1(\theta_x,\theta_y)/S^\sharp_3S^\sharp_2S^\sharp_1\eta$")
	pullback_trimap3 = PullbackDistribution(trimap3_comp, reference_dist)
	pullback_pdf3 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_pdf3, pullback_trimap3, grid_2d)
	pullback_pdf3 = reshape(pullback_pdf3, length(grid_1d),:)[2:end-1,2:end-1]
	# pullback_pdf3[:,end] .= 1.	
	# pullback_pdf3[1,1] = 1.
	# pullback_pdf3[end,:] .= 0.
	# pullback_pdf3[:,end] .= 0.
	# pullback_pdf3[:,1] .= 0.
	grid_1d_3 = grid_1d[2:end-1]
	LL3 = reshape(likelihood_evals[3], length(grid_1d),:)[2:end-1,2:end-1]
	heatmap!(ax_contour_pullback3, grid_1d_3, grid_1d_3, pullback_pdf3)
	heatmap!(ax_contour_true3, grid_1d_3, grid_1d_3, LL3)
	heatmap!(ax_ratio3, grid_1d_3, grid_1d_3, log.(LL3./pullback_pdf3))
	save(img_prefix*"pullback3_$(now()).pdf", fig_contour3)
	fig_contour3
end

# ╔═╡ 2fb6c2be-3b53-4e98-afb4-c3f9317dde7e
begin
	eval_pullback3 = nothing
	eval_pullback3_fname = img_prefix*"serial/3/pullback_samps.jld2"
	if use_serialized
		@load eval_pullback3_fname eval_pullback3
	else
		eval_pullback3 = Inverse(trimap3_comp, zeros(0,3000), rand(rng, 2, 3000))
		@save eval_pullback3_fname eval_pullback3
	end
	fig_pullback3,_,_ = scatter(eval_pullback3, color=(:blue,0.25), markersize=18, axis=(;limits=(0.,1.,0.,1.), aspect=1., title=L"$ $Pullback samples"))
	save(img_prefix*"pullback_samps3_$(now()).pdf", fig_pullback3)
	fig_pullback3
end

# ╔═╡ 129fb4ff-a3c7-400c-bafb-3efe05ba41f6
begin
	N_samps4 = 13^2
	Random.seed!(rng,28402)
	# Setup training points and weights
	train_pts4_prior, train_wts4_prior = GetTrainingPoints(:quad, N_samps4, dim; rng)
	N_samps4 = length(train_wts4_prior)
	train_pts4_first = Inverse(trimap3_comp, zeros(0,N_samps4), train_pts4_prior)
	
	obs_samps4 = nothing
	obs_samps4_fname = img_prefix*"serial/4/obs_samps.jld2"
	if use_serialized
		@load obs_samps4_fname obs_samps4
	else
		obs_samps4 = Vector{Float64}(undef, N_samps4)
		@progress for j in axes(train_pts4_first,2)
			obs_samps4[j] = observe(obs_interface, train_pts4_first[:,j])
		end
		@save obs_samps4_fname obs_samps4
	end
	pullback_train_pts4 = Vector{Float64}(undef, N_samps4)
	Distributions.logpdf!(pullback_train_pts4, pullback_trimap3, train_pts4_first)
	train_log_wts4_first = -obs_samps4/obs_vars[4] - pullback_train_pts4 .+ log.(train_wts4_prior)
	train_wts4_first = exp.(train_log_wts4_first .- log(sum(exp, train_log_wts4_first)))
	keep_wts4 = train_wts4_first .> 1e-5
	train_wts4 = train_wts4_first[keep_wts4]
	train_pts4 = train_pts4_first[:,keep_wts4]
end

# ╔═╡ 690222fb-b324-4f56-8e85-899cd9831fa2
begin
	fig_quadrule4 = Figure()
	ax_quadrule4 = Axis(fig_quadrule4[1,1], aspect=1., title=L"$ $Fourth quadrature rule", titlesize=18, limits=(0.,1.,0.,1.))
	markersize_quadrule4 = 20sqrt.(train_wts4/maximum(train_wts4))
	scatter!(train_pts4, markersize=markersize_quadrule4, color=train_wts4)
	save(img_prefix*"quadrule4_$(now()).pdf", fig_quadrule4)
	fig_quadrule4
end

# ╔═╡ 4ff0deb8-8896-46ee-b2da-5c164ec23c5e
begin
	maxOrder4 = 6
	trimap4 = res4 = nothing
	serialize_prefix4 = img_prefix*"serial/4/"
	if use_serialized
		trimap4 = deserialize_map(dim, serialize_prefix3)
	else
		trimap4, res4 = TrainTransport_ML(maxOrder4, train_pts4, train_wts4, trimap3_comp, maxiters=100, L2_penalty=order->1e-2*(order-1), serialize_prefix=serialize_prefix4, solver=Optimisers.NAdam(0.1), quadPts=16)
	end
	trimap4_comp = ComposedMap([trimap4, trimap3, trimap2, trimap1])
end

# ╔═╡ c8dd008b-399c-4b8c-bc56-895d7e675b12
begin
	fig_contour4 = Figure(size=(1200,400))
	ax_contour_pullback4 = Axis(fig_contour4[1,1], title= L"Pullback density $S^\sharp_4S^\sharp_3S^\sharp_2S^\sharp_1\eta$")
	ax_contour_true4 = Axis(fig_contour4[1,2], title=L"True density $\pi_4(\theta_x,\theta_y)$")
	ax_ratio4 = Axis(fig_contour4[1,3], title=L"Ratio $\pi_4(\theta_x,\theta_y)/S^\sharp_4S^\sharp_3S^\sharp_2S^\sharp_1\eta$")
	pullback_trimap4 = PullbackDistribution(trimap4_comp, reference_dist)
	pullback_pdf4 = zeros(size(grid_2d,2))
	Distributions.pdf!(pullback_pdf4, pullback_trimap4, grid_2d)
	pullback_pdf4 = reshape(pullback_pdf4, length(grid_1d),:)[2:end-1,2:end-1]
	# pullback_pdf4[:,end] .= 1.	
	# pullback_pdf4[1,1] = 1.
	# pullback_pdf4[end,:] .= 0.
	# pullback_pdf4[:,end] .= 0.
	# pullback_pdf4[:,1] .= 0.
	# grid_1d_4 = grid_1d[2:end-1]
	LL4 = reshape(likelihood_evals[4], length(grid_1d),:)[2:end-1,2:end-1]
	heatmap!(ax_contour_pullback4, grid_1d_3, grid_1d_3, pullback_pdf4)
	heatmap!(ax_contour_true4, grid_1d_3, grid_1d_3, LL4)
	heatmap!(ax_ratio4, grid_1d_3, grid_1d_3, log.(LL4./pullback_pdf4))
	save(img_prefix*"pullback4_$(now()).pdf", fig_contour4)
	fig_contour4
end

# ╔═╡ fcbd65d3-047d-4716-a511-df4de22302e6
begin
	eval_pullback4 = nothing
	eval_pullback4_fname = img_prefix*"serial/4/pullback_samps.jld2"
	if use_serialized
		@load eval_pullback4_fname eval_pullback4
	else
		eval_pullback4 = Inverse(trimap4_comp, zeros(0,3000), rand(rng, 2, 3000))
		@save eval_pullback4_fname eval_pullback4
	end
	fig_pullback4,_,_ = scatter(eval_pullback4, color=(:blue,0.25), markersize=18, axis=(;limits=(0.,1.,0.,1.), aspect=1., title=L"$ $Pullback samples, level 4"))
	save(img_prefix*"pullback_samps4_$(now()).pdf", fig_pullback3)
	fig_pullback4
end

# ╔═╡ 2765454f-8b90-4f94-941a-b118e5852a9d
mean(eval_pullback4,dims=2)

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╟─6a4bd4cb-508f-429b-b436-067462511bfe
# ╟─7caf7674-a1c9-4c23-ae22-c162100c28c0
# ╟─ae0fac9c-ec70-4cdd-bede-d66f59aa01f6
# ╟─21595e2c-fa8a-42a0-aefc-d015bbde71c0
# ╟─5ea11840-054c-40ef-a575-82f93de7acd0
# ╟─5036d10c-cf6f-4ffd-b7fe-636e3f1bbdb2
# ╠═1f51d7be-c753-4e82-b16f-192640a3e42b
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╠═4a692257-2328-43d2-9604-cf888e1deabd
# ╠═a8ba4228-0f81-4edb-86a9-cc84b77057f3
# ╠═f181913a-51df-4a79-a95f-677089dd955a
# ╟─48b3eccd-d151-4071-86cd-8c7bb4bf6103
# ╠═c4b01ac0-eefb-458e-826b-88104c1e13c1
# ╠═78f8aed1-a565-4202-aedb-960ff98f35ad
# ╠═2c1eef99-496b-4917-99df-a9cdae61dd3d
# ╠═9e3a18ab-2102-429c-b32e-5360a055d140
# ╠═d431f0ce-ddf0-4059-8015-f6406d4bd957
# ╠═112404ac-cc3d-44c7-a9fe-775fab993543
# ╠═d173c21d-ffd2-4f3f-8c3c-60de95e424d9
# ╟─43a1612c-94ab-4ed3-9f98-2195ae387316
# ╠═c081db9b-755a-4695-a128-28cb7689bd74
# ╠═599edaa7-a913-45b1-b811-4ee51e4989cb
# ╠═f5c4189d-38b8-4d4a-866e-083ff81b40c6
# ╟─f860bd67-2ee3-4168-8bc2-7f3512e277cb
# ╠═fdb29cf6-5c2e-4967-938c-9a330c48d68d
# ╠═8a010bbf-deed-4a50-be77-14483e6e9e8c
# ╠═899caaf0-c082-4020-8b08-7f919d3f6482
# ╠═2fb6c2be-3b53-4e98-afb4-c3f9317dde7e
# ╠═129fb4ff-a3c7-400c-bafb-3efe05ba41f6
# ╠═690222fb-b324-4f56-8e85-899cd9831fa2
# ╠═4ff0deb8-8896-46ee-b2da-5c164ec23c5e
# ╠═c8dd008b-399c-4b8c-bc56-895d7e675b12
# ╠═fcbd65d3-047d-4716-a511-df4de22302e6
# ╠═2765454f-8b90-4f94-941a-b118e5852a9d
