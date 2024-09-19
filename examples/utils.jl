module Utils
using Distributions, FastGaussQuadrature, MParT, Random, LinearAlgebra, Optimization, OptimizationOptimisers, Dates, CairoMakie, JLD2, QuasiMonteCarlo

using Distributions: _logpdf!, sampler, _rand!
using Base: length, eltype

# Create pullback distribution
struct PullbackDistribution{T,R} <: ContinuousMultivariateDistribution
	trimap::T
	reference::R
	function PullbackDistribution(trimap::_T, reference::_R) where {_T,_R}
		inDim = inputDim(trimap)
		@assert outputDim(trimap) == length(reference) "Map output must be same dimension as reference"
		new{_T,_R}(trimap, reference)
	end
end

Base.length(d::PullbackDistribution) = inputDim(d.trimap)
Distributions.sampler(d::PullbackDistribution) = d
Base.eltype(::PullbackDistribution) = Float64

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

struct PushforwardDistribution{T,R} <: ContinuousMultivariateDistribution
    trimap::T
    reference::R
    function PushforwardDistribution(trimap::_T, reference::_R) where {_T,_R}
        inDim = inputDim(trimap)
        @assert outputDim(trimap) == length(reference) "Map output must be same dimension as reference"
        new{_T,_R}(trimap, reference)
    end
end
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
begin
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
		@info "Iteration $(cf.it), loss $(args[2])"
		false
	end
end

function quadratureESSThresh(pts, wts, thresh=1e-3)
	sp_wts = sortperm(wts, rev=true, by=abs2)
	wts_sort = wts[sp_wts]
	ess=[sum(wts_sort[1:j])^2/sum(abs2, wts_sort[1:j]) for j in eachindex(wts)]
	ess_err = 1 .- (ess / ess[end])
	keep_idx = findfirst(<(thresh), ess_err)
	pts[:,sp_wts[1:keep_idx]], wts_sort[1:keep_idx]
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

function TrainTransport_UniformRef(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=5, quadPts=16, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing, nugget=0.)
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

function TrainTransport_UniformPullbackRef(maxOrder, train_pts, train_wts, prev_map; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=0, quadMaxSub=3, quadPts=5, quadAbsTol=1e-8, quadRelTol=1e-8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing, nugget=0.)
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(j, maxOrder) for j in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadMaxSub, quadPts, basisNorm, nugget, quadAbsTol, quadRelTol)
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
"""
    scattermat(dataset;markersize=2,color=:red, gridlayout=nothing, row_offset=0, col_offset=0, kwargs...)
Scatterplot matrix of dataset, where each row is a variable and each column is a sample.
"""
function scattermat(dataset;markersize=2,color=:red,bins=50,gridlayout=nothing, row_offset=0, col_offset=0, add_hist=true, lims = nothing, title= nothing, opacity = nothing, kwargs...)
    n = size(dataset, 1)
    fig = nothing
    gg = gridlayout
    if isnothing(gg)
        fig = Figure()
        gg = fig[1,1] = GridLayout()
    end
    margin = 1.1*abs(-(extrema(abs.(dataset))...))
	if isnothing(lims)
		lims = collect(extrema(dataset))
		lims[1] = (lims[1] > 0 ? 0.9 : 1.1)*lims[1]
		lims[2] = (lims[2] < 0 ? 0.9 : 1.1)*lims[2]
	end
    for i in 1:n
        for j in 1:i
			i == j && !add_hist && continue
            ax = Axis(gg[i+row_offset-Int(!add_hist),j+col_offset])
            ax.aspect=1.
            if i == j
                hist!(ax, dataset[i,:]; color, bins, kwargs...)
                xlims!(ax, lims[1], lims[2])
            else
				col = isnothing(opacity) ? color : (color, opacity)
                scatter!(ax, dataset[j,:], dataset[i,:], color=col; markersize, kwargs...)
                xlims!(ax, lims[1], lims[2])
                ylims!(ax, lims[1], lims[2])
            end
            hidedecorations!(ax)
        end
    end
    colgap!(gg, 5)
    rowgap!(gg, 5)
	if !isnothing(title)
		Label(gg[0,:], title, fontsize=20)
	end
    isnothing(fig) ? gridlayout : fig
end
function get_all_marginal_densities(observations)
    d = ndims(observations)
    dims = 1:d
    N = size(observations,1)
    @assert all(size(observations) .== N)
    marginals_1d = Matrix{Float64}(undef, N, d)
    marginals_2d = Array{Float64,3}(undef, N, N, d*(d-1)÷2)
    marginalize_over = fill(true,d)
    for j in 1:d
        marginalize_over[j] = false
        marginals_1d[:,j] .= mean(observations, dims=dims[marginalize_over])[:]
        for i = 1:j-1
            marginalize_over[i] = false
            idx = ((j-1)*(j-2))÷2 + i
            marginals_2d[:,:,idx] = reshape(mean(observations, dims=dims[marginalize_over]),N,N)
            marginalize_over[i] = true
        end
        marginalize_over[j] = true
    end
    marginals_1d, marginals_2d
end

function CreateMarginalDensityPlot(dim, grid_1d, marginals_1d, marginals_2d, name, img_prefix; contour_levels=10, title=nothing, hidedecorations=false)
    fig_models = Figure(size=(600,600))
    for j in 1:dim
        ax_1d_j = Axis(fig_models[j,j], xlabel=L"\theta_%$j")
        lines!(ax_1d_j, grid_1d, marginals_1d[:,j])
        hidedecorations && hidedecorations!(ax_1d_j)
        for i in 1:j-1
            ax_2d_ij = Axis(fig_models[j,i], xlabel=L"\theta_%$i", ylabel=L"\theta_%$j", limits=(0, 1, 0, 1))
            contour_idx = ((j-1)*(j-2))÷2 + i
            contourf!(ax_2d_ij, grid_1d, grid_1d, marginals_2d[:,:,contour_idx]; levels=contour_levels)
            hidedecorations && hidedecorations!(ax_2d_ij)
        end
    end
    if !isnothing(title)
        Label(fig_models[0,:], title, fontsize=20)
    end
    save(joinpath(img_prefix,"$(name)_$(now()).pdf"), fig_models)
    fig_models
end

function qmc_points(rng, dim, N_pts, include_boundaries = true; scramble_method=OwenScramble, sample_method=SobolSample)
	base = QuasiMonteCarlo.nextprime(dim)
	pad = ceil(Int, log(base, N_pts))
	scr = scramble_method(;base, pad, rng)
	N_samps = base^pad
	qmc_sample = QuasiMonteCarlo.sample(N_samps, dim, sample_method())
	qmc_sample = randomize(qmc_sample, scr)
    include_boundaries && qmc_sample[:,1:N_pts]
    valid_idxs = [all(abs.(qmc_sample[:,j] .- 0.5) .< 0.5-eps()) for j in axes(qmc_sample,2)]
    idx_cutoff = findfirst(cumsum(valid_idxs) .>= N_pts)
    valid_idxs[idx_cutoff+1:end] .= false
    qmc_sample[:,valid_idxs]
end

end
