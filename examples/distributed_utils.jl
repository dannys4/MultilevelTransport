include("utils.jl")
using Distributed
addprocs()

function split_indices(indices::AbstractVector, workers::Int)
    L = length(indices)
    chunk_size = fill(L÷workers, workers)
    chunk_size[1:L%workers] .+= 1
    chunk_end = cumsum(chunk_size)
    [j == 1 ? (indices[1], indices[chunk_end[1]]) : (indices[chunk_end[j-1]+1],indices[chunk_end[j]]) for j in 1:workers]
end

"""
    apply_distributed(f, chunk, N, data, params)

Evaluate `f(x,params)` for each element `x` of `data`, where `params` are constant across all evaluations

# Arguments
- `chunk`: function that takes `data` and an array with elements `(start,end)` and creates an iterable of "chunked" data
- `f`: function (created with @everywhere) mapping elements of `chunk` and `params` to some desired output
- `N`: The number of datapoints
- `params`: Parameters constant across `data`.

Make sure that `f` does not modify anything in `D,p`. If you'd like to modify an array stored in `D,p`, ensure it is a `SharedArray`.
"""
function apply_distributed(f, chunk, N, data, params)
    idxs = split_indices(1:N, nworkers())
    chunks = chunk(data, idxs)
    f_fix = Base.Fix2(f, params)
    pmap(f_fix, chunks)
end

"""
    apply_distributed(f, data::AbstractMatrix, params)

Evaluate `f(x,params)` for each column `x` of matrix `data`.
"""
function apply_distributed(f, data::AbstractMatrix, params)
    N = size(data,2)
    matrix_chunk = (data,idxs)->[data[:,idx[1]:idx[2]] for idx in idxs]
    apply_distributed(f, matrix_chunk, N, data, params)
end

## Example using apply_MC_distributed
using Random
@everywhere using MrHyDE, Dates, JLD2

@everywhere function example_model_setup(model_fname, model_params)
    ObservationInterface(model_fname, model_params)
end

@everywhere function example_model_evals(data, params)
    points, weights = data

    model_fname, model_param_names = params
    serialize_frequency = serialize_path = nothing
    if length(params) > 2
        serialize_frequency, serialize_path = params[3:4]
    end

    use_serialize = serialize_frequency isa Int && serialize_path isa AbstractString
    
    model = example_model_setup(model_fname, model_param_names)
    
    idx_range = axes(points,2)
    isnothing(serialize_frequency) && (serialize_frequency = length(idx_range))
    cache = Vector{Tuple{Int,Vector{Float64},Float64,Float64}}(undef, serialize_frequency)
    all_evals = typeof(cache)[]

    cache_idx = 1
    iter = 1

    for j in idx_range
        pt_j = points[:,j]
        wt_j = weights[j]
        obs_j = observe(model, pt_j)
        cache[cache_idx] = (j, pt_j, wt_j, obs_j)
        cache_idx += 1
        if cache_idx > serialize_frequency || j == idx_range[end]
            j == idx_range[end] && (cache = cache[1:cache_idx-1])
            push!(all_evals, copy(cache))
            if use_serialize
                fname_iter = serialize_path*"_$(myid())_$(iter)_$(now()).jld2"
                @save fname_iter iter cache all_evals
            end
            cache_idx = 1
            iter += 1
        end
    end
    if use_serialize
        fname_all = serialize_path*"_$(myid())_all_$(now()).jld2"
        @save fname_all all_evals
    end
    all_evals
end

function point_weight_chunker(data, idxs)
    points, weights = data
    map(idx->(points[:,idx[1]:idx[2]], weights[idx[1]:idx[2]]), idxs)
end

using FastGaussQuadrature

function gausslegendre01(N_pts)
    pts,wts = gausslegendre(N_pts)
    @. pts = (pts + 1)/2
    @. wts /= 2
    pts, wts
end

function create_tensor_quadrature(dim, N_1d, quad_rule=gausslegendre01)
    points_1d, weights_1d = quad_rule(N_1d)
    log_weights_1d = log.(weights_1d)
    iter_space = CartesianIndices(ntuple(Returns(1:N_1d), dim))
    pts_total = Matrix{Float64}(undef, dim, length(iter_space))
    wts_total = Vector{Float64}(undef, length(iter_space))
    @inbounds for (j,idx) in enumerate(iter_space)
        idx_v = collect(Tuple(idx))
        pts_total[:,j] = points_1d[idx_v]
        wts_total[j] = exp(sum(log_weights_1d[idx_v]))
    end
    pts_total, wts_total
end

function apply_distributed_quadrature(quadrature_type::Symbol, N::Int, example::String, model_param_names::Vector, input_suffix::String;
        serialize_frequency = 100, model_fname_prefix="/root/examples/", serialize_prefix = "/root/figs/", rng = nothing)

    model_fname = joinpath(model_fname_prefix, example, "input_"*input_suffix*".yaml")
    serialize_path = joinpath(serialize_prefix, example, "serial", input_suffix, "quad_evals")
    dim = length(model_param_names)
    
    if quadrature_type == :quad
        N_1d = Int(sqrt(N))
        points, weights = create_tensor_quadrature(dim, N_1d)
    elseif quadrature_type == :qmc
        @assert !isnothing(rng) "Please give rng kwarg to use qmc integration"
        points = Utils.qmc_points(rng, dim, N)
        weights = ones(N)/N
    elseif quadrature_type == :mc
        @assert !isnothing(rng) "Please give rng kwarg to use mc integration"
        points = rand(rng, dim, N)
        weights = ones(N)/N
    else
        throw(ArgumentError("Unexpected value of quad, $quad, please use one of [:quad, :qmc, :mc]"))
    end
    
    data = (points, weights)
    params = (model_fname, model_param_names, serialize_frequency, serialize_path)
    all_evals = apply_distributed(example_model_evals, point_weight_chunker, length(weights), data, params)
    num_evals = length(weights)
    @save serialize_path*"_ALL_$(now()).jld2" num_evals all_evals
end

seed = 2840285
N_1d = 30
rng = Xoshiro(seed)
@info "Starting CDR input 0..."
apply_distributed_quadrature(:quad, N_1d^4, "cdr", ["xpos1","ypos1","xpos2","ypos2"], "0"; rng)
@info "Finished CDR input 0!"
Random.seed!(rng, seed)

@info "Starting CDR input 1..."
apply_distributed_quadrature(:quad, N_1d^4, "cdr", ["xpos1","ypos1","xpos2","ypos2"], "1"; rng)
@info "Finished CDR input 1!"

Random.seed!(rng, seed)
@info "Starting CDR input 2..."
apply_distributed_quadrature(:quad, N_1d^4, "cdr", ["xpos1","ypos1","xpos2","ypos2"], "2"; rng)
@info "Finished CDR input 2!"