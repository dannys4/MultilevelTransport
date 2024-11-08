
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
    n_pts = size(x, 2)
    @assert inputDim(d.trimap) == outputDim(d.trimap) "Only square maps supported for pullback sampling right now"
    Distributions._rand!(rng, d.reference, x)
    prefix = Matrix{Float64}(undef, 0, n_pts)
    x .= Inverse(d.trimap, prefix, x)
end

function Distributions._logpdf!(r::AbstractArray{<:Real}, d::PullbackDistribution, x::AbstractMatrix{<:Real})
    n_pts = size(r, 2)
    @assert length(r) == size(x, 2) "out and pts must be the same dimension"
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
    n_pts = size(x, 2)
    @assert inputDim(d.trimap) == outputDim(d.trimap) "Only square maps supported for pullback sampling right now"
    Distributions._rand!(rng, d.reference, x)
    prefix = Matrix{Float64}(undef, 0, n_pts)
    x .= Evaluate(d.trimap, x)
end
function Distributions._logpdf!(r::AbstractArray{<:Real}, d::PushforwardDistribution, x::AbstractMatrix{<:Real})
    n_pts = length(r)
    @assert length(r) == size(x, 2) "out and pts must be the same dimension"
    prefix = Matrix{Float64}(undef, 0, n_pts)
    targ_to_ref = Inverse(d.trimap, prefix, x)
    out = LogDeterminant(d.trimap, targ_to_ref)
    if outputDim(d.trimap) == 1 && !isa(d.reference, PushforwardDistribution)
        targ_to_ref = vec(targ_to_ref)
    end
    logpdf!(r, d.reference, targ_to_ref)
    r .-= out
end