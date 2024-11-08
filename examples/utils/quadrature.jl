
function get_reference_quad(serial_prefix)
    pattern = r"^quad_evals_ALL"
    all_quads = filter(filename -> occursin(pattern, filename), readdir(serial_prefix))
    # TODO CHOOSE MOST RECENT
    @load joinpath(serial_prefix, all_quads[1]) all_evals
    all_evals_nested = all_evals # Alias
    # Each eval: (index, point, weight, eval)
    all_evals = Tuple{Int64,Vector{Float64},Float64,Float64}[]
    for core_evals in all_evals_nested
        for cache in core_evals
            append!(all_evals, cache)
        end
    end
    points, weights, evals = [reduce(hcat, t[j] for t in all_evals) for j in 2:4]
    points, weights, evals
end

function qmc_points(rng, dim, N_pts, include_boundaries=true; scramble_method=OwenScramble, sample_method=SobolSample)
    base = QuasiMonteCarlo.nextprime(dim)
    pad = ceil(Int, log(base, N_pts))
    scr = scramble_method(; base, pad, rng)
    N_samps = base^pad
    qmc_sample = QuasiMonteCarlo.sample(N_samps, dim, sample_method())
    qmc_sample = randomize(qmc_sample, scr)
    include_boundaries && return qmc_sample[:, 1:N_pts]
    valid_idxs = [all(abs.(qmc_sample[:, j] .- 0.5) .< 0.5 - eps()) for j in axes(qmc_sample, 2)]
    idx_cutoff = findfirst(cumsum(valid_idxs) .>= N_pts)
    valid_idxs[idx_cutoff+1:end] .= false
    qmc_sample[:, valid_idxs]
end

function CreateTensorQuadrature(pts_1d::AbstractVector, wts_1d::AbstractVector, d)
    N = length(pts_1d)
    @assert N == length(wts_1d)
    log_wts_1d = log.(wts_1d)
    pts = Matrix{Float64}(undef, d, N^d)
    wts = Vector{Float64}(undef, N^d)
    for (pt_idx, idx) in enumerate(CartesianIndices(ntuple(_ -> 1:N, d)))
        log_wt_pt = 0.0
        @simd for dim in 1:d
            pts[dim, pt_idx] = pts_1d[idx[dim]]
            log_wt_pt += log_wts_1d[idx[dim]]
        end
        wts[pt_idx] = exp(log_wt_pt)
    end
    pts, wts
end

function CreateTensorQuadrature(N_1d::Int, d::Int, quad_fcn_m1_p1=gausslegendre)
    pts_1d, wts_1d = quad_fcn_m1_p1(N_1d)
    @. pts_1d = (pts_1d + 1) / 2
    wts_1d ./= 2
    CreateTensorQuadrature(pts_1d, wts_1d, d)
end

function quadratureESSThresh(pts, wts, thresh=1e-3)
    sp_wts = sortperm(wts, rev=true, by=abs2)
    wts_sort = wts[sp_wts]
    ess = [sum(wts_sort[1:j])^2 / sum(abs2, wts_sort[1:j]) for j in eachindex(wts)]
    ess_err = 1 .- (ess / ess[end])
    keep_idx = findfirst(<(thresh), ess_err)
    pts[:, sp_wts[1:keep_idx]], wts_sort[1:keep_idx]
end

function create_norm_const_true(ref_weights, ref_evals, temper_beta, obs_noise)
    likelihood = exp.(-temper_beta * vec(ref_evals) / (2obs_noise))
    likelihood'vec(ref_weights)
end

function leja01_open_nested_new(level)
	leja01_open(level+1+(level>0)*4)
end

function leja01_closed_nested_new(level)
	leja01_closed_nested(level+(level>1))
end
