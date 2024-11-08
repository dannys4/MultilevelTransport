using Distributed, ProgressLogging
# TODO: Check if I specify number of procs
addprocs()
@everywhere using MrHyDE

@everywhere include("distributed_mrhyde_worker.jl")

function progress_eval_loop(progress_channel; sleep_time = 0.5)
    while true
        N_inputs = take!(progress_channel)
        prog = Progress(N_inputs)
        j = 0
        while j < N_inputs
            j += take!(progress_channel)
            update!(prog, j)
        end
        sleep(sleep_time)
    end
end

struct MrHyDEPool{T_in, T_out, T_prog}
    inputs_channel::T_in
    outputs_channel::T_out
    progress_channel::T_prog

    function MrHyDEPool(mrhyde_args...; max_evals = 100)
        N = nworkers() + 1
        inputs_channel = RemoteChannel(()->Channel{Tuple{Int,Matrix{Float64}}}(N))
        outputs_channel = RemoteChannel(()->Channel{Tuple{Int,Vector{Float64}}}(N))
        progress_channel = RemoteChannel(()->Channel{Int}(max_evals))
        for w in workers()
            remote_do(Main.__mrhyde_eval_loop, w, inputs_channel, outputs_channel, progress_channel, mrhyde_args...)
        end
        # errormonitor(@async progress_eval_loop(progress_channel))
        new{typeof(inputs_channel), typeof(outputs_channel), typeof(progress_channel)}(inputs_channel, outputs_channel, progress_channel)
    end
end

function get_endpoints(N_workers::Int, M_jobs::Int)
    M_per_worker = fill(M_jobs ÷ N_workers, N_workers)
    M_per_worker[1:(M_jobs % N_workers)] .+= 1
    [0;cumsum(M_per_worker)]
end

function (pool::MrHyDEPool)(samples::Matrix{Float64})
    N = nworkers()
    M = size(samples,2)
    # put!(pool.progress_channel, M)
    end_pts = get_endpoints(N, M)
    for j in 1:N
        idxs = (end_pts[j]+1):end_pts[j+1]
        slice = samples[:,idxs]
        put!(pool.inputs_channel, (j,slice))
    end
    outputs = Vector{Vector{Float64}}(undef, N)
    @progress for _ in 1:M
        take!(pool.progress_channel)
    end
    for _ in 1:N
        j, output_j = take!(pool.outputs_channel)
        outputs[j] = output_j
    end
    reduce(vcat, outputs)
end