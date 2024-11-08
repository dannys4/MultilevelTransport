function __mrhyde_eval_loop(inputs_channel, results_channel, progress_channel, mrhyde_args...; sleep_time = 0.5)
    # Start MrHyDE worker
    mrhyde_worker = ObservationInterface(mrhyde_args...)
    while true
        idx, input_array = take!(inputs_channel)
        output_array = zeros(size(input_array,1))
        for j in axes(input_array,2)
            output_array[j] = observe(mrhyde_worker, input_array[:,j])
            put!(progress_channel, 1)
        end
        put!(results_channel, (idx,output_array))
        sleep(sleep_time)
    end
end