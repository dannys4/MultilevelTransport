# Diagnostic for the seed-6 hang in the §5.2 ablations (MParT AdaptiveClenshawCurtis inside
# LogDeterminantInputGrad of the previous composed map, during pullback training at step 7).
# Logs, at every optimizer iteration of each pullback (fidelity-change) training, the state of
# the map being trained BEFORE the gradient call that hung, so the last line of a hung run shows
# what triggered it. Same-fidelity trainings are not instrumented.
# Usage (inside the container):  julia --threads=1 diag_seed6.jl <nugget> [seed]
#   nugget = 0 reproduces the published algorithm; e.g. 1e-3 adds MParT's nugget at every step.

include(joinpath(@__DIR__, "..", "multi_trial.jl"))
using LinearAlgebra: norm

const DIAG = (calls=Ref(0), map_id=Ref(UInt(0)), t_last=Ref(time()))
ext(x) = @sprintf("[%.3g, %.3g]", minimum(x), maximum(x))

@eval Utils function unif_multilevel_objective_KL_grad!(grad, coeffs, params)
    trimap, samps, samp_wts, L2_reg, prev_trimap = params
    D = Main.DIAG
    if objectid(trimap) != D.map_id[]
        D.map_id[] = objectid(trimap); D.calls[] = 0
        ess = 1 / sum(abs2, samp_wts / sum(samp_wts))
        println(stderr, "=== pullback training: $(length(coeffs)) coeffs, $(size(samps, 2)) points, ESS $(round(ess; digits=1))")
    end
    D.calls[] += 1
    SetCoeffs(trimap, coeffs)
    eval_trimap = Evaluate(trimap, samps)
    ld_new = LogDeterminant(trimap, samps)
    print(stderr, Main.@sprintf("it %4d dt %.2fs |c| %.3g  logdet_new %s  out1 %s  out2 %s",
        D.calls[], time() - D.t_last[], Main.norm(coeffs), Main.ext(ld_new), Main.ext(eval_trimap[1, :]), Main.ext(eval_trimap[2, :])))
    flush(stderr)
    t_prev = @elapsed ld_prev = LogDeterminant(prev_trimap, eval_trimap)
    println(stderr, Main.@sprintf("  logdet_prev %s (%.2fs)", Main.ext(ld_prev), t_prev))
    flush(stderr)
    D.t_last[] = time()
    # --- original gradient (utils/train_map.jl) ---
    logdet_input_grad_prev_trimap = MParT.LogDeterminantInputGrad(prev_trimap, eval_trimap)
    logdet_coeff_grad_prev_trimap = CoeffGrad(trimap, samps, logdet_input_grad_prev_trimap)
    grad_obj_tmp = logdet_coeff_grad_prev_trimap
    grad_obj_tmp .+= LogDeterminantCoeffGrad(trimap, samps)
    grad .= grad_obj_tmp * samp_wts
    grad .*= -1
    grad .+= L2_reg * coeffs
    nothing
end

function main(args)
    nugget = parse(Float64, args[1])
    seed = length(args) > 1 ? parse(Int, args[2]) : 6
    setup = diffusion_single_setup()
    config = variant(setup.config; nugget)
    @info "diag: seed $seed, nugget $nugget"
    res = run_pipeline(config; seed)
    metrics = compute_metrics(res, setup.truth)
    @info "diag finished" res.fidelities res.betas res.rESS res.num_coeffs (; (k => v[end] for (k, v) in pairs(metrics))...)
    save_run(joinpath(FIGS_DIR, "diffusion_single", "diag", "seed$(seed)_nugget$(nugget).jld2"), res, metrics; nugget)
end

main(ARGS)
