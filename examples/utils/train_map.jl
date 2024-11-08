## Map objectives
function unif_objective(coeffs, params)
    # Objective for map with uniform reference
    trimap, samps, wts, L2_reg = params
    SetCoeffs(trimap, coeffs)
    logdet_eval = LogDeterminant(trimap, samps)
    obj_eval = -logdet_eval'wts
    obj_eval += 0.5(coeffs' * L2_reg * coeffs)
end

function unif_objective_grad!(grad, coeffs, params)
    # Gradient w.r.t. map parameters of objective for map with uniform reference
    trimap, samps, wts, L2_reg = params
    wts = length(params) > 2 ? params[3] : nothing
    SetCoeffs(trimap, coeffs)
    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
    grad .= -logdet_grad_eval * wts
    grad .+= L2_reg * coeffs
    nothing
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
    grad .= grad_obj_tmp * samp_wts
    grad .*= -1
    grad .+= L2_reg * coeffs
    nothing
end

"""
    CreatePenalty(penalty, mset)
Takes `penalty`: `sum(midx) -> Float64` and applies it to `mset`
"""
function CreatePenalty(penalty, mset)
    map(j->penalty(sum(mset[j])), 1:size(mset))
end

"Helper Functor for iteration-based optimization"
mutable struct CallbackProgressFunctor
    it::Int
end

function (cf::CallbackProgressFunctor)(args...)
    cf.it += 1
    @info "Iteration $(cf.it), loss $(args[2])"
    false
end

function TrainTransport_UniformRef(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=5, quadPts=16, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.0), serialize_prefix=nothing, nugget=0.0)
    dim = size(train_pts, 1)
    msets = [MParT.CreateNonzeroDiagTotalOrder(d, maxOrder) for d in 1:dim]
    # @info "msets made"
    map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm, nugget)
    # @info "map_opts made"
    if isa(serialize_prefix, String)
        for (j, mset_j) in enumerate(msets)
            Serialize(mset_j, serialize_prefix * "mset_$(j)_$(now()).mt")
        end
        Serialize(map_opts, serialize_prefix * "map_opts_$(now()).mt")
    end
    comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
    # @info "comps made"
    trimap = TriangularMap(comps)
    # @info "trimap made"
    L2_reg = Diagonal(reduce(vcat, CreatePenalty(L2_penalty, mset) for mset in msets))
    # @info "L2_reg made"
    optim_params = (trimap, train_pts, train_wts, L2_reg)
    fcn = OptimizationFunction(unif_objective, grad=unif_objective_grad!)
    # @info "fcn made"
    prob = OptimizationProblem(fcn, zeros(numCoeffs(trimap)), optim_params)
    # @info "prob made"
    callback = CallbackProgressFunctor(0)
    res = solve(prob, solver; maxiters, callback)
    SetCoeffs(trimap, res.u)
    if isa(serialize_prefix, String)
        MParT.Serialize(trimap[], serialize_prefix * "trimap_$(now()).mt")
    end
    trimap, res
end

function TrainTransport_UniformPullbackRef(maxOrder, train_pts, train_wts, prev_map; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=0, quadMaxSub=3, quadPts=5, quadAbsTol=1e-8, quadRelTol=1e-8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.0), serialize_prefix=nothing, nugget=0.0)
    dim = size(train_pts, 1)
    msets = [MParT.CreateNonzeroDiagTotalOrder(j, maxOrder) for j in 1:dim]
    map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadMaxSub, quadPts, basisNorm, nugget, quadAbsTol, quadRelTol)
    if isa(serialize_prefix, String)
        for (j, mset_j) in enumerate(msets)
            Serialize(mset_j, serialize_prefix * "mset_$(j)_$(now()).mt")
        end
        Serialize(map_opts, serialize_prefix * "map_opts_$(now()).mt")
    end
    comps = [CreateComponent(Fix(mset, true), map_opts) for mset in msets]
    trimap = TriangularMap(comps)
    diag_penalty = Diagonal(reduce(vcat, map(mset -> CreatePenalty(L2_penalty, mset), msets)))
    optim_params = (trimap, train_pts, train_wts, diag_penalty, prev_map)
    fcn = OptimizationFunction(unif_multilevel_objective_KL, grad=unif_multilevel_objective_KL_grad!)
    u0 = numCoeffs(prev_map) == numCoeffs(trimap) ? CoeffMap(prev_map) : zeros(numCoeffs(trimap))
    prob = OptimizationProblem(fcn, u0, optim_params)
    callback = CallbackProgressFunctor(0)
    res = solve(prob, solver; maxiters, callback)
    SetCoeffs(trimap, res.u)
    if isa(serialize_prefix, String)
        MParT.Serialize(trimap[], serialize_prefix * "trimap_$(now()).mt")
    end
    trimap, res
end