### A Pluto.jl notebook ###
# v0.19.42

using Markdown
using InteractiveUtils

# ╔═╡ b840f87a-2f28-11ef-1879-db9c14e65f1d
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ fca7a7ce-5b97-405b-8b4a-7088c3e9bc67
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, JLD2, Optimization, OptimizationOptimisers

# ╔═╡ efa03b6f-3af7-45c0-9c93-941466e7ee6f
rng = Xoshiro(824820)

# ╔═╡ 45f76368-5a84-49c4-8baa-9d7adc75709d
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

# ╔═╡ a842c15f-c0a5-4630-9e24-9df5aa1c3062
"""
	LogDeterminantMixedGrad_InputSens!(output, trimap, points, input_sens[, fd_step])

Estimates the following via finite difference on the inputs
```math
\\mathbf{v}^\\top\\nabla\\nabla_\\theta\\log|\\nabla T_\\theta|
```
where \$T_\\theta:\\mathbb{R}^{(d+m)}\\to\\mathbb{R}^d\$ and \$\\mathbf{v}\\in\\mathbb{R}^d\$ and \$\\theta\\in\\mathbb{R}^T\$
"""
function LogDeterminantMixedGrad_InputSens!(output, trimap, points, input_sens, fd_step = nothing)
	isnothing(fd_step) && (fd_step = 1e-6)
	# Output is T x N
	coeff_grad_eval = LogDeterminantCoeffGrad(trimap, points)
	output .= 0.
	@inbounds for input_idx in axes(points,1)
		points[input_idx,:] .+= fd_step
		coeff_grad_eval_fd = LogDeterminantCoeffGrad(trimap, points)
		@simd for param_idx in axes(output,1)
			for pt_idx in axes(output,2)
				mixed_grad_fd = (coeff_grad_eval_fd[param_idx,pt_idx]-coeff_grad_eval[param_idx,pt_idx])/fd_step
				output[param_idx,pt_idx] += mixed_grad_fd * input_sens[input_idx,pt_idx]
			end
		end
		points[input_idx,:] .-= fd_step
	end
	nothing
end

# ╔═╡ f4a1abb5-fe89-48d7-841c-4d3db0e45089
begin
	dim_test = 2
	maxOrder_test = 3
	N_samps_test = 10
	fd_step = 1e-5
	opts = MapOptions(basisType="Legendre", isCompact=true, quadType="AdaptiveClenshawCurtis", posFuncType="SoftPlus", quadMinSub=0, quadPts=16)
end;

# ╔═╡ eb617cde-77ae-4222-a6af-e8f262ccce17
function testMixedGrad(dim, maxOrder, opts, N_samps_test, fd_step)
	rng = Xoshiro(2048204)
	comp = CreateTriangular(dim, dim, maxOrder, opts)
	coeffs = collect((1:numCoeffs(comp))/numCoeffs(comp))
	SetCoeffs(comp, coeffs)
	samps = rand(rng, dim, N_samps_test)
	samp_grads = zeros(dim, N_samps_test)
	mixed_grad_test = zeros(numCoeffs(comp), N_samps_test)
	input_sens = ones(dim, N_samps_test)
	LogDeterminantMixedGrad_InputSens!(mixed_grad_test, comp, samps, input_sens, fd_step)

	logdet_eval = MParT.LogDeterminantInputGrad(comp, samps)
	mixed_grad_test_fd = similar(mixed_grad_test)
	for j in eachindex(coeffs)
		coeffs[j] += fd_step
		SetCoeffs(comp, coeffs)
		logdet_eval_fd = MParT.LogDeterminantInputGrad(comp, samps)
		@. logdet_eval_fd = (logdet_eval_fd - logdet_eval)/fd_step
		logdet_eval_fd .*= input_sens
		mixed_grad_test_fd[j,:] .= vec(sum(logdet_eval_fd,dims=1))
		coeffs[j] -= fd_step
	end
	sum(abs2, mixed_grad_test - mixed_grad_test_fd)/sum(abs2, mixed_grad_test_fd)
end; testMixedGrad(dim_test, maxOrder_test, opts, N_samps_test, fd_step)

# ╔═╡ 0c975c94-03b6-4cc5-81cf-a5f2cc447580
begin
	function unif_objective_fisher(coeffs, params)
		trimap, samps, samp_wts, samp_grads = params
		SetCoeffs(trimap, coeffs)
		logdet_input_grad = MParT.LogDeterminantInputGrad(trimap, samps)
		logdet_input_grad .-= samp_grads
		res = 0.
		@inbounds for j in axes(logdet_input_grad,2)
			norm2 = sum(abs2, @view(logdet_input_grad[:,j]))
			res += 0.5*norm2*samp_wts[j]
		end
		res
	end
	function unif_objective_fisher_grad!(grad, coeffs, params)
		trimap, samps, samp_wts, samp_grads, fisher_grad_workspace = params
		SetCoeffs(trimap, coeffs)
		logdet_input_grad = MParT.LogDeterminantInputGrad(trimap, samps)
		logdet_input_grad .-= samp_grads
		score_diff = logdet_input_grad # Alias
		LogDeterminantMixedGrad_InputSens!(fisher_grad_workspace, trimap, samps, score_diff)
		grad .= fisher_grad_workspace * samp_wts
		nothing
	end
end

# ╔═╡ b6b08e01-c6ed-4cfb-bdea-743718d399b8
function TestFisherObjectiveGrad(dim, maxOrder, fd_step)
	rng = Xoshiro(205802)
	trimap = CreateTriangular(dim, dim, maxOrder, opts)
	samps = rand(rng, dim, N_samps_test)
	samp_grads = rand(rng, dim, N_samps_test)
	samp_wts = rand(rng, N_samps_test)
	samp_wts ./= sum(samp_wts)
	coeffs_test = rand(rng, numCoeffs(trimap))
	fisher_grad_workspace = Matrix{Float64}(undef, numCoeffs(trimap), N_samps_test)
	opt_params_test = (trimap, samps, samp_wts, samp_grads, fisher_grad_workspace)
	obj_fisher_test = unif_objective_fisher(coeffs_test, opt_params_test)
	obj_fisher_test_grad = similar(coeffs_test)
	unif_objective_fisher_grad!(obj_fisher_test_grad, coeffs_test, opt_params_test)
	
	obj_fisher_test_grad_fd = similar(coeffs_test)
	for j in eachindex(coeffs_test)
		coeffs_test[j] += fd_step
		SetCoeffs(trimap, coeffs_test)
		obj_fisher_test_fd = unif_objective_fisher(coeffs_test, opt_params_test)
		obj_fisher_test_grad_fd[j] = (obj_fisher_test_fd - obj_fisher_test)/fd_step
		coeffs_test[j] -= fd_step
	end
	sum(abs2,obj_fisher_test_grad - obj_fisher_test_grad_fd)/sum(abs2,obj_fisher_test_grad_fd)
end; TestFisherObjectiveGrad(dim_test, maxOrder_test, fd_step)

# ╔═╡ 66db417f-feee-4af3-b6ae-cea990c3fa0e
begin
	function unif_objective_KL(coeffs, params)
	    trimap, samps, samp_wts = params
	    SetCoeffs(trimap, coeffs)
	    logdet_eval = LogDeterminant(trimap, samps)
	    obj_eval = -logdet_eval'samp_wts
	end
	
	function unif_objective_KL_grad!(grad, coeffs, params)
	    trimap, samps, samp_wts = params
	    SetCoeffs(trimap, coeffs)
	    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
		grad .= -(logdet_grad_eval*samp_wts)
	    nothing
	end
end

# ╔═╡ d97b45e5-e4e7-4bbf-902f-ec4925933508
begin
	struct FunctionCombination_1{F,G,W}
		functions::F
		grad_functions::G
		weights::W
	end
	FunctionCombination = FunctionCombination_1
	function FunctionCombination_eval(f::FunctionCombination, coeffs, params)
		ret = 0.
		for (fcn,w) in zip(f.functions, f.weights)
			ret += w*fcn(coeffs, params)
		end
		@info "" ret
		ret
	end
	function FunctionCombination_grad!(f::FunctionCombination, grad, coeffs, params)
		grad_tmp = similar(grad)
		for (grad_fcn,w) in zip(f.grad_functions, f.weights)
			grad_fcn(grad_tmp, coeffs, params)
			grad .+= w*grad_tmp
		end
	end
end

# ╔═╡ ab18f8f3-7549-490e-accd-d5811fbe429f
@load "/git-repos/MParT/misc/2024-06-18T21:33:42.637_model_evals.jld2" eval_train grad_train train_samps train_wts

# ╔═╡ d4a6552a-6a39-44f3-a5bd-a8df8aa2596e
begin
	function create_eval_grad_plot(train_samps, eval_train, grad_train)
		fig = Figure()
		ax = Axis(fig[1,1])
		grad_norms = sqrt.(sum(abs2, grad_train, dims=1))[:]
		grad_dirs = grad_train
		x = train_samps[1,:]
		y = train_samps[2,:]
		u = 0.1grad_dirs[1,:] ./ mean(grad_norms)
		v = 0.1grad_dirs[2,:] ./ mean(grad_norms)
		aa = arrows!(ax, x, y, u, v, color=eval_train, linewidth=2)
		Colorbar(fig[1,2],aa)
		fig
	end
	create_eval_grad_plot(train_samps, eval_train, grad_train)
end

# ╔═╡ efa429ad-1eb9-4708-81d9-aa4b5f4391fd
begin
	reference_dist = product_distribution([Uniform(0.,1.), Uniform(0.,1.)])
	loss_obj = FunctionCombination((unif_objective_KL, unif_objective_fisher), (unif_objective_KL_grad!, unif_objective_fisher_grad!), (1., 0.01))
	samp_wts = exp.(eval_train + log.(train_wts))
	samp_wts ./= sum(samp_wts)
	maxOrder = 7
	dim = size(train_samps,1)
	trimap = CreateTriangular(dim, dim, maxOrder, opts)
	fisher_grad_workspace = Matrix{Float64}(undef, numCoeffs(trimap), length(samp_wts))
	opt_params = (trimap, train_samps, samp_wts, grad_train, fisher_grad_workspace)
end

# ╔═╡ 93af4fce-4353-407b-bc28-780db1eed2c3
begin
	fcn = OptimizationFunction((u,p)->FunctionCombination_eval(loss_obj,u,p), grad=(g,u,p)->FunctionCombination_grad!(loss_obj,g,u,p))
	# fcn = OptimizationFunction(unif_objective_KL, grad=unif_objective_KL_grad!)
	prob = OptimizationProblem(fcn, zeros(numCoeffs(trimap)), opt_params)
end

# ╔═╡ 37d9bc57-ff9e-492d-a32d-0e8baca7a5d9
sol = solve(prob, Adam(0.05), maxiters=20); SetCoeffs(trimap, sol.u)

# ╔═╡ 68f1f3bf-1ae6-4a47-96c4-960f50b752a5
function pullback_logpdf(trimap, grid, reference_dist)
	map_evals = Evaluate(trimap, grid)
	composed_logpdf = logpdf(reference_dist, map_evals)
	map_logdets = LogDeterminant(trimap, grid)
	composed_logpdf + map_logdets
end

# ╔═╡ 1d504719-782b-4353-89c8-bc0640520660
function PlotPullback(trimap, train_samps, reference_dist)
	grid_fine = 0.01:0.01:0.99
	xgrid_fine = repeat(grid_fine, length(grid_fine))
	ygrid_fine = repeat(grid_fine, 1, length(grid_fine))'[:]
	grid_samps_fine = [xgrid_fine'; ygrid_fine']
	pullback_samps_grid = pullback_logpdf(trimap, grid_samps_fine, reference_dist)
	fig, ax = contourf(grid_fine, grid_fine, exp.(reshape(pullback_samps_grid, length(grid_fine),:)))
	scatter!(train_samps, color=:white)
	scatter!([0.35;;0.65], color=:red, markersize=18)
	fig
end; PlotPullback(trimap, train_samps, reference_dist)

# ╔═╡ Cell order:
# ╠═b840f87a-2f28-11ef-1879-db9c14e65f1d
# ╠═fca7a7ce-5b97-405b-8b4a-7088c3e9bc67
# ╠═efa03b6f-3af7-45c0-9c93-941466e7ee6f
# ╟─45f76368-5a84-49c4-8baa-9d7adc75709d
# ╠═a842c15f-c0a5-4630-9e24-9df5aa1c3062
# ╠═f4a1abb5-fe89-48d7-841c-4d3db0e45089
# ╠═eb617cde-77ae-4222-a6af-e8f262ccce17
# ╠═0c975c94-03b6-4cc5-81cf-a5f2cc447580
# ╠═b6b08e01-c6ed-4cfb-bdea-743718d399b8
# ╠═66db417f-feee-4af3-b6ae-cea990c3fa0e
# ╠═d97b45e5-e4e7-4bbf-902f-ec4925933508
# ╠═ab18f8f3-7549-490e-accd-d5811fbe429f
# ╠═d4a6552a-6a39-44f3-a5bd-a8df8aa2596e
# ╠═efa429ad-1eb9-4708-81d9-aa4b5f4391fd
# ╠═93af4fce-4353-407b-bc28-780db1eed2c3
# ╠═37d9bc57-ff9e-492d-a32d-0e8baca7a5d9
# ╠═68f1f3bf-1ae6-4a47-96c4-960f50b752a5
# ╠═1d504719-782b-4353-89c8-bc0640520660
