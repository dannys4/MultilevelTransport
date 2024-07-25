### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 71b6f868-34b5-11ef-169a-615ede727cae
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ 5d8d3bf4-aaef-491c-8575-ca3755d5d020
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates, LinearAlgebra, PlutoUI, JLD2, QuasiMonteCarlo

# ╔═╡ c51f8c9d-2177-47a3-a978-f38d32865d5b
using KernelDensity

# ╔═╡ 4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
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

# ╔═╡ f5af1a6b-4da7-43f8-b8db-7dd6b53ee1ef
md"## Actual solution observed on grid"

# ╔═╡ 3dee34b6-7e91-4223-bfad-6125c88212ae
begin
	rng = Xoshiro(8230482)
	softmax(v) = exp.(v)/sum(exp.(v))
	img_prefix = "/root/figs/cdr/"
end;

# ╔═╡ f3895e98-e4de-466f-99e4-752ae22fc0db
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
end;

# ╔═╡ c5bbbf3f-bdda-488a-b4e0-54af17269627
begin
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
	function CreateMarginalDensityPlot(dim, grid_1d, marginals_1d, marginals_2d, name; img_prefix=img_prefix, contour_levels=10, title=nothing, hidedecorations=false)
		fig_models = Figure(size=(600,600))
		for j in 1:dim
			ax_1d_j = Axis(fig_models[j,j], xlabel=L"\theta_%$j")
			lines!(ax_1d_j, grid_1d, marginals_1d[:,j])
			hidedecorations && hidedecorations!(ax_1d_j)
			for i in 1:j-1
				ax_2d_ij = Axis(fig_models[j,i], xlabel=L"\theta_%$i", ylabel=L"\theta_%$j", limits=(0, 1, 0, 1))
				contour_idx = ((j-1)*(j-2))÷2 + i
				contourf!(ax_2d_ij, grid_1d, grid_1d, marginals_2d[:,:,contour_idx])
				hidedecorations && hidedecorations!(ax_2d_ij)
			end
		end
		if !isnothing(title)
			Label(fig_models[0,:], title, fontsize=20)
		end
		save(img_prefix*"$(name)_$(now()).pdf", fig_models)
		fig_models
	end
end; md"### Functions for Marginals"

# ╔═╡ c2d8356f-e502-4315-b609-8eeb3cbe333f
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
end; md"### Creating a pullback distribution"

# ╔═╡ 9944f50f-866e-492d-bf05-c8814c446e6d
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
end;

# ╔═╡ 65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
begin
	sensor_data = read_file_to_matrix("true_soln.dat")
	sensor_loc = read_file_to_matrix("true_soln_grid.dat")
end;

# ╔═╡ 03beb814-a82d-4f4b-8857-55d3ef6040d1
begin
	time = Observable(1)
	data_t = @lift sensor_data[2:end,$time]
	fig, ax, pl = heatmap(sensor_loc[:,1], sensor_loc[:,2], data_t, figure=(;size=(300,250)))
	Colorbar(fig[1,2], pl)
	soln_recording_fname = img_prefix*"true_soln_$(now()).mp4"
	record(fig, soln_recording_fname, 1:size(sensor_data,2), framerate=5) do i
		time[] = i
	end
end;

# ╔═╡ ecf4e020-e07b-41b2-9ec9-8cc1973c3eef
PlutoUI.LocalResource(soln_recording_fname)

# ╔═╡ ff194847-1735-43c1-b585-b8fa04e97005
begin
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
end; md"### IO Features"

# ╔═╡ d785a49a-f15e-4639-8322-55647a755572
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

# ╔═╡ d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos1", "ypos1","xpos2", "ypos2"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	# obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.4^2
	dim = length(params)
	use_serialized = true
end; md"### Initialize variables and MrHyDE models"

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	N_fine_grid_1d = 6
	fine_grid = range(0, 1, length=N_fine_grid_1d)
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid),length(params)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	if use_serialized
		fine_grid_obs_fname = find_most_recent_files(["fine_grid_obs"], readdir(img_prefix), "jld2")
		@load img_prefix*fine_grid_obs_fname[] fine_grid_obs
	else
		fine_grid_obs_fname = img_prefix*"fine_grid_obs_$(now()).jld2"
		fine_grid_obs = [map( Base.Fix1(observe, interface), fine_grid_mesh) for interface in obs_interfaces]
		@save fine_grid_obs_fname fine_grid_obs
	end
end;

# ╔═╡ 7fa2073b-7703-4b06-aac1-9d385a31715e
marginals_1d_evals, marginals_2d_evals = get_all_marginal_densities(exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))/(2*obs_noise_var)))

# ╔═╡ b13d7a69-854f-4011-9b74-c29673c5b6d5
CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals, marginals_2d_evals, "density_evals_1", title=L"True likelihood, $\pi_0$", hidedecorations=true)

# ╔═╡ 52333d77-8b3d-49a9-8c73-6c7948b4daa1
begin
	diff_obs_2 = fine_grid_obs[2] - fine_grid_obs[1]
	ratio_dens_2 = exp.(-(diff_obs_2 .- minimum(diff_obs_2))/(2*obs_noise_var))
	marginals_1d_evals_ratio2, marginals_2d_evals_ratio2 = get_all_marginal_densities(ratio_dens_2)
	CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_ratio2, marginals_2d_evals_ratio2, "density_evals_ratio2", title=L"True likelihood ratio, $\pi_1/\pi_0$")
end

# ╔═╡ 28b20fc2-488b-425c-a27b-dba40a8ae1e3
begin
	dens_2 = exp.(-(fine_grid_obs[2] .- minimum(fine_grid_obs[2]))/(2*obs_noise_var))
	marginals_1d_evals_2, marginals_2d_evals_2 = get_all_marginal_densities(dens_2)
	density_plot_2 = CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_2, marginals_2d_evals_2, "density_evals_2", title=L"True likelihood $\pi_1$", hidedecorations=true)
end

# ╔═╡ d3bcfe30-91e9-4bf1-bf3d-6e817a835ab6
begin
	diff_obs_3 = fine_grid_obs[3] - fine_grid_obs[2]
	ratio_dens_3 = exp.(-(diff_obs_3 .- minimum(diff_obs_3))/(2*obs_noise_var))
	marginals_1d_evals_ratio3, marginals_2d_evals_ratio3 = get_all_marginal_densities(ratio_dens_3)
	density_ratio3_plot = CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_ratio3, marginals_2d_evals_ratio3, "density_evals_ratio3", title=L"True likelihood ratio, $\pi_2/\pi_1$")
end

# ╔═╡ c59883e5-aefd-464c-af01-5742c0210ad1
begin
	dens_3 = exp.(-(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2*obs_noise_var))
	marginals_1d_evals_3, marginals_2d_evals_3 = get_all_marginal_densities(dens_3)
	density_plot_3 = CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_3, marginals_2d_evals_3, "density_evals_3", title=L"True likelihood $\pi_2$", hidedecorations=true)
end

# ╔═╡ d3e34559-d0c7-412a-833d-30ee68784088
begin
	function unif_objective(coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    SetCoeffs(trimap, coeffs)
	    logdet_eval = LogDeterminant(trimap, samps)
	    obj_eval = -logdet_eval'wts
	    obj_eval += 0.5(coeffs'*L2_reg*coeffs)
	end
	
	function unif_objective_grad!(grad, coeffs, params)
	    trimap, samps, wts, L2_reg = params
	    wts = length(params) > 2 ? params[3] : nothing
	    SetCoeffs(trimap, coeffs)
	    logdet_grad_eval = LogDeterminantCoeffGrad(trimap, samps)
		grad .= -logdet_grad_eval*wts
		grad .+= L2_reg*coeffs
	    nothing
	end
	function GetTrainingPoints(sample_method::Symbol, N_total, dim = 4, args...; rng=Random.GLOBAL_RNG)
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
	function CreatePenalty(penalty, mset)
		penalty_vec = zeros(size(mset))
		for j in 1:size(mset)
			midx = mset[j]
			order = sum(midx)
			penalty_vec[j] = penalty(order)
		end
		penalty_vec
	end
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

# ╔═╡ c3a6cb20-52ab-49bb-85a6-db33fc8d293b
begin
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
end; md"### Composed Map Training Objectives"

# ╔═╡ 0763fb9c-a76a-4076-87a9-3f34a0b3970e
begin
	N_samps = 8^4
	Random.seed!(rng, 29482048)
	reference_dist = product_distribution([Uniform(),Uniform()])
	
	sample_method = :quad

	# Setup training points and weights
	train_pts1_first, train_wts1_prior = GetTrainingPoints(sample_method, N_samps)
	
	# Ensure we have as many samples as we originally proposed (could change from quadrature method)
	N_samps = length(train_wts1_prior)
end;

# ╔═╡ 0d966d69-ceb5-4a3a-8914-36c1db16c8d4
train_pts1 = train_wts1 = nothing; if !use_serialized # Only train on wts that contribute more than x% of total mass
	# Observe each of the mesh sizes
	neg_log_likelihood1 = [observe(obs_interfaces[1], train_pts1_first[:,j]) for j in axes(train_pts1_first,2)]
	
	train_log_wts1_first = -neg_log_likelihood1/(2*obs_noise_var) + log.(train_wts1_prior)
	train_wts1_first = exp.(train_log_wts1_first .- log(sum(exp,train_log_wts1_first)))
	
	wt_thresh = 1e-4
	keep_wts1 = train_wts1_first .> wt_thresh
	train_wts1 = train_wts1_first[keep_wts1]
	train_pts1 = train_pts1_first[:,keep_wts1]
	
	relerr = m->sqrt(sum(abs2, m - ref_mean)/sum(abs2, ref_mean))
	train_pts1_mat = train_pts1
	level1_prior_mean = train_pts1_mat*train_wts1
end

# ╔═╡ f1114ff4-ea58-4af0-a475-ff81833b31a2
function TrainTransport(maxOrder, train_pts, train_wts; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=4, quadPts=8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing)
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(d, maxOrder) for d in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm)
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

# ╔═╡ 417f1356-2973-4e7f-a44f-a521e6073f0d
function TrainTransport_ML(maxOrder, train_pts, train_wts, prev_map; basisType="Legendre", posFuncType="SoftPlus", quadMinSub=4, quadPts=8, basisNorm=true, solver=Optimisers.NAdam(0.1), maxiters=1000, L2_penalty=Returns(0.), serialize_prefix=nothing)
	dim = size(train_pts,1)
	msets = [MParT.CreateNonzeroDiagTotalOrder(j, maxOrder) for j in 1:dim]
	map_opts = MapOptions(isCompact=true, quadType="AdaptiveClenshawCurtis"; basisType, posFuncType, quadMinSub, quadPts, basisNorm)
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

# ╔═╡ 7098d1ee-00d2-431d-8c92-eb6c440a63df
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

# ╔═╡ de6ccf81-ec1c-49eb-b3ca-e54a473f601d
begin
	maxOrder = 6
	serialize_prefix_1 = img_prefix*"serial/1/"
	trimap1, res1 = nothing, nothing
	if use_serialized
		trimap1 = deserialize_map(dim, serialize_prefix_1)
	else
		trimap1, res1 = TrainTransport(maxOrder, train_pts1, train_wts1, maxiters=1000, L2_penalty=order->1e-2*(order-1), serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ acdc6f25-ae8a-404c-9705-af6e8adcc875
begin
	fine_grid_pullback = 0:0.05:1.0
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid_pullback),dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	pullback_trimap1 = PullbackDistribution(trimap1, product_distribution(fill(Uniform(), dim)))
	pullback_pdf1 = nothing
	if use_serialized
		pullback_pdf1_fname = find_most_recent_files(["pullback_pdf1"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf1_fname[] pullback_pdf1
	else
		pullback_pdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.pdf!(pullback_pdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
		pullback_pdf1 = reshape(pullback_pdf1, ntuple(_->length(fine_grid_pullback), dim))
		pullback_pdf1_fname = img_prefix*"pullback_pdf1_$(now()).jld2"
		@save pullback_pdf1_fname pullback_pdf1
	end
	marginals_1d_pullback, marginals_2d_pullback = get_all_marginal_densities(pullback_pdf1)
end

# ╔═╡ fcb97fa1-1689-4b59-a494-5f6526dba07e
CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback, marginals_2d_pullback, "pullback_marginals", title=L"Pullback $S_0^\sharp\eta$, %$N_samps samples")

# ╔═╡ 31330d72-d4da-4cbc-8484-b3e0fe098060
trimap1_qmc = nothing; if use_serialized
	trimap1_qmc = deserialize_map(dim, img_prefix*"serial/1/", prefix="qmc_")
else
	Random.seed!(rng, 29402820)
	train_pts_qmc1_first, train_wts_qmc1_prior = GetTrainingPoints(:qmc, 500; rng)
	neg_log_likelihood_qmc1 = [observe(obs_interfaces[1], train_pts_qmc1_first[:,j]) for j in axes(train_pts_qmc1_first,2)]
	
	train_log_wts1_qmc_first = -neg_log_likelihood_qmc1/(2*obs_noise_var)
	train_wts_qmc1_first = exp.(train_log_wts1_qmc_first .- log(sum(exp,train_log_wts1_qmc_first)))

	wt_thresh_qmc = 1e-4
	keep_wts_qmc1 = train_wts_qmc1_first .> wt_thresh_qmc
	train_wts_qmc1 = train_wts_qmc1_first[keep_wts_qmc1]
	train_pts_qmc1 = train_pts_qmc1_first[:,keep_wts_qmc1]
	
	level1_prior_mean_qmc = train_pts_qmc1*train_wts_qmc1
	
	@info "" level1_prior_mean_qmc
	qmc_markersize = 30sqrt.(train_wts_qmc1/maximum(train_wts_qmc1))
	fig_qmc_quad1 = scattermat(train_pts_qmc1, color=train_wts_qmc1, add_hist=false, markersize = qmc_markersize, lims=(0.,1.), title="QMC Points+weights")
	trimap1_qmc, res1_qmc = TrainTransport(maxOrder, train_pts_qmc1, train_wts_qmc1, maxiters=100, L2_penalty=order->1e-1*(order-1)^2, serialize_prefix=img_prefix*"serial/1/qmc_")
	fig_qmc_quad1
end

# ╔═╡ 7ee9e83d-3773-494a-acfc-6d134e524556
begin
	fine_grid_pullback_tt = 0:0.1:1.0
	fine_grid_pullback_tt_mesh = [fine_grid_pullback_tt[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid_pullback_tt),dim))]
	fine_grid_pullback_tt_mesh_mat = reduce(hcat, fine_grid_pullback_tt_mesh)
	pullback_trimap_qmc1 = PullbackDistribution(trimap1_qmc, product_distribution(fill(Uniform(), dim)))
	pullback_pdf_qmc1 = nothing
	if use_serialized
		pullback_pdf_qmc1_fname = find_most_recent_files(["pullback_pdf_qmc1"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf_qmc1_fname[] pullback_pdf_qmc1
	else
		pullback_pdf_qmc1 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf_qmc1, pullback_trimap_qmc1, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf_qmc1 = reshape(pullback_pdf_qmc1, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf_qmc1_fname = img_prefix*"pullback_pdf_qmc1_$(now()).jld2"
		@save pullback_pdf_qmc1_fname pullback_pdf_qmc1
	end
	marginals_1d_pullback_qmc, marginals_2d_pullback_qmc = get_all_marginal_densities(pullback_pdf_qmc1)
end;

# ╔═╡ e36480ea-36a7-4156-a664-bb67f92266c1
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback_qmc, marginals_2d_pullback_qmc, "pullback_marginals_qmc", title="QMC training map")

# ╔═╡ ec70827c-39a1-4719-936e-29cdea31b901
trimap2 = nothing; if !use_serialized
	trimap2 = deserialize_map(dim, img_prefix*"serial/2/")
else
	Random.seed!(rng, 29402820)
	N_level2 = 500
	train_pts2_ref, train_wts2_prior = GetTrainingPoints(:qmc, N_level2; rng)
	train_pts2_first = Inverse(trimap1_qmc, zeros(0, N_level2), train_pts2_ref)
	neg_log_likelihood2_hi = [observe(obs_interfaces[2], train_pts2_first[:,j]) for j in axes(train_pts2_first,2)]
	# neg_log_likelihood2_lo = [observe(obs_interfaces[1], train_pts2_first[:,j]) for j in axes(train_pts2_first,2)]
	logpdf_trimap1 = zeros(N_level2)
	Distributions.logpdf!(logpdf_trimap1, pullback_trimap_qmc1, train_pts2_first)
	
	train_log_wts2_first = -(neg_log_likelihood2_hi)/(2*obs_noise_var) - logpdf_trimap1 + log.(train_wts2_prior)
	train_wts2_first = exp.(train_log_wts2_first .- log(sum(exp,train_log_wts2_first)))

	wt_thresh2 = 1e-4
	keep_wts2 = train_wts2_first .> wt_thresh2
	train_wts2 = train_wts2_first[keep_wts2]
	train_pts2 = train_pts2_first[:,keep_wts2]
	train_wts2 /= sum(train_wts2)
	
	level2_prior_mean = train_pts2*train_wts2
	
	@info "" level2_prior_mean
	level2_markersize = 30sqrt.(train_wts2/maximum(train_wts2))
	fig_level2_quad = scattermat(train_pts2, color=train_wts2/maximum(train_wts2), add_hist=false, markersize = level2_markersize, lims=(0.,1.), title="Level 2 Points+weights")
	trimap2, res2 = TrainTransport_ML(4, train_pts2, train_wts2, trimap1_qmc, maxiters=100, L2_penalty=order->1e-3*(order-1)^2, serialize_prefix=img_prefix*"serial/2/")
	fig_level2_quad
end

# ╔═╡ e3eda953-3803-4c58-8134-6e545f0c4812
trimap2_comp = ComposedMap([trimap1_qmc, trimap2])

# ╔═╡ 86862c9d-a845-4244-bede-9f41cf3f3e84
begin
	pullback_trimap2 = PullbackDistribution(trimap2_comp, product_distribution(fill(Uniform(), 4)))
	pullback_pdf2 = nothing
	if !use_serialized
		pullback_pdf2_fname = find_most_recent_files(["pullback_pdf2"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf2_fname[] pullback_pdf2
	else
		pullback_pdf2 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf2, pullback_trimap2, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf2 = reshape(pullback_pdf2, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf2_fname = img_prefix*"pullback_pdf2_$(now()).jld2"
		@save pullback_pdf2_fname pullback_pdf2
	end
	marginals_1d_pullback2, marginals_2d_pullback2 = get_all_marginal_densities(pullback_pdf2)
end;

# ╔═╡ b781b6f6-0fdc-4be9-875f-2d44fc5b8520
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_marginals2", title="Level 2 map")

# ╔═╡ 0d1fef46-9356-43d4-9545-49638216533c
density_plot_2

# ╔═╡ 38f69945-b919-4fff-a8f4-ba6e35f69e98
begin
	Random.seed!(rng, 30401830)
	N_level3 = 3^4
	train_pts3_ref, train_wts3_prior = GetTrainingPoints(:quad, N_level3; rng)
	train_pts3_first = Inverse(trimap2_comp, zeros(0, N_level3), train_pts3_ref)
	neg_log_likelihood3_hi = [observe(obs_interfaces[3], train_pts3_first[:,j]) for j in axes(train_pts3_first,2)]
	# neg_log_likelihood3_lo = [observe(obs_interfaces[2], train_pts3_first[:,j]) for j in axes(train_pts3_first,2)]
	logpdf_trimap2 = zeros(N_level3)
	Distributions.logpdf!(logpdf_trimap2, pullback_trimap2, train_pts3_first)
	
	train_log_wts3_first = -(neg_log_likelihood3_hi)/(2*obs_noise_var) - logpdf_trimap2 + log.(train_wts3_prior)
	train_wts3_first = exp.(train_log_wts3_first .- log(sum(exp,train_log_wts3_first)))

	wt_thresh3 = 1e-4
	keep_wts3 = train_wts3_first .> wt_thresh3
	train_wts3 = train_wts3_first[keep_wts3]
	train_pts3 = train_pts3_first[:,keep_wts3]
	train_wts3 /= sum(train_wts3)
	
	level3_prior_mean = train_pts3*train_wts3
	
	@info "" level3_prior_mean
	level3_markersize = 30sqrt.(train_wts3/maximum(train_wts3))
	scattermat(train_pts3, color=train_wts3/maximum(train_wts3), add_hist=false, markersize = level3_markersize, lims=(0.,1.), title="Level 3 Points+weights")
end

# ╔═╡ 7154b8af-8c4d-489d-bdfc-48dc740654c3
trimap3 = nothing; if use_serialized
	trimap3 = deserialize_map(dim, img_prefix*"serial/3/")
else
	trimap3, res3 = TrainTransport_ML(2, train_pts3, train_wts3, trimap2_comp, maxiters=100, L2_penalty=order->1e-1*(order-1)^2, serialize_prefix=img_prefix*"serial/3/")
end

# ╔═╡ 2c9e30b1-6019-4a60-a3c4-c11527591c1b
begin
	pullback_trimap3 = PullbackDistribution(trimap3, pullback_trimap2)
	pullback_pdf3 = nothing
	if use_serialized
		pullback_pdf3_fname = find_most_recent_files(["pullback_pdf3"], readdir(img_prefix), "jld2")
		@load img_prefix*pullback_pdf3_fname[] pullback_pdf3
	else
		pullback_pdf3 = zeros(size(fine_grid_pullback_tt_mesh_mat,2))
		Distributions.pdf!(pullback_pdf3, pullback_trimap3, fine_grid_pullback_tt_mesh_mat)
		pullback_pdf3 = reshape(pullback_pdf3, ntuple(_->length(fine_grid_pullback_tt), dim))
		pullback_pdf3_fname = img_prefix*"pullback_pdf3_$(now()).jld2"
		@save pullback_pdf3_fname pullback_pdf3
	end
	marginals_1d_pullback3, marginals_2d_pullback3 = get_all_marginal_densities(pullback_pdf3)
end;

# ╔═╡ b03072aa-b0d2-4b27-b86f-1852736a43d7
# ╠═╡ disabled = true
#=╠═╡
begin
	trimap3_comp = ComposedMap([trimap1_qmc, trimap2, trimap3])
	N_3 = 5000
	Random.seed!(rng,20402384)
	samp_pts = Inverse(trimap3_comp, zeros(0,N_3), rand(rng, dim, N_3))
end
  ╠═╡ =#

# ╔═╡ e7b97222-c0bf-4e2c-84f4-5ea19d2de1fc
# ╠═╡ disabled = true
#=╠═╡
begin
	fig_kdes = Figure()
	for i in 2:dim
		for j in 1:i-1
			kde_ij = @views kde((samp_pts[i,:], samp_pts[j,:]), boundary=((0.,1.),(0.,1.)), bandwidth=(5e-2,5e-2))
			ax = Axis(fig_kdes[i-1,j], limits=(0.,1.,0.,1.), aspect=1.)
			hidedecorations!(ax)
			contourf!(ax, kde_ij.x, kde_ij.y, kde_ij.density)
		end
	end
	fig_kdes
end
  ╠═╡ =#

# ╔═╡ d303e8c8-52b4-4b91-bd74-ed2251622922
density_plot_3

# ╔═╡ 0b589987-d053-4810-9ee1-f13e5c32b974
CreateMarginalDensityPlot(dim, fine_grid_pullback_tt, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_marginals3", title="Level 3 map")

# ╔═╡ Cell order:
# ╠═71b6f868-34b5-11ef-169a-615ede727cae
# ╟─4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
# ╠═5d8d3bf4-aaef-491c-8575-ca3755d5d020
# ╟─9944f50f-866e-492d-bf05-c8814c446e6d
# ╠═65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
# ╠═03beb814-a82d-4f4b-8857-55d3ef6040d1
# ╟─f5af1a6b-4da7-43f8-b8db-7dd6b53ee1ef
# ╟─ecf4e020-e07b-41b2-9ec9-8cc1973c3eef
# ╟─3dee34b6-7e91-4223-bfad-6125c88212ae
# ╟─f3895e98-e4de-466f-99e4-752ae22fc0db
# ╟─c5bbbf3f-bdda-488a-b4e0-54af17269627
# ╟─ff194847-1735-43c1-b585-b8fa04e97005
# ╟─d785a49a-f15e-4639-8322-55647a755572
# ╟─c2d8356f-e502-4315-b609-8eeb3cbe333f
# ╟─d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
# ╠═57e45b60-86c9-4a4d-b136-095a81078a5b
# ╠═7fa2073b-7703-4b06-aac1-9d385a31715e
# ╠═b13d7a69-854f-4011-9b74-c29673c5b6d5
# ╟─52333d77-8b3d-49a9-8c73-6c7948b4daa1
# ╠═28b20fc2-488b-425c-a27b-dba40a8ae1e3
# ╠═d3bcfe30-91e9-4bf1-bf3d-6e817a835ab6
# ╠═c59883e5-aefd-464c-af01-5742c0210ad1
# ╠═d3e34559-d0c7-412a-833d-30ee68784088
# ╠═c3a6cb20-52ab-49bb-85a6-db33fc8d293b
# ╠═0763fb9c-a76a-4076-87a9-3f34a0b3970e
# ╠═0d966d69-ceb5-4a3a-8914-36c1db16c8d4
# ╠═f1114ff4-ea58-4af0-a475-ff81833b31a2
# ╠═417f1356-2973-4e7f-a44f-a521e6073f0d
# ╠═7098d1ee-00d2-431d-8c92-eb6c440a63df
# ╠═de6ccf81-ec1c-49eb-b3ca-e54a473f601d
# ╠═acdc6f25-ae8a-404c-9705-af6e8adcc875
# ╟─fcb97fa1-1689-4b59-a494-5f6526dba07e
# ╠═31330d72-d4da-4cbc-8484-b3e0fe098060
# ╠═7ee9e83d-3773-494a-acfc-6d134e524556
# ╠═e36480ea-36a7-4156-a664-bb67f92266c1
# ╠═ec70827c-39a1-4719-936e-29cdea31b901
# ╠═e3eda953-3803-4c58-8134-6e545f0c4812
# ╠═86862c9d-a845-4244-bede-9f41cf3f3e84
# ╟─b781b6f6-0fdc-4be9-875f-2d44fc5b8520
# ╟─0d1fef46-9356-43d4-9545-49638216533c
# ╠═38f69945-b919-4fff-a8f4-ba6e35f69e98
# ╠═7154b8af-8c4d-489d-bdfc-48dc740654c3
# ╠═2c9e30b1-6019-4a60-a3c4-c11527591c1b
# ╠═b03072aa-b0d2-4b27-b86f-1852736a43d7
# ╠═c51f8c9d-2177-47a3-a978-f38d32865d5b
# ╠═e7b97222-c0bf-4e2c-84f4-5ea19d2de1fc
# ╟─d303e8c8-52b4-4b91-bd74-ed2251622922
# ╠═0b589987-d053-4810-9ee1-f13e5c32b974
