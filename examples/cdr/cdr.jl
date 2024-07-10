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

# ╔═╡ f3895e98-e4de-466f-99e4-752ae22fc0db
"""
    scattermat(dataset;markersize=2,opacity=0.5,color=0,resolution=(700,700), gridlayout=nothing, row_offset=0, col_offset=0, kwargs...)
Scatterplot matrix of dataset, where each row is a variable and each column is a sample.
"""
function scattermat(dataset;markersize=2,color=:red,bins=50,gridlayout=nothing, row_offset=0, col_offset=0, add_hist=true, lims = nothing, kwargs...)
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
                scatter!(ax, dataset[j,:], dataset[i,:], color=color; markersize, kwargs...)
                xlims!(ax, lims[1], lims[2])
                ylims!(ax, lims[1], lims[2])
            end
            hidedecorations!(ax)
        end
    end
    colgap!(gg, 5)
    rowgap!(gg, 5)
    isnothing(fig) ? gridlayout : fig
end

# ╔═╡ ff194847-1735-43c1-b585-b8fa04e97005
begin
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
end

# ╔═╡ 65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
begin
	sensor_data = read_file_to_matrix("true_soln.dat")
	sensor_loc = read_file_to_matrix("true_soln_grid.dat")
end

# ╔═╡ 3dee34b6-7e91-4223-bfad-6125c88212ae
begin
	rng = Xoshiro(8230482)
	softmax(v) = exp.(v)/sum(exp.(v))
	img_prefix = "/root/figs/cdr/"

	" Helper function to create a two-dimensional tensor product quadrature "
	function CreateQuadratureSquare(N_pts, quad_fcn = gausslegendre, lbs=(0.,0.), ubs=(1.,1.))
		N_pts_1d = floor(Int, sqrt(N_pts))
		(N_pts_1d*N_pts_1d) != N_pts && @info "using $(N_pts_1d*N_pts_1d) points"
		pts, wts = quad_fcn(N_pts_1d)
		N_pts_1d = length(pts)
		@. pts = (pts + 1)/2
		wts ./= 2
		pts_x = repeat(pts*(ubs[1]-lbs[1]) .+ lbs[1], N_pts_1d)
		pts_y = repeat(pts*(ubs[2]-lbs[2]) .+ lbs[2], 1, N_pts_1d)'[:]
		quad_pts = vcat(pts_x', pts_y')
		wts_x = repeat(wts, N_pts_1d)
		wts_y = repeat(wts, 1, N_pts_1d)'[:]
		quad_wts = wts_x .* wts_y
		quad_pts, quad_wts
	end

	function CreateQuadratureSquare_vecs(N_pts, lbs=(0.,0.), ubs=(1.,1.), quad_fcn = gausslegendre)
		pts1d, wts_1d = quad_fcn(floor(Int, sqrt(N_pts)))
		@. pts1d = (pts1d + 1)/2
		pts1d_x = pts1d*(ubs[1]-lbs[1]) .+ lbs[1]
		pts1d_y = pts1d*(ubs[2]-lbs[2]) .+ lbs[2]
		wts_1d ./= 2
		train_pts = [[p1,p2] for p1 in pts1d_x, p2 in pts1d_y]
		train_pts1d = collect(pts1d_x')
		train_wts = [exp(log(w1)+log(w2)) for w1 in wts_1d, w2 in wts_1d]
		train_pts, train_wts, train_pts1d
	end

	" logpdf of a pullback distribution "
	function pullback_logpdf(trimap, grid, reference_dist)
		map_evals = Evaluate(trimap, grid)
		composed_logpdf = logpdf(reference_dist, map_evals)[:]
		map_logdets = LogDeterminant(trimap, grid)
		composed_logpdf + map_logdets
	end
	md"### Helper functions"
end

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
end

# ╔═╡ ecf4e020-e07b-41b2-9ec9-8cc1973c3eef
PlutoUI.LocalResource(soln_recording_fname)

# ╔═╡ d8804329-aba9-42e8-814a-d69410a79caf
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

# ╔═╡ 785d5808-51c1-4c97-b454-0e926be228f4
begin
	pp,ww = CreateTensorQuadrature(gausslegendre(8)...,4)
	scattermat(pp, color=(ww.-minimum(ww))/(maximum(ww)-minimum(ww)), add_hist=false, markersize = 30ww/maximum(ww))
	# colorscale = maximum(ww)-minimum(ww)
	# scales = (ww .- minimum(ww)) ./ (maximum(ww)-minimum(ww))
	# scatter(pp[1:2,:], color= )
end

# ╔═╡ d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:0]
	params = ["xpos1", "ypos1","xpos2", "ypos2"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	# obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.4^2
	dim = length(params)
	use_serialized = true
end; md"### Initialize MrHyDE models"

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	fine_grid = 0.:0.2:1.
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

# ╔═╡ 10764e05-5887-4961-92ad-e03a11724b15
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

# ╔═╡ 7fa2073b-7703-4b06-aac1-9d385a31715e
marginals_1d_evals, marginals_2d_evals = get_all_marginal_densities(exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))))

# ╔═╡ 179d0694-bc7f-44fe-92ea-17f3aab9fe78
function CreateMarginalDensityPlot(dim, grid_1d, marginals_1d, marginals_2d, name; img_prefix=img_prefix, contour_levels=10, )
	fig_models = Figure(size=(600,600))
	for j in 1:dim
		ax_1d_j = Axis(fig_models[j,j], xlabel=L"\theta_%$j")
		lines!(ax_1d_j, grid_1d, marginals_1d[:,j])
		for i in 1:j-1
			ax_2d_ij = Axis(fig_models[j,i], xlabel=L"\theta_%$i", ylabel=L"\theta_%$j")
			contour_idx = ((j-1)*(j-2))÷2 + i
			contourf!(ax_2d_ij, grid_1d, grid_1d, marginals_2d[:,:,contour_idx])
		end
	end
	save(img_prefix*"$(name)_$(now()).pdf", fig_models)
	fig_models
end

# ╔═╡ b13d7a69-854f-4011-9b74-c29673c5b6d5
CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals, marginals_2d_evals, "density_evals")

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
end

# ╔═╡ 99f3d3e0-e730-4e12-933f-5d19549ba457
function GetTrainingPoints(sample_method::Symbol, N_total, dim = 4, args...)
	if sample_method == :quad
		N_1d = floor(Int, N_total ^ (1/dim))
		@assert N_total - N_1d^dim < 1 "N_total is not a power of d"
		return CreateTensorQuadrature(N_1d, dim, args...)
	elseif sample_method == :qmc
		return QuasiMonteCarlo.sample(N_total, dim, SobolSample()), fill(1/N_total, N_total)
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

# ╔═╡ 01e5b7da-f398-4c93-9a47-3512dd2306eb
begin
	mutable struct CallbackProgressFunctor_1
		it::Int
	end
	CallbackProgressFunctor=CallbackProgressFunctor_1
	function (cf::CallbackProgressFunctor)(args...)
		cf.it += 1
		@info "Iteration $(cf.it)"
		false
	end
end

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
end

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

# ╔═╡ 61b42081-7538-4e5a-a977-7a4b294276fa
function CreatePenalty(penalty, mset)
	penalty_vec = zeros(size(mset))
	for j in 1:size(mset)
		midx = mset[j]
		order = sum(midx)
		penalty_vec[j] = penalty(order)
	end
	penalty_vec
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

# ╔═╡ 7098d1ee-00d2-431d-8c92-eb6c440a63df
function deserialize_map(dim, serialize_prefix, serialized_files = nothing)
	if isnothing(serialized_files)
		mset_prefixes = ntuple(j->"mset_$j", dim)
		prefixes = (mset_prefixes..., "map_opts", "trimap")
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
CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback, marginals_2d_pullback, "pullback_marginals")

# ╔═╡ aeded7fe-d896-4804-98a3-cea42733a7c5
begin
	train_pts_qmc1_first, train_wts_qmc1_prior = GetTrainingPoints(:qmc, 1000)
	neg_log_likelihood_qmc1 = [observe(obs_interfaces[1], train_pts_qmc1_first[:,j]) for j in axes(train_pts_qmc1_first,2)]
end

# ╔═╡ cfd571d4-9c20-4b9e-b7b9-31de18bd5bc9
begin
	train_log_wts1_qmc_first = -neg_log_likelihood_qmc1/(2*obs_noise_var)
	train_wts_qmc1_first = exp.(train_log_wts1_qmc_first .- log(sum(exp,train_log_wts1_qmc_first)))

	wt_thresh_qmc = 1e-4
	keep_wts_qmc1 = train_wts_qmc1_first .> wt_thresh_qmc
	train_wts_qmc1 = train_wts_qmc1_first[keep_wts_qmc1]
	train_pts_qmc1 = train_pts_qmc1_first[:,keep_wts_qmc1]
	
	level1_prior_mean_qmc = train_pts_qmc1*train_wts_qmc1
end

# ╔═╡ 429bb850-01e6-4b57-b060-723012fcc8bc
begin
	qmc_markersize = 30train_wts_qmc1/maximum(train_wts_qmc1)
	scattermat(train_pts_qmc1, color=train_wts_qmc1, add_hist=false, markersize = qmc_markersize, lims=(0.,1.))
end

# ╔═╡ 332291ef-da8e-42fa-96ad-67a2824d0e0f
trimap1_qmc, res1_qmc = TrainTransport(maxOrder, train_pts_qmc1, train_wts_qmc1, maxiters=1000, L2_penalty=order->1e-2*(order-1), serialize_prefix=img_prefix*"serial/1/qmc_")

# ╔═╡ 7ee9e83d-3773-494a-acfc-6d134e524556
begin
	pullback_trimap_qmc1 = PullbackDistribution(trimap1_qmc, product_distribution(fill(Uniform(), dim)))
	pullback_pdf_qmc1 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.pdf!(pullback_pdf_qmc1, pullback_trimap_qmc1, fine_grid_pullback_mesh_mat)
	pullback_pdf_qmc1 = reshape(pullback_pdf_qmc1, ntuple(_->length(fine_grid_pullback), dim))
	pullback_pdf_qmc1_fname = img_prefix*"pullback_pdf_qmc1_$(now()).jld2"
	@save pullback_pdf_qmc1_fname pullback_pdf_qmc1
	marginals_1d_pullback_qmc, marginals_2d_pullback_qmc = get_all_marginal_densities(pullback_pdf_qmc1)
end

# ╔═╡ e36480ea-36a7-4156-a664-bb67f92266c1
CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback_qmc, marginals_2d_pullback_qmc, "pullback_marginals_qmc")

# ╔═╡ Cell order:
# ╠═71b6f868-34b5-11ef-169a-615ede727cae
# ╟─4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
# ╠═5d8d3bf4-aaef-491c-8575-ca3755d5d020
# ╟─9944f50f-866e-492d-bf05-c8814c446e6d
# ╠═65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
# ╠═03beb814-a82d-4f4b-8857-55d3ef6040d1
# ╠═ecf4e020-e07b-41b2-9ec9-8cc1973c3eef
# ╠═3dee34b6-7e91-4223-bfad-6125c88212ae
# ╠═d8804329-aba9-42e8-814a-d69410a79caf
# ╠═f3895e98-e4de-466f-99e4-752ae22fc0db
# ╠═ff194847-1735-43c1-b585-b8fa04e97005
# ╠═d785a49a-f15e-4639-8322-55647a755572
# ╠═785d5808-51c1-4c97-b454-0e926be228f4
# ╠═c2d8356f-e502-4315-b609-8eeb3cbe333f
# ╠═d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
# ╠═57e45b60-86c9-4a4d-b136-095a81078a5b
# ╠═10764e05-5887-4961-92ad-e03a11724b15
# ╠═7fa2073b-7703-4b06-aac1-9d385a31715e
# ╠═179d0694-bc7f-44fe-92ea-17f3aab9fe78
# ╠═b13d7a69-854f-4011-9b74-c29673c5b6d5
# ╠═d3e34559-d0c7-412a-833d-30ee68784088
# ╠═99f3d3e0-e730-4e12-933f-5d19549ba457
# ╠═01e5b7da-f398-4c93-9a47-3512dd2306eb
# ╠═0763fb9c-a76a-4076-87a9-3f34a0b3970e
# ╠═0d966d69-ceb5-4a3a-8914-36c1db16c8d4
# ╠═61b42081-7538-4e5a-a977-7a4b294276fa
# ╠═f1114ff4-ea58-4af0-a475-ff81833b31a2
# ╠═7098d1ee-00d2-431d-8c92-eb6c440a63df
# ╠═de6ccf81-ec1c-49eb-b3ca-e54a473f601d
# ╠═acdc6f25-ae8a-404c-9705-af6e8adcc875
# ╠═fcb97fa1-1689-4b59-a494-5f6526dba07e
# ╠═aeded7fe-d896-4804-98a3-cea42733a7c5
# ╠═cfd571d4-9c20-4b9e-b7b9-31de18bd5bc9
# ╠═429bb850-01e6-4b57-b060-723012fcc8bc
# ╠═332291ef-da8e-42fa-96ad-67a2824d0e0f
# ╠═7ee9e83d-3773-494a-acfc-6d134e524556
# ╠═e36480ea-36a7-4156-a664-bb67f92266c1
