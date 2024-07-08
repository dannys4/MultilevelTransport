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
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates, LinearAlgebra, PlutoUI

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
	img_prefix = "/root/figs/diffusion_multi/"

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
		pts1d, wts_1d = gausslegendre(floor(Int, sqrt(N_pts)))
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

# ╔═╡ d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:0]
	params = ["xpos1", "ypos1","xpos2", "ypos2"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	# obs_interface_hi = ObservationInterface(observation_setup_prefix*"hi.yaml", params)
	obs_noise_var = 0.4^2
	dim = length(params)
end; md"### Initialize MrHyDE models"

# ╔═╡ 57e45b60-86c9-4a4d-b136-095a81078a5b
begin
	fine_grid = 0.:0.2:1.
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:length(fine_grid),length(params)))]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = [map( Base.Fix1(observe, interface), fine_grid_mesh) for interface in obs_interfaces]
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
marginals_1d, marginals_2d = get_all_marginal_densities(exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))))

# ╔═╡ b13d7a69-854f-4011-9b74-c29673c5b6d5
begin
	fig_models = Figure(size=(600,600))
	contour_levels = 10
	fine_grid_dens = map(x->exp.(-(x.-minimum(x))/(2*0.3*0.3)), [marginals_2d[:,:,1],marginals_2d[:,:,2],marginals_2d[:,:,3]])
	for j in 1:length(params)
		ax_1d_j = Axis(fig_models[j,j], xlabel=L"\theta_%$j")
		lines!(ax_1d_j, fine_grid, marginals_1d[:,j])
		for i in 1:j-1
			ax_2d_ij = Axis(fig_models[j,i], xlabel=L"\theta_%$i", ylabel=L"\theta_%$j")
			contour_idx = ((j-1)*(j-2))÷2 + i
			contourf!(ax_2d_ij, fine_grid, fine_grid, marginals_2d[:,:,contour_idx])
		end
	end
	save(img_prefix*"density_matrix_$(now()).pdf", fig_models)
	fig_models
end

# ╔═╡ 24223fee-0013-4fd8-bf3d-c284483d9c0e


# ╔═╡ Cell order:
# ╠═71b6f868-34b5-11ef-169a-615ede727cae
# ╟─4ed5e1bd-fb9a-40fc-b2b7-2dba4136c1e0
# ╠═5d8d3bf4-aaef-491c-8575-ca3755d5d020
# ╟─9944f50f-866e-492d-bf05-c8814c446e6d
# ╠═65c0455b-75b4-49ee-8eb1-ff1fa5b79b94
# ╠═03beb814-a82d-4f4b-8857-55d3ef6040d1
# ╠═ecf4e020-e07b-41b2-9ec9-8cc1973c3eef
# ╠═3dee34b6-7e91-4223-bfad-6125c88212ae
# ╠═c2d8356f-e502-4315-b609-8eeb3cbe333f
# ╠═d4a02a1d-2ee5-4adf-bb5e-e7e8389a7d2e
# ╠═57e45b60-86c9-4a4d-b136-095a81078a5b
# ╠═10764e05-5887-4961-92ad-e03a11724b15
# ╠═7fa2073b-7703-4b06-aac1-9d385a31715e
# ╠═b13d7a69-854f-4011-9b74-c29673c5b6d5
# ╠═24223fee-0013-4fd8-bf3d-c284483d9c0e
