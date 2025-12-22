### A Pluto.jl notebook ###
# v0.19.46

using Markdown
using InteractiveUtils

# ╔═╡ 25ce2fb0-6648-11ef-3117-4f9b1e0c843d
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ d1458acf-bbe5-4ec4-a352-94f31faf2c0e
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, JLD2, SparseQuadrature, ProgressLogging; import MultiIndexing

# ╔═╡ db34c892-49c5-41e8-a8c2-f410a7c24409
begin
	img_prefix = "/root/figs/cdr/"
	serial_prefix = joinpath(img_prefix,"serial/")
	include("../utils.jl")
	function saveFigure(fname::AbstractString, figure)
		save(joinpath(img_prefix, fname*"_$(now()).pdf"), figure)
	end
	sensor_data = Utils.read_file_to_matrix("true_soln.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_grid.dat")
	md"### Assorted script-wide variables"
end;

# ╔═╡ 74d79cee-b1e6-42da-b9cb-3a3e1fa4e93d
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
pluto-helpbox {
    width: 40vw;
}
</style>
"""

# ╔═╡ baf4a341-c305-4408-adf0-7c16d581b857
begin
	observation_setup_prefix = "input_"
	observation_setup_paths = [observation_setup_prefix*"$j.yaml" for j in 0:2]
	params = ["xpos2", "ypos2","xpos1", "ypos1"]
	obs_interfaces = [ObservationInterface(path, params) for path in observation_setup_paths]
	obs_noise_var = 0.4^2
	dim = length(params)
	use_serialized = true
	rng = Xoshiro(820482)
	md"### Initialize variables and MrHyDE models"
end

# ╔═╡ f3367696-08b2-4f42-b08f-7927e66cf69b
begin
	N_fine_grid_1d = 6
	fine_grid = range(0, 1, length=N_fine_grid_1d)
	cartesian_idxs_fine_grid = CartesianIndices(ntuple(_->1:length(fine_grid),dim))
	fine_grid_mesh = [fine_grid[[idx[j] for j in 1:dim]] for idx in cartesian_idxs_fine_grid]
	fine_grid_mat = collect(fine_grid')
	fine_grid_mesh_mat = reduce(hcat, fine_grid_mesh)
	fine_grid_obs = nothing
	
	if use_serialized
		fine_grid_obs_fname = Utils.find_most_recent_files(["fine_grid_obs"], readdir(img_prefix), "jld2")
		@load img_prefix*fine_grid_obs_fname[] fine_grid_obs
	else
		fine_grid_obs_fname = joinpath(img_prefix,"fine_grid_obs_$(now()).jld2")
		fine_grid_obs = map(_->zeros(size(cartesian_idxs_fine_grid)), eachindex(obs_interfaces))
		@progress for idx in CartesianIndices( (eachindex(fine_grid_mesh),eachindex(obs_interfaces)) )
			pt_idx, interface_idx = idx[1], idx[2]
			arr_idx = cartesian_idxs_fine_grid[pt_idx]
			interface = obs_interfaces[interface_idx]
			fine_grid_obs[interface_idx][arr_idx] = observe(interface, fine_grid_mesh[pt_idx])
		end
		@save fine_grid_obs_fname fine_grid_obs
	end
	for grid_obs in fine_grid_obs
		grid_obs .-= maximum(grid_obs)
	end
end;

# ╔═╡ 11a5299d-dad8-4007-9374-ed9bc2352276
begin
	N_pullback_1d = 9
	density_floor = 1e-7
	ref_distribution = product_distribution(fill(Uniform(),dim))
	
	fine_grid_pullback = range(0,1,length=N_pullback_1d)
	fine_grid_pullback_mesh = [fine_grid_pullback[[idx[j] for j in 1:length(params)]] for idx in CartesianIndices(ntuple(_->1:N_pullback_1d,dim))]
	fine_grid_pullback_mesh_mat = reduce(hcat, fine_grid_pullback_mesh)
	md"### Variables for transport maps"
end

# ╔═╡ 898059fd-fa4f-40c6-a2eb-8401608c6eda
begin
	reference_quad_points = Matrix{Float64}[]
	reference_quad_weights = Vector{Float64}[]
	reference_quad_evals = Vector{Float64}[]
	for j in 0:2
		files_j = joinpath(serial_prefix, string(j))
		pattern = r"^quad_evals_ALL"
		all_quads = filter(filename -> occursin(pattern, filename), readdir(files_j))
		# TODO CHOOSE MOST RECENT
		@load joinpath(files_j,all_quads[1]) all_evals
		all_evals_nested = all_evals # Alias
		# Each eval: (index, point, weight, eval)
		all_evals = Tuple{Int64, Vector{Float64}, Float64, Float64}[]
		for core_evals in all_evals_nested
			for cache in core_evals
				append!(all_evals, cache)
			end
		end
		points = reduce(hcat, t[2] for t in all_evals)
		weights = reduce(vcat, t[3] for t in all_evals)
		evals = reduce(vcat, t[4] for t in all_evals)
		push!(reference_quad_points, points)
		push!(reference_quad_weights, weights)
		push!(reference_quad_evals, evals)
	end
	function calculate_reverse_KL(trimap_pullback, ref_quad_pts, ref_quad_wts, model_evals, temper_param, obs_noise_var; trimap_zero_tol = 10eps(), target_zero_tol = 100eps(), verbose = false)
		N = length(ref_quad_wts)
		logpdf_trimap = similar(ref_quad_wts)
		logpdf!(logpdf_trimap, trimap_pullback, ref_quad_pts)
		logpdf_target = -temper_param*model_evals/(2*obs_noise_var)
		target_quad_wts = map(1:N) do i
			exp(logpdf_target[i]) * ref_quad_wts[i]
		end
		normalizing_const = sum(target_quad_wts)
		target_quad_wts ./= normalizing_const
		log_normalizing_const = log(normalizing_const)
		sum(1:N) do i
			if exp(logpdf_trimap[i]) < trimap_zero_tol
				verbose && @warn "Found point $(ref_quad_pts[:,i]) with trimap density $(exp(logpdf_trimap[i])) and target density $(exp(logpdf_target[i]-log_normalizing_const))"
				return exp(logpdf_target[i] - log_normalizing_const) < target_zero_tol ? 0. : Inf
			end
			(logpdf_target[i] - log_normalizing_const - logpdf_trimap[i])*target_quad_wts[i]
		end
	end
	md"### Add KL divergence capabilities"
end

# ╔═╡ 5df5085e-c8ed-4df6-8836-26c10cb0b74b
begin
	pullback_quads = Dict{Int,Matrix{Float64}}()
	pullback_samps = Dict{Int,Matrix{Float64}}()
	function pullback_samples(trimap, fidelity, level; N_samp_pullback=5_000, rng_sample=Xoshiro(204820))
		pullback_samp = Inverse(trimap, zeros(0, N_samp_pullback), rand(rng_sample, dim, N_samp_pullback))
		pullback_quad = Inverse(trimap, zeros(0, length(reference_quad_weights[fidelity])), reference_quad_points[fidelity])
		pullback_quads[level] = pullback_quad
		pullback_samps[level] = pullback_samp
		fig_pullback_samps = Utils.scattermat(pullback_samp, lims=(0.,1.), opacity=0.15, markersize=4)
		saveFigure("pullback$(level)_samps", fig_pullback_samps)
		fig_pullback_samps
	end
end

# ╔═╡ 2644a831-d7a3-4623-a1f0-3ea20b255b8a
optimizer = Utils.Nesterov()

# ╔═╡ c52f3969-8ff8-434c-a8f9-7d2a9718f059
begin
	my_theme = theme_latexfonts()
	update_theme!(my_theme, Colorbar=(;spinewidth=0,ticksvisible=false,ticklabelpad=5), Axis=(;rightspinevisible=false, topspinevisible=false))
	update_theme!(my_theme, backgroundcolor = (:white,0), fontsize=24, Axis=(backgroundcolor = (:white,0),titlesize=25, xlabelsize=23, ylabelsize=23, limits=(0.,1.,0.,1.)))
	Makie.set_theme!(my_theme)
end

# ╔═╡ fb212558-8694-4e7f-a136-3d9ebb0c30cf
function CreateMarginalDensityPlot(dim, grid_1d, marginals_1d, marginals_2d, name, img_prefix;
    title=nothing, hidedecorations=false, colorbar=false, linewidth=3, plot_type=:contourf, plot_kwargs...)
    plot_fcn = nothing
    if plot_type == :contourf
        plot_fcn = contourf!
    elseif plot_type == :heatmap
        plot_fcn = heatmap!
    else
        throw(ArgumentError("Unknown plot type $plot_type. Expected :contourf or :heatmap"))
    end
    fig = Figure(size=(600+50colorbar, 600))
    gl = fig[1,1] = GridLayout(default_colgap=5, default_rowgap=5)
    colorbar && (marginals_2d /= maximum(marginals_2d))
    colorrange = colorbar ? (minimum(marginals_2d), 1.) : Makie.automatic
    for j in 1:dim
        ax_1d_j = Axis(gl[j, j], xlabel=L"\theta_%$j", aspect=1.)
        lines!(ax_1d_j, grid_1d, marginals_1d[:, j]; linewidth)
        hidedecorations && hidedecorations!(ax_1d_j)
        for i in 1:j-1
            ax_2d_ij = Axis(gl[j, i], xlabel=L"\theta_%$i", ylabel=L"\theta_%$j", limits=(0, 1, 0, 1))
            contour_idx = ((j - 1) * (j - 2)) ÷ 2 + i
            plot_fcn(ax_2d_ij, grid_1d, grid_1d, marginals_2d[:, :, contour_idx]; plot_kwargs...)
            hidedecorations && hidedecorations!(ax_2d_ij)
        end
    end
    if !isnothing(title)
        Label(gl[0, :], title, fontsize=20)
    end
    if colorbar
        Colorbar(gl[1:end, dim+1]; colorrange)
    end
    save(joinpath(img_prefix, "$(name)_$(now()).pdf"), fig)
    fig
end


# ╔═╡ 7b0fc6f2-8590-4467-b584-3dc0bbfbab93
begin
	function create_quad_fig(pts, wts, level::Int)
		fig = Figure(size=(800,850))
		gl = fig[1,1] = GridLayout()
		pts_markersize = 20sqrt.(abs.(wts)/maximum(abs.(wts)))
		Utils.scattermat(pts, color=wts, add_hist=false, markersize = pts_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $ %$level $", gridlayout = gl)
		Colorbar(fig[1,2], colorrange=extrema(wts))
		saveFigure("quad$level", fig)
		fig
	end
	
	function create_norm_const_true(ref_weights, ref_evals, temper_beta, obs_noise)
		likelihood = exp.(-temper_beta*vec(ref_evals)/(2obs_noise))
		likelihood'vec(ref_weights)
	end
	
	function target_plot(dim, fine_grid, grid_obs, temper_beta, obs_noise, norm_const, level, img_prefix; hidedecorations=true, colorbar=true, kwargs...)
		dens = exp.(-temper_beta*grid_obs/(2obs_noise) .- log(norm_const))
		CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens)..., "density_evals_$level", img_prefix, title=L"True likelihood $\pi_%$level$"; hidedecorations, colorbar, kwargs...)
	end
	function target_plot(fidelity, temper_beta, level_label; kwargs...)
		norm_const = create_norm_const_true(reference_quad_weights[fidelity], reference_quad_evals[fidelity], temper_beta, obs_noise_var)
		target_plot(dim, fine_grid, fine_grid_obs[fidelity], temper_beta, obs_noise_var, norm_const, level_label, img_prefix; plot_type=:heatmap, kwargs...)
	end
	md"### Assorted figure utilities"
end

# ╔═╡ 71ea8ac0-5a61-4ec2-b100-02c71f87fe90
with_theme(my_theme, Axis=(;xlabel=L"x", ylabel=L"y", xticks=0:0.2:1, yticks=0:0.2:1, limits=(0.,1.,0.,1.), aspect=1.)) do
	sensor_data = Utils.read_file_to_matrix("true_soln_hi_res.dat")
	sensor_loc = Utils.read_file_to_matrix("true_soln_hi_res_grid.dat")
	T = size(sensor_data,2)
	t_idxs = [1, T÷2+1, T]
	px_size = 600
	fig = Figure(size=(2.8*px_size, px_size))
	gl = fig[1,1] = GridLayout()
	colorrange = [m(map(t->m(sensor_data[2:end,t]), t_idxs)) for m in (minimum, maximum)]
	gl_colorbars, ax_j = [], nothing
	for (col,t) in enumerate(t_idxs)
		gl_j = gl[1,col] = GridLayout()
		ax_j = Axis(gl_j[1,1], title=L"u(%$((t-1)/(T-1)),\,\mathbf{x})")
		hm = heatmap!(sensor_loc[:,1], sensor_loc[:,2], sensor_data[2:end,t])
		gl_cb_j = gl_j[1,2] = GridLayout()
		Colorbar(gl_cb_j[1,1], hm, tellheight=true)
		colgap!(gl_j, 15)
		push!(gl_colorbars, gl_cb_j)
	end
	colgap!(gl, 25)
	map(g->rowsize!(g, 1, size(ax_j.scene)[2]), gl_colorbars)
	resize_to_layout!(fig)
	saveFigure("solution_snapshots", fig)
	fig
end

# ╔═╡ af5db85a-deaf-44c7-9b4d-7c8a7d75d60d
begin
	rESS_discount = 0.80
	GLOBAL_MIN_R_ESS = 0.50
	temper_candidates = [1e-3, 1e-2, (0.1:0.025:1.0)...]
	temper_thresholds = [0., 0.5, 0.8, 1.0]
	function get_next_fidelity(prev_fidelity, prev_temper, temper_thresholds)
		prev_fidelity == length(temper_thresholds) && return length(temper_thresholds)
		prev_fidelity + (prev_temper >= temper_thresholds[prev_fidelity+1])
	end
	md"## Initialize parameters for adapting the inverse temperature ``\beta``"
end

# ╔═╡ d65d2bb9-8b05-493d-a98e-8c90767ac26e
begin
	function thin_quad(pts, wts, max_wt)
		while any(>(max_wt), wts)
			keep_idx = wts .< max_wt
			pts, wts = pts[:,keep_idx], wts[keep_idx]
			wts ./= sum(wts)
		end
		return pts, wts
	end
	function find_beta(dim, obs_noise_var, biasing_dist, eval_dict, start_temper, temper_candidates, min_rESS, max_temper; min_rESS_global=GLOBAL_MIN_R_ESS, reject_thresh=1e-5, max_wt=Inf)
		min_rESS = max(min_rESS, min_rESS_global)
		@assert start_temper <= 1.
		tmp_pts, tmp_wts = thin_quad(Utils.multiple_importance_sampling(dim, start_temper, obs_noise_var, biasing_dist, eval_dict)...,max_wt)
		rESS = 1 / (length(tmp_wts)*sum(abs2,tmp_wts))
		start_temper >= 1.0 && return start_temper, tmp_pts, tmp_wts, rESS
		if rESS < min_rESS
			@warn "Starting temper param $start_temper has rESS < min_rESS, $rESS < $min_rESS"
		end
		pts, wts = tmp_pts, tmp_wts
		tmp_rESS = rESS
		srt_candidates = sort(temper_candidates[temper_candidates .> start_temper])
		temper_idx, temper = 1, start_temper
		while tmp_rESS > min_rESS && temper_idx <= length(srt_candidates)
			temper = srt_candidates[temper_idx]
			tmp_pts, tmp_wts = thin_quad(Utils.multiple_importance_sampling(dim, temper, obs_noise_var, biasing_dist, eval_dict)...,max_wt)
			tmp_rESS = 1 / (length(tmp_wts)*sum(abs2,tmp_wts))
			tmp_rESS < min_rESS && break
			pts, wts, rESS = tmp_pts, tmp_wts, tmp_rESS
			temper_idx += 1
		end
		return min(temper, max_temper), pts, wts, rESS
	end
end

# ╔═╡ 06db06c0-ff82-4f67-8621-f40ecada6717
target_plot(1, 1., 0)

# ╔═╡ 379888b9-ea65-4b36-ae75-811a622bc573
target_plot(2, 1., 1)

# ╔═╡ ce2c4fa9-76fb-4820-b867-35ac98c20b4c
target_plot(3, 1., 2)

# ╔═╡ 175502af-5183-4ef3-b63b-47dc51be96f7
begin
	biasing_dists = [Distribution[] for _ in eachindex(obs_interfaces)] 
	eval_dicts = [Utils.pde_eval_dict_T[] for _ in eachindex(obs_interfaces)]
end

# ╔═╡ ac267cda-a9f8-4a1b-8526-0115a18d534c
begin
	fidelity0 = 1
	empty!(biasing_dists[fidelity0])
	empty!(eval_dicts[fidelity0])
	
	N_eval0 = 75
	rng0 = Xoshiro(204820152)
	pts0 = Utils.qmc_points(rng0, dim, N_eval0)
	pde_eval_dict0 = Utils.pde_eval_dict_T()
	@progress for j in axes(pts0,2)
		pde_eval = observe(obs_interfaces[fidelity0], pts0[:,j])
		pde_eval_dict0[pts0[:,j]] = (pde_eval,0.)
	end
	push!(biasing_dists[fidelity0], ref_distribution)
	push!(eval_dicts[fidelity0], pde_eval_dict0)
end

# ╔═╡ a027b6f9-99f3-46ef-a4f6-b023151b2034
begin
	temper_beta0, pts0_final, wts0_final, rESS0 = find_beta(dim, obs_noise_var, biasing_dists[fidelity0], eval_dicts[fidelity0], 0., temper_candidates, rESS_discount, temper_thresholds[fidelity0+1])
	@info "Level 0: $(length(wts0_final)) total evaluations, inv. temp $temper_beta0"
end

# ╔═╡ 8910481c-c767-426b-a2ae-723be0b1bb97
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ 52124005-c74a-47f9-9f52-c55ca8f52da5
begin
	total_order_0 = 3
	L2_0 = 1e-3
	maxiters_0 = 1_000
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=maxiters_0, solver=optimizer, L2_penalty=Returns(L2_0), serialize_prefix=serialize_prefix_0)
end

# ╔═╡ 67f01c1c-0d21-43fa-a496-ce2f28a4961a
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution);

# ╔═╡ e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
begin
	pullback_logpdf0 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf0, pullback_trimap0, fine_grid_pullback_mesh_mat)
	pullback_logpdf0 = reshape(pullback_logpdf0, ntuple(_->length(fine_grid_pullback), dim))

	marginals_1d_pullback0, marginals_2d_pullback0 = Utils.get_all_marginal_densities(exp.(pullback_logpdf0))
end

# ╔═╡ 07390648-cfa1-4605-8c83-afdf44eb77f0
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback0, marginals_2d_pullback0, "pullback_evals0", img_prefix, title=L"S^\sharp_0\eta", hidedecorations=true)

# ╔═╡ ab90d04f-2129-484e-9579-1d9a670862ed
target_plot(fidelity0, temper_beta0, 0)

# ╔═╡ 94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
# begin
# 	kl_0_to_end = calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_0^\sharp\eta\|\pi_6) = %$kl_0_to_end"
# end

# ╔═╡ bd176b0f-2ad0-48db-b64e-7297492de0dc
pullback_samples(trimap0, fidelity0, 0)

# ╔═╡ 72c5fbc9-3305-48d3-b534-f99a4fa8e05b
begin
	fidelity1 = get_next_fidelity(fidelity0, temper_beta0, temper_thresholds)
	while length(biasing_dists[fidelity1]) > 0 && biasing_dists[fidelity1][end] === pullback_trimap0
		pop!(biasing_dists[fidelity1])
		pop!(eval_dicts[fidelity1])
	end
	N_eval1 = 75
	rng1 = copy(rng0)
	pts1_ref = Utils.qmc_points(rng1, dim, N_eval1)
	pts1_targ = Inverse(trimap0, zeros(0,N_eval1), pts1_ref)
	logpdf_pts1 = zeros(N_eval1)
	logpdf!(logpdf_pts1, pullback_trimap0, pts1_targ)
	pde_eval_dict1 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval1
		pde_eval = observe(obs_interfaces[fidelity1],pts1_targ[:,j])
		pde_eval_dict1[pts1_targ[:,j]] = (pde_eval,logpdf_pts1[j])
	end
	push!(biasing_dists[fidelity1], pullback_trimap0)
	push!(eval_dicts[fidelity1], pde_eval_dict1)
end

# ╔═╡ 3a0e9c99-85c6-42dc-ab19-553ba47f0ed4
begin
	temper_beta1, pts1_final, wts1_final, rESS1 = find_beta(dim, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1], temper_beta0, temper_candidates, rESS_discount*rESS0, temper_thresholds[fidelity1+1])
	@info "Level 1: fidelity $fidelity1, total evaluations $(length(wts1_final)), inv. temp $temper_beta1"
end

# ╔═╡ a83dfaa0-3f6c-4129-9d93-f201d7ac947f
# begin
# 	N_samp_pullback0 = 5000
# 	sample_pullback0 = Inverse(trimap0, zeros(0, N_samp_pullback0), rand(Xoshiro(204828), dim, N_samp_pullback0))
# 	pullback_quad0 = Inverse(trimap0, zeros(0, length(reference_quad_weights[fidelity0])), reference_quad_points[fidelity0])
# 	pullback_quads[0] = pullback_quad0
# end

# ╔═╡ c273ad21-8d9d-4363-bb81-f8317132dc82
# Utils.scattermat(sample_pullback0, lims=(0.,1.), opacity=0.2)

# ╔═╡ d3f8b91d-2cf0-4a5e-b28b-aefd456e4eca
# begin
# 	temper_beta1 = temper_beta0
# 	pts1_final, wts1_final = Utils.multiple_importance_sampling(dim, temper_beta1, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1])
# 	@info "Level 1: $(length(wts1_final)) total evaluations"
# end

# ╔═╡ 6cba3b0c-03da-4923-ae12-8f81b777de09
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity1], eval_dicts[fidelity1])
# 	__rESS = 1/(N_eval1*sum(abs2,__tmpwts))
# 	@info "" beta __rESS
# end

# ╔═╡ 9a9b30e7-e671-4c7d-b49e-f03b45207393
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ ca85129d-b642-4615-ab48-63c183733fa2
begin
	total_order_1 = 5
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	L2_1 = 1e-3
	maxiters_1 = 1_000
	trimap1 = nothing
	if fidelity1 == fidelity0
		trimap1,_ = Utils.TrainTransport_UniformRef(total_order_1, pts1_final, wts1_final, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=maxiters_1, solver=optimizer, L2_penalty=Returns(L2_1), serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ 70d965db-90a7-48a2-a4a9-312e8255eb18
begin
	trimap1_comp = nothing
	if fidelity1 == fidelity0
		trimap1_comp = trimap1
	else
		trimap1_comp = ComposedMap([trimap1, trimap0_comp])
	end
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1"
end

# ╔═╡ 1e14bdd4-bb10-42c4-8c5c-101edbe001fe
begin
	pullback_logpdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
	pullback_logpdf1 = reshape(pullback_logpdf1, ntuple(_->length(fine_grid_pullback), dim))

	marginals_1d_pullback1, marginals_2d_pullback1 = Utils.get_all_marginal_densities(exp.(pullback_logpdf1))
end;

# ╔═╡ 3d8dc5fe-1829-46db-9217-18ca44bbd186
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback1, marginals_2d_pullback1, "pullback_evals1", img_prefix, title=L"S_1\eta", hidedecorations=true)

# ╔═╡ 513cfda0-4736-4428-96ab-6bb326e6beee
target_plot(fidelity1, temper_beta1, 1)

# ╔═╡ 26beb364-5048-4780-831c-bb058ab5cdd1
# begin
# 	kl_1_to_end = calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_6) = %$kl_1_to_end"
# end

# ╔═╡ da4dc58d-3e6e-4b2c-a889-a446d4327cf8
pullback_samples(trimap1_comp, fidelity1, 1)

# ╔═╡ 5bb4379d-7167-4953-b837-43e5464d02a8
begin
	fidelity2 = get_next_fidelity(fidelity1, temper_beta1, temper_thresholds)
	while length(biasing_dists[fidelity2]) > 0 && biasing_dists[fidelity2][end] === pullback_trimap1
		pop!(biasing_dists[fidelity2])
		pop!(eval_dicts[fidelity2])
	end
	N_eval2 = 75
	rng2 = copy(rng1)
	pts2_ref = Utils.qmc_points(rng2, dim, N_eval2)
	pts2_targ = Inverse(trimap1_comp, zeros(0,N_eval2), pts2_ref)
	logpdf_pts2 = zeros(N_eval2)
	logpdf!(logpdf_pts2, pullback_trimap1, pts2_targ)
	pde_eval_dict2 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval2
		pde_eval = observe(obs_interfaces[fidelity2],pts2_targ[:,j])
		pde_eval_dict2[pts2_targ[:,j]] = (pde_eval,logpdf_pts2[j])
	end
	push!(biasing_dists[fidelity2], pullback_trimap1)
	push!(eval_dicts[fidelity2], pde_eval_dict2)
end

# ╔═╡ b5c7b1db-9e2a-414e-9385-2a60669fbea9
begin
	temper_beta2, pts2_final, wts2_final, rESS2 = find_beta(dim, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2], temper_beta1, temper_candidates, rESS_discount*rESS1, temper_thresholds[fidelity2+1])
	@info "Level 2: fidelity $fidelity2, total evaluations $(length(wts2_final)), inv. temp $temper_beta2, rESS $rESS2"
end

# ╔═╡ c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ 06dea2c7-f47a-4205-8956-9bdbaf45b2ca
begin
	total_order_2 = 4
	maxiters_2 = 1_000
	L2_2 = 1e-3
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	
	if fidelity2 == fidelity1
		trimap2,_ = Utils.TrainTransport_UniformRef(total_order_2, pts2_final, wts2_final, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1, maxiters=maxiters_2, solver=optimizer, L2_penalty=Returns(L2_2), serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ 4c29437a-ce14-4c4f-8aa2-63b1010d24ed
begin
	trimap2_comp = nothing
	if fidelity2 == fidelity1
		trimap2_comp = trimap2
	else
		trimap2_comp = ComposedMap([trimap2, trimap1_comp])
	end
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ 64cd9031-cf69-423e-b16e-6af8fbfbeb70
Int(numCoeffs(trimap2)), length(wts2_final)

# ╔═╡ fc8df1a3-0383-4979-89b8-8dd79c5272be
begin
	pullback_logpdf2 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf2, pullback_trimap2, fine_grid_pullback_mesh_mat)
	pullback_logpdf2 = reshape(pullback_logpdf2, ntuple(Returns(N_pullback_1d), dim))
	marginals_1d_pullback2, marginals_2d_pullback2 = Utils.get_all_marginal_densities(exp.(pullback_logpdf2))
end

# ╔═╡ 15bdf595-4d90-4f9a-8646-33c48c969138
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_evals2", img_prefix, title=L"\overline{S}^\sharp_2\eta", hidedecorations=true)

# ╔═╡ 74d6d989-e07a-4bdb-bf40-7f8e47b634fe
target_plot(fidelity2, temper_beta2, 2)

# ╔═╡ 2db5c949-d693-4893-8eef-d943472423b4
pullback_samples(trimap2_comp, fidelity2, 2)

# ╔═╡ 6430fa22-c362-4327-a50b-fe7cf32cdce8
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	rESS_prev = 1/(length(wts1_final)*sum(abs2,wts2_final))
# 	@info "" beta __rESS/rESS_prev
# end

# ╔═╡ 5d0f90ba-268e-4691-9146-2ba87313341c
# begin
# 	temper_beta2 = temper_beta1
# 	pts2_final, wts2_final = Utils.multiple_importance_sampling(dim, temper_beta2, obs_noise_var, biasing_dists[fidelity2], eval_dicts[fidelity2])
# end

# ╔═╡ 6f89efd6-eb60-4c55-a680-c62917ba4a90
# begin
# 	kl_2_to_end = calculate_reverse_KL(pullback_trimap2, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(S_2^\sharp\eta\|\pi_6) = %$kl_2_to_end"
# end

# ╔═╡ 08968bd6-8226-4d8e-bbb9-3fbac446175e
# begin
# 	N_pullback2 = 5000
# 	pullback_samps2 = Inverse(trimap2_comp, zeros(0,N_pullback2), rand(Xoshiro(280248), dim, N_pullback2))
# 	pullback_quad2 = Inverse(trimap2_comp, zeros(0, length(reference_quad_weights[fidelity2])), reference_quad_points[fidelity2])
# 	pullback_quads[2] = pullback_quad2
# end

# ╔═╡ f5df0f99-9bfe-4ad5-b03c-b8ac220a6ed6
# Utils.scattermat(pullback_samps2, opacity=0.2, markersize=4, lims=(0.,1.))

# ╔═╡ 554f6b74-c564-4020-92bc-fdf5b96d9d9f
begin
	fidelity3 = get_next_fidelity(fidelity2, temper_beta2, temper_thresholds)
	while length(biasing_dists[fidelity3]) > 0 && biasing_dists[fidelity3][end] === pullback_trimap2
		pop!(biasing_dists[fidelity3])
		pop!(eval_dicts[fidelity3])
	end
	N_eval3 = 75
	rng3 = copy(rng2)
	pts3_ref = Utils.qmc_points(rng3, dim, N_eval3)
	pts3_targ = Inverse(trimap2_comp, zeros(0,N_eval3), pts3_ref)
	logpdf_pts3 = zeros(N_eval3)
	logpdf!(logpdf_pts3, pullback_trimap2, pts3_targ)
	pde_eval_dict3 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval3
		pde_eval = observe(obs_interfaces[fidelity3],pts3_targ[:,j])
		pde_eval_dict3[pts3_targ[:,j]] = (pde_eval,logpdf_pts3[j])
	end
	push!(biasing_dists[fidelity3], pullback_trimap2)
	push!(eval_dicts[fidelity3], pde_eval_dict3)
end

# ╔═╡ 2b2954e4-e6a0-46ad-ba0e-c66a2fe4bd31
begin
	temper_beta3, pts3_final, wts3_final, rESS3 = find_beta(dim, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3], temper_beta2, temper_candidates, rESS_discount*rESS2, temper_thresholds[fidelity3+1])
	@info "Level 3: fidelity $fidelity3, total evaluations $(length(wts3_final)), inv. temp $temper_beta3, rESS $rESS3"
end

# ╔═╡ 372d3efe-41e5-4799-96aa-0c8b92f624e1
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ 9d970a78-3593-4c27-af6d-3fcc7a91ca63
begin
	total_order_3 = 5
	L2_3 = 1e-3
	maxiters_3 = 1000
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	
	if fidelity3 == fidelity2
		trimap3,_ = Utils.TrainTransport_UniformRef(total_order_3, pts3_final, wts3_final, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=maxiters_3, solver=optimizer, L2_penalty=Returns(L2_3), serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 367e0455-666c-4e1d-b7b9-1bff5bd594df
begin
	trimap3_comp = nothing
	if fidelity3 == fidelity2
		trimap3_comp = trimap3
	else
		trimap3_comp = ComposedMap([trimap3, trimap2_comp])
	end
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_4"
end

# ╔═╡ 5ba922c8-2d98-42be-8b8d-0078451859df
begin
	pullback_logpdf3 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf3, pullback_trimap3, fine_grid_pullback_mesh_mat)
	pullback_logpdf3 = reshape(pullback_logpdf3, ntuple(Returns(N_pullback_1d), dim))
	marginals_1d_pullback3, marginals_2d_pullback3 = Utils.get_all_marginal_densities(exp.(pullback_logpdf3))
end

# ╔═╡ e13c3ed4-03cf-49a7-8b46-5485b05ef82d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_evals3", img_prefix, title=L"\overline{S}^\sharp_3\eta", hidedecorations=true)

# ╔═╡ d8881047-8adf-4dc8-9f45-65668711a08c
target_plot(fidelity3, temper_beta3, 3)

# ╔═╡ 58849336-1ec1-4085-9cf7-fdcd3b9563ed
pullback_samples(trimap3_comp, fidelity3, 3)

# ╔═╡ ba6bd178-cdee-4ead-a8c2-b38b88edbd0e
# begin
# 	temper_beta3 = 0.55
# 	pts3_final, wts3_final = Utils.multiple_importance_sampling(dim, temper_beta3, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3])
# 	@info "Total evaluations, step 3: $(length(wts3_final))"
# end

# ╔═╡ 006384ce-1e34-4bc0-96e4-f6b9e16e8bed
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity3], eval_dicts[fidelity3])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	@info "" beta __rESS sum(__tmpwts)
# end

# ╔═╡ 91e6271f-23a1-4885-bc9e-8e3b1285e869
# begin
# 	kl_3_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_6) = %$kl_3_to_end"
# end

# ╔═╡ b2b5050b-6414-48cf-9cd2-4ee3971a17d8
begin
	fidelity4 = get_next_fidelity(fidelity3, temper_beta3, temper_thresholds)
	if fidelity4 != fidelity3
		empty!(biasing_dists[fidelity4])
		empty!(eval_dicts[fidelity4])
	end
	while length(biasing_dists[fidelity4]) > 0 && biasing_dists[fidelity4][end] === pullback_trimap3
		pop!(biasing_dists[fidelity4])
		pop!(eval_dicts[fidelity4])
	end
	N_eval4 = 75
	rng4 = copy(rng3)
	pts4_ref = Utils.qmc_points(rng4, dim, N_eval4)
	pts4_targ = Inverse(trimap3_comp, zeros(0,N_eval4), pts4_ref)
	logpdf_pts4 = zeros(N_eval4)
	logpdf!(logpdf_pts4, pullback_trimap3, pts4_targ)
	pde_eval_dict4 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval4
		pde_eval = observe(obs_interfaces[fidelity4],pts4_targ[:,j])
		pde_eval_dict4[pts4_targ[:,j]] = (pde_eval,logpdf_pts4[j])
	end
	push!(biasing_dists[fidelity4], pullback_trimap3)
	push!(eval_dicts[fidelity4], pde_eval_dict4)
end

# ╔═╡ 75e33828-aeb2-49bb-8893-d8f5ee0d3ecd
begin
	temper_beta4, pts4_final, wts4_final, rESS4 = find_beta(dim, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4], temper_beta3, temper_candidates, rESS_discount*rESS3, temper_thresholds[fidelity4+1])
	@info "Level 4: fidelity $fidelity4, total evaluations $(length(wts4_final)), inv. temp $temper_beta4, rESS $rESS4"
end

# ╔═╡ 5cb2cd8e-68b9-455f-a260-870c4b9febb6
create_quad_fig(pts4_final, wts4_final, 4)

# ╔═╡ 3d62c797-da94-4c89-aac0-c8833e27825a
begin
	total_order_4 = 3
	L2_4 = 1e-3
	maxiters_4 = 1000
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	
	if fidelity4 == fidelity3
		trimap4,_ = Utils.TrainTransport_UniformRef(total_order_4, pts4_final, wts4_final, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
	else
		trimap4,_ = Utils.TrainTransport_UniformPullbackRef(total_order_4, pts4_final, wts4_final, trimap3_comp, maxiters=maxiters_4, solver=optimizer, L2_penalty=Returns(L2_4), serialize_prefix=serialize_prefix_4)
	end
end

# ╔═╡ 2e2cda05-7323-4e90-9cb0-7f742006e459
begin
	trimap4_comp = nothing
	if fidelity4 == fidelity3
		trimap4_comp = trimap4
	else
		trimap4_comp = ComposedMap([trimap4, trimap3_comp])
	end
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Now we create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ 124792a4-d6f1-4ddb-98d1-c970affdb126
begin
	pullback_logpdf4 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf4, pullback_trimap4, fine_grid_pullback_mesh_mat)
	pullback_logpdf4 = reshape(pullback_logpdf4, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback4, marginals_2d_pullback4 = Utils.get_all_marginal_densities(exp.(pullback_logpdf4))
end

# ╔═╡ 4c690818-98eb-4253-a0f1-69065c7962e6
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback4, marginals_2d_pullback4, "pullback_evals4", img_prefix, title=L"\overline{S}^\sharp_4\eta", hidedecorations=true)

# ╔═╡ eab00444-53e7-4aca-8292-3594a63666db
target_plot(fidelity4, temper_beta4, 4)

# ╔═╡ 0db43618-5483-48ba-bea1-33e84448667e
pullback_samples(trimap4_comp, fidelity4, 4)

# ╔═╡ 19e13438-1c41-4aef-b2f1-15fe9b18b4bf
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	@info "" beta __rESS
# end

# ╔═╡ a4710459-8cae-442c-8023-1ecc38ee077d
# begin
# 	temper_beta4 = 0.8
# 	pts4_final, wts4_final = Utils.multiple_importance_sampling(dim, temper_beta4, obs_noise_var, biasing_dists[fidelity4], eval_dicts[fidelity4])
# 	@info "Total evaluations, step 4: $(length(wts4_final))"
# end

# ╔═╡ 1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
# begin
# 	kl_4_to_end = calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_6) = %$kl_4_to_end"
# end

# ╔═╡ 2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
begin
	fidelity5 = get_next_fidelity(fidelity4, temper_beta4, temper_thresholds)
	while length(biasing_dists[fidelity5]) > 0 && biasing_dists[fidelity5][end] === pullback_trimap4
		pop!(biasing_dists[fidelity5])
		pop!(eval_dicts[fidelity5])
	end
	N_eval5 = 75
	rng5 = copy(rng4)
	pts5_ref = Utils.qmc_points(rng5, dim, N_eval5)
	pts5_targ = Inverse(trimap4_comp, zeros(0,N_eval5), pts5_ref)
	logpdf_pts5 = zeros(N_eval5)
	logpdf!(logpdf_pts5, pullback_trimap4, pts5_targ)
	pde_eval_dict5 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval5
		pde_eval = observe(obs_interfaces[fidelity5],pts5_targ[:,j])
		pde_eval_dict5[pts5_targ[:,j]] = (pde_eval,logpdf_pts5[j])
	end
	push!(biasing_dists[fidelity5], pullback_trimap4)
	push!(eval_dicts[fidelity5], pde_eval_dict5)
end

# ╔═╡ d0fd14cd-332c-4456-b1b0-212e399d4638
begin
	temper_beta5, pts5_final, wts5_final, rESS5 = find_beta(dim, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5], temper_beta4, temper_candidates, rESS_discount*rESS4, temper_thresholds[fidelity5+1])
	@info "Level 5: Fidelity $fidelity5, total evaluations $(length(wts5_final)), inv. temp $temper_beta5, rESS $rESS5"
end

# ╔═╡ 8325042d-c5fd-46df-9118-cc600b6aa8db
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	@info "" beta __rESS
# end

# ╔═╡ 8e46a10f-e193-4d84-87b8-5037bced98e6
# begin
# 	temper_beta5 = 0.85
# 	pts5_final, wts5_final = Utils.multiple_importance_sampling(dim, temper_beta5, obs_noise_var, biasing_dists[fidelity5], eval_dicts[fidelity5])
# 	@info "Total evaluations, step 5: $(length(wts5_final))"
# end

# ╔═╡ c0accf21-63bb-4e78-8998-8aca6ad87eca
create_quad_fig(pts5_final, wts5_final, 5)

# ╔═╡ bf9b8786-2ef2-4b7e-97b2-27922a5c2578
begin
	total_order_5 = 5
	L2_5 = 1e-3
	maxiters_5 = 1_000
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if fidelity5 == fidelity4
		trimap5,_ = Utils.TrainTransport_UniformRef(total_order_5, pts5_final, wts5_final, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_final, wts5_final, trimap4_comp, maxiters=maxiters_5, solver=optimizer, L2_penalty=Returns(L2_5), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ 7a11d5bb-ec5d-4a43-9ac2-38859f3b71fd
length(wts5_final), Int(numCoeffs(trimap5))

# ╔═╡ f1a09fd3-1005-4108-8458-9c3085f99a57
begin
	trimap5_comp = nothing
	if fidelity5 == fidelity4
		trimap5_comp = trimap5
	else
		trimap5_comp = ComposedMap([trimap5, trimap4_comp])
	end
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Now we create $\overline{S}_5$"
end

# ╔═╡ a8eccd02-4573-4a57-aff4-172d29018c27
begin
	pullback_logpdf5 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf5, pullback_trimap5, fine_grid_pullback_mesh_mat)
	pullback_logpdf5 = reshape(pullback_logpdf5, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback5, marginals_2d_pullback5 = Utils.get_all_marginal_densities(exp.(pullback_logpdf5))
end

# ╔═╡ abad2a4d-5603-449b-8d15-0f8c60438c4d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback5, marginals_2d_pullback5, "pullback_evals5", img_prefix, title=L"\overline{S}^\sharp_5\eta", hidedecorations=true)

# ╔═╡ cbf82fe9-e1d5-4aea-9136-73756395c336
target_plot(fidelity5, temper_beta5, 5)

# ╔═╡ b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
# begin
# 	kl_5_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_6) = %$kl_5_to_end"
# end

# ╔═╡ ee62006e-3b5e-4fa6-90ad-842dcfc90717
pullback_samples(trimap5_comp, fidelity5, 5)

# ╔═╡ 025c6e16-1879-4457-a0de-e0cf5b969bc8
begin
	fidelity6 = get_next_fidelity(fidelity5, temper_beta5, temper_thresholds)
	while length(biasing_dists[fidelity6]) > 0 && biasing_dists[fidelity6][end] === pullback_trimap5
		pop!(biasing_dists[fidelity6])
		pop!(eval_dicts[fidelity6])
	end
	N_eval6 = 75
	rng6 = copy(rng5)
	pts6_ref = Utils.qmc_points(rng6, dim, N_eval6)
	pts6_targ = Inverse(trimap5_comp, zeros(0,N_eval6), pts6_ref)
	logpdf_pts6 = zeros(N_eval6)
	logpdf!(logpdf_pts6, pullback_trimap5, pts6_targ)
	pde_eval_dict6 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval6
		pde_eval = observe(obs_interfaces[fidelity6],pts6_targ[:,j])
		pde_eval_dict6[pts6_targ[:,j]] = (pde_eval,logpdf_pts6[j])
	end
	push!(biasing_dists[fidelity6], pullback_trimap5)
	push!(eval_dicts[fidelity6], pde_eval_dict6)
end

# ╔═╡ bd24d26f-edad-4d31-953e-c44b09fc563d
begin
	temper_beta6, pts6_final, wts6_final, rESS6 = find_beta(dim, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6], temper_beta5, temper_candidates, rESS_discount*rESS5, temper_thresholds[fidelity6+1])
	@info "Level 6: fidelity $fidelity6, $(length(wts6_final)) total evaluations, inv. temp $temper_beta6, rESS $rESS6"
end

# ╔═╡ 69404ac8-7a36-4351-84de-7cd194c40770
# for beta in 0:0.05:1
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	@info "" beta __rESS
# end

# ╔═╡ 735133f0-61a6-45ab-9e72-66f9ee97c442
# begin
# 	temper_beta6 = 1.00
# 	pts6_final, wts6_final = Utils.multiple_importance_sampling(dim, temper_beta6, obs_noise_var, biasing_dists[fidelity6], eval_dicts[fidelity6])
# 	@info "Total evaluations, step 6: $(length(wts6_final))"
# end

# ╔═╡ f0218058-d1a4-4b70-b1dd-0aa0375bf47c
create_quad_fig(pts6_final, wts6_final, 6)

# ╔═╡ 1c29244f-b0dc-4278-98c3-08ab03b02130
# begin
# 	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
# 	integral_fcn6 = create_integral_fcn(temper_beta6, obs_interfaces[3], trimap5_comp, pullback_trimap5)
	
# 	pts6 = Utils.qmc_points(rng, dim, N_eval6)
# 	eval_dict6 = Dict{Vector{Float64},Float64}()
# 	@progress for j in axes(pts6,2)
# 		eval_dict6[pts6[:,j]] = integral_fcn6(pts6[:,j])
# 	end
	
# 	wts6_final = [eval_dict6[pts6[:,j]] for j in axes(pts6,2)]
# 	wts6_final ./= sum(wts6_final)
# 	pts6_final = Inverse(trimap5_comp, zeros(0, N_eval6), pts6)
	
# 	@info "Level 6 total evaluations: $(length(eval_dict6))"
# end

# ╔═╡ 7b21a62a-b0c9-4fd5-9fab-4a4b20dd2c30
begin
	total_order_6 = 7
	L2_6 = 1e-3
	maxiters_6 = 1000
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	if fidelity6 == fidelity5
		trimap6,_ = Utils.TrainTransport_UniformRef(total_order_6, pts6_final, wts6_final, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
	else
		trimap6,_ = Utils.TrainTransport_UniformPullbackRef(total_order_6, pts6_final, wts6_final, trimap5_comp, maxiters=maxiters_6, solver=optimizer, L2_penalty=Returns(L2_6), serialize_prefix=serialize_prefix_6)
	end
end

# ╔═╡ 61e98f1b-0068-46d4-a804-253eb6625009
begin
	trimap6_comp = nothing
	if fidelity6 == fidelity5
		trimap6_comp = trimap6
	else
		trimap6_comp = ComposedMap([trimap6, trimap5_comp])
	end
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Now we create $\overline{S}_6$"
end

# ╔═╡ 21091000-6167-4488-a6c1-866435daa91e
begin
	pullback_logpdf6 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf6, pullback_trimap6, fine_grid_pullback_mesh_mat)
	pullback_logpdf6 = reshape(pullback_logpdf6, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback6, marginals_2d_pullback6 = Utils.get_all_marginal_densities(exp.(pullback_logpdf6))
end

# ╔═╡ e1840887-3764-465a-90cb-f3cc81f18808
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback6, marginals_2d_pullback6, "pullback_evals6", img_prefix, title=L"\overline{S}^\sharp_6\eta", hidedecorations=true)

# ╔═╡ a138715c-1821-4864-b350-7cd1465a47ae
target_plot(fidelity6, temper_beta6, 6)

# ╔═╡ c0d863ba-68db-443a-8970-556cc7b6374a
# begin
# 	kl_6_to_end = calculate_reverse_KL(pullback_trimap6, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_M) = %$kl_6_to_end"
# end

# ╔═╡ 280e278d-5ff2-4bd7-abc8-a501cb298667
pullback_samples(trimap6_comp, fidelity6, 6)

# ╔═╡ e7cb5f4d-7a35-4910-8a17-5fa868e63ce6
begin
	fidelity7 = get_next_fidelity(fidelity6, temper_beta6, temper_thresholds)
	while length(biasing_dists[fidelity7]) > 0 && biasing_dists[fidelity7][end] === pullback_trimap6
		pop!(biasing_dists[fidelity7])
		pop!(eval_dicts[fidelity7])
	end
	N_eval7 = 75
	rng7 = copy(rng6)
	pts7_ref = Utils.qmc_points(rng7, dim, N_eval7)
	pts7_targ = Inverse(trimap6_comp, zeros(0,N_eval7), pts7_ref)
	logpdf_pts7 = zeros(N_eval7)
	logpdf!(logpdf_pts7, pullback_trimap6, pts7_targ)
	pde_eval_dict7 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval7
		pde_eval = observe(obs_interfaces[fidelity7],pts7_targ[:,j])
		pde_eval_dict7[pts7_targ[:,j]] = (pde_eval,logpdf_pts7[j])
	end
	push!(biasing_dists[fidelity7], pullback_trimap6)
	push!(eval_dicts[fidelity7], pde_eval_dict7)
end

# ╔═╡ 28d8580b-9a26-473f-b90a-d99b7f6e5fa1
begin
	temper_beta7, pts7_final, wts7_final, rESS7 = find_beta(dim, obs_noise_var, biasing_dists[fidelity7], eval_dicts[fidelity7], temper_beta6, temper_candidates, rESS_discount*rESS6, temper_thresholds[fidelity7+1])
	@info "Level 7: fidelity $fidelity7, total evaluations $(length(wts7_final)), inv. temp $temper_beta7, rESS $rESS7"
end

# ╔═╡ 8480f753-1a8d-4663-b6b3-e13ff0e8c48f
# for beta in 1.:0.05:1.
# 	_, __tmpwts = Utils.multiple_importance_sampling(dim, beta, obs_noise_var, biasing_dists[fidelity7], eval_dicts[fidelity7])
# 	__rESS = 1/(length(__tmpwts)*sum(abs2,__tmpwts))
# 	rESS_prev = 1/(length(wts1_final)*sum(abs2,wts6_final))
# 	@info "" beta __rESS/rESS_prev
# end

# ╔═╡ e67982f5-4007-453d-a619-8ca125de303e
# begin
# 	temper_beta7 = 1.0
# 	pts7_final, wts7_final = Utils.multiple_importance_sampling(dim, temper_beta7, obs_noise_var, biasing_dists[fidelity7], eval_dicts[fidelity7])
# 	@info "Total evaluations, step 7: $(length(wts7_final))"
# end

# ╔═╡ 83d3aac7-1d1b-4936-9548-92b1fae16bd8
create_quad_fig(pts7_final, wts7_final, 7)

# ╔═╡ 4d2f3729-9d38-486a-8ce5-b7a301b1aa67
begin
	total_order_7 = 7
	L2_7 = 1e-3
	maxiters_7 = 1000
	serialize_prefix_7 = joinpath(img_prefix, "serial/7/")
	
	if fidelity7 == fidelity6
		trimap7,_ = Utils.TrainTransport_UniformRef(total_order_7, pts7_final, wts7_final, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
	else
		trimap7,_ = Utils.TrainTransport_UniformPullbackRef(total_order_7, pts7_final, wts7_final, trimap6_comp, maxiters=maxiters_7, solver=optimizer, L2_penalty=Returns(L2_7), serialize_prefix=serialize_prefix_7)
	end
end

# ╔═╡ 0119441a-c37c-490a-a565-dcbf940c4ce3
Int(numCoeffs(trimap7)), length(wts7_final)

# ╔═╡ 5b1a9a1f-2bc2-4262-8b16-946b08023938
begin
	trimap7_comp = nothing
	if fidelity7 == fidelity6
		trimap7_comp = trimap7
	else
		trimap7_comp = ComposedMap([trimap7, trimap6_comp])
	end
	pullback_trimap7 = Utils.PullbackDistribution(trimap7_comp, ref_distribution)
	md"Now we create $\overline{S}_7$"
end

# ╔═╡ 18330db4-ea04-42ff-85ac-2dc8d397c90c
begin
	pullback_logpdf7 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf7, pullback_trimap7, fine_grid_pullback_mesh_mat)
	pullback_logpdf7 = reshape(pullback_logpdf7, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback7, marginals_2d_pullback7 = Utils.get_all_marginal_densities(exp.(pullback_logpdf7))
end

# ╔═╡ 7d07dca1-617f-4f12-bf2f-88dd9d021d19
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback7, marginals_2d_pullback7, "pullback_evals7", img_prefix, title=L"\overline{S}^\sharp_7\eta", hidedecorations=true)

# ╔═╡ 3c3072b5-9a9a-4095-b990-c55f111c635e
target_plot(fidelity7, temper_beta7, 7, plot_type=:contourf)

# ╔═╡ ea4638a7-2158-44b2-aff6-83761628d3e4
pullback_samples(trimap7_comp, fidelity7, 7)

# ╔═╡ 113ac1d4-e9b9-437c-9144-7b20aa4fbb02
begin
	fidelity8 = get_next_fidelity(fidelity7, temper_beta7, temper_thresholds)
	while length(biasing_dists[fidelity8]) > 0 && biasing_dists[fidelity8][end] === pullback_trimap7
		pop!(biasing_dists[fidelity8])
		pop!(eval_dicts[fidelity8])
	end
	N_eval8 = 75
	rng8 = copy(rng7)
	pts8_ref = Utils.qmc_points(rng8, dim, N_eval8)
	pts8_targ = Inverse(trimap7_comp, zeros(0,N_eval8), pts8_ref)
	logpdf_pts8 = zeros(N_eval8)
	logpdf!(logpdf_pts8, pullback_trimap7, pts8_targ)
	pde_eval_dict8 = Utils.pde_eval_dict_T()
	@progress for j in 1:N_eval8
		pde_eval = observe(obs_interfaces[fidelity8],pts8_targ[:,j])
		pde_eval_dict8[pts8_targ[:,j]] = (pde_eval,logpdf_pts8[j])
	end
	push!(biasing_dists[fidelity8], pullback_trimap7)
	push!(eval_dicts[fidelity8], pde_eval_dict8)
end

# ╔═╡ 1b1dea63-9e14-49a8-9b4e-1500734201d9
begin
	temper_beta8, pts8_final, wts8_final, rESS8 = find_beta(dim, obs_noise_var, biasing_dists[fidelity8], eval_dicts[fidelity8], temper_beta7, temper_candidates, rESS_discount*rESS7, temper_thresholds[fidelity8+1])
	
	@info "Level 8: fidelity $fidelity8, total evaluations $(length(wts8_final)), inv. temp $temper_beta8, rESS $rESS8"
end

# ╔═╡ 9ee45e12-42d6-4bc0-a3cc-e5f56c98b519
# 1/(length(wts8_final)*sum(abs2,wts8_final))

# ╔═╡ f7a9e61b-057a-486d-9c3a-ea766edae47c
create_quad_fig(pts8_final, wts8_final, 8)

# ╔═╡ 18ede938-1211-4702-81e1-60f38ab75e18
begin
	total_order_8 = 7
	L2_8 = 1e-3
	maxiters_8 = 1000
	serialize_prefix_8 = joinpath(img_prefix, "serial/8/")
	
	if fidelity8 == fidelity7
		trimap8,_ = Utils.TrainTransport_UniformRef(total_order_8, pts8_final, wts8_final, maxiters=maxiters_8, solver=optimizer, L2_penalty=Returns(L2_8), serialize_prefix=serialize_prefix_8)
	else
		trimap8,_ = Utils.TrainTransport_UniformPullbackRef(total_order_8, pts8_final, wts8_final, trimap7_comp, maxiters=maxiters_8, solver=optimizer, L2_penalty=Returns(L2_8), serialize_prefix=serialize_prefix_8)
	end
end

# ╔═╡ 7fdbc8a7-783e-451c-9301-5afe250fbc42
begin
	trimap8_comp = nothing
	if fidelity8 == fidelity7
		trimap8_comp = trimap8
	else
		trimap8_comp = ComposedMap([trimap8, trimap7_comp])
	end
	pullback_trimap8 = Utils.PullbackDistribution(trimap8_comp, ref_distribution)
	md"Now we create $\overline{S}_8$"
end

# ╔═╡ 80991587-e0f7-4b86-b544-a4877482dfee
begin
	pullback_logpdf8 = zeros(size(fine_grid_pullback_mesh_mat,2))
	Distributions.logpdf!(pullback_logpdf8, pullback_trimap8, fine_grid_pullback_mesh_mat)
	pullback_logpdf8 = reshape(pullback_logpdf8, ntuple(_->length(fine_grid_pullback), dim))
	marginals_1d_pullback8, marginals_2d_pullback8 = Utils.get_all_marginal_densities(exp.(pullback_logpdf8))
end

# ╔═╡ 9e18f0c9-172a-4c95-b5e8-fface8db164d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback8, marginals_2d_pullback8, "pullback_evals8", img_prefix, title=L"\overline{S}^\sharp_8\eta", hidedecorations=true)

# ╔═╡ 4309800b-5279-460b-8449-68601d61a228
target_plot(fidelity8, temper_beta8, 8)

# ╔═╡ abbb7f2c-083c-4db0-b111-acda22889eab
pullback_samples(trimap8_comp, fidelity8, 8)

# ╔═╡ 708f41d3-418a-4d19-bff5-b9c57b0eadc4
# begin
# 	fidelity9 = 3 # TODO: Fix fidelity choice fcn
# 	while length(biasing_dists[fidelity9]) > 0 && biasing_dists[fidelity9][end] === pullback_trimap8
# 		pop!(biasing_dists[fidelity9])
# 		pop!(eval_dicts[fidelity9])
# 	end
# 	N_eval9 = 75
# 	# Random.seed!(rng, 928489211) #TODO: Remove, just needed for now
# 	pts9_ref = Utils.qmc_points(rng, dim, N_eval9)
# 	pts9_targ = Inverse(trimap8_comp, zeros(0,N_eval9), pts9_ref)
# 	logpdf_pts9 = zeros(N_eval9)
# 	logpdf!(logpdf_pts9, pullback_trimap8, pts9_targ)
# 	pde_eval_dict9 = Utils.pde_eval_dict_T()
# 	@progress for j in 1:N_eval9
# 		pde_eval = observe(obs_interfaces[fidelity9],pts9_targ[:,j])
# 		pde_eval_dict9[pts9_targ[:,j]] = (pde_eval,logpdf_pts9[j])
# 	end
# 	push!(biasing_dists[fidelity9], pullback_trimap8)
# 	push!(eval_dicts[fidelity9], pde_eval_dict9)
# end

# ╔═╡ bc16f3a5-417f-452e-817a-c2ad2ae23f3f
# begin
# 	temper_beta9, pts9_final, wts9_final, rESS9 = find_beta(dim, obs_noise_var, biasing_dists[fidelity9], eval_dicts[fidelity9], temper_beta8, temper_candidates, rESS_discount*rESS8, temper_thresholds[fidelity9+1])
# 	@info "Level 9: fidelity $fidelity9, total evaluations $(length(wts9_final)), inv. temp $temper_beta9, rESS $rESS9"
# end

# ╔═╡ 61e915e3-8f6d-4fc6-95e6-35a19b69d55c
# begin
# 	temper_beta9 = 1.00
# 	pts9_final, wts9_final = Utils.multiple_importance_sampling(dim, temper_beta9, obs_noise_var, biasing_dists[fidelity9], eval_dicts[fidelity9])
# 	rESS9 = 1/(length(wts9_final)*sum(abs2,wts9_final))
# 	@info "Step 9: fidelity $temper_beta9, total evaluations $(length(wts9_final)), rESS $rESS9"
# end

# ╔═╡ 1a41afdc-b4c9-43cc-aa00-9f082e840b79
# create_quad_fig(pts9_final, wts9_final, 9)

# ╔═╡ 5db450f1-3e81-452e-8234-fdbe22637e6d
# begin
# 	total_order_9 = 7
# 	L2_9 = 1e-3
# 	maxiters_9 = 2000
# 	serialize_prefix_9 = joinpath(img_prefix, "serial/9/")
	
# 	if fidelity9 == fidelity8
# 		trimap9,_ = Utils.TrainTransport_UniformRef(total_order_9, pts9_final, wts9_final, maxiters=maxiters_9, solver=optimizer, L2_penalty=Returns(L2_9), serialize_prefix=serialize_prefix_9)
# 	else
# 		trimap9,_ = Utils.TrainTransport_UniformPullbackRef(total_order_9, pts9_final, wts9_final, trimap8_comp, maxiters=maxiters_9, solver=optimizer, L2_penalty=Returns(L2_9), serialize_prefix=serialize_prefix_9)
# 	end
# end

# ╔═╡ 12866a28-45cd-4f6b-9060-c0ac87fc6043
# begin
# 	trimap9_comp = nothing
# 	if fidelity9 == fidelity8
# 		trimap9_comp = trimap9
# 	else
# 		trimap9_comp = ComposedMap([trimap9, trimap8_comp])
# 	end
# 	pullback_trimap9 = Utils.PullbackDistribution(trimap9_comp, ref_distribution)
# 	md"Now we create $\overline{S}_9$"
# end

# ╔═╡ 9b8c6aaf-85e8-41d8-9b21-835e62b9e076
# begin
# 	pullback_logpdf9 = zeros(size(fine_grid_pullback_mesh_mat,2))
# 	Distributions.logpdf!(pullback_logpdf9, pullback_trimap9, fine_grid_pullback_mesh_mat)
# 	pullback_logpdf9 = reshape(pullback_logpdf9, ntuple(_->length(fine_grid_pullback), dim))
# 	marginals_1d_pullback9, marginals_2d_pullback9 = Utils.get_all_marginal_densities(exp.(pullback_logpdf9))
# end

# ╔═╡ 27ee07a2-8dfc-47f9-8d30-daf3bc9cd25c
# Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback9, marginals_2d_pullback9, "pullback_evals9", img_prefix, title=L"\overline{S}^\sharp_9\eta", hidedecorations=true)

# ╔═╡ b8aec172-300e-4c6a-9e17-c41d7c7e78a8
# target_plot(fidelity9, temper_beta9, 9)

# ╔═╡ 4f31032b-bc4a-4234-8d8e-4bed81e0375b
# pullback_samples(trimap9_comp, fidelity9, 9)

# ╔═╡ c8891fd2-9818-4b96-9c50-5c0359666001
with_theme(my_theme, Axis=(;aspect=1., xticks=0:0.5:0.5, yticks=0:0.5:0.5, limits=(0,1,0,1)), fontsize=24, Label=(;fontsize=30)) do
	px_size = 600
	last_fidelity = 8
	fig = Figure(size=(px_size, 1.06px_size))
	gl_lab = fig[1,1:4] = GridLayout()
	Label(gl_lab[1,1], L"\tilde{\pi}_%$last_fidelity")
	gl = fig[2:9,1:4] = GridLayout()
	samps = pullback_samps[last_fidelity]
	bins = max(10, min(size(samps,2) ÷ 50, 50))
	for row = 1:size(samps,1)
		show_row = (row != size(samps,1))
		for col = 1:row-1
			ax_rowcol = Axis(gl[row,col], xlabel=L"\theta_{%$col}", ylabel=L"\theta_{%$row}")
			scatter!(ax_rowcol, samps[col,:], samps[row,:], color=(:black,0.1), markersize=7)
			hidexdecorations!(ax_rowcol, ticks = show_row, ticklabels = show_row, label = show_row)
			show_col = (col != 1)
			hideydecorations!(ax_rowcol, ticks = show_col, ticklabels = show_col, label = show_col)
		end
		ax_diag = Axis(gl[row,row], xlabel=L"\theta_{%$row}", limits=(0,1,0, nothing), yticks = Makie.automatic)
		hist!(ax_diag, samps[row,:]; bins, normalization=:pdf)
		hidexdecorations!(ax_diag, ticks = show_row, ticklabels = show_row, label = show_row)
		show_col = (row != 1)
		hideydecorations!(ax_diag, ticks = show_col, ticklabels = show_col, label = show_col)
		scatter!
	end
	rowgap!(gl,0)
	colgap!(gl,0)
	resize_to_layout!(fig)
	saveFigure("pullback_samps", fig)
	fig
end

# ╔═╡ ab5db279-636d-441c-ac74-f0eb38d087b3
# _,MAP_idx = findmax(pullback_logpdf7)

# ╔═╡ 99ed27dc-1d21-4d0c-9399-452610ea6fc6
begin
	# MAP_dict = Dict(name[[1,end]]=>fine_grid_pullback[MAP_idx[j]] for (j,name) in enumerate(params))
end

# ╔═╡ 09e4d3e9-0c71-4a79-862b-e7bffc67aa69
md"""The actual initial condition source locations are

``(x_1,y_1) = (0.45, 0.80),\quad(x_2,y_2) = (0.20,0.55)``
"""

# ╔═╡ 9a4f238a-8a5a-4adf-a44f-9fe8884f4d6d
# begin
# 	kl_7_to_end = calculate_reverse_KL(pullback_trimap7, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
# 	L"$D_{KL}(\overline{S}_7^\sharp\eta\|\pi_M) = %$kl_7_to_end"
# end

# ╔═╡ a5d1bfed-8781-4aa4-9628-2881b2d99cb0
# begin
# 	N_pullback7 = 5000
# 	pullback_samps7 = Inverse(trimap7_comp, zeros(0, N_pullback7), rand(Xoshiro(280248), dim, N_pullback7))
# 	pullback_quad7 = Inverse(trimap7_comp, zeros(0, length(reference_quad_weights[fidelity7])), reference_quad_points[fidelity7])
# 	pullback_quads[7] = pullback_quad7
# end

# ╔═╡ b6d1242d-e468-4eaf-b3b2-305e16b85587
# Utils.scattermat(pullback_samps7, lims=(0.,1.), opacity=0.1, markersize=5)

# ╔═╡ dae7a0f7-4edd-424e-9368-9dddefb8aa93
# mean(pullback_samps7, dims=2)[:]

# ╔═╡ fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
N_eval_total = N_eval0+N_eval1+N_eval2+N_eval3+N_eval4+N_eval5+N_eval6+N_eval7

# ╔═╡ e01ef9f5-9129-47b1-a0bb-04343c8804fe
begin
	likelihood_wts = exp.(-reference_quad_evals[end]/(2obs_noise_var))
	posterior_wts = likelihood_wts .* reference_quad_weights[3]
	posterior_wts ./= sum(posterior_wts)
	posterior_pts = reference_quad_points[3][[3,4,1,2],:]
	ref_mean = posterior_pts*posterior_wts
	ref_cov = sum(1:length(posterior_wts)) do i
		posterior_wts[i]*(posterior_pts[:,i] - ref_mean)*((posterior_pts[:,i]-ref_mean)')
	end/(1-sum(x->x^2,posterior_wts))
	@info "" ref_mean ref_cov
end

# ╔═╡ 3778e110-e29f-44de-ae88-42ab053ae49e
begin
	macro iteration_value(j, prefix, suffix)
		quote
			eval(Symbol($prefix * string($j) * $suffix))
		end
	end
	all_num_coeffs = map(numCoeffs, [trimap0, trimap1, trimap2, trimap3, trimap4, trimap5, trimap6, trimap7, trimap8])
	num_coeff_0, num_coeff_1, num_coeff_2, num_coeff_3, num_coeff_4, num_coeff_5, num_coeff_6, num_coeff_7, num_coeff_8 = all_num_coeffs
	function hyperparam_vector(j, prefixes=["fidelity", "temper_beta", "N_eval", "num_coeff_", "rESS"])
		[@eval(@iteration_value($j,$prefix,"")) for prefix in prefixes]
	end
end

# ╔═╡ bcd3ce1b-fb0a-411c-9874-00c7a38b5c50
begin
	pts_final = [pts0_final, pts1_final, pts2_final, pts3_final, pts4_final, pts5_final, pts6_final, pts7_final, pts8_final]
	wts_final = [wts0_final, wts1_final, wts2_final, wts3_final, wts4_final, wts5_final, wts6_final, wts7_final, wts8_final]
	moments_errors = [Utils.get_moments_error(quad..., ref_mean, ref_cov) for quad in zip(pts_final, wts_final)]
	IS_mean_errs, IS_cov_errs = [[error[j] for error in moments_errors] for j in 3:4]
end

# ╔═╡ 34005596-a2bf-4a65-8b01-04d0108a7b38
# begin
# 	using Folds
# 	abstract type AbstractKernel end

# 	function (k::AbstractKernel)(x,y)
# 		kernel_eval(k, x, y)
# 	end
	
# 	## Kernel examples: Matern and Gaussian
# 	function euclidean_dist(x,y)
# 	    d = length(x)
# 	    sq_dist = sum(1:d) do i
# 	        abs2(x[i]-y[i])
# 	    end
# 	    sqrt(sq_dist)
# 	end
	
# 	struct MaternKernel{D} <: AbstractKernel
# 		length_scale::Float64
# 		length_scale_bounds::Tuple{Float64,Float64}
# 		nu::Float64
# 		dist::D
# 		function MaternKernel(;length_scale=1.0,length_scale_bounds=(1e-5,1e5),nu=1.5,dist::_D=euclidean_dist) where {_D}
# 			new{_D}(length_scale, length_scale_bounds, nu, dist)
# 		end
# 	end
	
# 	# Replicated from scikit-learn: https://github.com/scikit-learn/scikit-learn/blob/8a2d5ffa0512873a75da608eb14832253979ec44/sklearn/gaussian_process/kernels.py#L1682
# 	function kernel_eval(k::MaternKernel, x1::AbstractVector, x2::AbstractVector)
# 		d = max(k.dist(x1,x2)/k.length_scale, eps())
# 		if k.nu == 0.5
# 			return exp(-d)
# 		elseif k.nu == 1.5
# 			scaled_dist = sqrt(3)*d
# 			e_m_dist = exp(-scaled_dist)
# 			return muladd(e_m_dist, scaled_dist, e_m_dist)
# 		elseif k.nu == 2.5
# 			scaled_dist = sqrt(5)*d
# 			return (1 + scaled_dist + scaled_dist^2/3)*exp(-scaled_dist)
# 		elseif k.nu == Inf
# 			return exp(-d^2/2)
# 		else
# 			nu_scale = sqrt(2*k.nu)
# 			scaled_dist = d*nu_scale
# 			nu_exp = (2. ^(1. - k.nu)) / gamma(k.nu)
# 			raised_dist = (scaled_dist) ^ nu_exp
# 			try
# 				return besselk(k.nu, scaled_dist)*raised_dist
# 			catch e
# 				@info "" x1
# 				@info "" x2
# 				@info "" d k.nu nu_scale scaled_dist nu_exp raised_dist
# 				rethrow(e)
# 			end
# 		end
# 	end
	
# 	struct SquaredExponentialKernel <: AbstractKernel
# 		scale::Float64
# 		function SquaredExponentialKernel(;length_scale=1.)
# 			new(1/(2length_scale))
# 		end
# 	end
	
# 	function kernel_eval(k::SquaredExponentialKernel, x1::AbstractVector, x2::AbstractVector)
# 		d = length(x1)
# 		dist2 = sum(1:d) do i
# 			abs2(x1[i]-x2[i])
# 		end
# 		exp(-dist2*k.scale)
# 	end
	
	
# 	function mmd(kernel_fcn, pts_X::AbstractMatrix, wts_X::AbstractVector, pts_Y::AbstractMatrix, wts_Y::AbstractVector)
# 	    N_X, N_Y = length(wts_X), length(wts_Y)
# 		N_max = max(N_X, N_Y)
# 	    k_xx = Folds.sum(1:(N_X*(N_X+1))÷2) do ij
# 	        @inbounds begin
# 	            # Solve for j by inverting the sum formula: j*(j-1)/2 < linear_index <= j*(j+1)/2
# 		        j = ceil(Int, (sqrt(8 * ij + 1) - 1) / 2)
		        
# 		        # Calculate i using the relation i = linear_index - sum of previous rows
# 		        i = ij - (j * (j - 1)) ÷ 2
# 	            x_i, x_j = @views pts_X[:,i], pts_X[:, j]
# 	            (2 - (i == j)) * wts_X[i] * wts_X[j] * kernel_fcn(x_i, x_j)
# 	        end
# 	    end
# 	    k_yy = Folds.sum(1:(N_Y*(N_Y+1))÷2) do ij
# 	        @inbounds begin
# 	            # Solve for j by inverting the sum formula: j*(j-1)/2 < linear_index <= j*(j+1)/2
# 		        j = ceil(Int, (sqrt(8 * ij + 1) - 1) / 2)
		        
# 		        # Calculate i using the relation i = linear_index - sum of previous rows
# 		        i = ij - (j * (j - 1)) ÷ 2
# 	            y_i, y_j = @views pts_Y[:, i], pts_Y[:, j]
# 	            (2 - (i == j)) * wts_Y[i] * wts_Y[j] * kernel_fcn(y_i, y_j)
# 	        end
# 	    end
# 	    k_xy = Folds.sum(CartesianIndices((1:N_X, 1:N_Y))) do ij
# 	        @inbounds begin    
# 	            i, j = ij[1], ij[2]
# 	            x_i, y_j = @views pts_X[:, i], pts_Y[:, j]
# 	            wts_X[i] * wts_Y[j] * kernel_fcn(x_i, y_j)
# 	        end
# 	    end
# 	    k_xx + k_yy - 2k_xy
# 	end
# 	md"### Add MMD"
# end

# ╔═╡ 51e7e9e7-1654-4f68-b197-60d4b23bdc05
# rel_sqe_mmd, rel_mat_mmd = sqe_mmds / sqe_prior, mat_mmds / mat_prior

# ╔═╡ 6321c45b-3ebb-4e2f-9662-f3facf4db438
# begin
# 	N_steps, N_metrics = length(pts_final), 4
# 	cols = Makie.wong_colors()
# 	mmd_table = (;
# 		N_metrics=N_metrics,
# 		metric_names = ["RMSE", "Forstner", "Squared Exponential MMD", "Matern-1.5 MMD"],
# 		value=reduce(hcat, [IS_mean_errs,IS_cov_errs,rel_mat_mmd,rel_sqe_mmd]), 
# 		group=reduce(hcat, fill(j,N_steps) for j in 1:N_metrics),
# 		category=reduce(hcat, 0:N_steps-1 for _ in 1:N_metrics)
# 	)
# 	fig_mmd = Figure(size=(800,600))
# 	ax_mmd = Axis(fig_mmd[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\frac{d(\hat{\pi}_j,\pi_M)}{d(\pi_\theta,\pi_M)}$")
# 	barplot!(mmd_table.category[:], mmd_table.value[:], dodge=mmd_table.group[:], color=cols[mmd_table.group[:]])
# 	fig_mmd_labels = [L"\mathbb{E}[X]", L"\mathbb{C}\mathrm{ov}[X]", L"MMD, $M_{1.5}$ kernel", L"MMD, $G$ kernel"]
# 	fig_mmd_elements = [PolyElement(polycolor = cols[i]) for i in 1:length(fig_mmd_labels)]
# 	legend_mmd = Legend(fig_mmd[1,1], fig_mmd_elements, fig_mmd_labels, L"Error metric$ $",
#         tellheight = false,
#         tellwidth = false,
#         margin = (10, 10, 10, 10),
#         halign = :right, valign = :top, orientation = :vertical)
# 	legend_mmd.nbanks=2
# 	fig_mmd
# end

# ╔═╡ 09387c8b-89c4-4106-9f52-221961171fb4
begin
	length_scale = 1e-1
	rel_sqe_mmd, rel_mat_mmd = Utils.relative_MMDs(length_scale, pullback_quads, reference_quad_weights[end], posterior_pts, posterior_wts, reference_quad_points[end], reference_quad_weights[end])[5:6]
end

# ╔═╡ ccf308f4-387e-4009-8a31-98cbb7875d80
begin
	error_table, fig_errors = Utils.make_table_figure(saveFigure, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd, halign=:right)
	fig_errors
end

# ╔═╡ e4b47b8c-8e64-4753-8740-5308616c53de
Utils.print_latex_table(error_table); Utils.print_markdown_table(error_table)

# ╔═╡ bf2cd189-874c-45d5-a645-3e5da0a22e73
begin
	hyperparam_table = (;
		column_names=[raw"$\ell_j$", raw"$\beta_j$", raw"$n_j$", raw"$p_j$", raw"$\mathrm{rESS}$"],
		values=reduce(vcat, hyperparam_vector(k)' for k in 0:(length(all_num_coeffs)-1))
	)
	Utils.print_latex_table(hyperparam_table)
	Utils.print_markdown_table(hyperparam_table)
end

# ╔═╡ 8d6da940-6e39-4d01-bfd5-5a957845e1fb
begin
	full_table = (;
		column_names = [hyperparam_table.column_names..., error_table.column_names...],
		values = hcat(hyperparam_table.values, error_table.values)
	)
	Utils.print_latex_table(full_table)
	Utils.print_markdown_table(full_table)
end

# ╔═╡ f8289393-2c1e-48dc-bacb-908754e8c58b
# KDE approximation from samples
function KDE_from_samples(samples::AbstractMatrix, weights::AbstractVector, bandwidth::Real)
    d,n = size(samples)
    inv_sigma_sq = -1/(2(bandwidth^2))
    function eval_KDE(x::AbstractMatrix)
        d_x, n_x = size(x)
        @assert d_x == d "Dimension mismatch: expected $d, got $d_x"
        out = zeros(n_x)
		@inbounds begin
	        Threads.@threads for i in 1:n_x
	            x_i = @view x[:,i]
	            out[i] = sum(1:n) do j
	                norm_sq = 0.
	                for k in 1:d
	                    norm_sq += (x_i[k] - samples[k,j])^2
	                end
	                exp(norm_sq * inv_sigma_sq)*weights[j]
	            end / (bandwidth * sqrt(2 * pi))^d
	        end
		end
        out
    end
    eval_KDE
end

# ╔═╡ 594a07d2-1567-40a3-be99-0c69de1adc3f
function KDE_marginals(samples, weights, bandwidth, grid_pts1d = nothing; layout_handle = nothing, N_levels=10, fig_size=(550,500), title=nothing, plot_kwargs...)
	d, N = size(samples)
    if isnothing(grid_pts1d)
        grid_pts1d = range(0., 1., length=100)
    end
    grid_pts2d = reduce(hcat, [g1, g2] for g1 in grid_pts1d, g2 in grid_pts1d)
	@assert N == length(weights) "samples and weights must match dimensions. Expected $N, got $(length(weights))"
	ticks=([0.,0.5],["0","0.5"])
	min_val_1d, max_val_1d = Inf, -Inf
	min_val_2d, max_val_2d = Inf, -Inf
    kde_vals_1d = Matrix{Float64}(undef, d, length(grid_pts1d))
    kde_vals_2d = []
    # Calculate all the KDEs before doing a plotting loop
    for row in 1:d
        for col in 1:row-1
            kde_row_col = KDE_from_samples(samples[[col,row],:], weights, bandwidth)
            push!(kde_vals_2d,kde_row_col(grid_pts2d))
            min_val_2d = min(min_val_2d, minimum(kde_vals_2d[end]))
            max_val_2d = max(max_val_2d, maximum(kde_vals_2d[end]))
        end
        kde_row = KDE_from_samples(samples[row:row,:], weights, bandwidth)
        kde_vals_1d[row,:] = kde_row(grid_pts1d')
        min_val_1d = min(min_val_1d, minimum(@view(kde_vals_1d[row,:])))
        max_val_1d = max(max_val_1d, maximum(@view(kde_vals_1d[row,:])))
    end
    # Plot the KDEs
	fig = nothing
	if isnothing(layout_handle)
		fig = Figure(size=fig_size)
		layout_handle = fig[1,1] = GridLayout()
	end
	gl = layout_handle[1,1] = GridLayout() # alias
    levels = range(min_val_2d, max_val_2d, length=N_levels)
    row_col_idx = 1
	for row in 1:d
		for col in 1:row-1
			xlabel = row == d ? L"\theta_%$col" : ""
			ylabel = col == 1 ? L"\theta_%$row" : ""
            ax_row_col = Axis(gl[row,col],
				xticks=ticks, yticks=ticks;
				xlabel, ylabel, limits=(0.,1.,0.,1.)
			)
			row != d && hidexdecorations!(ax_row_col)
			col != 1 && hideydecorations!(ax_row_col)
            density_row_col = kde_vals_2d[row_col_idx]
            contourf!(ax_row_col, grid_pts2d[1,:], grid_pts2d[2,:], density_row_col; levels)
            row_col_idx += 1
		end
        # Create 1d KDE density at fig[row,row]
		xlabel = row == d ? L"\theta_%$4" : ""
        ax_row = Axis(gl[row,row], xticks=ticks, limits=(0.,1.,0.,1.05max_val_1d), yticks=(0:0.75:2, ["0","0.75","1.5"]); xlabel)
		hideydecorations!(ax_row, ticks=(row!=1), ticklabels=(row!=1))
		hidexdecorations!(ax_row, ticks=(row!=d), ticklabels=(row!=d), label=(row!=d))
        density_row = kde_vals_1d[row,:]
        lines!(ax_row, grid_pts1d, density_row, color=:blue, linewidth=2)
	end
	colgap!(gl, 0)
	rowgap!(gl, 0)
	gl_cb = layout_handle[1,2] = GridLayout()
	Colorbar(gl_cb[1,1], colorrange=(min_val_2d,max_val_2d))
    if !isnothing(title)
        Label(gl[0, :], title)
    end
    fig
end

# ╔═╡ 13a0969b-73d7-4e4b-a924-08341f68d5ac
with_theme(my_theme, Axis=(;aspect=1., xticks=0:0.25:0.75), fontsize=24, Label=(;fontsize=30)) do
	px_size = 500
	fig = Figure(size=(3px_size, 1.02px_size))
	for ell in 1:length(obs_interfaces)
		pts_ell, wts_ell, evals_ell = reference_quad_points[ell], reference_quad_weights[ell], reference_quad_evals[ell]
		# pts_ell = pts_ell[[3,4,1,2],:] # Reorder
		rewts_ell = wts_ell .* exp.(-evals_ell/(2obs_noise_var))
		rewts_ell ./= sum(rewts_ell)
		_, cov_ell = Utils.weighted_moments(pts_ell, rewts_ell)
		bandwidth_ell = mean(sqrt.(diag(cov_ell)))*(length(rewts_ell)^(-1/6))
		gl = fig[1, ell] = GridLayout()
		ell_level = ell - 1
		KDE_marginals(pts_ell, rewts_ell, bandwidth_ell; layout_handle=gl, title=L"\pi^{y^*}_%$ell_level")
	end
	resize_to_layout!(fig)
	saveFigure("density_KDE", fig)
	fig
end

# ╔═╡ 16039b37-9f76-474f-aeeb-9597b9fd871d
final_pullback_pts, final_pullback_evals = nothing, nothing; with_theme(my_theme, Axis=(;aspect=1., xticks=0:0.25:0.75), fontsize=24, Label=(;fontsize=30)) do
	pullback = pullback_trimap8
	pts_eval = reference_quad_points[1][[3,4,1,2],:]
	N = size(pts_eval,2)
	pullback_evals = zeros(N)
	logpdf!(pullback_evals, pullback, pts_eval)
	global final_pullback_pts = copy(pts_eval)
	global final_pullback_evals = copy(pullback_evals)
	rewts = exp.(pullback_evals .- log(N))
	_, cov_pullback = Utils.weighted_moments(pts_eval, rewts)
	bandwidth_pullback = mean(sqrt.(diag(cov_pullback)))*(N^(-1/6))
	px_size = 600
	fig = Figure(size=(1.01px_size, px_size))
	gl = fig[1,1] = GridLayout()
	KDE_marginals(pts_eval, rewts, bandwidth_pullback; layout_handle=gl, title=L"\tilde{\pi}_8")
	saveFigure("pullback_KDE", fig)
	fig
end

# ╔═╡ Cell order:
# ╟─25ce2fb0-6648-11ef-3117-4f9b1e0c843d
# ╟─74d79cee-b1e6-42da-b9cb-3a3e1fa4e93d
# ╠═d1458acf-bbe5-4ec4-a352-94f31faf2c0e
# ╠═db34c892-49c5-41e8-a8c2-f410a7c24409
# ╠═baf4a341-c305-4408-adf0-7c16d581b857
# ╠═f3367696-08b2-4f42-b08f-7927e66cf69b
# ╠═5df5085e-c8ed-4df6-8836-26c10cb0b74b
# ╟─11a5299d-dad8-4007-9374-ed9bc2352276
# ╟─898059fd-fa4f-40c6-a2eb-8401608c6eda
# ╟─2644a831-d7a3-4623-a1f0-3ea20b255b8a
# ╟─7b0fc6f2-8590-4467-b584-3dc0bbfbab93
# ╠═c52f3969-8ff8-434c-a8f9-7d2a9718f059
# ╟─fb212558-8694-4e7f-a136-3d9ebb0c30cf
# ╠═71ea8ac0-5a61-4ec2-b100-02c71f87fe90
# ╠═af5db85a-deaf-44c7-9b4d-7c8a7d75d60d
# ╠═d65d2bb9-8b05-493d-a98e-8c90767ac26e
# ╟─06db06c0-ff82-4f67-8621-f40ecada6717
# ╟─379888b9-ea65-4b36-ae75-811a622bc573
# ╟─ce2c4fa9-76fb-4820-b867-35ac98c20b4c
# ╠═175502af-5183-4ef3-b63b-47dc51be96f7
# ╠═ac267cda-a9f8-4a1b-8526-0115a18d534c
# ╠═a027b6f9-99f3-46ef-a4f6-b023151b2034
# ╟─8910481c-c767-426b-a2ae-723be0b1bb97
# ╠═52124005-c74a-47f9-9f52-c55ca8f52da5
# ╠═67f01c1c-0d21-43fa-a496-ce2f28a4961a
# ╠═e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
# ╟─07390648-cfa1-4605-8c83-afdf44eb77f0
# ╟─ab90d04f-2129-484e-9579-1d9a670862ed
# ╟─94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
# ╠═bd176b0f-2ad0-48db-b64e-7297492de0dc
# ╠═72c5fbc9-3305-48d3-b534-f99a4fa8e05b
# ╠═3a0e9c99-85c6-42dc-ab19-553ba47f0ed4
# ╟─a83dfaa0-3f6c-4129-9d93-f201d7ac947f
# ╟─c273ad21-8d9d-4363-bb81-f8317132dc82
# ╟─d3f8b91d-2cf0-4a5e-b28b-aefd456e4eca
# ╟─6cba3b0c-03da-4923-ae12-8f81b777de09
# ╟─9a9b30e7-e671-4c7d-b49e-f03b45207393
# ╠═ca85129d-b642-4615-ab48-63c183733fa2
# ╠═70d965db-90a7-48a2-a4a9-312e8255eb18
# ╠═1e14bdd4-bb10-42c4-8c5c-101edbe001fe
# ╟─3d8dc5fe-1829-46db-9217-18ca44bbd186
# ╟─513cfda0-4736-4428-96ab-6bb326e6beee
# ╟─26beb364-5048-4780-831c-bb058ab5cdd1
# ╠═da4dc58d-3e6e-4b2c-a889-a446d4327cf8
# ╠═5bb4379d-7167-4953-b837-43e5464d02a8
# ╠═b5c7b1db-9e2a-414e-9385-2a60669fbea9
# ╟─c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
# ╠═06dea2c7-f47a-4205-8956-9bdbaf45b2ca
# ╠═4c29437a-ce14-4c4f-8aa2-63b1010d24ed
# ╠═64cd9031-cf69-423e-b16e-6af8fbfbeb70
# ╠═fc8df1a3-0383-4979-89b8-8dd79c5272be
# ╟─15bdf595-4d90-4f9a-8646-33c48c969138
# ╟─74d6d989-e07a-4bdb-bf40-7f8e47b634fe
# ╠═2db5c949-d693-4893-8eef-d943472423b4
# ╟─6430fa22-c362-4327-a50b-fe7cf32cdce8
# ╟─5d0f90ba-268e-4691-9146-2ba87313341c
# ╟─6f89efd6-eb60-4c55-a680-c62917ba4a90
# ╟─08968bd6-8226-4d8e-bbb9-3fbac446175e
# ╟─f5df0f99-9bfe-4ad5-b03c-b8ac220a6ed6
# ╠═554f6b74-c564-4020-92bc-fdf5b96d9d9f
# ╠═2b2954e4-e6a0-46ad-ba0e-c66a2fe4bd31
# ╟─372d3efe-41e5-4799-96aa-0c8b92f624e1
# ╠═9d970a78-3593-4c27-af6d-3fcc7a91ca63
# ╠═367e0455-666c-4e1d-b7b9-1bff5bd594df
# ╠═5ba922c8-2d98-42be-8b8d-0078451859df
# ╟─e13c3ed4-03cf-49a7-8b46-5485b05ef82d
# ╟─d8881047-8adf-4dc8-9f45-65668711a08c
# ╟─58849336-1ec1-4085-9cf7-fdcd3b9563ed
# ╟─ba6bd178-cdee-4ead-a8c2-b38b88edbd0e
# ╟─006384ce-1e34-4bc0-96e4-f6b9e16e8bed
# ╟─91e6271f-23a1-4885-bc9e-8e3b1285e869
# ╠═b2b5050b-6414-48cf-9cd2-4ee3971a17d8
# ╠═75e33828-aeb2-49bb-8893-d8f5ee0d3ecd
# ╟─5cb2cd8e-68b9-455f-a260-870c4b9febb6
# ╠═3d62c797-da94-4c89-aac0-c8833e27825a
# ╠═2e2cda05-7323-4e90-9cb0-7f742006e459
# ╠═124792a4-d6f1-4ddb-98d1-c970affdb126
# ╟─4c690818-98eb-4253-a0f1-69065c7962e6
# ╟─eab00444-53e7-4aca-8292-3594a63666db
# ╟─0db43618-5483-48ba-bea1-33e84448667e
# ╟─19e13438-1c41-4aef-b2f1-15fe9b18b4bf
# ╟─a4710459-8cae-442c-8023-1ecc38ee077d
# ╟─1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
# ╠═2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
# ╠═d0fd14cd-332c-4456-b1b0-212e399d4638
# ╟─8325042d-c5fd-46df-9118-cc600b6aa8db
# ╟─8e46a10f-e193-4d84-87b8-5037bced98e6
# ╟─c0accf21-63bb-4e78-8998-8aca6ad87eca
# ╠═bf9b8786-2ef2-4b7e-97b2-27922a5c2578
# ╠═7a11d5bb-ec5d-4a43-9ac2-38859f3b71fd
# ╠═f1a09fd3-1005-4108-8458-9c3085f99a57
# ╠═a8eccd02-4573-4a57-aff4-172d29018c27
# ╟─abad2a4d-5603-449b-8d15-0f8c60438c4d
# ╟─cbf82fe9-e1d5-4aea-9136-73756395c336
# ╟─b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
# ╟─ee62006e-3b5e-4fa6-90ad-842dcfc90717
# ╠═025c6e16-1879-4457-a0de-e0cf5b969bc8
# ╠═bd24d26f-edad-4d31-953e-c44b09fc563d
# ╟─69404ac8-7a36-4351-84de-7cd194c40770
# ╟─735133f0-61a6-45ab-9e72-66f9ee97c442
# ╟─f0218058-d1a4-4b70-b1dd-0aa0375bf47c
# ╟─1c29244f-b0dc-4278-98c3-08ab03b02130
# ╠═7b21a62a-b0c9-4fd5-9fab-4a4b20dd2c30
# ╠═61e98f1b-0068-46d4-a804-253eb6625009
# ╠═21091000-6167-4488-a6c1-866435daa91e
# ╟─e1840887-3764-465a-90cb-f3cc81f18808
# ╟─a138715c-1821-4864-b350-7cd1465a47ae
# ╟─c0d863ba-68db-443a-8970-556cc7b6374a
# ╟─280e278d-5ff2-4bd7-abc8-a501cb298667
# ╠═e7cb5f4d-7a35-4910-8a17-5fa868e63ce6
# ╠═28d8580b-9a26-473f-b90a-d99b7f6e5fa1
# ╟─8480f753-1a8d-4663-b6b3-e13ff0e8c48f
# ╟─e67982f5-4007-453d-a619-8ca125de303e
# ╟─83d3aac7-1d1b-4936-9548-92b1fae16bd8
# ╠═4d2f3729-9d38-486a-8ce5-b7a301b1aa67
# ╠═0119441a-c37c-490a-a565-dcbf940c4ce3
# ╠═5b1a9a1f-2bc2-4262-8b16-946b08023938
# ╠═18330db4-ea04-42ff-85ac-2dc8d397c90c
# ╟─7d07dca1-617f-4f12-bf2f-88dd9d021d19
# ╟─3c3072b5-9a9a-4095-b990-c55f111c635e
# ╟─ea4638a7-2158-44b2-aff6-83761628d3e4
# ╠═113ac1d4-e9b9-437c-9144-7b20aa4fbb02
# ╠═1b1dea63-9e14-49a8-9b4e-1500734201d9
# ╠═9ee45e12-42d6-4bc0-a3cc-e5f56c98b519
# ╠═f7a9e61b-057a-486d-9c3a-ea766edae47c
# ╠═18ede938-1211-4702-81e1-60f38ab75e18
# ╠═7fdbc8a7-783e-451c-9301-5afe250fbc42
# ╠═80991587-e0f7-4b86-b544-a4877482dfee
# ╠═9e18f0c9-172a-4c95-b5e8-fface8db164d
# ╠═4309800b-5279-460b-8449-68601d61a228
# ╠═abbb7f2c-083c-4db0-b111-acda22889eab
# ╟─708f41d3-418a-4d19-bff5-b9c57b0eadc4
# ╟─bc16f3a5-417f-452e-817a-c2ad2ae23f3f
# ╟─61e915e3-8f6d-4fc6-95e6-35a19b69d55c
# ╟─1a41afdc-b4c9-43cc-aa00-9f082e840b79
# ╟─5db450f1-3e81-452e-8234-fdbe22637e6d
# ╟─12866a28-45cd-4f6b-9060-c0ac87fc6043
# ╟─9b8c6aaf-85e8-41d8-9b21-835e62b9e076
# ╟─27ee07a2-8dfc-47f9-8d30-daf3bc9cd25c
# ╟─b8aec172-300e-4c6a-9e17-c41d7c7e78a8
# ╟─4f31032b-bc4a-4234-8d8e-4bed81e0375b
# ╟─c8891fd2-9818-4b96-9c50-5c0359666001
# ╠═ab5db279-636d-441c-ac74-f0eb38d087b3
# ╠═99ed27dc-1d21-4d0c-9399-452610ea6fc6
# ╟─09e4d3e9-0c71-4a79-862b-e7bffc67aa69
# ╟─9a4f238a-8a5a-4adf-a44f-9fe8884f4d6d
# ╟─a5d1bfed-8781-4aa4-9628-2881b2d99cb0
# ╟─b6d1242d-e468-4eaf-b3b2-305e16b85587
# ╟─dae7a0f7-4edd-424e-9368-9dddefb8aa93
# ╠═fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
# ╠═e01ef9f5-9129-47b1-a0bb-04343c8804fe
# ╠═3778e110-e29f-44de-ae88-42ab053ae49e
# ╠═bcd3ce1b-fb0a-411c-9874-00c7a38b5c50
# ╟─34005596-a2bf-4a65-8b01-04d0108a7b38
# ╟─51e7e9e7-1654-4f68-b197-60d4b23bdc05
# ╟─6321c45b-3ebb-4e2f-9662-f3facf4db438
# ╠═09387c8b-89c4-4106-9f52-221961171fb4
# ╠═ccf308f4-387e-4009-8a31-98cbb7875d80
# ╟─e4b47b8c-8e64-4753-8740-5308616c53de
# ╠═bf2cd189-874c-45d5-a645-3e5da0a22e73
# ╠═8d6da940-6e39-4d01-bfd5-5a957845e1fb
# ╟─f8289393-2c1e-48dc-bacb-908754e8c58b
# ╟─594a07d2-1567-40a3-be99-0c69de1adc3f
# ╠═13a0969b-73d7-4e4b-a924-08341f68d5ac
# ╠═16039b37-9f76-474f-aeeb-9597b9fd871d
