### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 25ce2fb0-6648-11ef-3117-4f9b1e0c843d
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ d1458acf-bbe5-4ec4-a352-94f31faf2c0e
using MrHyDE, MParT, Distributions, CairoMakie, Statistics, Random, Dates, LinearAlgebra, PlutoUI, JLD2, SparseQuadrature, ProgressLogging; import MultiIndexing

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
	md"### Initialize variables and MrHyDE models"
end

# ╔═╡ f3367696-08b2-4f42-b08f-7927e66cf69b
begin
	N_fine_grid_1d = 7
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

# ╔═╡ 06db06c0-ff82-4f67-8621-f40ecada6717
begin
	dens_0 = exp.(-(fine_grid_obs[1].-minimum(fine_grid_obs[1]))/(2*obs_noise_var))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens_0)..., "density_evals_0", img_prefix, title=L"True likelihood, $\pi_0$", hidedecorations=true)
end

# ╔═╡ 379888b9-ea65-4b36-ae75-811a622bc573
begin
	dens_1 = exp.(-(fine_grid_obs[2] .- minimum(fine_grid_obs[2]))/(2*obs_noise_var))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens_1)..., "density_evals_1", img_prefix, title=L"True likelihood $\pi_1$", hidedecorations=true)
end

# ╔═╡ 0f6555dd-20e5-4d1c-ade0-e152a48a3c32
begin
	dens_2 = exp.(-(fine_grid_obs[3] .- minimum(fine_grid_obs[3]))/(2*obs_noise_var))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, Utils.get_all_marginal_densities(dens_2)..., "density_evals_2", img_prefix, title=L"True likelihood $\pi_2$", hidedecorations=true)
end

# ╔═╡ b5dea664-712e-4510-bdef-99bcad4514e9
function create_integral_fcn(temper_beta, obs_interface, prev_trimap, prev_trimap_pullback)
	x -> begin
		prefix = zeros(0,1)
		x_mat = collect(reshape(x, :, 1))
		pullback_x = Inverse(prev_trimap, prefix, x_mat)
		log_likelihood = -temper_beta*observe(obs_interface, pullback_x[:])/(2obs_noise_var)
		log_pullback = [0.]
		Distributions.logpdf!(log_pullback, prev_trimap_pullback, pullback_x)
		exp(log_likelihood - log_pullback[])
	end
end

# ╔═╡ 2644a831-d7a3-4623-a1f0-3ea20b255b8a
optimizer = Utils.Nesterov()

# ╔═╡ 7b0fc6f2-8590-4467-b584-3dc0bbfbab93
function create_quad_fig(pts, wts, level::Int)
	fig = Figure(size=(800,850))
	gl = fig[1,1] = GridLayout()
	pts_markersize = 20sqrt.(abs.(wts)/maximum(abs.(wts)))
	Utils.scattermat(pts, color=wts, add_hist=false, markersize = pts_markersize, lims=(-0.05,1.05), title=L"Quadrature, level $ %$level $", gridlayout = gl)
	Colorbar(fig[1,2], colorrange=extrema(wts))
	saveFigure("quad$level", fig)
	fig
end

# ╔═╡ 37396090-5b78-49d6-b24a-64c4ca243d87
function max_ESS(pts, wts, max_remove=5, rev=true)
	sp_wts = sortperm(wts; rev)
	wts_view = j->@view(wts[sp_wts[j:end]])
	ESS_calcs = map(j->sum(wts_view(j))^2/sum(abs2, wts_view(j)), 1:length(wts))
	j_start = min(max_remove+1, findmax(ESS_calcs)[2])
	pts_final = pts[:,sp_wts[j_start:end]]
	wts_final = wts[  sp_wts[j_start:end]]
	pts_final, wts_final
end

# ╔═╡ ac267cda-a9f8-4a1b-8526-0115a18d534c
begin
	temper_beta0=0.05
	tol0 = 1e-2
	N_eval0 = 100
	rng = Xoshiro(2840284)
end

# ╔═╡ 9ff1fa63-1a92-4ddd-bffd-e69e791d57b8
begin
	function integral_fcn0(x)
		exp(-temper_beta0*observe(obs_interfaces[1], collect(x))/(2obs_noise_var))
	end
	pts0_ref = Utils.qmc_points(rng, dim, N_eval0)
	eval_dict0 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts0_ref,2)
		eval_dict0[pts0_ref[:,j]] = integral_fcn0(pts0_ref[:,j])
	end

	@info "Total evaluations, step 0: $(length(eval_dict0))"
end

# ╔═╡ 40cddafe-7969-408d-9e01-31439e14eea1
begin
	wts0 = [eval_dict0[pts0_ref[:,j]] for j in axes(pts0_ref,2)]
	pts0_final, wts0_final = max_ESS(pts0_ref, wts0)
end

# ╔═╡ 8910481c-c767-426b-a2ae-723be0b1bb97
create_quad_fig(pts0_final, wts0_final, 0)

# ╔═╡ 52124005-c74a-47f9-9f52-c55ca8f52da5
begin
	total_order_0 = 4
	serialize_prefix_0 = joinpath(serial_prefix, "0/")
	if use_serialized
		trimap0 = Utils.deserialize_map(dim, serialize_prefix_0)
	else
		trimap0,_ = Utils.TrainTransport_UniformRef(total_order_0, pts0_final, wts0_final, maxiters=30, solver=optimizer, L2_penalty=Returns(1e-0), serialize_prefix=serialize_prefix_0)
	end
end

# ╔═╡ 67f01c1c-0d21-43fa-a496-ce2f28a4961a
pullback_trimap0 = Utils.PullbackDistribution(trimap0, ref_distribution);

# ╔═╡ e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
begin
	pullback_logpdf0 = nothing
	if use_serialized
		pullback_logpdf0_fname = Utils.find_most_recent_files(["pullback_logpdf0"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf0_fname[]) pullback_logpdf0
	else
		pullback_logpdf0 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf0, pullback_trimap0, fine_grid_pullback_mesh_mat)
		pullback_logpdf0 = reshape(pullback_logpdf0, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf0_fname = joinpath(img_prefix,"pullback_logpdf0_$(now()).jld2")
		@save pullback_logpdf0_fname pullback_logpdf0
	end
	marginals_1d_pullback0, marginals_2d_pullback0 = Utils.get_all_marginal_densities(exp.(pullback_logpdf0))
end

# ╔═╡ 07390648-cfa1-4605-8c83-afdf44eb77f0
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback0, marginals_2d_pullback0, "pullback_evals0", img_prefix, title=L"S^\sharp_0\eta", hidedecorations=true)

# ╔═╡ ab90d04f-2129-484e-9579-1d9a670862ed
begin
	marginals_1d_evals_0, marginals_2d_evals_0 = Utils.get_all_marginal_densities(exp.(-temper_beta0*fine_grid_obs[1]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_0, marginals_2d_evals_0, "target_evals0", img_prefix, title=L"\pi_0", hidedecorations=true)
end

# ╔═╡ 94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
begin
	kl_0_to_end = calculate_reverse_KL(pullback_trimap0, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_0^\sharp\eta\|\pi_6) = %$kl_0_to_end"
end

# ╔═╡ a83dfaa0-3f6c-4129-9d93-f201d7ac947f
N_samp_pullback0 = 5000; sample_pullback0 = Inverse(trimap0, zeros(0, N_samp_pullback0), rand(Xoshiro(204828), dim, N_samp_pullback0));

# ╔═╡ 72c5fbc9-3305-48d3-b534-f99a4fa8e05b
begin
	temper_beta1 = 0.075
	tol1 = 1e-2
	N_eval1 = 100
end

# ╔═╡ 68e79617-748c-46d6-81b9-a52a7f38bc1f
begin
	Random.seed!(rng, 28402834) # TODO: Remove. Just need reproducibility for now
	integral_fcn1 = create_integral_fcn(temper_beta1, obs_interfaces[1], trimap0, pullback_trimap0)
	
	pts1_ref = Utils.qmc_points(rng, dim, N_eval1)
	eval_dict1 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts1_ref,2)
		eval_dict1[pts1_ref[:,j]] = integral_fcn1(pts1_ref[:,j])
	end

	wts1 = [eval_dict1[pts1_ref[:,j]] for j in axes(pts1_ref,2)]
	wts1 ./= sum(wts1)
	pts1 = Inverse(trimap0, zeros(0, N_eval1), pts1_ref)
	@info "Level 1 total evaluations: $(length(eval_dict1))"
end;

# ╔═╡ 161fef35-4b34-42e9-a87d-3ff663f5065e
begin
	pts1_final, wts1_final = max_ESS(pts1, wts1)
end

# ╔═╡ 9a9b30e7-e671-4c7d-b49e-f03b45207393
create_quad_fig(pts1_final, wts1_final, 1)

# ╔═╡ ca85129d-b642-4615-ab48-63c183733fa2
begin
	total_order_1 = 5
	serialize_prefix_1 = joinpath(img_prefix, "serial/1/")
	if use_serialized
		trimap1 = Utils.deserialize_map(dim, serialize_prefix_1)
	else
		trimap1,_ = Utils.TrainTransport_UniformPullbackRef(total_order_1, pts1_final, wts1_final, trimap0, maxiters=25, solver=optimizer, L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_1)
	end
end

# ╔═╡ 70d965db-90a7-48a2-a4a9-312e8255eb18
begin
	trimap1_comp = ComposedMap([trimap1, trimap0])
	pullback_trimap1 = Utils.PullbackDistribution(trimap1_comp, ref_distribution)
	md"Now we create $\overline{S}_1 = \overline{S}_0\circ S_1$"
end

# ╔═╡ 1e14bdd4-bb10-42c4-8c5c-101edbe001fe
begin
	pullback_logpdf1 = nothing
	if use_serialized
		pullback_logpdf1_fname = Utils.find_most_recent_files(["pullback_logpdf1"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf1_fname[]) pullback_logpdf1
	else
		pullback_logpdf1 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf1, pullback_trimap1, fine_grid_pullback_mesh_mat)
		pullback_logpdf1 = reshape(pullback_logpdf1, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf1_fname = joinpath(img_prefix,"pullback_logpdf1_$(now()).jld2")
		@save pullback_logpdf1_fname pullback_logpdf1
	end
	marginals_1d_pullback1, marginals_2d_pullback1 = Utils.get_all_marginal_densities(exp.(pullback_logpdf1))
end;

# ╔═╡ 3d8dc5fe-1829-46db-9217-18ca44bbd186
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback1, marginals_2d_pullback1, "pullback_evals1", img_prefix, title=L"\overline{S}^\sharp_1\eta", hidedecorations=true)

# ╔═╡ 513cfda0-4736-4428-96ab-6bb326e6beee
begin
	marginals_1d_evals_1, marginals_2d_evals_1 = Utils.get_all_marginal_densities(exp.(-temper_beta1*fine_grid_obs[1]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_1, marginals_2d_evals_1, "target_evals1", img_prefix, title=L"\pi_1", hidedecorations=true)
end

# ╔═╡ 26beb364-5048-4780-831c-bb058ab5cdd1
begin
	kl_1_to_end = calculate_reverse_KL(pullback_trimap1, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_1^\sharp\eta\|\pi_6) = %$kl_1_to_end"
end

# ╔═╡ 5bb4379d-7167-4953-b837-43e5464d02a8
begin
	tol2 = 1e-2
	temper_beta2 = 0.5
	N_eval2 = 100
end

# ╔═╡ 99e4934c-8869-4936-a743-7f0b77eab75e
begin
	Random.seed!(rng, 2948204) #TODO: Remove, just needed for now
	integral_fcn2 = create_integral_fcn(temper_beta2, obs_interfaces[2], trimap1_comp, pullback_trimap1)
	
	pts2_ref = Utils.qmc_points(rng, dim, N_eval2)
	eval_dict2 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts2_ref,2)
		eval_dict2[pts2_ref[:,j]] = integral_fcn2(pts2_ref[:,j])
	end

	wts2 = [eval_dict2[pts2_ref[:,j]] for j in axes(pts2_ref,2)]
	wts2 ./= sum(wts2)
	pts2 = Inverse(trimap1_comp, zeros(0, N_eval2), pts2_ref)
	@info "Level 2 total evaluations: $(length(eval_dict2))"
end

# ╔═╡ 6306dc44-ebe1-47e1-b502-769234e42806
pts2_final, wts2_final = max_ESS(pts2, wts2)

# ╔═╡ c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
create_quad_fig(pts2_final, wts2_final, 2)

# ╔═╡ 06dea2c7-f47a-4205-8956-9bdbaf45b2ca
begin
	total_order_2 = 4
	serialize_prefix_2 = joinpath(img_prefix, "serial/2/")
	if use_serialized
		trimap2 = Utils.deserialize_map(dim, serialize_prefix_2)
	else
		trimap2,_ = Utils.TrainTransport_UniformPullbackRef(total_order_2, pts2_final, wts2_final, trimap1_comp, maxiters=50, solver=optimizer, L2_penalty=Returns(1e-7), serialize_prefix=serialize_prefix_2)
	end
end

# ╔═╡ 4c29437a-ce14-4c4f-8aa2-63b1010d24ed
begin
	trimap2_comp = ComposedMap([trimap2, trimap1, trimap0])
	pullback_trimap2 = Utils.PullbackDistribution(trimap2_comp, ref_distribution)
	md"Now we create $\overline{S}_2 = \overline{S}_1\circ S_2$"
end

# ╔═╡ fc8df1a3-0383-4979-89b8-8dd79c5272be
begin
	pullback_logpdf2 = nothing
	if use_serialized
		pullback_logpdf2_fname = Utils.find_most_recent_files(["pullback_logpdf2"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf2_fname[]) pullback_logpdf2
	else
		pullback_logpdf2 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf2, pullback_trimap2, fine_grid_pullback_mesh_mat)
		pullback_logpdf2 = reshape(pullback_logpdf2, ntuple(Returns(N_pullback_1d), dim))
		pullback_logpdf2_fname = joinpath(img_prefix,"pullback_logpdf2_$(now()).jld2")
		@save pullback_logpdf2_fname pullback_logpdf2
	end
	marginals_1d_pullback2, marginals_2d_pullback2 = Utils.get_all_marginal_densities(exp.(pullback_logpdf2))
end

# ╔═╡ 15bdf595-4d90-4f9a-8646-33c48c969138
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback2, marginals_2d_pullback2, "pullback_evals2", img_prefix, title=L"\overline{S}^\sharp_2\eta", hidedecorations=true)

# ╔═╡ 74d6d989-e07a-4bdb-bf40-7f8e47b634fe
begin
	marginals_1d_evals_2, marginals_2d_evals_2 = Utils.get_all_marginal_densities(exp.(-temper_beta2*fine_grid_obs[2]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_2, marginals_2d_evals_2, "target_evals2", img_prefix, title=L"\pi_2", hidedecorations=true)
end

# ╔═╡ 554f6b74-c564-4020-92bc-fdf5b96d9d9f
begin
	tol3 = 1e-2
	temper_beta3 = 0.6
	N_eval3 = 100 #typemax(Int)
end

# ╔═╡ 99a6cf56-61b9-4706-8a4b-4c071724ab1d
begin
	Random.seed!(rng, 745826) #TODO: Remove, just needed for now
	integral_fcn3 = create_integral_fcn(temper_beta3, obs_interfaces[3], trimap2_comp, pullback_trimap2)

	pts3_ref = Utils.qmc_points(rng, dim, N_eval3)
	eval_dict3 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts3_ref,2)
		eval_dict3[pts3_ref[:,j]] = integral_fcn3(pts3_ref[:,j])
	end
	
	wts3 = [eval_dict3[pts3_ref[:,j]] for j in axes(pts3_ref,2)]
	pts3 = Inverse(trimap2_comp, zeros(0, N_eval3), pts3_ref)
	@info "Level 3 total evaluations: $(length(eval_dict3))"
end

# ╔═╡ d3c3d6ba-daa9-4b37-ae63-977bc0d79206
pts3_final, wts3_final = max_ESS(pts3, wts3)

# ╔═╡ 28ac1661-1267-4447-a658-7ffec730c7da
wts3_final ./= sum(wts3_final)

# ╔═╡ 372d3efe-41e5-4799-96aa-0c8b92f624e1
create_quad_fig(pts3_final, wts3_final, 3)

# ╔═╡ 9d970a78-3593-4c27-af6d-3fcc7a91ca63
begin
	total_order_3 = 3
	serialize_prefix_3 = joinpath(img_prefix, "serial/3/")
	if use_serialized
		trimap3 = Utils.deserialize_map(dim, serialize_prefix_3)
	else
		trimap3,_ = Utils.TrainTransport_UniformPullbackRef(total_order_3, pts3_final, wts3_final, trimap2_comp, maxiters=50, solver=optimizer, L2_penalty=Returns(1e-7), serialize_prefix=serialize_prefix_3)
	end
end

# ╔═╡ 367e0455-666c-4e1d-b7b9-1bff5bd594df
begin
	trimap3_comp = ComposedMap([trimap3, trimap2, trimap1, trimap0])
	pullback_trimap3 = Utils.PullbackDistribution(trimap3_comp, ref_distribution)
	md"Now we create $\overline{S}_3 = \overline{S}_2\circ S_3$"
end

# ╔═╡ 5ba922c8-2d98-42be-8b8d-0078451859df
begin
	pullback_logpdf3 = nothing
	if use_serialized
		pullback_logpdf3_fname = Utils.find_most_recent_files(["pullback_logpdf3"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf3_fname[]) pullback_logpdf3
	else
		pullback_logpdf3 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf3, pullback_trimap3, fine_grid_pullback_mesh_mat)
		pullback_logpdf3 = reshape(pullback_logpdf3, ntuple(Returns(N_pullback_1d), dim))
		pullback_logpdf3_fname = joinpath(img_prefix,"pullback_logpdf3_$(now()).jld2")
		@save pullback_logpdf3_fname pullback_logpdf3
	end
	marginals_1d_pullback3, marginals_2d_pullback3 = Utils.get_all_marginal_densities(exp.(pullback_logpdf3))
end

# ╔═╡ e13c3ed4-03cf-49a7-8b46-5485b05ef82d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback3, marginals_2d_pullback3, "pullback_evals3", img_prefix, title=L"\overline{S}^\sharp_3\eta", hidedecorations=true)

# ╔═╡ d8881047-8adf-4dc8-9f45-65668711a08c
begin
	marginals_1d_evals_3, marginals_2d_evals_3 = Utils.get_all_marginal_densities(exp.(-temper_beta3*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_3, marginals_2d_evals_3, "target_evals3", img_prefix, title=L"\pi_3", hidedecorations=true)
end

# ╔═╡ 91e6271f-23a1-4885-bc9e-8e3b1285e869
begin
	kl_3_to_end = calculate_reverse_KL(pullback_trimap3, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_3^\sharp\eta\|\pi_6) = %$kl_3_to_end"
end

# ╔═╡ b2b5050b-6414-48cf-9cd2-4ee3971a17d8
begin
	tol4 = 1e-2
	temper_beta4 = 0.8
	N_eval4 = 100 #typemax(Int)
end

# ╔═╡ 9bb443ef-7912-434d-8480-db0da7b24eaa
begin
	Random.seed!(rng, 626491) #TODO: Remove, just needed for now
	integral_fcn4 = create_integral_fcn(temper_beta4, obs_interfaces[3], trimap3_comp, pullback_trimap3)
	
	pts4_ref = Utils.qmc_points(rng, dim, N_eval4)
	eval_dict4 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts4_ref,2)
		eval_dict4[pts4_ref[:,j]] = integral_fcn4(pts4_ref[:,j])
	end
	
	wts4 = [eval_dict4[pts4_ref[:,j]] for j in axes(pts4_ref,2)]
	pts4 = Inverse(trimap3_comp, zeros(0, N_eval4), pts4_ref)
	@info "Level 4 total evaluations: $(length(eval_dict4))"
end

# ╔═╡ 4967b49b-bfb4-4027-9399-4eeaf0e3ca8d
pts4_final, wts4_final = max_ESS(pts4, wts4)

# ╔═╡ 192acfca-c9ad-4f9e-8f0c-9ddba31bf7ad
wts4_final ./= sum(wts4_final)

# ╔═╡ 5cb2cd8e-68b9-455f-a260-870c4b9febb6
create_quad_fig(pts4_final, wts4_final, 4)

# ╔═╡ 3d62c797-da94-4c89-aac0-c8833e27825a
begin
	total_order_4 = 4
	serialize_prefix_4 = joinpath(img_prefix, "serial/4/")
	if use_serialized
		trimap4 = Utils.deserialize_map(dim, serialize_prefix_4)
	else
		trimap4,_ = Utils.TrainTransport_UniformPullbackRef(total_order_4, pts4_final, wts4_final, trimap3_comp, maxiters=100, solver=optimizer, L2_penalty=Returns(1e-3), serialize_prefix=serialize_prefix_4)
	end
end

# ╔═╡ 2e2cda05-7323-4e90-9cb0-7f742006e459
begin
	trimap4_comp = ComposedMap([trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap4 = Utils.PullbackDistribution(trimap4_comp, ref_distribution)
	md"Now we create $\overline{S}_4 = \overline{S}_3\circ S_4$"
end

# ╔═╡ 124792a4-d6f1-4ddb-98d1-c970affdb126
begin
	pullback_logpdf4 = nothing
	if use_serialized
		pullback_logpdf4_fname = Utils.find_most_recent_files(["pullback_logpdf4"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf4_fname[]) pullback_logpdf4
	else
		pullback_logpdf4 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf4, pullback_trimap4, fine_grid_pullback_mesh_mat)
		pullback_logpdf4 = reshape(pullback_logpdf4, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf4_fname = joinpath(img_prefix,"pullback_logpdf4_$(now()).jld2")
		@save pullback_logpdf4_fname pullback_logpdf4
	end
	marginals_1d_pullback4, marginals_2d_pullback4 = Utils.get_all_marginal_densities(exp.(pullback_logpdf4))
end

# ╔═╡ 4c690818-98eb-4253-a0f1-69065c7962e6
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback4, marginals_2d_pullback4, "pullback_evals4", img_prefix, title=L"\overline{S}^\sharp_4\eta", hidedecorations=true)

# ╔═╡ eab00444-53e7-4aca-8292-3594a63666db
begin
	marginals_1d_evals_4, marginals_2d_evals_4 = Utils.get_all_marginal_densities(exp.(-temper_beta4*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_4, marginals_2d_evals_4, "target_evals4", img_prefix, title=L"\pi_4", hidedecorations=true)
end

# ╔═╡ 1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
begin
	kl_4_to_end = calculate_reverse_KL(pullback_trimap4, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_4^\sharp\eta\|\pi_6) = %$kl_4_to_end"
end

# ╔═╡ 23e6a4e0-bdfe-4b45-bf2f-d20e116e05f9
"Create nested leja rule on [0,1] without zero weights"
function leja01_closed_nested_new(level)
	leja01_closed_nested(level+(level>1))
end

# ╔═╡ 2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
begin
	temper_beta5 = 0.9
	N_eval5 = 100
	tol5=1e-2
end

# ╔═╡ 5af8ea11-ebc2-488b-8e20-34203204ae62
begin
	Random.seed!(rng, 1018294) #TODO: Remove, just needed for now
	integral_fcn5 = create_integral_fcn(temper_beta5, obs_interfaces[3], trimap4_comp, pullback_trimap4)
	
	pts5_ref = Utils.qmc_points(rng, dim, N_eval5)
	eval_dict5 = Dict{Vector{Float64},Float64}()
	@progress for j in axes(pts5_ref,2)
		eval_dict5[pts5_ref[:,j]] = integral_fcn5(pts5_ref[:,j])
	end
	
	wts5 = [eval_dict5[pts5_ref[:,j]] for j in axes(pts5_ref,2)]
	pts5 = Inverse(trimap4_comp, zeros(0, N_eval5), pts5_ref)
	
	@info "Level 5 total evaluations: $(length(eval_dict5))"
end

# ╔═╡ 4102eb73-e37a-4c40-b042-4e68bb49243f
pts5_final, wts5_final = max_ESS(pts5, wts5)

# ╔═╡ 76c3bfa2-3825-4804-a9c9-c79a157a6c3b
wts5_final ./= sum(wts5_final)

# ╔═╡ e05eb9d8-5c9e-4da1-a7a5-7fd6f5daad97
# begin
# 	integral_fcn5 = create_integral_fcn(temper_beta5, obs_interfaces[3], trimap4_comp, pullback_trimap4)
# 	mset5 = MultiIndexing.CreateTotalOrder(dim, 1)
# 	asg5 = AdaptiveSparseGrid(mset5, leja01_closed_nested_new, tol=tol5, max_fcn_evals=N_eval5)
# 	result5, eval_dict5, final_pts5_ref, final_wts5_ref = adaptiveIntegrate!(asg5, integral_fcn5, verbose=true)
# 	wts5_final = [eval_dict5[final_pts5_ref[:,j]] for j in axes(final_pts5_ref,2)]
# 	wts5_final ./= sum(wts5_final)
# 	pts5_final = Inverse(trimap4_comp, zeros(0, length(final_wts5_ref)), final_pts5_ref)
# 	@info "Level 5 total evaluations: $(length(eval_dict5))"
# 	@info "" length(eval_dict5)
# end

# ╔═╡ c0accf21-63bb-4e78-8998-8aca6ad87eca
create_quad_fig(pts5_final, wts5_final, 5)

# ╔═╡ bf9b8786-2ef2-4b7e-97b2-27922a5c2578
begin
	total_order_5 = 3
	serialize_prefix_5 = joinpath(img_prefix, "serial/5/")
	if !use_serialized
		trimap5 = Utils.deserialize_map(dim, serialize_prefix_5)
	else
		trimap5,_ = Utils.TrainTransport_UniformPullbackRef(total_order_5, pts5_final, wts5_final, trimap4_comp, maxiters=20, solver=optimizer, L2_penalty=Returns(1e-1), serialize_prefix=serialize_prefix_5)
	end
end

# ╔═╡ f1a09fd3-1005-4108-8458-9c3085f99a57
begin
	trimap5_comp = ComposedMap([trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap5 = Utils.PullbackDistribution(trimap5_comp, ref_distribution)
	md"Now we create $\overline{S}_5 = \overline{S}_4\circ S_5$"
end

# ╔═╡ 6f89efd6-eb60-4c55-a680-c62917ba4a90
begin
	kl_2_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_2^\sharp\eta\|\pi_6) = %$kl_2_to_end"
end

# ╔═╡ a8eccd02-4573-4a57-aff4-172d29018c27
begin
	pullback_logpdf5 = nothing
	if !use_serialized
		pullback_logpdf5_fname = Utils.find_most_recent_files(["pullback_logpdf5"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf5_fname[]) pullback_logpdf5
	else
		pullback_logpdf5 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf5, pullback_trimap5, fine_grid_pullback_mesh_mat)
		pullback_logpdf5 = reshape(pullback_logpdf5, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf5_fname = joinpath(img_prefix,"pullback_logpdf5_$(now()).jld2")
		@save pullback_logpdf5_fname pullback_logpdf5
	end
	marginals_1d_pullback5, marginals_2d_pullback5 = Utils.get_all_marginal_densities(exp.(pullback_logpdf5))
end

# ╔═╡ abad2a4d-5603-449b-8d15-0f8c60438c4d
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback5, marginals_2d_pullback5, "pullback_evals5", img_prefix, title=L"\overline{S}^\sharp_5\eta", hidedecorations=true)

# ╔═╡ cbf82fe9-e1d5-4aea-9136-73756395c336
begin
	marginals_1d_evals_5, marginals_2d_evals_5 = Utils.get_all_marginal_densities(exp.(-temper_beta5*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_5, marginals_2d_evals_5, "target_evals5", img_prefix, title=L"\pi_5", hidedecorations=true)
end

# ╔═╡ b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
begin
	kl_5_to_end = calculate_reverse_KL(pullback_trimap5, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_5^\sharp\eta\|\pi_6) = %$kl_5_to_end"
end

# ╔═╡ 025c6e16-1879-4457-a0de-e0cf5b969bc8
begin
	temper_beta6 = 1.0
	N_eval6=typemax(Int)
	tol6=3e-2
end

# ╔═╡ c025f020-a302-4910-b438-5393cd36e7c5
"Create nested leja rule on (0,1) without zero weights"
function leja01_open_nested_new(level)
	leja01_open(level+1+(level>0)*4)
end

# ╔═╡ cc07741f-2b96-448f-bf7a-687596d80c00
begin
	integral_fcn6 = create_integral_fcn(temper_beta6, obs_interfaces[3], trimap5_comp, pullback_trimap5)
	mset6 = MultiIndexing.CreateTotalOrder(dim, 1)
	asg6 = AdaptiveSparseGrid(mset6, gausspatterson01_nested, tol=tol6, max_fcn_evals=N_eval6)
	result6, eval_dict6, final_pts6_ref, final_wts6_ref = adaptiveIntegrate!(asg6, integral_fcn6, verbose=true)
	
	@info "" length(eval_dict6)
end

# ╔═╡ 45a00474-91ab-424c-8099-472c39f82fd8
begin
	wts6_final = [eval_dict6[final_pts6_ref[:,j]] for j in axes(final_pts6_ref,2)]
	wts6_final ./= sum(wts6_final)
	pts6_final = Inverse(trimap5_comp, zeros(0, length(final_wts6_ref)), final_pts6_ref)
	@info "Level 6 total evaluations: $(length(eval_dict6))"
end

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
	total_order_6 = 4
	serialize_prefix_6 = joinpath(img_prefix, "serial/6/")
	if !use_serialized
		trimap6 = Utils.deserialize_map(dim, serialize_prefix_6)
	else
		trimap6,_ = Utils.TrainTransport_UniformPullbackRef(total_order_6, pts6_final, wts6_final, trimap5_comp, maxiters=20, solver=optimizer, L2_penalty=Returns(1e-7), serialize_prefix=serialize_prefix_6)
	end
end

# ╔═╡ 61e98f1b-0068-46d4-a804-253eb6625009
begin
	trimap6_comp = ComposedMap([trimap6, trimap5, trimap4, trimap3, trimap2, trimap1, trimap0])
	pullback_trimap6 = Utils.PullbackDistribution(trimap6_comp, ref_distribution)
	md"Now we create $\overline{S}_6 = \overline{S}_5\circ S_6$"
end

# ╔═╡ 21091000-6167-4488-a6c1-866435daa91e
begin
	pullback_logpdf6 = nothing
	if !use_serialized
		pullback_logpdf6_fname = Utils.find_most_recent_files(["pullback_logpdf6"], readdir(img_prefix), "jld2")
		@load joinpath(img_prefix,pullback_logpdf6_fname[]) pullback_logpdf6
	else
		pullback_logpdf6 = zeros(size(fine_grid_pullback_mesh_mat,2))
		Distributions.logpdf!(pullback_logpdf6, pullback_trimap6, fine_grid_pullback_mesh_mat)
		pullback_logpdf6 = reshape(pullback_logpdf6, ntuple(_->length(fine_grid_pullback), dim))
		pullback_logpdf6_fname = joinpath(img_prefix,"pullback_logpdf6_$(now()).jld2")
		@save pullback_logpdf6_fname pullback_logpdf6
	end
	marginals_1d_pullback6, marginals_2d_pullback6 = Utils.get_all_marginal_densities(exp.(pullback_logpdf6))
end

# ╔═╡ 4451a7a7-1335-42ee-a50c-5fea7c3e6fd3
marginals_1d_pullback6

# ╔═╡ e1840887-3764-465a-90cb-f3cc81f18808
Utils.CreateMarginalDensityPlot(dim, fine_grid_pullback, marginals_1d_pullback6, marginals_2d_pullback6, "pullback_evals6", img_prefix, title=L"\overline{S}^\sharp_6\eta", hidedecorations=true)

# ╔═╡ a138715c-1821-4864-b350-7cd1465a47ae
begin
	marginals_1d_evals_6, marginals_2d_evals_6 = Utils.get_all_marginal_densities(exp.(-temper_beta6*fine_grid_obs[3]/(2*obs_noise_var)))
	Utils.CreateMarginalDensityPlot(dim, fine_grid, marginals_1d_evals_6, marginals_2d_evals_6, "target_evals6", img_prefix, title=L"\pi_6", hidedecorations=true)
end

# ╔═╡ c0d863ba-68db-443a-8970-556cc7b6374a
begin
	kl_6_to_end = calculate_reverse_KL(pullback_trimap6, reference_quad_points[end], reference_quad_weights[end], reference_quad_evals[end], 1., obs_noise_var)
	L"$D_{KL}(\overline{S}_6^\sharp\eta\|\pi_6) = %$kl_6_to_end"
end

# ╔═╡ fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
N_eval0+N_eval1+N_eval2+N_eval3+N_eval4+N_eval5+length(final_wts6_ref)

# ╔═╡ 753f9309-4176-4f0f-b17c-c74189183bb5
N_samp_pullback = 5000; samp_pullback = Inverse(trimap6, zeros(0,N_samp_pullback), rand(Xoshiro(84028), dim, N_samp_pullback))

# ╔═╡ 2397e166-2875-47c3-9d33-ebb5c86c376f
scatter(samp_pullback[3:4,:], color=(:red,0.2))

# ╔═╡ dae7a0f7-4edd-424e-9368-9dddefb8aa93
mean(samp_pullback, dims=2)[:]

# ╔═╡ e01ef9f5-9129-47b1-a0bb-04343c8804fe
begin
	likelihood_wts = exp.(-reference_quad_evals[3]/(2obs_noise_var))
	posterior_wts = likelihood_wts .* reference_quad_weights[3]
	posterior_wts ./= sum(posterior_wts)
	posterior_pts = reference_quad_points[3]
end

# ╔═╡ 3e744250-468f-4b07-8683-75183426c926
posterior_pts*posterior_wts

# ╔═╡ 0d4066b1-2268-4fb6-9885-7cf7c124c2a4
function simple_marginalize(pts, wts)
	margin_pts = []
	margin_wts = []
	for (j,(pt, wt)) in enumerate(zip(eachcol(pts), wts))
		pt = collect(pt)
		margin_idx = findfirst(isequal(pt), margin_pts)
		if isnothing(margin_idx)
			push!(margin_pts, pt)
			push!(margin_wts, wt)
		end
	end
	reduce(hcat, margin_pts), margin_wts
end

# ╔═╡ f7ee6b75-6950-4d0a-a934-f2e0555bfaa1
posterior1_pts, posterior1_wts = simple_marginalize(posterior_pts[1:2,:], posterior_wts)

# ╔═╡ 03b10b8e-8c0a-4265-bef3-855dbc7815fc
contourf(posterior1_pts[1,:], posterior1_pts[2,:], posterior1_wts)

# ╔═╡ 29de8828-33d5-4b15-a37c-de1830cdd12e
scatter(posterior1_pts, color=(:blue, 0.4), markersize=15sqrt.(posterior1_wts/maximum(posterior1_wts)))

# ╔═╡ 9f6cfedb-61db-4e5c-9dee-61e2df901ce0
posterior_pts*posterior_wts

# ╔═╡ 2f1891b7-b583-44b1-9371-bb0331f11b9b
pts6_final*wts6_final

# ╔═╡ Cell order:
# ╠═25ce2fb0-6648-11ef-3117-4f9b1e0c843d
# ╟─74d79cee-b1e6-42da-b9cb-3a3e1fa4e93d
# ╠═d1458acf-bbe5-4ec4-a352-94f31faf2c0e
# ╠═db34c892-49c5-41e8-a8c2-f410a7c24409
# ╠═baf4a341-c305-4408-adf0-7c16d581b857
# ╟─f3367696-08b2-4f42-b08f-7927e66cf69b
# ╟─11a5299d-dad8-4007-9374-ed9bc2352276
# ╟─898059fd-fa4f-40c6-a2eb-8401608c6eda
# ╟─06db06c0-ff82-4f67-8621-f40ecada6717
# ╟─379888b9-ea65-4b36-ae75-811a622bc573
# ╟─0f6555dd-20e5-4d1c-ade0-e152a48a3c32
# ╠═b5dea664-712e-4510-bdef-99bcad4514e9
# ╠═2644a831-d7a3-4623-a1f0-3ea20b255b8a
# ╠═7b0fc6f2-8590-4467-b584-3dc0bbfbab93
# ╠═37396090-5b78-49d6-b24a-64c4ca243d87
# ╠═ac267cda-a9f8-4a1b-8526-0115a18d534c
# ╠═9ff1fa63-1a92-4ddd-bffd-e69e791d57b8
# ╠═40cddafe-7969-408d-9e01-31439e14eea1
# ╟─8910481c-c767-426b-a2ae-723be0b1bb97
# ╠═52124005-c74a-47f9-9f52-c55ca8f52da5
# ╠═67f01c1c-0d21-43fa-a496-ce2f28a4961a
# ╠═e163ffb1-8aa2-4c2f-95f3-5feb9bed793e
# ╟─07390648-cfa1-4605-8c83-afdf44eb77f0
# ╟─ab90d04f-2129-484e-9579-1d9a670862ed
# ╟─94d86e1b-2cb5-4e08-9ec6-26ea77ded62c
# ╠═a83dfaa0-3f6c-4129-9d93-f201d7ac947f
# ╠═72c5fbc9-3305-48d3-b534-f99a4fa8e05b
# ╠═68e79617-748c-46d6-81b9-a52a7f38bc1f
# ╠═161fef35-4b34-42e9-a87d-3ff663f5065e
# ╟─9a9b30e7-e671-4c7d-b49e-f03b45207393
# ╠═ca85129d-b642-4615-ab48-63c183733fa2
# ╠═70d965db-90a7-48a2-a4a9-312e8255eb18
# ╠═1e14bdd4-bb10-42c4-8c5c-101edbe001fe
# ╟─3d8dc5fe-1829-46db-9217-18ca44bbd186
# ╠═513cfda0-4736-4428-96ab-6bb326e6beee
# ╠═4451a7a7-1335-42ee-a50c-5fea7c3e6fd3
# ╟─26beb364-5048-4780-831c-bb058ab5cdd1
# ╠═5bb4379d-7167-4953-b837-43e5464d02a8
# ╠═99e4934c-8869-4936-a743-7f0b77eab75e
# ╠═6306dc44-ebe1-47e1-b502-769234e42806
# ╟─c5a9edb8-0e3a-4e0c-951a-20cecb6e52a4
# ╠═06dea2c7-f47a-4205-8956-9bdbaf45b2ca
# ╠═4c29437a-ce14-4c4f-8aa2-63b1010d24ed
# ╠═fc8df1a3-0383-4979-89b8-8dd79c5272be
# ╟─15bdf595-4d90-4f9a-8646-33c48c969138
# ╟─74d6d989-e07a-4bdb-bf40-7f8e47b634fe
# ╟─6f89efd6-eb60-4c55-a680-c62917ba4a90
# ╠═554f6b74-c564-4020-92bc-fdf5b96d9d9f
# ╠═99a6cf56-61b9-4706-8a4b-4c071724ab1d
# ╠═d3c3d6ba-daa9-4b37-ae63-977bc0d79206
# ╠═28ac1661-1267-4447-a658-7ffec730c7da
# ╟─372d3efe-41e5-4799-96aa-0c8b92f624e1
# ╠═9d970a78-3593-4c27-af6d-3fcc7a91ca63
# ╠═367e0455-666c-4e1d-b7b9-1bff5bd594df
# ╠═5ba922c8-2d98-42be-8b8d-0078451859df
# ╟─e13c3ed4-03cf-49a7-8b46-5485b05ef82d
# ╟─d8881047-8adf-4dc8-9f45-65668711a08c
# ╟─91e6271f-23a1-4885-bc9e-8e3b1285e869
# ╠═b2b5050b-6414-48cf-9cd2-4ee3971a17d8
# ╠═9bb443ef-7912-434d-8480-db0da7b24eaa
# ╠═4967b49b-bfb4-4027-9399-4eeaf0e3ca8d
# ╠═192acfca-c9ad-4f9e-8f0c-9ddba31bf7ad
# ╟─5cb2cd8e-68b9-455f-a260-870c4b9febb6
# ╠═3d62c797-da94-4c89-aac0-c8833e27825a
# ╠═2e2cda05-7323-4e90-9cb0-7f742006e459
# ╠═124792a4-d6f1-4ddb-98d1-c970affdb126
# ╟─4c690818-98eb-4253-a0f1-69065c7962e6
# ╟─eab00444-53e7-4aca-8292-3594a63666db
# ╟─1a3663e9-686a-4b94-8d9b-f2cb9dab41ad
# ╠═23e6a4e0-bdfe-4b45-bf2f-d20e116e05f9
# ╠═2a60aa0c-4aec-4f54-a5d5-cdc81d338dcb
# ╠═5af8ea11-ebc2-488b-8e20-34203204ae62
# ╠═4102eb73-e37a-4c40-b042-4e68bb49243f
# ╠═76c3bfa2-3825-4804-a9c9-c79a157a6c3b
# ╠═e05eb9d8-5c9e-4da1-a7a5-7fd6f5daad97
# ╟─c0accf21-63bb-4e78-8998-8aca6ad87eca
# ╠═bf9b8786-2ef2-4b7e-97b2-27922a5c2578
# ╠═f1a09fd3-1005-4108-8458-9c3085f99a57
# ╠═a8eccd02-4573-4a57-aff4-172d29018c27
# ╟─abad2a4d-5603-449b-8d15-0f8c60438c4d
# ╟─cbf82fe9-e1d5-4aea-9136-73756395c336
# ╟─b2458b5c-0e5c-41a2-a7e9-8547ca2b5d36
# ╠═025c6e16-1879-4457-a0de-e0cf5b969bc8
# ╠═c025f020-a302-4910-b438-5393cd36e7c5
# ╠═cc07741f-2b96-448f-bf7a-687596d80c00
# ╠═45a00474-91ab-424c-8099-472c39f82fd8
# ╟─f0218058-d1a4-4b70-b1dd-0aa0375bf47c
# ╠═1c29244f-b0dc-4278-98c3-08ab03b02130
# ╠═7b21a62a-b0c9-4fd5-9fab-4a4b20dd2c30
# ╠═61e98f1b-0068-46d4-a804-253eb6625009
# ╠═21091000-6167-4488-a6c1-866435daa91e
# ╠═e1840887-3764-465a-90cb-f3cc81f18808
# ╠═a138715c-1821-4864-b350-7cd1465a47ae
# ╠═c0d863ba-68db-443a-8970-556cc7b6374a
# ╠═fc5d3f52-d1f5-4f46-a22f-9da8ea3a2df7
# ╠═753f9309-4176-4f0f-b17c-c74189183bb5
# ╠═2397e166-2875-47c3-9d33-ebb5c86c376f
# ╠═dae7a0f7-4edd-424e-9368-9dddefb8aa93
# ╠═e01ef9f5-9129-47b1-a0bb-04343c8804fe
# ╠═3e744250-468f-4b07-8683-75183426c926
# ╠═0d4066b1-2268-4fb6-9885-7cf7c124c2a4
# ╠═f7ee6b75-6950-4d0a-a934-f2e0555bfaa1
# ╠═03b10b8e-8c0a-4265-bef3-855dbc7815fc
# ╠═29de8828-33d5-4b15-a37c-de1830cdd12e
# ╠═9f6cfedb-61db-4e5c-9dee-61e2df901ce0
# ╠═2f1891b7-b583-44b1-9371-bb0331f11b9b
