using Printf, Markdown, CairoMakie, ProgressLogging

minimal_theme = theme_minimal()
update_theme!(minimal_theme, axis=(;limits=(0.,1.,0.,1.), aspect=1.), size=(500,500), fontsize=16)

"""
    scattermat(dataset;markersize=2,color=:red, gridlayout=nothing, row_offset=0, col_offset=0, kwargs...)
Scatterplot matrix of dataset, where each row is a variable and each column is a sample.
"""
function scattermat(dataset; markersize=2, color=:red, bins=50, gridlayout=nothing, row_offset=0, col_offset=0, add_hist=true, lims=nothing, title=nothing, opacity=nothing, kwargs...)
    n = size(dataset, 1)
    fig = nothing
    gg = gridlayout
    if isnothing(gg)
        fig = Figure(size=(600,600))
        gg = fig[1, 1] = GridLayout()
    end
    margin = 1.1 * abs(-(extrema(abs.(dataset))...))
    if isnothing(lims)
        lims = collect(extrema(dataset))
        lims[1] = (lims[1] > 0 ? 0.9 : 1.1) * lims[1]
        lims[2] = (lims[2] < 0 ? 0.9 : 1.1) * lims[2]
    end
    for i in 1:n
        for j in 1:i
            i == j && !add_hist && continue
            ax = Axis(gg[i+row_offset-Int(!add_hist), j+col_offset], aspect=1.)
            ax.aspect = 1.0
            if i == j
                hist!(ax, dataset[i, :]; color, bins, kwargs...)
                xlims!(ax, lims[1], lims[2])
            else
                col = isnothing(opacity) ? color : (color, opacity)
                scatter!(ax, dataset[j, :], dataset[i, :], color=col; markersize, kwargs...)
                xlims!(ax, lims[1], lims[2])
                ylims!(ax, lims[1], lims[2])
            end
            hidedecorations!(ax)
        end
    end
    colgap!(gg, 5)
    rowgap!(gg, 5)
    if !isnothing(title)
        Label(gg[0, :], title, fontsize=20)
    end
    isnothing(fig) ? gridlayout : fig
end

function get_all_marginal_densities(observations)
    d = ndims(observations)
    dims = 1:d
    N = size(observations, 1)
    @assert all(size(observations) .== N)
    marginals_1d = Matrix{Float64}(undef, N, d)
    marginals_2d = Array{Float64,3}(undef, N, N, d * (d - 1) ÷ 2)
    marginalize_over = fill(true, d)
    for j in 1:d
        marginalize_over[j] = false
        marginals_1d[:, j] .= mean(observations, dims=dims[marginalize_over])[:]
        for i = 1:j-1
            marginalize_over[i] = false
            idx = ((j - 1) * (j - 2)) ÷ 2 + i
            marginals_2d[:, :, idx] = reshape(mean(observations, dims=dims[marginalize_over]), N, N)
            marginalize_over[i] = true
        end
        marginalize_over[j] = true
    end
    marginals_1d, marginals_2d
end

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

function create_comparison_plot2d(saveFigure_handle, grid1d, grid_mesh,
    pullback_dist, temper_beta, grid_obs, noise_var, level, norm_const_true,
    plot_fcn::Symbol=:contourf; plot_kwargs...)

    if plot_fcn == :contourf
        plot_fcn = contourf!
    elseif plot_fcn == :heatmap
        plot_fcn = heatmap!
    else
        error("Unknown plot function $plot_fcn. Expected :contourf or :heatmap")
    end
    pullback_logpdf = zeros(size(grid_mesh, 2))
    logpdf!(pullback_logpdf, pullback_dist, grid_mesh)
    pullback_logpdf = reshape(pullback_logpdf, length(grid1d), :)
    log_true = -temper_beta * grid_obs / (2noise_var) .- log(norm_const_true)

    fig = Figure(size=(1400, 500))
    default_kwargs = (; aspect=1.0, limits=(0.0, 1.0, 0.0, 1.0), xlabel=L"\theta_1")
    ax1 = Axis(fig[1, 1], title=L"S_%$level^\sharp\eta_%$level", ylabel=L"\theta_2"; default_kwargs...)
    ax2 = Axis(fig[1, 2], title=L"\pi_%$level"; default_kwargs...)
    ax_logratio = Axis(fig[1, 3], title=L"\pi_{%$level}\ \log\frac{\pi_%$level}{S_%$level^\sharp\eta_%$level}"; default_kwargs...)
    plot_fcn(ax1, grid1d, grid1d, exp.(pullback_logpdf); plot_kwargs...)
    plot_fcn(ax2, grid1d, grid1d, exp.(log_true); plot_kwargs...)
    plot_fcn(ax_logratio, grid1d, grid1d, (log_true - pullback_logpdf) .* exp.(log_true); plot_kwargs...)
    saveFigure_handle("pullback$level", fig)
    fig
end

function create_quad_plot2d(saveFigure_handle, pts, wts, level::Int, markerscale=30)
    fig = Figure(size=(600, 500))
    ax = Axis(fig[1, 1], limits=(0.0, 1.0, 0.0, 1.0), xlabel=L"\theta_1", ylabel=L"\theta_2", title=L"Training Quadrature, level %$level$ $", aspect=1.0)
    sc = scatter!(pts, color=wts, markersize=markerscale * sqrt.(abs.(wts) / maximum(abs.(wts))))
    Colorbar(fig[1, 2], sc)
    saveFigure_handle("quad$level", fig)
    fig
end

function create_mset_plot2d(saveFigure_handle, mset, level::Int)
    maxIndices = mset.maxDegrees .+ 1
    mset_vis = fill(NaN, maxIndices...)
    for (j, midx) in enumerate(mset)
        mset_vis[(midx .+ 1)...] = j
    end
    fig = Figure(size=(600, 500))
    ax = Axis(fig[1, 1], aspect=1.0, title=L"Multi-index set for $\ell(%$level)$", xlabel=L"(\vec{\alpha}_k)_1", ylabel=L"(\vec{\alpha}_k)_2", xlabelsize=16, ylabelsize=16, titlesize=18)
    hm = heatmap!(0:maxIndices[1]-1, 0:maxIndices[2]-1, mset_vis)
    hidedecorations!(ax, label=false, ticklabels=false)
    Colorbar(fig[1, 2], hm, label=L"k", labelrotation=0, labelsize=16)
    saveFigure_handle("mset_vis$level", fig)
    fig
end

function make_table_figure(save_fig_handle, IS_mean_errs, IS_cov_errs, rel_mat_mmd, rel_sqe_mmd; cols = Makie.wong_colors(), halign=:left, valign=:top, legend_nbanks=2, exclude=nothing, legend_orientation=:vertical, create_fig = true)
	METRICS = [:mean, :cov, :sq_mmd, :mat_mmd]
    N_METRICS = length(METRICS)
    N_steps = length(IS_mean_errs)
    @assert N_steps == length(IS_cov_errs) "Expected same number of steps for all metrics"
    @assert N_steps == length(rel_mat_mmd) "Expected same number of steps for all metrics"
    @assert N_steps == length(rel_sqe_mmd) "Expected same number of steps for all metrics"

    keep_idxs = (1:N_METRICS)[METRICS .!= exclude]
    column_names = ["RMSE", raw"F\"{o}rstner", raw"Mat\'{e}rn-1.5 MMD", "Sq. Exp. MMD"][keep_idxs]
    metric_labels = [L"\mathbb{E}[X]", L"\mathbb{C}\mathrm{ov}[X]", L"\mathrm{MMD}_{M_{1.5}}", L"\mathrm{MMD}_G"][keep_idxs]
    values = reduce(hcat, [IS_mean_errs,IS_cov_errs,rel_mat_mmd,rel_sqe_mmd][keep_idxs])
    group = reduce(hcat, fill(j,N_steps) for j in keep_idxs)
    category = reduce(hcat, 0:N_steps-1 for _ in keep_idxs)

    error_table = (;
		column_names,
		metric_labels,
		values,
		group,
		category
	)
    if !create_fig
        return error_table, nothing
    end

	fig = Figure(size=(800,600))
	ax = Axis(fig[1,1], xlabel="Step", ylabel="Relative error", title=L"Error relative to prior, $\tilde{d}(\hat{\pi}_j,\pi_M)$")

	barplot!(error_table.category[:], error_table.values[:], dodge=error_table.group[:], color=cols[error_table.group[:]])
	elements = [PolyElement(polycolor = cols[i]) for i in 1:N_METRICS]
	legend = Legend(fig[1,1], elements, error_table.metric_labels, L"Error metric$ $",
        tellheight = false, tellwidth = false,
        margin = (10, 10, 10, 10),
        orientation = legend_orientation; halign, valign)

	legend.nbanks = legend_nbanks
	save_fig_handle("error_metrics", fig)
	error_table, fig
end

function print_markdown_table(table)
    table_io = IOBuffer()
    N_metrics = length(table.column_names)
    print(table_io, "| j | ")
    join(table_io, table.column_names, " | ")
    print(table_io, "\n"*repeat("|"*repeat('-',5), N_metrics+1)*"|")
    values = table.values
    for level in axes(values,1)
        print(table_io, "\n| $(level-1) | ")
        join(table_io, map(x->@sprintf("%.4E",x), values[level,:]), " | ")
    end
    Markdown.parse(seekstart(table_io))
end

function print_latex_table(table)
    table_io = IOBuffer()
    join_n = strs -> join(table_io, [strs;""], "\n")
    N_metrics = length(table.column_names)
    print(table_io, raw"\begin{tabular}{@{}")
    print(table_io, repeat("l",N_metrics+1))
    join_n(["@{}}",raw"\toprule"])
    print(table_io, raw"$j$ & ")
    join(table_io, table.column_names, " & ")
    join_n([raw" \\ ",raw"\midrule"])
    value_fcn = v-> v isa Float64 ? @sprintf("%.2E", v) : v
    values = value_fcn.(table.values)
    for level in axes(values,1)
        print(table_io, "$(level-1) & ")
        join(table_io, values[level,:], " & ")
        print(table_io, (raw" \\ ")*"\n")
    end
    join_n([raw"\bottomrule",raw"\end{tabular}"])
    print(String(take!(table_io)))
end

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

function KDE_marginals(samples, weights, bandwidth, grid_pts1d = nothing; N_levels=10, fig_size=(550,500), title=nothing, plot_kwargs...)
	d, N = size(samples)
    if isnothing(grid_pts1d)
        grid_pts1d = range(0., 1., length=100)
    end
    grid_pts2d = reduce(hcat, [g1, g2] for g1 in grid_pts1d, g2 in grid_pts1d)
	@assert N == length(weights) "samples and weights must match dimensions. Expected $N, got $(length(weights))"
	ticks=([0.,0.5,1.],["0","0.5","1"])
	min_val, max_val = Inf, -Inf
    kde_vals_1d = Matrix{Float64}(undef, d, length(grid_pts1d))
    kde_vals_2d = []
    # Calculate all the KDEs before doing a plotting loop
    for row in 1:d
        for col in 1:row-1
            kde_row_col = KDE_from_samples(samples[[col,row],:], weights, bandwidth)
            push!(kde_vals_2d,kde_row_col(grid_pts2d))
            min_val = min(min_val, minimum(kde_vals_2d[end]))
            max_val = max(max_val, maximum(kde_vals_2d[end]))
        end
        kde_row = KDE_from_samples(samples[row:row,:], weights, bandwidth)
        kde_vals_1d[row,:] = kde_row(grid_pts1d')
        min_val = min(min_val, minimum(@view(kde_vals_1d[row,:])))
        max_val = max(max_val, maximum(@view(kde_vals_1d[row,:])))
    end
    # Plot the KDEs
	fig = Figure(size=fig_size)
	gl = fig[1,1] = GridLayout()
    levels = range(min_val, max_val, length=N_levels)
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
        ax_row = Axis(gl[row,row], xticks=ticks, limits=(0.,1.,0.,max_val); xlabel)
		hideydecorations!(ax_row, ticks=(row!=1), ticklabels=(row!=1))
		hidexdecorations!(ax_row, ticks=(row!=d), ticklabels=(row!=d), label=(row!=d))
        density_row = kde_vals_1d[row,:]
        lines!(ax_row, grid_pts1d, density_row, color=:blue, linewidth=2)
	end
	Colorbar(gl[:,end+1], colorrange=(min_val,max_val))
    if !isnothing(title)
        Label(gg[0, :], title, fontsize=20)
    end
    colgap!(gl, 13)
    rowgap!(gl, 13)
    fig
end