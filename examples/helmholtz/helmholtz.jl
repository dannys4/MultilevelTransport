### A Pluto.jl notebook ###
# v0.19.43

using Markdown
using InteractiveUtils

# ╔═╡ 87b364a6-42e5-11ef-2c20-0908d93340b4
begin
	using Pkg
	Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
	Pkg.activate()
end

# ╔═╡ c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
using MrHyDE, MParT, Distributions, CairoMakie, NLopt, Statistics, Random, Optimization, OptimizationOptimisers, FastGaussQuadrature, Dates, LinearAlgebra, PlutoUI, JLD2, QuasiMonteCarlo

# ╔═╡ 5a93d456-557c-4613-a73a-d2c0877e870f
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

# ╔═╡ 6a4bd4cb-508f-429b-b436-067462511bfe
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

# ╔═╡ 41411d08-071a-40c4-b333-9f6364f942b6
begin
	uimag = read_file_to_matrix("sensor.uimag.out")
	ureal = read_file_to_matrix("sensor.ureal.out")
	sensor_loc = read_file_to_matrix("true_soln_grid.dat")
end;

# ╔═╡ 1f51d7be-c753-4e82-b16f-192640a3e42b
begin
	img_prefix="/root/figs/helmholtz"
	fig_states = Figure(size=(800,400))
	ax_imag = Axis(fig_states[1,1], title=L"\mathrm{Im}(u)", aspect=1.)
	ax_real = Axis(fig_states[1,end+1], title=L"\mathrm{Re}(u)", aspect=1.)
	heatmap!(ax_imag, sensor_loc[:,1], sensor_loc[:,2], uimag[2:end,1],colorrange=extrema(ureal))
	hreal = heatmap!(ax_real, sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1])
	scatter!(ax_real, [0.3], [0.3], markersize=18, color=:red)
	Colorbar(fig_states[1,end+1], hreal)
	fig_states
end

# ╔═╡ 4921617f-eebb-49db-a0c7-c24671b57f53
f,a,_=contourf(sensor_loc[:,1], sensor_loc[:,2], ureal[2:end,1]);scatter!([0.3],[0.3],color=:red,markersize=18); f

# ╔═╡ 80a21c45-8c80-4588-bd3a-e305a41e3efe
begin
	bb = [(sensor_loc[j,2], ureal[1+j,1]) for j in axes(sensor_loc,1) if sensor_loc[j,1] == 0.]
	lines(bb)
end

# ╔═╡ 009d8758-cb26-4285-b210-77e4c63d371c
begin
	theta = pi/3
	lines(cos.(50*(0:0.05:1.)*sin(theta)))
end

# ╔═╡ 6fce0019-8a13-4152-a1e4-43d1c9e5ae52
sensor_loc

# ╔═╡ Cell order:
# ╠═87b364a6-42e5-11ef-2c20-0908d93340b4
# ╟─5a93d456-557c-4613-a73a-d2c0877e870f
# ╠═c98a14fc-b7f7-4c8a-8d0c-2873550b77d9
# ╠═6a4bd4cb-508f-429b-b436-067462511bfe
# ╠═41411d08-071a-40c4-b333-9f6364f942b6
# ╠═1f51d7be-c753-4e82-b16f-192640a3e42b
# ╠═4921617f-eebb-49db-a0c7-c24671b57f53
# ╠═80a21c45-8c80-4588-bd3a-e305a41e3efe
# ╠═009d8758-cb26-4285-b210-77e4c63d371c
# ╠═6fce0019-8a13-4152-a1e4-43d1c9e5ae52
