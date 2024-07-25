using SmallMCMC, MrHyDE, LinearAlgebra, Random, JLD2, Dates
## Basic Functions
model_fname = "/root/examples/cdr/input_2.yaml"
model_contents = nothing
open(model_fname, "r") do io
    global model_contents
    model_contents = read(io, String)
end
serial_fname = "/root/figs/cdr/serial/mcmc_samps_$(now()).jld2"
params = ["xpos1", "ypos1","xpos2", "ypos2"]
obs_var = 0.4^2

struct MrHyDELogLikelihood
    obs_interface::ObservationInterface
    obs_var::Float64
    function MrHyDELogLikelihood(filename, params, obs_var)
        new(ObservationInterface(filename, params), obs_var)
    end
end

function (L::MrHyDELogLikelihood)(theta::AbstractVector,_)
    any(abs.(2theta .- 1) .> 1) && return -Inf
    obs = observe(L.obs_interface, theta)
    -obs/(2L.obs_var)
end

## Setup
L = MrHyDELogLikelihood(model_fname, params, obs_var)
seed = 748274
rng = Xoshiro(seed)
C_0 = 0.025I(length(params))
mcmc = MCMC_Adaptive_RWMH(L, C_0)
N_chain = 20_000
x_0 = fill(0.5, length(params))
chain = mcmc_sample(mcmc, x_0, N_chain)
@save serial_fname seed C_0 x_0 chain obs_var model_contents mcmc