# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import UQpy
from UQpy.sampling.mcmc.DRAM import DRAM
from UQpy.sampling.mcmc.Stretch import Stretch
import numpy as np
from scipy import linalg, stats
import mrhyde
from IPython import display
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt


# %%
def helmholtz_observer(path = "input.yaml", param_names: list[str] = ['t0', 't1']):
        return mrhyde.ObservationInterface(path, param_names)

def log_helmholtz(
     theta: np.ndarray,
     obs: mrhyde.ObservationInterface,
     num_evals: np.ndarray,
     obs_sigma: np.float64 = 0.0015625,
     invalid_domain: np.float64 = np.finfo(np.float64).min / 10,
 ):  # density of Y_t given parameter theta
    if theta.ndim == 1:
        theta = theta.reshape(1,-1)
    if theta.ndim != 2:
        raise ValueError("Expected theta.ndim == 1 or 2")
    N_particles = theta.shape[0]
    ret = np.zeros((N_particles,))
    for j in range(N_particles):
        if np.any(np.abs(theta[j] - 0.5) > 0.5):
            ret[j] = invalid_domain
        else:
            obs_discrepancy = obs.observe(theta[j])
            if np.isnan(obs_discrepancy):
                display.display(str(theta_j) + " -> nan")
                ret[j] = invalid_domain
            else:
                ret[j] = -0.5 * obs_discrepancy / obs_sigma
            num_evals[:] = num_evals[:] + 1
    return ret


# %%
def run_mcmc_progress(mcmc: UQpy.sampling.mcmc.MCMC, nsamples = None, chain_len = None):
    if mcmc.evaluate_log_target is None and mcmc.evaluate_log_target_marginals is None:
        mcmc.evaluate_log_target, mcmc.evaluate_log_target_marginals = mcmc._preprocess_target(pdf_=mcmc.pdf_target, log_pdf_=mcmc.log_pdf_target, args=mcmc.args_target)
    # Initialize the runs: allocate space for the new samples and log pdf values
    (final_nsamples, final_nsamples_per_chain, current_state, current_log_pdf,) = mcmc._initialize_samples(nsamples=nsamples, nsamples_per_chain=chain_len)
    
    # mcmc.logger.info("UQpy: Running mcmc...")
    mcmc.logger.info = lambda _: None
    total_evaluations = mcmc.burn_length + mcmc.jump * (final_nsamples_per_chain - 1)
    progress = tqdm(range(total_evaluations))
    # Run nsims iterations of the mcmc algorithm, starting at current_state
    for _ in progress:
        # update the total number of iterations
        mcmc.iterations_number += 1
        # run iteration
        current_state, current_log_pdf = mcmc.run_one_iteration(current_state, current_log_pdf)
        # Update the chain, only if burn-in is over and the sample is not being jumped over
        # also increase the current number of samples and samples_per_chain
        if (mcmc.iterations_number > mcmc.burn_length and (mcmc.iterations_number - mcmc.burn_length) % mcmc.jump == 0):
            mcmc.samples[mcmc.nsamples_per_chain, :, :] = current_state.copy()
            if mcmc.save_log_pdf:
                mcmc.log_pdf_values[mcmc.nsamples_per_chain, :] = current_log_pdf.copy()
            mcmc.nsamples_per_chain += 1
            mcmc.samples_counter += mcmc.n_chains


# %%
dimension, N_chains, chain_len = 2, 20, 120
seed = np.random.uniform(size=(N_chains, dimension))
obs = helmholtz_observer()
num_evals = np.zeros((1,))
np.seterr(invalid='raise')
mcmc = Stretch(
    dimension=dimension, n_chains=N_chains,
    seed=list(seed), burn_length=0,
    log_pdf_target=log_helmholtz, args_target=(obs,num_evals),
)
if type(mcmc) == DRAM:
    mcmc.initial_covariance = np.eye(dimension) / (12*3)

# %%
run_mcmc_progress(mcmc, chain_len = chain_len)

# %%
samples = mcmc.samples

# %%
with open("/root/figs/helmholtz/mcmc_stretch.pkl", "wb") as f:
    results = {'samples': mcmc.samples, 'num_evals': int(num_evals)}
    pickle.dump(results, f)

# %%
with open("/root/figs/helmholtz/mcmc_stretch.pkl", "rb") as f:
    results = pickle.load(f)
    samples = results["samples"]
    num_evals = int(results["num_evals"])
    print(f'{num_evals} likelihood evaluations')

# %%
samples.shape

# %%
# Trace plots
if N_chains == 1:
    fig, axs = plt.subplots(samples.shape[2], 1, figsize=(8, 3))
    axs = axs.reshape(1, samples.shape[2])
else:
    fig, axs = plt.subplots(samples.shape[1], samples.shape[2], figsize=(6, 8))
for chain_idx in range(samples.shape[1]):
    ax_x, ax_y = axs[chain_idx,:]
    ax_x.set_xticks([])
    ax_x.set_yticks([])
    ax_y.set_xticks([])
    ax_y.set_yticks([])
    ax_x.plot(samples[:,chain_idx,0])
    ax_y.plot(samples[:,chain_idx,1])
fig.subplots_adjust(wspace=0, hspace=0)
plt.show()

# %%
all_samps = samples.reshape(-1,2)
plt.scatter(all_samps[:,0], all_samps[:,1], alpha=0.05)
plt.gca().set_aspect(1.)
plt.show()

# %%
