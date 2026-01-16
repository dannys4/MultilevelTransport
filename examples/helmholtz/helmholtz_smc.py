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
import particles
import h5py
import numpy as np
from scipy import linalg, stats, special
import mrhyde
from IPython import display
from particles import distributions as dists, SMC
from particles import resampling as rs
from particles.smc_samplers import TemperingBridge, AdaptiveTempering, ArrayMetropolis, MCMCSequenceWF, view_2d_array
from tqdm import tqdm
import pickle
import matplotlib.pyplot as plt


# %%
class Helmholtz(TemperingBridge):
    def __init__(self, path = "input.yaml", param_names: list[str] = ['t0', 't1'], obs_sigma: float = 0.0015625, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.obs_sigma = obs_sigma
        self.obs = mrhyde.ObservationInterface(path, param_names)
        self.num_evals = 0
        # Divide by 10 for stability
        self.invalid_domain = np.finfo(np.float64).min / 10
    def logtarget(self, theta: np.ndarray):  # density of Y_t given parameter theta
        if theta.ndim == 1:
            theta = theta.reshape(1,-1)
        if theta.ndim != 2:
            raise ValueError("Expected theta.ndim == 1 or 2")
        N_particles = theta.shape[0]
        ret = np.zeros((N_particles,))
        which_iter = range(N_particles) if N_particles < 5 else tqdm(range(N_particles))
        for j in which_iter:
            if np.any(np.abs(theta[j] - 0.5) > 0.5):
                ret[j] = self.invalid_domain
            else:
                obs_discrepancy = self.obs.observe(theta[j])
                if np.isnan(obs_discrepancy):
                    display.display(str(theta_j) + " -> nan")
                    ret[j] = self.invalid_domain
                else:
                    ret[j] = -0.5 * obs_discrepancy / self.obs_sigma
                self.num_evals += 1
        return ret
class HelmholtzPrior(dists.ProbDist):
    invalid_domain = np.finfo(np.float64).min / 10
    r"""
    * ``logpdf(self, x)``: computes the log-pdf (probability density function) at
      point ``x``;
    * ``rvs(self, size=None)``: simulates ``size`` random variates; (if set to
      None, number of samples is either one if allp parameters are scalar, or
      the same number as the common size of the parameters, see below);
    * ``ppf(self, u)``: computes the quantile function (or Rosenblatt transform
      for a multivariate distribution) at point ``u``.
    """
    def logpdf(self, x: np.ndarray):
        if x.ndim == 1:
            return self.invalid_domain if np.any(np.abs(x - 0.5) > 0.5) else 0.
        elif x.ndim == 2:
            ret = np.zeros((x.shape[0],))
            ret[np.any(np.abs(x - 0.5) > 0.5, axis=1)] = self.invalid_domain
            return ret
        else:
            raise ValueError("Invalid x array")
    def rvs(self, size=None):
        return np.random.uniform(size=(size, 2))
    def ppf(self, u: np.ndarray):
        assert u.ndim == 2
        ret = u.copy()
        ret[np.any(np.abs(u - 0.5) > 0.5, axis=1)] = np.nan
        return ret


# %% jupyter={"source_hidden": true}
class ArrayRandomWalkHypercube(ArrayMetropolis):
    """Gaussian random walk Metropolis with proposal clamped to box."""
    def __init__(self, a: float=0., b: float=1., *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bds = (a,b)

    def calibrate(self, W, x):
        arr = view_2d_array(x.theta)
        N, d = arr.shape
        m, cov = rs.wmean_and_cov(W, arr)
        scale = 2.38 / np.sqrt(d)
        x.shared["chol_cov"] = scale * linalg.cholesky(cov, lower=True)

    def proposal(self, x, xprop):
        L = x.shared["chol_cov"]
        arr = view_2d_array(x.theta)
        arr_prop = view_2d_array(xprop.theta)
        np.clip(arr + stats.norm.rvs(size=arr.shape) @ L.T, *self.bds,out=arr_prop)
        return 0.0


# %%
base_dist = HelmholtzPrior()
helmholtz_bridge = Helmholtz(base_dist = base_dist)

# %%
N_particles, len_chain = 25, 16
# move = MCMCSequenceWF(mcmc=ArrayRandomWalkHypercube(), len_chain=len_chain)
fk_tpr = AdaptiveTempering(model=helmholtz_bridge, len_chain=len_chain)
np.seterr(invalid='raise')
alg = SMC(fk=fk_tpr, N=N_particles, verbose=True)

# %%
alg.run()

# %%
with open("/root/figs/helmholtz/smc.pkl", "wb") as f:
    results = alg.X.dict_fields.copy()
    results['num_evals'] = helmholtz_bridge.num_evals
    pickle.dump(results, f)

# %%
helmholtz_bridge.num_evals

# %%
print('rESS: {}, N_particles: {}'.format(alg.wgts.ESS/alg.wgts.N, alg.wgts.N))

# %%
sizes = alg.wgts.W
sizes *= 50 / sizes.max()
plt.scatter(alg.X.theta[:,0], alg.X.theta[:,1], sizes)
plt.gca().set_aspect(1.)
plt.show()

# %%
f = h5py.File("/root/figs/helmholtz/serial/quad_evals_all_flat.jld2", "r")
pts, wts, evals = [f[key][()] for key in ('pts', 'wts', 'evals')]
f.close()

# %%
log_likely = -0.5 * evals / helmholtz_bridge.obs_sigma
size = 25*np.exp(log_likely - log_likely.max())
plt.scatter(pts[:,0], pts[:,1], size)
plt.gca().set_aspect(1.)
plt.show()

# %%
from importlib import reload
import mmd

# %%
file = h5py.File("/root/figs/helmholtz/serial/all_pullback_quads.jld2")
pullback_pts = {file[ref][()][0]:file[file[ref][()][1]][()] for ref in file[file['pts_dict'][()][0]][()]}
pullback_wts = {file[ref][()][0]:file[file[ref][()][1]][()] for ref in file[file['wts_dict'][()][0]][()]}

# %%
with open("/root/figs/helmholtz/mcmc_stretch.pkl", "rb") as f:
    mcmc_f = pickle.load(f)
    mcmc_samples = mcmc_f["samples"]

# %%
mcmc_samples_pts = mcmc_samples[10:-10:5]
num_evals = np.unique(mcmc_samples[:max_mcmc_sample_idx].reshape(-1,2), axis=0).shape[0]
mcmc_samples_pts.shape, np.prod(mcmc_samples_pts.shape[:2]), num_evals

# %%
log_evidence = special.logsumexp(a=log_likely[:], b=wts[:])
poster_eval = np.exp(log_likely - log_evidence)
# quadrature for true posterior
pts_truth = pts
wts_truth = (poster_eval * wts).flatten()
# quadrature for prior
pts_prior = pts
wts_prior = wts.flatten()
# quadrature from SMC
pts_smc = alg.X.theta
wts_smc = alg.wgts.W
wts_smc /= wts_smc.sum()
# quadrature from MCMC
pts_mcmc = mcmc_samples_pts.reshape(-1, 2)
# quadrature from transport map
pts_tm = pullback_pts[len(pullback_pts) - 1]
wts_tm = pullback_wts[len(pullback_pts) - 1]
sqexp_smc = mmd.mmd(pts_truth, pts_smc, mmd.sqexp_kernel_matrix, 5e-2, wts_truth, wts_smc)
matern_smc = mmd.mmd(pts_truth, pts_smc, mmd.matern15_kernel_matrix, 5e-2, wts_truth, wts_smc)
sqexp_tm = mmd.mmd(pts_truth, pts_tm, mmd.sqexp_kernel_matrix, 5e-2, wts_truth, wts_tm)
matern_tm = mmd.mmd(pts_truth, pts_tm, mmd.matern15_kernel_matrix, 5e-2, wts_truth, wts_tm)
sqexp_mcmc = mmd.mmd(pts_truth, pts_mcmc, mmd.sqexp_kernel_matrix, 5e-2, wts_truth)
matern_mcmc = mmd.mmd(pts_truth, pts_mcmc, mmd.matern15_kernel_matrix, 5e-2, wts_truth)
sqexp_prior = mmd.mmd(pts_truth, pts_prior, mmd.sqexp_kernel_matrix, 5e-2, wts_truth, wts_prior)
matern_prior = mmd.mmd(pts_truth, pts_prior, mmd.matern15_kernel_matrix, 5e-2, wts_truth, wts_prior)
sqexp_smc_post = sqexp_smc / sqexp_prior
matern_smc_post = matern_smc / matern_prior
sqexp_mcmc_post = sqexp_mcmc / sqexp_prior
matern_mcmc_post = matern_mcmc / matern_prior
sqexp_tm_post = sqexp_tm / sqexp_prior
matern_tm_post = matern_tm / matern_prior

# %%
print("Sq Exp error: SMC {}, Transport {}, MCMC {}\nMatern error: SMC {}, Transport {}, MCMC {}".format(
    sqexp_smc_post, sqexp_tm_post, sqexp_mcmc_post, matern_smc_post, matern_tm_post, matern_mcmc_post
))

# %%
