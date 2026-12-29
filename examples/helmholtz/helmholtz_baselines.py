"""Seeded SMC / MCMC baselines for the Helmholtz example (Table 5), runnable as a script.

Same model and settings as the runs recorded in helmholtz_smc.ipynb / helmholtz_mcmc.ipynb:
  SMC:  particles AdaptiveTempering (waste-free), N=25 resampled ensembles, len_chain=16, so
        N * len_chain = 400 particles, as in the notebook and smc.pkl.
  MCMC: UQpy Stretch, 20 chains x 120 steps, kept samples [10:-10:5] (400 points).
Only forward solves inside the unit square are counted (and run); proposals outside get
log-density -inf without a solve, as in the notebooks.

Run inside the container from this directory (MrHyDE reads input.yaml relative to cwd):
  conda run -n mpart python helmholtz_baselines.py smc --seed 1
  conda run -n mpart python helmholtz_baselines.py mcmc --seed 1 --out /root/figs/helmholtz/trials
"""
import argparse
import os
import pickle
import time

import numpy as np
import mrhyde

OBS_SIGMA = 0.0015625  # this is the noise *variance*, 0.1 / 4**3, as in helmholtz.jl
INVALID = np.finfo(np.float64).min / 10  # "Divide by 10 for stability", as in the notebooks


class Counter:
    """Forward model with a count of the solves it performs."""

    def __init__(self, path="input.yaml", param_names=("t0", "t1")):
        self.obs = mrhyde.ObservationInterface(path, list(param_names))
        self.num_evals = 0

    def loglik(self, theta):
        theta = np.atleast_2d(theta)
        ret = np.empty(theta.shape[0])
        for j, th in enumerate(theta):
            if np.any(np.abs(th - 0.5) > 0.5):
                ret[j] = INVALID
                continue
            discrepancy = self.obs.observe(th)
            self.num_evals += 1
            if self.num_evals % 250 == 0:
                print(f"{time.strftime('%H:%M:%S')} {self.num_evals} solves", flush=True)
            ret[j] = INVALID if np.isnan(discrepancy) else -0.5 * discrepancy / OBS_SIGMA
        return ret


def run_smc(seed, n_particles=25, len_chain=16):
    from particles import SMC
    from particles import distributions as dists
    from particles.smc_samplers import AdaptiveTempering, TemperingBridge

    np.random.seed(seed)  # particles draws from NumPy's global generator
    model = Counter()

    class HelmholtzPrior(dists.ProbDist):
        def logpdf(self, x):
            x = np.asarray(x)
            if x.ndim == 1:
                return INVALID if np.any(np.abs(x - 0.5) > 0.5) else 0.0
            ret = np.zeros(x.shape[0])
            ret[np.any(np.abs(x - 0.5) > 0.5, axis=1)] = INVALID
            return ret

        def rvs(self, size=None):
            return np.random.uniform(size=(size, 2))

        def ppf(self, u):
            ret = u.copy()
            ret[np.any(np.abs(u - 0.5) > 0.5, axis=1)] = np.nan
            return ret

    class Helmholtz(TemperingBridge):
        def logtarget(self, theta):
            return model.loglik(theta)

    fk = AdaptiveTempering(model=Helmholtz(base_dist=HelmholtzPrior()), len_chain=len_chain)
    alg = SMC(fk=fk, N=n_particles, verbose=False)
    t0 = time.time()
    with np.errstate(invalid="raise"):
        alg.run()
    wts = np.asarray(alg.wgts.W, dtype=float)
    return {
        "method": "smc", "seed": seed, "pts": np.asarray(alg.X.theta), "wts": wts / wts.sum(),
        "num_evals": model.num_evals, "wall_time": time.time() - t0,
        "settings": {"N": n_particles, "len_chain": len_chain, "n_output_particles": n_particles * len_chain},
        "n_tempering_steps": alg.t, "rESS": float(alg.wgts.ESS / alg.wgts.N),
    }


def run_mcmc(seed, n_chains=20, chain_len=120, thin=slice(10, -10, 5)):
    from UQpy.sampling.mcmc.Stretch import Stretch

    model = Counter()
    init = np.random.default_rng(seed).uniform(size=(n_chains, 2))
    mcmc = Stretch(dimension=2, n_chains=n_chains, seed=list(init), burn_length=0,
                   log_pdf_target=lambda th: model.loglik(th), random_state=seed,
                   concatenate_chains=False)
    t0 = time.time()
    with np.errstate(invalid="raise"):
        mcmc.run(nsamples_per_chain=chain_len)
    samples = np.asarray(mcmc.samples)  # (chain_len, n_chains, 2)
    pts = samples[thin].reshape(-1, 2)
    return {
        "method": "mcmc", "seed": seed, "pts": pts, "wts": np.full(len(pts), 1 / len(pts)),
        "samples": samples, "num_evals": model.num_evals, "wall_time": time.time() - t0,
        "settings": {"n_chains": n_chains, "chain_len": chain_len, "thin": str(thin)},
        "acceptance_rate": float(np.mean(mcmc.acceptance_rate)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["smc", "mcmc"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default="/root/figs/helmholtz/trials")
    parser.add_argument("--n-particles", type=int, default=25, help="SMC: resampled ensembles N (output has N * 16 particles)")
    args = parser.parse_args()

    fname = os.path.join(args.out, f"{args.method}_seed{args.seed}.pkl")
    if os.path.exists(fname):
        print(f"{fname} exists, skipping")
        return
    os.makedirs(args.out, exist_ok=True)
    res = run_smc(args.seed, args.n_particles) if args.method == "smc" else run_mcmc(args.seed)
    with open(fname, "wb") as f:
        pickle.dump(res, f)
    print(f"{args.method} seed {args.seed}: {res['num_evals']} solves, {res['wall_time']:.0f}s -> {fname}")


if __name__ == "__main__":
    main()
