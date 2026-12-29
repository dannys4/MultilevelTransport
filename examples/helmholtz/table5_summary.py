"""Summarize the repeated Table 5 trials (Helmholtz): transport map vs. SMC vs. MCMC.

Reads the per-seed results written by run_table5_trials.sh and computes the relative MMDs
exactly as helmholtz_smc.ipynb did for the published single run (mmd.py, length scale 5e-2,
relative to the prior's MMD, transport map = MIS quadrature of the last step). The published
runs are recomputed the same way as a check.

Writes to /root/figs/helmholtz/trials/summary/:
  table5_trials.csv     one row per method and seed
  table5_summary.tex    mean ± sd over seeds, with the published single run
  tm_steps_summary.tex  transport-map metrics per step, mean ± sd over seeds (Table 4 layout)
  table5_trials.pdf     figure: each seed, mean ± sd, and the published run

Run inside the container:  conda run -n mpart python table5_summary.py
"""
import glob
import os
import pickle
import re
from datetime import datetime

import h5py
import numpy as np

import mmd

FIGS = "/root/figs/helmholtz"
TRIALS = os.path.join(FIGS, "trials")
OUT = os.path.join(TRIALS, "summary")
LENGTH_SCALE = 5e-2
OBS_SIGMA = 0.0015625  # noise variance, as in helmholtz_baselines.py
METHODS = [("tm", "Transport map"), ("smc", "SMC"), ("mcmc", "MCMC")]
# Reference palette, categorical slots 1-3 (blue, orange, aqua)
COLORS = {"tm": "#257de0", "smc": "#f47230", "mcmc": "#00b894"}
TEXT, TEXT2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def truth():
    with h5py.File(os.path.join(FIGS, "serial", "quad_evals_all_flat.jld2"), "r") as f:
        pts, wts, evals = (f[k][()] for k in ("pts", "wts", "evals"))
    wts = wts.flatten()
    log_lik = -0.5 * evals.flatten() / OBS_SIGMA
    post = np.exp(log_lik - log_lik.max()) * wts
    post /= post.sum()
    prior_dist = {k: mmd.mmd(pts, pts, kern, LENGTH_SCALE, post, wts) for k, kern in KERNELS.items()}
    return pts, post, prior_dist


KERNELS = {"sqe": mmd.sqexp_kernel_matrix, "mat": mmd.matern15_kernel_matrix}


def rel_mmds(T, pts, wts):
    true_pts, true_wts, prior_dist = T
    return {k: mmd.mmd(true_pts, pts, kern, LENGTH_SCALE, true_wts, wts / wts.sum()) / prior_dist[k]
            for k, kern in KERNELS.items()}


def load_tm(fname):
    with h5py.File(fname, "r") as f:
        steps = {k: f["metrics"][k][()] for k in f["metrics"].keys()}
        return dict(pts=f["final_pts"][()], wts=f["final_wts"][()], num_evals=int(f["total_evals"][()]),
                    wall_time=float(f["wall_time"][()]), julia_is_mmd_sqe=float(steps["is_mmd_sqe"][-1]),
                    steps=steps)


def load_published():
    """The single runs behind the submitted Table 5, as helmholtz_smc.ipynb loaded them."""
    pub = {}
    with h5py.File(os.path.join(FIGS, "serial", "all_pullback_quads.jld2"), "r") as file:
        pts_d = {file[r][()][0]: file[file[r][()][1]][()] for r in file[file["pts_dict"][()][0]][()]}
        wts_d = {file[r][()][0]: file[file[r][()][1]][()] for r in file[file["wts_dict"][()][0]][()]}
    last = max(pts_d)
    pub["tm"] = dict(pts=pts_d[last], wts=wts_d[last], num_evals=400)
    with open(os.path.join(FIGS, "smc.pkl"), "rb") as f:
        s = pickle.load(f)
    pub["smc"] = dict(pts=s["theta"], wts=s["weights"], num_evals=s["num_evals"])
    with open(os.path.join(FIGS, "mcmc_stretch.pkl"), "rb") as f:
        m = pickle.load(f)
    pts = m["samples"][10:-10:5].reshape(-1, 2)
    pub["mcmc"] = dict(pts=pts, wts=np.full(len(pts), 1 / len(pts)), num_evals=m["num_evals"])
    return pub


def collect(T):
    rows = []
    for method, _ in METHODS:
        pattern = f"helmholtz_seed*.jld2" if method == "tm" else f"{method}_seed*.pkl"
        for fname in sorted(glob.glob(os.path.join(TRIALS, pattern))):
            seed = int(re.search(r"seed(\d+)", fname).group(1))
            if method == "tm":
                r = load_tm(fname)
            else:
                with open(fname, "rb") as f:
                    r = pickle.load(f)
            row = dict(method=method, seed=seed, num_evals=r["num_evals"], wall_time=r["wall_time"],
                       **{f"mmd_{k}": v for k, v in rel_mmds(T, r["pts"], r["wts"]).items()})
            if method == "tm":
                row["julia_is_mmd_sqe"] = r["julia_is_mmd_sqe"]
                row["steps"] = r["steps"]
            rows.append(row)
    return rows


def pm(x, fmt="{:.3f}"):
    x = np.asarray(x, dtype=float)
    return (fmt + r" $\pm$ " + fmt).format(x.mean(), x.std(ddof=1)) if len(x) > 1 else fmt.format(x[0])


def write_tables(rows, pub_metrics, original_seed):
    with open(os.path.join(OUT, "table5_trials.csv"), "w") as f:
        f.write("method,seed,rel_mmd_sqexp,rel_mmd_matern15,forward_solves,wall_time_s\n")
        for r in rows:
            f.write(f"{r['method']},{r['seed']},{r['mmd_sqe']:.6g},{r['mmd_mat']:.6g},{r['num_evals']},{r['wall_time']:.1f}\n")

    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Method & Trials & $\mathrm{MMD}_G$ & $\mathrm{MMD}_{M1.5}$ & Forward solves & Published run ($\mathrm{MMD}_G$ / $\mathrm{MMD}_{M1.5}$ / solves) \\",
             r"\midrule"]
    for method, label in METHODS:
        rs = [r for r in rows if r["method"] == method and r["seed"] != original_seed]
        if not rs:
            continue
        p = pub_metrics[method]
        lines.append(f"{label} & {len(rs)} & {pm([r['mmd_sqe'] for r in rs])} & {pm([r['mmd_mat'] for r in rs])} & "
                     f"{pm([r['num_evals'] for r in rs], '{:.0f}')} & {p['sqe']:.3f} / {p['mat']:.3f} / {p['num_evals']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% SMC: waste-free, N=25 ensembles x len_chain=16 = 400 particles, as in the published run."]
    with open(os.path.join(OUT, "table5_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    tm = [r for r in rows if r["method"] == "tm" and r["seed"] != original_seed]
    if tm:
        keys = [("mean_err", "RMSE"), ("cov_err", r"F\"{o}rstner"), ("mmd_mat", r"Mat\'{e}rn-1.5 MMD"), ("mmd_sqe", "Sq. Exp. MMD")]
        n_steps = len(tm[0]["steps"]["mmd_sqe"])
        lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", "$j$ & " + " & ".join(k[1] for k in keys) + r" \\", r"\midrule"]
        for j in range(n_steps):
            lines.append(f"{j} & " + " & ".join(pm([r["steps"][k][j] for r in tm], "{:.2E}") for k, _ in keys) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", f"% mean $\\pm$ sd over {len(tm)} seeds"]
        with open(os.path.join(OUT, "tm_steps_summary.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")


def make_figure(rows, pub_metrics, original_seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = [("mmd_sqe", "sqe", r"Relative MMD, squared exponential"),
              ("mmd_mat", "mat", r"Relative MMD, Matérn-1.5"),
              ("num_evals", "num_evals", "Forward solves")]
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT, "text.color": TEXT})
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (key, pkey, title) in zip(axs, panels):
        for row_idx, (method, _) in enumerate(METHODS):
            vals = np.array([r[key] for r in rows if r["method"] == method and r["seed"] != original_seed], dtype=float)
            if len(vals) == 0:
                continue
            y = row_idx + rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(vals, y, s=36, color=COLORS[method], alpha=0.75, edgecolor="white", linewidth=1, zorder=3)
            m, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0
            ax.errorbar(m, row_idx - 0.32, xerr=sd, fmt="D", ms=6, color=TEXT, ecolor=TEXT, elinewidth=2, capsize=0, zorder=4)
            ax.scatter(pub_metrics[method][pkey], row_idx + 0.32, s=60, marker="o", facecolor="none",
                       edgecolor=TEXT, linewidth=1.5, zorder=4)
        ax.set_title(title, fontsize=11, loc="left", color=TEXT)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if key != "num_evals":
            ax.set_xlim(left=0)
        else:
            ax.set_xscale("log")
            ax.set_xticks([250, 500, 1000, 2000], ["250", "500", "1k", "2k"])
            ax.minorticks_off()
    axs[0].set_yticks(range(len(METHODS)), [label for _, label in METHODS])
    axs[0].set_ylim(len(METHODS) - 0.4, -0.6)
    handles = [Line2D([], [], marker="o", ls="", color=TEXT2, alpha=0.75, label="One seed"),
               Line2D([], [], marker="D", ls="-", color=TEXT, label=r"Mean $\pm$ 1 sd over seeds"),
               Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=TEXT, label="Published single run")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "table5_trials.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "table5_trials.png"), dpi=150, bbox_inches="tight")


def main():
    os.makedirs(OUT, exist_ok=True)
    T = truth()
    pub = load_published()
    pub_metrics = {m: {**rel_mmds(T, p["pts"], p["wts"]), "num_evals": p["num_evals"]} for m, p in pub.items()}
    print("Published runs recomputed:", {m: {k: round(float(v), 4) for k, v in d.items()} for m, d in pub_metrics.items()})

    original_seed = 28302832
    rows = collect(T)
    for r in rows:
        if r["method"] == "tm":
            tag = " (published seed)" if r["seed"] == original_seed else ""
            print(f"tm seed {r['seed']}{tag}: python MMD_G {r['mmd_sqe']:.4f}, julia {r['julia_is_mmd_sqe']:.4f}")
    print({m: sum(r["method"] == m for r in rows) for m, _ in METHODS}, "trial files found")
    write_tables(rows, pub_metrics, original_seed)
    make_figure(rows, pub_metrics, original_seed)
    print(f"Wrote {OUT} at {datetime.now():%H:%M}")


if __name__ == "__main__":
    main()
