"""R2-12: multi-fidelity vs. finest-fidelity-only tempering on §5.3 (diffusion_multi).

Cost is counted in finest-fidelity-equivalent solves: each evaluation at fidelity f costs
t_f / t_3, with t_f the median solve time from time_fidelities.jl (fidelity_timing.csv).
Wall-clock time is reported too, with the break-even solve time: if solve times scaled up with
fixed ratios, multi-fidelity is faster in wall-clock once a finest-fidelity solve takes longer than
  t* = (training time MF - training time HF) / (equivalent solves HF - equivalent solves MF).

Reads figs/diffusion_multi/trials/ and figs/diffusion_multi_hf/trials/ (run_r2_12_trials.sh) and
writes figs/diffusion_multi/r2_12/:
  r2_12_trials.csv     one row per method and seed
  r2_12_summary.tex    mean ± sd over seeds (published seed excluded), failed runs counted
  r2_12_cost.pdf/.png  error per step vs. cumulative equivalent solves, and final error per seed
Run inside the container:  conda run -n mpart python r2_12_summary.py
"""
import csv
import glob
import os
import re

import h5py
import numpy as np

FIGS = "/root/figs"
OUT = os.path.join(FIGS, "diffusion_multi", "r2_12")
ORIGINAL_SEED = 204820152
METHODS = [("diffusion_multi", "Multi-fidelity (published)"), ("diffusion_multi_hf", "Finest fidelity only")]
# The relative RMSE of the mean is meaningless here (the reference mean is (0.5, 0.5), the prior mean),
# so, as in the paper's §5.3 table, the mean estimate itself is reported instead.
METRICS = [("cov_err", r"F\"{o}rstner"), ("mmd_mat", r"$\mathrm{MMD}_{M1.5}$"), ("mmd_sqe", r"$\mathrm{MMD}_G$")]
C = {"diffusion_multi": "#257de0", "diffusion_multi_hf": "#f47230"}  # reference palette, slots 1-2
TEXT, TEXT2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def cost_ratios():
    """Cost of one solve at fidelities 1, 2, 3 relative to fidelity 3."""
    with open(os.path.join(FIGS, "diffusion_multi", "fidelity_timing.csv")) as f:
        rows = {int(r["fidelity"]): r for r in csv.DictReader(f)}
    return {k: float(rows[k]["cost_relative_to_fidelity3"]) for k in (1, 2, 3)}, {k: float(rows[k]["median_s"]) for k in (1, 2, 3)}


def load(method, ratios):
    runs, failed = [], {}
    tdir = os.path.join(FIGS, method, "trials")
    for fname in sorted(glob.glob(os.path.join(tdir, f"{method}_seed*.jld2"))):
        with h5py.File(fname, "r") as f:
            r = {k: f["metrics"][k][()] for k in f["metrics"].keys()}
            for k in ("fidelities", "betas", "rESS", "N_evals", "train_time", "pde_time", "evals_per_fidelity"):
                r[k] = np.asarray(f[k][()])
            r["seed"] = int(f["seed"][()])
            r["wall_time"] = float(f["wall_time"][()])
            pts, wts = f[f["pts_final"][()][-1]][()], np.ravel(f[f["wts_final"][()][-1]][()])
            pts = pts if pts.shape[1] == 2 else pts.T
            r["mean_est"] = wts @ pts / wts.sum()  # final MIS-quadrature posterior mean
        # the HF-only setup has one fidelity, which is fidelity 3 of the multi-fidelity setup
        fid = r["fidelities"] if method == "diffusion_multi" else np.full_like(r["fidelities"], 3)
        r["step_cost"] = np.array([n * ratios[int(k)] for n, k in zip(r["N_evals"], fid)])
        r["cum_cost"] = np.cumsum(r["step_cost"])
        r["equiv"] = float(r["cum_cost"][-1])
        r["evals_by_fid"] = {k: int(r["N_evals"][fid == k].sum()) for k in (1, 2, 3)}
        r["reached"] = bool(fid[-1] == 3 and r["betas"][-1] == 1.0)
        runs.append(r)
    for fname in glob.glob(os.path.join(tdir, f"{method}_seed*.failed")):
        with open(fname) as f:
            lines = f.read().splitlines()
        failed[int(re.search(r"seed(\d+)", fname).group(1))] = lines[1] if len(lines) > 1 else "unknown"
    return runs, failed


def pm(x, fmt="{:.2E}"):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "--"
    return fmt.format(x[0]) if len(x) == 1 else (fmt + r" $\pm$ " + fmt).format(x.mean(), x.std(ddof=1))


def write(data, ratios, times):
    with open(os.path.join(OUT, "r2_12_trials.csv"), "w") as f:
        f.write("method,seed,reached_posterior,evals_f1,evals_f2,evals_f3,equiv_solves,train_s,pde_s,wall_s,mean_theta1,mean_theta2,"
                + ",".join(k for k, _ in METRICS) + "\n")
        for method, _ in METHODS:
            for r in data[method][0]:
                e = r["evals_by_fid"]
                f.write(f"{method},{r['seed']},{int(r['reached'])},{e[1]},{e[2]},{e[3]},{r['equiv']:.4g},"
                        f"{r['train_time'].sum():.1f},{r['pde_time'].sum():.2f},{r['wall_time']:.1f},"
                        f"{r['mean_est'][0]:.6g},{r['mean_est'][1]:.6g},"
                        + ",".join(f"{r[k][-1]:.6g}" for k, _ in METRICS) + "\n")
            for seed, reason in sorted(data[method][1].items()):
                f.write(f"{method},{seed},failed: {reason.replace(',', ';')}" + "," * (11 + len(METRICS)) + "\n")

    ref = np.loadtxt(os.path.join(OUT, "reference_mean.csv"), delimiter=",", skiprows=1, usecols=(0, 1))
    lines = [r"\begin{tabular}{@{}l" + "c" * (6 + len(METRICS)) + "@{}}", r"\toprule",
             r"Method & Runs (reach $\pi$, failed) & Evals at $f=1,2,3$ & Equiv.\ solves & Training [s] & "
             r"Mean $\theta_1$ & Mean $\theta_2$ & "
             + " & ".join(m for _, m in METRICS) + r" \\", r"\midrule"]
    stats = {}
    for method, label in METHODS:
        runs = [r for r in data[method][0] if r["seed"] != ORIGINAL_SEED]
        nf = len([s for s in data[method][1] if s != ORIGINAL_SEED])
        if not runs:
            continue
        ev = " / ".join(f"{np.mean([r['evals_by_fid'][k] for r in runs]):.0f}" for k in (1, 2, 3))
        stats[method] = (np.mean([r["equiv"] for r in runs]), np.mean([r["train_time"].sum() for r in runs]))
        lines.append(f"{label} & {len(runs) + nf} ({sum(r['reached'] for r in runs)}, {nf}) & {ev} & "
                     f"{pm([r['equiv'] for r in runs], '{:.1f}')} & {pm([r['train_time'].sum() for r in runs], '{:.0f}')} & "
                     f"{pm([r['mean_est'][0] for r in runs], '{:.4f}')} & {pm([r['mean_est'][1] for r in runs], '{:.4f}')} & "
                     + " & ".join(pm([r[k][-1] for r in runs]) for k, _ in METRICS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Equivalent solves: evaluations weighted by measured solve time relative to the finest fidelity "
              f"(t_1/t_3 = {ratios[1]:.3f}, t_2/t_3 = {ratios[2]:.3f}; t_3 = {times[3]:.3f} s). Mean $\\pm$ sd over seeds.",
              f"% Reference posterior mean ({ref[0]:.4f}, {ref[1]:.4f}); mean columns are the final MIS-quadrature estimate."]
    if len(stats) == 2:
        (c_mf, t_mf), (c_hf, t_hf) = stats["diffusion_multi"], stats["diffusion_multi_hf"]
        # wall-clock(MF) - wall-clock(HF) = (t_mf - t_hf) + t_solve * (c_mf - c_hf), at fixed cost ratios
        if c_hf > c_mf and t_mf <= t_hf:
            lines.append(f"% Multi-fidelity needs both less training ({t_mf:.0f} s vs {t_hf:.0f} s) and fewer equivalent solves "
                         f"({c_mf:.1f} vs {c_hf:.1f}): it is faster in wall-clock at any solve cost.")
        elif c_hf > c_mf:
            t_star = (t_mf - t_hf) / (c_hf - c_mf)
            lines.append(f"% Break-even finest-fidelity solve time: {t_star:.3g} s (measured: {times[3]:.3g} s). "
                         "Multi-fidelity is faster in wall-clock when a solve costs more than this.")
        else:
            lines.append(f"% Multi-fidelity uses no fewer equivalent solves ({c_mf:.1f} vs {c_hf:.1f}).")
    with open(os.path.join(OUT, "r2_12_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "legend.frameon": False})
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    for method, label in METHODS:
        runs = [r for r in data[method][0] if r["seed"] != ORIGINAL_SEED]
        if not runs:
            continue
        for k, r in enumerate(runs):
            axs[0].plot(r["cum_cost"], r["mmd_sqe"], color=C[method], linewidth=1, alpha=0.45, marker="o", markersize=3,
                        label=label if k == 0 else None)
        axs[1].scatter([r["equiv"] for r in runs], [r["mmd_sqe"][-1] for r in runs], s=40, color=C[method],
                       edgecolor="white", linewidth=1, alpha=0.85, label=label, zorder=3)
    axs[0].set(xlabel="Cumulative finest-fidelity-equivalent solves", ylim=(0, None))
    axs[0].set_title(r"$\mathrm{MMD}_G(\tilde\pi_j, \pi)$ relative to prior, each step (one line per seed)", loc="left", fontsize=11)
    axs[1].set(xlabel="Finest-fidelity-equivalent solves", ylim=(0, None))
    axs[1].set_title(r"Final $\mathrm{MMD}_G$ per seed", loc="left", fontsize=11)
    for ax in axs:
        ax.grid(color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axs[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "r2_12_cost.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "r2_12_cost.png"), dpi=150, bbox_inches="tight")


def main():
    os.makedirs(OUT, exist_ok=True)
    ratios, times = cost_ratios()
    data = {m: load(m, ratios) for m, _ in METHODS}
    for m, _ in METHODS:
        print(m, len(data[m][0]), "runs,", len(data[m][1]), "failed")
    write(data, ratios, times)
    figure(data)


if __name__ == "__main__":
    main()
