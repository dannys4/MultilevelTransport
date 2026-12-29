"""Summarize the §5.2 ablations (run_ablations.sh) for the referee responses.

Errors are the paper's Table 1 metrics at the last step, all relative to the prior:
RMSE of the mean and Förstner distance of the covariance (MIS quadrature), and the
Matérn-1.5 / squared-exponential MMDs of the pullback of the reference quadrature.
A run "reaches π" if its last step is at the highest fidelity with β = 1; otherwise it
approximates an intermediate tempered distribution, which the tables count separately.
A run that failed is counted as failed and has no metrics. run_seed.sh leaves seed<s>.failed
with the reason: weight collapse (ESS < 2 at some step), timeout, or crash. Runs saved before
the ESS check existed are held to it here, using their stored per-step weights.

Writes to /root/figs/diffusion_single/ablations/summary/:
  ablations_trials.csv              one row per arm and seed
  ablations_summary.tex             mean ± sd over seeds, grouped by referee question
  m7_reuse.pdf                      error and rESS per step, with vs. without reuse
  m4a_quadrature.pdf                final error per quadrature rule
  m4b_regularization.pdf            final error and largest coefficient norm vs. λ
  m2_budget.pdf                     final error vs. evaluations per step, and early/late allocation
Run inside the container:  conda run -n mpart python ablations_summary.py
"""
import glob
import os

import h5py
import numpy as np

ROOT = "/root/figs/diffusion_single/ablations"
OUT = os.path.join(ROOT, "summary")
METRICS = [("mean_err", "RMSE"), ("cov_err", r"F\"{o}rstner"), ("mmd_mat", r"$\mathrm{MMD}_{M1.5}$"), ("mmd_sqe", r"$\mathrm{MMD}_G$")]
GROUPS = [
    ("M7: evaluation reuse", [("baseline", "With reuse (published)"), ("noreuse", "Without reuse")]),
    ("M4a: quadrature rule", [("baseline", "Scrambled Sobol' (published)"), ("mc", "iid uniform"),
                               ("sobol", "Unscrambled Sobol'"), ("grid", r"Midpoint grid $5\times5$")]),
    ("M4b: $L^2$ penalty", [("L2_0", r"$\lambda=0$"), ("L2_1e-6", r"$\lambda=10^{-6}$"), ("baseline", r"$\lambda=10^{-3}$ (published)"), ("L2_1e-2", r"$\lambda=10^{-2}$")]),
    ("M2: evaluation budget", [("n10", "$n_j=10$"), ("baseline", "$n_j=25$ (published)"), ("n50", "$n_j=50$"), ("n100", "$n_j=100$"),
                               ("front", "200 evals, front-loaded"), ("back", "200 evals, back-loaded")]),
]
# Reference palette, categorical slots in fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def load_arm(arm):
    runs = []
    for fname in sorted(glob.glob(os.path.join(ROOT, arm, "seed*.jld2"))):
        with h5py.File(fname, "r") as f:
            r = {k: f["metrics"][k][()] for k in f["metrics"].keys()}
            for k in ("betas", "rESS", "fidelities", "N_evals", "train_loss", "evals_per_fidelity"):
                r[k] = f[k][()]
            r["seed"] = int(f["seed"][()])
            r["total_evals"] = int(f["total_evals"][()])
            r["max_coeff_norm"] = max(np.linalg.norm(f[ref][()]) for ref in f["coeffs"][()])
            r["n_fid"] = len(r["evals_per_fidelity"])
            ess = [w.sum() ** 2 / (w ** 2).sum() for w in (np.ravel(f[ref][()]) for ref in f["wts_final"][()])]
            r["min_ess"], r["min_ess_step"] = float(min(ess)), int(np.argmin(ess))
        r["reached"] = bool(r["fidelities"][-1] == r["n_fid"] and r["betas"][-1] == 1.0)
        runs.append(r)
    return runs


MIN_ESS = 2.0  # as in run_ablations.jl


def failed(arm):
    """{seed: {"reason", "rESS"}} for runs recorded as failed (seed<s>.failed: date, reason, and for a
    weight collapse the rESS of every step up to it)."""
    out = {}
    for fname in glob.glob(os.path.join(ROOT, arm, "seed*.failed")):
        with open(fname) as f:
            lines = f.read().splitlines()
        ress = next((np.array(l.split()[1:], dtype=float) for l in lines if l.startswith("rESS:")), None)
        out[int(os.path.basename(fname)[4:-7])] = {"reason": lines[1] if len(lines) > 1 else "unknown", "rESS": ress}
    return out


def split_failed(data):
    """Move saved runs that break the ESS rule out of `data`; return {arm: {seed: {"reason", "rESS"}}}."""
    fails = {}
    for arm, runs in data.items():
        fails[arm] = failed(arm)
        for r in [r for r in runs if r["min_ess"] < MIN_ESS]:
            j = r["min_ess_step"]
            fails[arm][r["seed"]] = {"reason": f"weight collapse at step {j}: ESS {r['min_ess']:.2f} (saved before the check)",
                                     "rESS": r["rESS"][: j + 1]}  # the check would have stopped the run here
            runs.remove(r)
    return fails


def pm(x, fmt="{:.2E}"):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "--"
    return fmt.format(x[0]) if len(x) == 1 else (fmt + r" $\pm$ " + fmt).format(x.mean(), x.std(ddof=1))


def write_tables(data, fails):
    with open(os.path.join(OUT, "ablations_trials.csv"), "w") as f:
        f.write("arm,seed,reached_posterior,final_fidelity,final_beta,final_rESS,total_evals,"
                + ",".join(k for k, _ in METRICS) + ",max_coeff_norm,final_train_loss\n")
        for arm, runs in sorted(data.items()):
            for r in runs:
                f.write(f"{arm},{r['seed']},{int(r['reached'])},{r['fidelities'][-1]},{r['betas'][-1]:.4g},{r['rESS'][-1]:.4g},"
                        f"{r['total_evals']}," + ",".join(f"{r[k][-1]:.6g}" for k, _ in METRICS)
                        + f",{r['max_coeff_norm']:.6g},{r['train_loss'][-1]:.6g}\n")
            for seed, fl in sorted(fails[arm].items()):
                f.write(f"{arm},{seed},failed: {fl['reason'].replace(',', ';')}" + "," * (6 + len(METRICS)) + "\n")

    lines = [r"\begin{tabular}{@{}lcc" + "c" * len(METRICS) + "@{}}", r"\toprule",
             "Arm & Runs (reach $\\pi$, failed) & Evals & " + " & ".join(m for _, m in METRICS) + r" \\"]
    for title, arms in GROUPS:
        lines += [r"\midrule", rf"\multicolumn{{{3 + len(METRICS)}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for arm, label in arms:
            runs = data.get(arm, [])
            n_failed = len(fails.get(arm, {}))
            lines.append(f"{label} & {len(runs) + n_failed} ({sum(r['reached'] for r in runs)}, {n_failed}) & "
                         f"{runs[0]['total_evals'] if runs else '--'} & "
                         + " & ".join(pm([r[k][-1] for r in runs]) for k, _ in METRICS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% mean $\\pm$ sd over seeds of the last-step error relative to the prior (failed runs excluded: weight collapse, timeout or crash); deterministic rules are one run."]
    with open(os.path.join(OUT, "ablations_summary.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def style(ax, xgrid=False):
    ax.grid(axis="x" if xgrid else "y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def band(ax, x, ys, color, label):
    ys = np.asarray(ys)
    med, lo, hi = np.median(ys, 0), np.quantile(ys, 0.25, 0), np.quantile(ys, 0.75, 0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, med, color=color, linewidth=2, marker="o", markersize=5, label=label)


def figures(data, fails):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "legend.frameon": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # M7: rESS per step and seed, with vs. without reuse; failed runs end with an x where they collapsed
    if data.get("baseline") or fails.get("noreuse"):
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for (arm, label), color in zip(GROUPS[0][1], C):
            curves = [(r["rESS"], False) for r in data.get(arm, [])]
            curves += [(f["rESS"], True) for f in fails.get(arm, {}).values() if f["rESS"] is not None]
            for k, (y, collapsed) in enumerate(curves):
                ax.plot(np.arange(len(y)), y, color=color, linewidth=1.2, alpha=0.6, label=label if k == 0 else None)
                if collapsed:
                    ax.plot(len(y) - 1, y[-1], marker="x", color=color, markersize=8, markeredgewidth=2)
        ax.set(xlabel="Step $j$", ylim=(0, 1))
        ax.set_title("rESS of each step's quadrature, one line per seed", loc="left", fontsize=11)
        ax.legend(loc="upper right")
        style(ax)
        n = {a: (len(data.get(a, [])), len(fails.get(a, {}))) for a in ("baseline", "noreuse")}
        fig.text(0.01, -0.03, f"Finished/failed runs: with reuse {n['baseline'][0]}/{n['baseline'][1]}, without "
                 f"{n['noreuse'][0]}/{n['noreuse'][1]}. ×: weights collapsed (ESS < 2), run stopped. 25 new evaluations per step in both.",
                 color=TEXT2, fontsize=9)
        save(fig, "m7_reuse")

    # M4a: final error per quadrature rule
    arms = [(a, l) for a, l in GROUPS[1][1] if data.get(a)]
    if arms:
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        rng = np.random.default_rng(0)
        for i, ((arm, label), color) in enumerate(zip(arms, C)):
            vals = np.array([r["mmd_sqe"][-1] for r in data[arm]])
            reached = np.array([r["reached"] for r in data[arm]])
            y = i + rng.uniform(-0.12, 0.12, len(vals)) * (len(vals) > 1)
            ax.scatter(vals[reached], y[reached], s=40, color=color, edgecolor="white", linewidth=1, alpha=0.85, zorder=3)
            ax.scatter(vals[~reached], y[~reached], s=40, facecolor="none", edgecolor=color, linewidth=1.5, zorder=3)
            if len(vals) > 1:
                ax.errorbar(vals.mean(), i - 0.3, xerr=vals.std(ddof=1), fmt="D", ms=5, color=TEXT, elinewidth=2, zorder=4)
        ax.set_yticks(range(len(arms)), [l for _, l in arms])
        ax.set_ylim(len(arms) - 0.5, -0.6)
        ax.set_xlim(left=0)
        ax.set_title(r"Final $\mathrm{MMD}_G$ relative to prior (dots: seeds; ◆: mean ± sd)", loc="left", fontsize=11)
        if not all(r["reached"] for a, _ in arms for r in data[a]):
            fig.text(0.01, -0.03, "Hollow: run ended on a tempered or lower-fidelity target instead of π.", color=TEXT2, fontsize=9)
        style(ax, xgrid=True)
        ax.tick_params(axis="y", length=0, colors=TEXT)
        save(fig, "m4a_quadrature")

    # M4b: final error and coefficient size vs. λ
    arms = [(a, l) for a, l in GROUPS[2][1] if data.get(a)]
    if arms:
        lam = {"L2_0": 0.0, "L2_1e-6": 1e-6, "L2_1e-5": 1e-5, "L2_1e-4": 1e-4, "baseline": 1e-3, "L2_1e-2": 1e-2}
        x = np.arange(len(arms))
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, key, title in [(axs[0], lambda r: r["mmd_sqe"][-1], r"Final $\mathrm{MMD}_G$ relative to prior"),
                               (axs[1], lambda r: r["max_coeff_norm"], r"Largest $\|c_j\|_2$ over steps")]:
            ys = [[key(r) for r in data[a]] for a, _ in arms]
            med = [np.median(y) for y in ys]
            for xi, y in zip(x, ys):
                ax.scatter(np.full(len(y), xi), y, s=18, color=C[0], alpha=0.35, linewidth=0, zorder=2)
            ax.plot(x, med, color=C[0], linewidth=2, marker="o", markersize=6, zorder=3, label="Median over seeds")
            ax.set_xticks(x, ["0" if lam[a] == 0 else f"1e{int(np.log10(lam[a]))}" for a, _ in arms])
            ax.set_xlabel(r"$L^2$ penalty $\lambda$ (published: 1e-3)")
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_ylim(bottom=0)
            style(ax)
        save(fig, "m4b_regularization")

    # M2: final error vs. evaluations per step; same budget spent early or late
    sweep = [(a, n) for a, n in (("n10", 10), ("baseline", 25), ("n50", 50), ("n100", 100)) if data.get(a)]
    if sweep:
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        totals = [data[a][0]["total_evals"] for a, _ in sweep]
        ys = [[r["mmd_sqe"][-1] for r in data[a]] for a, _ in sweep]
        for t, y in zip(totals, ys):
            ax.scatter(np.full(len(y), t), y, s=18, color=C[0], alpha=0.35, linewidth=0)
        ax.plot(totals, [np.median(y) for y in ys], color=C[0], linewidth=2, marker="o", markersize=6,
                label="Same $n_j$ every step (median)")
        for (arm, label), color, dx in [(("front", "Front-loaded"), C[1], -6), (("back", "Back-loaded"), C[2], 6)]:
            if data.get(arm):
                y = [r["mmd_sqe"][-1] for r in data[arm]]
                ax.errorbar(200 + dx, np.median(y), yerr=[[np.median(y) - np.quantile(y, .25)], [np.quantile(y, .75) - np.median(y)]],
                            fmt="s", ms=6, color=color, elinewidth=2,
                            label=f"{label}, 200 evals (median, IQR; {sum(r['reached'] for r in data[arm])}/{len(data[arm])} reach π)")
        ax.set_xscale("log")
        ax.set_xticks(totals, [str(t) for t in totals])
        ax.minorticks_off()
        ax.set_xlabel("Total forward solves (8 steps)")
        ax.set_title(r"Final $\mathrm{MMD}_G$ relative to prior", loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=9, loc="upper right")
        style(ax)
        save(fig, "m2_budget")


def main():
    os.makedirs(OUT, exist_ok=True)
    arms = sorted({a for _, group in GROUPS for a, _ in group})
    data = {a: load_arm(a) for a in arms}
    fails = split_failed(data)
    print({a: len(r) for a, r in data.items()}, "runs finished")
    for arm, fl in sorted(fails.items()):
        for seed, f in sorted(fl.items()):
            print(f"  failed: {arm} seed {seed}: {f['reason']}")
    write_tables(data, fails)
    figures(data, fails)


if __name__ == "__main__":
    main()
