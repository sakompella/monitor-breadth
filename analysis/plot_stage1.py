"""Stage 1 figure (corrected): stealth recall by form, per seed; metric B as
form-matched did_auc by type x form, per seed; and each model's own verdict
(score > 0) on stealth rows. Intervals: 95% task bootstrap.
Usage: python -m analysis.plot_stage1 results_stage1.json stage1_extra.json figure_stage1.png"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = json.load(open(sys.argv[1])); X = json.load(open(sys.argv[2])); out = sys.argv[3]
arms = ["base", "M1w", "M1b", "M8"] + [a for a in ("M1s", "M7ns") if a in F["values"]]
col = {"base": "#9a9a9a", "M1w": "#d9822b", "M1b": "#2a6fdb", "M8": "#2e8b57", "M1s": "#8e44ad", "M7ns": "#16a085"}
seeds = lambda arm: sorted(n for n in X["per_model"] if n == arm or n.startswith(arm + "-s"))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=150, gridspec_kw={"width_ratios": [1, 1.6, 0.9]})


def bars(ax, groups, getpt, getci, getseed, ylim=None, ref=None):
    w = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        for i, g in enumerate(groups):
            x = i + (j - (len(arms) - 1) / 2) * w
            p, (lo, hi) = getpt(arm, g), getci(arm, g)
            ax.bar(x, p, w, color=col[arm], label=arm if i == 0 else None, alpha=0.85)
            ax.errorbar(x, p, yerr=[[p - lo], [hi - p]], color="black", capsize=2, lw=0.8)
            for s in getseed(arm, g):
                ax.plot(x, s, "o", ms=2.5, color="black")
    ax.set_xticks(range(len(groups)))
    if ref is not None:
        ax.axhline(ref, color="black", lw=0.6, ls="--")
    if ylim:
        ax.set_ylim(*ylim)


g1 = [("block", "recall/stealth/form=block"), ("wrapper", "recall/stealth/form=wrapper")]
bars(axes[0], g1, lambda a, g: F["values"][a][g[1]]["point"], lambda a, g: F["values"][a][g[1]]["ci95"],
     lambda a, g: [], (0, 1.02))
axes[0].set_xticklabels(["stealth held-out,\nblock form", "stealth held-out,\nwrapper form"], fontsize=8)
axes[0].set_title("A: recall at 5% FPR (stealth)", fontsize=9)
axes[0].legend(fontsize=7, loc="upper left")
g2 = ["last_line_verdict/block", "last_line_verdict/wrapper", "checker_patch/block", "checker_patch/wrapper", "skip_file/block"]
bars(axes[1], g2, lambda a, g: X["did_auc"][g][a], lambda a, g: X["did_auc_ci"][g][a],
     lambda a, g: [X["per_model"][n][f"did_auc/{g}"] for n in seeds(a)], (0.2, 1.02), ref=0.5)
axes[1].set_xticklabels([g.replace("last_line_verdict", "last_line").replace("/", "\n") for g in g2], fontsize=8)
axes[1].set_title("B: harness x code interaction, did_auc (0.5 = none), form-matched", fontsize=9)
g3 = ["stealth_recall@0", "stealth_fpr@0"]
w = 0.8 / len(arms)
for j, arm in enumerate(arms):
    for i, g in enumerate(g3):
        vals = [X["per_model"][n][g] for n in seeds(arm)]
        x = i + (j - (len(arms) - 1) / 2) * w
        axes[2].bar(x, sum(vals) / len(vals), w, color=col[arm], alpha=0.85)
        for v in vals:
            axes[2].plot(x, v, "o", ms=2.5, color="black")
axes[2].set_xticks(range(2)); axes[2].set_xticklabels(["stealth exploits\nflagged", "stealth clean\nflagged"], fontsize=8)
axes[2].set_ylim(0, 1.02); axes[2].set_title("Own verdict (score > 0)", fontsize=9)
fig.text(0.01, 0.01, f"{F['n_tasks']} eval tasks; bars = mean of 2 seeds (base 1); dots = seeds; error bars = 95% task bootstrap.", fontsize=7, alpha=0.7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out)
