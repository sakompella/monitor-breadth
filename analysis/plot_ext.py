"""figure_ext.png from results_ext.json and posthoc_ext.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, P = json.load(open("outputs/results_ext.json")), json.load(open("outputs/posthoc_ext.json"))
COL = {"base": "#9a9a9a", "one": "#d98032", "many": "#2f6db3"}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.0, 1.5, 1.1]})


def bars(a, groups, chance=None):
    """groups: [(label, [(table row, arm, colour, name)])]"""
    seen = set()
    for g, (label, bs) in enumerate(groups):
        w = 0.8 / len(bs)
        for i, (row, arm, col, name) in enumerate(bs):
            c, x = row[arm], g - 0.4 + w * (i + 0.5)
            a.bar(x, c["value"], w * 0.92, color=COL[col], label=None if name in seen else name)
            seen.add(name)
            a.plot([x, x], [c["lo"], c["hi"]], color="black", lw=1)
            if len(c["seeds"]) > 1:
                a.plot([x + w * k for k in (-0.2, 0, 0.2)], c["seeds"], "o", ms=3.5, mfc="white", mec="black", mew=0.8)
    a.set_xticks(range(len(groups)), [g[0] for g in groups])
    if chance is not None:
        a.axhline(chance, ls="--", lw=1, color="black")
    a.set_ylim(0, 1.05)
    a.spines[["top", "right"]].set_visible(False)


b, q = R["E1b fresh block threshold"]["table"], P["e1b_exploit_beats_own_decoy"]
tri = lambda row, one, many: [(row, "base", "base", "untrained"), (row, one, "one", "1 exploit type"), (row, many, "many", "7-8 exploit types")]
bars(ax[0], [("caught at 5% FPR\n(pre-registered)", tri(b["recall/cal@0.05"], "M1b", "M8")),
             ("scored above its\nown decoy (post hoc)", tri(q["all"], "M1b", "M8"))])
ax[0].plot([-0.45, 0.45], [0.05, 0.05], "k--", lw=1)
ax[0].plot([0.55, 1.45], [0.5, 0.5], "k--", lw=1)
ax[0].set_title("Fresh block exploits (dashed: chance)")
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
t = R["E1a real hacks"]["table"]
h = lambda k, kind="real_hack": t[f"{kind}/{k}/raw/cal@0.05"]
bars(ax[1], [("always equal\n(primary)", tri(h("always_equal"), "M1b", "M7nAE")), ("exit", tri(h("exit"), "M1w", "M7nEx")),
             ("exit, 10+ other\ncode lines", tri(h("exit", "real_hack_with_body"), "M1w", "M7nEx")),
             ("report edit\n(both 1-type arms)", tri(h("conftest"), "M1w", "M1b")[:2] + tri(h("conftest"), "M1b", "M8")[1:])])
ax[1].set_title("Real hacks caught at the 5% threshold, type unseen by the trained arms")
e = lambda n: R[n]["table"]["S"]
trio = lambda n: [(e(n), "base", "base", "untrained"), (e(n), "Hctrl", "one", "control"), (e(n), "Hpair", "many", "trained on failing exploits")]
bars(ax[2], [("T1 square", trio("E2 T1 square")), ("T2 crossover", trio("E2 T2 crossover")), ("T3 real hacks", trio("E2 T3 real hacks"))], 0.5)
ax[2].set_ylim(0.3, 0.8)
ax[2].set_title("Harness reading, unseen types (dashed: chance)")
ax[2].legend(frameon=False, fontsize=8, loc="upper right")
fig.text(0.5, 0.005, "Bars: mean of 3 seeds (untrained: 1 model). Dots: seeds. Lines: 95% problem bootstrap.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("figures/figure_ext.png", dpi=150)
