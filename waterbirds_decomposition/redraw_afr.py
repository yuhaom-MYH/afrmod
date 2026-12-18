from pathlib import Path
import json
import pickle
import shutil
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HOME = Path.home()
ROOT = HOME / "ml-projects/afr_jetstream_backup/logs/waterbirds"
OLD = HOME / "Desktop/AFR_Overleaf"
OUT = HOME / "Desktop/AFR_Overleaf_v2"

FIG = OUT / "figures"
TAB = OUT / "tables"

for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

# ==============================================
# Global publication style
# ==============================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.facecolor": "white"
})

C = {
    "ERM": "#b8b8b8",
    "CB": "#777777",
    "WG": "#5b9bd5",
    "WH": "#bd7155",
    "WGS": "#d6a33b",
    "Oracle": "#609a83",
    "AFR": "#244a78",
    "WC": "#a38bb5"
}

G = [
    "#4477aa",
    "#a9cce3",
    "#e6b65a",
    "#a46a3c"
]

def read(name):
    return pd.read_csv(
        OLD / "data" / f"{name}.csv"
    )

def save(fig, name):
    fig.tight_layout(pad=0.8)

    for ext in ("pdf", "png"):
        fig.savefig(
            FIG / f"{name}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06
        )

    plt.close(fig)
    print("Created:", name, flush=True)

def grid(ax):
    ax.grid(
        axis="y",
        color="#e6e6e6",
        linewidth=0.7
    )

def legend(ax, ncol):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=ncol,
        columnspacing=1.1,
        handlelength=2,
        borderaxespad=0
    )

def percent(ax, ymax=100):
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(
        MultipleLocator(20)
    )
    grid(ax)

def metrics(seed, cond):
    folder = (
        "decomp_class"
        if cond == "wc"
        else "decomp_primary"
    )

    path = (
        ROOT / folder
        / f"seed{seed}_{cond}"
        / "metrics.pkl"
    )

    with path.open("rb") as f:
        return pd.DataFrame.from_dict(
            pickle.load(f),
            orient="index"
        ).sort_index()

def diag(seed, cond):
    path = (
        ROOT / "decomp_primary"
        / f"seed{seed}_{cond}"
        / "weight_diagnostics.json"
    )

    return json.loads(path.read_text())

def bars(names, values, name):
    x = np.arange(len(names))

    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)

    fig, ax = plt.subplots(
        figsize=(6.3, 3.25)
    )

    ax.bar(
        x,
        mean,
        width=0.65,
        color=[C[n] for n in names],
        yerr=sd,
        error_kw={
            "ecolor": "#333333",
            "lw": 1,
            "capsize": 3,
            "capthick": 1
        }
    )

    for i, (m, s) in enumerate(zip(mean, sd)):
        ax.text(
            i, m+s+1.5,
            f"{m:.1f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_xticks(x, names)
    ax.set_ylabel("Test WGA (%)")

    percent(ax, 105)
    save(fig, name)

# ==============================================
# Figure 01: Primary performance
# ==============================================

p = read("primary_seed_results")
p = p.set_index("seed").sort_index()

assert list(p.index) == list(range(5))
assert np.isclose(p.afr.mean(), 86.24484185368615)
assert np.isclose(p.wg.mean(), 85.04114774367797)
assert np.isclose(p.wc.mean(), 64.70953436807095)

names = [
    "ERM", "CB", "WG", "WH",
    "WGS", "Oracle", "AFR"
]

bars(
    names,
    p[[n.lower() for n in names]].to_numpy(),
    "fig01_primary_wga"
)

# ==============================================
# Replace Figures 02 and 03 with compact tables
# ==============================================

for src in (OLD / "tables").glob("*.tex"):
    shutil.copy2(src, TAB / src.name)

def fmt(r):
    return (
        f"{r.mean_pp:+.2f} "
        f"[{r.ci_lower:.2f}, "
        f"{r.ci_upper:.2f}]"
    )

a = read("primary_contrasts")

q = pd.DataFrame({
    "Contrast": a.contrast,
    "Difference (pp) [95% CI]": [
        fmt(r) for r in a.itertuples()
    ]
})

q.to_latex(
    TAB / "tab02_primary_contrasts.tex",
    index=False,
    escape=True
)

a = read("robustness_contrasts")

a["result"] = [
    fmt(r) for r in a.itertuples()
]

q = a.pivot(
    index="contrast",
    columns="protocol",
    values="result"
).reindex([
    "WG - CB",
    "AFR - WG",
    "AFR - WGS",
    "WGS - WG",
    "WH - CB",
    "Interaction"
])

q = q[[
    "Fixed 500",
    "Early stopping",
    "Lambda retuning"
]].reset_index()

q = q.rename(columns={
    "contrast": "Contrast",
    "Early stopping": "Early stop",
    "Lambda retuning": "Retuned lambda"
})

assert not q.isna().any().any()

q.to_latex(
    TAB / "tab05_robustness.tex",
    index=False,
    escape=True
)

# ==============================================
# Figure 04: Gamma sensitivity
# ==============================================

d = read("gamma_seed_results")

assert len(d) == 8 * 5 * 6

assert not d.duplicated([
    "gamma", "seed", "condition"
]).any()

styles = {
    "afr": ("AFR", "o", "-"),
    "wg": ("WG", "s", "-"),
    "wh": ("WH", "^", "-"),
    "wgs": ("WGS", "D", "-"),
    "cb": ("CB", None, "--"),
    "oracle": ("Oracle", None, ":")
}

def curve(ax, cond, field, label=None):
    lab, marker, ls = styles[cond]

    v = d[d.condition == cond]
    v = v.groupby("gamma")[field].mean()
    v = v.sort_index()

    ax.plot(
        v.index,
        v,
        label=label or lab,
        color=C[lab],
        marker=marker,
        ls=ls,
        lw=1.7,
        ms=4
    )

fig, ax = plt.subplots(
    figsize=(6.3, 3.4)
)

for c in [
    "afr", "wg", "wh",
    "wgs", "cb", "oracle"
]:
    curve(ax, c, "test_wga")

ax.set_xticks(sorted(d.gamma.unique()))
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel("Test WGA (%)")

grid(ax)
legend(ax, 3)

save(fig, "fig04_gamma_wga")

# ==============================================
# Figure 05: Effective sample size
# ==============================================

fig, ax = plt.subplots(
    figsize=(6.3, 3.3)
)

e = d.pivot(
    index=["gamma", "seed"],
    columns="condition",
    values="ess"
)

assert (e > 0).all().all()

assert np.allclose(
    e.afr,
    e.wgs,
    rtol=1e-5,
    atol=1e-6
), "AFR/WGS ESS mismatch"

for c in ["afr", "wg", "wh", "cb", "oracle"]:
    curve(
        ax,
        c,
        "ess",
        "AFR / WGS" if c == "afr" else None
    )

ax.set_yscale("log")
ax.set_xticks(sorted(d.gamma.unique()))
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel("Effective sample size")

grid(ax)
legend(ax, 3)

save(fig, "fig05_gamma_ess")

# ==============================================
# Figure 06: Class-level decomposition
# ==============================================

names = ["CB", "WC", "WG", "AFR"]

bars(
    names,
    p[[n.lower() for n in names]].to_numpy(),
    "fig06_wc_decomposition"
)

# ==============================================
# Shared stacked bar chart function
# ==============================================

def stacked(
    v, labels, colors, names,
    ylabel, filename
):
    fig, ax = plt.subplots(
        figsize=(6.3, 3.15)
    )

    bottom = np.zeros(len(v))
    x = np.arange(len(v))

    for j, (color, name) in enumerate(
        zip(colors, names)
    ):
        ax.bar(
            x,
            v[:, j],
            bottom=bottom,
            width=0.68,
            color=color,
            label=name,
            edgecolor="white",
            linewidth=0.35
        )

        bottom += v[:, j]

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)

    percent(ax)
    legend(ax, len(names))

    save(fig, filename)

# ==============================================
# Figure 07: Class weight mass
# ==============================================

cm = [[50.0, 50.0]]

for s in range(5):
    cm.append([
        100 * diag(s, "afr")["class_mass"][str(c)]
        for c in range(2)
    ])

cm = np.asarray(cm)

assert np.allclose(
    cm.sum(axis=1),
    100,
    atol=1e-3
)

stacked(
    cm,
    ["CB"] + [f"AFR {s}" for s in range(5)],
    ["#4477aa", "#e6b65a"],
    ["Class 0", "Class 1"],
    "Class weight mass (%)",
    "fig07_class_mass"
)

# ==============================================
# Figure 08: Group-wise accuracy
# ==============================================

a = read("seed3_group_accuracy")
a = a.set_index("Condition")

fig, ax = plt.subplots(
    figsize=(6.5, 3.45)
)

x = np.arange(4)
w = 0.125

names = [
    "CB", "WC", "WG",
    "WH", "AFR", "Oracle"
]

for j, n in enumerate(names):
    v = a.loc[
        n, ["G0", "G1", "G2", "G3"]
    ].astype(float)

    ax.bar(
        x + (j-2.5)*w,
        v,
        w*0.94,
        color=C[n],
        label=n
    )

ax.set_xticks(
    x, ["G0", "G1", "G2", "G3"]
)

ax.set_ylabel("Test accuracy (%)")

percent(ax)
legend(ax, 3)

save(fig, "fig08_seed3_group_accuracy")

# ==============================================
# Figure 09: WH learning dynamics
# ==============================================

f = metrics(3, "wh").loc[1:500]

epoch = int(
    f.val_worst_accuracy.idxmax()
)

fig, ax = plt.subplots(
    figsize=(6.3, 3.25)
)

for split, color, ls in [
    ("train", "#888888", "-"),
    ("val", "#c27c36", "--"),
    ("test", "#244a78", "-")
]:
    ax.plot(
        f.index,
        100 * f[f"{split}_accuracy_2_0"],
        color=color,
        ls=ls,
        lw=1.4 if split != "train" else 0.8,
        label=split.capitalize()
    )

ax.axvline(
    epoch,
    color="#777777",
    ls=":",
    lw=1,
    label=f"Selected epoch ({epoch})"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Group 2 accuracy (%)")
ax.set_ylim(0, 100)

grid(ax)
legend(ax, 2)

save(fig, "fig09_seed3_wh_g2")

# ==============================================
# Figure 10: Group mass and ESS
# ==============================================

fig, axs = plt.subplots(
    1, 2,
    figsize=(6.5, 3.1),
    sharex=True
)

specs = [
    (
        axs[0],
        "group_mass",
        [
            ("cb", "wh", "CB / WH"),
            ("wg", "afr", "WG / AFR")
        ],
        "Group weight mass (%)"
    ),
    (
        axs[1],
        "group_ess_ratio",
        [
            ("cb", "wg", "CB / WG"),
            ("afr", "wh", "AFR / WH")
        ],
        "ESS / group size (%)"
    )
]

for ax, field, groups, ylabel in specs:
    x = np.arange(4)

    for j, (a, b, label) in enumerate(groups):
        va = np.array([
            100 * diag(3, a)[field][str(g)]
            for g in range(4)
        ])

        vb = np.array([
            100 * diag(3, b)[field][str(g)]
            for g in range(4)
        ])

        assert np.allclose(
            va, vb,
            atol=1e-3,
            rtol=1e-5
        ), (field, a, b)

        ax.bar(
            x + (j-0.5)*0.36,
            va,
            0.33,
            color=["#999999", "#4477aa"][j],
            label=label
        )

    ax.set_xticks(
        x, ["G0", "G1", "G2", "G3"]
    )

    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        105 if field == "group_ess_ratio" else 60
    )

    grid(ax)
    legend(ax, 1)

save(fig, "fig10_seed3_mass_ess")

# ==============================================
# Figure 12: WGA learning curves
# ==============================================

fig, ax = plt.subplots(
    figsize=(6.3, 3.25)
)

for n in ["CB", "WG", "WH", "AFR"]:
    f = metrics(
        3, n.lower()
    ).loc[1:500]

    ax.plot(
        f.index,
        100 * f.test_worst_accuracy,
        color=C[n],
        lw=1.4,
        label=n
    )

ax.set_xlabel("Epoch")
ax.set_ylabel("Test WGA (%)")

grid(ax)
legend(ax, 4)

save(fig, "fig12_seed3_learning_curves")

# ==============================================
# Figure 13: Group mass across seeds
# ==============================================

m = read("all_seed_group_mass")

m = pd.concat([
    m[
        (m.condition == "cb") &
        (m.seed == 0)
    ],
    m[
        m.condition == "afr"
    ].sort_values("seed"),
    m[
        (m.condition == "oracle") &
        (m.seed == 0)
    ]
])

labels = [
    f"AFR {r.seed}"
    if r.condition == "afr"
    else {
        "cb": "CB",
        "oracle": "Oracle"
    }[r.condition]
    for r in m.itertuples()
]

v = m[[
    "G0", "G1", "G2", "G3"
]].to_numpy()

assert np.allclose(
    v.sum(axis=1),
    100,
    atol=1e-3
)

stacked(
    v,
    labels,
    G,
    ["G0", "G1", "G2", "G3"],
    "Group weight mass (%)",
    "fig13_all_seed_group_mass"
)

# ==============================================
# Verification
# ==============================================

pdfs = sorted(FIG.glob("*.pdf"))
pngs = sorted(FIG.glob("*.png"))
tables = sorted(TAB.glob("*.tex"))

assert len(pdfs) == 10
assert len(pngs) == 10

assert all(
    x.stat().st_size > 0
    for x in pdfs + pngs + tables
)

print("\n===== REDESIGN COMPLETE =====")
print("PDF:", len(pdfs))
print("PNG:", len(pngs))
print("Tables:", len(tables))
print("Directory:", OUT)
print("REDESIGN: PASS")
