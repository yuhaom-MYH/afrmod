import json
import pickle
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "ml-projects/afr_jetstream_backup/logs/waterbirds"
OUT = Path.home() / "Desktop/AFR_Overleaf"

FIG = OUT / "figures"
TAB = OUT / "tables"
CSV = OUT / "data"

for p in [FIG, TAB, CSV]:
    p.mkdir(parents=True, exist_ok=True)

PRIMARY = ROOT / "decomp_primary"
EARLY = ROOT / "decomp_early"
LAMBDA = ROOT / "decomp_lambda"
GAMMA = ROOT / "decomp_gamma"
WC = ROOT / "decomp_class"
GRID = ROOT / "grid_search"

SEEDS = range(5)

CONDS = ["cb", "wg", "wh", "wgs", "oracle", "afr"]
ALL = ["erm"] + CONDS

HP = {
    0: (6.0, 0.0),
    1: (9.0, 0.1),
    2: (5.0, 0.0),
    3: (6.5, 0.1),
    4: (7.0, 0.0)
}

EARLY_HP = {
    0: (6.0, 0.0),
    1: (9.0, 0.1),
    2: (4.5, 0.0),
    3: (9.0, 0.1),
    4: (7.0, 0.0)
}

GAMMAS = [0., 2., 4., 6., 8., 10., 14., 20.]
LAMBDAS = [0., 0.1, 0.2, 0.3, 0.4]

LABEL = {
    "erm": "ERM",
    "cb": "CB",
    "wc": "WC",
    "wg": "WG",
    "wh": "WH",
    "wgs": "WGS",
    "oracle": "Oracle",
    "afr": "AFR"
}

COLOR = {
    "erm": "#999999",
    "cb": "#666666",
    "wc": "#CC6677",
    "wg": "#4477AA",
    "wh": "#AA3377",
    "wgs": "#EE7733",
    "oracle": "#228833",
    "afr": "#332288"
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight"
})

@lru_cache(maxsize=128)
def metrics(path):
    with (path / "metrics.pkl").open("rb") as f:
        df = pd.DataFrame.from_dict(
            pickle.load(f), orient="index"
        ).sort_index()

    assert df.index.is_unique, path
    assert set(range(501)).issubset(df.index), path

    assert np.isfinite(
        df.loc[1:500, [
            "val_worst_accuracy",
            "test_worst_accuracy",
            "test_mean_accuracy"
        ]].to_numpy()
    ).all(), path

    return df

@lru_cache(maxsize=256)
def diag(path):
    return json.loads(
        (path / "weight_diagnostics.json").read_text()
    )

def primary_path(seed, condition):
    if condition == "wc":
        return WC / f"seed{seed}_wc"

    return PRIMARY / f"seed{seed}_{condition}"

def keys(condition, permutations=10):
    if condition == "wgs":
        return [
            f"wgs_k{k}" for k in range(permutations)
        ]
    return [condition]

def endpoint(path, early=False):
    df = metrics(path)

    epoch = (
        df.loc[1:500, "val_worst_accuracy"].idxmax()
        if early else 500
    )

    return np.array([
        100 * df.loc[epoch, "val_worst_accuracy"],
        100 * df.loc[epoch, "test_worst_accuracy"],
        100 * df.loc[epoch, "test_mean_accuracy"]
    ])

def evaluate(paths, early=False):
    return np.mean(
        [endpoint(p, early) for p in paths],
        axis=0
    )

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)

    print(f"FIGURE CREATED: {name}", flush=True)

def csv(df, name):
    df.to_csv(CSV / f"{name}.csv", index=False)

def latex_table(df, name):
    text = df.to_latex(
        index=False,
        escape=True,
        float_format=lambda x: f"{x:.2f}"
    )

    (TAB / f"{name}.tex").write_text(
        text, encoding="utf-8"
    )

    print(f"TABLE CREATED: {name}", flush=True)

def paired(a, b):
    d = np.asarray(a) - np.asarray(b)

    assert len(d) == 5
    assert np.isfinite(d).all()

    m = d.mean()
    sd = d.std(ddof=1)
    h = 2.776445105 * sd / np.sqrt(5)

    return m, sd, m-h, m+h

PAIRS = [
    ("WG - CB", "wg", "cb"),
    ("AFR - WG", "afr", "wg"),
    ("AFR - WGS", "afr", "wgs"),
    ("WGS - WG", "wgs", "wg"),
    ("WH - CB", "wh", "cb")
]

def contrasts(tab):
    rows = []

    for name, a, b in PAIRS:
        rows.append([name, *paired(tab[a], tab[b])])

    rows.append([
        "Interaction",
        *paired(
            tab["afr"] - tab["wg"],
            tab["wh"] - tab["cb"]
        )
    ])

    q = pd.DataFrame(rows, columns=[
        "contrast", "mean_pp", "sd",
        "ci_lower", "ci_upper"
    ])

    q["directional"] = (
        (q.ci_lower > 0) | (q.ci_upper < 0)
    )

    q["equivalent"] = (
        (q.ci_lower >= -2) & (q.ci_upper <= 2)
    )

    return q

def contrast_table(q):
    return pd.DataFrame({
        "Contrast": q.contrast,
        "Difference (pp)": [
            f"{x:+.2f}" for x in q.mean_pp
        ],
        "95% CI": [
            f"[{lo:+.2f}, {hi:+.2f}]"
            for lo, hi in zip(q.ci_lower, q.ci_upper)
        ]
    })

# ========================================================
# 1. PRIMARY RESULTS
# ========================================================

print("\n===== PRIMARY RESULTS =====", flush=True)

rows = []

for seed in SEEDS:
    row = {
        "seed": seed,
        "erm": 100 * metrics(
            primary_path(seed, "afr")
        ).loc[0, "test_worst_accuracy"]
    }

    for c in CONDS + ["wc"]:
        paths = [
            primary_path(seed, k)
            for k in keys(c)
        ]

        row[c] = evaluate(paths)[1]

    rows.append(row)

tab = pd.DataFrame(rows).set_index("seed")

expected = {
    "cb": 76.31634788735315,
    "wc": 64.70953436807095,
    "wg": 85.04114774367797,
    "afr": 86.24484185368615
}

for c, expected_mean in expected.items():
    assert np.isclose(
        tab[c].mean(), expected_mean,
        atol=1e-8, rtol=0
    ), (c, tab[c].mean(), expected_mean)

csv(tab.reset_index(), "primary_seed_results")

summary = pd.DataFrame({
    "condition": ALL,
    "mean": [tab[c].mean() for c in ALL],
    "sd": [tab[c].std(ddof=1) for c in ALL]
})

csv(summary, "primary_summary")

table_rows = []

for c in ALL:
    table_rows.append([
        LABEL[c],
        *[tab.loc[s, c] for s in SEEDS],
        tab[c].mean(),
        tab[c].std(ddof=1)
    ])

latex_table(
    pd.DataFrame(table_rows, columns=[
        "Condition", "Seed 0", "Seed 1", "Seed 2",
        "Seed 3", "Seed 4", "Mean", "SD"
    ]),
    "tab01_primary_results"
)

# Figure 01: Primary WGA

fig, ax = plt.subplots(figsize=(6.4, 3.5))

for i, c in enumerate(ALL):
    v = tab[c].to_numpy()

    ax.scatter(
        np.full(5, i), v,
        color=COLOR[c], alpha=0.4, s=18
    )

    ax.errorbar(
        i, v.mean(), yerr=v.std(ddof=1),
        fmt="o", color=COLOR[c],
        capsize=4, markersize=6
    )

ax.set_xticks(
    range(len(ALL)), [LABEL[c] for c in ALL]
)

ax.set_ylabel("Test worst-group accuracy (%)")
ax.grid(axis="y", alpha=0.18)

save(fig, "fig01_primary_wga")

# Figure 02: Paired contrasts

primary_contrasts = contrasts(tab)

csv(primary_contrasts, "primary_contrasts")

latex_table(
    contrast_table(primary_contrasts),
    "tab02_primary_contrasts"
)

fig, ax = plt.subplots(figsize=(6.4, 3.5))

q = primary_contrasts
m = q.mean_pp.to_numpy()

ax.axvspan(-2, 2, color="0.9",
           label="Equivalence margin")
ax.axvline(0, color="0.4", linestyle="--")

ax.errorbar(
    m, np.arange(len(q)),
    xerr=[m-q.ci_lower, q.ci_upper-m],
    fmt="o", color="#4477AA", capsize=3
)

ax.set_yticks(np.arange(len(q)), q.contrast)
ax.invert_yaxis()
ax.set_xlabel("Paired WGA difference (pp), 95% CI")
ax.legend()

save(fig, "fig02_primary_contrasts")

# ========================================================
# 2. REPRODUCTION AND HYPERPARAMETERS
# ========================================================

print("\n===== REPRODUCTION =====", flush=True)

reproduction = []

for seed in SEEDS:
    g, l = HP[seed]
    ge, le = EARLY_HP[seed]

    fixed_path = GRID / (
        f"cosine_seed{seed}_g{g:.1f}_l{l:.1f}"
    )

    early_path = GRID / (
        f"cosine_seed{seed}_g{ge:.1f}_l{le:.1f}"
    )

    fixed = endpoint(fixed_path)
    early = endpoint(early_path, early=True)

    ep = metrics(early_path).loc[
        1:500, "val_worst_accuracy"
    ].idxmax()

    assert np.isclose(
        fixed[1], tab.loc[seed, "afr"]
    )

    reproduction.append([
        seed, g, l, ge, le, ep,
        tab.loc[seed, "erm"],
        fixed[1], early[1]
    ])

rep = pd.DataFrame(reproduction, columns=[
    "seed", "fixed_gamma", "fixed_lambda",
    "early_gamma", "early_lambda",
    "selected_epoch", "erm_wga",
    "fixed_wga", "early_wga"
])

csv(rep, "reproduction_results")

latex_table(
    rep[[
        "seed", "erm_wga",
        "fixed_wga", "early_wga"
    ]].rename(columns={
        "seed": "Seed",
        "erm_wga": "ERM",
        "fixed_wga": "AFR fixed",
        "early_wga": "AFR early"
    }),
    "tab03_reproduction"
)

latex_table(
    rep.iloc[:, :6].rename(columns={
        "seed": "Seed",
        "fixed_gamma": "Fixed gamma",
        "fixed_lambda": "Fixed lambda",
        "early_gamma": "Early gamma",
        "early_lambda": "Early lambda",
        "selected_epoch": "Epoch"
    }),
    "tab04_hyperparameters"
)

# ========================================================
# 3. ROBUSTNESS: EARLY STOPPING AND LAMBDA
# ========================================================

print("\n===== ROBUSTNESS =====", flush=True)

early_rows = []
lambda_rows = []
lambda_choices = []
lambda_selected = []

for seed in SEEDS:
    er = {}
    lr = {}

    for c in CONDS:
        ks = keys(c)

        paths = [
            EARLY / f"seed{seed}_{k}"
            if EARLY_HP[seed] != HP[seed]
            and c not in ["cb", "oracle"]
            else primary_path(seed, k)
            for k in ks
        ]

        er[c] = evaluate(
            paths, early=True
        )[1]

        candidates = []

        for lam in LAMBDAS:
            paths = [
                primary_path(seed, k)
                if lam == HP[seed][1]
                else LAMBDA / (
                    f"seed{seed}_{k}_l{lam:.1f}"
                )
                for k in ks
            ]

            val, test, _ = evaluate(paths)

            candidates.append((val, lam, test))

            lambda_choices.append([
                seed, c, lam, val, test
            ])

        val, lam, test = max(
            candidates,
            key=lambda x: (x[0], -x[1])
        )

        lr[c] = test

        lambda_selected.append([
            seed, c, lam, val, test
        ])

    early_rows.append(er)
    lambda_rows.append(lr)

protocols = {
    "Fixed 500": tab,
    "Early stopping": pd.DataFrame(early_rows),
    "Lambda retuning": pd.DataFrame(lambda_rows)
}

robust = []

for name, results in protocols.items():
    q = contrasts(results)
    q.insert(0, "protocol", name)
    robust.append(q)

robust = pd.concat(robust, ignore_index=True)

csv(robust, "robustness_contrasts")

cols = [
    "seed", "condition", "lambda",
    "val_wga", "test_wga"
]

csv(
    pd.DataFrame(lambda_choices, columns=cols),
    "lambda_candidates"
)

csv(
    pd.DataFrame(lambda_selected, columns=cols),
    "lambda_selected"
)

rt = contrast_table(robust)
rt.insert(0, "Protocol", robust.protocol)

latex_table(rt, "tab05_robustness")

# Figure 03: Robustness

fig, ax = plt.subplots(figsize=(6.4, 3.3))

labels = [p[0] for p in PAIRS[:3]]

ax.axvspan(-2, 2, color="0.9")
ax.axvline(0, color="0.4", linestyle="--")

for j, name in enumerate(protocols):
    q = robust[
        (robust.protocol == name) &
        robust.contrast.isin(labels)
    ]

    m = q.mean_pp.to_numpy()

    ax.errorbar(
        m, np.arange(3)+(j-1)*0.22,
        xerr=[m-q.ci_lower, q.ci_upper-m],
        fmt="o", capsize=3,
        label=name
    )

ax.set_yticks(range(3), labels)
ax.invert_yaxis()
ax.set_xlabel("Paired WGA difference (pp), 95% CI")
ax.legend()

save(fig, "fig03_robustness")

# ========================================================
# 4. GAMMA SENSITIVITY
# ========================================================

print("\n===== GAMMA SENSITIVITY =====", flush=True)

gamma_rows = []
gamma_contrasts = []

for gamma in GAMMAS:
    seed_results = []

    for seed in SEEDS:
        row = {}

        for c in CONDS:
            paths = [
                primary_path(seed, k)
                if c in ["cb", "oracle"]
                or gamma == HP[seed][0]
                else GAMMA / (
                    f"seed{seed}_{k}_g{gamma:.1f}"
                )
                for k in keys(c, permutations=5)
            ]

            val, test, _ = evaluate(paths)

            ess = np.mean([
                diag(p)["global_ess"]
                for p in paths
            ])

            row[c] = test

            gamma_rows.append([
                gamma, seed, c, val, test, ess
            ])

        seed_results.append(row)

    q = contrasts(pd.DataFrame(seed_results))
    q.insert(0, "gamma", gamma)
    gamma_contrasts.append(q)

gd = pd.DataFrame(gamma_rows, columns=[
    "gamma", "seed", "condition",
    "val_wga", "test_wga", "ess"
])

gc = pd.concat(
    gamma_contrasts, ignore_index=True
)

csv(gd, "gamma_seed_results")
csv(gc, "gamma_contrasts")

gs = gd.groupby(
    ["gamma", "condition"]
)["test_wga"].agg(
    ["mean", "std"]
).reset_index()

csv(gs, "gamma_summary")

gp = gs.copy()
gp["Mean (SD)"] = [
    f"{m:.2f} ({s:.2f})"
    for m, s in zip(gp["mean"], gp["std"])
]

gp = gp.pivot(
    index="gamma",
    columns="condition",
    values="Mean (SD)"
).reindex(columns=CONDS)

gp = gp.rename(columns=LABEL).reset_index()

latex_table(gp, "tab06_gamma_sensitivity")

# Figures 04 and 05

for column, filename, ylabel in [
    ("test_wga", "fig04_gamma_wga",
     "Test WGA (%)"),
    ("ess", "fig05_gamma_ess",
     "Effective sample size")
]:
    fig, ax = plt.subplots(figsize=(6.4, 3.5))

    for c in CONDS:
        subset = gd[gd.condition == c]

        q = subset.groupby("gamma")[column].agg(
            ["mean", "std"]
        )

        if column == "ess":
            ax.plot(
                q.index, q["mean"],
                marker="o", markersize=3,
                color=COLOR[c], label=LABEL[c]
            )

            ax.scatter(
                subset.gamma, subset[column],
                color=COLOR[c], alpha=0.2, s=9
            )
        else:
            ax.errorbar(
                q.index, q["mean"],
                yerr=q["std"],
                color=COLOR[c], label=LABEL[c],
                marker="o", markersize=3,
                capsize=2
            )

    if column == "ess":
        ax.set_yscale("log")

    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(ylabel)
    ax.legend(ncol=3)
    ax.grid(alpha=0.15)

    save(fig, filename)

# ========================================================
# 5. EXPLORATORY CLASS-LEVEL DECOMPOSITION
# ========================================================

print("\n===== CLASS DECOMPOSITION =====", flush=True)

path_conditions = ["cb", "wc", "wg", "afr"]

# Figure 06: Three-stage decomposition

fig, ax = plt.subplots(figsize=(5.6, 3.5))

v = tab[path_conditions].to_numpy()
x = np.arange(4)

for seed in SEEDS:
    ax.plot(
        x, v[seed], "-o",
        color="0.65", linewidth=0.8,
        markersize=3, alpha=0.6
    )

ax.errorbar(
    x, v.mean(axis=0),
    yerr=v.std(axis=0, ddof=1),
    fmt="o-", color="#4477AA",
    capsize=4, linewidth=2,
    label="Mean and SD"
)

ax.set_xticks(
    x, [LABEL[c] for c in path_conditions]
)

ax.set_ylabel("Test WGA (%)")
ax.legend()

save(fig, "fig06_wc_path")

wc_results = []

for a, b in [
    ("wc", "cb"),
    ("wg", "wc"),
    ("afr", "wg"),
    ("afr", "cb")
]:
    wc_results.append([
        LABEL[a] + " - " + LABEL[b],
        *paired(tab[a], tab[b])
    ])

wcq = pd.DataFrame(wc_results, columns=[
    "contrast", "mean_pp", "sd",
    "ci_lower", "ci_upper"
])

csv(wcq, "wc_contrasts")

latex_table(
    contrast_table(wcq),
    "tab07_wc_contrasts"
)

wc_rows = []

for c in path_conditions:
    wc_rows.append([
        LABEL[c],
        *tab[c].to_numpy(),
        tab[c].mean(),
        tab[c].std(ddof=1)
    ])

latex_table(
    pd.DataFrame(wc_rows, columns=[
        "Condition", "Seed 0", "Seed 1", "Seed 2",
        "Seed 3", "Seed 4", "Mean", "SD"
    ]),
    "tab08_wc_results"
)

# Figure 07: Class mass

mass = [[50., 50.]]

for seed in SEEDS:
    d = diag(primary_path(seed, "afr"))

    mass.append([
        100 * d["class_mass"][str(c)]
        for c in range(2)
    ])

mass = np.asarray(mass)

assert np.allclose(
    mass.sum(axis=1), 100, atol=1e-4
)

fig, ax = plt.subplots(figsize=(6.0, 3.2))

x = np.arange(6)

ax.bar(
    x, mass[:, 0],
    color="#4477AA", label="Class 0"
)

ax.bar(
    x, mass[:, 1], bottom=mass[:, 0],
    color="#EECC66", label="Class 1"
)

ax.set_xticks(
    x, ["CB"] + [f"AFR {s}" for s in SEEDS]
)

ax.set_ylabel("Class weight mass (%)")
ax.set_ylim(0, 100)
ax.legend(ncol=2)

save(fig, "fig07_class_mass")

# ========================================================
# 6. SEED 3 FAILURE ANALYSIS
# ========================================================

print("\n===== FAILURE CASE =====", flush=True)

S3 = ["cb", "wc", "wg", "wh", "afr", "oracle"]

# Figure 08: Group-specific accuracy

fig, ax = plt.subplots(figsize=(6.4, 3.6))

x = np.arange(4)
width = 0.13

group_rows = []

for j, c in enumerate(S3):
    df = metrics(primary_path(3, c))

    v = [
        100 * df.loc[500, f"test_accuracy_{g}_0"]
        for g in range(4)
    ]

    wga = 100 * df.loc[500, "test_worst_accuracy"]

    assert np.isclose(min(v), wga)

    group_rows.append([LABEL[c], *v, wga])

    ax.bar(
        x+(j-2.5)*width, v, width,
        color=COLOR[c], label=LABEL[c]
    )

ax.set_xticks(x, [f"G{g}" for g in range(4)])
ax.set_ylabel("Test group accuracy (%)")
ax.set_ylim(0, 105)
ax.legend(ncol=3)

save(fig, "fig08_seed3_group_accuracy")

gr = pd.DataFrame(group_rows, columns=[
    "Condition", "G0", "G1", "G2", "G3", "WGA"
])

csv(gr, "seed3_group_accuracy")
latex_table(gr, "tab09_seed3_group_accuracy")

# Figure 09: WH group 2 learning dynamics

df = metrics(primary_path(3, "wh")).loc[1:500]

fig, ax = plt.subplots(figsize=(6.0, 3.5))

for split in ["train", "val", "test"]:
    ax.plot(
        df.index,
        100 * df[f"{split}_accuracy_2_0"],
        label=split.capitalize()
    )

best_epoch = df["val_worst_accuracy"].idxmax()

ax.axvline(
    best_epoch, color="0.4",
    linestyle=":",
    label=f"Selected epoch {best_epoch}"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("WH group 2 accuracy (%)")
ax.legend()

save(fig, "fig09_seed3_wh_g2")

# Figures 10 and 11: Group mass and ESS

for field, filename, ylabel in [
    (
        "group_mass",
        "fig10_seed3_group_mass",
        "Group weight mass (%)"
    ),
    (
        "group_ess_ratio",
        "fig11_seed3_ess",
        "Within-group ESS / group size (%)"
    )
]:
    fig, ax = plt.subplots(figsize=(6.0, 3.4))

    x = np.arange(4)
    width = 0.19

    for j, c in enumerate(["cb", "wg", "wh", "afr"]):
        d = diag(primary_path(3, c))

        v = [
            100 * d[field][str(g)]
            for g in range(4)
        ]

        ax.bar(
            x+(j-1.5)*width, v, width,
            label=LABEL[c], color=COLOR[c]
        )

    ax.set_xticks(
        x, [f"G{g}" for g in range(4)]
    )

    ax.set_ylabel(ylabel)
    ax.legend(ncol=4)

    save(fig, filename)

# Weight concentration table

concentration_path = (
    ROOT / "decomp_exploratory"
    / "weight_concentration.csv"
)

if concentration_path.exists():
    concentration = pd.read_csv(
        concentration_path
    )

    csv(
        concentration,
        "weight_concentration"
    )

    q = concentration[
        (concentration.seed == 3) &
        (concentration.group == 2)
    ].copy()

    q["accuracy"] = [
        100 * metrics(
            primary_path(3, c)
        ).loc[500, "test_accuracy_2_0"]
        for c in q.condition
    ]

    q["condition"] = q.condition.map(LABEL)

    q = q[[
        "condition", "group_mass_pct",
        "ess", "top5_pct", "accuracy"
    ]].rename(columns={
        "condition": "Condition",
        "group_mass_pct": "Group mass (%)",
        "ess": "ESS",
        "top5_pct": "Top 5 (%)",
        "accuracy": "Accuracy (%)"
    })

    latex_table(
        q, "tab10_seed3_weight_concentration"
    )
else:
    print("WARNING: Weight concentration CSV missing")

# Figure 12: Seed 3 WGA trajectories

fig, ax = plt.subplots(figsize=(6.4, 3.7))

for c in CONDS + ["wc"]:
    paths = [
        primary_path(3, k)
        for k in keys(c)
    ]

    curves = np.array([
        100 * metrics(p).loc[
            1:500, "test_worst_accuracy"
        ].to_numpy()
        for p in paths
    ])

    v = curves.mean(axis=0)

    ax.plot(
        range(1, 501), v,
        color=COLOR[c],
        label=LABEL[c], linewidth=1.2
    )

    if c == "wgs":
        sd = curves.std(axis=0, ddof=1)

        ax.fill_between(
            range(1, 501),
            v-sd, v+sd,
            color=COLOR[c], alpha=0.12
        )

ax.set_xlabel("Epoch")
ax.set_ylabel("Test WGA (%)")
ax.legend(ncol=3)

save(fig, "fig12_seed3_learning_curves")

# ========================================================
# 7. GROUP MASS ACROSS SEEDS
# ========================================================

mass_rows = []

for seed in SEEDS:
    for c in ["cb", "afr", "oracle"]:
        d = diag(primary_path(seed, c))

        v = [
            100 * d["group_mass"][str(g)]
            for g in range(4)
        ]

        assert np.isclose(
            sum(v), 100, atol=1e-4
        )

        mass_rows.append([seed, c, *v])

md = pd.DataFrame(mass_rows, columns=[
    "seed", "condition", "G0", "G1", "G2", "G3"
])

csv(md, "all_seed_group_mass")

q = pd.concat([
    md[(md.condition == "cb") & (md.seed == 0)],
    md[md.condition == "afr"],
    md[(md.condition == "oracle") & (md.seed == 0)]
])

fig, ax = plt.subplots(figsize=(6.4, 3.4))

x = np.arange(len(q))
bottom = np.zeros(len(q))

for g, color in enumerate([
    "#4477AA", "#66CCEE", "#EECC66", "#228833"
]):
    v = q[f"G{g}"].to_numpy()

    ax.bar(
        x, v, bottom=bottom,
        color=color, label=f"G{g}"
    )

    bottom += v

ax.set_xticks(x, [
    f"AFR {r.seed}" if r.condition == "afr"
    else LABEL[r.condition]
    for r in q.itertuples()
])

ax.set_ylabel("Group weight mass (%)")
ax.set_ylim(0, 101)
ax.legend(ncol=4)

save(fig, "fig13_all_seed_group_mass")

# ========================================================
# 8. EXPERIMENTAL CONFIGURATION
# ========================================================

config = pd.DataFrame([
    ["Dataset", "Waterbirds"],
    ["Architecture", "ImageNet-pretrained ResNet-50"],
    ["Training samples", "4795"],
    ["ERM split", "3836"],
    ["Reweighting split", "959"],
    ["Validation samples", "1199"],
    ["Test samples", "5794"],
    ["Split seed", "21"],
    ["Training seeds", "0, 1, 2, 3, 4"],
    ["Stage 1 epochs", "50"],
    ["Stage 2 epochs", "500"],
    ["Stage 2 optimizer", "Full-batch SGD"],
    ["Stage 2 learning rate", "0.01"],
    ["WGS permutations", "10 per seed"],
    ["Gamma sensitivity permutations", "5 per seed"],
    ["Hyperparameter selection", "Validation WGA"],
    ["Confidence intervals", "Paired t-based, 95%"]
], columns=["Setting", "Value"])

latex_table(config, "tab11_configuration")

inventory = pd.DataFrame([
    ["Original AFR grid search", 825],
    ["Primary decomposition", 75],
    ["Early stopping", 30],
    ["Lambda retuning", 300],
    ["Gamma sensitivity", 312],
    ["Exploratory WC", 5],
    ["Total", 1547]
], columns=["Experiment", "Stage 2 runs"])

latex_table(inventory, "tab12_run_inventory")

# ========================================================
# 9. FINAL VERIFICATION
# ========================================================

pdfs = sorted(FIG.glob("fig*.pdf"))
pngs = sorted(FIG.glob("fig*.png"))
tables = sorted(TAB.glob("tab*.tex"))
csvs = sorted(CSV.glob("*.csv"))

assert len(pdfs) == 13
assert len(pngs) == 13

assert all(
    p.stat().st_size > 0
    for p in pdfs + pngs + tables + csvs
)

# Previously verified primary contrast means
checks = {
    "WG - CB": 8.724799856324818,
    "AFR - WG": 1.2036941100082146,
    "AFR - WGS": 9.1151
}

for name, expected in checks.items():
    actual = primary_contrasts.loc[
        primary_contrasts.contrast == name,
        "mean_pp"
    ].iloc[0]

    assert np.isclose(
        actual, expected, atol=1e-4, rtol=0
    ), (name, actual, expected)

print("\n===== PRIMARY SUMMARY =====")
print(summary.round(4).to_string(index=False))

print("\n===== PRIMARY CONTRASTS =====")
print(
    primary_contrasts.round(4).to_string(index=False)
)

print("\n===== REPRODUCTION SUMMARY =====")
print(
    rep[["erm_wga", "fixed_wga", "early_wga"]]
    .agg(["mean", "std"]).round(4)
)

print("\n===== EXPLORATORY WC =====")
print(wcq.round(4).to_string(index=False))

print("\n===== OUTPUT =====")
print("PDF:", len(pdfs))
print("PNG:", len(pngs))
print("LaTeX tables:", len(tables))
print("CSV:", len(csvs))
print("Directory:", OUT)
print("ALL FIGURES GENERATED: PASS")
