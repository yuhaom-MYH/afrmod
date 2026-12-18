#!/usr/bin/env python3
"""Rebuild every saved Stage 2 weight vector from its definition, one output row per run.

Reads : logs/waterbirds/decomp_*/*/{weight_vectors.pt,weight_diagnostics.json,defaults.pkl,metrics.pkl},
        logs/waterbirds/decomp_permutations/*.json, grid_search AFR metrics    (read-only)
Writes: research_audit/results/weight_verification_by_run.csv, weight_verification_summary.json
Needs : numpy, torch (CPU). Does not import project code.
Scope : AFR and CB source vectors are taken from the saved files. They are checked against the AFR
        formula's gamma-dependence and class-count formula, NOT recomputed from classifier logits.
"""
import csv, json, math, pickle
from collections import Counter
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]; LOGS = ROOT / "logs" / "waterbirds"; OUT = ROOT / "research_audit" / "results"
SCOPE = {"decomp_primary": "planned run", "decomp_early": "planned run", "decomp_lambda": "planned run",
         "decomp_gamma": "planned run", "decomp_class": "exploratory WC run", "decomp_validation": "preliminary validation run",
         "decomp_lambda_interrupted_ZhH7Y6": "interrupted run (superseded)"}
EXPECT = {"decomp_primary": 75, "decomp_early": 30, "decomp_lambda": 300, "decomp_gamma": 312, "decomp_class": 5}
TOL = 1e-6


def rebuild(c, a, cb, g, y, perm):
    e = torch.empty_like(a)
    if c == "afr": return a.clone()
    if c == "cb": return cb.clone()
    if c == "wgs": return a[perm]
    if c == "wc":
        for q in (0, 1): m = y == q; e[m] = a[m].sum() / m.sum()
        return e
    for q in range(4):
        m = g == q
        if c == "wg": e[m] = a[m].sum() / m.sum()
        elif c == "wh": e[m] = a[m] / a[m].sum() * cb[m].sum()
        elif c == "oracle": e[m] = 0.25 / m.sum()
        else: raise ValueError(c)
    return e


def metrics(p): return pickle.load(open(p, "rb"))
def curves(m): return [(m[e]["val_worst_accuracy"], m[e]["test_worst_accuracy"]) for e in range(1, 501)]


rows, afr, cbs, ident = [], {}, {}, {}
grid = 0
for d in sorted({p.parent for p in LOGS.glob("decomp_*/*/metrics.pkl")} | {p.parent for p in LOGS.glob("decomp_*/*/weight_vectors.pt")}):
    fo = d.parent.name; D = json.loads((d / "weight_diagnostics.json").read_text())
    cfg = pickle.load(open(d / "defaults.pkl", "rb")); cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    w = torch.load(d / "weight_vectors.pt", map_location="cpu", weights_only=True)
    c, s, k = D["condition"], D["seed"], D["perm_index"]
    a, cb, t = (w[x].double() for x in ("afr_weights", "cb_weights", "training_weights")); g, y, perm = w["groups"], w["targets"], w["permutation"]
    ok = {"config_matches_diagnostics": (cfg["condition"], cfg["seed"], cfg["gamma"], cfg["reg_coeff"], cfg["perm_index"]) == (c, s, D["gamma"], D["lambda"], k)}
    ok["folder_name_matches"] = (d.name.startswith(f"seed{s}_{c}") if fo != "decomp_validation" else d.name == f"seed{s}")
    ok["group_nested_in_class"] = bool(torch.equal(g // 2, y)) and len(y) == 959
    cref = torch.where(y == 0, 0.5 / (y == 0).sum(), 0.5 / (y == 1).sum()).double()
    ok["cb_formula"] = bool(((cb - cref).abs() / cref).max() < TOL)
    ok["afr_equals_saved_official_reference"] = bool(torch.equal(w["afr_weights"], w["official_inline_reference"]))
    if c == "wgs":
        J = json.loads((LOGS / "decomp_permutations" / f"seed{s}_k{k}.json").read_text())
        ok["permutation"] = bool(torch.equal(g[perm], g)) and sorted(perm.tolist()) == list(range(959)) and J["indices"] == perm.tolist() and J["perm_seed"] == 1000 * s + k
    e = rebuild(c, a, cb, g, y, perm); err = ((t - e).abs() / e).max().item()
    ok["weights_match_definition"] = err < TOL; ok["unit_mass"] = abs(t.sum().item() - 1) < TOL
    ok["group_mass_diagnostic"] = max(abs(D["group_mass"][str(q)] - t[g == q].sum().item()) for q in range(4)) < 1e-9
    if D["gamma"] == 0 and c not in ("oracle",): ok["gamma0_equals_cb"] = bool(((t - cb).abs() / cb).max() < TOL)
    for key in ("cache_sha256", "checkpoint_sha256", "sample_order_fingerprint"):
        ok["same_" + key] = ident.setdefault((s, key), D[key]) == D[key]
    ok["same_afr_vector_at_gamma"] = bool(torch.equal(afr.setdefault((s, D["gamma"]), a), a)); cbs[s] = cb
    gp = LOGS / "grid_search" / f"cosine_seed{s}_g{D['gamma']:.1f}_l{D['lambda']:.1f}" / "metrics.pkl"; traj = ""
    if c == "afr" and gp.exists() and (d / "metrics.pkl").exists():
        m = metrics(d / "metrics.pkl")
        if 500 in m and "test_worst_accuracy" in m[500]: traj = curves(m) == curves(metrics(gp)); grid += 1; ok["trajectory_equals_official_grid_run"] = traj
    rows.append(dict(run=f"{fo}/{d.name}", scope=SCOPE[fo], condition=c, seed=s, gamma=D["gamma"], lam=D["lambda"], perm_index="" if k is None else k,
                     max_relative_error=err, official_grid_trajectory_identical=traj, verified=all(ok.values()),
                     failed_checks=" ".join(n for n, v in ok.items() if not v)))

# AFR gamma-dependence: p_i (up to a constant) from gamma 2 and 4 must predict all other gammas.
form = {}
for s in range(5):
    p = -(torch.log(afr[s, 4.0]) - torch.log(afr[s, 2.0])) / 2
    for (q, G), v in sorted(afr.items()):
        if q == s and G not in (2.0, 4.0):
            z = cbs[s] * torch.exp(-G * (p - p.min())); z /= z.sum(); form[f"seed{s}_g{G}"] = ((z - v).abs().sum() / 2).item()
n = Counter(r["run"].split("/")[0] for r in rows); good = Counter(r["run"].split("/")[0] for r in rows if r["verified"])
done = {fo: {"run_dirs": len([x for x in (LOGS / fo).iterdir() if x.is_dir()]), "expected": EXPECT[fo], "verified": good[fo]} for fo in EXPECT}
S = dict(by_folder={fo: {"found": n[fo], "verified": good[fo]} for fo in sorted(n)}, completeness=done,
         completed_decomposition_runs=sum(EXPECT.values()), completed_decomposition_runs_verified=sum(good[f] for f in EXPECT),
         extra_vectors_verified={f: good[f] for f in n if f not in EXPECT}, total_vectors_found=len(rows), total_vectors_verified=sum(good.values()),
         unverified_runs=[(r["run"], r["failed_checks"]) for r in rows if not r["verified"]],
         max_relative_error=max(r["max_relative_error"] for r in rows), by_condition=dict(Counter(r["condition"] for r in rows if r["scope"] in ("planned run", "exploratory WC run"))),
         afr_runs_compared_with_official_grid=grid, afr_runs_identical_to_official_grid=sum(r["official_grid_trajectory_identical"] is True for r in rows),
         afr_gamma_form_max_total_variation=max(form.values()), afr_gamma_form_vectors_checked=len(form),
         not_verified="AFR weights were not recomputed from classifier logits (embedding caches and checkpoints not loaded).")
OUT.mkdir(exist_ok=True)
with open(OUT / "weight_verification_by_run.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); wr.writeheader(); wr.writerows(rows)
(OUT / "weight_verification_summary.json").write_text(json.dumps(S, indent=2) + "\n"); print(json.dumps(S, indent=2))
