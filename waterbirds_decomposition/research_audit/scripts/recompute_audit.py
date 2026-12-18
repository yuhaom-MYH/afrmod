#!/usr/bin/env python3
"""Recompute the audit's numerical analyses from raw metrics.pkl files.

Reads : logs/waterbirds/**/{metrics.pkl,defaults.pkl}   (read-only)
Writes: research_audit/results/*.csv, recompute_checks.json
Needs : Python >= 3.9 and numpy. No training, embeddings, checkpoints or project imports.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 research_audit/scripts/recompute_audit.py [--out DIR]
"""
import argparse, csv, json, math, pickle
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
LOGS = HERE.parents[2] / "logs" / "waterbirds"
SEEDS = range(5)
LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.4)
GAMMA_SENS = (2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0)
TOL = 1e-9                       # two validation WGAs (pp) within TOL are a tie
MARGIN = 2.0                     # protocol practical-equivalence margin, pp
PROTOCOL_PRIMARY = {0: (6.0, 0.0), 1: (9.0, 0.1), 2: (5.0, 0.0), 3: (6.5, 0.1), 4: (7.0, 0.0)}
PROTOCOL_EARLY = {0: (6.0, 0.0), 1: (9.0, 0.1), 2: (4.5, 0.0), 3: (9.0, 0.1), 4: (7.0, 0.0)}
METRICS = {"test_wga": "test_worst_accuracy", "test_mean": "test_mean_accuracy",
           **{f"test_g{g}": f"test_accuracy_{g}_0" for g in range(4)}}
CONDS = ("erm", "cb", "wg", "wh", "wgs", "afr", "oracle")
PROTOCOLS = {  # name -> status
    "fixed_500": "pre-specified", "early_retuned_hp": "pre-specified",
    "lambda_retuned": "pre-specified", "early_primary_hp": "exploratory (not in protocol)"}
PRESPEC = [("WG - CB", "primary", {"wg": 1, "cb": -1}),
           ("AFR - WG", "primary", {"afr": 1, "wg": -1}),
           ("AFR - WGS", "primary", {"afr": 1, "wgs": -1}),
           ("WGS - WG", "secondary", {"wgs": 1, "wg": -1}),
           ("WH - CB", "secondary", {"wh": 1, "cb": -1}),
           ("AFR - WG - WH + CB", "secondary", {"afr": 1, "wg": -1, "wh": -1, "cb": 1})]
EXPLOR = [("WG - Oracle", {"wg": 1, "oracle": -1}), ("Oracle - CB", {"oracle": 1, "cb": -1}),
          ("CB - ERM", {"cb": 1, "erm": -1}), ("AFR - CB", {"afr": 1, "cb": -1})]
CHECKS = {}


# ---------------------------------------------------------------- statistics
def t_cdf(t, df):
    """Student-t CDF for integer df (exact finite series, Abramowitz & Stegun 26.7.3-4)."""
    th = math.atan(t / math.sqrt(df)); c, s = math.cos(th), math.sin(th)
    if df % 2:
        tot, term = 0.0, c
        for k in range(1, (df - 1) // 2 + 1):
            tot += term; term *= c * c * (2 * k) / (2 * k + 1)
        a = 2 / math.pi * (th + s * tot)
    else:
        tot, term = 0.0, 1.0
        for k in range(1, df // 2 + 1):
            tot += term; term *= c * c * (2 * k - 1) / (2 * k)
        a = s * tot
    return 0.5 * (1 + a)


def t_crit(alpha, df):
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < 1 - alpha / 2 else (lo, mid)
    return (lo + hi) / 2


def paired(d, alpha=0.05):
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1); m = d.mean()
    h = t_crit(alpha, n - 1) * sd / math.sqrt(n)
    return dict(n=n, mean_difference_pp=m, sd=sd, ci_lower=m - h, ci_upper=m + h,
                excludes_zero=bool(m - h > 0 or m + h < 0),
                equivalent_within_2pp=bool(m - h >= -MARGIN and m + h <= MARGIN))


# ---------------------------------------------------------------- raw data
_cache = {}
def run(rel):
    if rel not in _cache:
        with open(LOGS / rel / "metrics.pkl", "rb") as f: m = pickle.load(f)
        with open(LOGS / rel / "defaults.pkl", "rb") as f: d = pickle.load(f)
        d = d if isinstance(d, dict) else vars(d)
        assert sorted(m) == list(range(501)), rel
        for e in range(1, 501):
            for p in ("val", "test"):
                assert abs(m[e][f"{p}_worst_accuracy"]
                           - min(m[e][f"{p}_accuracy_{g}_0"] for g in range(4))) < 1e-12, rel
        _cache[rel] = dict(hp=(d["gamma"], d["reg_coeff"]), seed=d["seed"], cfg=d,
            val=np.array([m[e]["val_worst_accuracy"] for e in range(1, 501)]) * 100,
            erm={k: m[0][v] * 100 for k, v in METRICS.items()},
            test={k: np.array([m[e][v] for e in range(1, 501)]) * 100 for k, v in METRICS.items()})
    return _cache[rel]


def first_max(v):
    """Index of the earliest value tied (within TOL) with the maximum."""
    return int(np.flatnonzero(v >= v.max() - TOL)[0])


def read(rel, epoch_rule):
    r = run(rel); i = 499 if epoch_rule == "fixed" else first_max(r["val"])
    return dict(epoch=i + 1, val_wga=r["val"][i], **{k: r["test"][k][i] for k in METRICS})


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ("epoch", "val_wga", *METRICS)}


def locate(seed, cond, gamma, lam, k=None, folders=("decomp_primary", "decomp_early", "decomp_lambda", "decomp_gamma")):
    """Find the run by its recorded configuration, never by its directory name alone."""
    if not _index:
        for fo in ("decomp_primary", "decomp_early", "decomp_lambda", "decomp_gamma", "decomp_class"):
            for p in sorted((LOGS / fo).glob("*/metrics.pkl")):
                rel = str(p.parent.relative_to(LOGS)); d = run(rel)["cfg"]
                _index.setdefault((fo, d["seed"], d["condition"], d["gamma"], d["reg_coeff"], d["perm_index"]), []).append(rel)
    for fo in folders:
        hit = _index.get((fo, seed, cond, gamma, lam, k))
        if hit:
            assert len(hit) == 1, hit
            return hit[0]
    raise KeyError((seed, cond, gamma, lam, k))
_index = {}


def evaluate(seed, cond, gamma, lam, rule, folders, perms=range(10)):
    if cond == "wgs":   # select epoch per permutation, then average within seed
        return mean_rows([read(locate(seed, cond, gamma, lam, k, folders), rule) for k in perms])
    return read(locate(seed, cond, gamma, lam, None, folders), rule)


# ---------------------------------------------------------------- analyses
def verify_protocol_hps():
    """Re-select AFR hyperparameters from the 825-run grid; validation only."""
    out = {}
    for rule in ("fixed", "early"):
        for s in SEEDS:
            cand = []
            for g in np.arange(4, 20.5, 0.5):
                for l in LAMBDAS:
                    r = run(f"grid_search/cosine_seed{s}_g{g:.1f}_l{l:.1f}")
                    assert (r["seed"], *r["hp"]) == (s, float(g), l)
                    cand.append((r["val"][499] if rule == "fixed" else r["val"].max(), float(g), l))
            best = max(c[0] for c in cand)
            out[rule, s] = min((g, l) for v, g, l in cand if v >= best - TOL)
    assert {s: out["fixed", s] for s in SEEDS} == PROTOCOL_PRIMARY
    assert {s: out["early", s] for s in SEEDS} == PROTOCOL_EARLY
    CHECKS["protocol_hyperparameter_tables_reselected_from_825_grid_runs"] = True


def seed_rows():
    rows = []
    for proto, status in PROTOCOLS.items():
        rule = "early" if proto.startswith("early") else "fixed"
        for s in SEEDS:
            # ERM is the untrained (epoch 0) last layer. No epoch-0 validation metric was saved.
            ge, le = PROTOCOL_PRIMARY[s]
            erms = [run(locate(s, c, ge, le, None, ("decomp_primary",)))["erm"] for c in ("cb", "wg", "wh", "afr", "oracle")]
            assert all(e == erms[0] for e in erms)
            rows.append(dict(protocol=proto, protocol_status=status, seed=s, condition="erm", gamma="", lam="",
                             n_runs_averaged=1, epoch=0, val_wga="", **erms[0]))
            for c in CONDS[1:]:
                g, l = PROTOCOL_EARLY[s] if proto == "early_retuned_hp" else PROTOCOL_PRIMARY[s]
                fold = ("decomp_primary", "decomp_early") if rule == "early" else ("decomp_primary",)
                if proto == "lambda_retuned":
                    fold = ("decomp_primary", "decomp_lambda")
                    c_ = [(evaluate(s, c, g, x, "fixed", fold)["val_wga"], x) for x in LAMBDAS]
                    top = max(v for v, _ in c_); l = min(x for v, x in c_ if v >= top - TOL)
                r = evaluate(s, c, g, l, rule, fold)
                rows.append(dict(protocol=proto, protocol_status=status, seed=s, condition=c, gamma=g, lam=l,
                                 n_runs_averaged=10 if c == "wgs" else 1, **r))
    for proto, rule in (("fixed_500", "fixed"), ("early_primary_hp", "early")):
        for s in SEEDS:
            g, l = PROTOCOL_PRIMARY[s]
            rows.append(dict(protocol=proto, protocol_status="exploratory (post-hoc condition)", seed=s, condition="wc",
                             gamma=g, lam=l, n_runs_averaged=1, **evaluate(s, "wc", g, l, rule, ("decomp_class",))))
    return rows


def vec(rows, proto, cond, metric="test_wga"):
    v = {r["seed"]: r[metric] for r in rows if r["protocol"] == proto and r["condition"] == cond}
    assert sorted(v) == list(SEEDS), (proto, cond)
    return np.array([v[s] for s in SEEDS])


def contrast(rows, proto, terms, metric="test_wga"):
    return sum(w * vec(rows, proto, c, metric) for c, w in terms.items())


def seeds_cols(d, ids=SEEDS): return {f"diff_seed{s}": x for s, x in zip(ids, d)}


def save(out, name, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / name, "w", newline="") as f:
        w = csv.DictWriter(f, cols, restval="", lineterminator="\n"); w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print(f"{name}: {len(rows)} rows")


def cross_check_existing(rows):
    """Compare against the project's own summary CSVs (reference only; never an input)."""
    worst = 0.0; n = 0
    def rd(p): return list(csv.DictReader(open(LOGS / p)))
    m = {"fixed_500": "fixed_500", "early_same_hp": "early_primary_hp", "early_retuned_hp": "early_retuned_hp"}
    for r in rd("decomp_early/seed_level_results.csv") if (LOGS / "decomp_early/seed_level_results.csv").exists() else []:
        if r["protocol"] in m:
            worst = max(worst, abs(float(r["test_wga"]) - vec(rows, m[r["protocol"]], r["condition"])[int(r["seed"])])); n += 1
    for r in rd("decomp_primary/seed_level_results.csv"):
        worst = max(worst, abs(float(r["test_wga"]) - vec(rows, "fixed_500", r["condition"])[int(r["seed"])])); n += 1
    for r in rd("decomp_lambda/selected_lambda_results.csv"):
        worst = max(worst, abs(float(r["test_wga"]) - vec(rows, "lambda_retuned", r["condition"])[int(r["seed"])])); n += 1
    for r in rd("decomp_class/seed_level_results.csv"):
        worst = max(worst, abs(float(r["test_wga"]) - vec(rows, "fixed_500", r["condition"])[int(r["seed"])])); n += 1
    cm = {"fixed_500": "fixed_500", "early_same_hp": "early_primary_hp", "early_retuned_hp": "early_retuned_hp",
          "fixed_lambda": "fixed_500", "retuned_lambda": "lambda_retuned"}
    terms = {a: t for a, _, t in PRESPEC}; terms["Interaction"] = terms["AFR - WG - WH + CB"]
    for p in ("decomp_early/paired_contrasts.csv", "decomp_lambda/paired_contrasts.csv"):
        for r in rd(p):
            q = paired(contrast(rows, cm[r["protocol"]], terms[r["contrast"]]))
            for k in ("mean_difference_pp", "ci_lower", "ci_upper"):
                worst = max(worst, abs(float(r[k]) - q[k])); n += 1
    assert worst < 1e-6, worst
    CHECKS["existing_project_csv_values_compared"] = n
    CHECKS["existing_project_csv_max_abs_difference_pp"] = worst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE.parents[1] / "results"))
    out = Path(ap.parse_args().out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if LOGS.resolve() in out.parents or out == LOGS.resolve(): raise SystemExit("Refusing to write under logs/")
    for a, df, ref in ((.05, 4, 2.7764451052), (.05, 3, 3.1824463053), (.05, 1, 12.7062047362), (.01, 4, 4.6040948713)):
        assert abs(t_crit(a, df) - ref) < 1e-8
    verify_protocol_hps()
    rows = seed_rows()
    save(out, "seed_level_results.csv", rows)

    summ = []
    for proto, cond in dict.fromkeys((r["protocol"], r["condition"]) for r in rows):
        st = next(r["protocol_status"] for r in rows if (r["protocol"], r["condition"]) == (proto, cond))
        d = dict(protocol=proto, protocol_status=st, condition=cond, n_seeds=5)
        for k in METRICS:
            v = vec(rows, proto, cond, k); d[f"{k}_mean"] = v.mean(); d[f"{k}_sd"] = v.std(ddof=1)
        summ.append(d)
    save(out, "condition_summary.csv", summ)

    save(out, "prespecified_paired_contrasts.csv", [
        dict(protocol=p, protocol_status=st, contrast=n, contrast_role=role,
             analysis_status="pre-specified" if st == "pre-specified" else "exploratory (contrast pre-specified, protocol not)",
             **paired(d := contrast(rows, p, t)), **seeds_cols(d))
        for p, st in PROTOCOLS.items() for n, role, t in PRESPEC])
    save(out, "exploratory_paired_contrasts.csv", [
        dict(protocol=p, analysis_status="exploratory (post hoc, uncorrected)", contrast=n,
             **paired(d := contrast(rows, p, t)), **seeds_cols(d))
        for p in PROTOCOLS for n, t in EXPLOR])
    save(out, "group_and_mean_accuracy_contrasts.csv", [
        dict(protocol=p, analysis_status="exploratory (post hoc, uncorrected)", contrast="AFR - WG", metric=k,
             **paired(d := contrast(rows, p, {"afr": 1, "wg": -1}, k)), **seeds_cols(d))
        for p in PROTOCOLS for k in METRICS if k != "test_wga"])
    wc = []
    for p in ("fixed_500", "early_primary_hp"):
        for n, t in (("WC - CB", {"wc": 1, "cb": -1}), ("WG - WC", {"wg": 1, "wc": -1}), ("AFR - WC", {"afr": 1, "wc": -1})):
            for k in METRICS:
                d = contrast(rows, p, t, k)
                wc.append(dict(stopping_rule=p, hyperparameters="primary (identical across rules)",
                               analysis_status="exploratory (post hoc, uncorrected)", contrast=n, metric=k, **paired(d), **seeds_cols(d)))
    save(out, "wc_stopping_rule_sensitivity.csv", wc)

    loo = []
    for p in PROTOCOLS:
        d = contrast(rows, p, {"afr": 1, "wg": -1})
        for s in (None, *SEEDS):
            keep = [x for x in SEEDS if x != s]
            loo.append(dict(protocol=p, analysis_status="exploratory (sensitivity)", contrast="AFR - WG",
                            excluded_seed="none" if s is None else s, df=len(keep) - 1, **paired(d[keep])))
    save(out, "leave_one_seed_out_sensitivity.csv", loo)

    mult = []
    for p, st in PROTOCOLS.items():
        for n, role, t in PRESPEC[:3]:
            d = contrast(rows, p, t); a, b = paired(d), paired(d, .05 / 3)
            mult.append(dict(protocol=p, protocol_status=st, analysis_status="exploratory (protocol specified no correction)",
                contrast=n, family_size=3, mean_difference_pp=a["mean_difference_pp"], sd=a["sd"],
                unadjusted_ci_lower=a["ci_lower"], unadjusted_ci_upper=a["ci_upper"], unadjusted_excludes_zero=a["excludes_zero"],
                t_critical_bonferroni=t_crit(.05 / 3, 4), bonferroni_ci_lower=b["ci_lower"], bonferroni_ci_upper=b["ci_upper"],
                bonferroni_excludes_zero=b["excludes_zero"]))
    save(out, "multiplicity_sensitivity.csv", mult)

    gr, sel = [], {}
    for s in SEEDS:
        g0, l = PROTOCOL_PRIMARY[s]
        fold = ("decomp_primary", "decomp_gamma")
        cand = {g: evaluate(s, "wg", g, l, "fixed", fold) for g in sorted({*GAMMA_SENS, g0, 0.0} )}
        for incl0 in (False, True):      # audit used the positive gammas; gamma=0 (= CB) as a check
            c = {g: r for g, r in cand.items() if g > 0 or incl0}
            top = max(r["val_wga"] for r in c.values()); sel[s, incl0] = min(g for g, r in c.items() if r["val_wga"] >= top - TOL)
        assert sel[s, True] == sel[s, False]
        a = vec(rows, "fixed_500", "afr")[s]; w = cand[sel[s, False]]
        gr.append(dict(row_type="seed", analysis_status="exploratory (post hoc)", seed=s, lam_fixed=l,
                       wg_gamma_candidates=" ".join(map(str, sorted(g for g in cand if g > 0))), primary_gamma=g0,
                       wg_selected_gamma=sel[s, False], wg_selected_val_wga=w["val_wga"], wg_primary_test_wga=cand[g0]["test_wga"],
                       wg_retuned_test_wga=w["test_wga"], afr_test_wga=a, afr_minus_wg_retuned=a - w["test_wga"]))
    for name, d in (("AFR - WG(gamma retuned)", [r["afr_minus_wg_retuned"] for r in gr]),
                    ("WG(gamma retuned) - WG(primary gamma)", [r["wg_retuned_test_wga"] - r["wg_primary_test_wga"] for r in gr])):
        gr.append(dict(row_type="contrast", analysis_status="exploratory (post hoc)", contrast=name, **paired(d)))
    save(out, "gamma_retuning_sensitivity.csv", gr)
    CHECKS["gamma0_as_extra_candidate_changes_wg_selection"] = False

    cross_check_existing(rows)
    CHECKS["runs_loaded"] = len(_cache)
    CHECKS["wga_equals_min_group_accuracy_all_loaded_runs_epochs_1_500"] = True
    CHECKS["t_critical_values"] = {"df4_95": t_crit(.05, 4), "df3_95": t_crit(.05, 3), "df4_bonferroni3": t_crit(.05 / 3, 4)}
    sd = contrast(rows, "fixed_500", {"afr": 1, "wg": -1}).std(ddof=1)
    need = lambda mu: next(n for n in range(3, 1000) if abs(mu) + t_crit(.05, n - 1) * sd / math.sqrt(n) <= MARGIN)
    CHECKS["seeds_for_expected_ci_inside_margin_at_observed_sd"] = {"true_diff_0": need(0), "true_diff_1.2": need(1.2037)}
    (out / "recompute_checks.json").write_text(json.dumps(CHECKS, indent=2) + "\n")
    print(json.dumps(CHECKS, indent=2))


if __name__ == "__main__":
    main()
