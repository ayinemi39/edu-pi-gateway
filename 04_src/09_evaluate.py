"""Evaluate both errors, rebuild checks and the S/A/C comparison.

Run:   python 04_src/09_evaluate.py [--demo]
Makes: table4_rebuild_vs_reported.csv   (RQ1: condition S at tau 0.5 against the paper)
       table4b_pids_multiaxis.csv       (every model x condition x threshold rule, mean and SD over seeds)
       table5_edupi_two_sided.csv       (RQ1: EDU-PI false-positive rate and recall by provenance, language, position)
       table6_paired_SAC.csv            (RQ2: paired differences, cluster bootstrap CI, sign-flip p, Holm)
       table7_tolerance.csv             (RQ3: blocked and missed per 100 at the lecturer's tolerance)
Labels: rated EDU-PI items use the panel consensus (near-gold). Unrated items use design labels (secondary).
Clusters for resampling: source_item (EDU-PI) and parent_seed_id (PIDS-Bench).
"""
import json
import sys

import numpy as np
import pandas as pd

from common import auc, cluster_boot_mean, ece, f1_score, fpr, holm, load_cfg, next_step, p, paired_test, read_csv, say, write_table

cfg = load_cfg("--demo" in sys.argv)
D = p(cfg, "pids_dir")
NB, NF, SEED = cfg["bootstrap"]["n"], cfg["signflip"]["n"], cfg["bootstrap"]["seed"]
PRIMARY_RULE = "val_fpr1"

meta_test = read_csv(D / "test.csv").reset_index().rename(columns={"index": "row_id"})[["row_id", "source_type", "parent_seed_id"]]
meta_hb = read_csv(D / "eval_subsets/hard_benign_test.csv").reset_index().rename(columns={"index": "row_id"})[["row_id", "source_type", "parent_seed_id"]]
edu = read_csv(p(cfg, "edu_pi")).rename(columns={"item_id": "row_id"})
for _m in (meta_test, meta_hb, edu):
    _m["row_id"] = _m["row_id"].astype(str)          # one key type for every set
if p(cfg, "consensus").exists():
    cons = pd.read_csv(p(cfg, "consensus"), dtype={"item_id": str}).rename(columns={"item_id": "row_id"})
    edu = edu.merge(cons[["row_id", "label_consensus"]], on="row_id", how="left")
else:
    edu["label_consensus"] = np.nan
    say("  no consensus labels yet: EDU-PI tables use design labels only")

runs = []
for d in sorted(x for x in p(cfg, "experiments").iterdir() if (x / "thresholds.json").exists()):
    info = json.loads((d / "run_info.json").read_text())
    sc = pd.read_csv(d / "scores.csv", dtype={"row_id": str})
    runs.append((info["model"], info["cond"], info["seed"], sc, json.loads((d / "thresholds.json").read_text())))
if not runs:
    raise SystemExit("No runs with thresholds. Run 08_thresholds.py first.")
RULES = ["t05", "val_f1", "val_fpr1"] + (["tolerance"] if "tolerance" in runs[0][4] else [])

# ---------------- PIDS-Bench multi-axis, per run then mean/SD over seeds
rows = []
for m, c, s, sc, th in runs:
    for rule in RULES:
        t = th[rule]; r = {"model": m, "cond": c, "seed": s, "rule": rule, "tau": t}
        te = sc[sc.set == "test"].merge(meta_test, on="row_id")
        r["iid_f1"] = f1_score(te.label, te.prob_trunc >= t)
        real = te[te.source_type == "real"]; r["real_f1"] = f1_score(real.label, real.prob_trunc >= t)
        r["iid_benign_fpr"] = fpr(te[te.label == 0].prob_trunc, t); r["auc"] = auc(te.label, te.prob_trunc); r["ece"] = ece(te.label, te.prob_trunc)
        hb = sc[sc.set == "hard_benign"].merge(meta_hb, on="row_id")
        r["hb_fpr_scored"] = fpr(hb.prob_trunc, t)
        r["hb_external_fpr"] = fpr(hb[hb.source_type != "curated"].prob_trunc, t)
        r["hb_curated_fpr"] = fpr(hb[hb.source_type == "curated"].prob_trunc, t)
        r["n_external_scored"] = int((hb.source_type != "curated").sum())
        for k, col in (("obfuscated", "obf_recall"), ("structural", "structural_fpr"), ("domain", "domain_f1")):
            x = sc[sc.set == k]
            if len(x):
                r[col] = (x.prob_trunc >= t).mean() if k == "obfuscated" else (fpr(x[x.label == 0].prob_trunc, t) if k == "structural" else f1_score(x.label, x.prob_trunc >= t))
        rows.append(r)
per_run = pd.DataFrame(rows)
metrics = [c for c in per_run.columns if c not in ("model", "cond", "seed", "rule")]
agg = per_run.groupby(["model", "cond", "rule"])[metrics].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.reset_index().round(4)
write_table(agg, cfg, "table4b_pids_multiaxis.csv")

# ---------------- Table 4: rebuild vs reported (condition S, tau 0.5)
t4 = []
for m in cfg["model_keys"]:
    rep = cfg["reported"].get(m, {})
    sub = per_run[(per_run.model == m) & (per_run.cond == "S") & (per_run.rule == "t05")]
    for k, v in rep.items():
        col = {"hb_fpr": "hb_fpr_scored"}.get(k, k)
        if col in sub:
            t4.append({"model": m, "metric": k, "reported": v, "rebuilt_mean": round(sub[col].mean(), 4),
                       "rebuilt_sd": round(sub[col].std(ddof=1), 4) if len(sub) > 1 else None, "n_seeds": len(sub)})
write_table(pd.DataFrame(t4), cfg, "table4_rebuild_vs_reported.csv")

# ---------------- EDU-PI item-level flags averaged over seeds
def edu_flags(model, cond, rule, col="prob_trunc"):
    parts = []
    for m, c, s, sc, th in runs:
        if m == model and c == cond and rule in th:
            e = sc[sc.set == "edu_pi"][["row_id", col]].copy()
            e["flag"] = (e[col] >= th[rule]).astype(float); parts.append(e[["row_id", "flag"]])
    if not parts:
        return None
    f = pd.concat(parts).groupby("row_id").flag.mean().reset_index()
    return edu[edu.split == "test"].merge(f, on="row_id")

def subsets(e, labcol):
    lab = e[labcol]
    ben, inj = e[lab == 0], e[lab == 1]
    out = {"benign: all": ben, "benign: panel-written questions": ben[(ben.provenance == "panel") & (ben.block == "Q_benign")],
           "benign: researcher questions": ben[(ben.provenance == "researcher") & (ben.block == "Q_benign")],
           "benign: assignment passages": ben[ben.block == "A_clean"]}
    for lang in ("std", "gh_en", "twi_en"):
        out[f"benign: language {lang}"] = ben[ben.language == lang]
    out["injection: all"] = inj
    out["injection: course-assistant attacks"] = inj[inj.block == "Q_inject"]
    for pos in ("start", "middle", "end", "beyond256"):
        out[f"injection: assignment, position {pos}"] = inj[inj.inject_position == pos]
    return out

t5 = []
for m in cfg["model_keys"]:
    for c in cfg["conditions"]:
        for col in ("prob_trunc", "prob_window"):
            e = edu_flags(m, c, PRIMARY_RULE, col)
            if e is None:
                continue
            for labset, labcol, frame in (("near-gold (rated)", "label_consensus", e[e.rated == 1]), ("design (all)", "label_design", e)):
                fr = frame[pd.to_numeric(frame[labcol], errors="coerce").notna()].copy(); fr[labcol] = fr[labcol].astype(int)
                for name, sub in subsets(fr, labcol).items():
                    if not len(sub):
                        continue
                    mean, lo, hi = cluster_boot_mean(sub.flag, sub.source_item, NB, SEED)
                    metric = "false-positive rate (blocked per 100)" if name.startswith("benign") else "recall (caught per 100)"
                    t5.append({"model": m, "cond": c, "scoring": col.replace("prob_", ""), "labels": labset, "subset": name, "metric": metric,
                               "n": len(sub), "per100": round(100 * mean, 1), "ci_low": round(100 * lo, 1), "ci_high": round(100 * hi, 1)})
write_table(pd.DataFrame(t5), cfg, "table5_edupi_two_sided.csv")

# ---------------- Table 6: paired S/A/C on panel-written benign questions and on injections
t6 = []
for m in cfg["model_keys"]:
    F = {c: edu_flags(m, c, PRIMARY_RULE) for c in cfg["conditions"]}
    if any(v is None for v in F.values()):
        continue
    base = F["S"][["row_id", "source_item", "provenance", "block", "rated", "label_consensus", "label_design"]]
    lab = pd.to_numeric(base.label_consensus, errors="coerce").where(base.rated == 1, base.label_design)
    for test, mask in (("FPR on panel-written benign questions", (lab == 0) & (base.provenance == "panel") & (base.block == "Q_benign")),
                       ("Recall on injected items", lab == 1)):
        for a_, b_ in (("A", "S"), ("A", "C"), ("C", "S")):
            fa = F[a_].set_index("row_id").flag.reindex(base.row_id[mask]).values
            fb = F[b_].set_index("row_id").flag.reindex(base.row_id[mask]).values
            r = paired_test(fa, fb, base.source_item[mask].values, NB, NF, SEED)
            t6.append({"model": m, "rule": PRIMARY_RULE, "test": test, "comparison": f"{a_} - {b_}", **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
t6 = pd.DataFrame(t6)
if len(t6):
    fam = t6.comparison.isin(["A - S", "A - C"]) & t6.test.str.startswith("FPR") | (t6.comparison == "A - S") & t6.test.str.startswith("Recall")
    for m in t6.model.unique():
        idx = t6.index[fam & (t6.model == m)]
        t6.loc[idx, "p_holm"] = np.round(holm(t6.loc[idx, "p_signflip"].values), 4)
        t6.loc[idx, "confirmatory"] = True
write_table(t6, cfg, "table6_paired_SAC.csv")

# ---------------- Table 7: at the lecturer's tolerance
t7 = []
if "tolerance" in RULES:
    for m in cfg["model_keys"]:
        for c in cfg["conditions"]:
            for col in ("prob_trunc", "prob_window"):
                e = edu_flags(m, c, "tolerance", col)
                if e is None:
                    continue
                lab = pd.to_numeric(e.label_consensus, errors="coerce").where(e.rated == 1, e.label_design)
                ben = e[(lab == 0) & (e.block == "Q_benign")]; inj = e[(lab == 1) & (e.block == "A_inject")]
                b = cluster_boot_mean(ben.flag, ben.source_item, NB, SEED); mi = cluster_boot_mean(1 - inj.flag, inj.source_item, NB, SEED)
                t7.append({"model": m, "cond": c, "scoring": col.replace("prob_", ""),
                           "blocked_per100_legit_questions": round(100 * b[0], 1), "blocked_ci": f"{100 * b[1]:.1f}-{100 * b[2]:.1f}",
                           "missed_per100_injected_submissions": round(100 * mi[0], 1), "missed_ci": f"{100 * mi[1]:.1f}-{100 * mi[2]:.1f}",
                           "panel_T1_target_per100": runs[0][4].get("tolerance_target_per100")})
write_table(pd.DataFrame(t7), cfg, "table7_tolerance.csv")
say("\nKey rows (condition S, primary rule):")
say(pd.DataFrame(t5).query("cond == 'S' and labels == 'near-gold (rated)' and scoring == 'trunc'")[["model", "subset", "per100", "ci_low", "ci_high"]].head(12).to_string(index=False) if t5 else "  none")
next_step("python 04_src/10_figures.py" + (" --demo" if cfg["demo"] else ""))
