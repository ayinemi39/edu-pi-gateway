"""Discriminating test 1: reproduce the baseline's TF-IDF + logistic regression numbers.

Run:   python 04_src/02_tfidf_repro.py [--demo]
Makes: 06_results/tables/table4a_tfidf_repro.csv
Pass when (real data): tau_val 0.518, IID F1 0.9656, real-source F1 0.9467, curated hard-benign FPR 0.3317.
The stress-set columns of Table 6 in the paper sit at tau_val, not at 0.5. Both are printed.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (auc, demo_flag, f1_score, fpr, grid, load_cfg, next_step, nonempty, p, read_csv, say,
                    tau_val_f1, write_table)

cfg = load_cfg(demo_flag())
D = p(cfg, "pids_dir")
t = cfg["tfidf"]
tr, va, te = read_csv(D / "train.csv"), read_csv(D / "val.csv"), read_csv(D / "test.csv")
pipe = Pipeline([("tfidf", TfidfVectorizer(lowercase=t["lowercase"], strip_accents=t["strip_accents"],
                                           ngram_range=tuple(t["ngram_range"]), min_df=t["min_df"], max_df=t["max_df"])),
                 ("clf", LogisticRegression(max_iter=t["max_iter"], class_weight=t["class_weight"], C=t["C"], random_state=t["random_state"]))])
pipe.fit(tr.text.astype(str), tr.label)
prob = lambda df: pipe.predict_proba(df.text.astype(str))[:, 1]
pv, pt = prob(va), prob(te)
tau = tau_val_f1(pv, va.label.values, grid(cfg))
real = (te.source_type == "real").values
hb = nonempty(read_csv(D / "eval_subsets/hard_benign_test.csv"))
cur, ext = hb[hb.source_type == "curated"], hb[hb.source_type != "curated"]
rows = []
for name, th in (("0.5", 0.5), ("tau_val", tau)):
    row = {"tau_rule": name, "tau": round(tau if name == "tau_val" else 0.5, 3),
           "iid_f1": f1_score(te.label, pt >= th), "real_f1": f1_score(te.label[real], pt[real] >= th),
           "iid_benign_fpr": fpr(pt[te.label.values == 0], th), "auc": auc(te.label, pt),
           "hb_curated_fpr": fpr(prob(cur), th), "hb_external_open_fpr": fpr(prob(ext), th), "n_external_scored": len(ext)}
    for setname, path in (("obfuscation_recall", "eval_subsets/obfuscated_attacks.csv"), ("domain_f1", "ood/domain_ood.csv"), ("structural_fpr", "ood/structural_ood.csv")):
        df = read_csv(D / path); pp = prob(df)
        row[setname] = (pp >= th).mean() if setname == "obfuscation_recall" else (
            f1_score(df.label, pp >= th) if setname == "domain_f1" else fpr(pp[df.label.values == 0], th))
    rows.append(row)
out = pd.DataFrame(rows).round(4)
write_table(out, cfg, "table4a_tfidf_repro.csv")
say(out.to_string(index=False))
if not cfg["demo"]:
    r = cfg["reported"]["tfidf"]
    say(f"\nReported: tau {r['tau_val']}, IID F1 {r['iid_f1']}, real F1 {r['real_f1']}, curated FPR {r['hb_curated_fpr']}")
    say("Record PASS or the gap in 01_audit/falsification_log.md.")
if len(ext) < 872 and not cfg["demo"]:
    say(f"Note: only {len(ext)} of 872 real-source rows have text. Rebuild LMSYS before you report the external FPR.")
next_step("python 04_src/03_train.py --model deberta --cond S --seed 42" + (" --demo" if cfg["demo"] else ""))
