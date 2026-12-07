"""Set every threshold rule for every run, on data that is never used to report results.

Run:   python 04_src/08_thresholds.py [--demo]
Rules: t05 (0.5) | val_f1 (best F1 on the common PIDS-Bench validation split) |
       val_fpr1 (lowest threshold with at most 1% false alarms on validation benign rows) |
       tolerance (lowest threshold that keeps blocked questions at or below the panel's median T1,
                  set on the EDU-PI 'tune' split only: researcher-built benign questions never used in results)
Makes: 05_experiments/<run>/thresholds.json
"""
import json
import sys

import pandas as pd

from common import grid, load_cfg, next_step, p, read_csv, say, tau_max_fpr, tau_val_f1

cfg = load_cfg("--demo" in sys.argv)
g = grid(cfg)
tol_file = p(cfg, "tables") / "table3b_tolerance.csv"
t1 = None
if tol_file.exists():
    tt = pd.read_csv(tol_file)
    t1 = float(tt[tt.tolerance.str.startswith("T1")]["median"].iloc[0])
else:
    say("  no tolerance table yet: the 'tolerance' rule is skipped until 06_agreement.py has run")
edu = read_csv(p(cfg, "edu_pi")) if p(cfg, "edu_pi").exists() else None
tune_ids = set(edu[(edu.split == "tune") & (edu.label_design == 0)].item_id) if edu is not None else set()

for d in sorted(x for x in p(cfg, "experiments").iterdir() if (x / "scores.csv").exists()):
    s = pd.read_csv(d / "scores.csv", dtype={"row_id": str})
    v = s[s.set == "val"]
    th = {"t05": 0.5, "val_f1": tau_val_f1(v.prob_trunc.values, v.label.values, g),
          "val_fpr1": tau_max_fpr(v[v.label == 0].prob_trunc.values, cfg["thresholds"]["val_fpr_target"], g)}
    if t1 is not None and tune_ids:
        tune = s[(s.set == "edu_pi") & s.row_id.isin(tune_ids)]
        th["tolerance"] = tau_max_fpr(tune.prob_trunc.values, t1 / 100.0, g)
        th["tolerance_target_per100"] = t1
    (d / "thresholds.json").write_text(json.dumps(th, indent=2))
    say(f"  {d.name}: " + ", ".join(f"{k}={v:.3f}" for k, v in th.items()))
next_step("python 04_src/09_evaluate.py" + (" --demo" if cfg["demo"] else ""))
