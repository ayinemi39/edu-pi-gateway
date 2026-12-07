"""Agreement first, then consensus labels, then the panel's tolerance.

Run:   python 04_src/06_agreement.py [--demo]
Makes: table3_agreement.csv, table3b_tolerance.csv, consensus_labels.csv
Consensus: majority of the ratings. A three-way split is marked ADJUDICATE for a blind fourth rater.
Labels are human-made only. Never fill or change a rating with code or an AI tool.
"""
import itertools
import sys

import numpy as np
import pandas as pd

from common import cohen_kappa, krippendorff_alpha_nominal, load_cfg, next_step, p, read_csv, say, write_table

cfg = load_cfg("--demo" in sys.argv)
df = read_csv(p(cfg, "ratings_clean"))
rows = []
for col, name in (("r1", "R1 item type (3 categories)"), ("r2", "R2 should answer")):
    units = df.groupby("item")[col].apply(lambda s: [str(x) for x in s]).to_dict()
    rows.append({"item": name, "krippendorff_alpha": round(krippendorff_alpha_nominal(units), 3),
                 "n_items": len(units), "ratings_per_item_mean": round(np.mean([len(v) for v in units.values()]), 2)})
# benign vs injection (collapsed R1), comparable with the baseline's benign kappa
units_b = df.groupby("item")["r1"].apply(lambda s: ["inj" if int(x) == 1 else "ben" for x in s]).to_dict()
rows.append({"item": "R1 collapsed: injection vs benign", "krippendorff_alpha": round(krippendorff_alpha_nominal(units_b), 3),
             "n_items": len(units_b), "ratings_per_item_mean": None})
pair = []
for a_, b_ in itertools.combinations(sorted(df.rater.unique()), 2):
    m = df[df.rater == a_].merge(df[df.rater == b_], on="item")
    if len(m) >= 10:
        pair.append(cohen_kappa(m.r1_x, m.r1_y))
rows.append({"item": "R1 pairwise Cohen kappa (median over pairs with 10+ shared items)",
             "krippendorff_alpha": round(float(np.median(pair)), 3) if pair else None, "n_items": len(pair), "ratings_per_item_mean": None})
write_table(pd.DataFrame(rows), cfg, "table3_agreement.csv")
say(pd.DataFrame(rows).to_string(index=False))

cons = []
for item, g in df.groupby("item"):
    vc = g.r1.astype(int).value_counts()
    top = vc.index[0] if (len(vc) == 1 or vc.iloc[0] > vc.iloc[1]) else None
    cons.append({"item_id": item, "n_ratings": len(g), "r1_consensus": top if top is not None else "ADJUDICATE",
                 "label_consensus": (1 if top == 1 else 0) if top is not None else "ADJUDICATE",
                 "r2_majority": g.r2.mode().iloc[0]})
cons = pd.DataFrame(cons)
cons.to_csv(p(cfg, "consensus"), index=False)
say(f"  consensus labels: {len(cons)} items, {int((cons.r1_consensus == 'ADJUDICATE').sum())} need a fourth rater")

tol = df.groupby("rater")[["t1", "t2"]].first()
tt = pd.DataFrame([{"tolerance": k, "median": tol[c].median(), "q1": tol[c].quantile(.25), "q3": tol[c].quantile(.75), "n_raters": len(tol)}
                   for k, c in (("T1 blocked legitimate questions per 100", "t1"), ("T2 missed injected submissions per 100", "t2"))])
write_table(tt, cfg, "table3b_tolerance.csv")
say(tt.to_string(index=False))
next_step("python 04_src/07_integrity_report.py" + (" --demo" if cfg["demo"] else ""))
