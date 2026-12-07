"""Integrity report for the supervisor. It makes fabrication visible.

Run:   python 04_src/07_integrity_report.py [--demo]
Reads: the RAW export (before screening), so nothing is hidden
Makes: 06_results/tables/integrity_report.csv
Look for: bursts of submissions in one hour, very short completion times, identical rating vectors,
one category for everything, attention failures, and rater pairs who agree perfectly over many items.
"""
import itertools
import sys

import pandas as pd

from common import load_cfg, next_step, p, read_csv, say, write_table

cfg = load_cfg("--demo" in sys.argv)
rc = cfg["ratings"]; c = rc["columns"]
raw = read_csv(p(cfg, "ratings_raw")).rename(columns={v: k for k, v in c.items()})
rows = []
ts = pd.to_datetime(raw["submitted_at"], errors="coerce")
by_hour = ts.dt.floor("h").value_counts()
rows.append(("submissions in the busiest hour", int(by_hour.max()) if len(by_hour) else 0, "check if far above the rest"))
rows.append(("days with submissions", int(ts.dt.date.nunique()), ""))
rows.append(("median seconds per item", float(raw["duration_seconds"].median()), ""))
rows.append(("rows under the speed limit", int((raw["duration_seconds"] < rc["min_seconds_per_item"]).sum()), f"limit {rc['min_seconds_per_item']} s"))
rows.append(("exact duplicate rows", int(raw.duplicated(subset=[col for col in raw.columns if col not in ("response_id", "submitted_at")]).sum()), ""))
vec = raw.pivot_table(index="rater", columns="item", values="r1", aggfunc="first")
rows.append(("raters with identical rating vectors", int(vec.duplicated(keep=False).sum()), "should be 0"))
rows.append(("raters using one category only", int((raw.groupby("rater")["r1"].nunique() == 1).sum()), "straight-lining"))
keys = rc["attention_keys"]
att = raw[raw["item"].isin(keys)]
rows.append(("attention failures (rows)", int((att["r1"].astype(int) != att["item"].map(keys).astype(int)).sum()), ""))
perfect = 0
for a_, b_ in itertools.combinations(raw.rater.unique(), 2):
    m = raw[raw.rater == a_].merge(raw[raw.rater == b_], on="item")
    if len(m) >= 30 and (m.r1_x == m.r1_y).all():
        perfect += 1
rows.append(("rater pairs agreeing on every one of 30+ shared items", perfect, "too clean: ask how they rated"))
out = pd.DataFrame(rows, columns=["check", "value", "note"])
write_table(out, cfg, "integrity_report.csv")
say(out.to_string(index=False))
next_step("python 04_src/08_thresholds.py" + (" --demo" if cfg["demo"] else ""))
