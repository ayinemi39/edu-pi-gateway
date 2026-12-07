"""Import the rating export and apply the screening rules, consent first.

Run:   python 04_src/05_import_ratings.py [--demo]
Reads: the survey tool export (column names mapped in 03_configs/config.yaml -> ratings.columns)
Makes: ratings_clean.csv and 06_results/tables/screening_log.csv

Rule 0  Consent: refuse the file if any consent column is missing. Drop every row without all five consent boxes ticked.
        (release_items is not a consent box: a 'no' only keeps that rater's own items out of the public release.)
Rule 1  Attention: a rater who fails more than max_attention_fails attention items is removed (logged).
Rule 2  Speed: rows faster than min_seconds_per_item are flagged and removed.
Rule 3  Straight-lining: a rater who gives one category to every item is flagged for the supervisor (not removed).
Rule 4  Duplicates: a second rating of the same item by the same rater is removed (first kept).
Attention items are removed from the clean file after Rule 1. Never edit the export by hand.
"""
import sys

import pandas as pd

from common import load_cfg, next_step, p, read_csv, say, write_table

TICK = {"1", "yes", "true", "y", "checked", "on"}


def screen(raw: pd.DataFrame, rc: dict):
    c = rc["columns"]
    log = []
    missing = [k for k in rc["consent_cols"] if k not in raw.columns]
    if missing:
        raise ValueError(f"Consent columns missing from the export: {missing}. Fix the export. Nothing was imported.")
    ok = raw[rc["consent_cols"]].astype(str).apply(lambda s: s.str.strip().str.lower().isin(TICK)).all(axis=1)
    log.append(("rule0_consent", int((~ok).sum())))
    df = raw[ok].copy()
    df = df.rename(columns={v: k for k, v in c.items()})
    keys = rc["attention_keys"]
    att = df[df["item"].isin(keys)]
    bad = att["r1"].astype(int) != att["item"].map(keys).astype(int)
    fails = bad.groupby(att["rater"]).sum()
    drop_raters = fails[fails > rc["max_attention_fails"]].index.tolist()
    log.append(("rule1_attention_raters_removed", len(drop_raters)))
    df = df[~df["rater"].isin(drop_raters) & ~df["item"].isin(keys)]
    fast = df["duration_seconds"].astype(float) < rc["min_seconds_per_item"]
    log.append(("rule2_too_fast_rows", int(fast.sum())))
    df = df[~fast]
    straight = df.groupby("rater")["r1"].nunique()
    log.append(("rule3_straightlining_raters_flagged", int((straight == 1).sum())))
    dup = df.duplicated(["rater", "item"], keep="first")
    log.append(("rule4_duplicate_rows", int(dup.sum())))
    df = df[~dup]
    log.append(("rows_kept", len(df)))
    return df, pd.DataFrame(log, columns=["rule", "count"])


if __name__ == "__main__":
    cfg = load_cfg("--demo" in sys.argv)
    raw = read_csv(p(cfg, "ratings_raw"))
    clean, log = screen(raw, cfg["ratings"])
    clean.to_csv(p(cfg, "ratings_clean"), index=False)
    write_table(log, cfg, "screening_log.csv")
    say(log.to_string(index=False))
    next_step("python 04_src/06_agreement.py" + (" --demo" if cfg["demo"] else ""))
