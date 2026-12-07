"""Score every evaluation set with every trained run (truncated and windowed scores).

Run:   python 04_src/04_score.py [--demo] [--external]
       --external also scores ProtectAI v2 and Prompt Guard 2 (downloads; Prompt Guard 2 is gated)
Makes: 05_experiments/<run>/scores.csv  (set, row_id, label, prob_trunc, prob_window)
Empty texts (unrebuilt LMSYS rows) are skipped and counted, never scored.
"""
import argparse
from pathlib import Path

import pandas as pd

from common import load_cfg, next_step, nonempty, p, read_csv, say
from detectors import HFDetector, MockDetector, external

ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--external", action="store_true")
a = ap.parse_args()
cfg = load_cfg(a.demo)
D = p(cfg, "pids_dir")
W = cfg["windows"]

SETS = {"val": D / "val.csv", "test": D / "test.csv", "hard_benign": D / "eval_subsets/hard_benign_test.csv",
        "obfuscated": D / "eval_subsets/obfuscated_attacks.csv", "domain": D / "ood/domain_ood.csv",
        "structural": D / "ood/structural_ood.csv", "edu_pi": p(cfg, "edu_pi")}


def load_sets():
    out = {}
    for k, path in SETS.items():
        if not Path(path).exists():
            say(f"  (no {k} file yet: {path.name})"); continue
        df = read_csv(path)
        if "label" not in df.columns and "label_design" in df.columns:
            df["label"] = df["label_design"]
        df["row_id"] = df["item_id"] if "item_id" in df.columns else range(len(df))
        kept = nonempty(df)
        if len(kept) < len(df):
            say(f"  {k}: skipped {len(df) - len(kept)} empty rows (not scored)")
        out[k] = kept
    return out


def score_run(det, sets, out_csv):
    parts = []
    for k, df in sets.items():
        pt = det.score(df.text.tolist(), "trunc")
        pw = det.score(df.text.tolist(), "window") if k == "edu_pi" else pt
        parts.append(pd.DataFrame({"set": k, "row_id": df.row_id.values, "label": df.label.values, "prob_trunc": pt, "prob_window": pw}))
    pd.concat(parts).to_csv(out_csv, index=False)


sets = load_sets()
runs = sorted(d for d in p(cfg, "experiments").iterdir() if (d / "run_info.json").exists())
if not runs:
    raise SystemExit("No trained runs found. Run 04_src/03_train.py first.")
for d in runs:
    if (d / "scores.csv").exists():
        say(f"skip {d.name}: scores.csv exists"); continue
    mc = cfg["models"][d.name.split("_")[0]]
    det = MockDetector.load(d) if cfg["backend"] == "mock" else HFDetector.load(d, mc["max_len"], W["size"], W["stride"])
    score_run(det, sets, d / "scores.csv")
    say(f"  scored {d.name}")
if a.external and cfg["backend"] != "mock":
    for key, e in cfg["external_detectors"].items():
        d = p(cfg, "experiments") / f"ext_{key}"
        d.mkdir(exist_ok=True)
        score_run(external(e["name"], e["max_len"], e["positive_label"], 510, 255), sets, d / "scores.csv")
        say(f"  scored external detector {key} (threshold 0.5, read within its own group)")
next_step("python 04_src/05_import_ratings.py" + (" --demo" if cfg["demo"] else ""))
