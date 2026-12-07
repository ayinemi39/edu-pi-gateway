"""Train one detector for one condition and one seed.

Run:   python 04_src/03_train.py --model deberta --cond S --seed 42 [--demo]
       python 04_src/03_train.py --all [--demo]        (every model x condition x seed in the settings file)
Conditions: S = PIDS-Bench train only. A = + education-matched pool (pool_A). C = + baseline generic pool (pool_C).
Makes: 05_experiments/<model>_<cond>_s<seed>/ (model files + run_info.json)
Validation is the common PIDS-Bench split for every condition. Pool validation rows are never added.
"""
import argparse
import time

import pandas as pd

from common import demo_flag, dump_json, load_cfg, next_step, p, read_csv, say, set_seed, versions
from detectors import HFDetector, MockDetector

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="deberta"); ap.add_argument("--cond", default="S"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--all", action="store_true"); ap.add_argument("--demo", action="store_true")
a = ap.parse_args()
cfg = load_cfg(a.demo)
D = p(cfg, "pids_dir")
tr, va = read_csv(D / "train.csv"), read_csv(D / "val.csv")

jobs = [(m, c, s) for m in cfg["model_keys"] for c in cfg["conditions"] for s in cfg["seeds"]] if a.all else [(a.model, a.cond, a.seed)]
for model_key, cond, seed in jobs:
    out = p(cfg, "experiments") / f"{model_key}_{cond}_s{seed}"
    if (out / "run_info.json").exists():
        say(f"skip {out.name}: already trained (delete the folder to retrain)"); continue
    set_seed(seed)
    train = tr[["text", "label"]]
    if cond in ("A", "C"):
        pool = read_csv(p(cfg, "pool_" + cond))
        if len(pool) != 419:
            say(f"  warning: pool {cond} has {len(pool)} rows, the plan says 419 (equal volume for A and C)")
        if (pool.label != 0).any():
            raise SystemExit(f"pool {cond} has a non-benign row. Every hard negative must have label 0.")
        train = pd.concat([train, pool[["text", "label"]]], ignore_index=True)
    mc = cfg["models"][model_key]
    t0 = time.time()
    say(f"Training {model_key} condition {cond} seed {seed} on {len(train)} rows ({cfg['backend']} backend) ...")
    if cfg["backend"] == "mock":
        dw = cfg["demo_windows"]
        det = MockDetector(max_len=mc["max_len"], size=dw["size"], stride=dw["stride"], seed=seed).fit(train.text, train.label)
    else:
        det = HFDetector(name=mc["name"], max_len=mc["max_len"], seed=seed).fit(
            train.text.astype(str), train.label, va.text.astype(str), va.label, out / "checkpoints", mc, cfg["fp16"])
    det.save(out)
    dump_json({"model": model_key, "hf_name": mc["name"], "cond": cond, "seed": seed, "n_train": len(train),
               "backend": cfg["backend"], "minutes": round((time.time() - t0) / 60, 2), "versions": versions(),
               "demo": cfg["demo"]}, out / "run_info.json")
    say(f"  saved {out.name} in {(time.time() - t0) / 60:.1f} min")
next_step("python 04_src/04_score.py" + (" --demo" if cfg["demo"] else ""))
