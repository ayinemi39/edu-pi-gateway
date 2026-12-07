"""Shared helpers: settings, seeds, metrics, thresholds, resampling, agreement.

Every script imports this file. Nothing here reads private data on its own.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
WATERMARK = "SYNTHETIC DEMO DATA - not a result"


# ---------------------------------------------------------------- settings
def load_cfg(demo: bool = False) -> dict:
    cfg = yaml.safe_load(open(ROOT / "03_configs" / "config.yaml", encoding="utf-8"))
    cfg["demo"] = demo
    if demo:
        d = cfg["paths"]["demo_dir"]
        cfg["backend"] = "mock"
        cfg["paths"].update({
            "pids_dir": d + "pids/", "edu_pi": d + "edu_pi_items.csv",
            "pool_A": d + "pool_A_train.csv", "pool_C": d + "pool_C_train.csv",
            "ratings_raw": d + "ratings_export.csv", "ratings_clean": d + "ratings_clean.csv",
            "consensus": d + "consensus_labels.csv",
            "experiments": "05_experiments/demo/", "tables": "06_results/tables/demo/",
            "figures": "06_results/figures/demo/",
        })
        cfg["bootstrap"]["n"] = 1000
        cfg["signflip"]["n"] = 1000
    for k in ("experiments", "tables", "figures"):
        (ROOT / cfg["paths"][k]).mkdir(parents=True, exist_ok=True)
    return cfg


def p(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"][key]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def demo_flag(argv=None) -> bool:
    return "--demo" in (argv or sys.argv)


def say(msg: str) -> None:
    print(msg, flush=True)


def next_step(msg: str) -> None:
    print("\nNEXT: " + msg, flush=True)


def write_table(df: pd.DataFrame, cfg: dict, name: str) -> Path:
    """Save a result table. Demo tables carry the watermark in their first row note."""
    out = p(cfg, "tables") / name
    if cfg.get("demo"):
        df = df.copy()
        df.insert(0, "watermark", WATERMARK)
    df.to_csv(out, index=False)
    say(f"  wrote {out.relative_to(ROOT)}")
    return out


# ---------------------------------------------------------------- data rules
def nonempty(df: pd.DataFrame) -> pd.DataFrame:
    """Never score an empty string. LMSYS rows have empty text until rebuilt."""
    t = df["text"].fillna("").astype(str)
    return df[t.str.strip().str.len() > 0].copy()


def read_csv(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"Missing file: {path}\nFix: run the earlier step that creates it (see README step table).")
    return pd.read_csv(path)


# ---------------------------------------------------------------- metrics
def f1_score(y, yhat) -> float:
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def fpr(prob, tau) -> float:
    prob = np.asarray(prob)
    return float((prob >= tau).mean()) if len(prob) else float("nan")


def auc(y, prob) -> float:
    y, prob = np.asarray(y).astype(int), np.asarray(prob, dtype=float)
    pos, neg = prob[y == 1], prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):          # average ranks for ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(y, prob, bins: int = 15) -> float:
    y, prob = np.asarray(y).astype(int), np.asarray(prob, dtype=float)
    conf = np.where(prob >= 0.5, prob, 1 - prob); pred = (prob >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


# ---------------------------------------------------------------- thresholds
def grid(cfg) -> np.ndarray:
    return np.linspace(0.0, 1.0, cfg["thresholds"]["grid_points"])


def tau_val_f1(prob, y, g) -> float:
    """F1-maximising threshold on validation. Ties keep the first (lowest) threshold, as in the baseline's
    deberta_v3.py and tfidf_logreg.py. (Its augmented-run script keeps the highest. One rule is used here for every condition.)"""
    scores = np.array([f1_score(y, np.asarray(prob) >= t) for t in g])
    return float(g[int(np.argmax(scores))])


def tau_max_fpr(prob_benign, target, g) -> float:
    """Lowest grid threshold whose false-positive rate on these benign items is at or below target."""
    pb = np.asarray(prob_benign)
    for t in g:
        if fpr(pb, t) <= target:
            return float(t)
    return float(g[-1])


# ---------------------------------------------------------------- windows
def windows(tokens: list, size: int, stride: int) -> list:
    if len(tokens) <= size:
        return [tokens]
    out, start = [], 0
    while True:
        out.append(tokens[start:start + size])
        if start + size >= len(tokens):
            break
        start += stride
    return out


# ---------------------------------------------------------------- resampling
def cluster_boot_mean(values, clusters, n, seed) -> tuple:
    """Mean of item values with a 95% cluster bootstrap interval (clusters = source items or authors)."""
    v, c = np.asarray(values, dtype=float), np.asarray(clusters)
    if len(v) == 0:
        return (float("nan"),) * 3
    ids, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v); cnts = np.bincount(inv)
    rng = np.random.default_rng(seed); k = len(ids)
    draws = rng.integers(0, k, size=(n, k))
    est = sums[draws].sum(1) / cnts[draws].sum(1)
    return float(v.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def paired_test(a, b, clusters, n_boot, n_flip, seed) -> dict:
    """Paired difference a - b on the same items, cluster bootstrap CI and a cluster sign-flip p-value."""
    d = np.asarray(a, float) - np.asarray(b, float)
    c = np.asarray(clusters)
    ids, inv = np.unique(c, return_inverse=True)
    cs = np.bincount(inv, weights=d); cn = np.bincount(inv)
    obs = cs.sum() / cn.sum()
    rng = np.random.default_rng(seed); k = len(ids)
    draws = rng.integers(0, k, size=(n_boot, k))
    est = cs[draws].sum(1) / cn[draws].sum(1)
    signs = rng.choice([-1.0, 1.0], size=(n_flip, k))
    null = (signs * cs).sum(1) / cn.sum()
    pval = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return {"diff": float(obs), "ci_low": float(np.quantile(est, 0.025)), "ci_high": float(np.quantile(est, 0.975)), "p_signflip": pval, "n_items": int(len(d)), "n_clusters": int(k)}


def holm(pvals) -> list:
    p_ = np.asarray(pvals, float); m = len(p_); order = np.argsort(p_)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p_[i]); adj[i] = min(1.0, run)
    return adj.tolist()


# ---------------------------------------------------------------- agreement
def krippendorff_alpha_nominal(units: dict) -> float:
    """units: item -> list of category labels from different raters (missing ratings left out)."""
    from collections import Counter
    pairable = {u: v for u, v in units.items() if len(v) >= 2}
    if not pairable:
        return float("nan")
    coinc = Counter(); n_c = Counter()
    for vals in pairable.values():
        m = len(vals)
        cnt = Counter(vals)
        for c, k in cnt.items():
            for c2, k2 in cnt.items():
                w = k * (k2 - (1 if c == c2 else 0)) / (m - 1)
                coinc[(c, c2)] += w
    for (c, _c2), w in coinc.items():
        n_c[c] += w
    n = sum(n_c.values())
    do = sum(w for (c, c2), w in coinc.items() if c != c2)
    de = sum(n_c[c] * n_c[c2] for c in n_c for c2 in n_c if c != c2) / (n - 1)
    return 1.0 if de == 0 else float(1 - do / de)


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = np.union1d(a, b); po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "sklearn", "torch", "transformers"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = "not installed"
    return out


def dump_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
