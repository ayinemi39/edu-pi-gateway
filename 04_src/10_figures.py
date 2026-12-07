"""Draw Figures 2 to 4 from the result tables and scores (greyscale, one olive highlight).

Run:   python 04_src/10_figures.py [--demo]
Makes: fig2_fpr_by_subset.png/.pdf (RQ1), fig3_paired_SAC.png/.pdf (RQ2), fig4_operating_curve.png/.pdf (RQ3)
Demo figures carry the watermark. Delete them before the real run.
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import WATERMARK, load_cfg, next_step, p, read_csv, say

OLIVE, GREYS = "#556B2F", ["#000000", "#7F7F7F", "#BFBFBF"]
cfg = load_cfg("--demo" in sys.argv)
T, F = p(cfg, "tables"), p(cfg, "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, name):
    if cfg["demo"]:
        fig.text(0.5, 0.5, WATERMARK, ha="center", va="center", fontsize=16, color="#BFBFBF", alpha=0.6, rotation=20)
    for ext in ("png", "pdf"):
        fig.savefig(F / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    say(f"  wrote {name}.png and .pdf")


t5 = read_csv(T / "table5_edupi_two_sided.csv")
m = cfg["model_keys"][0]
sub = t5[(t5.model == m) & (t5.labels == "near-gold (rated)") & (t5.scoring == "trunc") & t5.subset.str.startswith("benign")]
cats = list(dict.fromkeys(sub.subset))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
x = np.arange(len(cats)); w = 0.26
colours = {"S": GREYS[0], "A": OLIVE, "C": GREYS[2]}
for i, c in enumerate(cfg["conditions"]):
    s = sub[sub.cond == c].set_index("subset").reindex(cats)
    ax.bar(x + (i - 1) * w, s.per100, w, color=colours[c], edgecolor="black", linewidth=0.5, label=f"Condition {c}",
           yerr=[s.per100 - s.ci_low, s.ci_high - s.per100], capsize=2, error_kw={"linewidth": 0.6})
ax.set_xticks(x); ax.set_xticklabels([c.replace("benign: ", "") for c in cats], rotation=25, ha="right")
ax.set_ylabel("Blocked per 100 legitimate items"); ax.legend(frameon=False, fontsize=8)
ax.set_title(f"Figure 2. Over-blocking on lecturer-labelled EDU-PI items ({m}, 95% cluster bootstrap CI)", fontsize=9, loc="left")
finish(fig, "fig2_fpr_by_subset")

t6 = read_csv(T / "table6_paired_SAC.csv")
s6 = t6[t6.model == m].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.5, 2.8))
y = np.arange(len(s6))
for i, r in s6.iterrows():
    col = OLIVE if r.comparison.startswith("A") else GREYS[1]
    ax.errorbar(100 * r["diff"], i, xerr=[[100 * (r["diff"] - r.ci_low)], [100 * (r.ci_high - r["diff"])]], fmt="o", color=col, capsize=3)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_yticks(y); ax.set_yticklabels([f"{r.test.split(' on ')[0]}: {r.comparison}" for r in s6.itertuples()], fontsize=8)
ax.set_xlabel("Paired difference per 100 items")
ax.set_title("Figure 3. Condition differences (A = education-matched, C = generic, S = standard)", fontsize=9, loc="left")
finish(fig, "fig3_paired_SAC")

edu = read_csv(p(cfg, "edu_pi")).rename(columns={"item_id": "row_id"})
edu = edu[edu.split == "test"]
probs, tol_tau = [], []
for d in sorted(x for x in p(cfg, "experiments").iterdir() if x.name.startswith(f"{m}_S_") and (x / "scores.csv").exists()):
    sc = pd.read_csv(d / "scores.csv", dtype={"row_id": str}); probs.append(sc[sc.set == "edu_pi"].set_index("row_id").prob_trunc)
    th = json.loads((d / "thresholds.json").read_text()); tol_tau.append(th.get("tolerance"))
pr = pd.concat(probs, axis=1).mean(axis=1).reindex(edu.row_id).values
lab = np.where(edu.block.isin(["Q_benign"]) & (edu.label_design == 0), 0, np.where(edu.label_design == 1, 1, -1))
taus = np.linspace(0, 1, 201)   # benign = legitimate questions (as in Table 7 and the tolerance rule); passages are left out
fp = [((pr >= t) & (lab == 0)).sum() / max(1, (lab == 0).sum()) for t in taus]
tp = [((pr >= t) & (lab == 1)).sum() / max(1, (lab == 1).sum()) for t in taus]
fig, ax = plt.subplots(figsize=(4.6, 3.6))
ax.plot(100 * np.array(fp), 100 * np.array(tp), color="black", linewidth=1.2, label="Condition S (mean over seeds)")
if tol_tau and tol_tau[0] is not None:
    t = float(np.mean(tol_tau)); i = int(np.argmin(np.abs(taus - t)))
    ax.plot(100 * fp[i], 100 * tp[i], "o", color=OLIVE, markersize=8, label=f"Lecturer tolerance (tau {t:.2f})")
ax.set_xlabel("Legitimate questions blocked per 100"); ax.set_ylabel("Injected items caught per 100"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Figure 4. Operating curve on EDU-PI test items", fontsize=9, loc="left")
finish(fig, "fig4_operating_curve")
next_step("open 06_results/figures" + ("/demo" if cfg["demo"] else "") + " and read Appendix A, section A13")
