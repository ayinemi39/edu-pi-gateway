# edu-pi-gateway

Rebuild of a published prompt-injection gateway (Shire & Kim, 2026, PIDS-Bench, IEEE Access, https://doi.org/10.1109/ACCESS.2026.3728186) and its test on lecturer-labelled education items from a Ghanaian university.

**Read Appendix A: Testbed Guide (file 02 of your pack) before you run anything.** Every command below is explained there.

## Quick start (demo, no keys, no cost)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
bash run_demo.sh
```

The demo uses synthetic data and an offline mock detector. Every demo table and figure says `SYNTHETIC DEMO DATA - not a result`. Delete demo outputs before the real run.

## Step table

| Step | Script | What it makes | Table or figure | RQ |
|---|---|---|---|---|
| 0 | `04_src/00_check_env.py` | Versions, GPU, keys set or not | - | - |
| 1 | `04_src/01_get_data.py` | PIDS-Bench release at tag `v1.0-pids-bench`, checksums verified | datasheet | - |
| 2 | `04_src/02_tfidf_repro.py` | TF-IDF reproduction (discriminating test 1) | Table 4a | RQ1 |
| 3 | `04_src/03_train.py --all` | S, A, C x seeds x models | run folders | RQ1, RQ2 |
| 4 | `04_src/04_score.py [--external]` | Scores on every set, truncated and windowed | scores.csv | RQ1-3 |
| 5 | `04_src/05_import_ratings.py` | Consent rule first, then screening | screening log | RQ1 |
| 6 | `04_src/06_agreement.py` | Agreement, consensus labels, tolerance | Table 3, 3b | RQ1, RQ3 |
| 7 | `04_src/07_integrity_report.py` | Integrity checks for the supervisor | integrity report | - |
| 8 | `04_src/08_thresholds.py` | 0.5, val-F1, 1% val-FPR, lecturer tolerance | thresholds.json | RQ3 |
| 9 | `04_src/09_evaluate.py` | Rebuild check, multi-axis, EDU-PI, paired S/A/C, tolerance | Tables 4, 4b, 5, 6, 7 | RQ1-3 |
| 10 | `04_src/10_figures.py` | Figures 2-4 | Figures 2, 3, 4 | RQ1-3 |

Owner of every step: single student. Real runs: add `--demo` only for the demo.

## Rules

- Never commit raw data, PIDS-Bench files, LMSYS text, rater sheets, consent forms, models or keys. `.gitignore` blocks them.
- Never send panel text or ratings to any AI service.
- Keys come only from environment variables or Colab secrets (`HF_TOKEN`).
- Every table and figure comes from code output. Log every real AI-assistant use in `07_docs/AI_USE_LOG.md`.
- Repository visibility: public while you build and analyse, private once results are final, public again when the editor asks or at acceptance (Zenodo release).

## Data licences

PIDS-Bench: research and non-commercial use (its `DATA_LICENSES.md`). LMSYS-Chat-1M: no redistribution, rebuilt locally under your own licence. Models: DeBERTa-v3-base (MIT), DistilBERT (Apache-2.0), ProtectAI v2 (Apache-2.0), Prompt Guard 2 (Llama 4 Community License, gated). EDU-PI: CC BY 4.0 if consent allows. Code: MIT.
