# Model card (fill after the real runs)

- Model: DeBERTa-v3-base fine-tuned as a prompt-injection gateway (conditions S, A, C; seeds 13, 42, 123)
- Intended use: research on gateway errors for AI course assistants and AI-assisted grading. Not a production filter.
- Training data: PIDS-Bench v3 train split (+ 419 hard negatives for A and C)
- Evaluation: PIDS-Bench test and stress sets, EDU-PI (lecturer-labelled)
- Thresholds: 0.5, val-F1, 1% validation FPR, lecturer tolerance (state which in every use)
- Known limits: English-centred training data, single-turn inputs, constructed education items (not live traffic)
- A flag sends a submission to a human marker. It never penalises a student on its own.
