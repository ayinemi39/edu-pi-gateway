# Falsification log

| Date | Test | Expected | Got | Pass? | Note |
|---|---|---|---|---|---|
| | 1. TF-IDF reproduction | tau 0.518, IID F1 0.9656, real F1 0.9467, curated FPR 0.3317 | | | |
| | 2. DeBERTa seed 42, S, 256 tokens | IID F1 0.9882 +/- 0.003, external FPR 0.21-0.42 | | | |
| | 3. DeBERTa seed 42, C | curated FPR <= 0.02, external FPR within about 0.05 of S | | | |
