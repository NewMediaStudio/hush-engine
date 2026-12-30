# Evaluation

Answers one question: after redaction, what could a reader still see?

```
python -m evaluation --split dev --misses 40     # tune on this one
python -m evaluation --split test                # look at the scores only
python -m evaluation --split dev --save before.json
python -m evaluation --split dev --compare before.json
```

A value counts as hidden only if every letter and digit in it is covered.
The run uses a clean HOME, so your own Hush settings neither affect it nor change.

| Split | What it is |
|---|---|
| `dev`, `test` | Generated documents with exact positions. Different templates and value pools. Failures in `test` are never printed, so nobody tunes on them. |
| `kaggle` | 150 real essays with labelled names. Needs `tests/data/pii-detection-removal-from-educational-data/train.json` (Kaggle PII 2024, not in this repository). |
| `kaggle-clean` | 100 essays with nothing private, for false alarms. Same file. |
| `filters` | Medical and job title documents for the optional filters. |
| `golden-synthetic`, `golden-kaggle` | The older golden files, for comparison with earlier numbers. |

`--no-nltagger` shows how the engine does without Apple's name tagger.

`tests/benchmark_accuracy.py` reports higher numbers because it pools values
across documents and accepts partial matches. Do not compare the two.

## Release gate and changed writing

```bash
python -m evaluation.gate                      # fails when leaks or false alarms pass the limits in gate.py
python -m evaluation --split dev --stress capitals   # also: lower-case, wrapped-lines, hard-spaces, curly-marks
python -m evaluation --split dev --without lightgbm  # what a component is worth
```
