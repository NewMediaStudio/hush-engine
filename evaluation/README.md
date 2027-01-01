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
| `ids`, `ids-clean` | Labelled numbers, codes and secrets, and documents with numbers that are not private. Tune on these. `ids-check` and `ids-clean-check` use other labels, shapes and settings: scores only. |
| `ids-2`, `ids-2-clean` | More plates, customer numbers and passwords, in running text. Same rule for `ids-2-check` and `ids-2-clean-check`. |
| `golden-synthetic`, `golden-kaggle` | The older golden files, for comparison with earlier numbers. |

`--no-nltagger` shows how the engine does without Apple's name tagger.

`tests/benchmark_accuracy.py` reports higher numbers because it pools values
across documents and accepts partial matches. Do not compare the two.

## Why did it miss? A summary instead of raw results

```bash
python -m evaluation.insights --split dev           # causes of misses and false alarms, about 40 lines
python -m evaluation.insights --docs practice.jsonl --goals goals.json
python -m evaluation.insights --saved before.json   # counts only: a saved run has no trace
python -m evaluation.insights --history             # trends and regressions in tests/benchmark_history
```

It follows every value through the engine and names the step that lost it: no detector proposed it, the span was too
short, a filter removed it (with the line in `pii_detector.py`), or its confidence was below the limit. Causes are
ranked by how many documents stop leaking when that one cause is fixed. Values appear only as shapes, such as
`Aaaa 99`. Documents from `test` and check halves count in the totals only.

`ids-4` holds nine kinds of numbers and codes in 28 ways a value can sit in a document (`ids-4-check` is the unseen half, `ids-4-clean` has nothing private). `--split scripts` holds names and addresses in other writing systems inside English documents, `languages` whole documents in Chinese, Japanese, Korean, Russian, Arabic and Hindi with names from Faker (each with `-check`, `-clean` and `-clean-check`). `--split surnames` holds names standing alone, `ids-3` customer numbers and passwords in nested data, commands and other languages, and `world`
the address forms of many countries. `--split places` and `places-2` hold addresses in parts, in data, over lines and from other countries; `places-clean` holds text that only
looks like them. As with every practice set, look only at the scores of the `-check` half. The templates of `test` are in
`held_back_templates.py`: do not open it while you work on detection.

Your own practice documents work here and in `python -m evaluation --docs`. One JSON object per line, with private
values marked, and whole templates in either half:

```json
{"text": "Call [[PHONE:555 0100]] today", "template": "call-1", "half": "tune"}
{"text": "Reach me on [[PHONE:555 0199]]", "template": "call-2", "half": "check"}
```

A goals file maps types or metrics to targets, such as `{"ADDRESS": 0.85, "false_alarms_per_document": 0.7}`.

`--history` compares runs only when the set, its size and the number of values per type are the same.

## Release gate and changed writing

```bash
python -m evaluation.gate                      # fails when leaks or false alarms pass the limits in gate.py
python -m evaluation --split dev --stress capitals   # also: lower-case, wrapped-lines, hard-spaces, curly-marks
python -m evaluation --split dev --without lightgbm  # what a component is worth
```

## Outside documents

Some rules were written after studying documents from Nemotron-PII, NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and from Gretel's synthetic documents with personal details, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The rules for other languages were written after studying documents from REDACT (Vats et al., REDACT, EMNLP 2026), used under the REDACT Dataset Terms.
None of their texts or values are in this repository. `python -m evaluation.study FILE` scores such a set, and `python -m evaluation.names_in_layouts` and
`python -m evaluation.values_in_layouts` test our own invented names, addresses, numbers and passwords.
`python -m evaluation.languages FILE` scores a set per language, and `python -m evaluation.western` tests six languages with invented names and addresses.
