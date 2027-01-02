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
| `filters` | Medical and job title documents for the optional filters. |
| `ids`, `ids-clean` | Labelled numbers, codes and secrets, and documents with numbers that are not private. Tune on these. `ids-check` and `ids-clean-check` use other labels, shapes and settings: scores only. |
| `ids-2`, `ids-2-clean` | More plates, customer numbers and passwords, in running text. Same rule for `ids-2-check` and `ids-2-clean-check`. |
| `golden-synthetic` | The older golden file, for comparison with earlier numbers. |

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

## How the engine gets better
The aim is the most accurate light engine that works offline. Every change goes round the same loop:

1. Count what is missed and what is hidden without need, by cause. Take the largest cause that is real: many labels in the test sets are wrong.
2. Write the test first, with ordinary text that must stay readable.
3. Change one thing.
4. Run the tests, the practice documents and the languages, before and after. Keep the change only if something gets better and nothing gets worse.
5. Write the result in `STATUS.md`, also when it failed.

| Measure | 1.16.0 | Goal |
|---|---|---|
| Outside documents (1,633) still showing something | 1.7% | under 1.5% |
| Harder outside documents (534) | 10.6% | under 7% |
| Other languages, each | 9% to 34% | under 10% |
| False alarms per document | 0.70 | 0.5, without showing more |
| Model files | 11 MB | under 20 MB |
| Typical time per document | 0.03 s | under 0.05 s |
| Connections to the network | none | none |

The outside documents are only counted, never read, and no limit is chosen on them. They have been used several times, so a claim against another system needs documents that nobody has used.

## Release gate and changed writing

```bash
python -m evaluation.gate                      # fails when leaks or false alarms pass the limits in gate.py
python -m evaluation --split dev --stress capitals   # also: lower-case, wrapped-lines, hard-spaces, curly-marks
python -m evaluation --split dev --without nltagger  # what a component is worth
```

## Outside documents

Some rules were written after studying documents from Nemotron-PII, NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and from Gretel's synthetic documents with personal details, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The rules for other languages were written after studying documents from REDACT (Vats et al., REDACT, EMNLP 2026), used under the REDACT Dataset Terms.
None of their texts or values are in this repository. `python -m evaluation.study FILE` scores such a set, and `python -m evaluation.names_in_layouts` and
`python -m evaluation.values_in_layouts` test our own invented names, addresses, numbers and passwords.
`python -m evaluation.languages FILE` scores a set per language, and `python -m evaluation.western` tests six languages with invented names and addresses.
`python -m evaluation.fields` tests invented records in Portuguese, Dutch, Russian, Arabic and Chinese; its two halves share no label, sentence or value. With `--left-out` the rules do not know any of its words for numbers either.

## The word model

`hush_engine/detectors/word_model.py` is a small model of our own. It reads a text word by word and adds what the rules leave readable.

**It can also remove a guess.** `mere_guesses` drops a find when all of this is true:

- Its only source is the name finder, or our own patterns for firms, places and headings in bold. Labelled values, exact formats, proven names, later mentions of them, and recognizers that a user adds are never dropped.
- The model is certain (a margin of 8) that every word of it is ordinary text. English knows each of them (`common_words.txt`, `work_words.txt`), and none is in our lists of first and last names.
- The text has 40 words or more, and the words around the find are English. The model knows no other language.

`python -m evaluation.names_that_are_words` checks this with people called Grace, Bill, Price or Long. A margin of 4 would remove more, but uncovered names there.

`enabled_integrations["word_model_cuts"] = False` switches only this off. `--without-cuts` does so in the evaluation.

`python -m evaluation.practice_word_names` has the same names in other wordings, and the same words as words: "Mark the box", "May 2026". `--later` runs the set that was written after the rules: totals only.

`python -m evaluation.harder` has lines and short documents of the loose kind: chats, call notes, forms copied without layout, tables without headers, logs, scans, e-mail threads, names in lower or upper case, nicknames, user names without an @, and ordinary text beside them. `--misses` shows the half that may be read, the other half gives counts only.

`python -m evaluation.names_abroad` has invented people and addresses (names from Faker) in Chinese, Japanese, Russian, Arabic, Portuguese and Dutch, in tables, lists, chats, code and sentences, and texts without a person. `--misses zh,ar` shows what stays readable in the sentences the rules were written with. "check" and "unseen" are for totals only. Once a rule is made from an unseen sentence, write new ones.

- **Training texts:** Nemotron-PII, NVIDIA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which is made-up text. Every document of our test and study sets, and near copies of them, were taken out first.
  In three of four documents the names, addresses, user names and codes are swapped for invented ones, a third of them names in no list, so that the model learns what stands around a value.
  `tools/word_model_texts.py` does that, and adds texts of its own full of invented people, and texts with nothing private: prose, contracts, tables, logs, code and Python's own manual texts.
- **No other model's answers** were used, and none of Gretel's documents.
- **Choices** (size, thresholds) were made on one in thirty documents held out from training, half of them with other values, and on clean texts.

**The second reader** (`hush_engine/detectors/second_reader.py`) reads the text again with one small net (`page_reader.py`, 7 MB) that sees up to 512 words together and what the rules hid among them.
It hides more words that were missed, and takes back firms and places when it is certain that every word of them is ordinary. It never takes back a person, a code, a user name, a number, a date, money, health,
a country, or a word near "religion", "ethnicity" and the like. Texts of fewer than 12 words are left alone, and below 40 words nothing is taken back.

- Before, two nets with a word model each read beside it. Without them the results are the same or better, and the files 18 MB smaller. `enabled_integrations["second_reader"] = False` switches it off.
- Trained on Nemotron-PII only. Not on student essays: the rules of that Kaggle competition allow no commercial use of its texts. None of Gretel's documents: with them in training the limits looked safer than they were for a kind of document it had not seen.
- Check `python -m evaluation.names_that_are_words` after any change. Nets that may take back people score well on documents, and uncovered 135 to 146 of 1,600 people called Glen, Price or Will Black. The documents do not show that.

```bash
python tools/train_word_model.py TRAIN.jsonl --held-out FOLDER      # write the held-out part
python tools/train_word_model.py TRAIN.jsonl --documents 90000 --mix 0.75 1.0 0.7     # about 20 minutes, 8 GB of disk space for a while
python tools/prepare_page_reader.py TRAIN.jsonl FOLDER                # what the page reader learns from, with what the rules find
python tools/train_page_reader.py FOLDER NET.npz --rounds 3           # needs PyTorch. `page_reader.pack` turns it into whole numbers
python tools/pack_models.py TRAIN.jsonl WHOLE PACKED                   # from the whole files that training wrote to the small ones that ship
python -m evaluation.word_model DOCS.jsonl --without-model --save rules.json          # with and without the model
python -m evaluation.word_model DOCS.jsonl --compare rules.json
python -m evaluation.needless DOCS.jsonl                            # which rules hide text that protects nobody
python tools/work_words.py TRAIN.jsonl                               # words of forms and contracts, from the same training texts
python tools/tune_word_model.py DOCS.jsonl rules.json               # right and wrong additions at each threshold
```
