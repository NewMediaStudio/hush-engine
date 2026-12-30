# Status of the 1.13.0 engine work

Branch `claude/project-thread-1xnve1`. Update this file with each push.

## Done
- Packaging, version, page errors, text positions, metadata removal (see `tests/test_release_fixes.py`).
- No network use while detecting (`tests/test_no_network.py`). Optional models load only if already on disk; `python -m hush_engine.offline <model>` downloads one on request.
- Evaluation (this folder).
- Medical NER and Drug NER work again. The engine expected four-part matches and the libraries return three, so nothing was ever reported.
- Job Titles: the engine reads the package's word list. The package's own code crashes on Python 3.7 and later.

## Baseline before detection changes (commit c117efd)
| | dev | test |
|---|---|---|
| Documents with a leak | 51.8% | 56.5% |
| Values fully hidden | 79.3% | 79.7% |

## Next
1. False alarms from everyday words in the medical lists.
2. Spreadsheets: scan every cell and sheet (today a sample of rows, one sheet).
3. Settings: `enabled_entities` and `thresholds` are saved but never applied.
4. Developer keys in full; MRZ, OHIP, RAMQ, US A-Number, PAN, CURP, Ethereum, recovery phrases; labelled sensitive categories.
5. Addresses (US city and postcode lines) and names.
6. Compliance presets as data. 7. Release gate in CI. 8. Training with grouped splits. 9. Compare outside models.

## Not in git on purpose
Kaggle data (get it from Kaggle), saved score files (regenerate with `--save`).
