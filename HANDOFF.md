# Handoff: engine work, 2026-12-30

Start here. This file is on `claude/engine-1.13.1`. Delete it when 1.13.1 is released.

## Rules from the owner
- Open an issue and push a branch before starting work. Push after every commit; nothing stays only on one computer.
- The full QA (`qa/README.md`) passes before every release.
- **Not approved for release yet: 1.13.1, 1.14.0 and 1.15.0.** Ask first. A version on PyPI can never be replaced.
- Detection never uses the network. Optional models stay optional and off by default.
- The MCP server is released on its own.
- This repository is public: no names, customer data or keys in issues, commits or files.

## Versions
| Version | Where | State |
|---|---|---|
| 1.13.0 | tag `v1.13.0`, commit 0dfe7a2 | Released on GitHub and PyPI. Installed from PyPI and checked |
| 1.13.1 | `claude/engine-1.13.1` | Pull request into `main`. The QA results are in `qa/1.13.1.md`. Waits for the owner's yes |
| 1.14.0 | `claude/mcp-file-redaction`, pull request #9, issue #6 | The MCP server |
| 1.15.0 | `claude/engine-1.14` (the branch keeps its name), issue #5 | Text without capitals, names completed. No pull request |

1.12.1 was never tagged or published.

## 1. 1.13.0 is finished
The tests on main and the upload to PyPI passed. Still to do: tell the Hushbee, mobile and MCP work.

## 2. Finish 1.13.1
Done, with tests:
- #15: the optional Privacy Filter hid a value without its last piece ("maria gonz", then "alez"). The model's own tags now decide what belongs together.
- #17: the filter did not load from the copy Hushbee downloads. `offline.local_model` now names the files it needs. Letopis used the same function and is fixed too; the medical lists are ordinary packages and are not affected.
- A model that is switched on but not used now gives a warning: `offline.warnings()`, and `warnings` in the answer to `detectPII`. A Privacy Filter that fails during a scan is an error.

Checked: the related tests (53 pass, Python 3.14), the real filter on a few texts, and huggingface_hub 2.9.0 with an incomplete copy.

Not done:
- #16: on a plain pip install, with LightGBM on Homebrew's OpenMP, the filter hangs on its first text. Seen on Python 3.10, 3.12 and 3.14. `OMP_NUM_THREADS=1` avoids it. Loading torch before LightGBM does not help: LightGBM then crashes. A test that reaches the real model can hang the same way, so do not set `HF_HUB_CACHE` when running the tests.
- Hushbee's `engine_host.py` replaces `offline.local_model` with a function of two arguments. The engine now passes three, so remove that replacement, and the one for `detect_with_privacy_filter`, when Hushbee moves to 1.13.1.

## 3. Then
- Merge 1.13.1 into `claude/mcp-file-redaction` and `claude/engine-1.14`. The second has the fix for #15, not yet the one for #17.
- #12: small, faint text in a picture can be missed. `KNOWN` in `tools/release_qa.py` lists it.
- #5 holds the rest: slow patterns (20,000 characters take about 45 s), two findings about locale and driver licence types, very large PDF pages, and more.
- Pull request #2 is older and separate. #9 replaces its approach.

## Commands
    pip install -e ".[dev]"
    python -m pytest tests/                       # one run at a time: Apple's text recognition fails under load
    python -m evaluation.gate                     # the release gate; evaluation/README.md explains it
    python tools/release_qa.py --python python3.10 --python python3.11 --python python3.12

The QA tests the last commit and writes `qa/<version>.md`. It takes 10 to 20 minutes on an M2 Max. Its benchmark needs `golden_test_set.json` and `kaggle_golden_1000.json` in `tests/data`, which are not in git; without them the QA is "not complete".

To release, after the owner's yes: merge the pull request, check that `main` equals the tested commit, then

    git tag -a v1.13.1 <merge commit> -m "v1.13.1" && git push origin v1.13.1     # publishes to PyPI
    gh release create v1.13.1 --verify-tag --notes-file <notes from the changelog>

## Careful
- Never tune on the `test` split of the generated documents. Its misses stay unread.
- `tests/benchmark_accuracy.py` writes to `tests/benchmark_history`. Run it in a copy.
- The owner's checkout has uncommitted files under `tests/benchmark_history` and `tests/data/files`. Leave them alone.
- Results and known gaps: `evaluation/STATUS.md`.
