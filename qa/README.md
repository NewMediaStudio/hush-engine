# QA for every release

A version on PyPI can never be replaced, so nothing is published until all of this is done.

## 1. Run the script
On a Mac, with the final commit pushed:

    python tools/release_qa.py --python python3.10 --python python3.11 --python python3.12

It works on a copy, builds the package, and tests what people will install. It writes `qa/<version>.md`; commit that file.
If a Python version was tested by GitHub instead, add `--elsewhere "3.12=<link to the run>"`. The script waits for that run, and it must have passed on the same commit.

| Check | It blocks the release when |
|---|---|
| Version | the changelog has no date, or the tag exists |
| Pushed | the commit is not on GitHub |
| Style, package | ruff or twine complains, or a data file is missing from the package |
| Clean install and tests, for each supported Python | anything fails, or a version was tested nowhere |
| Known leaks (`tests/known_leaks.json`, part of the tests) | any old leak is back |
| Temporary files (`tests/test_temp_files.py`, and after the sample scan) | a page preview is left after a quit, or a second engine deletes files of the first |
| Release gate | a set goes over its limit in `evaluation/gate.py` |
| Benchmark | recall or precision falls under the limits in the script |
| Sample files, network blocked | a saved copy still shows a value that was found and is not listed with a reason in `KNOWN` in the script, or anything needs the network |
| Beside torch (`tests/test_beside_torch.py`) | with the Privacy Filter's packages installed, a scan or torch does not answer in time |
| Speed | 10,000 characters of prose take over 15 seconds (1.12.1 and 1.13.0 take about 9) |

"Not run" also blocks. The benchmark files are not in git: get them from whoever ran the last release.

## 2. By hand
- [ ] GitHub's checks are green on the same commit.
- [ ] No open issue describes a leak that this version was meant to fix.
- [ ] Every leak found since the last release is in `tests/known_leaks.json`.
- [ ] The owner said to release.

## 3. Release
- [ ] Merge the pull request, and check that the merged files equal the tested commit.
- [ ] Tag `v<version>` on main. This publishes to PyPI.
- [ ] Make the GitHub release from the changelog.
- [ ] Install the version from PyPI in a new environment and scan one file.
- [ ] Tell the app, mobile and MCP work which commit was released.

A limit may only be loosened with the reason in the commit message.
