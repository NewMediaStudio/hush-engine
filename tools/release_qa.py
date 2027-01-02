#!/usr/bin/env python3
"""The QA for a release, in one command. See qa/README.md.

    python tools/release_qa.py --python python3.10 --python python3.11 --python python3.12

It tests the last commit, from a copy, against the package as people install it.
Results go to qa/<version>.md. The exit code is 1 if anything blocks the release.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUPPORTED = ["3.10", "3.11", "3.12"]
# Apple's text recognition fails when many processes use it at once, so these files run one at a time
ONE_AT_A_TIME = ["test_temp_files", "test_boxes_cover_text", "test_image_pipeline", "test_no_network", "test_photos", "test_presets",
                 "test_robustness", "test_vision_ocr"]
# tests/benchmark_accuracy.py: lowest recall and precision, a little under 1.13.0
BENCHMARK = {"golden set": (["--golden"], "golden_test_set.json", 99.5, 99.0)}
# What the sample scan may still show, and why. Anything else blocks. The results always list these
KNOWN = {("spreadsheet.png", "04121988"): "a date in small grey text that is not read, issue 12",
         ("spreadsheet.png", "directory"): "not private: a file name, wrongly taken for a name",
         ("spreadsheet.pdf", "directory"): "not private: a file name, wrongly taken for a name"}
NO_NETWORK = "(version 1)(allow default)(deny network*)"

# Runs inside a clean install, with the network blocked: hide everything, then read the saved copy again
SCAN = r'''
import ast, functools, re, socket, sys, time
print = functools.partial(print, flush=True)
from pathlib import Path
try:
    socket.create_connection(("1.1.1.1", 443), 3); print("PROBLEM the network is not blocked")
except OSError: pass
import hush_engine
assert "site-packages" in hush_engine.__file__, hush_engine.__file__
from hush_engine.ui.file_router import FileRouter
known = ast.literal_eval(sys.argv[3])
router, out, letters = FileRouter(), Path(sys.argv[2]), lambda s: re.sub(r"\W", "", s).lower()
values = files = 0
for path in sorted(Path(sys.argv[1]).iterdir()):
    kind = router.detect_file_type(str(path))
    if kind not in ("image", "pdf"): continue
    try:
        found, copy = router.detect(str(path))["detections"], out / path.name
        save = router.save_scrubbed_image if kind == "image" else router.save_scrubbed_pdf
        save(str(path), str(copy), found, list(range(len(found))))
        left = letters(" ".join(b["text"] for b in router.detect(str(copy))["all_text_blocks"]))
    except Exception as e:
        print("PROBLEM", path.name, type(e).__name__, str(e)[:120]); continue
    files += 1
    for value in {letters(d["text"] or "") for d in found if d["entity_type"] not in ("FACE", "QR_CODE", "BARCODE")}:
        values += 1
        if len(value) < 7 or value not in left: continue
        if (path.name, value) in known: print("KNOWN", path.name + ":", known[path.name, value])
        else: print("PROBLEM", path.name, "still shows a value of", len(value), "characters")
print("SCANNED", files, "files,", values, "values")
prose = "The committee met in the main hall and went over the plan for the coming year. " * 127
prose = prose[:10000]
began = time.time(); router.detector.analyze_text(prose); print("SPEED", len(prose), "characters of prose", round(time.time() - began, 1), "s")
'''


def run(command, cwd, home, timeout=900, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env.update(HOME=str(home), HF_HUB_OFFLINE="1", PIP_DISABLE_PIP_VERSION_CHECK="1", **extra)
    try:
        p = subprocess.run([str(c) for c in command], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        said = b"".join(x if isinstance(x, bytes) else x.encode() for x in (e.stdout, e.stderr) if x).decode(errors="replace")
        return 1, f"{said}\nstopped after {timeout} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", action="append", default=[], help="a Python to test with; give one for each supported version")
    ap.add_argument("--elsewhere", action="append", default=[], metavar="VERSION=WHERE", help="a version tested elsewhere, such as 3.12=<link to the GitHub run>")
    args = ap.parse_args()
    results, began = [], time.time()      # (step, ok or None if not run, what happened)

    def add(step, ok, what):
        results.append((step, ok, what))
        print({True: "ok      ", False: "BLOCKED ", None: "not run "}[ok], step, "-", what, flush=True)

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    work = Path(tempfile.mkdtemp(prefix="hush-qa-"))
    source, home = work / "source", work / "home"
    source.mkdir()
    home.mkdir()
    subprocess.run(f"git archive HEAD | tar x -C '{source}'", cwd=ROOT, shell=True, check=True)
    commit = git("rev-parse", "HEAD")
    version = re.search(r'^VERSION = "(.+)"', (source / "hush_engine/detection_config.py").read_text(), re.M)[1]
    print(f"{version} at {commit}, in {work}")

    dated = re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d\d-\d\d$", (source / "CHANGELOG.md").read_text(), re.M)
    add("Version", bool(dated) and not git("tag", "-l", f"v{version}"), f"{version}: dated in the changelog, tag not used yet")
    add("Pushed", bool(git("branch", "-r", "--contains", commit)), "the commit is on GitHub")

    # The package
    tools = work / "tools"
    run([sys.executable, "-m", "venv", tools], work, home)
    run([tools / "bin/pip", "install", "-q", "build", "twine", "ruff"], work, home)
    code, text = run([tools / "bin/ruff", "check", "hush_engine/", "tools/", "evaluation/"], source, home)
    add("Style", code == 0, text.strip().splitlines()[-1])
    run([tools / "bin/python", "-m", "build", "-o", work / "dist", "."], source, home)
    wheel = next((work / "dist").glob("*.whl"), None) if (work / "dist").exists() else None
    code, text = run([tools / "bin/twine", "check", "--strict", *(work / "dist").glob("*")], work, home)
    listed = run([tools / "bin/python", "-m", "zipfile", "-l", wheel], work, home)[1] if wheel else ""
    data = [str(p.relative_to(source)) for p in (source / "hush_engine").rglob("*") if p.suffix in (".json", ".txt", ".npz") and p.is_file()]
    lost = [p for p in data if p not in listed]
    add("Package", bool(wheel) and code == 0 and not lost, f"builds, accepted by twine, {len(data) - len(lost)} of {len(data)} data files inside")
    if not wheel:
        return finish(version, commit, results, began, work)

    # Tests must not see the source next to them
    shutil.copytree(source, work / "tests-only", ignore=lambda d, names: ["hush_engine"] if Path(d) == source else [])
    names = sorted(p.stem for p in (source / "tests").glob("test_*.py"))
    installs = {}

    def install(python):
        found = run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], work, home)[1].strip()
        env = work / f"python-{found}"
        code, text = run([python, "-m", "venv", env], work, home)
        if code == 0:
            code, text = run([env / "bin/python", "-m", "pip", "install", "-q", f"{wheel}[dev]"], work, home)
        return found, env, code, text

    with ThreadPoolExecutor(3) as pool:
        for found, env, code, text in pool.map(install, args.python):
            add(f"Clean install, Python {found}", code == 0, "installs from the built package" if code == 0 else text.strip()[-300:])
            if code == 0:
                installs[found] = env

    def tests(job):
        found, group, files = job
        own = work / f"home-{found}-{group}"
        own.mkdir()
        _, text = run([installs[found] / "bin/python", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "--deselect",
                       "tests/test_release_fixes.py::test_wheel_contains_models", *(f"tests/{f}.py" for f in files)], work / "tests-only", own, 1500)
        (work / f"tests-{found}-{group}.log").write_text(text)
        return found, {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", text.strip().splitlines()[-1])}, \
            re.findall(r"^(?:FAILED|ERROR) (\S+)", text, re.M)

    slow = [n for n in names if n in ONE_AT_A_TIME]
    quick = [n for n in names if n not in ONE_AT_A_TIME]
    checks = []

    def gate():
        python = next(iter(installs.values())) / "bin/python"
        code, text = run([python, "-m", "evaluation.gate"], work / "tests-only", home)
        lines = [re.sub(r"\s+", " ", line) for line in text.splitlines() if re.match(r"ok |FAIL", line)]
        return "Release gate", code == 0 and bool(lines), "<br>".join(lines) or text.strip()[-300:]

    def benchmark(name):
        options, file, recall, precision = BENCHMARK[name]
        if not (ROOT / "tests/data" / file).exists():
            return f"Benchmark, {name}", None, f"needs tests/data/{file}, which is not in git"
        own = work / f"benchmark-{file}"
        shutil.copytree(source, own)
        shutil.copy(ROOT / "tests/data" / file, own / "tests/data")
        (own / "tests/data/files").mkdir(exist_ok=True)
        _, text = run([next(iter(installs.values())) / "bin/python", "tests/benchmark_accuracy.py", "--no-pdf", *options], own, own, 1500)
        m = re.search(r"^OVERALL\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%", text, re.M)
        if not m:
            return f"Benchmark, {name}", False, text.strip()[-300:]
        p, r, f1 = map(float, m.groups())
        return f"Benchmark, {name}", r >= recall and p >= precision, f"recall {r} (at least {recall}), precision {p} (at least {precision}), F1 {f1}"

    if installs:
        jobs = [(v, f"quick{i}", quick[i::2]) for v in installs for i in range(2)]
        with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(1) as alone:
            waiting = [pool.submit(gate), *(pool.submit(benchmark, n) for n in BENCHMARK)]
            running = [alone.submit(tests, (v, "slow", slow)) for v in installs] + [pool.submit(tests, j) for j in jobs]
            checks = [w.result() for w in waiting]
            done = [r.result() for r in running]
        for found in installs:
            parts = [(c, f) for v, c, f in done if v == found]
            total = {k: sum(c.get(k, 0) for c, _ in parts) for k in ("passed", "failed", "skipped", "error", "errors")}
            failures = [x for _, f in parts for x in f]
            ok = total["passed"] > 0 and not failures and not total["failed"] + total["error"] + total["errors"] and all(c.get("passed") for c, _ in parts)
            add(f"Tests, Python {found}", ok, f"{total['passed']} passed, {total['skipped']} skipped" + (f", failed: {', '.join(failures)}" if failures else ""))
        for c in checks:
            add(*c)

        # The tests above skip this one, as torch is not a development tool
        env = next(iter(installs.values()))
        code, text = run([env / "bin/python", "-m", "pip", "install", "-q", f"{wheel}[privacy-filter]"], work, home)
        if code == 0:
            code, text = run([env / "bin/python", "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", "tests/test_beside_torch.py"], work / "tests-only", home)
        (work / "privacy-filter.log").write_text(text)
        last = (text.strip().splitlines() or ["no result"])[-1].strip("= ")
        add("Beside torch, for the Privacy Filter", code == 0 and "passed" in last and "skipped" not in last, last[-300:])

        if platform.system() == "Darwin":
            (work / "saved").mkdir()
            script = work / "scan.py"
            script.write_text(SCAN)
            _, text = run(["sandbox-exec", "-p", NO_NETWORK, next(iter(installs.values())) / "bin/python", script,
                           source / "tests/data/samples/exports", work / "saved", repr(KNOWN)], work, home, 1500)
            (work / "scan.log").write_text(text)
            problems = re.findall(r"^PROBLEM (.*)", text, re.M)
            allowed = re.findall(r"^KNOWN (.*)", text, re.M)
            scanned = re.search(r"^SCANNED (.*)", text, re.M)
            add("Sample files, network blocked", bool(scanned) and not problems,
                f"{scanned[1]} hidden, saved and read again" + (f". Known: {'; '.join(allowed)}" if allowed else "") + (f": {'; '.join(problems[:8])}" if problems else "") if scanned else text.strip()[-300:])
            left = [p.name for p in (home / ".hush/tmp").rglob("*")]
            add("Nothing left behind", bool(scanned) and not left, f"{len(left)} files or folders left in ~/.hush/tmp after the scan")
            speed = re.search(r"^SPEED (\d+) characters of prose ([\d.]+) s", text, re.M)
            add("Speed", bool(speed) and float(speed[2]) < 15, f"{speed[1]} characters in {speed[2]} s (limit 15)" if speed else "no result")

    elsewhere = dict(x.split("=", 1) for x in args.elsewhere)
    for v in SUPPORTED:
        if v not in installs:
            add(f"Tests, Python {v}", *(tested_elsewhere(elsewhere[v], commit) if v in elsewhere else (None, "no such Python here")))
    return finish(version, commit, results, began, work)


def tested_elsewhere(where, commit):
    """Did that GitHub run pass, on this commit? Waits up to 30 minutes for it to end."""
    link = re.search(r"github\.com/([^/]+/[^/]+)/actions/runs/(\d+)", where)
    if not link:
        return None, f"{where}: only a link to a GitHub run can be checked"
    for _ in range(60):
        seen = subprocess.run(["gh", "run", "view", link[2], "--repo", link[1], "--json", "status,conclusion,headSha"],
                              capture_output=True, text=True)
        if seen.returncode:
            return None, f"{where}: {seen.stderr.strip()[:200]}"
        seen = json.loads(seen.stdout)
        if seen["headSha"] != commit:
            return False, f"{where} tested another commit, {seen['headSha'][:7]}"
        if seen["status"] == "completed":
            return seen["conclusion"] == "success", f"{where}: {seen['conclusion']}"
        time.sleep(30)
    return None, f"{where} has not ended"


def finish(version, commit, results, began, work):
    blocked, missing = [r for r in results if r[1] is False], [r for r in results if r[1] is None]
    verdict = "Blocked" if blocked else "Not complete" if missing else "Passed"
    rows = "\n".join(f"| {step} | {'pass' if ok else 'not run' if ok is None else '**fail**'} | {what.replace('|', '/').replace(chr(10), ' ')} |"
                     for step, ok, what in results)
    (ROOT / "qa").mkdir(exist_ok=True)
    (ROOT / f"qa/{version}.md").write_text(
        f"# QA of {version}: {verdict.lower()}\n\nCommit `{commit}`, {time.strftime('%Y-%m-%d')}, macOS {platform.mac_ver()[0] or '-'}, "
        f"{(time.time() - began) / 60:.0f} minutes. Made by `tools/release_qa.py`.\n\n| Check | Result | Details |\n|---|---|---|\n{rows}\n")
    if verdict == "Passed":         # 3 GB of installs; the logs stay
        for folder in [*work.glob("python-*"), work / "tools"]:
            shutil.rmtree(folder, ignore_errors=True)
    print(f"{verdict}. Results: qa/{version}.md, logs: {work}")
    return int(bool(blocked or missing))


if __name__ == "__main__":
    sys.exit(main())
