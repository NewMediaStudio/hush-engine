"""The numbers in the README are those of evaluation/results."""

from pathlib import Path

from evaluation.published import hidden, load, ordinary, showing

README = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")


def test_the_readme_has_the_numbers_of_the_results():
    results = load()
    release = {name: list(rows.values()) for name, rows in results["release"].items()}
    both = {name: list(rows.values()) for name, rows in results["comparison"].items()}
    assert {len(rows) for rows in release.values()} == {1000} and {len(rows) for rows in both.values()} == {1633}
    old, new = release["hush-engine 1.13.1"], release["hush-engine 1.15.0"]
    assert f"| Documents still showing something | {showing(old):.1f}% (" in README and f"| {showing(new):.1f}% (2.0 to 4.2) |" in README
    assert f"{sum(r[1] for r in new)} of {sum(r[0] for r in new):,} values, in {sum(r[1] > 0 for r in new)} documents" in README
    table = README[README.index("### Beside language models"):]
    for row, score, digits in (("Documents still showing something", showing, 1), ("Private values fully covered", hidden, 1), ("Ordinary text covered by mistake", ordinary, 2)):
        line = next(x for x in table.splitlines() if x.startswith(f"| {row}"))
        cells = [c.replace("*", "").strip() for c in line.split("|")[2:6]]
        for cell, name in zip(cells, ("hush-engine 1.15.0", "Gemma 4 12B", "Qwen 3.5 9B", "GPT-6.2 Sol")):
            assert cell.startswith(f"{score(both[name]):.{digits}f}%"), (row, name, cell)


def test_no_text_in_the_results():
    for systems in load().values():
        for rows in systems.values():
            assert all(source in ("gretel", "nemotron") and uid.isalnum() for source, uid in rows)
