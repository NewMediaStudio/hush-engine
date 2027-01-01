"""The summary tool: right causes, no raw values, nothing about held-back documents."""

import json

import pytest

from evaluation import insights
from evaluation.documents import Document, practice
from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def tracer():
    return insights.Tracer(PIIDetector())


def _doc(text, value, kind="CODE", doc_id="tune-1"):
    at = text.index(value)
    return Document(doc_id, text, [(at, at + len(value), kind)], "t", ["t"])


def test_mask_keeps_only_the_shape():
    assert insights.mask("Zoë 12-B\n") == "Aaa 99-A/"
    assert len(insights.mask("x" * 500)) == 34


def test_value_nothing_proposed(tracer):
    trace = tracer.run(_doc("Nothing here but a flowerpot.", "flowerpot"))
    assert [(k, c) for k, c, _ in trace.misses] == [("CODE", "no detector proposed it")]


def test_value_removed_by_a_step_is_traced(tracer):
    doc = _doc("We keep the spare key under the blue flowerpot.", "flowerpot")
    entity = tracer.module.PIIEntity("LOCATION", "flowerpot", 37, 46, 0.9)
    steps = [(None, [(37, 46, entity)]), ("format check", []), ("confidence threshold", [])]
    assert tracer._cause(range(37, 46), bytearray(len(doc.text)), steps, doc.text) == "LOCATION removed by format check"
    steps = [(None, [(37, 40, entity)]), ("confidence threshold", [(37, 40, entity)])]
    hidden = bytearray(len(doc.text))
    hidden[37:40] = b"\1" * 3
    assert tracer._cause(range(37, 46), hidden, steps, doc.text) == "span too short, end readable"


def test_filter_rule_is_named(tracer):
    text = "The lights in Oak Apt. were on"
    entity = tracer.module.PIIEntity("PERSON", "Oak Apt.", 14, 22, 0.9)
    rule = insights._filter_line(tracer.original_filter, entity, [], text)
    assert rule.startswith("filter line ")


def test_tracing_does_not_change_the_result(tracer):
    text = "Dear Maria Lopez, call 212-555-0147 or write to maria@example.com before 4 May 2024."
    plain = {(e.start, e.end, e.entity_type) for e in PIIDetector().analyze_text(text)}
    tracer.run(Document("tune-1", text, [], "t", ["t"]))
    assert {(e.start, e.end, e.entity_type) for e in tracer.detector.analyze_text(text)} == plain


@pytest.mark.parametrize("doc_id", ["test-0-1", "check-3"])
def test_held_back_documents_show_totals_only(tracer, doc_id):
    trace = tracer.run(_doc("Nothing here but a flowerpot.", "flowerpot", doc_id=doc_id))
    assert not trace.misses and not trace.alarms and not trace.score.missed
    lines = insights.report([trace], goals={"CODE": 0.5})
    assert lines[0].startswith("Held back, totals only.") and "NOT reached CODE 0.0% (goal 50.0%)" in lines[1]
    assert len(lines) == 2


def test_report_shows_no_value_and_stays_short(tracer):
    docs = [_doc(f"Ask for the {w} at the desk of Peter Ustinov, 12:45.", w, w.upper()) for w in
            ("flowerpot", "lampshade", "doormat", "teacup", "bucket", "ladder", "saucer", "kettle", "broom", "candle", "pillow")]
    lines = "\n".join(insights.report([tracer.run(d) for d in docs])).splitlines()
    assert len(lines) <= 42
    assert not any(w in line for line in lines for w in ("flowerpot", "teacup", "Ustinov", "Peter", "12:45"))


def test_saved_run(tmp_path):
    score = dict(cluster="c", group="g", private={"ID": [1, 0]}, private_chars=4, visible_chars=2, other_chars=9,
                 over_redacted=0, false_alarms=0, found={})
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"scores": [dict(score, id="dev-1", missed=[["ID", "██Q7"]]),
                                           dict(score, id="test-1", missed=[["ID", "SECRET"]])]}))
    text = "\n".join(insights.saved(path))
    assert "ID: end readable   ██A9" in text and "Held back" in text
    assert "Q7" not in text and "SECRET" not in text and "AAAAAA" not in text


def test_practice_documents(tmp_path):
    path = tmp_path / "docs.jsonl"
    rows = [{"text": "Call [[PHONE:555 0100]] now", "template": "a", "half": "tune"}, {"text": "Hi [[PERSON:Al]]", "template": "b", "half": "check"}]
    path.write_text("\n".join(map(json.dumps, rows)))
    a, b = practice(path)
    assert a.text == "Call 555 0100 now" and a.spans == [(5, 13, "PHONE")]
    assert b.id.startswith("check-")
    path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(dict(rows[0], half="check")))
    with pytest.raises(ValueError):
        practice(path)


def test_history_compares_like_with_like():
    def run(day, tp, total=100, version="1.0", samples=10):
        return {"timestamp": f"2026-02-{day:02d}T10:00:00", "engine_version": version, "samples": samples, "sets": 1,
                "csv_recall_by_type": {"ADDRESS": {"tp": tp, "total": total, "recall": tp / total}}}
    runs = [run(1, 90), run(2, 60, version="1.1"), run(3, 20, samples=99), run(4, 92)]
    assert [len(g) for g in insights.comparable(runs)] == [3]
    text = "\n".join(insights.history(runs))
    assert "4 engine runs" in text and "3 can be compared" in text
    assert "1.0 to 1.1  ADDRESS 90% to 60%, 30 values, won back later" in text
