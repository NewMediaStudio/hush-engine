"""The optional filters offered in the app's Preferences must do something."""

import pytest

from hush_engine.detectors import job_title_recognizer as jobs


def spans(recognizer, text, kind):
    return {text[r.start:r.end] for r in recognizer.analyze(text, [kind])}


def test_medical_and_drug_names():
    pytest.importorskip("medical_named_entity_recognition")
    pytest.importorskip("drug_named_entity_recognition")
    from hush_engine.detectors.medical_recognizer import FastMedicalRecognizer
    found = spans(FastMedicalRecognizer(), "Asthma, type 2 diabetes and HIV; takes metformin.", "MEDICAL")
    assert {"Asthma", "type 2 diabetes", "HIV", "metformin"} <= found


def test_medical_list_skips_everyday_words():
    pytest.importorskip("medical_named_entity_recognition")
    from hush_engine.detectors.medical_recognizer import FastMedicalRecognizer
    assert not spans(FastMedicalRecognizer(), "Our goals and insights helped parents share opinions.", "MEDICAL")


def test_job_titles(monkeypatch):
    monkeypatch.setattr(jobs, "_titles", lambda: frozenset({"senior accountant", "paralegal", "manager"}))
    r = jobs.JobTitleRecognizer()
    assert spans(r, "Anna Kim\nSenior Accountant", "JOB_TITLE") == {"Senior Accountant"}
    assert spans(r, "She works as a paralegal", "JOB_TITLE") == {"paralegal"}
    assert spans(r, "Occupation: Electrician", "JOB_TITLE") == {"Electrician"}
    assert not spans(r, "Ask the manager, or a senior accountant.", "JOB_TITLE")
