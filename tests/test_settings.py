"""Saved switches and thresholds must change what is found."""

import json

import pytest

from hush_engine import detection_config
from hush_engine.detection_config import DEFAULT_INTEGRATIONS, DetectionConfig
from hush_engine.detectors import PIIDetector

TEXT = "Contact Maria Lopez at maria.lopez@example.com or (415) 555-0147. SSN: 482-91-4821."


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.fixture
def config(tmp_path, monkeypatch):
    c = DetectionConfig(str(tmp_path / "config.json"))
    monkeypatch.setattr(detection_config, "_config_instance", c)
    return c


def kinds(detector, text=TEXT):
    return {e.entity_type for e in detector.analyze_text(text)}


@pytest.mark.parametrize("kind", ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"])
def test_switch(detector, config, kind):
    before = kinds(detector)
    assert kind in before
    config.set_enabled_entity(kind, False)
    assert kind not in kinds(detector)
    # The part of an address before the @ is also a username, and goes with it
    assert before - {kind, "USERNAME"} <= kinds(detector)
    config.set_enabled_entity(kind, True)
    assert kinds(detector) == before


def test_national_id_switch_covers_ssn(detector, config):
    assert kinds(detector, "SSN: 482-91-4821") & {"SSN", "NATIONAL_ID"}
    config.set_enabled_entity("NATIONAL_ID", False)
    assert not kinds(detector, "SSN: 482-91-4821") & {"SSN", "NATIONAL_ID"}


def test_threshold_only_counts_once_moved(detector, config):
    person = max(e.confidence for e in detector.analyze_text(TEXT) if e.entity_type == "PERSON")
    assert config.user_threshold("PERSON") is None
    if person < 0.95:
        config.set_threshold("PERSON", 0.95)
        assert "PERSON" not in kinds(detector)
    config.set_threshold("PERSON", 0.3)
    assert "PERSON" in kinds(detector)


def test_reset_restores_every_setting(config):
    config.set_enabled_entity("PERSON", False)
    config.set_enabled_integration("gliner", True)
    assert config.is_modified()
    config.reset()
    assert not config.is_modified()
    assert config.get_enabled_entities()["PERSON"] is True
    assert config.get_enabled_integrations() == DEFAULT_INTEGRATIONS
    assert config.get_stats()["enabled_entities"]
    assert json.loads(config.config_path.read_text())["enabled_entities"]["PERSON"] is True


def test_spreadsheet_column_follows_the_switch(tmp_path, detector, config):
    from hush_engine import spreadsheet
    (tmp_path / "in.csv").write_text("name,email\nMaria Lopez,maria.lopez@example.com\n")
    config.set_enabled_entity("PERSON", False)
    found = spreadsheet.find(spreadsheet.read(tmp_path / "in.csv"), detector)
    assert [d["column"] for d in found] == ["email"]


def test_faces_and_barcodes_follow_the_switch(config):
    from hush_engine.ui.file_router import _wanted
    found = [{"entity_type": "FACE", "confidence": 0.9}, {"entity_type": "QR_CODE", "confidence": 1.0}]
    config.set_enabled_entity("FACE", False)
    assert [d["entity_type"] for d in _wanted(found)] == ["QR_CODE"]


def test_email_off_leaves_the_address_alone(detector, config):
    config.set_enabled_entity("EMAIL_ADDRESS", False)
    at = TEXT.index("maria.lopez@")
    found = detector.analyze_text(TEXT)
    assert not [e for e in found if e.start < at + 23 and e.end > at]
    assert {"PERSON", "PHONE_NUMBER"} <= {e.entity_type for e in found}


def test_email_off_still_clears_an_ssn_in_the_same_column(tmp_path, detector, config):
    from hush_engine import spreadsheet
    (tmp_path / "in.csv").write_text("details,n\nmaria.lopez@example.com,1\n482-91-4821,2\n401-33-7610,3\n")
    config.set_enabled_entity("EMAIL_ADDRESS", False)
    spreadsheet.scrub(tmp_path / "in.csv", tmp_path / "out.csv", detector)
    text = (tmp_path / "out.csv").read_text()
    assert "maria.lopez@example.com" in text and "482-91" not in text and "401-33" not in text
