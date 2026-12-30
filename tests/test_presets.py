"""Presets: the right things go, and only the allowed part stays readable."""

import re

import pytest
from PIL import Image, ImageDraw, ImageFont

from hush_engine import presets, spreadsheet
from hush_engine.presets import decide, get_preset, subtype


def answer(preset, kind, value, before=""):
    d = decide(get_preset(preset), kind, value, subtype(kind, before, value))
    return d["action"], d["replacement"]


def test_the_file_is_well_formed():
    ids = [p["id"] for p in presets.list_presets()]
    assert len(set(ids)) == len(ids)
    for p in presets.list_presets():
        assert p["source"]["url"].startswith("https://") and p["check_yourself"] and p["summary"]
        assert "complian" not in (p["name"] + p["summary"]).lower()
        for r in [p["default"], *p["types"].values()]:
            assert r["action"] in ("hide", "review", "keep")
            assert r.get("keep") in (None, "last4", "year", "initials", "age_to_89")


@pytest.mark.parametrize("preset, kind, value, before, expected", [
    ("hipaa_safe_harbor", "PERSON", "Maria Lopez", "", ("hide", None)),
    ("hipaa_safe_harbor", "DATE_TIME", "03/14/1985", "Admitted ", ("hide", "1985")),
    ("hipaa_safe_harbor", "DATE_TIME", "March 14", "", ("hide", None)),
    ("hipaa_safe_harbor", "DATE_TIME", "03/14/1920", "DOB: ", ("hide", None)),
    ("hipaa_safe_harbor", "DATE_TIME", "1984-01-02 to 1985-03-04", "", ("hide", None)),
    ("hipaa_safe_harbor", "AGE", "42 years old", "", ("keep", None)),
    ("hipaa_safe_harbor", "AGE", "93 years old", "", ("hide", None)),
    ("hipaa_safe_harbor", "MEDICAL", "asthma", "", ("keep", None)),
    ("hipaa_safe_harbor", "MEDICAL", "MR-4482913", "MRN ", ("hide", None)),
    ("us_court_5_2", "SSN", "482-91-4821", "", ("hide", "x4821")),
    ("us_court_5_2", "BANK_NUMBER", "000123456789", "", ("hide", "x6789")),
    ("us_court_5_2", "FINANCIAL", "12345", "", ("hide", None)),
    ("us_court_5_2", "DATE_TIME", "March 14, 1985", "born on ", ("hide", "1985")),
    ("us_court_5_2", "DATE_TIME", "March 14, 2024", "filed on ", ("keep", None)),
    ("us_court_5_2", "PERSON", "Maria Lopez", "", ("review", "M. L.")),
    ("us_court_5_2", "PASSPORT", "X12345678", "", ("review", None)),
    ("gdpr", "SENSITIVE", "Catholic", "Religion: ", ("hide", None)),
    ("pci_dss", "CREDIT_CARD", "4111 1111 1111 1234", "", ("hide", "x1234")),
    ("pci_dss", "FINANCIAL", "123", "CVV: ", ("hide", None)),
    ("pci_dss", "PHONE_NUMBER", "(415) 555-0147", "", ("keep", None)),
])
def test_rules(preset, kind, value, before, expected):
    assert answer(preset, kind, value, before) == expected


@pytest.fixture(scope="module")
def router():
    from hush_engine.ui.file_router import FileRouter
    return FileRouter()


def test_spreadsheet_under_the_court_rule(tmp_path, router):
    (tmp_path / "in.csv").write_text(
        "SSN,date of birth,filed,card\n482-91-4821,1985-03-14,2024-05-06,4111 1111 1111 1111\n"
        "401-33-7610,1990-07-21,2024-06-07,5500 0000 0000 0004\n")
    found = router.detect(str(tmp_path / "in.csv"), preset="us_court_5_2")
    chosen = [i for i, d in enumerate(found) if d["action"] == "hide"]
    router.save_scrubbed_spreadsheet(str(tmp_path / "in.csv"), str(tmp_path / "out.csv"), found, chosen)
    rows = [r for t in spreadsheet.read(tmp_path / "out.csv").tables for r in t.rows]
    assert rows[1] == ["x4821", "1985", "2024-05-06", "x1111"]
    assert rows[2] == ["x7610", "1990", "2024-06-07", "x0004"]


def test_a_preset_ignores_and_then_restores_saved_switches(tmp_path, router, monkeypatch):
    from hush_engine import detection_config
    config = detection_config.DetectionConfig(str(tmp_path / "c.json"))
    monkeypatch.setattr(detection_config, "_config_instance", config)
    config.set_enabled_entity("EMAIL_ADDRESS", False)
    (tmp_path / "in.csv").write_text("contact\nmaria.lopez@example.com\n")
    assert router.detect(str(tmp_path / "in.csv"), preset="gdpr")
    assert not router.detect(str(tmp_path / "in.csv"))


@pytest.mark.skipif(not __import__("sys").platform == "darwin", reason="text recognition needs macOS")
def test_last_four_digits_are_written_on_the_bar(tmp_path, router):
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    page = Image.new("RGB", (1200, 300), "white")
    ImageDraw.Draw(page).text((80, 60), "SSN: 482-91-4821", fill=0, font=font)
    ImageDraw.Draw(page).text((80, 160), "The hearing is on May 6, 2024", fill=0, font=font)
    page.save(tmp_path / "in.png")
    found = router.detect(str(tmp_path / "in.png"), preset="us_court_5_2")["detections"]
    chosen = [i for i, d in enumerate(found) if d["action"] == "hide"]
    router.save_scrubbed_image(str(tmp_path / "in.png"), str(tmp_path / "out.png"), found, chosen)
    text = " ".join(t.text for t in router.ocr.extract_text(str(tmp_path / "out.png")))
    assert "4821" in text and "482-91" not in re.sub(r"\s", "", text)
    assert "May 6, 2024" in text


def test_a_full_bar_wins_over_a_label():
    from hush_engine.anonymizers import ImageAnonymizer
    page, box = Image.new("RGB", (300, 60), "white"), (10, 10, 290, 50)
    covered = ImageAnonymizer().redact_regions(page, [box, box], labels=["x4821", None])
    assert covered.crop(box).getcolors() == [(280 * 40, (0, 0, 0))]


def test_request_interface(tmp_path):
    from hush_engine.rpc_server import ALLOWED_METHODS
    assert "getPresets" in ALLOWED_METHODS
