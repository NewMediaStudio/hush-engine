"""Presets: what a privacy rule asks to remove, as data in presets.json.

For each type a preset gives an action:
    hide     covered, unless the person unticks it
    review   listed but not ticked: the person decides
    keep     not listed
and optionally what may stay readable ("keep": last4, year, initials,
age_to_89). The kept part is written on the bar. It is never left uncovered,
because a bar cannot reliably stop in the middle of a printed number.

"TYPE/subtype" is more specific than "TYPE". Types without an entry follow the
type they belong to (SWITCH_FOR), then the preset's default.
"""

import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from .detection_config import SWITCH_FOR

_BIRTH = re.compile(r"birth|\bborn\b|\bd\.?o\.?b\b|naissance|geboren|nacimiento", re.IGNORECASE)
_CODE = re.compile(r"\b(?:cvv2?|cvc2?|cid|csc|cav2?|security code|card code|pin)\b", re.IGNORECASE)
_RECORD = re.compile(r"\d(?:[ \-.]?\d){3,}")       # not a blood pressure
_NEAR = 30
_BIRTH_NEAR = 120


@lru_cache(maxsize=1)
def _load() -> Dict[str, Any]:
    return json.loads((Path(__file__).parent / "presets.json").read_text(encoding="utf-8"))


def list_presets() -> List[Dict[str, Any]]:
    return _load()["presets"]


def get_preset(preset_id: str) -> Dict[str, Any]:
    for preset in list_presets():
        if preset["id"] == preset_id:
            return preset
    raise ValueError(f"Unknown preset: {preset_id}")


def _is_birth_date(before: str, value: str, after: str) -> bool:
    if _BIRTH.search(value) or re.match(r"[\s\W]{0,3}(?:\w+ ){0,2}(?:date of birth|birth ?date|d\.?o\.?b\b)", after, re.IGNORECASE):
        return True
    labels = list(_BIRTH.finditer(before[-_BIRTH_NEAR:]))
    # The label belongs to the first date after it
    return bool(labels) and not re.search(r"(?<!\d)(?:19|20)\d\d(?!\d)|\d/\d+/\d|\n\s*\n", before[-_BIRTH_NEAR:][labels[-1].end():])


def subtype(entity_type: str, before: str, value: str = "", after: str = "") -> Optional[str]:
    """What the words around a value say about it."""
    near = before[-_NEAR:] + " " + value
    if entity_type == "DATE_TIME" and _is_birth_date(before, value, after):
        return "birth_date"
    if entity_type == "MEDICAL" and _RECORD.search(re.sub(r"\d+/\d+", "", value)):
        return "record_number"
    if entity_type in ("FINANCIAL", "CREDENTIAL", "CREDIT_CARD") and _CODE.search(near):
        return "security_code"
    return None


def rule(preset: Dict[str, Any], entity_type: str, sub: Optional[str] = None) -> Dict[str, Any]:
    types = preset["types"]
    for kind in (entity_type, SWITCH_FOR.get(entity_type)):
        for key in (f"{kind}/{sub}", kind):
            if key in types:
                return types[key]
    return preset["default"]


def needs(preset: Dict[str, Any], entity_type: str) -> bool:
    """Whether detection has to look for this type at all."""
    family = (entity_type, SWITCH_FOR.get(entity_type))
    return rule(preset, entity_type)["action"] != "keep" or any(
        key.split("/")[0] in family and r["action"] != "keep" for key, r in preset["types"].items() if "/" in key)


def readable_part(r: Dict[str, Any], value: str) -> Optional[str]:
    """The text to write on the bar, or None to cover everything."""
    keep = r.get("keep")
    if keep == "last4":
        characters = re.sub(r"[^0-9A-Za-z]", "", value)
        # Four of a short number would be most of it
        if len(re.sub(r"\D", "", characters)) < 8 or not characters[-4:].isdigit():
            return None
        return "x" + characters[-4:]
    if keep == "year":
        years = set(re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", value))
        if len(years) != 1:
            return None
        year = years.pop()
        return None if r.get("oldest") and date.today().year - int(year) > r["oldest"] else year
    if keep == "initials":
        return " ".join(w[0].upper() + "." for w in re.findall(r"[^\W\d_][\w'’\-]*", value)) or None
    return None


def decide(preset: Dict[str, Any], entity_type: str, value: str, sub: Optional[str] = None) -> Dict[str, Any]:
    """{"action": hide | review | keep, "replacement": text for the bar or None}"""
    r = rule(preset, entity_type, sub)
    if r.get("keep") == "age_to_89":
        ages = [int(n) for n in re.findall(r"\d+", value)]
        if ages and max(ages) <= 89:
            return {"action": "keep", "replacement": None}
    return {"action": r["action"], "replacement": readable_part(r, value) if r["action"] != "keep" else None}


def apply(preset: Dict[str, Any], detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Add `action` and `replacement` to detections and drop what the preset keeps."""
    kept = []
    for d in detections:
        if d.get("ref"):        # a spreadsheet column has one rule for all its cells: the strictest
            rules = [rule(preset, kind, d.get("subtype")) for kind in d["entity_types"]]
            rules = [r for r in rules if r["action"] != "keep"]
            if not rules:
                continue
            action = "hide" if any(r["action"] == "hide" for r in rules) else "review"
            same = all(r == rules[0] for r in rules)
            kept.append({**d, "action": action, "rule": rules[0] if same else {"action": action}})
            continue
        decision = decide(preset, d["entity_type"], d.get("text") or "", d.get("subtype"))
        if decision["action"] != "keep":
            kept.append({**d, **decision})
    return kept
