"""Spreadsheets: read every cell of every sheet, find private values, write a clean copy.

A saved copy is a new workbook holding values and formatting only. Comments,
links, formulas, hidden caches and the author's name stay behind, because any
of them can still carry what was removed.
"""

import csv
import io
import re
import sys
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import presets
from .detectors.name_evidence import looks_like_full_name
from .detectors.same_person import NamesOfADocument

MIN_CONFIDENCE = 0.5
_CHUNK = 25            # values checked together
_ENOUGH = 200          # distinct values after which a mostly private column needs no more proof
_MOSTLY = 0.5          # share of private values that makes the whole column private

# Headings that make even a short number private
_NUMBER_HEADING = re.compile(
    r"\b(?:age|pin|cvv|cvc|zip|postal|post ?code|mrn|ssn|sin|account|acct|routing|passport|licen[cs]e|dob|birth|phone|mobile|fax|card)",
    re.IGNORECASE)
_PLAIN_NUMBER = re.compile(r"^[-+$€£(]?\d{1,6}(?:[.,]\d+)*%?\)?$")
# Headings that name a private column outright, for when its values look like plain words
_LAST_NAMES = re.compile(r"^(?:.*[ _])?(?:last|family)[ _]?name$|^surname$", re.I)
_PRIVATE_HEADING = [
    (re.compile(r"^(?:(?:first|last|middle|full|given|family|maiden|legal|preferred|patient|client|customer|employee|student|"
                r"contact|spouse|parent|guardian)[ _]?)+name$|^(?:surname|forename|name|contact(?: person)?|owner|author|assigned to|"
                r"assignee|manager|supervisor|account (?:holder|manager)|sales rep|agent|patient|employee|student|tenant)$", re.I), "PERSON"),
    (re.compile(r"^(?:ssn|social security(?: number| no\.?| #)?|sin|social insurance(?: number)?)$", re.I), "SSN"),
    (re.compile(r"^(?:.*[ _])?e-?mail(?:[ _]address)?$", re.I), "EMAIL_ADDRESS"),
    (re.compile(r"^(?:.*[ _])?(?:phone|mobile|telephone|cell|fax)(?:[ _](?:number|no\.?|#))?$", re.I), "PHONE_NUMBER"),
    (re.compile(r"^(?:(?:home|mailing|street|postal|billing|shipping|residential)[ _])?address(?:[ _]?(?:line)?[ _]?\d)?$", re.I), "LOCATION"),
    (re.compile(r"^(?:dob|date[ _]of[ _]birth|birth[ _]?date|birthday)$", re.I), "DATE_TIME"),
    (re.compile(r"^(?:religion|ethnicity|race|sexual orientation|immigration status|political affiliation|union membership|"
                r"criminal record|pregnancy status|disability(?: status)?|gender identity)$", re.I), "SENSITIVE"),
]


# Headings whose one-word values are not names, however much "Sales" looks like one
_PLAIN_HEADING = re.compile(
    r"^(?:dept|department|division|team|status|state of order|category|type|kind|product|item|sku|colou?r|size|priority|"
    r"stage|currency|unit|units|plan|tier|level|grade|channel|source|format|language|day|month|quarter|season)$", re.I)
_GUESSED = {"PERSON", "COMPANY", "ORGANIZATION", "LOCATION", "USERNAME", "JOB_TITLE"}


@dataclass
class Table:
    title: Optional[str]
    rows: List[List[Any]]
    source: Any = None          # the openpyxl sheet, for its formatting


@dataclass
class Book:
    tables: List[Table]
    delimiter: Optional[str] = None     # set for CSV
    warnings: List[str] = field(default_factory=list)


# --- Reading -----------------------------------------------------------------------

def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _read_csv(path: Path) -> Book:
    text = _decode(path.read_bytes())
    try:
        delimiter = csv.Sniffer().sniff(text[:65536], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    csv.field_size_limit(sys.maxsize)
    return Book([Table(None, list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)))], delimiter)


def read(path) -> Book:
    path = Path(path)
    if path.suffix.lower() in (".csv", ".tsv"):
        return _read_csv(path)
    if path.suffix.lower() == ".xls":
        raise ValueError("The old .xls format is not supported. Save the file as .xlsx and try again.")
    import openpyxl
    values = openpyxl.load_workbook(path, data_only=True)
    formulas = openpyxl.load_workbook(path)
    book = Book([])
    for sheet in values.worksheets:
        rows = [[cell.value for cell in row] for row in sheet.iter_rows()]
        lost = sum(1 for row in formulas[sheet.title].iter_rows() for cell in row
                   if cell.data_type == "f" and sheet.cell(cell.row, cell.column).value is None)
        if lost:
            book.warnings.append(f"{sheet.title}: {lost} formulas had no saved result and will be blank in the copy")
        book.tables.append(Table(sheet.title, rows, sheet))
    return book


# --- Finding -------------------------------------------------------------------------

def cell_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _readable(heading: str) -> str:
    """customer_email and customerEmail both become words the engine knows."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", heading).replace("_", " ").strip()


class _Scanner:
    def __init__(self, detector, locales):
        self.detector, self.locales = detector, locales

    def _entities(self, text):
        return [e for e in self.detector.analyze_text(text, locales=self.locales) if e.confidence >= MIN_CONFIDENCE]

    def check(self, values: List[str], heading: str = "") -> Dict[str, Tuple[str, float]]:
        """Which of these values are private: value -> (type, confidence)."""
        found: Dict[str, Tuple[str, float]] = {}
        for prefix in ([f"{heading}: ", ""] if heading else [""]):
            left = [v for v in values if v not in found]
            text, spans = "", []
            for v in left:
                spans.append((len(text) + len(prefix), len(text) + len(prefix) + len(v)))
                text += prefix + v + "\n\n"
            for e in self._entities(text) if left else []:
                touched = [i for i, (a, b) in enumerate(spans) if e.start < b and e.end > a]
                for i in touched:
                    # Several values read as one: each has to stand up by itself
                    own = [e] if len(touched) == 1 else self._entities(prefix + left[i])
                    own = [x for x in own if len(touched) == 1 or x.end > len(prefix)]
                    for x in own:
                        # A heading makes any capitalised word look like a name: "dept: Sales"
                        if prefix and x.entity_type in _GUESSED:
                            continue
                        if (x.entity_type in _GUESSED and " " not in left[i] and "@" not in left[i]
                                and _PLAIN_HEADING.match(heading)):
                            continue
                        if x.confidence > found.get(left[i], ("", 0.0))[1]:
                            found[left[i]] = (x.entity_type, x.confidence)
        return found


def _worth_checking(value: str, heading: str) -> bool:
    return bool(value) and (not _PLAIN_NUMBER.match(value) or bool(_NUMBER_HEADING.search(heading)))


def find(book: Book, detector, locales=None) -> List[Dict[str, Any]]:
    """One detection per column, sheet name or heading with something private.

    `cells` lists the rows (from 0) to clear, or is None for the whole column.
    `ref` names the place: "column:<sheet>:<column>" or "sheet:<sheet>".
    """
    from .detection_config import get_config
    settings = get_config()
    # With a type switched off, its cells must survive: clear single cells, not columns
    single_cells = not all(settings.get_enabled_entities().values())
    scan, detections = _Scanner(detector, locales), []
    people, seen = NamesOfADocument(), {}        # names of the whole book, and what is private so far in each column

    def add(ref, label, hits: Iterable[Tuple[str, float]], **extra):
        hits = list(hits)
        kinds = Counter(kind for kind, _ in hits)
        detections.append({
            "entity_type": min(kinds, key=lambda k: (-kinds[k], k)),
            "entity_types": sorted(kinds, key=lambda k: (-kinds[k], k)),
            "text": label, "confidence": max(c for _, c in hits), "bbox": None, "ref": ref,
            "subtype": presets.subtype(max(kinds, key=kinds.get), label, label), **extra,
        })

    for t, table in enumerate(book.tables):
        where = f"{table.title} › " if table.title and len(book.tables) > 1 else ""
        if table.title:
            hits = scan.check([table.title])
            if hits:
                add(f"sheet:{t}", f"Sheet name: {table.title}", hits.values(), sheet=table.title, column=None, cells=None)
        for c in range(max((len(r) for r in table.rows), default=0)):
            places: Dict[str, List[int]] = defaultdict(list)
            for r, row in enumerate(table.rows):
                if c < len(row):
                    places[cell_text(row[c])].append(r)
            first = cell_text(table.rows[0][c]) if table.rows and c < len(table.rows[0]) else ""
            heading = _readable(first)
            body = [v for v, rows in places.items() if v and rows != [0]]
            named = next((kind for pattern, kind in _PRIVATE_HEADING if pattern.match(heading)), None)
            named = named if named and settings.is_enabled(named) else None
            # A first row that is itself data: digits, "@" or a person's name set it apart from a heading
            data_first = bool(re.search(r"[\d@]", first) or (not named and looks_like_full_name(first))) and bool(scan.check([first]))
            checked, hits = 0, {}
            to_check = [v for v in body if _worth_checking(v, heading)]
            for i in range(0, len(to_check), _CHUNK):
                hits.update(scan.check(to_check[i:i + _CHUNK], "" if data_first else heading))
                checked = i + _CHUNK
                if not single_cells and checked >= _ENOUGH and len(hits) >= _MOSTLY * checked:
                    break
            mostly = len(hits) >= _MOSTLY * len(body)
            if data_first:
                hits.update(scan.check([first]))
            # A "contact" column can hold addresses, which stay when Email is off
            left_alone = {v for v in body if "@" in v} if not settings.is_enabled("EMAIL_ADDRESS") else set()
            if named and set(body) - left_alone:
                hits = hits or {next(v for v in body if v not in left_alone): (named, 0.9)}
            for v in body if named == "PERSON" else [v for v, (kind, _) in hits.items() if kind == "PERSON"]:
                people.add(v, [(0, len(v), "column_person" if named else "")])
                if named and _LAST_NAMES.match(heading) and " " not in v:
                    people.add_last(v)
            if not hits:
                continue
            whole = bool(named) or checked < len(to_check) or (not single_cells and mostly)
            cells = None if whole else sorted(r for v in hits for r in places[v])
            if whole and left_alone:
                cells = sorted(r for v, rows in places.items() if v and v not in left_alone for r in rows if r or data_first)
            elif whole and data_first:
                cells = sorted(r for v, rows in places.items() if v for r in rows)
            seen[t, c] = None if whole else set(cells)
            add(f"column:{t}:{c}", f"{where}Column: {first if first and not data_first else c + 1}", hits.values(),
                sheet=table.title, column=first or c, cells=cells)
    if settings.is_enabled("PERSON"):
        _add_later_mentions(book, people, seen, detections, add)
    return detections


def _add_later_mentions(book, people, seen, detections, add) -> None:
    """Cells that repeat a name found in another cell: "Vossk_1040.pdf" in a column of files."""
    checked: Dict[str, bool] = {}
    for t, table in enumerate(book.tables):
        where = f"{table.title} › " if table.title and len(book.tables) > 1 else ""
        for c in range(max((len(r) for r in table.rows), default=0)):
            before = seen.get((t, c), set())
            if before is None:      # the whole column goes already
                continue
            rows = []
            for r, row in enumerate(table.rows):
                value = cell_text(row[c]) if c < len(row) else ""
                if r and value and r not in before:
                    if value not in checked:
                        checked[value] = next(people.matches(value), None) is not None
                    if checked[value]:
                        rows.append(r)
            if not rows:
                continue
            ref = f"column:{t}:{c}"
            if known := next((d for d in detections if d["ref"] == ref), None):
                known["cells"] = sorted({*known["cells"], *rows})
                known["entity_types"] = list(dict.fromkeys([*known["entity_types"], "PERSON"]))
            else:
                first = cell_text(table.rows[0][c]) if c < len(table.rows[0]) else ""
                add(ref, f"{where}Column: {first or c + 1}", [("PERSON", 0.8)] * len(rows), sheet=table.title, column=first or c, cells=rows)


# --- Writing ----------------------------------------------------------------------------

def redact(book: Book, detections: Iterable[Dict[str, Any]], replacement=None) -> int:
    """Clear the given detections in memory. Returns the number of cells changed."""
    from .anonymizers import SpreadsheetAnonymizer
    label, changed = SpreadsheetAnonymizer()._anonymize_value, 0
    for d in detections:
        kind, t, *rest = d["ref"].split(":")
        table = book.tables[int(t)]
        if kind == "sheet":
            table.title = f"Sheet {int(t) + 1}"
            continue
        c = int(rest[0])
        rows: Iterable[int] = range(1, len(table.rows)) if d.get("cells") is None else d["cells"]
        for r in rows:
            row = table.rows[r]
            if c < len(row) and cell_text(row[c]):
                readable = presets.readable_part(d["rule"], cell_text(row[c])) if d.get("rule") else None
                row[c] = readable or (replacement if replacement is not None else label("x", d["entity_type"]))
                changed += 1
    return changed


def write(book: Book, path) -> None:
    path = Path(path)
    if book.delimiter:
        if path.suffix.lower() not in (".csv", ".tsv"):
            raise ValueError("Save this spreadsheet as .csv.")
        with open(path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter=book.delimiter).writerows(book.tables[0].rows)
        return
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Save this spreadsheet as .xlsx.")
    import openpyxl
    out = openpyxl.Workbook()
    out.remove(out.active)
    used: Set[str] = set()
    for i, table in enumerate(book.tables):
        title = table.title if table.title not in used else f"Sheet {i + 1}"
        used.add(title)
        sheet, old = out.create_sheet(title), table.source
        sheet.sheet_state = old.sheet_state
        sheet.freeze_panes = old.freeze_panes
        for letter, size in old.column_dimensions.items():
            sheet.column_dimensions[letter].width = size.width
            sheet.column_dimensions[letter].hidden = size.hidden
        for r, row in enumerate(table.rows, 1):
            for c, value in enumerate(row, 1):
                before = old.cell(r, c)
                if value is None and not before.has_style:
                    continue
                cell = sheet.cell(r, c, value)
                if isinstance(value, str):
                    cell.data_type = "s"        # text must never turn into a formula
                if before.has_style:
                    cell.font, cell.fill, cell.border = copy(before.font), copy(before.fill), copy(before.border)
                    cell.alignment, cell.number_format = copy(before.alignment), before.number_format
        for area in old.merged_cells.ranges:
            sheet.merge_cells(str(area))
    out.properties.creator = "Hush"
    out.save(path)


def scrub(input_path, output_path, detector, locales=None) -> Dict[str, Any]:
    """Find and remove everything private, and describe what was done."""
    book = read(input_path)
    detections = find(book, detector, locales)
    changed = redact(book, detections)
    write(book, output_path)
    columns = [d for d in detections if d["ref"].startswith("column:")]
    return {
        "input": str(input_path), "output": str(output_path), "type": "spreadsheet",
        "rows": sum(max(0, len(t.rows) - 1) for t in book.tables),
        "columns": sum(max((len(r) for r in t.rows), default=0) for t in book.tables),
        "sheets": len(book.tables), "pii_columns": len(columns), "cells_changed": changed,
        "warnings": book.warnings,
        "column_analysis": {
            (d["column"] if len(book.tables) == 1 else f"{d['sheet']} › {d['column']}"):
                {"primary_type": d["entity_type"], "entity_types": d["entity_types"], "cells": d["cells"]}
            for d in columns
        },
    }
