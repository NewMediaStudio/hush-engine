"""Save a redacted copy of a file, and describe it without repeating what was private.

Everything returned or raised here may be shown to an AI assistant, so it holds
categories, counts and places, never the private values themselves.
"""

import os
from collections import Counter
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, List, Tuple

TEXT_FILES = {".txt", ".md", ".log"}
SUPPORTED = sorted(TEXT_FILES | {".pdf", ".png", ".jpg", ".jpeg", ".heic", ".heif", ".csv", ".xlsx"})

_lock = Lock()      # one file at a time: the detector is shared
_router = None


class CannotRedact(ValueError):
    """A problem whose message is safe to show."""


def _get_router():
    """The file router, set to look for every category at its standard threshold.

    Switches and thresholds saved in Hushbee are for a person who reviews the
    result. Nobody reviews this, so they are ignored here, in memory only.
    """
    global _router
    if _router is None:
        from .detection_config import DetectionConfig, get_config
        from .ui.file_router import FileRouter
        standard = DetectionConfig._defaults()
        get_config().config.update({k: standard[k] for k in ("thresholds", "enabled_entities")})
        _router = FileRouter()
    return _router


def merge_spans(spans: Iterable[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
    """Join overlapping (start, end, category) spans; the widest one names the result."""
    merged: List[List[Any]] = []
    for start, end, kind in sorted(spans, key=lambda s: (s[0], -s[1])):
        if merged and start < merged[-1][1]:
            last = merged[-1]
            if end - start > last[3]:
                last[2], last[3] = kind, end - start
            last[1] = max(last[1], end)
        else:
            merged.append([start, end, kind, end - start])
    return [(start, end, kind) for start, end, kind, _ in merged]


def _find_in_text(text: str) -> List[Tuple[int, int, str]]:
    router = _get_router()
    locales = router.get_user_locales()
    found = router.detector.analyze_text(text, locales=locales, auto_detect_locale=locales is None)
    return merge_spans((e.start, e.end, e.entity_type) for e in found)


def replace_spans(text: str, spans: Iterable[Tuple[int, int, str]]) -> str:
    """Put a label such as [PERSON] in place of each span. Spans must be merged."""
    parts, position = [], 0
    for start, end, kind in spans:
        parts += [text[position:start], f"[{kind}]"]
        position = end
    return "".join(parts) + text[position:]


def _source(path: str) -> Path:
    source = Path(path).expanduser()
    if not source.is_absolute():
        raise CannotRedact("Give the full path of the file, starting with / or ~.")
    if not source.is_file():
        raise CannotRedact("There is no file at that path.")
    if source.suffix.lower() not in SUPPORTED:
        raise CannotRedact(f"This file type is not supported. Supported: {', '.join(SUPPORTED)}")
    return source


def _read_text(source: Path) -> str:
    try:
        return source.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise CannotRedact("This text file is not UTF-8. Save it as UTF-8 and try again.") from None


def _detect(source: Path) -> List[Dict[str, Any]]:
    router = _get_router()
    # The engine carries on without these three when their Apple library is missing. Here that must be an error.
    _ = router.face_detector, router.qr_detector, router.barcode_detector
    result = router.detect(str(source))
    return result if isinstance(result, list) else result["detections"]


def _summary(found: Iterable[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """Counts per category and place, from (category, place) pairs."""
    return [{"category": kind, "where": where, "count": n} for (kind, where), n in Counter(found).items()]


def _places(source: Path, detections: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Where each detection is. Column and sheet names can be private, so those are numbered."""
    places = []
    for d in detections:
        if "ref" in d:
            kind, sheet, *column = d["ref"].split(":")
            where = f"sheet {int(sheet) + 1}" + (f", column {int(column[0]) + 1}" if kind == "column" else ", name")
            places += [(entity_type, where) for entity_type in d["entity_types"]]
        else:
            places.append((d["entity_type"], f"page {d['page']}" if "page" in d else "image"))
    return places


def _text_places(text: str, spans) -> List[Tuple[str, str]]:
    return [(kind, f"line {text.count(chr(10), 0, start) + 1}") for start, _, kind in spans]


def _new_file(source: Path) -> Path:
    """Reserve a name next to the original. Never overwrites a file."""
    for n in range(1, 1000):
        copy = source.with_name(f"{source.stem} (redacted{'' if n == 1 else f' {n}'}){source.suffix}")
        try:
            os.close(os.open(copy, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            return copy
        except FileExistsError:
            continue
    raise CannotRedact("There are too many redacted copies of this file already.")


def _safely(work, source: str) -> Dict[str, Any]:
    """Run `work`, letting only messages that are safe to show out.

    Errors from file libraries can quote the file, so only their type is given.
    """
    problem = ""
    with _lock:
        try:
            return work(_source(source))
        except CannotRedact as e:
            problem = str(e)
        except Exception as e:
            problem = f"The file could not be checked ({type(e).__name__}), so nothing was saved."
    raise CannotRedact(problem)     # outside the handler: the original error must not travel along


def find_private(path: str) -> Dict[str, Any]:
    """Which categories of private information a file has, and where."""
    def work(source: Path) -> Dict[str, Any]:
        if source.suffix.lower() in TEXT_FILES:
            text = _read_text(source)
            return {"found": _summary(_text_places(text, _find_in_text(text)))}
        return {"found": _summary(_places(source, _detect(source)))}
    return _safely(work, path)


def redact_file(path: str) -> Dict[str, Any]:
    """Save a redacted copy next to the file. The original is not changed."""
    def work(source: Path) -> Dict[str, Any]:
        is_text = source.suffix.lower() in TEXT_FILES
        if is_text:
            text = _read_text(source)
            spans = _find_in_text(text)
            redacted, places = replace_spans(text, spans), _text_places(text, spans)
        else:
            detections = _detect(source)
            places = _places(source, detections)
        copy = _new_file(source)
        try:
            if is_text:
                copy.write_bytes(redacted.encode("utf-8"))
            else:
                router = _get_router()
                save = {"image": router.save_scrubbed_image, "pdf": router.save_scrubbed_pdf,
                        "spreadsheet": router.save_scrubbed_spreadsheet}[router.detect_file_type(str(source))]
                save(str(source), str(copy), detections, list(range(len(detections))))
        except BaseException:
            copy.unlink(missing_ok=True)
            raise
        return {"redacted_copy": str(copy), "removed": _summary(places)}
    return _safely(work, path)
