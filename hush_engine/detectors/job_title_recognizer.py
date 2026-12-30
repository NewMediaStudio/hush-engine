"""Job titles, using the word list from the optional find-job-titles package.

Only the list is read. The package's own matcher crashes on Python 3.7 and
later, and needs two compiled dependencies that a lookup does not.
"""

import gzip
import importlib.util
import re
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, List

from presidio_analyzer import EntityRecognizer, RecognizerResult

_WORD = re.compile(r"\w+(?:['’\-/]\w+)*")
_LABEL = re.compile(
    r"\b(?:job\s+title|title|position|occupation|profession|role|employed\s+as|works?\s+as|worked\s+(?:here\s+)?as)"
    r"\s*[:\-]?\s*(?:an?\s+|the\s+)?$", re.IGNORECASE)
_FIELD = re.compile(
    r"\b(?:job\s+title|position(?:\s+held)?|occupation|profession)[ \t]*:[ \t]*([A-Za-z][A-Za-z ,&/\-]{2,50}?)(?=[ \t]*(?:$|[\t|;.]| {3}))",
    re.IGNORECASE | re.MULTILINE)
_LONGEST = 7


def _list_path() -> Path:
    spec = importlib.util.find_spec("find_job_titles")
    if spec is None or not spec.submodule_search_locations:
        return Path("/nonexistent")
    return Path(next(iter(spec.submodule_search_locations))) / "data/titles_combined.txt.gz"


def is_job_title_list_available() -> bool:
    return _list_path().is_file()


@lru_cache(maxsize=1)
def _titles() -> FrozenSet[str]:
    with gzip.open(_list_path(), "rt", encoding="utf-8") as f:
        return frozenset(" ".join(_WORD.findall(line.lower())) for line in f)


class JobTitleRecognizer(EntityRecognizer):
    """Finds listed titles after a label ("Position: paralegal"), or written as a
    title of two or more capitalised words ("Senior Accountant")."""

    def __init__(self):
        super().__init__(supported_entities=["JOB_TITLE"], supported_language="en", name="JobTitleRecognizer")

    def load(self) -> None:
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        if "JOB_TITLE" not in entities:
            return []
        titles, words, results, i = _titles(), list(_WORD.finditer(text)), [], 0
        while i < len(words):
            for n in range(min(_LONGEST, len(words) - i), 0, -1):
                start, end = words[i].start(), words[i + n - 1].end()
                phrase = text[start:end]
                if "\n" in phrase or " ".join(w.group().lower() for w in words[i:i + n]) not in titles:
                    continue
                labelled = _LABEL.search(text[max(0, start - 40):start])
                capitalised = n > 1 and all(w.group()[0].isupper() or w.group() in ("of", "and", "for") for w in words[i:i + n])
                if labelled or capitalised:
                    results.append(RecognizerResult(
                        "JOB_TITLE", start, end, 0.85, recognition_metadata={"recognizer_name": self.name}))
                    i += n - 1
                    break
            i += 1
        # A field that asks for the job names one, listed or not
        for m in _FIELD.finditer(text):
            results.append(RecognizerResult(
                "JOB_TITLE", m.start(1), m.end(1), 0.85, recognition_metadata={"recognizer_name": self.name}))
        return results
