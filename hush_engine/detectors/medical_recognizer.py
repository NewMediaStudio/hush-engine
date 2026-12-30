"""
Medical Entity Recognition using Fast Data Science NER libraries.

Uses lightweight, zero-dependency libraries to detect:
- Diseases and medical conditions (medical-named-entity-recognition)
- Drugs and medications (drug-named-entity-recognition)

License: MIT (both libraries)
"""

import re
import sys
from typing import List, Optional

from presidio_analyzer import AnalysisExplanation, EntityRecognizer, RecognizerResult

# Try to import medical NER libraries
_medical_ner = None
_drug_ner = None
MEDICAL_NER_AVAILABLE = False
DRUG_NER_AVAILABLE = False


def _load_medical_ner():
    """Lazy-load medical NER on first use."""
    global _medical_ner, MEDICAL_NER_AVAILABLE

    if _medical_ner is not None:
        return

    try:
        from medical_named_entity_recognition import find_diseases
        _medical_ner = find_diseases
        MEDICAL_NER_AVAILABLE = True
    except ImportError:
        pass


def _load_drug_ner():
    """Lazy-load drug NER on first use."""
    global _drug_ner, DRUG_NER_AVAILABLE

    if _drug_ner is not None:
        return

    try:
        from drug_named_entity_recognition import find_drugs
        _drug_ner = find_drugs
        DRUG_NER_AVAILABLE = True
    except ImportError:
        pass


_WORD = re.compile(r"\w+(?:['’\-]\w+)*")

# In the libraries' lists, but seldom about someone's health
_EVERYDAY_WORDS = frozenset({
    "shock", "strain", "choking", "drowning", "injury", "injuries", "calculus", "squint", "burns",
    "combined", "sits", "indicators", "caps", "ids", "hand sanitizer", "water", "oxygen", "alcohol",
})


# Common short names the disease list leaves out
_SHORT_NAMES = re.compile(r"\b(?:HIV(?:/AIDS)?|AIDS|COPD|PTSD|ADHD|OCD|IBS|IBD|GERD|ALS|STI|STD|hep [ABC])\b")


def _is_condition(details: dict) -> bool:
    """True for MeSH diseases (C) and mental disorders (F03).

    The disease list also holds MeSH behaviours and social terms, such as
    "insight", "goals" and "parents".
    """
    return any(code.startswith(("C", "F03")) for code in details.get("mesh_tree") or [])


class FastMedicalRecognizer(EntityRecognizer):
    """
    Presidio recognizer using Fast Data Science medical NER libraries.

    Detects:
    - MEDICAL: Diseases, conditions, symptoms, drugs, medications
    """

    ENTITIES = ["MEDICAL"]

    def __init__(
        self,
        supported_language: str = "en",
        supported_entities: Optional[List[str]] = None,
    ):
        supported_entities = supported_entities or self.ENTITIES
        super().__init__(
            supported_entities=supported_entities,
            supported_language=supported_language,
            name="FastMedicalRecognizer",
        )
        # Lazy load on first use
        _load_medical_ner()
        _load_drug_ner()

    def load(self) -> None:
        """Load the NER models."""
        _load_medical_ner()
        _load_drug_ner()

    def analyze(
        self,
        text: str,
        entities: List[str],
        nlp_artifacts=None,
    ) -> List[RecognizerResult]:
        """
        Analyze text for medical entities.

        Args:
            text: Text to analyze
            entities: List of entity types to detect
            nlp_artifacts: Not used

        Returns:
            List of RecognizerResult objects
        """
        results = []

        if not MEDICAL_NER_AVAILABLE and not DRUG_NER_AVAILABLE:
            return results

        # The libraries match whole tokens, so punctuation must not stick to them
        spans = [m.span() for m in _WORD.finditer(text)]
        tokens = [text[a:b] for a, b in spans]

        for finder, kind in ((_medical_ner, "disease"), (_drug_ner, "drug")):
            if finder is None or not tokens:
                continue
            try:
                matches = finder(tokens)
            except Exception as e:
                sys.stderr.write(f"[FastMedicalRecognizer] {kind} lookup failed: {type(e).__name__}\n")
                continue
            for details, first, *_ in matches:
                term = details.get("matching_string") or tokens[first]
                if term.lower() in _EVERYDAY_WORDS or (kind == "disease" and not _is_condition(details)):
                    continue
                if term == "aids":  # "teaching aids", unlike AIDS
                    continue
                # The reported end is unreliable, so count the words that matched
                last = min(first + len(term.split()), len(spans)) - 1
                results.append(RecognizerResult(
                    entity_type="MEDICAL",
                    start=spans[first][0],
                    end=spans[last][1],
                    score=0.9 if last > first else 0.85,
                    analysis_explanation=AnalysisExplanation(
                        recognizer=self.name,
                        original_score=0.85,
                        pattern_name=f"medical_{kind}",
                        pattern=None,
                        validation_result=None,
                    ),
                    recognition_metadata={"recognizer_name": self.name, "medical_type": kind},
                ))

        if _medical_ner is not None:
            results += [RecognizerResult("MEDICAL", m.start(), m.end(), 0.85,
                                         recognition_metadata={"recognizer_name": self.name, "medical_type": "disease"})
                        for m in _SHORT_NAMES.finditer(text)]
        return results

def get_medical_recognizer() -> Optional[FastMedicalRecognizer]:
    """Get a medical recognizer instance if libraries are available."""
    _load_medical_ner()
    _load_drug_ner()
    if MEDICAL_NER_AVAILABLE or DRUG_NER_AVAILABLE:
        return FastMedicalRecognizer()
    return None


def is_medical_ner_available() -> bool:
    """Check if medical NER libraries are available."""
    _load_medical_ner()
    _load_drug_ner()
    return MEDICAL_NER_AVAILABLE or DRUG_NER_AVAILABLE
