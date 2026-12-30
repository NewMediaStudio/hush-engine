"""NLP engine used when neither NLTagger nor a spaCy model is available.

It splits text into words, which Presidio needs for its context words, and
finds no names itself. Presidio's own fallback would download a spaCy model.
"""

import re

from .nltagger_engine import NLDoc, NLTaggerNlpEngine, NLToken, _get_presidio_types


class BasicNlpEngine(NLTaggerNlpEngine):
    engine_name = "basic"

    def load(self) -> None:
        self._loaded = True

    def process_text(self, text: str, language: str):
        tokens = [NLToken(m.group(), m.group().lower(), m.start(), index=i)
                  for i, m in enumerate(re.finditer(r"\w+|[^\w\s]", text))]
        _, artifacts = _get_presidio_types()
        return artifacts(
            entities=[], tokens=NLDoc(text, tokens, []), tokens_indices=[t.idx for t in tokens],
            lemmas=[t.lemma_ for t in tokens], nlp_engine=self, language=language, scores=None,
        )
