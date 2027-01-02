"""Short Spanish, French, German, Dutch, Italian and Portuguese texts are not read as English. All names are invented."""

import pytest

from hush_engine.detectors.pii_detector import PIIDetector
from hush_engine.detectors.short_texts import short_language


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text):
    shown = list(text)
    for e in detector.analyze_text(text):
        shown[e.start:e.end] = "_" * (e.end - e.start)
    return "".join(shown)


@pytest.mark.parametrize("code, text", [
    ("es", "Hola, ¿puedes llamar a la abuela hoy?"), ("es", "Nombre: Lucía Peña\nTeléfono: 600 123 412"), ("pt", "Olá, você pode ligar para a avó hoje?"), ("pt", "Nome: Ana Pereira\nEndereço: Rua das Flores 12"),
    ("fr", "Salut, tu peux appeler mamie ce soir ?"), ("fr", "Prénom : Luc\nAdresse : 12 rue des Lilas"), ("it", "Ciao, puoi chiamare la nonna oggi?"), ("it", "Cognome: Rinaldi\nIndirizzo: via Verdi 12"),
    ("de", "Hallo, kannst du heute Oma anrufen?"), ("de", "Vorname: Klaus\nGeburtsdatum: 05.03.1981"), ("nl", "Hoi, kun je oma vandaag bellen?"), ("nl", "Achternaam: Bakker\nGeboortedatum: 05-03-1981"),
])
def test_language_of_a_short_text(code, text):
    assert short_language(text) == code


@pytest.mark.parametrize("text", [
    "Please call Maria de la Cruz about the order.", "Hans and Greta met Señor Ortiz at the Café du Monde.", "Name: Luc Moreau\nPhone: 416 555 0182", "Van der Berg, Jan", "He is a resident of Van Buren County.",
    "Status: active", "Las Vegas to Los Angeles", "Der Spiegel reported it on Monday.", "", "12345", "Добрый день", "안녕하세요",
])
def test_english_and_too_little_text_get_no_language(text):
    assert short_language(text) is None


@pytest.mark.parametrize("text, names, words", [
    ("Il maresciallo Santoro ha sentito la testimone Ilaria Bonfanti.", ["Santoro", "Ilaria Bonfanti"], ["maresciallo", "sentito", "testimone"]),
    ("Le brigadier Marchetti a vu le témoin près de la gare.", ["Marchetti"], ["brigadier", "témoin", "gare"]),
    ("Wijkagent Hamstra sprak met de getuige bij de balie.", ["Hamstra"], ["sprak", "getuige", "balie"]),
    ("Hoi Sjoerd, kun je Fenna vandaag even bellen?", ["Sjoerd", "Fenna"], ["Hoi", "vandaag", "bellen"]),
    ("Salut Anouk, tu peux prévenir Loïc ce soir ?", ["Anouk", "Loïc"], ["Salut", "prévenir"]),
    ("Ciao Nives, puoi chiamare Ettore domani?", ["Nives", "Ettore"], ["chiamare", "domani"]),
])
def test_names_go_and_the_words_around_them_stay(detector, text, names, words):
    out = hidden(detector, text)
    for name in names:
        at = text.index(name)
        assert not any(c.isalnum() for c in out[at:at + len(name)]), out
    assert [w for w in words if w not in out] == [], out
