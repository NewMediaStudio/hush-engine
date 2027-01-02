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


# Last names that are ordinary words as well: a greeting, a name field, a sentence, thanks, the end of a letter
LAST_NAMES = {
    "es": ("Lucía Portero", "Ramiro Calle", ["Hola {}, tenemos el paquete para ti.", "Nombre: {}\nDepartamento: Ventas\nObservaciones: ninguna", "Hay que llamar a {} porque la reunión es el lunes.", "Gracias, {}. Hasta mañana.", "La factura ya está.\n\nUn saludo,\n{}"]),
    "pt": ("Inês Casa", "Thiago Porteiro", ["Olá {}, temos a encomenda para você.", "Nome: {}\nDepartamento: Vendas\nNotas: nada", "É preciso ligar para {} porque a reunião é na segunda.", "Obrigado, {}! Até amanhã.", "A fatura está pronta.\n\nCumprimentos,\n{}"]),
    "fr": ("Odile Ville", "Thierry Gardien", ["Bonjour {}, nous avons le colis pour vous.", "Nom : {}\nService : Ventes\nRemarque : rien", "Il faut appeler {} parce que la réunion est lundi.", "Merci, {} ! À demain.", "La facture est là.\n\nCordialement,\n{}"]),
    "it": ("Chiara Casa", "Gianluca Portiere", ["Ciao {}, abbiamo il pacco per te.", "Nome: {}\nReparto: Vendite\nNote: niente", "Bisogna chiamare {} perché la riunione è lunedì.", "Grazie, {}! A domani.", "La fattura è pronta.\n\nCordiali saluti,\n{}"]),
    "de": ("Anke Richter", "Jürgen Schüler", ["Hallo {}, wir haben das Paket für dich.", "Name: {}\nAbteilung: Buchhaltung\nBemerkung: keine", "Bitte {} anrufen, der Termin am Montag ist noch offen.", "Danke, {}! Bis morgen.", "Die Rechnung ist da.\n\nViele Grüße\n{}"]),
    "nl": ("Marijke Buurman", "Joost Broer", ["Hallo {}, wij hebben het pakket voor je.", "Naam: {}\nAfdeling: Verkoop\nOpmerking: geen", "Je moet {} bellen, want de vergadering is maandag.", "Bedankt, {}! Tot morgen.", "De rekening is er.\n\nGroeten,\n{}"]),
}


@pytest.mark.parametrize("name, text", [(name, text) for *names, texts in LAST_NAMES.values() for name in names for text in texts])
def test_a_last_name_that_is_a_word_stays_hidden(detector, name, text):
    out = hidden(detector, text.format(name))
    at = text.index("{}")
    assert not any(c.isalnum() for c in out[at:at + len(name)]), out


@pytest.mark.parametrize("text, name", [("Nom : Ville", "Ville"), ("Olá Casa, temos a encomenda para você.", "Casa"), ("Olá Porteiro, temos a encomenda para você.", "Porteiro")])
def test_a_last_name_alone_is_not_cut(detector, text, name):
    at = text.index(name)
    assert not any(c.isalnum() for c in hidden(detector, text)[at:at + len(name)])
