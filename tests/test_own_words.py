"""Documents in Spanish, Portuguese, French, Italian, German and Dutch, and national numbers. All values are invented."""

import pytest

from hush_engine.detectors import PIIDetector
from hush_engine.detectors.own_words import language_of


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def shown(detector, text, value):
    covered = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    at = text.index(value)
    return "".join(text[i] for i in range(at, at + len(value)) if i not in covered and text[i].isalnum())


DOCUMENTS = {
    "es": ("La paciente, Dra. Marisol Quintanar Vela, vive en Calle del Membrillo 61, 3.º B, 28015 Madrid con su hijo Iker. Nació el 9 de mayo de 1971 y su DNI es 48.217.733-K. "
           "El empleado 6138 habló con ella sobre el expediente MP/JAL/2023/06138.",
           ["Dra. Marisol Quintanar Vela", "Calle del Membrillo 61, 3.º B, 28015 Madrid", "Iker", "9 de mayo de 1971", "48.217.733-K", "6138", "MP/JAL/2023/06138"]),
    "pt": ("A utente Dr.ª Benedita Lacerda Pimentel mora na Rua das Amoreiras, n.º 61, 3.º Dto., 1200-613 Lisboa com o filho Tomé. Data de nascimento: 9 de maio de 1971. "
           "Cartão de cidadão: 48217733 9 ZZ4. Ela também tem a conta corrente: 61382-7.",
           ["Dr.ª Benedita Lacerda Pimentel", "Rua das Amoreiras, n.º 61, 3.º Dto., 1200-613 Lisboa", "Tomé", "9 de maio de 1971", "48217733 9 ZZ4", "61382-7"]),
    "fr": ("Me Clothilde Vasseur a écrit à la cliente, qui habite au 61, boulevard des Tilleuls, app. 12, Montréal (Québec) H9Z 7T1 avec son fils Anatole. Date de naissance : 9 mai 1971. "
           "Elle demande qu'on l'appelle « Nono » et vous pouvez nous joindre au 514-555-0148, poste 6138.",
           ["Me Clothilde Vasseur", "61, boulevard des Tilleuls, app. 12, Montréal (Québec) H9Z 7T1", "Anatole", "9 mai 1971", "Nono", "514-555-0148, poste 6138"]),
    "it": ("La signora Ginevra Bellandi abita in Via dei Tigli 61, 40123 Bologna (BO) con il figlio Ettore. È nata il 9 maggio 1971 e il suo codice fiscale è BLLGVR71E49A944K. "
           "Il soggetto Bellandi,Ettore non è stato trovato nel fascicolo 1138/2023 RGNR.",
           ["Ginevra Bellandi", "Via dei Tigli 61, 40123 Bologna (BO)", "Ettore", "9 maggio 1971", "BLLGVR71E49A944K", "Bellandi,Ettore", "1138/2023 RGNR"]),
    "de": ("Frau Dr. med. Annegret Holzapfel wohnt in der Lindenstraße 61a, 68163 Mannheim mit ihrem Sohn Jasper. Sie ist geboren am 9. Mai 1971 und hat die Personalnummer BW-6138. "
           "Das Verfahren wird unter dem Aktenzeichen 138 Js 6138/23 geführt.",
           ["Dr. med. Annegret Holzapfel", "Lindenstraße 61a, 68163 Mannheim", "Jasper", "9. Mai 1971", "BW-6138", "138 Js 6138/23"]),
    "nl": ("De stukken zijn verzonden naar mw. A.R. van Dijkhuizen, woonachtig te Lindengracht 61, 1015 KH Amsterdam, en haar zoon Sjoerd. Geboortedatum: 9 mei 1971. "
           "Het dossier is ook bekeken door de medewerker 61382.",
           ["mw. A.R. van Dijkhuizen", "Lindengracht 61, 1015 KH Amsterdam", "Sjoerd", "9 mei 1971", "61382"]),
}
CLEAN = {
    "es": "El Consejo de Administración aprobó el Presupuesto para la nueva Planta. La Dirección de Recursos Humanos publicará el Plan de Formación en otoño.",
    "pt": "O Conselho de Administração aprovou o Orçamento para a nova Fábrica. A Direção de Recursos Humanos vai publicar o Plano de Formação no outono.",
    "fr": "Le Conseil d'Administration a approuvé le Budget pour la nouvelle Usine. La Direction des Ressources Humaines publiera le Plan de Formation en automne.",
    "it": "Il Consiglio di Amministrazione ha approvato il Bilancio per il nuovo Stabilimento. La Direzione del Personale pubblicherà il Piano di Formazione in autunno.",
    "de": "Der Aufsichtsrat hat den Haushalt für das neue Werk genehmigt. Die Personalabteilung wird den Schulungsplan im Herbst veröffentlichen. Die Kosten für Strom und Heizung sind gestiegen.",
    "nl": "De Raad van Bestuur heeft de Begroting voor de nieuwe Fabriek goedgekeurd. De afdeling Personeelszaken zal het Opleidingsplan in het najaar publiceren.",
}


@pytest.mark.parametrize("code", DOCUMENTS)
def test_private_values_are_hidden(detector, code):
    text, values = DOCUMENTS[code]
    assert language_of(text).code == code
    assert {v: left for v in values if (left := shown(detector, text, v))} == {}


def test_a_surname_that_is_also_a_word(detector):
    text = "Herr Winter hat angerufen und möchte wissen, ob die Rechnung schon bezahlt ist. Der Winter war kalt."
    assert shown(detector, text, "Winter") == ""


@pytest.mark.parametrize("code", CLEAN)
def test_ordinary_text_stays_readable(detector, code):
    assert [e.text for e in detector.analyze_text(CLEAN[code])] == []


@pytest.mark.parametrize("text", [
    "Please send the report to para@example.com and do no harm as agreed.",
    "We met Van der Berg in Den Haag and talked about La Paz and Los Angeles, con or pro.",
])
def test_english_is_no_other_language(text):
    assert language_of(text) is None


@pytest.mark.parametrize("text, value", [
    ("姓名: 王丽, 身份证号码如310115197805091238应在文件中", "310115197805091238"),
    ("我的護照號碼是E61382177，明年到期", "E61382177"),
    ("주민등록번호: 710509-2613821", "710509-2613821"),
    ("個人番号: 6138 2177 3361", "6138 2177 3361"),
    ("паспорт серия 61 38, номер 217733, выдан в Москве", "61 38, номер 217733"),
    ("СНИЛС: 613-821-773 36", "613-821-773 36"),
    ("رقم الهوية الوطنية: 1061382177", "1061382177"),
    ("رقم الهوية: ١٠٦١٣٨٢١٧٧", "١٠٦١٣٨٢١٧٧"),
    ("आधार नंबर: 6138 2177 3361", "6138 2177 3361"),
    ("Полис ОСАГО № РРР 0613821773 выдан", "РРР 0613821773"),
    ("Номер дела: КРД-2023-06138", "КРД-2023-06138"),
    ("табельный номер 61382", "61382"),
    ("رقم القضية: ٦١٣٨/٢٠٢٣", "٦١٣٨/٢٠٢٣"),
    ("案件編號113年度訴字第6138號已結", "113年度訴字第6138號"),
    ("工号061382为您服务", "061382"),
    ("사건번호: 2023가합61382", "2023가합61382"),
    ("社員番号は061382です", "061382"),
    ("कर्मचारी संख्या 61382 है", "61382"),
    ("電話：(02) 6138-2177 分機 613", "(02) 6138-2177 分機 613"),
    ("CNPJ 61.382.177/0001-33", "61.382.177/0001-33"),
    ("RFC: QUVM710509HD3", "QUVM710509HD3"),
])
def test_national_numbers(detector, text, value):
    assert shown(detector, text, value) == ""


@pytest.mark.parametrize("sentence, value", [
    ("O carro placa RKT 4817 bateu ontem e a seguradora já foi avisada.", "RKT 4817"),
    ("O médico, CRM 61382/CE, também atendeu a paciente que não veio ontem.", "61382/CE"),
    ("Não recebi nada ainda, e o chamado 613821 foi fechado sem resposta.", "613821"),
    ("Você não precisa vir, me liga no 85 6138-2177 depois das seis.", "85 6138-2177"),
    ("Moro na Vila Rosa, 32, Centro, 61382-177 Lagoa Alta / CE e não recebo nada.", "Vila Rosa, 32, Centro, 61382-177 Lagoa Alta / CE"),
    ("De klant heeft ook een kenteken: 61-RKT-8 en dat is niet van haar.", "61-RKT-8"),
    ("Uw melding 2031/61382 is ontvangen en wordt door ons bekeken.", "2031/61382"),
    ("Esta tarjeta ya no funciona porque es una HID Card 61382 y también la otra.", "HID Card 61382"),
])
def test_values_inside_sentences(detector, sentence, value):
    assert shown(detector, sentence, value) == ""


@pytest.mark.parametrize("text", [
    "O pedido tem 15000 unidades e a conta fecha em 2024, mas não há pressa para nós.",
    "De bestelling van 12000 stuks is ook niet op tijd en het contract loopt tot 2026.",
])
def test_quantities_stay_readable(detector, text):
    assert all(e.entity_type in ("DATE_TIME", "FINANCIAL") for e in detector.analyze_text(text))


@pytest.mark.parametrize("text", [
    "В деле 250 страниц, договор на 3 года. Сотрудников: 1250, заявок 5400 за месяц.",
    "عدد الموظفين 1250 وعدد الطلبات 5400 في الشهر",
    "公司有员工1250人，订单5400件。",
    "社員は1250名で、注文は5400件です。",
    "직원 1250명, 주문 5400건입니다.",
    "कर्मचारी 1250 हैं, ग्राहक 5400 हैं",
])
def test_amounts_are_no_numbers_of_people(detector, text):
    assert [e.text for e in detector.analyze_text(text)] == []


@pytest.mark.parametrize("text, value", [
    ("Mail j..veld@lindeplein.example.org today", "j..veld@lindeplein.example.org"),
    ("Mail j.veld[at]lindeplein(dot)org today", "j.veld[at]lindeplein(dot)org"),
    ("Mail j.veld@lindeplein today", "j.veld@lindeplein"),
])
def test_emails_with_mistakes(detector, text, value):
    assert shown(detector, text, value) == ""


@pytest.mark.parametrize("text", ["Run npm install react@latest and log in to root@server", "Use node@18.2.0 here"])
def test_package_versions_are_no_emails(detector, text):
    assert all(e.entity_type != "EMAIL_ADDRESS" for e in detector.analyze_text(text))


def test_a_clock_in_brackets_is_no_network_address(detector):
    assert all(e.entity_type != "IP_ADDRESS" for e in detector.analyze_text("[14:22:10] Agent: hello\n[14:23:18] Client: hi"))


@pytest.mark.parametrize("code", DOCUMENTS)
def test_the_english_word_model_stays_out(detector, code):
    found = detector.analyze_text(DOCUMENTS[code][0]) + detector.analyze_text("Заказ 613821 отправлен Раисе, 사건번호 2023가합61382. ")
    assert all((e.recognition_metadata or {}).get("recognizer_name") != "WordModel" for e in found)
