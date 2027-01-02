"""Nicknames, badges and staff numbers after a label in fourteen languages. All values are invented."""

import pytest

from hush_engine.detectors.pii_detector import PIIDetector

NICKNAMES = {
    "es": ("Nombre preferido|Apodo|Mote", "Chispa"), "pt": ("Nome preferido|Alcunha|Como prefere ser chamada", "Nanda"), "it": ("Soprannome|Nome preferito|Preferisce essere chiamato", "Ciccio"),
    "fr": ("Prénom usuel|Surnom|Se fait appeler", "Titou"), "de": ("Spitzname|Rufname|Wird genannt", "Kalle"), "nl": ("Aanspreeknaam|Voorkeursnaam|Wordt genoemd", "Puck"), "ru": ("Прозвище|Псевдоним|Кличка", "Рыжик"),
    "ar": ("الكنية|الاسم المستعار|اللقب المفضل", "أبو فهد"), "hi": ("उपनाम|घर का नाम|बुलाने का नाम", "गुड्डू"), "zh": ("綽號|昵称|偏好稱呼|外号", "豆豆"), "ja": ("ニックネーム|希望する呼び名|あだ名", "ぴよ"), "ko": ("별명|애칭|선호명", "콩이"),
}
CODES = {
    "es": "Número de credencial|Gafete|Tarjeta de acceso", "pt": "Crachá|Cartão de acesso|Número de funcionário", "it": "Tesserino|Tessera di accesso|Codice dipendente", "fr": "Carte d'accès|Identifiant salarié|Numéro de badge",
    "de": "Zutrittskarte|Dienstausweis|Ausweisnummer", "nl": "Toegangspas|Medewerkersnummer|Badgenummer", "ru": "Номер пропуска|Карта доступа|Табельный номер", "ar": "رقم الشارة|بطاقة الدخول|الرقم الوظيفي", "hi": "बैज संख्या|पहचान पत्र संख्या|कर्मचारी कोड",
    "zh": "門禁卡號|识别证号|工牌号", "ja": "入館証番号|社員証番号|職員番号", "ko": "출입증 번호|보안카드 번호|직원번호",
}
FORMS = ("{}: {}\n", '{{"{}": "{}", "n": 1}}', "- **{}**: {}\n", "| {} | {} |\n")


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text):
    shown = list(text)
    for e in detector.analyze_text(text):
        shown[e.start:e.end] = "_" * (e.end - e.start)
    return "".join(shown)


@pytest.mark.parametrize("label, value", [(x, v) for labels, v in NICKNAMES.values() for x in labels.split("|")]
                         + [(x, v) for labels in CODES.values() for x in labels.split("|") for v in ("40718", "AC-7710")] + [("رقم البطاقة", "٤٠٧١٨")])
def test_value_after_a_label(detector, label, value):
    for form in FORMS:
        text = form.format(label, value)
        assert value not in text or not any(c.isalnum() for c in hidden(detector, text)[text.rindex(value):][:len(value)]), text


@pytest.mark.parametrize("text, values", [
    ("Nombre,Apodo,Área\nRamón Ortiz,Moncho,Ventas\nLucía Peña,Lula,Compras", ["Moncho", "Lula"]),
    ("姓名,門禁卡號,部門\n陳怡君,40718,會計\n林志明,40719,採購", ["40718", "40719"]),
    ("이름|별명|출입증 번호\n박가온|콩이|40718\n최슬기|해피|40719", ["콩이", "해피", "40718", "40719"]),
    ("الاسم,الرقم الوظيفي,القسم\nسعاد البدوي,٧٧١٢٠,المخزن", ["٧٧١٢٠"]),
    ("Name;Spitzname;Dienstausweis\nFriederike Kehl;Fritzi;WK-7781", ["Fritzi", "WK-7781"]),
    ("Ich heiße Friederike, aber alle nennen mich Fritzi.", ["Fritzi"]), ("Me llamo Ramón pero me dicen Moncho.", ["Moncho"]), ("Je m'appelle Théodore, appelez-moi Théo.", ["Théo"]),
    ("Ik heet Wilhelmina, maar noem me Willy.", ["Willy"]), ("大家都叫我豆豆就好。", ["豆豆"]), ("ぴよと呼んでください。", ["ぴよ"]), ("콩이라고 불러 주세요.", ["콩이"]), ("출입증 40718번이 분실되었습니다.", ["40718"]),
])
def test_columns_and_sentences(detector, text, values):
    for value in values:
        assert not any(c.isalnum() for c in hidden(detector, text)[text.index(value):][:len(value)]), value


@pytest.mark.parametrize("text", [
    "The badge 2024 edition is sold out.", "Badge: 2024 winners", "Ein Ausweis 2031 ist nicht geplant.", "Matricola 2024 per i corsi.", "工号 2024 年起改为六位。", "Apodo: sí",
    "项目,工号要求,数量\n螺丝,无,300", "叫我怎么办才好。", "Nennen Sie mir bitte einen Termin.", "Me dicen que el pedido llega mañana.", "사람들은 그것을 기적이라고 불렀다.", "On m'appelle souvent pour des renseignements.",
    "Alcunha: nenhuma", "Spitzname: keiner", "Surnom : aucun", "Bijnaam: geen", "Soprannome: nessuno", "Прозвище: нет", "昵称：无", "あだ名：なし", "애칭: 없음", "الكنية: لا يوجد", "Nombre preferido: No indicado",
    "El apodo del proyecto cambió en 2031.", "Der Ausweis ist 10 Jahre gültig.", "Le badge doit rester visible.", "門禁卡請放在櫃台。", "출입증을 꼭 지참해 주세요.", "Пропуск нужно показать на входе.", "Il tesserino va esibito all'ingresso.",
    "O crachá é obrigatório.", "De toegangspas is persoonlijk.", "يجب إبراز بطاقة الدخول عند الباب.", "社員証を忘れないでください。", "昵称和头像可以随时修改。",
])
def test_an_empty_field_or_a_sentence_about_badges_stays_readable(detector, text):
    assert hidden(detector, text) == text
