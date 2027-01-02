"""Numbers after words that no list knows, and ordinary codes that stay readable. All values are invented."""

import pytest

from hush_engine.detectors import PIIDetector

AROUND = {
    "pt": "Esta mensagem foi escrita pela equipe e não precisa de resposta para nós. ",
    "es": "Este mensaje lo ha escrito el equipo y no hace falta que nos contesten. ",
    "fr": "Ce message est écrit par notre équipe et il ne faut pas nous répondre. ",
    "de": "Diese Nachricht wurde von unserem Team geschrieben und muss nicht beantwortet werden. ",
    "nl": "Dit bericht is geschreven door het team en het hoeft niet terug naar ons. ",
    "ru": "Это сообщение написано сотрудником, отвечать на него не нужно. ",
    "ar": "كتب الفريق هذه الرسالة ولا حاجة للرد عليها. ",
    "zh": "本消息由工作人员填写，无需回复。",
}


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


@pytest.mark.parametrize("code, sentence, value", [
    ("pt", "O trambolho KV-613821-7 sumiu.", "KV-613821-7"),
    ("pt", "\n- Xarelo: 61382\n", "61382"),
    ("pt", "A médica (CRM/CE 61.382) atendeu.", "61.382"),
    ("es", "El cachivache 2031/613821 sigue abierto.", "2031/613821"),
    ("fr", "Le bidule 6138217 est toujours ouvert.", "6138217"),
    ("de", "Der Dingsbums QX-2031-61382 ist noch offen.", "QX-2031-61382"),
    ("nl", "Het dingetje 4821-7 staat nog open.", "4821-7"),
    ("ru", "Штуковина 61 38 613821 всё ещё открыта.", "61 38 613821"),
    ("ru", "Штуковина: 6138 № 613821\n", "613821"),
    ("ar", "الشيء QX6138217 ما زال مفتوحا.", "QX6138217"),
    ("zh", "那个东西QX-613821还没关闭。", "QX-613821"),
    ("ar", "وصل الغرض ع-61382 أمس.", "ع-61382"),
    ("ar", "وصل الغرض ٦١٣٨/ق/٢٠٣١ أمس.", "٦١٣٨/ق/٢٠٣١"),
    ("ar", "وصل الغرض سجل613821 أمس.", "613821"),
    ("zh", "他用wangxiaolan登录了系统。", "wangxiaolan"),
    ("zh", "微信加我rkolvani，谢谢。", "rkolvani"),
    ("zh", "、rkolvani61、", "rkolvani61"),
    ("zh", "她的账号叫rkolvani_61。", "rkolvani_61"),
    ("nl", "Het profiel van rkolvani61 is geblokkeerd.", "rkolvani61"),
])
def test_found_by_shape_and_place(detector, code, sentence, value):
    text = AROUND[code] + sentence
    start = text.index(value)
    hidden = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
    assert all(i in hidden for i in range(start, start + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("code, sentence", [
    ("pt", "Veja a página 1482 do manual e a norma NBR 15287."),
    ("pt", "Foram vendidas 61382 unidades, segundo a Lei nº 13.709."),
    ("es", "El modelo XR-61382 y la versión 14.3.6138 ya están aquí."),
    ("es", "Según el Reglamento (UE) 2016/679 y la Ley 3/2018."),
    ("fr", "L'imprimante LX-61382 est en panne, voir la page 1482."),
    ("de", "Laut ISO 27001 und Seite 1482 hat die Stadt 61382 Einwohner."),
    ("nl", "Er kwamen 61382 bezoekers en de score is 42/100."),
    ("ru", "По ГОСТ 61382 и на странице 1482, продано 61382 штук."),
    ("ar", "انظر الصفحة 1482 وفق المعيار ISO 27001."),
    ("ar", "صدر في ٢٣/٠٨/١٤٤٥هـ وفي عام ٢٠٣١م."),
    ("zh", "正常范围0.8-1.8，第2031-2学期。"),
    ("zh", "请看第1482页，共有61821人参加，型号XR-61382。"),
])
def test_ordinary_codes_stay_readable(detector, code, sentence):
    text = AROUND[code] + sentence
    found = [(e.entity_type, e.pattern_name, e.text) for e in detector.analyze_text(text)
             if e.entity_type not in ("DATE_TIME", "FINANCIAL") and any(c.isdigit() for c in e.text)]
    assert not found


def test_english_is_left_to_the_other_rules():
    from hush_engine.detectors.numbers_by_place import numbers_by_place
    assert numbers_by_place("The thing KV-613821-7 is still open and we have not heard from the team.") == []


@pytest.mark.parametrize("word", ["nginx", "kubectl", "shenzhen", "wechat", "sha256", "base64"])
def test_programs_and_cities_are_no_user_names(detector, word):
    text = AROUND["zh"] + f"我们用{word}处理，{word}很好。"
    assert word in "".join(c for i, c in enumerate(text) if not any(e.start <= i < e.end for e in detector.analyze_text(text)))
