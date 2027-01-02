"""What stands after a label for a nickname, a badge or a staff number, in fourteen languages.

"Spitzname: Kalle", "門禁卡號：AC-7710", "Número de gafete: 40718". The value is told by its label alone, so the
name may be any word, and the number needs three digits and nothing else. All labels were written by hand.
"""

import re
from typing import Iterator, List

from .names_abroad import _cells as cells
from .structured import Match

_NICKNAME = (
    # Spanish, Portuguese, Italian, French
    r"nombre (?:preferido|social)|apodo|mote|sobrenombre|(?:c[oó]mo )?prefiere que (?:le|la|lo|se le) llamen?|nome (?:preferido|preferito|d['’]uso|social)|alcunha|como prefere ser chamad[oa]|soprannome|preferisce essere chiamat[oa]|vezzeggiativo|"
    r"(?:pr[ée]nom|nom) (?:usuel|pr[ée]f[ée]r[ée]|d['’]usage)|surnom|diminutif|se fait appeler|"
    # German, Dutch
    r"rufname|spitzname|(?:bevorzugter |wunsch|ruf)name|wird genannt|roepnaam|bijnaam|voorkeursnaam|aanspreeknaam|gewenste naam|wordt genoemd|"
    # Russian, Hindi, Arabic
    r"прозвище|предпочитаемое имя|псевдоним|кличка|никнейм|उपनाम|घर का नाम|पसंदीदा नाम|बुलाने का नाम|प्रचलित नाम|الاسم المفضل|الاسم المستعار|اللقب المفضل|اسم الشهرة|الكنية|كنية|اسم الدلع|"
    # Chinese, Japanese, Korean
    r"小名|綽號|绰号|暱稱|昵称|外號|外号|(?:偏好|首選|首选)(?:稱呼|称呼|姓名)|常用名|英文名字?|乳名|ニックネーム|愛称|あだ名|呼び名|希望する呼び名|별명|애칭|닉네임|선호명|선호(?:하는)? 이름|불리고 싶은 이름|영문 ?이름|영문명"
)
_CODE = (
    r"(?:n[uú]mero |n\.?[ºo°] )?(?:de |de la )?(?:credencial|gafete|acreditaci[oó]n|placa|carn[eé]|tarjeta de acceso)|(?:n[uú]mero|n\.?[ºo°]|id|c[oó]digo|ficha) (?:de |del )(?:empleado|legajo|n[oó]mina)|legajo|"
    r"(?:n[uú]mero d[oe] |n\.?[ºo°] d[oe] )?(?:crach[aá]|cart[aã]o de (?:acesso|identifica[cç][aã]o)|credencial)|(?:n[uú]mero|n\.?[ºo°]|id) d[eo] (?:funcion[aá]rio|colaborador|empregado)|registro funcional|n[uú]mero mecanogr[aá]fico|matr[ií]cula funcional|"
    r"(?:numero |n\. )?(?:tesserino|badge|cartellino|tessera di accesso)(?: aziendale)?|(?:codice|numero|id) dipendente|(?:n\. )?matricola|"
    r"(?:num[ée]ro de |n° de )?(?:badge|carte d['’]acc[èe]s|laissez-passer)|(?:identifiant|num[ée]ro|n°|id) (?:de |d['’])?(?:salari[ée]|employ[ée])|matricule|"
    r"(?:dienst|haus|werks|mitarbeiter)?ausweis(?:nummer|-?nr\.?)?|zutritts(?:karte|kartennummer|ausweis)|badge-?(?:nummer|nr\.?)|transponder(?:nummer)?|(?:personal|mitarbeiter)-?(?:nummer|nr\.?|id)|"
    r"toegangs(?:pas|kaart)(?:nummer)?|pas(?:je|nummer)|badgenummer|gebouwpas|(?:medewerkers?|werknemers?|personeels)-?(?:nummer|nr\.?|id)|"
    r"(?:номер |№ )?(?:пропуска?|бейджа?|карты доступа)(?: №)?|карта доступа|электронный пропуск|таб(?:\.|ельный) (?:№|номер)|(?:номер|id|код) сотрудника|"
    r"(?:बैज|प्रवेश कार्ड|एक्सेस कार्ड|परिचय पत्र|पहचान पत्र)(?: (?:नंबर|संख्या))?|कर्मचारी (?:संख्या|आईडी|कोड|क्रमांक)|رقم (?:ال)?(?:شارة|بطاقة(?: (?:الدخول|العمل|المبنى|الوصول|الموظف))?|موظف)|بطاقة (?:الدخول|العمل|الوصول)|شارة الدخول|الرقم الوظيفي|(?:معرف|رمز) الموظف|"
    r"(?:識別證|识别证|門禁卡|门禁卡|工作證|工作证|胸牌|通行證|通行证|工牌|出入證|出入证|員工證|员工证)(?:號碼|号码|號|号)?|(?:員工|员工|職員|职员|人員|雇员|僱員)(?:編號|编号)|[工員员]號|工号|职工号|"
    r"(?:入館証|社員証|職員証|バッジ|入館カード|idカード|通行証|セキュリティカード)(?:番号)?|(?:社員|職員|従業員|教職員)(?:番号|id|コード)|(?:출입증|사원증|출입 ?카드|배지|뱃지|보안카드|방문증|공무원증)(?: ?번호)?|사번|직번|(?:직원|사원|교직원|임직원) ?번호"
)
_AS = r"[\"'*_]{0,3}[ ]?(?:[:：=|]|[ ][-–—][ ])[ \u3000]?[\"'*_]{0,3}[ ]?"
_START = r"(?:^|(?<=[\n|;；,，、/{(\[\u3000 *\"'\-•_【]))"


def _labels(words: str) -> str:
    return f"(?:{words})".replace(" ", "[ _]")


_NICKNAMES = re.compile(rf"{_START}{_labels(_NICKNAME)}{_AS}(?P<v>[^\W\d_](?:[^\n|;；,，、/{{}}()（）\[\]\"*:：=<>。!?]){{0,29}})", re.IGNORECASE)
_CODES = re.compile(rf"{_START}{_labels(_CODE)}(?:{_AS}|[ ]?(?=\d{{4}})|[ ]?(?:is|es|ist|[èé]|est|是|为|為|は|은|는)[ ]?)(?:n\.?[ºo°][ ]?|№[ ]?)?(?P<v>(?-i:(?:[A-Za-zА-ЯЁ]{{1,6}}[ \-–/.]?){{0,2}}\d+(?:[ \-–/.]?(?:\d+|[A-Z]{{1,4}})){{0,6}}))(?![0-9A-Za-z_])", re.IGNORECASE)
_NICKNAME_HEAD, _CODE_HEAD = (re.compile(_labels(x), re.IGNORECASE) for x in (_NICKNAME, _CODE))
_WORD = r"(?-i:[A-ZÀ-ÖØ-ÞА-ЯЁ][\w'’\-]{1,14})"
# "aber alle nennen mich Fritzi", "pero me dicen Moncho", "大家都叫我豆豆就好"
_CALL_ME = [re.compile(p, re.IGNORECASE) for p in (
    rf"(?<!\w)(?:me (?:dicen|llaman)|ll[aá]m[ea]me|d[ií]g[ae]me|me chamam de|(?:pode|podem) me chamar de|chame-me|mi chiamano(?: tutti)?|mi chiami|chiamami|(?:on|tout le monde|ils) m['’]appell?e(?:nt)?|appelez-moi|appelle-moi|(?:nennen|nennt) mich(?: \w+)?|nennen sie mich|"
    rf"sagen sie (?:ruhig |einfach )?|noemen me|noemt me|noem me|noem mij|zeg maar|зовите меня|называйте меня|называют меня|можно просто|зовут меня)[ ](?P<v>{_WORD})(?!\w)",
    r"(?:叫我|喊我|稱呼我|称呼我)(?P<v>[\u3400-\u9fff]{2,3}?|[A-Z][a-z]+)(?=就[好行可]|吧|即可|[，,。！!]|$)", r"(?:نادني|نادوني|ينادونني|ينادوني|ينادونني بـ|يسمونني)[ ](?P<v>[\u0620-\u064a]{3,10})(?![\u0620-\u064a])",
    r"(?P<v>[\u3041-\u30ff\u3400-\u9fff]{2,6}?)(?:と|って)(?:呼んで|呼ばれ)", r"(?<![가-힣])(?P<v>[가-힣]{2,5}?)(?:이라고|라고)[ ](?:불러|부르|불립)")]
# A form that was left empty, or that asks how to speak to somebody
_NOTHING = re.compile(
    r"(?i:none|null|n/?a|nil|ninguno|ninguna|no|s[ií]|sim|oui|ja|yes|да|是|はい|네|예|sin|nenhum|nenhuma|n[ãa]o|nessun[oa]?|aucune?|non|sans|kein(?:e|er)?|nein|geen|nee|niet|ohne|wie|nicht|как|нет|не|отсутствует|لا|لا يوجد|بدون|نفس|नहीं|कोई|वही|無|无|没有|沒有|同上|なし|特になし|同じ|없음|없습니다|동일|"
    r"herr|frau|se[ñn]ora?|sra?\.?|senhora?|signora?|monsieur|madame|meneer|mevrouw|господин|госпожа|السيدة?|श्री|श्रीमती|先生|女士|小姐|true|false|optional|opcional|facoltativo|facultatif|selbes|mismo|mesmo|stesso|same|unknown|string|text|str|varchar)(?![^\W\d_])")
# Dates and money. A year is one too ("Le badge 2024 du festival"), unless it fills the field by itself
_YEAR = re.compile(r"(?:19|20)\d\d")
_NO_CODE = re.compile(r"(?:19|20)\d\d-\d\d-\d\d|\d{1,2}[./]\d{1,2}[./](?:19|20)\d\d|\d{1,3}(?:[.,]\d{3})*[.,]\d\d$")


def _found(text: str) -> Iterator[Match]:
    for m in _NICKNAMES.finditer(text):
        # "Apodo: Lucho Edad: 41" and a whole sentence after the name
        value = re.split(r"[ ]{2,}|\u3000|(?<=\w{3})\.[ ]|[ ][-–—][ ]", m["v"])[0].rstrip(" .'-")
        words = value.split()
        if value and len(words) < 4 and not _NOTHING.match(value):
            yield Match(m.start("v"), m.start("v") + len(value), "PERSON", 0.9, "nickname_label")
    for m in _CODES.finditer(text):
        if len(re.findall(r"\d", m["v"])) > 2 and not _NO_CODE.fullmatch(m["v"]) and not (_YEAR.fullmatch(m["v"]) and not re.match(r"[\"'*_ ]*(?:[\n|;,，、}]|$)", text[m.end("v"):])):
            yield Match(*m.span("v"), "ID", 0.9, "badge_label")


    for pattern in _CALL_ME:
        for m in pattern.finditer(text):
            if not _NOTHING.match(m["v"]):
                yield Match(*m.span("v"), "PERSON", 0.9, "call_me")


def find_labelled_columns(text: str) -> List[Match]:
    """The cells under "Apodo" or "出入證號" in a table, on the text as it was given."""
    out, at, head, mark, count = [], 0, {}, "", 0
    for line in text.split("\n"):
        if head and line.count(mark) != count:
            head = {}
        if not head and len(line) < 300:
            mark = next((c for c in "|\t;,，" if c in line.strip()), "")
            count = line.count(mark) if mark else 0
            asked = {i: kind for i, (_, cell) in enumerate(cells(line, mark) if mark else ()) for kind, label in (("PERSON", _NICKNAME_HEAD), ("ID", _CODE_HEAD)) if label.fullmatch(cell)}
            # A heading holds no digits
            head = asked if count and not re.search(r"\d", line) else {}
        elif head:
            for i, (a, cell) in enumerate(cells(line, mark)):
                if head.get(i) == "PERSON" and re.match(r"[^\W\d_]", cell) and len(cell) < 25 and not _NOTHING.match(cell) or head.get(i) == "ID" and len(re.findall(r"\d", cell)) > 2 and re.fullmatch(r"[\w \-–/.]{3,24}", cell):
                    out.append(Match(at + a, at + a + len(cell), head[i], 0.9, "labelled_column"))
        at += len(line) + 1
    return out


def labels_abroad(text: str) -> List[Match]:
    return list(_found(text))
