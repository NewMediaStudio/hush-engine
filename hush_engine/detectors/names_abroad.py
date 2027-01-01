"""People in Chinese, Japanese, Russian, Arabic, Portuguese and Dutch documents, told by where they stand.

Three rules do most of the work. A column, a list or a field that is meant for people holds people,
whether or not a list knows the name. A name proven once is hidden at every later mention: first and
last name apart, without the space, in every Russian case, behind every Arabic prefix. And some words
are followed by nobody but a person: "娘の", "Передайте", "يا", "a mãe do".

Roles, departments and placeholders ("待定", "все сотрудники", "a definir") are no people.
"""

import re
from typing import Iterable, Iterator, List, Set, Tuple

from .other_scripts import _AR_GIVEN, _AR_STOP, _AR_WORD_TOO, _JA_LAST, _RU_WORD_TOO, _ZH_DOUBLE, _ZH_WORDS
from .own_language import _ZH_GIVEN, _ZH_NOT, _ZH_SURE, not_a_person, zh_name
from .structured import Match

Span = Tuple[int, int]

_H, _K, _C = "\u3400-\u9fff\uf900-\ufaff々ヶ", "\u3041-\u309f\u30a1-\u30fa\u30fc", "\u0400-\u052f"
_AL = "\u0620-\u065f\u0670-\u06d3\u06fa-\u06ff"
_AR = rf"[{_AL}]"
_OWN = re.compile(f"[{_H}{_K}{_C}{_AL}]")
_UPPER = "A-ZÀ-ÖØ-Þ"

# --- Headings and labels that ask for a person ---------------------------------------------------------

_FULL = (
    # Chinese and Japanese
    "姓名|名字|全名|中文姓名|员工姓名|員工姓名|客户姓名|學生姓名|学生姓名|患者姓名|联系人|聯絡人|负责人|負責人|经办人|經辦人|参会人员?|与会人员?|值班人员?|审批人|申请人|执行人|责任人|主持人|记录人|收件人|寄件人|乘客|住客|成员|队员|候选人|"
    "经理|医生|护士|教师|老师|学生|家长|签收人|接收人|提交人|处理人|跟进人|检查人|氏名|お名前|名前|ご氏名|担当者?|責任者|出席者|参加者|記入者|申請者|依頼者|連絡先氏名|受取人|社員名|患者名|顧客名|生徒名|保護者|承認者|作成者|確認者|報告者|当番|講師|司会|書記|"
    # Russian
    r"фио|ф\.\s?и\.\s?о\.?|полное имя|имя и фамилия|фамилия,? имя(?:,? отчество)?|клиент|сотрудник|пациент|ответственн(?:ый|ая)|исполнитель|участник|водитель|менеджер|куратор|автор|заказчик|получатель|отправитель|"
    r"студент|ученик|преподаватель|учитель|врач|дежурный|контактное лицо|контакт|гость|жилец|арендатор|заявитель|кандидат|проверил|составил|утвердил|подписал|принял|руководитель|секретарь|председатель|докладчик|пассажир|свидетель|"
    # Arabic
    "الاسم|الاسم الكامل|الاسم الثلاثي|الاسم الرباعي|اسم الموظفة?|اسم العميلة?|اسم المريضة?|اسم الطالبة?|اسم المستلم|اسم المرسل|المسؤولة?|المكلفة?|المدير|المستلم|المرسل|"
    "السائق|الطبيبة?|المعلمة?|المشرفة?|المندوبة?|الموظفة?|العميلة?|المريضة?|الطالبة?|مقدم الطلب|جهة الاتصال|الشخص المسؤول|المناوب|الراكب|الضيف|المستأجر|الشاهد|المراجع|المعد|"
    # Portuguese
    r"nome|nome completo|cliente|funcion[áa]ri[oa]|colaborador(?:a)?|respons[áa]vel|encarregad[oa]|utente|paciente|alun[oa]|professor(?:a)?|motorista|condutor(?:a)?|h[óo]spede|passageir[oa]|participante|contat?cto|contato|"
    r"autor(?:a)?|destinat[áa]ri[oa]|remetente|titular|requerente|candidat[oa]|t[ée]cnic[oa]|gestor(?:a)?|gerente|m[ée]dic[oa]|enfermeir[oa]|testemunha|inquilin[oa]|s[óo]ci[oa]|atendente|vendedor(?:a)?|aprovado por|"
    # Dutch
    r"naam|volledige naam|klant|medewerk(?:er|ster)|werknemer|verantwoordelijke|behandelaar|contactpersoon|pati[ëe]nt|leerling|docent|leraar|chauffeur|gast|huurder|deelnemer|aanwezige|aanvrager|ontvanger|afzender|verpleegkundige|"
    r"bestuurder|eigenaar|auteur|getuige|passagier|begeleider|monteur|teamleider|sollicitant|voorzitter|notulist|spreker")
_FIRST = ("名|名字|ファーストネーム|имя|имя сотрудника|имя клиента|имя пациента|отчество|الاسم الأول|الاسم الاول|الاسم الشخصي|اسم الأب|الكنية|nome pr[óo]prio|primeiro nome|nome de tratamento|voornaam|voornamen|roepnaam|"
          "昵称|小名|愛称|あだ名|ニックネーム|呼び名|прозвище|اسم الشهرة|اسم الدلع|alcunha|nome social|bijnaam")
_LAST = "姓|姓氏|苗字|名字|фамилия|фамилия клиента|фамилия сотрудника|اسم العائلة|العائلة|اللقب|اسم العائله|apelido|apelidos|sobrenome|[úu]ltimo nome|achternaam|familienaam"
_ENGLISH = r"(?:(?:full|first|last|given|family|customer|client|employee|patient|student|contact|member|guest|driver|author|owner)[ _]?)?name|customer|client|employee|patient|owner|assignee|assigned to|attendee|contact person|contact"
_ASKS = re.compile(rf"(?:{_FULL}|{_FIRST}|{_LAST}|{_ENGLISH})(?:[ ]?(?:[(（][^)）]{{1,20}}[)）]|名称?))?", re.IGNORECASE)
_ONE_PART = re.compile(rf"(?:{_FIRST}|{_LAST})", re.IGNORECASE)
# "Nome | Preço" is a list of goods
_OF_GOODS = re.compile(r"价格|單價|单价|数量|库存|规格|価格|値段|単価|在庫|цена|количеств|стоимост|артикул|السعر|الكمية|المخزون|preço|quantidade|estoque|stock|prijs|aantal|voorraad|price|quantity|qty|sku", re.IGNORECASE)
_GROUPS = (r"(?:参会人员|与会人员|出席人员|出席者?|参加者?|参与者|值班(?:名单|表|人员)?|名单|名單|成员|人员|候选人|获奖者|缺席|请假|到场|当番表?|参加者|欠席者?|メンバー|名簿|担当|присутств\w+|дежурны[ей]|участник\w*|список \w+|приглаш[её]\w+|отсутств\w+|"
           r"состав\w*|сотрудник\w*|гости|кандидаты|команда|ответственные|الحضور|الحاضرون|المناوبون|المشاركون|الغائبون|الضيوف|المدعوون|الأعضاء|الموظفون|قائمة (?:الحضور|الأسماء|الموظفين|الضيوف)|الأسماء|فريق العمل|presentes|presen[çc]as|"
           r"participantes|ausentes|convidados|de servi[çc]o|escala|membros|equipa|equipe|contactos|contatos|candidatos|funcion[áa]rios|colaboradores|aanwezig(?:en)?|afwezig(?:en)?|dienstrooster|deelnemers|gasten|teamleden|genodigden|medewerkers|"
           r"bezetting|sprekers|kandidaten|leden)")
_GROUP = re.compile(rf"(?:^|[\s#*(])(?:{_GROUPS})(?:[ ]?[(（][^)）\n]{{1,25}}[)）])?[ *]*[:：]?[ *]*$", re.IGNORECASE)

# --- What may stand there -----------------------------------------------------------------------------

_NOBODY = re.compile(
    r"(?:待定|未定|未知|暂无|無|无|なし|不明|匿名|保密|同上|其他|其它|その他|合计|合計|总计|小计|空缺|全員|全员|完成|进行中|進行中|完了|未完了|对应中|対応中|.*(?:全体|员工|人员|部门|社員|スタッフ|チーム|関係者|一同|部|科|室|组|組|课|課|公司|会社|中心|经理|主任|課長|部長|"
    r"工程师|医生|客服|系统|管理员|担当|先生方|各位|大家|皆様?|皆さん|有限|集团|银行|学校|医院|大学)|"
    r"(?:все|всем|весь|вся|нет|не|никто|нет данных|неизвестно|итого|всего|прочие|другие|отдел|группа|команда|служба|администрация|руководство|общий|общая|общие|первый|второй|новый|открыт|закрыт|готово|отлично|хорошо|понятно|понял\w*|привет|здравствуйте|добрый|доброе|да|спасибо|подскажите|можно|а|я|мы|вы|это|выполнено|менеджер|инженер|директор|"
    r"бухгалтер\w*|уважаем\w+|российская|министерство|департамент|товар|услуга|клиент|сотрудник|заказ)(?:[ ].*)?|"
    r"(?:جميع|كل|لا|لم|غير|بدون|قسم|إدارة|ادارة|فريق|شركة|مؤسسة|وزارة|مجموع|المجموع|الإجمالي|أخرى|آخر|مدير|مهندس|موظف|محاسب|مشرف|طبيب|العميل|الموظف|المدير|تمام|مكتمل|منجز|قيد|جديد|مغلق|مفتوح|الجميع|العاملين|الموظفين|الموظفون)(?:[ ].*)?|"
    r"(?:todos|todas|nenhum|nenhuma|a|o|os|as|n[ãa]o|sem|outros?|outras?|total|equipa|equipe|departamento|setor|direção|diretoria|aberto|fechado|feito|pendente|conclu[íi]do|gestor|engenheiro|empresa|cliente|sim|vago|ver|novo|nova)(?:[ ].*)?|"
    r"(?:alle|geen|nog|niet|onbekend|n\.?v\.?t\.?|totaal|overige|anders|afdeling|team|directie|open|gesloten|klaar|gereed|bezig|beheerder|monteur|bedrijf|klant|ja|nee|vacant|zie|het|de|een|nieuw|nieuwe)(?:[ ].*)?|n/?a|tbd|none|unknown|admin|system|total)",
    re.IGNORECASE)
_LATIN_WORD = rf"[{_UPPER}][^\W\d_]*(?:['’\-][^\W\d_]+)*\.?"
_PARTICLE = r"(?:de|da|do|dos|das|e|van|von|der|den|ten|ter|te|het|'t|in|op|del|di|la|el|al|bin|ben|bint)"
_LATIN = re.compile(rf"{_LATIN_WORD}(?:[ ](?:{_PARTICLE}[ ]){{0,3}}{_LATIN_WORD}){{0,5}}")
_LATIN_LAST = re.compile(rf"(?:{_PARTICLE}[ ]){{1,3}}{_LATIN_WORD}(?:[ ]{_LATIN_WORD})?", re.IGNORECASE)
_SHAPES = (
    re.compile(f"[{_H}]{{1,5}}"), re.compile(f"[{_H}{_K}]{{1,7}}(?:[ \u3000・][{_H}{_K}]{{1,7}})?"), re.compile(r"[\u30a1-\u30fc]{1,9}(?:[・＝][\u30a1-\u30fc]{1,9}){1,3}|[一-龥]{1,6}[·•・][一-龥]{1,8}"),
    re.compile(r"[А-ЯЁ][а-яё'’]+(?:-[А-ЯЁ]?[а-яё]+)*(?:[ ](?:[А-ЯЁ][а-яё'’]+(?:-[А-ЯЁ]?[а-яё]+)*|[А-ЯЁ]\.|[а-я]{3,5}(?=[ ][А-ЯЁ]))){0,3}|[А-ЯЁ]{2,}(?:[ ][А-ЯЁ]{2,}){1,2}"),
    re.compile(rf"{_AR}{{2,}}(?:[ ]{_AR}{{2,}}){{0,5}}"),
)


def _fits(value: str, sure: bool = True) -> bool:
    """Could this whole value be the name of a person?"""
    if re.fullmatch(_JA_LAST, value):        # "阿部" ends like a department
        return True
    if not value or _NOBODY.fullmatch(value) or not_a_person(value) or _ASKS.fullmatch(value):
        return False
    if _OWN.match(value):
        if any(s.fullmatch(value) for s in _SHAPES):
            if re.match(f"[{_H}]", value) and (value in _ZH_WORDS and not zh_name(value) or not sure and not zh_name(value) and not re.match(_JA_LAST, value)):
                return False
            return not re.match(_AR, value) or value.split(" ")[0] not in _AR_NOT
        return False
    return value not in _WEST_NOT and bool(_LATIN.fullmatch(value) or _LATIN_LAST.fullmatch(value))


# --- Columns, fields and lists ------------------------------------------------------------------------


def _cells(line: str, mark: str) -> List[Tuple[int, str]]:
    out, at = [], 0
    for cell in line.split(mark):
        inner = cell.strip(" \u3000*_\"'")
        out.append((at + (cell.index(inner) if inner else 0), inner))
        at += len(cell) + len(mark)
    return out


def columns_of_people(text: str) -> Iterator[Span]:
    """Every cell under "姓名", "Фамилия", "Responsável", in tables with bars, tabs, commas or semicolons."""
    lines, at, head, mark = text.split("\n"), 0, [], ""
    count = 0
    for line in lines:
        if head and (line.count(mark) != count or not line.strip()):
            head = []
        if head:
            cells = _cells(line, mark)
            for i, one in head:
                a, value = cells[i]
                if _fits(value) and (one or len(value) > 1):
                    yield at + a, at + a + len(value)
        else:
            mark = "|" if line.count("|") > 1 else "\t" if "\t" in line.strip() else ";" if line.count(";") else "," if line.count(",") else "，" if line.count("，") else ""
            if mark and len(line) < 300:
                count, cells = line.count(mark), _cells(line, mark)
                titles = [v for _, v in cells if v]
                # A heading holds no digits, and no sentence
                if len(titles) > 1 and not any(re.search(r"\d|[.。!?]$", t) or len(t) > 30 for t in titles) and not _OF_GOODS.search(line):
                    head = [(i, bool(_ONE_PART.fullmatch(v))) for i, (_, v) in enumerate(cells) if v and _ASKS.fullmatch(v)]
                    # "客户, 经理": in a list of two words without a table below, nothing follows
        at += len(line) + 1


_FIELD = re.compile(rf"(?:^|(?<=[\n|;；,，、/{{(\[\u3000 *\"'\-•]))(?P<label>{_FULL}|{_FIRST}|{_LAST})[\"'*_]{{0,3}}[ ]?(?:[:：=|]|[ ][-–—][ ])[\"'*_ \u3000]{{0,4}}(?P<value>[^\n|;；,，、/{{}}()（）\[\]\"*_\u3000:：=]{{1,60}})", re.IGNORECASE)


def fields_of_people(text: str) -> Iterator[Span]:
    for m in _FIELD.finditer(text):
        value = m["value"].rstrip(" .。'-–—")
        # "Nome: João Silva Função: gestor": the next label is none of it
        value = re.split(r"[ ]{2,}|(?<=[^\W\d_]{4})[.。][ ]", value)[0]
        if _fits(value) and (_ONE_PART.fullmatch(m["label"]) or len(value) > 1 or re.match(f"[{_H}]", value)):
            # A word in small letters is no name in a language with capitals. 名: 一 is too little
            yield m.start("value"), m.start("value") + len(value)
    if re.search(_GROUPS, text, re.IGNORECASE):
        for m in re.finditer(rf"(?:^|\n)[ \t#*\-•]*(?:{_GROUPS})[ *]*[:：][ *]*(?P<all>[^\n]{{2,300}})", text, re.IGNORECASE):
            parts = list(re.finditer(r"[^,，、;；]+", m["all"]))
            if len(parts) > 1:
                for p in parts:
                    value = re.sub(r"[ ]?[(（].*", "", p.group()).strip(" .。*")
                    if _fits(value):
                        a = m.start("all") + p.start() + p.group().index(value)
                        yield a, a + len(value)


_ITEM = re.compile(r"^[ \t]*(?:[-*•–+]|\d{1,2}[.)、．]|\[[ xX]?\])[ \t]*(?:\*\*)?")


def lists_of_people(text: str, known: Set[int]) -> Iterator[Span]:
    """Items under "Присутствовали:", or items of which at least half are people already."""
    at, rows, heading = 0, [], ""
    for line in [*text.split("\n"), ""]:
        item = _ITEM.match(line)
        if item and item.end() < len(line):
            value = re.split(r"[ ]?(?:[(（:：,，;；]|[ ][-–—][ ])|\*\*", line[item.end():])[0].rstrip(" .。")
            rows.append((at + item.end(), value))
        elif line.strip() or at >= len(text):
            asked = bool(_GROUP.search(heading)) and len(heading) < 60
            if rows and (asked or len(rows) > 1 and sum(a in known for a, _ in rows) * 2 >= len(rows)):
                for a, value in rows:
                    if _fits(value) and len(value) > 1 and (asked or " " in value or not value.isascii()):
                        yield a, a + len(value)
            rows, heading = [], line.strip()
        at += len(line) + 1


# --- Words that only a person follows or precedes ------------------------------------------------------

_RU = r"[А-ЯЁ][а-яё]{2,}"
_RU_KIN = (r"(?:брат\w{0,3}|сестр\w{1,2}|мам\w{1,2}|мать|матер\w{1,3}|отец|отц\w{1,3}|пап\w{1,2}|сын\w{0,3}|доч\w{1,5}|жен\w{1,2}|муж\w{0,2}|бабушк\w{1,2}|дедушк\w{1,2}|т[её]т\w{1,2}|дяд\w{1,2}|друг\w{0,2}|подруг\w{1,2}|коллег\w{1,2}|сосед\w{0,4}|"
           r"племянни\w{1,4}|внук\w{0,2}|внучк\w{1,2}|невест\w{1,2}|жених\w{0,2}|кузен\w{0,2}|начальни\w{1,4}|адвокат\w{0,2}|врач\w{0,2}|доктор\w{0,2}|юрист\w{0,2}|инженер\w{0,2}|менеджер\w{0,2}|бухгалтер\w{0,2}|гражданин\w{0,2}|гражданк\w{1,2}|господин\w{0,2}|"
           r"госпож\w{1,2}|пациент\w{0,4}|клиент\w{0,4}|сотрудни\w{1,4}|ученик\w{0,2}|ученица|студент\w{0,4}|водител\w{1,3}|свидетел\w{1,3}|семь\w{1,2}|капитан\w{0,2}|тренер\w{0,2}|няня|няне|следовател\w{1,3}|директор\w{0,2})")
_RU_SAID = (r"(?:сказал|говорит|говорил|написал|пишет|ответил|спросил|позвонил|просил|попросил|сообщил|обещал|думает|считает|приш[её]л|пришл|уехал|ушёл|ушел|ушл|заболел|опоздал|подписал|заплатил|оплатил|купил|забыл|забрал|приехал|приедет|прид[её]т|хочет|хотел|"
            r"помог|согласил(?:ся|ась)|отказал(?:ся|ась)|жалуется|работает|живёт|живет|родил(?:ся|ась)|выступил|объяснил|подтвердил|заметил|передал|получил|отправил|взял|нашёл|нашел|нашл|начал|решил|улыбнул(?:ся|ась)|переехал|женил(?:ся)|встретил)(?:а)?")
# Rarer given names. The common ones are found without these rules, except at the start of a sentence
_RU_MORE = ("Агап Агафон Аким Альберт Альбина Алевтина Анжела Анжелика Анисим Анфиса Аполлинарий Ариадна Аристарх Арсений Архип Афанасий Бажен Болеслав Бронислав Варвара Варлаам Василиса Венера Вениамин Викентий Виолетта Влас Всеволод Вячеслав Гавриил Гаврила Геннадий Георгий "
            "Герасим Герман Глафира Глеб Гордей Григорий Дарья Демид Демьян Диана Добрыня Домна Дорофей Евгений Евгения Евдоким Евдокия Евпраксия Евсей Егор Елена Елизавета Елисей Емельян Ермолай Ефим Ефрем Жанна Захар Зинаида Зиновий Зоя Игнат Игнатий Изяслав Илларион Ильдар Инга Инна "
            "Иннокентий Иосиф Ипполит Ираида Ираклий Ирина Исидор Каллистрат Капитон Карина Касьян Кира Кирилл Климент Кондрат Корней Кристина Кузьма Куприян Лавр Лаврентий Лариса Лиана Лидия Лука Лукия Лукьян Любомир Людмила Макар Максим Маргарита Марина Марта Матвей Мечислав Милен Милена Мила "
            "Мирослав Митрофан Михей Модест Мокей Мстислав Назар Наина Наталья Наум Нестор Ника Никанор Никита Никифор Никодим Никола Николай Никон Нина Нинель Нонна Оксана Октябрина Олеся Олимпий Онисим Осип Остап Павел Панкрат Панфил Парамон Пахом Пелагея Петр Пётр Пимен Платон Поликарп Порфирий "
            "Потап Прасковья Прокл Прокофий Прохор Радим Радислав Радован Ратибор Ратмир Регина Родион Ростислав Рубен Рюрик Савва Савватий Савелий Самсон Самуил Святополк Святослав Севастьян Селиван Семён Семен Серафим Серафима Сидор Сильвестр Симон Сила Сократ Спартак Спиридон Станимир "
            "Степанида Стоян Таисия Тарас Твердислав Терентий Тимур Тит Тихон Трифон Трофим Ульян Устин Устинья Фадей Фаина Фёкла Феликс Феодосий Феоктист Феофан Ферапонт Филарет Филимон Филипп Фирс Фома Фортунат Фотий Фрол Харитон Харлампий Христофор Эвелина Эдуард Элеонора Эмилия Эмиль "
            "Эмма Эммануил Эраст Эрнест Юлиан Юлий Юлиана Юрий Якуб Якун Ян Яна Янина Ярослав Ярослава Александр Алексей Анатолий Андрей Анна Антон Борис Вадим Валентин Валерий Виктор Виталий Владимир Владислав Даниил Денис Дмитрий Иван Игорь Илья Константин Леонид Михаил Олег Роман Руслан "
            "Сергей Станислав Степан Фёдор Александра Алёна Алина Алиса Алла Анастасия Антонина Валентина Валерия Вера Вероника Виктория Галина Екатерина Ева Ксения Лада Любовь Майя Мария Надежда Ольга Полина Раиса Светлана София Тамара Татьяна Ульяна Юлия "
            "Адам Феврония Милица Агата Аглая Агния Агафья Акулина Алексия Амалия Ангелина Аксинья Артемий Богдана Василий Василина Вилен Владислава Даниэль Данила Ефросинья Злата Илона Иоанн Камилла Каролина Катерина Клавдия Клара Леонтий Любава Магдалина Марианна Матрёна "
            "Мелания Мирон Нелли Олимпиада Рената Розалия Сабина Снежана Софья Стефан Стефания Сусанна Тихомир Федосья Эльвира Эльза Эрик Эльдар Ярополк").split()
_RU_ANY_CASE = "(?:" + "|".join(sorted({re.sub(r"(?:ий|ия|ей|ай|ь|я|а|й)$", "", n) for n in _RU_MORE if len(n) > 4 and n not in ("Капитон", "Любовь", "Надежда", "Роман", "Марина", "Милен")}, key=len, reverse=True)) + ")"
_RU_LISTED = "(?:" + "|".join(_RU_MORE) + ")"
_RU_WORDS_TOO = {"Вера", "Надежда", "Любовь", "Роман", "Лада", "Мила", "Сила", "Лука", "Капитон", "Владимир", "Кира", "Марта", "Майя", "Ника", "Венера", "Диана", "Рубен", "Макар", "Каролина", "Камилла", "Олимпиада", "Марина", "Злата", "Виктория", "София", "Юлиана", "Ева", "Тит", "Ян", "Сократ", "Спартак"}
_RU_PLAIN = "(?:" + "|".join(sorted(set(_RU_MORE) - _RU_WORDS_TOO, key=len, reverse=True)) + ")"
_RU_SPOTS = [re.compile(p) for p in (
    rf"(?:[Пп]ривет|[Сс]пасибо|[Бб]лагодарю|[Пп]оздравляем|рождения|[Зз]дравствуй|[Дд]обр(?:ый день|ое утро|ый вечер)|[Пп]ожалуйста|[Ии]звини|[Сс]лушай)(?:те)?,?[ ](?P<n>{_RU})(?=[ ]?[!,.?])",
    rf"(?:^|(?<=[.!?\n][ ])|(?<=\n))(?P<n>{_RU}),[ ](?=(?:[а-яё]+[ ]){{0,2}}[а-яё]+(?:ешь|ишь|ёшь|йте|йдёшь|ожешь)(?!\w))",
    rf"(?<![\w\-«\"])(?<![Уу]л\.[ ])(?P<n>{_RU_PLAIN})(?![\w\-»\"])", rf"(?:^|(?<=[\s(]))(?:Это|[Зз]десь|с вами|и)[ ](?P<n>{_RU_LISTED})(?![\w\-])", rf"(?<![\w\-«])(?P<n>{_RU_LISTED})(?=[ ]и[ ]{_RU_LISTED}(?!\w))",
    rf"(?<=[а-яё,][ ])(?P<n>{_RU_ANY_CASE}(?:ией|ием|ию|ии|ия|ий|ей|ой|ем|ом|ею|ью|а|я|у|ю|е|ы|и|й|ь)?)(?![\w\-])",
    rf"(?:^|\n)[ \t]*(?!Вера|Надежда|Любовь|Роман|Лада|Мила|Сила|Лука|Капитон)(?P<n>{_RU_LISTED})(?=[ \t]*(?:\n|$))", rf"[(](?P<n>{_RU_LISTED})(?=[)])",
    rf"(?<!\w)(?:[Мм]ой|[Мм]оя|[Мм]оего|[Мм]оей|[Мм]оему|[Мм]оим|[Нн]аш\w{{0,3}}|[Ее]го|[Ее]ё|[Ее]е|[Тт]во\w{{1,3}}|[Ии]х)[ ](?:\w+[ ])?{_RU_KIN},?[ ](?P<n>{_RU}(?:[ ]{_RU})?)(?!\w)",
    rf"(?<!\w)(?i:{_RU_KIN})[ ](?P<n>{_RU}(?:[ ]{_RU})?)(?!\w)",
    rf"(?<!\w)[А-Яа-яё]?{_RU_KIN.replace('(?:', '(?i:', 1)}[ ](?P<n>{_RU}(?:[ ]{_RU})?)(?!\w)",
    rf"(?<!\w)(?:[Мм]еня зовут|[Ее]го зовут|[Ее]ё зовут|[Ее]е зовут|[Зз]овут|[Пп]о имени|[Сс]просите(?: у)?|[Сс]проси(?: у)?|[Пп]ередайте|[Пп]ередай|[Сс]кажите|[Сс]кажи|[Пп]озвоните|[Пп]озвони|[Зз]воните|[Нн]апишите|[Нн]апиши|[Сс]вяжитесь с|"
    rf"[Пп]о словам|[Пп]о мнению|[Сс]о слов|[Оо]твета от|[Пп]исьмо от|[Пп]одпись|[Гг]овори(?:ли?|м|ть) с|[Вв]стреч(?:а|у|и) с|[Пп]опросите|[Пп]омогите|[Пп]ривет,?|[Зз]дравствуйте,?|[Сс]пасибо,?|[Дд]оброе утро,?|[Дд]обрый (?:день|вечер),?)[ ](?P<n>{_RU}(?:[ ]{_RU})?)(?!\w)(?![ ]?[-«])",
    rf"(?<=[а-яё,][ ])(?P<n>{_RU})[ ](?:(?:уже|ещё|еще|вчера|сегодня|не|потом|снова|всё|тоже|всегда)[ ])?{_RU_SAID}(?!\w)",
    rf"(?<![\w\-])(?P<n>{_RU_LISTED})[ ](?:(?:уже|ещё|еще|вчера|сегодня|не|потом|снова|всё|тоже|всегда)[ ])?{_RU_SAID}(?!\w)",
    rf"(?:^|(?<=\n)|(?<=[.!?][ ]))(?P<n>{_RU_LISTED}),[ ](?:ты|вы|где|как|когда|привет|спасибо|можешь|можете|пожалуйста|посмотри|а ты|добрый|здравствуйте|ответь|перезвони|позвони|напиши)(?!\w)",
)]
# First words that look like a name in those spots
_RU_NOT = re.compile(r"(?:Вчера|Сегодня|Завтра|Потом|Позже|После|Если|Когда|Здесь|Там|Этот|Эта|Это|Эти|Все|Всем|Всё|Кто|Никто|Один|Одна|Мой|Моя|Наш\w*|Ваш\w*|Его|Она|Они|Оно|Компания|Банк\w*|Общество|Суд\w*|Совет\w*|Отдел\w*|Клиент\w*|Пациент\w*|"
                     r"Сотрудник\w*|Менеджер\w*|Директор\w*|Врач\w*|Директорат|Министерств\w*|Департамент\w*|Служба|Группа|Команда|Фирма|Завод|Магазин|Поставщик|Покупатель|Продавец|Заказчик|Арендатор|Исполнитель|Администраци\w+|Полици\w+|Мама|Папа|Брат|Сестра|Друг|Коллег\w+|"
                     r"Человек|Женщина|Мужчина|Врачи|Дети|Ребёнок|Водитель|Автор|Россия|России|Москв\w+|Работник|Учитель|Тренер|Адвокат|Доктор|Господин|Госпожа|Бабушка|Дедушка|Правительств\w+|Президент\w*|Центр\w*|Управлени\w+|Бухгалтер\w*|Секретарь|Большое|Большая|Огромное|За|Вам|Вас|Также|Тоже|"
                     r"Январ\w+|Феврал\w+|Март\w*|Апрел\w+|Ма[йяе]|Июн\w+|Июл\w+|Август\w*|Сентябр\w+|Октябр\w+|Ноябр\w+|Декабр\w+|Понедельник|Вторник|Сред[ауы]|Четверг|Пятниц\w+|Суббот\w+|Воскресень\w+|Уважаем\w+|Дорог\w+|Общ\w+|Новы\w+|Кажд\w+|Нов\w+|Перв\w+|Дежурн\w+|Данн\w+|Сам\w*|"
                     r"Раз|Росси\w+|Федераци\w+|Республик\w+|Вот|Как|Что|Где|Зачем|Почему|Просто|Ещё|Еще|Уже|Нет|Да|Спасибо|Пожалуйста|Привет)")

_AR_NAME = rf"{_AR}{{2,}}(?:[ ](?:(?:بن|ابن|بنت|بنو|أبو|ابو|آل|عبد|عز|نور|صلاح|ناصر|سيف)[ ]){{0,2}}{_AR}{{2,}}){{0,4}}"
_AR_END = rf"(?!{_AR})"
_AR_ONE = rf"{_AR}{{2,}}(?:[ ](?:الدين|الدّين|الله|الرحمن|العزيز))?"
_AR_KIN = (r"(?:أخي|اخي|أختي|اختي|زوجتي|زوجي|ابني|ابنتي|والدي|والدتي|أمي|أبي|عمي|عمتي|خالي|خالتي|جدي|جدتي|صديقي|صديقتي|زميلي|زميلتي|جارتي|خطيبتي|خطيبي|أخوه|أخته|زوجته|زوجها|ابنه|ابنته|ابنها|ابنتها|شقيقه|شقيقته|صديقه|زميله)")
_AR_ROLE = (r"(?:السيدة?|الآنسة|الدكتورة?|دكتورة?|الأستاذة?|أستاذة?|المهندسة?|المحامية?|الشيخ|الطبيبة?|المريضة?|العميلة?|الموظفة?|الزميلة?|المعلمة?|الطالبة?|الممرضة?|السائق|المواطنة?|المديرة?|الشاهدة?|المتهمة?|الضابط|المحقق|العقيد|النقيب|الرائد|المقدم|الأب|القاضي|الكابتن|الحاجة?|"
            r"المشرفة?|المستأجرة?|البائعة?|الباحثة?|الكاتبة?|الصحفية?|اللاعبة?|الجارة?|الطفلة?|المدعوة?)")
_AR_MORE = set("""سمير بارعة بوران فارع دريد سلسبيل داهي صبيح ودود دانية سجى نيازي عرفان ترانيم بنفسج لهفان سهل خميس جودي مشرق ميّاد مياد ريتاج بتلاء نصور خلوصي شيماء ولاء إيناس إيمان آمنة آية آلاء أسماء أميرة أمينة إبراهيم إسماعيل إدريس إلياس أنيس أيوب باسل باسم بشار بشير بلال تامر تميم توفيق ثابت جابر جعفر جهاد حامد حبيب حمد خلود خلف داود دينا رانية ربيع رزق رفيق زينة سامر سعد سلامة سلمى سيرين شكري شيرين صلاح ضرغام ظافر عبير عثمان عفاف غادة فؤاد فادي فارس فايزة فداء فهمي كارم كريمة لطفي مؤمنة مأمون محيي مدثر مصطفى مهند نادية ندى نسرين نهى هاجر هاني وجيه وسيلة يحيى يزيد أناهيد أروى أريج أسيل أصالة أفراح أماني أمل أنس أنيسة أوس إخلاص إسراء إكرام إلهام ابتسام ابتهال اعتدال انتصار باهر بتول بثينة بدور بدوي بشاير بلقيس بهاء بهية بهيجة تغريد تقى تماضر ثائر ثريا جاد جبر جلاء جمانة جنى جواهر جوهرة حذيفة
    حسناء حسين حمدي حمزة حنين حور خديجة خليفة خولة داليا دانة دعاء دلال دنيا ديما ذكرى ذياب رؤوف رائدة رابح راغب رامي رانيا ربى رجاء رحاب رحمة رزان رشا رضا رضوان رغد رفيف رقية رنا رنيم روان روضة رياض ريم ريماس زاهر زكريا زكية زهير زياد زيد زينب سارة
    سالم سامي سامية سخاء سعاد سعدية سلاف سلوى سليم سماح سمر سمير سميرة سندس سهام سهى سهير سهيلة سوزان سوسن شادي شادية شاكر شذى شروق شريفة شهاب شهيرة شوقي شيخة صابر صابرين صباح صبري صفاء صفوان ضحى ضياء طارق طلال عائشة عائدة عادل عاطف عامر
    عباس عبلة عبيدة عدنان عدي عزة عزيزة عصام عطية عفراء عقيل علاء عماد عمار عواطف غازي غالب غالية غدير غيث فاتن فادية فاروق فايز فتحي فتحية فخري فراس فردوس فرح فرحان فريد فضيلة فوزي فوزية فيحاء قصي قيس كاظم كامل كرم كرمة كفاح لبيب لميس لولوة ليان ليث
    ليلى لينا لؤي ماجد ماجدة مازن مالك ماهر مايسة مجد مجدي محسن مختار مراد مرام مرزوق مروة مريم مشاري مشعل معاذ معن مناف منار منال منذر منصور منيرة مها مهدي موسى مي ميادة ميار ميس نائل ناجي نادين ناهد نبراس نبيلة نجاة نجيب نجود نزيه نصر نضال
    مدحت نجدت عفيف عفيفة زهرة بنان حيان سبأ عبدو بندر تركي نايف سطام هيفاء لمى لجين جوري تالا تالين ميرا لارا رهام ريناس نسيبة صهيب أواب أسامة أيمن مؤيد مؤمن مصعب معتصم مهند نعمان نعيم نعيمة نمر نواف نورة نوف نيفين هادي هاشم هالة هبة هدى هديل هزار هشام هلا هند هنادي هويدا هيام هيثم وائل وجدي وحيد ورد وسام وسن وضاح وفاء ولاء وليد ياسر ياسمين يارا يسرى يعقوب يمنى يوسف يونس قاسم بسام حسام وسيم عبدالله عبدالرحمن""".split())
_AR_HONOUR = (r"(?:السيدة?|الآنسة|الدكتورة?|دكتورة?|الأستاذة?|أستاذة?|المهندسة?|المحامية?|الشيخ|الضابط|المحقق|العقيد|النقيب|الرائد|المقدم|القاضي|الكابتن|الحاجة?)")
# (may the name be one that no list knows, pattern)
_AR_SPOTS = [(free, re.compile(p)) for free, p in (
    (True, rf"(?<!{_AR})و?{_AR_KIN}[ ](?P<n>(?!ال|است|أ{_AR}+ه{_AR_END}|ي{_AR}{{3}}){_AR_ONE}){_AR_END}"),
    (True, rf"(?<!{_AR})[وفبل]?{_AR_HONOUR}[ ](?P<n>{_AR_ONE}(?:[ ](?:ال|بن[ ]|بنو[ ]|آل[ ]|أبو[ ]|ابو[ ]){_AR}{{3,}})?){_AR_END}"),
    (False, rf"(?<!{_AR})[وفبل]?{_AR_ROLE}[ ](?P<n>{_AR_NAME}){_AR_END}"),
    (True, rf"(?<!{_AR})(?:عائلة|آل|أسرة)[ ](?P<n>(?:(?:بنو|آل|أبو|ابو)[ ])?{_AR}{{3,}}(?:[ ]بن[ ]{_AR}{{2,}}(?:[ ]{_AR}{{3,}})?)?){_AR_END}"),
    (True, rf"(?<!{_AR})(?:قال|قالت|ذكر|ذكرت|أكد|أكدت|أخبر|أخبرت|أخبري|أضاف|أضافت|أوضح|أوضحت)[ ](?P<n>(?!ال){_AR_ONE}(?:[ ]ال{_AR}{{3,}})?)[ ](?=[ب]?[أإ]ن(?:ه|ها|ك|ي|نا)?[ ])"),
    (True, rf"(?<!{_AR})(?:ضد|باسم|من[ ]قبل|بمساعدة|بقلم|برفقة|بحضور|بتوقيع|المرفوعة[ ]من|المقدمة?[ ]من|المدير[ ]العام|كتب[ ]المقال|وقعها|وقعه|صاحبة?[ ](?:الشقة|المحل|البيت|المنزل|الحساب|السيارة))[ ](?P<n>(?!ال){_AR}{{3,}}(?:[ ]{_AR}{{2,}}){{1,2}}?)"
           rf"(?=[ ]?(?:[،,.؟!\n]|$)|[ ](?:من|في|على|ضد|إلى|عن|اليوم|أمس|رفض\w?|طلب\w?|قال\w?|ب{_AR}{{3,}})(?!{_AR}))"),
    (True, rf"(?:^|\n)[ ]*(?:من|إلى|التوقيع|توقيع|المرسل|المستلم)[ ]?:[ ]?(?P<n>(?!ال){_AR}{{3,}}(?:[ ]{_AR}{{2,}}){{1,3}})(?=[ ]*(?:\n|$))"),
    (True, rf"(?<!{_AR})(?:معك|معكم|تزوج|تزوجت|ذكّر|ذكر|أخبر|بلغ|كلم|اسأل)[ ](?P<n>(?!ال){_AR}{{3,}})(?=[ ](?:من[ ](?:المحل|شركة|قسم|مكتب|الشركة|البنك)|و?[ ]?(?:ب|أن|عن)))"),
    (True, rf"(?<!{_AR})و?(?:اقترح|اقترحت|عارض|عارضت|أجاب|أجابت|حضر|حضرت|غاب|غابت|وصل|وصلت|غادر|غادرت|سافر|سافرت|استقال|استقالت|توفي|توفيت|اتصل[ ]بي|اتصلت[ ]بي|(?:درست|سافرت|تحدثت|تكلمت|عملت|اجتمعت)[ ]مع|التقيت|قابلت)[ ](?P<n>(?!ال){_AR}{{3,}}[ ]{_AR}{{3,}})"
           rf"(?=[ ]?(?:[،,.؟!\n]|$)|[ ](?:من|في|على|ضد|إلى|عن|و|اليوم|أمس|ليلة|غدا|قبل|بعد|صباح|مساء|ال|ب{_AR}{{3,}}))"),
    (True, rf"(?:^|(?<=[.!؟][ ])|(?<=\n))(?P<n>(?!ال|مرحبا|أهلا|حسنا|نعم|طيب|شكرا|عفوا|لا|سلام|تمام|طبعا|أكيد|ممتاز|رجاء|آسف|لحظة|بصراحة|عذرا|حاضر){_AR}{{3,}})،[ ](?=(?:هل|أين|متى|كيف|لماذا|تعال|لو[ ]سمحت|من[ ]فضلك)(?!{_AR}))"),
    (False, rf"(?<!{_AR})و(?P<n>{_AR_NAME}){_AR_END}"),
    (False, rf"(?:^|(?<=[\n.،] )|(?<=\n))(?P<n>{_AR_NAME})(?=[ ]?:)"),
    (True, rf"(?<!{_AR})يا[ ](?P<n>(?!ال){_AR_ONE})(?=[ ]?[،,!؟\n]|[ ]?$)"),
    (True, rf"(?<!{_AR})(?:{_AR_ROLE}|قال|جاء|حضر|مع|إلى|حسب|كلام|و|ثم|رد)?[ ]?و?(?P<n>(?!ال){_AR}{{3,}}[ ](?:بن|بنو|آل|أبو|ابو)[ ]{_AR}{{3,}}){_AR_END}"),
    (True, rf"(?<!{_AR})[لبو]ـ[ ]?(?P<n>(?!ال){_AR}{{3,}}(?:[ ]ال{_AR}{{3,}})?){_AR_END}"),
    (True, rf"(?<!{_AR})(?:المريضة?|العميلة?|الطالبة?|الموظفة?|المواطنة?|الطفلة?)[ ](?P<n>(?!ال){_AR}{{3,}}(?:[ ]{_AR}{{3,}})?)(?=[،,][ ]?(?:\d|[\u0660-\u0669]|البالغ|عمر))"),
    (False, rf"(?<!{_AR})(?:{_AR}{{1,12}}[ ])(?P<n>{_AR_NAME}){_AR_END}"),
    (False, rf"(?<!{_AR})(?:{_AR}{{1,12}}[ ])(?:[ولبف]ـ?)(?P<n>{_AR_NAME}){_AR_END}"),
    (False, rf"(?:^|[\n،.:؛(][ ]?)(?P<n>{_AR_NAME}){_AR_END}"),
)]
_AR_NOT = _AR_STOP | set("""المدعي المدعى المدعية المتهم المتهمة المجني الشركة شركة بنك وزارة مكتب مؤسسة هيئة إدارة ادارة محكمة قسم يستقبل يوم مساء صباح عام شهر سنة تقدم خدمات خدمة عائلته عائلتها عدم قبل بعد جميع كل بعض أي اي نفس نفسه مجهول مجهولين قرار طلب حساب رقم مدير جماعة شباب ثانية أخرى اخرى تفضل تفضلي المحال المُحال المستشار الرائد النقيب العقيد المقدم الضابط المحقق النور الخير الجنسية السجل المدني تاريخ الأحكام الميلاد الشاهد السائق الدكتور الدكتورة الأستاذ الأستاذة السيد السيدة المهندس المهندسة المحامي المحامية أنه إنه أنها إنها بأنه بأنها أنهم لي له لها لنا لهم لك لكم هذا هذه ذلك تلك كل بعض جميع أحد شخص الشخص العميل الموظف المدير الطبيب المريض الطالب الأب الأم الأخ الأخت الجار الناس الرجل المرأة الولد البنت البيت المنزل الشركة المكتب الفريق القسم البنك
    المحكمة الشرطة الوزارة الوزير الرئيس الملك الأمير الله ربي سيدي سيدتي أخي أختي عزيزي صديقي أبي أمي الأصل الأصلي الأول الأولى الثاني الجديد الجديدة العام العامة المسؤول المختص المذكور المعني السابق الحالي القانون النظام العقد الاتفاق الطلب الخطة الجدول رقم
    حاضر جدا كثيرا جزيلا أيضا أمس اليوم غدا الآن قبل بعد عند عندما لأن لكن حتى كما حيث لدى مرة ثم أو أي أين كيف متى ماذا لماذا نعم المساء الصباح الظهر الليل مكتب شركة قسم إدارة مدرسة جامعة مستشفى مدينة شارع حي منزل بيت سيارة رسالة بريد هاتف موعد طلب تقرير اجتماع
    الكريم المحترم المحترمة العزيز العزيزة الفاضل الفاضلة والمعلمين والموظفين أنك إنك أنني إنني أننا إننا بأن بأنك إلى على الهاتف البريد الموعد الأمر الموضوع السعر المبلغ الحاجة الحالة السعودي السعودية المصري المصرية القادم القادمة الماضي الماضية معي معه معها معنا فيه فيها منه منها عليه عليها بشكل بسبب نفسه نفسها""".split())

_JA_BEFORE = (r"(?:娘|息子|妻|夫|母|父|兄|弟|姉|妹|祖母|祖父|叔父|叔母|友人|友達|同僚|隣人|長男|次男|長女|次女|孫|恋人|婚約者)の")
_JA_JOB = r"(?:医師|看護師|担任|上司|部下|担当|社員|記者|店長|監督|選手|秘書|講師|教授|通訳|容疑者|被害者|被告|原告|証人|弁護士|患者)の"
_JA_AFTER = r"(?=さん|さま|様|氏|先生|くん|君|ちゃん|っち|ちん|たん|殿|選手|容疑者|は|が|を|に|と|も|の|へ|から|、|。|，|\n|[（(]|$|です|という|先輩|後輩)"
_PLACE_AFTER = re.compile(r"(?:空港|駅|市|区|県|町|村|店|大学|神社|寺|公園|病院|支店|高校|小学校|中学校|工場|通り|川|山)$")
# What given names end in, two or three characters
_JA_SHAPE = f"[{_H}]{{1,2}}(?:子|美|恵|香|奈|菜|花|郎|朗|太|介|輔|助|平|彦|雄|夫|男|樹|也|哉|斗|翔|一|代|江|穂|葉|那|衣|海|音|織|乃|斗|真)"
_JA_KANA = ("(?:あすか|さくら|ひかり|ひかる|かおり|かおる|さおり|しおり|みゆき|みどり|めぐみ|まゆみ|まゆ|まり|まりこ|ゆかり|ゆき|ゆみ|ゆうこ|あゆみ|あかり|あかね|あおい|あい|あや|あやか|いずみ|えり|えみ|かな|かほ|くみこ|こころ|さとみ|さやか|しずか|すみれ|ちひろ|つばさ|なつみ|なな|のぞみ|はるか|はな|ひなた|ひろみ|"
            "ふみ|まこと|みく|みか|みき|もも|ももか|りか|りさ|りん|るみ|れいこ|わかな|つよし|たけし|たかし|ひろし|ひろき|ゆうき|だいすけ|けんた|しんじ|はじめ|まさる)")
_JA_GIVEN = f"(?:[{_H}]{{1,3}}|[\u3041-\u309f]{{2,4}}|[\u30a1-\u30fc]{{2,6}})"
_JA_SPOTS = [re.compile(p) for p in (
    rf"(?<=[(（])(?P<n>{_JA_SHAPE})(?=[)）])", rf"(?:いたします。|ください。|ありがとうございました。|以上、?)[ \n]{{1,2}}(?P<n>{_JA_SHAPE})(?=[ ]*(?:\n|$))",
    rf"{_JA_JOB}(?P<n>(?:{_JA_LAST})[ ]?{_JA_GIVEN}){_JA_AFTER}",
    rf"{_JA_BEFORE}(?P<n>(?:{_JA_LAST})[ ]?{_JA_GIVEN}|{_JA_GIVEN}){_JA_AFTER}",
    rf"(?<![{_H}\u30a1-\u30fc])(?P<n>[{_H}]{{1,4}}|[\u30a1-\u30fc]{{2,6}})(?=ちゃん|くん|っち|さん(?:は|が|に|を|と|も|の|へ|から|、|。|で))",
    rf"[「『\"](?P<n>[{_H}]{{1,3}}|[\u3041-\u309f]{{2,5}}|[\u30a1-\u30fc]{{2,6}})(?=ちゃん|くん|っち|さん)",
    rf"(?:あだ名|ニックネーム|愛称|呼び名|通称)(?:は|が|:|：)[「『]?(?P<n>[{_H}{_K}]{{1,6}}?)(?=です|だ|で|」|』|。|、|っち|と|\n|$)",
    rf"(?P<n>(?:{_JA_LAST})[ ]?{_JA_KANA})(?![\u3041-\u309f]{{0,2}}(?:い|く|ない)(?![{_H}]))",
    rf"(?<![{_H}{_K}])(?P<n>(?:{_JA_LAST})[ ]?[{_H}]{{1,3}})(?=氏?(?:は|が|を|に|と|も|の|へ|から|、|。|です|と申|によ|さん|様|（|\())",
    rf"(?:^|[。、！？\n「（(はがをにでと])(?P<n>{_JA_LAST})(?=です。|と申します|さん|様|氏|先生|部長|課長|係長|社長|主任|くん|君|殿|も了承|に確認|まで(?:ご連絡|お願い))",
    rf"(?:私は|わたしは|名前は|こちらは|司会は|講師は|担当は|会議は|、|と|。)(?P<n>(?:{_JA_LAST})[ ]?[{_H}]{{1,3}})(?=が|は|と|も|氏|さん|、|。|です|を)",
)]
_JA_NOT = set("""皆 様 さま 先生 東京 大阪 京都 千葉 福岡 福島 長野 石川 山口 宮崎 お客 お子 奥 赤 客 子 お母 お父 母 父 兄 姉 弟 妹 息子 娘 神 医者 看護師 店員 運転手 職人 業者 大家 隣 誰 何 本人 方 人 本 中 上 下 前 後 山 川 森 林 原 金 東 西 南 北 所 家 国 市 村 町 先 手 足 目 心 名前 住所 電話 病気 仕事 学校 会社 入院 手術 誕生日 結婚 担任 卒業 写真 部屋 車 服 薬 意見 希望
    症状 状態 検査 治療 場合 問題 関係 協力 同意 説明 紹介 名義 口座 年齢 健康 容体 様子 体調 実家 友人 勤務先 職業 負担 責任 権利 代理人 代わり 皆様 各位 お医者 新人 先輩 後輩 社長 部長 課長 店長 おば おじ おばあ おじい お嬢 お兄 お姉 うさぎ パン屋 花屋 本屋 魚屋 八百屋 肉屋 お手伝い 弁護士 教授 記者
    来月 来年 今年 今日 明日 昨日 最近 全員 一人 二人 三人 両親 家族 自分 姿 声 顔 話 死 夢 世話 弁当 分 件 国籍 性別 職場""".split())

# Chinese: a common last name and one or two characters, where the words on both sides belong to a person
_ZH_TOP = "王李张刘陈杨赵黄周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文庞樊兰殷施陶洪翟安颜倪严牛温芦季俞章鲁葛伍韦申尤毕聂焦向柳邢岳齐梅莫庄辛管祝左涂谷祁舒耿牟詹关苗凌费纪靳盛童欧甄曲成游阳裴阴桂佟占尚华应楼车古晏晁宗蒲桑慕连沙卓蔺屠池郁胥苍闻党翁荀羊惠麻强柴瞿阮柯梅盖丛岑薄宿巩滕井查荆游竺权边蔚逯别庞"
_ZH_BEFORE = (r"(?:我叫|名叫|叫做|我是|我姓|本人|联系|致电|转告|告诉|通知|请|请问|感谢|谢谢|麻烦|尊敬的|亲爱的|客户|患者|病人|用户|顾客|员工|同事|学生|老师|医生|护士|律师|经理|主任|记者|司机|房东|租客|业主|投诉人|申请人|收件人|联系人|证人|被告|原告|甲方代表|乙方代表|代表|授权|委托|"
              r"由|与|和|跟|给|向|被|让|叫|找|对|把|为|及|以及|母亲|父亲|妈妈|爸爸|妻子|丈夫|儿子|女儿|哥哥|弟弟|姐姐|妹妹|朋友|邻居|室友|同学|教练|主持人?|经核实，|据|昨天|今天|上周|交给了?|移交给了?|送给了?|来自|、)")
_ZH_AFTER = (r"(?:说|表示|申请|提交|来电|签字|签名|签署|签收|签订|先生|女士|小姐|老师|医生|律师|经理|主任|同学|师傅|昨天|今天|明天|上周|下周|已经?|住在|出生|在|的(?:电话|手机|地址|账户|护照|身份证|邮箱|订单|病历|生日|帮助|意见|家|车|妻子|丈夫|儿子|女儿|母亲|父亲)|购买|支付|反映|投诉|要求|"
             r"主持|参加|出席|负责|代班|代为|确认|报道|建议|态度|可以|会|将|也|都|一起|来|去|正在|告诉|通知|认为|同意|回复|联系|。|，|,|！|!|；|;|？|、|和|与|及|\n|$|（|\()")
# Further characters of given names
_ZH_OFTEN = _ZH_GIVEN | _ZH_SURE | set("花帅畅芹丹彪勤柱雄超莺欢倩宗翠巧娇蝶绣锁栋楼钢铁壮猛霸晗煦忻珑")
_ZH_ONE = re.compile(rf"(?:{_ZH_BEFORE}|(?<![{_H}]))(?P<n>(?:{_ZH_DOUBLE})[{_H}]{{1,2}}?|[{_ZH_TOP}][{_H}]{{1,2}}?)(?={_ZH_AFTER})")
# Words of every day that start with one of these characters, beyond the lists of the other files
_ZH_COMMON = set("""大家 谢大 美元 万美 文明 高明 方正 安宁 安康 安稳 安心 温柔 温和 和平 平和 平安 宁静 康健 严明 严峻 严肃 成立 成长 成熟 成华 明明 明亮 明朗 金山 金华 金子 金星 江山 江南 江东 江北 江海 海洋 海军 石英 石林 石头 方明 田园 田野 林海 林业 水平 华丽 华东 华南 华北 华中 雷雨 云南 万千 乐意 乐园 高兴 高雅 高杰 时光 时尚 时新 季军 冠军 夏天 夏日 秋天 秋冬 冬天 白天 白云 白雪 黄河 黄山 阳春 阳光 阳台 哲学 哲學 方哲 民国 民國 成员 成果 成本 成交 成绩 于此 方可 方式 方面 方案 方便 方法 方才 方圆 高管 高层 高价 高额 高度 高级 高校 高手 高考 关键 关于 关系 关心 关注 安排 安全 安装 时间 马上 何时 何人 何处 何种 万一 万事 常规 常见 向导 应当 应该 应付 应收 应急 应聘 车位 车间 车辆 车票 车队 车站 古代 尚未 尚可 尚需 华语 楼上 楼下 楼层
    阴天 阴影 阴性 桂花 占用 占比 金额 金融 金钱 金属 白天 白班 石材 田地 任务 任何 任职 任意 余额 余款 江苏 江西 文件 文档 文化 文本 文字 文员 计划 易用 易碎 严格 严重 温度 温馨 施工 申请 申报 申诉 管理 管道 祝您 祝好 祝福 左右 左边 游客 游戏 游泳 成功 成立 成年 段落 贺卡 顾客 顾问 陆续 单位 安心 安静 康复 平台 明天 明确
    费用 纪录 纪念 盛大 曲线 曲目 阳台 阳光 阳性 钱包 钱款 史料 武器 武汉 夏天 夏季 秦皇 孔子 孟子 庄重 莫非 莫名 黄金 黄色 黄昏 周末 周一 周二 周三 周四 周五 周六 周日 周年 周期 周围 周边 周转 张贴 张开 许可 许多 许久 曾经 程序 程度 叶子 谢意 谢谢 陈述 陈列 余下 雷雨 梁柱 朱红 罗列 郑重 唐朝 宋朝 汉朝 毛利 毛重 邮件 白银 严禁
    路线 项目 向前 向后 谈话 和解 常用 常年 乔迁 左侧 文具 文明 章程 章节 季度 季节 章鱼 童装 焦点 苗木 牛奶 牛肉 石油 杜绝 申明 梅雨 林业 胡说 温暖 温泉 凌晨 欧元 欧洲 游览 安保 安检 安置 高温 高峰 高新 高效 高速 高清 高铁 白色 白酒 华为 华东 华南 华北 江南 江北 汤圆 叶片 丁香 田径 方向 方言 方位 金牌 龙头 龙虾 万元 于是 关闭 关怀 关联 关机 关税""".split())

_PT_KIN = (r"(?:m[ãa]e|pai|irm[ãa]o?|filh[oa]|mulher|marido|espos[oa]|av[óôo]|ti[oa]|prim[oa]|sobrinh[oa]|net[oa]|amig[oa]|colega|namorad[oa]|vizinh[oa]|noiv[oa]|sogr[oa]|cunhad[oa]|companheir[oa]|afilhad[oa]|padrinho|madrinha)")
_PT_JOB = (r"(?:enfermeir[oa]|m[ée]dic[oa]|professora?|advogad[oa]|doutora?|engenheir[oa]|secret[áa]ri[oa]|utente|paciente|doente|vendedora?|gerente)")
_NL_KIN = (r"(?:moeder|vader|broer|zus|zusje|broertje|zoon|dochter|vrouw|man|oma|opa|tante|oom|neef|nicht|vriend|vriendin|collega|buurman|buurvrouw|partner|verloofde|kleinzoon|kleindochter|baas|schoonmoeder|schoonvader|verpleegkundige|verpleegster|arts|huisarts|advocaat|docent|juf|meester|patiënt|getuige|medewerker|medewerkster|chauffeur|ingenieur)")
_LW = rf"[{_UPPER}][a-zß-öø-ÿ]+(?:-[{_UPPER}][a-zß-öø-ÿ]+)?"
_LFULL = rf"{_LW}(?:[ ](?:{_PARTICLE}[ ]){{0,3}}{_LW}){{0,4}}"
_WEST_SPOTS = [re.compile(p) for p in (
    rf"\b(?:[oaOA]|[Aa]o|[Àà])[ ]{_PT_JOB},?[ ](?P<n>{_LFULL})(?![\w])",
    rf"\b(?i:{_PT_KIN})(?:[ ](?:d[aeo]s?)[ ]|,?[ ](?:chamad[oa][ ])?|,[ ]a?o?[ ]?)(?P<n>{_LFULL})(?![\w])",
    rf"\b(?i:{_NL_KIN})(?:[ ]van|,|[ ]heet|[ ]genaamd)?[ ](?P<n>{_LFULL})(?![\w])",
    rf"\b(?i:chamo-me|me chamo|o meu nome [ée]|meu nome [ée]|sou [oa]|fale com [oa]|falei com [oa]|falar com [oa]|liga (?:ao|[àa])|ligue para [oa]|diz (?:ao|[àa])|diga (?:ao|[àa])|avisa [oa]|avise [oa]|pergunta (?:ao|[àa])|pergunte (?:ao|[àa])|segundo [oa]|"
    rf"de acordo com [oa]|obrigad[oa],|valeu,|ol[áa],?|oi,?|bom dia,?|boa tarde,?|boa noite,?|abra[çc]os,|beijos,|cumprimentos,)[ \n](?P<n>{_LFULL})(?![\w])",
    rf"\b(?i:mijn naam is|ik ben|ik heet|hij heet|zij heet|ze heet|bel|vraag(?: het)?(?: aan)?|zeg tegen|zeg het tegen|volgens|namens|groetjes,?|groeten,?|hoi|hallo|dag|goedemorgen|goedemiddag|beste|lieve|bedankt,?|dank je(?: wel)?,?|familie|meneer|mevrouw|dokter|dhr\.|mevr\.|mw\.)[ \n]"
    rf"(?P<n>(?:{_PARTICLE}[ ]){{0,3}}{_LFULL})(?![\w])",
    rf"(?:^|\n)[ \t]*[\[(]?\d{{1,2}}[:.]\d{{2}}(?:[:.]\d{{2}})?[\])]?[ ]?[-–]?[ ]?(?P<n>{_LFULL})(?=[ ]?:)",
    rf"(?<!\w)(?P<n>[{_UPPER}]\.[ ]?(?:{_PARTICLE}[ ]){{1,3}}{_LW})(?!\w)",
    rf"(?:^|(?<=\n)|(?<=[.!?][ ]))(?P<n>{_LW})[ ](?i:zei|zegt|vroeg|vraagt|belde|belt|schreef|antwoordde|komt|kwam|heeft|wil|wilde|vertelde|vindt|denkt|woont|werkt|stuurde|disse|diz|falou|perguntou|respondeu|ligou|telefonou|escreveu|acha|quer|mora|trabalha|chegou|saiu|pagou|assinou)(?!\w)",
    rf"(?:^|(?<=\n)|(?<=[.!?][ ]))(?P<n>{_LW}),[ ](?i:waar|ben je|kun je|kan je|heb je|weet je|wil je|hoe|onde|podes?|pode|consegues|tudo bem|est[áa]s|cad[êe]|voc[êe]|tens|j[áa])(?!\w)",
)]
_WEST_NOT = set("""Perfeito Claro Ótimo Certo Obrigado Obrigada Exato Entendido Combinado Beleza Legal Excelente Software Hardware Organisatie Bedrijf Afdeling Organização Organisation Prima Goed Perfect Uitstekend Inderdaad Begrepen Precies Ontem Hoje Amanhã Depois Antes Agora Assim Aqui Ali Também Então Mas Porque Gisteren Vandaag Morgen Straks Later Toen Eerst Vervolgens Ook Maar Want Omdat Als Wanneer Zo Soms Vaak Altijd Nooit Atendente Suporte Assistente Agente Operador Sistema Utilizador Usuário Usuario Bot Agent Support Medewerker Assistent Systeem Chatbot Admin User Customer Client Assistant System Gebruiker Oi Olá Hoi Hallo Dag Deus Senhor Senhora Cliente Clientes Equipa Equipe Todos Todas Colegas Amigos Pessoal Doutor Doutora Mundo Banco Empresa Portugal Brasil Lisboa Porto Internet Governo Presidente Ministro Diretor Gerente Professor Professora Estado Lei
    Klant Klanten Collega Collegas Allen Allemaal Iedereen Mensen Heer Mevrouw Meneer Dokter Directeur Nederland Amsterdam Rotterdam Koning Politie Gemeente Bank Regering Minister School Mama Papa Mam Pap Oma Opa Hij Zij Het Dit Dat Die Deze Niemand Wie Wat Er Men Alles Iemand Jullie Een De Ik Je We Wij
    Ele Ela Eles Elas Isto Isso Quem Ninguém Alguém Tudo Nada Como Quando Onde Onze Mijn Uw Geachte Lezer Leden Ouders Studenten Team Bezoeker Gebruiker Huurder Patiënt Você Vocês Também Não Sim Ja Nee Nu Dan Daarna Hier Daar Este Esta Esse Essa Aquele Aquela
    Janeiro Fevereiro Março Abril Maio Junho Julho Agosto Setembro Outubro Novembro Dezembro Januari Februari Maart April Mei Juni Juli Augustus September Oktober November December Maandag Dinsdag Woensdag Donderdag Vrijdag Zaterdag Zondag Bom Boa Dia Noite Tarde Obrigado Obrigada""".split())


# What may stand beside a name inside a sentence, where there are no spaces: "由林军主刀", "与温秀华离婚"
_ZH_SIDE = (rf"(?:(?<![{_H}])|(?<=[由和与跟同给向对被把让叫因找问陪替及是了的任祝问])|(?<=[姐妹哥弟爸妈])|(?<=本人)|(?<=[员师者手友生主东长店])的?|(?<=[店家班组部]的)|(?<=老板)|(?<=同学)|(?<=朋友))")
_ZH_THEN = (rf"(?:(?![{_H}])|(?=[和与跟同及在已不将会是说把被从向到来去发给也都还曾正现未的当打昨今明没帮很请，]|建议|反对|表态|主刀|主持|离婚|结婚|点了|坐在|提出|获得|负责|担任|拒绝|认为|指出|介绍|回答|告诉|要求|同意|打了|买了|写的|的(?:母亲|父亲|妻子|丈夫|儿子|女儿|家|电话|手机|钥匙|车|帮助)))")
_ZH_FREE = re.compile(rf"{_ZH_SIDE}(?P<n>(?:{_ZH_DOUBLE}|[{_ZH_TOP}])[{_H}]{{1,2}}?){_ZH_THEN}")
_ZH_LONG = re.compile(rf"(?P<n>[{_ZH_TOP}][{_H}]{{2}})(?:{_ZH_THEN})|{_ZH_SIDE}(?P<m>[{_ZH_TOP}][{_H}]{{2}})")
_JA_ALONE = re.compile(rf"(?<![{_H}{_K}])(?P<n>{_JA_LAST})(?=さん|くん|君|様|氏|ですが|です。|と申|と言|の両名|の[二三四五]名|、(?:{_JA_LAST})の)|(?<=、)(?P<m>{_JA_LAST})(?=の両名|の[二三四五]名)|(?:隣|大家|新人|担当|同僚|上司|部下|同期|受付|店長|営業|経理)の(?P<k>{_JA_LAST})(?![{_H}])")
_JA_LAST_WORDS = set("林 森 原 星 東 南 西 北 関 堀 辻 谷 岡 浜 堤 泉 滝 峰 島 山口 福島 千葉 宮崎 石川 長野 福岡 秋田 富山 岡山 松本 山形 大分 長崎 熊本 大津 高松 松山 川崎 上野 中野 大野 品川 川口 水戸 豊田 本田 本間 小島 大島 中島 大川 小川 三宅 中山 青山 目黒 神田 池袋 渋谷 大谷 平野 大塚 田原 土屋 東海 中央 中間 平井 前川 小山 大山 高山 黒川 白川 横山 丸山 和田 岩手 宮城 横浜 小松 日野 柏 堺 奈良 中原 清水".split())
_JA_LEFT = rf"(?:(?<![{_H}\u30a1-\u30fc])|(?<=[昨今本][夜日朝晩])|(?<=[先今来][日週月年])|(?<=明日)|(?<=当時))"
_JA_BESIDE = re.compile(rf"{_JA_LEFT}(?P<n>{_JA_LAST})(?=[はがをにへとも、。：:]|の(?!中)|[ \u3000]|$|\n)")
_JA_WHOLE = re.compile(rf"{_JA_LEFT}(?P<n>(?:{_JA_LAST})(?:[ \u3000](?:[{_H}]{{1,3}}|[\u3041-\u309f]{{2,4}}|[{_H}\u3041-\u309f]{{2,4}})|[\u3041-\u309f]{{3}}|[{_H}]|[\u3041-\u309f]{{1,3}}[子美香代枝江]|[{_H}][\u3041-\u309f][{_H}]))(?=[はがをにもへの、。]|から|より|まで|さん|様|氏|と(?![{_H}])|$|\n)")
_JA_HEADS = set("家 様 氏 君 殿 店 町 市 駅 区 県 川 山 橋 村 島 城 寺 園 館 院 校 社 線 型 式 流 派 組 班 側 宅 邸 湖 港 沢 谷 丘 台 東 西 南 北 中 上 下 前 後 内 外 産 製 焼 牛 茶 酒 米 議 長 員".split())
_JA_CALL = re.compile(rf"(?:^|(?<=[\n。！？「]))(?P<n>[{_H}]{{1,2}}(?:子|美|恵|香|奈|菜|郎|介|輔|也|哉|斗|樹|人|翔))、(?=お誕生日|おめでとう|ありがとう|ごめん|元気|[^、。\n]{{1,20}}(?:の[？?]|か[？?]|て。|なさい|ね[。！]|よ[。！]|[？?]))")
_JA_THINGS = set("時代 世代 現代 様子 格子 椅子 帽子 菓子 電子 女子 男子 王子 調子 息子 迷子 青菜 白菜 野菜 大人 個人 本人 主人 他人 友人 知人 新人 外人 夫人 婦人 老人 成人 美人 法人 素人 玄人 一人 二人 三人 何人 全人 双子 弟子 餃子 原子 分子 粒子 冊子 獅子 利子 黄美 賛美 甘美 優美 新郎 線香 仲介 紹介 厄介 魚介 樹 人 子".split())


def _spots(text: str) -> Iterator[Span]:
    def chinese(m):
        v = m["n"]
        return v[:2] not in _ZH_WORDS and v[:2] not in _ZH_NOT and v[:2] not in _ZH_COMMON and v not in _ZH_WORDS | _ZH_NOT and (zh_name(v) or v[-1] in _ZH_SURE or len(v) > 1 and all(c in _ZH_OFTEN for c in v[1:]) or v[:2] in _ZH_DOUBLE.split("|"))

    if re.search(r"[\u4e00-\u9fff]", text):
        if not re.search(f"[{_K}]|曜|様|株式|御中|氏名|[課係]長", text):
            # "1. 整理档案 (国栋)"
            for m in re.finditer(f"(?<=[(（])(?P<n>[{_H}]{{2}})(?=[)）][ ]*(?:\n|$))", text):
                if all(c in _ZH_GIVEN for c in m["n"]) and m["n"] not in _ZH_WORDS | _ZH_NOT | _ZH_COMMON:
                    yield m.span("n")
            for m in _ZH_ONE.finditer(text):
                if chinese(m):
                    yield m.span("n")
            at = 0
            while m := _ZH_FREE.search(text, at):
                at = m.start("n") + 1
                if chinese(m) and all(c in _ZH_OFTEN for c in m["n"][1:]):
                    yield m.span("n")
            at = 0
            while m := _ZH_LONG.search(text, at):
                v, at = m["n"] or m["m"], m.start() + 1
                if all(c in _ZH_OFTEN for c in v[1:]) and not {v[:2], v[1:], v} & (_ZH_WORDS | _ZH_NOT | _ZH_COMMON):
                    yield m.span("n" if m["n"] else "m")
        else:
            for m in _JA_ALONE.finditer(text):
                yield m.span(m.lastgroup)
            for m in _JA_BESIDE.finditer(text):
                if m["n"] not in _JA_LAST_WORDS:
                    yield m.span("n")
            for m in _JA_WHOLE.finditer(text):
                if m["n"][-1] not in _JA_HEADS and not _PLACE_AFTER.search(m["n"]):
                    yield m.span("n")
            for m in _JA_CALL.finditer(text):
                if m["n"] not in _JA_THINGS and m["n"] not in _JA_NOT:
                    yield m.span("n")
            for p in _JA_SPOTS:
                for m in p.finditer(text):
                    v = m["n"].strip()
                    if v not in _JA_NOT and not _PLACE_AFTER.search(v) and not not_a_person(v) and not _NOBODY.fullmatch(v):
                        yield m.span("n")
    elif re.search(r"[\u3041-\u30ff]", text):
        for p in _JA_SPOTS:
            for m in p.finditer(text):
                if m["n"] not in _JA_NOT:
                    yield m.span("n")
    if re.search(f"[{_C}]", text):
        for p in _RU_SPOTS:
            for m in p.finditer(text):
                words = m["n"].split(" ")
                if not _RU_NOT.fullmatch(words[0]):
                    end = m.end("n") if len(words) == 1 or not _RU_NOT.fullmatch(words[1]) else m.start("n") + len(words[0])
                    yield m.start("n"), end
    if re.search(_AR, text):
        for free, p in _AR_SPOTS:
            at = 0
            while m := p.search(text, at):
                words = m["n"].split(" ")
                at = m.start("n") + len(words[0]) if free else max(m.start("n"), m.start() + 1)
                if not free:
                    size = _of_arabic_name(words)
                    if size:
                        yield m.start("n"), m.start("n") + len(" ".join(words[:size]))
                        at = m.start("n") + len(" ".join(words[:size]))
                elif words[0] not in _AR_NOT and not _NOBODY.fullmatch(words[0]) and not not_a_person(words[0]) and (words[0][0] not in "وبفل" or _listed(words[0])):
                    while len(words) > 1 and words[-1] in _AR_NOT:
                        words.pop()
                    yield m.start("n"), m.start("n") + len(" ".join(words))


def _bare(word: str) -> str:
    return re.sub(f"[{_MARKS}]", "", word)


def _listed(word: str) -> bool:
    return _bare(word) in _AR_MORE or _bare(word) in _AR_GIVEN


_AR_LABELS = {"أسماء", "سلامة", "رزق", "أمل", "جهاد", "شهادة", "ذكرى", "رضا", "نور", "آية", "عام", "رحمة", "دعاء", "حياة", "ملك", "خميس", "سعد"}
# Family names that are common from Morocco to the Gulf
_AR_FAMILY = ("ال(?:شمري|عتيبي|قحطاني|حربي|دوسري|غامدي|زهراني|مطيري|عنزي|سبيعي|عمري|شهراني|بلوي|جهني|رشيدي|عسيري|يامي|خالدي|هاجري|عجمي|ظفيري|كعبي|كتبي|منصوري|ظاهري|مهيري|نعيمي|شامسي|بلوشي|مزروعي|سويدي|رميثي|فلاسي|حمادي|هاشمي|حسيني|"
              "موسوي|بغدادي|بصري|موصلي|كربلائي|نجفي|عبيدي|جبوري|دليمي|ساعدي|زبيدي|طائي|ربيعي|تميمي|خزاعي|عامري|حلبي|حمصي|دمشقي|شامي|مصري|مغربي|تونسي|جزائري|ليبي|يمني|حجازي|نجار|حداد|خياط|صباغ|خطيب|خوري|عطار|حلاق|طحان|بيطار|سيد|شريف|"
              "مرزوقي|طرابلسي|قيرواني|صفاقسي|بوعزيزي|فاسي|إدريسي|ادريسي|علوي|بناني|تازي|وزاني|حسني|سلمي|ثقفي|قرشي|مالكي|أنصاري|انصاري|بخاري|ترمذي|رفاعي|صاوي|دسوقي|شاذلي|بدوي|جندي|شرقاوي|منشاوي|طنطاوي|شافعي|حنفي|نابلسي|مقدسي|غزاوي|خليلي|"
              "كرمي|تكريتي|راوي|عاني|حديثي|سامرائي|فتياني|زعبي|عبادي|عدوان|مجالي|حوراني|رواشدة|طراونة|حارثي|يافعي|صنعاني|عولقي|حضرمي|كثيري|معمري|حبسي|بوسعيدي|هنائي|وهيبي|ريامي|خروصي|سيابي|دوري|فهد|سالم|راشد|مري|كواري|نعيم|سليطي|مناعي|مسند|عطية)")
_AR_LINKS = {"بن", "ابن", "بنت", "بنو", "آل", "أبو", "ابو", "عبد"}
_AR_HALVES = {"الدين", "الله", "الرحمن", "العزيز", "الملك", "الكريم", "الرحيم", "الجليل", "القادر", "الحميد", "المجيد", "اللطيف", "الوهاب", "الرزاق", "الستار", "السلام", "الحكيم", "الحليم", "الرؤوف", "الغني", "الفتاح", "الناصر", "الهادي", "الواحد", "المنعم", "المطلب", "الحق", "الباسط", "الخالق"}


def _of_arabic_name(words: List[str]) -> int:
    """How many of these words are one name: a listed given name, more of them, and a family name."""
    bare = [_bare(w) for w in words]
    if not _listed(words[0]) and not (len(bare) > 1 and bare[1] in _AR_HALVES and bare[0] in {"عبد", "نور", "عز", "صلاح", "ناصر", "سيف", "شمس", "علاء", "ضياء", "بهاء"}):
        return 0
    size, family = 1, False
    while size < len(words):
        w = bare[size]
        if w in _AR_LINKS and size + 1 < len(words) and bare[size + 1] not in _AR_NOT:
            size, family = size + 2, True
        elif w in _AR_HALVES and size == 1 or _listed(w) and w not in _AR_NOT:
            size += 1
        elif w.startswith("ال") and len(w) > 4 and not family and w not in _AR_NOT and not _NOBODY.fullmatch(w) and not w.endswith(("ية", "ات", "ون", "ين")):
            size, family = size + 1, True
        else:
            break
    # "العمل الجيد سعيد", "حل جميل وكريم": one word that is also an adjective is not enough
    return size if family or size > 1 or bare[0] not in _AR_WORD_TOO | _AR_ALSO else 0


# Given names that are ordinary words too
_AR_ALSO = set("""سهل خميس مشرق ودود ترانيم بنفسج بارعة ربيع رزق سلامة سعد ثابت إيمان آية أسماء حبيب رفيق توفيق باسم جهاد فداء ولاء سلسبيل صلاح خلف خلود وجيه وسيلة أمل أفراح إخلاص إسراء إكرام إلهام ابتسام اعتدال انتصار بدوي بشاير بهاء تغريد تقى ثائر جلاء جواهر جوهرة حنين خليفة دعاء دلال ذكرى رجاء رحمة رضا روضة زكية سخاء سماح سمر شروق شهيرة صابر صباح صفاء ضحى ضياء عائدة عادل عاطف عزة عزيزة عطية علاء
    غالب غالية غدير غيث فاتن فرح فريد فضيلة فوزي كامل كرم كرمة كفاح مالك ماهر مجد محسن مختار مراد مرام مرزوق منار منصور مي ناجي نادر نجاة نجيب نجود نزيه نصر نضال نعيم نمر هادي هدى هيام هلا وحيد ورد وسام وسن ولاء وفاء حمدي باهر سالم سليم طلال شاكر راغب
    رابح فايز قيس معن منذر ماجد كريم سعيد حسن جميل صالح شريف أمين عزيز لطيف شهاب شهد هبة نور ملك ريم غازي أشرف أكرم أحمد أسعد أنور عام عمر صادق ثامر طاهر فاتح رائد رشيد شمس سيف بدر بيان حياة جهاد خالد ناصر عباس هاشم حازم حاتم حسام""".split()) - {"أحمد", "عمر", "خالد", "ناصر", "حسن", "ماجد", "هدى", "قيس", "عباس", "هاشم", "ريم", "سليم", "سالم", "حاتم", "حسام", "حازم", "منصور", "بدر", "طلال", "فايز"}


_PT_TEXT = re.compile(r"\b(?:não|você|uma?|para|com|está|são|dos?|das?|que|foi|ela?|pelo|pela|meu|minha|obrigad[oa]|morada|nome)\b", re.IGNORECASE)
_NL_TEXT = re.compile(r"\b(?:het|een|van|niet|voor|met|zijn|deze|naar|bij|wordt|graag|mijn|ik|je|naam|adres|groet|bedankt)\b", re.IGNORECASE)


def _western(text: str) -> Iterator[Span]:
    size = max(1, len(re.findall(r"[^\W\d_]+", text)))
    if max(len(_PT_TEXT.findall(text)), len(_NL_TEXT.findall(text))) * 12 < size:
        return
    for p in _WEST_SPOTS:
        for m in p.finditer(text):
            words = [w for w in m["n"].split(" ") if w[0].isupper()]
            if words[0] not in _WEST_NOT and not _NOBODY.fullmatch(m["n"]):
                yield m.span("n")


# --- Every later mention --------------------------------------------------------------------------------

_RU_ENDING = re.compile(r"(?:ого|ому|ыми|ими|ой|ей|ою|ею|ым|им|ом|ем|ём|ую|юю|ая|яя|ий|ый|ия|ии|ию|ы|и|а|я|у|ю|е|й|ь)$")
_RU_TAIL = r"(?:ого|ому|ой|ей|ою|ею|ым|им|ом|ем|ём|ую|ая|ий|ый|ия|ии|ию|ией|ием|ы|и|а|я|у|ю|е|й|ь)?"
_AR_SAME = {"ا": "[اأإآ]", "أ": "[اأإآ]", "إ": "[اأإآ]", "آ": "[اأإآ]", "ى": "[ىي]", "ي": "[ىي]", "ة": "[ةه]", "ه": "[ةه]"}
_MARKS = "\u064b-\u0655\u0670\u0640"


def _arabic(word: str) -> str:
    bare = re.sub(f"[{_MARKS}]", "", word)
    return f"[{_MARKS}]*".join(_AR_SAME.get(c, c) for c in bare) + f"[{_MARKS}]*"


def later_mentions(text: str, names: Iterable[Span]) -> Iterator[Span]:
    """First and last name apart, without the space, in every case and behind every prefix."""
    values = {text[a:b] for a, b in names if 1 < b - a < 60 and "\n" not in text[a:b]}
    russian, arabic, eastern = set(), set(), set()
    for v in values:
        if re.search(f"[{_C}]", v):
            russian |= {w for w in re.findall(r"[А-ЯЁ][а-яё]{2,}", v) if not _RU_NOT.fullmatch(w)}
        elif re.match(_AR, v):
            arabic.add(v)
        elif re.match(f"[{_H}{_K}]", v):
            eastern.add(v)
    for w in russian:
        stem = _RU_ENDING.sub("", w)
        if len(stem) < 3:
            stem = w if len(w) < 4 else w[:-1]
        # "Вера" and "Роман" are words as well, so not where every word has its capital
        start = r"(?<=[а-яё,][ ])" if _RU_WORD_TOO.match(w) else r"(?<![\w\-])"
        for m in re.finditer(rf"{start}{re.escape(stem)}{_RU_TAIL}(?!\w)", text):
            yield m.span()
    for v in arabic:
        words = v.split(" ")
        if words[0] in _AR_NOT:
            continue
        joined = f"[ {_MARKS}]{{0,2}}".join(map(_arabic, words))
        before = rf"(?<!{_AR})(?:و|ف|ب|ل|ك|وب|ول|فل)?ـ?"
        if len(words) > 1 or v.replace(" ", "") not in _AR_WORD_TOO:
            for m in re.finditer(rf"{before}(?P<n>{joined})(?!{_AR})", text):
                yield m.span("n")
        if len(words) > 1:
            for w in {words[0], words[-1]}:
                bare = re.sub(f"[{_MARKS}]", "", w)
                if len(bare) > 2 and bare not in _AR_WORD_TOO and bare not in _AR_NOT and (w == words[0] or bare.startswith("ال") and len(bare) > 4 or bare in _AR_GIVEN):
                    for m in re.finditer(rf"{before}(?P<n>{_arabic(w)})(?!{_AR})", text):
                        yield m.span("n")
    for v in eastern:
        words = re.split(r"[ \u3000・]+", v)
        whole = "".join(words)
        if len(whole) > 1 and whole not in _ZH_WORDS | _ZH_NOT | _ZH_COMMON and not (len(whole) < 3 and len(words) == 1 and whole in _JA_NOT):
            loose = r"[ \u3000・]?".join(map(re.escape, words if len(words) > 1 else [*whole]))
            if len(whole) > 2:
                for m in re.finditer(loose, text):
                    yield m.span()
            else:
                for m in re.finditer(loose + rf"(?={_ZH_AFTER}|{_JA_AFTER[3:-1]}|[\s:：|,)）])", text):
                    yield m.span()
        last = re.match(_JA_LAST, whole)
        parts = set(words) if len(words) > 1 else {whole[last.end():], last.group()} if last and last.end() < len(whole) and len(whole) > 2 else set()
        if re.fullmatch(f"[{_H}]{{3,4}}", whole) and not last:
            cut = 2 if whole[:2] in _ZH_DOUBLE.split("|") else 1
            parts |= {whole[cut:]}
        elif re.fullmatch(f"[{_H}]{{2}}", whole) and not last:
            # "文: 好的": one character, and only where somebody speaks or signs
            for m in re.finditer(rf"(?:^|\n|(?<=[.。!！?？][ ])|(?<=[(（]))(?P<n>{re.escape(whole[1])})(?=[:：)）]|[ ]*(?:\n|$))", text):
                yield m.span("n")
        for p in parts:
            if p and p not in _JA_NOT and p not in _ZH_WORDS and p not in _ZH_COMMON:
                one = len(p) == 1
                after = r"(?=さん|様|氏|先生|くん|君|ちゃん|殿|部長|課長|[:：)）」]|[ ]*(?:\n|$))" if one else f"(?![{_H}])|{re.escape(p)}(?=部長|課長|係長|社長|主任|先生|様|氏|君|殿|说|表示|今天|昨天|在|的|已)"
                for m in re.finditer(rf"(?<![{_H}]){re.escape(p)}{after}", text):
                    yield m.span()


# --- Addresses that were cut short ------------------------------------------------------------------------

_UF = "AC|AL|AP|AM|BA|CE|DF|ES|GO|MA|MT|MS|MG|PA|PB|PR|PE|PI|RJ|RN|RS|RO|RR|SC|SP|SE|TO"
_BR_END = re.compile(rf"(?:,?[ ](?:(?:[Aa]pto?|[Aa]partamento|[Bb]loco|[Bb]l|[Aa]p|[Ss]ala|[Cc]asa|[Cc]onj|[Aa]ndar|[Ll]ote|[Qq]uadra)\.?[ ]?[\dA-Z]{{1,5}}))*(?:[ ]?[,\-–]?[ ]?(?:d[aeo]s?[ ])?{_LFULL}){{0,3}}[ ]?[,\-–/][ ]?(?:{_UF})(?![A-Za-z])(?:[ ]?[,\-–]?[ ]?(?:CEP:?[ ]?)?\d{{5}}-?\d{{3}}(?!\d))?"
                     r"|[ ]?[,\-–][ ]?(?:CEP:?[ ]?)?\d{5}-\d{3}(?!\d)")
_PT_ADDRESS = re.compile(rf"(?<!\w)(?:Rua|R\.|Avenida|Av\.|Travessa|Tv\.|Praceta|Pra[çc]a|Largo|Estrada|Rodovia|Alameda|Beco|Cal[çc]ada|Quinta|Urbaniza[çc][ãa]o|Bairro|Ladeira|Viela|Conjunto|Via)[ ](?:(?:d[aeo]s?|e)[ ])?(?:{_LW}|\d{{1,2}}|[{_UPPER}]\.)(?:[ ](?:(?:d[aeo]s?|e)[ ])?(?:{_LW}|\d{{1,2}}(?=[ ]de)|[{_UPPER}]\.)){{0,5}}"
                         rf"(?:,?[ ](?:n\.?[ºo°]?[ ]?)?\d{{1,5}}[A-Za-z]?(?!\w)|,?[ ]s/n|,?[ ]lote[ ]\d+)(?:,?[ \-–]{{1,3}}(?:\d{{1,2}}\.?[ºª°](?:[ ]?(?:andar|[Ee]sq\.?|[Dd](?:to|ir|rt)\.?|[Ff]te\.?|[A-Z](?!\w)))?|r/c(?:[ ]?\w{{3}})?|(?:[Aa]pto?|[Aa]partamento|[Bb]loco|[Bb]l|[Aa]p|[Ss]ala|[Cc]asa|[Ff]ra[çc][ãa]o)\.?[ ]?[\dA-Z]{{1,5}}))*"
                         rf"(?:,?[ \-–\n]{{1,3}}\d{{4}}-\d{{3}}(?:[ ]{_LW}(?:[ ](?:(?:d[aeo]s?)[ ])?{_LW}){{0,3}})?)?")
_NL_ADDRESS = re.compile(rf"(?<!\w)(?:(?:[{_UPPER}][\w'’.\-]*|van|de|der|den|het|'t|op|aan|ten|ter|in|en|\d[eE])[ ]){{0,5}}[{_UPPER}]?[\w'’\-]+[ ]\d{{1,5}}(?:[ ]?-?[ ]?(?:bis|hs|huis|[A-Za-z]{{1,2}}|[IVX]{{1,4}}|\d{{1,4}}))?(?:[ ]*,[ ]*|[ ]*\n[ ]*|[ ]{{1,3}}|[ ][-–][ ])\d{{4}}[ ]?[A-Z]{{2}}(?![A-Za-z])"
                         rf"(?:[ ]*,?[ ]*(?:{_LW}|'[st]-{_LW})(?:[ ](?:(?:aan|den|de|op|bij|ter|over|en|van|het|a/d)[ ]){{0,2}}{_LW}){{0,3}}(?:[ ]\([A-Za-z]{{1,12}}\)?)?)?")
_RU_START = re.compile(rf"(?<!\d)\d{{6}},[ ](?:(?:г\.|город)[ ]?)?{_RU}(?:[ \-]{_RU}){{0,2}},[ ]$|(?<!\w)(?:г\.|город)[ ]?{_RU}(?:[ \-]{_RU}){{0,2}},[ ]$|(?<!\d)\d{{6}},[ ]{_RU}(?:[ ]{_RU})?[ ]?$")


def addresses_abroad(text: str, found: Iterable[Span]) -> Iterator[Span]:
    if re.search(r"\d{4}[ ]?[A-Z]{2}(?![A-Za-z])", text):
        for m in _NL_ADDRESS.finditer(text):
            # Not "Wij wonen op Dorpsstraat 4": the first word of a sentence and small words before the street
            lead = re.match(r"(?:(?:[A-Z][a-z]+[ ])?(?:op|aan|in|van|naar|te|is)[ ])+", m.group())
            start = m.start() + (lead.end() if lead else 0)
            if text[start:m.end()].strip():
                yield start, m.end()
    if re.search(r"(?:Rua|R\.|Av|Tv\.|Tra|Pra|Largo|Estr|Rod|Alam|Beco|Cal|Quinta|Urb|Bairro|Lad|Vie|Conj|Via)", text):
        for m in _PT_ADDRESS.finditer(text):
            tail = _BR_END.match(text, m.end())
            yield m.start(), tail.end() if tail else m.end()
    for a, b in found:
        tail = _BR_END.match(text, b)
        if tail:
            yield a, tail.end()
        if re.search(f"[{_C}]", text[a:b]):
            head = _RU_START.search(text[max(0, a - 70):a])
            if head:
                yield max(0, a - 70) + head.start(), b


# --- All of it ---------------------------------------------------------------------------------------------

def names_abroad(text: str, people: Iterable[Span], places: Iterable[Span] = ()) -> List[Match]:
    """`people` and `places` are the spans found so far."""
    people = {(a, b) for a, b in people if b > a}
    new: Set[Span] = {*fields_of_people(text), *_spots(text), *_western(text)}
    new |= set(lists_of_people(text, {a for a, _ in people | new}))
    if re.search(_AR, text):
        # A listed name and one more word where the phrase ends
        for m in re.finditer(rf"(?<!{_AR})(?:[ولبف]ـ?)??(?P<f>{_AR}{{3,}})[ ](?!(?:ال|ي|ت|س|است|ب|ل|و|ف|ك){_AR}|{_AR}*(?:ت|ا|اً|ه|ها|ين|ون|ة){_AR_END})(?P<l>{_AR}{{4,}})(?=[ ]?(?:[،,.؟!\n]|$)|[ ](?:من|في|على|ضد|إلى|عن|أمس|اليوم|ليلة|غدا|ساعة|ساعتين|يوم)(?!{_AR}))", text):
            if _listed(m["f"]) and _bare(m["f"]) not in _AR_WORD_TOO | _AR_ALSO | _AR_LABELS and m["l"] not in _AR_NOT and not _NOBODY.fullmatch(m["l"]):
                new.add((m.start("f"), m.end("l")))
        # A name found in part: "سمير" of "سمير بنو هلال"
        for a, b in people | new:
            m = re.match(rf"[ ](?:بن|ابن|بنت|بنو|بني|آل|أبو|ابو|أولاد)[ ]({_AR}{{3,}}){_AR_END}", text[b:b + 40])
            if m and re.search(rf"{_AR}$", text[a:b]) and m[1] not in _AR_NOT:
                new.add((a, b + m.end()))
        for m in re.finditer(rf"(?<!{_AR})(?:[ولبف]ـ?)??(?P<n>(?!ال)(?!{_AR_ROLE}{_AR_END}){_AR}{{3,}}[ ]{_AR_FAMILY}){_AR_END}", text):
            first = m["n"].split(" ")[0]
            if (first[0] not in "وبفل" or _listed(first)) and first not in _AR_NOT and not _NOBODY.fullmatch(first) and not not_a_person(first):
                new.add(m.span("n"))
        for m in re.finditer(rf"(?:^|(?<=\n)|(?<=[.،][ ])|(?<=\][ ]))(?P<n>{_AR}{{3,}})(?=[ ]?:)", text):
            if _listed(m["n"]) and m["n"] not in _AR_LABELS:
                new.add(m.span("n"))
    if _OWN.search(text):
        new |= set(later_mentions(text, people | new))
    # "Жан" of "кафе Жан-Жак"
    new = {(a, b) for a, b in new if not (re.match(f"[{_C}]", text[a]) and re.match(r"-[А-ЯЁ]", text[b:b + 2]))}
    return [Match(a, b, "PERSON", 0.85, "name_abroad") for a, b in sorted(new)] + [
        Match(a, b, "LOCATION", 0.9, "address_abroad") for a, b in sorted(set(addresses_abroad(text, places)))]


def find_people_columns(text: str) -> List[Match]:
    """On the text as it was given: tabs hold a table together."""
    return [Match(a, b, "PERSON", 0.85, "name_abroad") for a, b in columns_of_people(text)]
