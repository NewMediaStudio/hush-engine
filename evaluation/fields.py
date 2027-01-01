"""Invented records in Portuguese, Dutch, Russian, Arabic and Chinese: many labels, sentences and layouts.

    python -m evaluation.fields                     # coverage per language and kind, for both halves
    python -m evaluation.fields --misses pt,ru      # readable values of the "read" half
    python -m evaluation.fields --left-out          # numbers only, and the rules do not know these wordings

The halves share no label, no sentence and no value. So a rule that only knows the wordings of the
read half shows here: its check half stays behind.

With --left-out every word that these records use is taken out of the word lists of the rules, so the
score says how well numbers are found after words that nobody thought of. The last column says how
many ordinary codes (versions, standards, pages, articles for sale, amounts) are covered by mistake.
"""

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict

LOCALES = {"pt": "pt_BR", "nl": "nl_NL", "ru": "ru_RU", "ar": "ar_AA", "zh": "zh_CN"}
# kind: (labels of the read half | labels of the check half), (sentences of each half). The value is _
RECORDS = {
    "pt": {
        "name": ("Nome completo;Paciente;Titular da conta;Responsável;Requerente;Solicitante;Vendedora;Aluno|Nome do cliente;Segurado;Beneficiário;Comprador;Atendente;Testemunha;Professora;Locatário",
                 "Falei com _ agora há pouco;O contrato foi assinado por _ ontem;_ não compareceu à consulta;Encaminhe isto para _ ainda hoje;Obrigado, _|Quem atendeu foi _ e resolveu tudo;A carta é para _ mesmo;Segundo _, a entrega atrasou;_ pediu demissão na sexta;Abraços, _"),
        "birth": ("Data de nascimento;Nascimento;Dt. nasc.|DN;Nascido em;Nascida em", "ela nasceu em _ em Recife;nascido aos _, casado|meu filho nasceu dia _;nascida a _, solteira"),
        "cpf": ("CPF;CPF/MF;CPF do titular|Nº do CPF;CPF (somente números);Documento (CPF)", "inscrito no CPF sob o nº _;meu cpf é _|portador do CPF nº _;o CPF dela é _ viu"),
        "rg": ("RG;Identidade;Carteira de identidade|RG nº;Registro Geral;Doc. de identidade", "portadora do RG _, residente;RG _ SSP|cédula de identidade nº _, expedida;RG número _ conferido"),
        "cnh": ("CNH;Nº da CNH|Registro CNH;Carteira de habilitação", "a CNH dele, _, venceu|habilitação nº _ suspensa"),
        "phone": ("Telefone;Celular;Tel.|WhatsApp;Fone;Contato", "me liga no _ depois;ramal e telefone: _|pode chamar no _ a qualquer hora;o número dela é _"),
        "email": ("E-mail;Email|E-mail para contato;Correio eletrônico", "manda para _ por favor|respondam em _ até sexta"),
        "customer": ("Nº do pedido;Código do cliente;Protocolo;Contrato nº|Número da apólice;Ordem de serviço;Chamado;Nº do processo interno", "o protocolo é _, guarde;abri o chamado _ ontem;pedido _ enviado|o sinistro _ foi aberto;a proposta _ está em análise;boleto do contrato _ vencido"),
        "staff": ("Matrícula;ID do funcionário;Crachá|Registro do servidor;Código do colaborador;Nº funcional", "matrícula _ bateu o ponto;servidora de matrícula nº _|o crachá _ foi bloqueado;funcionário _ desligado"),
        "first": ("Nome;Filho|Mãe;Apelido", "oi _, tudo bem?;a _ já foi embora;pergunta pro _ se ele vem;minha filha _ está doente|bom dia _!;o _ me ligou ontem;fala com a _ do financeiro;meu marido, _, vai buscar"),
        "user": ("Usuário;Login|Nome de usuário;Usuário do sistema", "o login dela é _ no sistema|entrou com o usuário _ às dez"),
        "social": ("Instagram;Twitter|Perfil;Telegram", "me segue lá: _;achei o perfil _ no insta|o insta dele é _ se quiser"),
        "password": ("Senha;Senha provisória|Senha de acesso;Senha do Wi-Fi", "a senha é _ não conta pra ninguém|sua nova senha: _"),
        "account": ("Conta corrente;Conta|Conta poupança;Conta para depósito", "deposita na conta _ do Itaú|agência 0613 conta _ por favor"),
        "health": ("Cartão SUS;Carteirinha do convênio|CNS;Número do plano;Prontuário", "carteirinha _ do plano|o prontuário _ sumiu"),
        "licence": ("CRM;OAB|Registro profissional;COREN", "médico, CRM _, atendeu|advogada inscrita na OAB sob nº _"),
        "plate": ("Placa;Placa do veículo|Veículo placa;RENAVAM", "o carro placa _ bateu|moto de placa _ apreendida"),
        "address": ("Endereço;Endereço residencial|Logradouro;End.;Endereço de cobrança", "moro na _ faz tempo;entregar na _ até as 18h|residente e domiciliado na _;o escritório fica na _"),
    },
    "nl": {
        "name": ("Naam;Patiënt;Contactpersoon;Aanvrager|Naam klant;Verzekerde;Huurder;Behandelaar", "Ik sprak zojuist met _ hierover;Het contract is getekend door _ en verstuurd;Met vriendelijke groet, _|Volgens _ is het pakket te laat;Stuur dit door naar _ vandaag;Groetjes, _"),
        "birth": ("Geboortedatum;Geb. datum|Geboren op;Geb.", "zij is geboren op _ te Breda|mijn zoon is op _ geboren"),
        "bsn": ("BSN;Burgerservicenummer|BSN-nummer;Sofinummer", "haar BSN is _ toch|het burgerservicenummer _ klopt niet"),
        "phone": ("Telefoon;Mobiel|Tel.nr.;Telefoonnummer", "bel me op _ morgen|bereikbaar via _ na vijven"),
        "email": ("E-mail;E-mailadres|Mail;Mailadres", "mail naar _ graag|stuur het naar _ svp"),
        "customer": ("Klantnummer;Ordernummer;Polisnummer|Bestelnummer;Kenmerk;Meldingsnummer;Factuurnummer", "uw melding _ is ontvangen;bestelling _ is verzonden|ticket _ staat nog open;onder dossier _ geregistreerd"),
        "user": ("Gebruikersnaam;Login|Accountnaam;Inlognaam", "zij logt in als _ op kantoor|het profiel van _ is geblokkeerd"),
        "account": ("Rekeningnummer;Spaarrekening|Rek.nr.;Betaalrekening", "stort het op rekening _ graag|van rekening _ afgeschreven"),
        "staff": ("Personeelsnummer;Medewerkersnummer|Personeelsnr.;Medewerker-ID;Badgenummer", "medewerker _ heeft ingeklokt|pas _ is geblokkeerd"),
        "address": ("Adres;Woonadres|Bezoekadres;Factuuradres", "ik woon op de _ al jaren|bezorgen op _ voor zes uur"),
    },
    "ru": {
        "name": ("ФИО;Пациент;Заявитель;Ответственный|Клиент;Страхователь;Получатель;Истец", "Я говорил с _ сегодня утром;Договор подписал _ вчера;С уважением, _|По словам _ доставка задержалась;Передайте это _ сегодня;Спасибо, _"),
        "birth": ("Дата рождения;Д.р.|Родился;Год и дата рождения", "родилась _ в Казани|дата рождения сына _ указана"),
        "passport": ("Паспорт;Серия и номер паспорта|Паспортные данные;Паспорт гражданина РФ", "паспорт _ выдан в Туле|предъявлен паспорт серии _ и справка"),
        "phone": ("Телефон;Мобильный|Тел.;Контактный номер", "позвоните мне по _ завтра|мой номер _ для связи"),
        "email": ("Почта;E-mail|Эл. почта;Электронный адрес", "пишите на _ пожалуйста|отправьте на _ до пятницы"),
        "customer": ("Номер договора;Номер заказа;Обращение №|Полис №;Номер заявки;Лицевой счёт", "ваше обращение _ принято;заказ _ отправлен|по договору _ есть долг;заявка _ закрыта"),
        "user": ("Логин;Имя пользователя|Учётная запись;Никнейм", "вошёл под логином _ ночью|аккаунт _ заблокирован"),
        "account": ("Номер счёта;Р/с|Расчётный счёт;Счёт получателя", "переведите на счёт _ сегодня|со счёта _ списано"),
        "staff": ("Табельный номер;ID сотрудника|Табельный №;Номер пропуска", "сотрудник _ отметился|пропуск _ заблокирован"),
        "address": ("Адрес;Адрес проживания|Адрес доставки;Место жительства", "живу по адресу _ давно|проживает: _ с семьёй"),
    },
    "ar": {
        "name": ("الاسم;اسم المريض;المدعي|الاسم الكامل;اسم العميل;المستفيد", "تحدثت مع _ هذا الصباح;وقع العقد _ أمس;مع التحية، _|حسب قول _ تأخر الطلب;أرسل هذا إلى _ اليوم;شكرا، _"),
        "birth": ("تاريخ الميلاد;تاريخ الولادة|المواليد;مواليد", "ولدت في _ في جدة|ولد بتاريخ _ في عمان"),
        "national": ("رقم الهوية;رقم الإقامة|الهوية الوطنية;رقم الهوية الوطنية", "هويته رقم _ سارية|يحمل بطاقة هوية رقم _ سارية"),
        "phone": ("الهاتف;الجوال|رقم الجوال;هاتف", "اتصل بي على _ غدا|رقمي هو _ للتواصل"),
        "email": ("البريد الإلكتروني;الإيميل|البريد;بريد إلكتروني", "راسلني على _ من فضلك|أرسله إلى _ قبل الجمعة"),
        "customer": ("رقم الطلب;رقم العميل;رقم البلاغ|رقم العقد;رقم الوثيقة;رقم المعاملة", "تم استلام الطلب رقم _ اليوم|القضية رقم _ مؤجلة"),
        "user": ("اسم المستخدم;المستخدم|اسم الدخول;الحساب", "سجل الدخول باسم _ أمس|حساب _ موقوف"),
        "passport": ("رقم الجواز;جواز السفر|رقم جواز السفر;الجواز", "جواز سفره _ منتهي|يحمل الجواز _ ساري"),
        "account": ("رقم الحساب;الحساب البنكي|حساب التوفير;الحساب الجاري", "حول المبلغ إلى الحساب _ اليوم|من حسابي _ أمس"),
        "staff": ("الرقم الوظيفي;رقم الموظف|رقم البطاقة الوظيفية;معرف الموظف", "الموظف رقم _ سجل الدخول|بطاقة الموظف رقم _ موقوفة"),
    },
    "zh": {
        "name": ("姓名;患者;申请人;联系人|客户姓名;被保险人;收件人;负责人", "我刚才和_通了电话;合同由_签署;此致，_|据_说快递晚了;请把这个转给_;谢谢，_"),
        "birth": ("出生日期;生日|出生年月;出生年月日", "她于_出生在成都|儿子_出生"),
        "national": ("身份证号;身份证号码|证件号;居民身份证", "身份证号是_请核对|持身份证_办理"),
        "phone": ("电话;手机|联系电话;手机号", "请打_找我|我的号码是_随时联系"),
        "email": ("邮箱;电子邮件|电子邮箱;邮件地址", "请发到_谢谢|回复至_即可"),
        "customer": ("订单号;客户编号;保单号|合同编号;工单号;病历号", "订单_已发货;工单_已关闭|您的申请_已受理;保单_已到期"),
        "user": ("用户名;登录名|账户名;微信号", "他用_登录了系统;微信加我_|账号_已被锁定;她的微博是_"),
        "passport": ("护照号;护照号码|护照;旅行证件", "护照_已过期|持护照_入境"),
        "account": ("银行账号;账号|收款账户;卡号", "请转到账户_谢谢|从账户_扣款"),
        "staff": ("工号;员工编号|员工号;胸牌号", "员工_已打卡|工牌_已停用"),
        "address": ("地址;家庭住址|收货地址;通讯地址", "我住在_很多年了|请送到_门口"),
    },
}
NUMBERS = ("cpf", "rg", "cnh", "customer", "staff", "account", "health", "licence", "plate", "bsn", "passport", "national", "user")
# Ordinary codes that must stay readable: _ is a number of four to seven digits
READABLE = {
    "pt": "Atualize para a versão 14._ hoje;O modelo XR-_ está em promoção;Veja a página _ do manual;Conforme a norma NBR _;A Lei nº _ trata disso;Foram vendidas _ unidades no mês;A peça ref. _ chegou ao estoque|"
          "A build 7._ corrige o erro;A impressora LX-_ parou;Leia o parágrafo _ outra vez;Segundo a ISO _;O Decreto nº _ mudou a regra;O evento teve _ visitantes;O produto SKU-_ saiu de linha",
    "nl": "Installeer versie 14._ vandaag;Het model XR-_ is uitverkocht;Zie pagina _ van het boek;Volgens norm NEN _;Er zijn _ stuks verkocht|Build 7._ lost de fout op;De printer LX-_ doet het niet;Lees paragraaf _ nog eens;Volgens ISO _;Er kwamen _ bezoekers",
    "ru": "Установите версию 14._ сегодня;Модель XR-_ снята с продажи;Смотрите страницу _ справочника;По стандарту ГОСТ _;Продано _ штук за месяц|Сборка 7._ исправляет ошибку;Принтер LX-_ не работает;Прочтите параграф _ ещё раз;Согласно ISO _;Пришли _ посетителей",
    "ar": "ثبت الإصدار 14._ اليوم;الطراز XR-_ غير متوفر;انظر الصفحة _ من الدليل;وفق المعيار ISO _;تم بيع _ وحدة هذا الشهر|النسخة 7._ تصلح الخطأ;الطابعة LX-_ لا تعمل;اقرأ الفقرة _ مرة أخرى;وفقا لمعيار IEC _;حضر _ زائر",
    "zh": "请安装版本14._;型号XR-_已停产;请看第_页;依据标准GB _;本月售出_件|构建7._修复了错误;打印机LX-_坏了;请再读第_条;按照ISO _;共有_人参加",
}
LAYOUTS = [["{k}: {v}\n", '"{k}": "{v}",\n', "- {k}: {v}\n"], ["{k} | {v}\n", "{k} - {v}\n", "**{k}:** {v}\n", "<{k}>{v}</{k}>\n"]]
AROUND = {
    "pt": ("Esta ficha foi preenchida pela equipe e não precisa de resposta para nós.\n", "Os dados abaixo são para o atendimento e não devem ser enviados por aqui.\n"),
    "nl": ("Dit formulier is ingevuld door het team en het hoeft niet terug naar ons.\n", "De gegevens hieronder zijn voor de balie en worden niet op een andere plek bewaard.\n"),
    "ru": ("Эта форма заполнена сотрудником, отвечать на неё не нужно.\n", "Данные ниже нужны только для обработки запроса.\n"),
    "ar": ("تم تعبئة هذا النموذج من قبل الفريق ولا حاجة للرد.\n", "البيانات أدناه مخصصة لخدمة العملاء فقط.\n"),
    "zh": ("本表由工作人员填写，无需回复。\n", "以下资料仅供客服使用。\n"),
}


def _latin(rng):
    """Names in Latin letters for user names in other scripts."""
    from faker import Faker
    fake = Faker("id_ID")
    fake.seed_instance(rng.random())
    return fake


def _plain(name):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFD", name.lower()))


def _value(kind, language, fake, rng):
    n = lambda k: "".join(rng.choice("0123456789") for _ in range(k))
    up = lambda k: "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXZ") for _ in range(k))
    if kind == "name":
        return fake.name() if language in ("zh", "ru", "ar") else f"{fake.first_name()} {fake.last_name()}"
    if kind == "address":
        return fake.address().replace("\n", ", ")
    if kind == "email":
        return fake.ascii_safe_email() if rng.random() < 0.5 else f"{up(4).lower()}.{up(5).lower()}{n(2)}@{up(6).lower()}.com"
    if kind == "birth":
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1940, 2008)
        if language == "zh":
            return rng.choice([f"{y}年{m}月{d}日", f"{y}-{m:02d}-{d:02d}", f"{y}/{m}/{d}", f"{y}.{m:02d}.{d:02d}"])
        return rng.choice([f"{d:02d}/{m:02d}/{y}", f"{d:02d}.{m:02d}.{y}", f"{d:02d}-{m:02d}-{y}", f"{y}-{m:02d}-{d:02d}"])
    if kind == "phone":
        return fake.phone_number()
    if kind == "cpf":
        v = fake.cpf()
        return rng.choice([v, re.sub(r"\D", "", v), v.replace(".", "")])
    if kind == "rg":
        return rng.choice([f"{n(2)}.{n(3)}.{n(3)}-{n(1)}", n(9), f"MG-{n(2)}.{n(3)}.{n(3)}", f"{n(2)}.{n(3)}.{n(3)}-X"])
    if kind == "first":
        return fake.first_name()
    if kind == "user":
        latin = fake if language in ("pt", "nl") else _latin(rng)
        a, b = (_plain(x) for x in (latin.first_name(), latin.last_name()))
        return rng.choice([f"{a}.{b}", f"{a[0]}{b}", f"{a}_{b}{n(2)}", f"{b}{n(3)}"])
    if kind == "social":
        return "@" + _plain(fake.first_name()) + rng.choice(["_", "."]) + _plain(fake.last_name()) + rng.choice(["", n(2)])
    if kind == "password":
        return rng.choice([f"{_plain(fake.first_name()).title()}@{n(4)}", f"{up(1)}{up(5).lower()}#{n(3)}!", f"{_plain(fake.last_name())}{n(4)}"])
    if kind == "account":
        if language != "pt":
            return {"nl": n(10), "ru": "40817810" + n(12), "ar": n(12), "zh": "62" + n(17)}[language]
        return rng.choice([f"{n(5)}-{n(1)}", f"{n(6)}-{n(1)}", f"{n(2)}.{n(3)}-{n(1)}"])
    if kind == "health":
        return rng.choice([f"{n(3)} {n(4)} {n(4)} {n(4)}", n(15), n(8)])
    if kind == "licence":
        return rng.choice([f"{rng.choice(['SP', 'RJ', 'MG'])} {n(6)}", f"{n(5)}/{rng.choice(['SP', 'BA'])}", f"{n(3)}.{n(3)}/RS", f"/{rng.choice(['SP', 'PR'])} {n(3)}.{n(3)}"])
    if kind == "plate":
        return rng.choice([f"{up(3)}-{n(4)}", f"{up(3)}{n(1)}{up(1)}{n(2)}", f"{up(3)} {n(4)}"])
    if kind == "cnh":
        return n(11)
    if kind == "bsn":
        return n(9)
    if kind == "passport" and language in ("ar", "zh"):
        return rng.choice([f"{up(1)}{n(8)}", f"{up(2)}{n(7)}"])
    if kind == "passport":
        return rng.choice([f"{n(4)} {n(6)}", f"{n(2)} {n(2)} {n(6)}", f"{n(4)} № {n(6)}"])
    if kind == "national":
        return rng.choice("12") + n(9) if language == "ar" else fake.ssn()
    if kind == "staff":
        return rng.choice([n(5), n(6), f"{up(2)}-{n(4)}", f"{up(1)}{n(5)}", f"{n(4)}-{n(1)}"])
    return rng.choice([n(8), n(6), f"{up(3)}-20{n(2)}-{n(5)}", f"{up(2)}{n(7)}", f"20{n(2)}/{n(5)}", f"{up(3)}-{n(6)}", f"20{n(2)}.{n(6)}", f"{n(3)}-{n(6)}"])


def readable_documents(language, half, rounds=6):
    rng = random.Random(f"readable-{language}-{half}")
    for _ in range(rounds):
        for sentence in READABLE[language].split("|")[half].split(";"):
            value = str(rng.randint(1100, 1900) if rng.random() < 0.3 else rng.randint(2100, 99999))
            before, after = (AROUND[language][half] + sentence + "\n").split("_")
            start = len(before) - len(re.search(r"[A-Z0-9.\-]*$", before).group())
            yield before + value + after, start, len(before) + len(value)


class _LeftOut:
    """Reads the word lists of the rules without the words of these records."""

    def __init__(self, ordinary=False):
        self.ordinary = ordinary
        text = " ".join([*READABLE.values()] if ordinary else ()) + " " + " ".join(x for r in RECORDS.values() for labels, sentences in r.values() for x in (labels, sentences)).lower()
        self.words = {w for w in re.findall(r"[^\W\d_]+", text) if len(w) > (1 if re.search("[\u4e00-\u9fff]", w) else 2)}
        self.chinese = " ".join(w for w in self.words if re.search("[\u4e00-\u9fff]", w))

    def _known(self, part):
        try:
            pattern = re.compile(part, re.IGNORECASE)
        except re.error:
            return False
        if re.search("[\u4e00-\u9fff]", part):
            return bool(pattern.search(self.chinese))
        return any(pattern.fullmatch(w) for w in self.words) or any(re.fullmatch(w + r"\b.*", part) for w in re.findall(r"^[^\W\d_]{4,}", part) if w in self.words)

    def _without(self, words):
        parts, depth, now = [], 0, ""
        for i, c in enumerate(words):
            depth += (c == "(") - (c == ")")
            if c == "|" and not depth:
                parts.append(now)
                now = ""
            else:
                now += c
        kept = [p for p in [*parts, now] if not self._known(p)]
        return "|".join(kept) or "(?!)"

    def loads(self, text):
        keys = ("staff", "case", "national", "things", "people_numbers", "account", "health", "licence", "plate", "number_words", "user_words", "user")
        keys += ("readable", "for_sale", "units", "amounts") if self.ordinary else ()
        data = json.loads(text)
        for d in [data, *[v for v in data.values() if isinstance(v, dict)]]:
            for key in keys:
                if isinstance(d.get(key), str):
                    d[key] = self._without(d[key])
        return data

    def load(self, file):
        return self.loads(file.read())


def leave_out(ordinary=False):
    """Call before the detector is made."""
    from hush_engine.detectors import national_numbers, own_words
    modules = [national_numbers, own_words]
    try:
        from hush_engine.detectors import numbers_by_place
        modules.append(numbers_by_place)
    except ImportError:
        pass
    for module in modules:
        module.json = _LeftOut(ordinary)


def documents(language, half, rounds=6):
    from faker import Faker
    fake, rng = Faker(LOCALES[language]), random.Random(f"{language}-{half}")
    fake.seed_instance(f"{language}-{half}")
    for _ in range(rounds):
        for kind, (labels, sentences) in RECORDS[language].items():
            wordings = [rng.choice(LAYOUTS[half]).replace("{k}", label) for label in labels.split("|")[half].split(";")]
            wordings += [s.replace("_", "{v}") + "\n" for s in sentences.split("|")[half].split(";")]
            for wording in wordings:
                value = _value(kind, language, fake, rng)
                before, after = (AROUND[language][half] + wording).split("{v}")[:2]
                yield before + value + after, len(before), len(before) + len(value), kind


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default=",".join(RECORDS))
    p.add_argument("--misses", default="", help="languages, with commas between them")
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--left-out", action="store_true")
    p.add_argument("--ordinary-too", action="store_true", help="with --left-out: nor the words of the ordinary codes")
    args = p.parse_args()
    out, sys.stdout = sys.stdout, open(os.devnull, "w")
    from hush_engine.detectors import PIIDetector
    if args.left_out:
        leave_out(args.ordinary_too)
    detector = PIIDetector()
    for language in args.only.split(","):
        for half in (0, 1):
            count, missed = defaultdict(lambda: [0, 0]), []
            for text, a, b, kind in documents(language, half):
                if args.left_out and kind not in NUMBERS:
                    continue
                hidden = {i for e in detector.analyze_text(text) for i in range(e.start, e.end)}
                left = "".join("█" if i in hidden else text[i] for i in range(a, b))
                good = not any(c.isalnum() for c in left)
                count[kind][0] += 1
                count[kind][1] += good
                if not good:
                    missed.append(f"{kind}  {text[max(0, a - 22):a]}[[{left}]]{text[b:b + 12]}".replace("\n", "/"))
            over = []
            for text, a, b in readable_documents(language, half):
                if any(e.start < b and a < e.end and e.entity_type not in ("DATE_TIME", "FINANCIAL") for e in detector.analyze_text(text)):
                    over.append("covered  " + text[:-1].split("\n")[-1])
            total, ok = (sum(x[i] for x in count.values()) for i in (0, 1))
            print(f"{language} {('read', 'check')[half]:5s} {ok / total:6.1%}  " + " ".join(f"{k} {y / n:4.0%}" for k, (n, y) in count.items())
                  + f"  | ordinary codes covered {len(over)} of {len(list(readable_documents(language, half)))}", file=out)
            if not half and language in args.misses.split(","):
                for line in sorted(set(over)):
                    print("   ", line, file=out)
                for line in sorted(random.Random(1).sample(missed, min(args.count, len(missed)))):
                    print("   ", line, file=out)


if __name__ == "__main__":
    main()
