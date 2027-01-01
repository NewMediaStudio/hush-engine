"""Invented people and addresses in Chinese, Japanese, Russian, Arabic, Portuguese and Dutch, in running text, tables, lists, chats and code.

    python -m evaluation.names_abroad                    # both halves, totals
    python -m evaluation.names_abroad --misses ru,ar     # what stays readable in the "read" half

The names come from Faker. The halves share no sentence, label or name. {N} is a full name, {F} a first name, {L} a last name;
for Russian a case follows: {N2} genitive, {N3} dative, {N5} instrumental. {E} is the mail address made of the name, {A} an address.
The same number after a dot is the same person: {N.1} ... {F.1}.
"""

import argparse
import os
import random
import re
import sys
import zlib
from collections import defaultdict

LOCALES = {"zh": "zh_CN", "ja": "ja_JP", "ru": "ru_RU", "ar": "ar_AA", "pt": "pt_PT", "br": "pt_BR", "nl": "nl_NL"}

# Words for the layouts that every language shares, each "read|check"
LABELS = {
    "zh": {"name": "姓名|联系人", "role": "职位|岗位", "dept": "财务部|市场部", "job": "经理|工程师", "who": "参会人员|值班名单", "owner": "负责人|经办人", "dear": "尊敬的{N.1}先生：|{N.1}女士您好：", "bye": "此致\n敬礼|谢谢！", "key": "name|customer",
           "address": "家庭住址|收货地址", "work": "办公地址|公司地址", "ok": "好的，马上处理|收到，稍等", "item": "项目|事项", "date": "日期|状态", "task": "整理档案|核对账目", "first": "名|名字", "last": "姓|姓氏"},
    "ja": {"name": "氏名|お名前", "role": "役職|担当業務", "dept": "経理部|営業部", "job": "課長|主任", "who": "出席者|当番表", "owner": "担当者|責任者", "dear": "{N.1} 様|{L.1}様", "bye": "よろしくお願いいたします。|以上、ご確認ください。", "key": "name|customer",
           "address": "自宅住所|お届け先", "work": "勤務先住所|会社所在地", "ok": "了解しました|すぐ確認します", "item": "項目|作業", "date": "日付|状況", "task": "書類の整理|在庫の確認", "first": "名|名前", "last": "姓|苗字"},
    "ru": {"name": "ФИО|Клиент", "role": "Должность|Роль", "dept": "Бухгалтерия|Отдел продаж", "job": "менеджер|инженер", "who": "Присутствовали|Дежурные", "owner": "Ответственный|Исполнитель", "dear": "Уважаемый {N.1}!|Здравствуйте, {F.1}!",
           "bye": "С уважением,|Спасибо,", "key": "name|customer", "address": "Домашний адрес|Адрес доставки", "work": "Адрес офиса|Рабочий адрес", "ok": "хорошо, сделаю|уже смотрю", "item": "Задача|Пункт", "date": "Дата|Статус",
           "task": "проверить счета|разобрать архив", "first": "Имя|Имя сотрудника", "last": "Фамилия|Фамилия клиента"},
    "ar": {"name": "الاسم|اسم العميل", "role": "الوظيفة|المنصب", "dept": "المحاسبة|المبيعات", "job": "مدير|مهندس", "who": "الحضور|المناوبون", "owner": "المسؤول|المكلف", "dear": "السيد {N.1} المحترم،|عزيزي {F.1}،", "bye": "مع أطيب التحيات،|وشكرا،",
           "key": "name|customer", "address": "عنوان المنزل|عنوان التوصيل", "work": "عنوان المكتب|عنوان الشركة", "ok": "تمام، سأراجعه الآن|حاضر، لحظة", "item": "المهمة|البند", "date": "التاريخ|الحالة", "task": "مراجعة الفواتير|ترتيب الملفات",
           "first": "الاسم الأول|الاسم الشخصي", "last": "اسم العائلة|اللقب"},
    "pt": {"name": "Nome|Cliente", "role": "Função|Cargo", "dept": "Contabilidade|Vendas", "job": "gestor|engenheiro", "who": "Presentes|De serviço", "owner": "Responsável|Encarregado", "dear": "Exmo. Sr. {N.1},|Olá {F.1},", "bye": "Com os melhores cumprimentos,|Obrigado,",
           "key": "name|customer", "address": "Morada|Endereço de entrega", "work": "Morada do escritório|Local de trabalho", "ok": "está bem, trato disso|já estou a ver", "item": "Tarefa|Ponto", "date": "Data|Estado", "task": "rever as faturas|arrumar o arquivo",
           "first": "Nome próprio|Primeiro nome", "last": "Apelido|Sobrenome"},
    "nl": {"name": "Naam|Klant", "role": "Functie|Rol", "dept": "Boekhouding|Verkoop", "job": "beheerder|monteur", "who": "Aanwezig|Dienstrooster", "owner": "Verantwoordelijke|Behandelaar", "dear": "Geachte heer {L.1},|Hoi {F.1},", "bye": "Met vriendelijke groet,|Bedankt,",
           "key": "name|customer", "address": "Woonadres|Bezorgadres", "work": "Kantooradres|Werkadres", "ok": "goed, ik regel het|ik kijk er nu naar", "item": "Taak|Punt", "date": "Datum|Status", "task": "facturen nakijken|archief opruimen",
           "first": "Voornaam|Roepnaam", "last": "Achternaam|Familienaam"},
}
LABELS["br"] = {**LABELS["pt"], "dear": "Prezado Sr. {N.1},|Oi {F.1},", "address": "Endereço residencial|Endereço de entrega", "work": "Endereço comercial|Local de trabalho", "ok": "tudo bem, vou resolver|já estou vendo", "last": "Sobrenome|Último nome"}

SHARED = (
    # read
    "{name}: {N.1}\n{role}: {job}", "| {name} | {role} |\n|---|---|\n| {N.1} | {job} |\n| {N.2} | {dept} |", "{name},{role},{dept}\n{N.1},{job},1\n{N.2},{job},2", "{who}:\n- {N.1}\n- {N.2}\n- {N.3}", "{dear}\n\n{ok}.\n\n{bye}\n{N.2}",
    "[10:12] {F.1}: {ok}\n[10:13] {F.2}: {ok}", '{{"id": 7, "{key}": "{N.1}", "note": "{ok}"}}', "{name}: {N.1}\n{ok}. {F.1}: {ok}", "{N.1} <{E.1}>\n{ok}\n{F.1}", "{first}: {F.1}\n{last}: {L.1}\n{role}: {job}", "{item}: {task}\n{owner}: {F.1}",
    "| {last} | {first} | {role} |\n|---|---|---|\n| {L.1} | {F.1} | {job} |\n| {L.2} | {F.2} | {job} |", "{address}: {A}", "{work}: {W}\n{role}: {job}", '{{"address": "{A}", "city_code": 4}}', "{name}: {N.1}\n{address}:\n{A}",
    # check
    "{owner} - {N.1} ({job})", "{who}: {N.1}, {N.2}, {N.3}", "{item}\t{owner}\t{date}\n{task}\t{N.1}\tok\n{task}\t{N.2}\tok", "{N.1}: {ok}\n{N.2}: {ok}", "1. {task} ({F.1})\n2. {task} ({F.2})", "{key}_name={N.1}\n{key}_role={job}", "{job} {N.1}\n{E.1}\n\n{ok}, {F.1}",
    "<{key}>{N.1}</{key}>\n<note>{ok}</note>", "{name}：{N.1}　{role}：{job}", "{dear}\n{ok}\n{bye} {F.2}", "## {N.1}\n{role}: {job}\n{ok}", "{item}: {task} / {owner}: {N.1} / {date}: ok", "{address} {A}\n{name} {N.1}", "{work}:\n{W}", "- {address}: {A}\n- {name}: {N.1}",
    "{key}_address: {A}\nid: 4",
)
SHARED_READ = 16

SENTENCES = {
    "zh": ("昨天{N.1}来过办公室，把文件交给了{N.2}。;我叫{N.1}，想咨询一下贷款。;请联系{N.1}确认时间，{N.1}今天在公司。;{N.1}说他下周出差，由{N.2}代班。;会议由{N.1}主持，{N.2}、{N.3}参加。;患者{N.1}，女，45岁，主诉头痛。;甲方代表{N.1}与乙方代表{N.2}签订合同。;小李和{N.1}一起去了仓库。;我住在{A}，周末都在家。;我们公司在{A}，欢迎来访。;"
           "客服：请问您怎么称呼？\n客户：{N.1}。|经核实，{N.1}已于上周离职，工作移交给{N.2}。;麻烦转告{N.1}，合同已经寄出。;投诉人{N.1}表示，{N.2}态度不好。;感谢{N.1}的帮助！;{N.1}、{N.2}和{N.3}都同意这个方案。;他的同事{N.1}可以作证。;本人{N.1}授权{N.2}代为办理。;快递送到{A}就行，{N.1}会签收。;记者{N.1}报道：今天气温下降。;{N.1}医生建议多休息。;"
           "孩子的母亲{N.1}在{A}开店。"),
    "ja": ("昨日{N.1}が来社し、資料を{N.2}に渡しました。;私は{N.1}と申します。;{N.1}さんに連絡してください。{F.1}さんは今日出社しています。;{L.1}さんと{L.2}さんが出張します。;会議は{N.1}が司会を務め、{N.2}、{N.3}が参加した。;患者の{N.1}（45歳）は頭痛を訴えている。;娘の{F.1}は来年小学生になります。;みんなから「{F.1}ちゃん」と呼ばれています。;住まいは{A}です。;弊社は{A}にあります。|"
           "{L.1}です。お世話になっております。;{N.1}氏は先週退職し、{N.2}氏が引き継いだ。;{F.1}くんは足が速い。;弁護士の{N.1}が説明します。;{L.1}部長に確認しました。{L.1}も了承済みです。;妻の{F.1}が代わりに受け取ります。;荷物は{A}まで送ってください。;あだ名は{F.1}っちです。;{N.1}と{N.2}は同意した。;{L.1}先生、ありがとうございました。;母は{A}に住んでいます。"),
    "ru": ("Вчера {N.1} приходил в офис и передал документы {N3.2}.;Меня зовут {F.1}, хочу узнать про кредит.;Свяжитесь с {N5.1} до вечера.;Нет ответа от {N2.1}, напишите ещё раз.;{F.1} сказала, что придёт позже. Потом {F3.1} стало хуже.;Мой брат {F.1} живёт в другом городе.;Договор подписан {N5.1}. Подпись {L2.1} проверена.;Пациент {L.1}, 45 лет, жалуется на боль.;Спросите у {F2.1}, где ключи.;"
           "Я живу по адресу {A}, приезжайте.;Наш офис находится по адресу {A}.|Заявление подала {N.1}, копия отправлена {L3.1}.;Передайте {F3.1}, что машина готова.;Мы говорили с {F5.1} о ремонте.;По словам {N2.1}, посылка потерялась.;{F.1}, ты где?;Это дочь {F2.1} и {F2.2}.;Адвокат {L.1} выступил первым. {L2.1} слушали молча.;Моя жена {F.1} всё оплатила.;Господин {L.1} уехал, звоните {N3.1} завтра.;Доставьте заказ: {A}, домофон не работает.;"
           "Бабушка прописана в квартире {A}."),
    "ar": ("جاء {N.1} أمس إلى المكتب وسلم الأوراق إلى {N.2}.;اسمي {N.1} وأريد الاستفسار عن القرض.;اتصل بـ{F.1} قبل المساء.;قال {F.1} إنه سيتأخر. ثم كتب {F.1} رسالة.;أخي {F.1} يعيش في مدينة أخرى.;وقع العقد و{N.1} حاضر.;المريض {N.1}، 45 سنة، يشكو من صداع.;عائلة {L.1} انتقلت إلى بيت جديد.;تم تحويل المبلغ لـ{N.1} اليوم.;أسكن في {A}.;يقع مكتبنا في {A}.|"
           "حسب كلام {N.1} فقد ضاعت الشحنة.;أرسلنا النسخة إلى السيدة {L.1}.;أخبر {F.1} أن السيارة جاهزة.;يا {F.1}، أين أنت؟;زوجتي {F.1} دفعت كل شيء.;المحامي {N.1} تكلم أولا، ثم رد {N.2}.;هذه ابنة {F.1} و{F.2}.;شكرا لك يا {F.1} على المساعدة.;الدكتور {L.1} في إجازة.;أرجو توصيل الطلب إلى {A}.;تقيم والدتي في {A}."),
    "pt": ("Ontem {N.1} esteve no escritório e entregou os papéis a {N.2}.;Chamo-me {N.1} e queria saber do crédito.;Fale com a {F.1} antes das seis.;O {F.1} disse que chega tarde. Depois a mãe do {F.1} ligou.;O meu irmão {F.1} vive noutra cidade.;O contrato foi assinado por {N.1}.;O utente {N.1}, de 45 anos, queixa-se de dores.;A família {L.1} mudou de casa.;Segundo o Dr. {L.1}, está tudo bem.;Moro na {A}, junto ao café.;O nosso escritório fica na {A}.|"
           "De acordo com {N.1}, a encomenda perdeu-se.;Enviámos a cópia à Sra. {L.1}.;Diz ao {F.1} que o carro está pronto.;{F.1}, onde estás?;A minha mulher, {F.1}, pagou tudo.;A advogada {N.1} falou primeiro e o {N.2} respondeu.;É a filha da {F.1} e do {F.2}.;Obrigada pela ajuda, {F.1}!;O Eng. {N.1} está de férias.;Entregue a encomenda na {A}, por favor.;A minha avó vive na {A}."),
    "nl": ("Gisteren kwam {N.1} op kantoor en gaf de papieren aan {N.2}.;Ik ben {N.1} en heb een vraag over de lening.;Bel {F.1} voor zes uur.;{F.1} zei dat het later wordt. Daarna belde de moeder van {F.1}.;Mijn broer {F.1} woont in een andere stad.;Het contract is getekend door {N.1}.;Patiënt {N.1}, 45 jaar, klaagt over hoofdpijn.;De familie {L.1} is verhuisd.;Volgens dokter {L.1} is alles goed.;Ik woon op {A}, naast de bakker.;Ons kantoor zit op {A}.|"
           "Zoals {N.1} vertelde, is het pakket kwijt.;We stuurden de kopie naar mevrouw {L.1}.;Zeg tegen {F.1} dat de auto klaar is.;{F.1}, waar ben je?;Mijn vrouw {F.1} heeft alles betaald.;Advocaat {N.1} sprak eerst, toen antwoordde {N.2}.;Dat is de dochter van {F.1} en {F.2}.;Dank je wel voor je hulp, {F.1}!;Collega {N.1} is met verlof.;Bezorg het pakket op {A}, graag.;Mijn oma woont op {A}."),
}
SENTENCES["br"] = ("Ontem {N.1} veio ao escritório e entregou os papéis para {N.2}.;Meu nome é {N.1} e quero saber do empréstimo.;Fale com a {F.1} antes das seis.;O {F.1} falou que vai atrasar. Depois a mãe do {F.1} ligou.;Meu irmão {F.1} mora em outra cidade.;O contrato foi assinado por {N.1}.;O paciente {N.1}, de 45 anos, reclama de dor.;A família {L.1} se mudou.;Segundo o Dr. {L.1}, está tudo certo.;"
                   "Eu moro na {A}, perto da padaria.;Nosso escritório fica na {A}.|Conforme {N.1}, o pacote sumiu.;Enviamos a cópia para a Sra. {L.1}.;Avisa o {F.1} que o carro está pronto.;{F.1}, cadê você?;Minha esposa {F.1} pagou tudo.;A advogada {N.1} falou primeiro e {N.2} respondeu.;É a filha da {F.1} e do {F.2}.;Valeu pela ajuda, {F.1}!;O colega {N.1} está de férias.;Entregue o pedido na {A}, por favor.;Minha avó reside na {A}.")

# The same layouts and sentences without a person: whatever is hidden here as a name or place is needless
NOBODY = {
    "zh": "请在周五之前提交申请表。;会议室已经预订，请准时参加。;系统升级后需要重新登录。;高级经理负责审批。;产品名称：办公椅\n数量：三把;项目,状态\n整理档案,完成\n核对账目,待定;参会人员：全体员工;负责人：待定;感谢大家的支持！;本公司成立多年，业务稳定。;黄金价格上涨，白银下跌。;方法简单，安全可靠。;关于调整工作时间的通知;任何问题请联系客服。",
    "ja": "金曜日までに申請書を提出してください。;会議室は予約済みです。;システム更新後に再度ログインしてください。;部長の承認が必要です。;商品名：椅子\n数量：三脚;項目,状況\n書類の整理,完了;出席者：全員;担当者：未定;皆さん、ありがとうございました。;お客様のご意見をお待ちしております。;山と川の多い地域です。;新製品の発売は来月です。;お子さんと一緒に楽しめます。;赤ちゃん用品は二階です。",
    "ru": "Подайте заявление до пятницы.;Зал для встреч уже занят.;После обновления войдите снова.;Решение принимает Руководитель отдела.;Название товара: стул\nКоличество: три;Задача,Статус\nпроверить счета,готово;Присутствовали: все сотрудники;Ответственный: не назначен;Спасибо всем за помощь!;Вера в успех важна. Надежда есть всегда.;Роза цветёт в саду.;Общие Положения;Российская Федерация;"
          "Уважаемые коллеги!",
    "ar": "يرجى تقديم الطلب قبل يوم الجمعة.;قاعة الاجتماعات محجوزة.;بعد التحديث سجل الدخول مرة أخرى.;يتطلب الأمر موافقة المدير العام.;اسم المنتج: كرسي\nالكمية: ثلاثة;الحضور: جميع الموظفين;المسؤول: لم يحدد;شكرا للجميع على المساعدة.;العمل الجيد سعيد بنتائجه.;هذا حل جميل وكريم.;نظام العمل الجديد;أمل كبير في النجاح.;عزيزي العميل،;الشروط والأحكام",
    "pt": "Entregue o pedido até sexta-feira.;A sala de reuniões já está reservada.;Depois da atualização, entre outra vez.;A decisão cabe ao Diretor Geral.;Nome do produto: cadeira\nQuantidade: três;Tarefa,Estado\nrever as faturas,feito;Presentes: todos os colaboradores;Responsável: a definir;Obrigado a todos!;Termos e Condições;Política de Privacidade;Estimado Cliente,;A Serra da zona norte é fria.;Ofereci uma Rosa e um Cravo.",
    "nl": "Lever het formulier voor vrijdag in.;De vergaderzaal is al bezet.;Log na de update opnieuw in.;De Algemeen Directeur beslist.;Productnaam: stoel\nAantal: drie;Taak,Status\nfacturen nakijken,klaar;Aanwezig: alle medewerkers;Verantwoordelijke: nog niet bekend;Bedankt allemaal!;Algemene Voorwaarden;Beste Klant,;De Berg is hoog en de Dijk is breed.;Roos en Madelief staan in bloei.;Privacyverklaring",
}
NOBODY["br"] = NOBODY["pt"]

_RU = str.maketrans(dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "a b v g d e e zh z i y k l m n o p r s t u f kh ts ch sh shch  y  e yu ya".replace("  ", " _ ").split(" "))))


def _case(word, case, female):
    """Regular endings only. Good enough for names from Faker."""
    if not case:
        return word
    last = word[-1]
    if word.endswith(("ов", "ев", "ёв", "ин", "ын")):
        return word + {"2": "а", "3": "у", "5": "ым"}[case]
    if word.endswith(("ова", "ева", "ёва", "ина", "ына")) and len(word) > 5:
        return word[:-1] + "ой"
    if last == "а":
        return word[:-1] + {"2": "и" if word[-2] in "гкхжчшщ" else "ы", "3": "е", "5": "ей" if word[-2] in "жчшщц" else "ой"}[case]
    if word.endswith("ия"):
        return word[:-1] + {"2": "и", "3": "и", "5": "ей"}[case]
    if last == "я":
        return word[:-1] + {"2": "и", "3": "е", "5": "ей"}[case]
    if last in "йь":
        return word if last == "ь" and female else word[:-1] + {"2": "я", "3": "ю", "5": "ем"}[case]
    return word if female or last in "оеиуюэы" else word + {"2": "а", "3": "у", "5": "ом"}[case]


def _person(fake, lang):
    female = fake.pybool()
    sex = "female" if female else "male"
    first = getattr(fake, "first_name_" + sex)()
    last = getattr(fake, "last_name_" + sex, fake.last_name)()
    login = None
    if lang == "ja":
        romaji = (fake.first_romanized_name(), fake.last_romanized_name())
        login = f"{romaji[0]}.{romaji[1]}".lower()
    elif lang == "ru":
        login = f"{first} {last}".lower().translate(_RU).replace("_", "").replace(" ", ".")
    elif first.isascii() and last.isascii():
        login = f"{first}.{last}".lower().replace(" ", "")
    return first, last, female, login or "post" + str(fake.pyint(10, 99))


def _address(fake, lang, dice):
    n, m, k = dice.randint(1, 190), dice.randint(1, 28), dice.randint(1, 9)
    if lang == "zh":
        return f"{fake.province()}{fake.city_name()}市{fake.district()}区{dice.choice(['人民', '建设', '文化', '解放', '中山', '和平', '光明'])}{dice.choice(['路', '街', '大道', '东路'])}{n}号" + dice.choice(["", f"{k}栋{m}室", f"{k}号楼{k}单元{m}01室"])
    if lang == "ja":
        return dice.choice(["", f"〒{dice.randint(100, 899)}-{dice.randint(1000, 9999)} "]) + f"{fake.prefecture()}{fake.city()}{fake.town()}{k}丁目{m}番{k}号" + dice.choice(["", f" {fake.building_name()}{m}0{k}"])
    if lang == "ru":
        street = dice.choice(["Садовая", "Лесная", "Новая", "Школьная", "Заречная", "Полевая", "Гоголя"])
        return dice.choice([f"г. {fake.city_name()}, ул. {street}, д. {n}, кв. {m}", f"{dice.randint(101000, 690000)}, {fake.city_name()}, {street} улица, дом {n}, офис {m}", f"{fake.city_name()}, проспект {street}, {n}, корп. {k}, кв. {m}"])
    if lang == "ar":
        street = dice.choice(["النخيل", "الزهور", "السلام", "الجامعة", "البحر", "الوحدة"])
        return dice.choice([f"شارع {street}، مبنى {n}، شقة {m}، حي {dice.choice(['الياسمين', 'الورود', 'الربيع'])}، {fake.city_name()}" if hasattr(fake, "city_name") else f"شارع {street}، مبنى {n}، شقة {m}", f"{n} شارع {street}، الطابق {k}، حي الياسمين"])
    if lang == "nl":
        return f"{fake.street_name()} {n}{dice.choice(['', 'a', '-2', ' bis'])}, {fake.postcode()} {fake.city()}"
    if lang == "br":
        return f"{dice.choice(['Rua', 'Avenida', 'Travessa'])} {fake.last_name()} {fake.last_name()}, {n}{dice.choice(['', f', apto {m}', f' - Bloco {k}, Ap. {m}'])}, {fake.bairro()}, {fake.city()} - {fake.estado_sigla()}, {dice.randint(10_100, 99000)}-{dice.randint(100, 999)}"
    return f"{dice.choice(['Rua', 'Avenida', 'Travessa', 'Praceta'])} {dice.choice(['de', 'do', 'da'])} {fake.last_name()}, {n}{dice.choice(['', f', {k}.º Esq.', f', {k}º Dto'])}, {dice.randint(1000, 8900)}-{dice.randint(100, 999)} {fake.city()}"


def documents():
    from faker import Faker
    for lang, locale in LOCALES.items():
        fake = Faker(locale)
        halves = [half.split(";") for half in SENTENCES[lang].split("|")]
        for part in (0, 1):
            words = {k: v.split("|")[part] for k, v in LABELS[lang].items()}
            shared = SHARED[:SHARED_READ] if part == 0 else SHARED[SHARED_READ:]
            layouts = [re.sub(r"\{([a-z]+)\}", lambda m: words[m[1]], re.sub(r"\{([a-z]+)\}", lambda m: words[m[1]], x)).replace("{{", "{").replace("}}", "}") for x in shared] + halves[part] * 2
            for i, layout in enumerate(layouts * 3):
                fake.seed_instance(zlib.crc32(f"{lang}{part}{i}".encode()))
                yield (lang, "read" if part == 0 else "check", *_filled(layout, lang, fake, random.Random(f"{lang}{part}{i}")))
        for x in NOBODY[lang].split(";"):
            yield lang, "nobody", x, []


def _filled(layout, lang, fake, dice):
    people, text, spans, at = {}, "", [], 0
    for m in re.finditer(r"\{([NFLEAW])(\d?)(?:\.(\d))?\}", layout):
        text, at = text + layout[at:m.start()], m.end()
        if m[1] in "AW":
            value = _address(fake, lang, dice)
        else:
            first, last, female, login = people.setdefault(m[3], _person(fake, lang))
            f, s = _case(first, m[2], female), _case(last, m[2], female)
            glue = "" if lang == "zh" or lang == "ja" and zlib.crc32(layout.encode()) % 2 else " "
            value = {"N": s + glue + f if lang in ("zh", "ja") else f"{f} {s}", "F": f, "L": s, "E": login + "@example.com"}[m[1]]
        spans.append((len(text), len(text) + len(value), {"N": "full", "F": "first", "L": "last", "E": "email", "A": "address", "W": "address"}[m[1]]))
        text += value
    return text + layout[at:], spans


_detector = None


def _run(doc):
    global _detector
    if _detector is None:
        sys.stderr = open(os.devnull, "w")
        from hush_engine.detectors import PIIDetector
        _detector = PIIDetector()
    text = doc[2]
    return [(e.start, e.end, e.entity_type, e.pattern_name) for e in _detector.analyze_text(text)]


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(prog="python -m evaluation.names_abroad")
    ap.add_argument("--misses", help="languages, with commas between them")
    ap.add_argument("--needless", action="store_true", help="what is hidden in texts about nobody")
    ap.add_argument("--count", type=int, default=12)
    args = ap.parse_args()
    docs = list(documents())
    with mp.get_context("spawn").Pool(2) as pool:
        found = pool.map(_run, docs, 20)
    score, missed, nobody = defaultdict(lambda: [0, 0]), defaultdict(list), defaultdict(list)
    for (lang, part, text, spans), got in zip(docs, found):
        hidden = {i for a, b, *_ in got for i in range(a, b)}
        if part == "nobody":
            nobody[lang] += [(text[a:b], kind, rule) for a, b, kind, rule in got if kind in ("PERSON", "LOCATION", "COMPANY", "ADDRESS")]
        for a, b, kind in spans:
            ok = all(i in hidden for i in range(a, b) if text[i].isalnum())
            score[lang, part, kind][0] += ok
            score[lang, part, kind][1] += 1
            if not ok and part == "read":
                value = "".join("█" if i in hidden else text[i] for i in range(a, b))
                missed[lang].append(f"{kind:8s} {text[max(0, a - 30):a]}[[{value}]]{text[b:b + 20]}".replace("\n", "/"))
    kinds = ("full", "first", "last", "address")
    print("        " + "".join(f"{k:>18s}" for k in kinds) + "      all   needless")
    for lang in LOCALES:
        for part in ("read", "check"):
            rows = [score[lang, part, k] for k in kinds]
            print(f"{lang} {part:5s}" + "".join(f"{ok:10d}/{n:<4d}{ok / max(n, 1):4.0%}" for ok, n in rows) + f"   {sum(r[0] for r in rows) / sum(r[1] for r in rows):6.1%}" + (f"   {len(nobody[lang])}" if part == "read" else ""))
    for lang in args.misses.split(",") if args.misses else ():
        print(f"## {lang}: {len(missed[lang])}")
        for x in random.Random(2).sample(missed[lang], min(args.count, len(missed[lang]))):
            print("  ", x)
    if args.needless:
        for lang, x in nobody.items():
            print(lang, x)


if __name__ == "__main__":
    main()
