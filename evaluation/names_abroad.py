"""Invented people and addresses in Chinese, Japanese, Russian, Arabic, Portuguese and Dutch, in running text, tables, lists, chats and code.

    python -m evaluation.names_abroad                    # all parts, totals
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

# More wordings of the "read" kind. {G} is the long form of a full name
MORE = {
    "zh": "今天的手术由{N.1}主刀，麻醉师是{N.2}。;{N.1}同学获得一等奖。;老板，我是隔壁店的{N.1}，钥匙在您那里吗？;房东{N.1}不同意退押金。;遗失声明：本人{N.1}不慎遗失护照一本。;我弟弟叫{N.1}，今年上初三。;发件人：{N.1}\n主题：请假\n领导您好，我明天请假一天。;《春天的故事》作者{N.1}现居外地。;嫌疑人{N.1}已被警方控制。;微信群里{N.1}发了三张照片，{N.2}点了赞。;签收人（签字）：{N.1};法定代表人 {N.1} 职务 董事长;因{N.1}与{N.2}离婚纠纷一案，本院依法受理。;新来的实习生{N.1}坐在窗边。;请把发票寄到{A}，收件人{N.1}。;事故发生在{A}门口。",
    "ja": "執刀医は{N.1}、麻酔は{N.2}が担当しました。;入賞者は{N.1}君と{N.2}さんです。;隣の{L.1}ですが、鍵を預かっていませんか。;大家の{L.1}さんから電話がありました。;弟の{F.1}は中学三年です。;差出人：{N.1}\n件名：休暇の件\n明日お休みをいただきます。;著者の{N.1}は京都在住です。;{L.1}、{L.2}の両名が現場に向かった。;保護者氏名（署名）　{N.1};代表取締役　{N.1};{N.1}と申しますが、予約の変更をお願いします。;{F.1}、宿題は終わったの？;新人の{L.1}くんは窓側の席です。;請求書は{A}、{N.1}宛にお送りください。;事故は{A}の前で起きました。",
    "ru": "Операцию провёл {N.1}, ассистировал {N.2}.;Первое место заняла {N.1}.;Это {F.1} из соседнего магазина, ключи у вас?;Хозяин квартиры {N.1} не вернул залог.;Мой младший брат {F.1} учится в девятом классе.;От кого: {N.1}\nТема: отпуск\nДобрый день, завтра меня не будет.;Вместе с {N5.1} пришли {N.2} и его отец.;Иск {N2.1} к {N3.2} о разделе имущества принят.;Подпись: {N.1};Генеральный директор {N.1};{F.1} и {F.2} поженились летом.;Напомни {F3.1} про урок.;На совещании не было {L2.1}.;За {N2.1} расписалась {N.2}.;Счёт пришлите на адрес {A}, получатель {N.1}.;Авария случилась у дома {A}.",
    "ar": "أجرى العملية الدكتور {N.1} بمساعدة {N.2}.;فازت {N.1} بالمركز الأول.;معك {F.1} من المحل المجاور، هل المفاتيح عندكم؟;صاحب الشقة {N.1} رفض إعادة التأمين.;أخي الصغير {F.1} في الصف التاسع.;من: {N.1}\nالموضوع: إجازة\nمساء الخير، لن أحضر غدا.;الدعوى المرفوعة من {N.1} ضد {N.2} بشأن الميراث.;التوقيع: {N.1};المدير العام {N.1};تزوج {F.1} و{F.2} في الصيف.;ذكّر {F.1} بموعد الدرس.;لم يحضر {L.1} الاجتماع.;كتب المقال {N.1} من تونس.;أرسلوا الفاتورة إلى {A}، باسم {N.1}.;وقع الحادث أمام {A}.",
    "pt": "A cirurgia foi feita por {G.1}, com a ajuda de {N.2}.;{N.1} ficou em primeiro lugar.;Daqui fala a {F.1} da loja ao lado, as chaves estão aí?;O senhorio, {G.1}, não devolveu a caução.;O meu irmão mais novo, o {F.1}, anda no nono ano.;De: {G.1}\nAssunto: Férias\nBom dia, amanhã não vou.;Ação movida por {G.1} contra {G.2}.;Assinatura: {G.1};O {F.1} e a {F.2} casaram no verão.;Lembra a {F.1} da aula.;O {L.1} faltou à reunião.;Foi a {N.1} quem escreveu o artigo.;EU, {G.1}, DECLARO QUE RECEBI AS CHAVES.;Enviem a fatura para {A}, ao cuidado de {N.1}.;O acidente foi em frente à {A}.;Testemunhas: {G.1}; {G.2}".replace("; {G.2}", " e {G.2}"),
    "nl": "De operatie is gedaan door {N.1}, met hulp van {N.2}.;{N.1} werd eerste.;Met {F.1} van de winkel hiernaast, liggen de sleutels bij jullie?;Huisbaas {N.1} betaalde de borg niet terug.;Mijn broertje {F.1} zit in de derde klas.;Van: {N.1}\nOnderwerp: Verlof\nGoedemorgen, morgen ben ik er niet.;De zaak van {N.1} tegen {N.2} is gisteren behandeld.;Handtekening: {N.1};{F.1} en {F.2} zijn in de zomer getrouwd.;Herinner {F.1} aan de les.;{L.1} was niet bij de vergadering.;Het artikel is van {N.1}.;Directeur {N.1} opende de avond.;Stuur de factuur naar {A}, ter attentie van {N.1}.;Het ongeluk gebeurde voor {A}.",
}
MORE["br"] = ("A cirurgia foi feita por {G.1}, com a ajuda de {N.2}.;{N.1} ficou em primeiro lugar.;Aqui é a {F.1} da loja do lado, as chaves estão aí?;O dono do apartamento, {G.1}, não devolveu o depósito.;Meu irmão caçula, o {F.1}, está no nono ano.;De: {G.1}\nAssunto: Férias\nBom dia, amanhã não vou.;Ação movida por {G.1} contra {G.2}.;Assinatura: {G.1};O {F.1} e a {F.2} casaram no verão.;"
               "Lembra a {F.1} da aula.;O {L.1} faltou na reunião.;Foi a {N.1} quem escreveu o artigo.;EU, {G.1}, DECLARO QUE RECEBI AS CHAVES.;Mandem a nota fiscal para {A}, aos cuidados de {N.1}.;O acidente foi na frente da {A}.")
NOBODY_MORE = {
    "zh": "手术很成功，病人正在休息。;老师表扬了全班同学。;公告：电梯周一检修。;发件人：系统通知\n主题：密码已更改;小麦和高粱的收成不错。;董事长办公室在三楼。;房东要求提前一个月通知。;作者保留所有权利。;安静的地方适合读书。;签收人（签字）：",
    "ja": "手術は無事に終わりました。;先生が生徒をほめました。;お知らせ：月曜日にエレベーターを点検します。;差出人：自動通知\n件名：パスワード変更;大家さんの許可が必要です。;代表取締役の挨拶;森の中の小さな店です。;著者は全ての権利を有します。;春の花が咲いています。;保護者氏名（署名）",
    "ru": "Операция прошла успешно.;Учитель похвалил весь класс.;Объявление: в понедельник лифт не работает.;От кого: Служба уведомлений\nТема: пароль изменён;Хозяин квартиры просит предупредить за месяц.;Генеральный директор принимает по вторникам.;Автор сохраняет все права.;Любовь к порядку помогает в работе.;Подпись: ;Счёт оплачен Покупателем.",
    "ar": "انتهت العملية بنجاح.;أثنى المعلم على الصف كله.;إعلان: المصعد معطل يوم الاثنين.;من: خدمة الإشعارات\nالموضوع: تغيير كلمة المرور;صاحب الشقة يطلب إشعارا قبل شهر.;المدير العام يستقبل يوم الثلاثاء.;جميع الحقوق محفوظة للمؤلف.;كان الربيع جميلا هذا العام.;التوقيع: ;فاز الفريق بالمركز الأول.",
    "pt": "A cirurgia correu bem.;A professora elogiou a turma toda.;Aviso: o elevador está parado na segunda.;De: Serviço de Notificações\nAssunto: Palavra-passe alterada;O Conselho de Administração reúne na terça.;O Autor reserva todos os direitos.;A Primavera chegou cedo este ano.;Assinatura: ;O Cliente paga na entrega.;Relatório Anual de Contas",
    "nl": "De operatie is goed gegaan.;De juf gaf de hele klas een compliment.;Mededeling: de lift staat maandag stil.;Van: Meldingen\nOnderwerp: Wachtwoord gewijzigd;De Raad van Bestuur komt dinsdag bijeen.;De Auteur behoudt alle rechten.;De Lente kwam vroeg dit jaar.;Handtekening: ;De Koper betaalt bij levering.;Jaarverslag en Jaarrekening",
}
NOBODY_MORE["br"] = NOBODY_MORE["pt"]

# More wordings again
LAST = {
    "zh": "昨晚{N.1}给我打了电话。;我和{N.1}是大学同学。;{N.1}的航班晚点了两个小时。;这篇论文的第一作者是{N.1}，通讯作者是{N.2}。;经理批准了{N.1}的休假申请。;楼下的{N.1}把快递拿错了。;会议纪要：{N.1}建议推迟上线，{N.2}反对。;祝{N.1}生日快乐！;班主任{N.1}今天家访。;法官询问{N.1}当晚的行踪。;【值班】周一 {N.1} 周二 {N.2};姐姐{N.1}在银行上班。;把钥匙留给{N.1}。;{N.1}，你明天能来吗？;我搬到了{A}。",
    "ja": "昨夜{N.1}から電話があった。;{N.1}とは大学の同期です。;論文の筆頭著者は{N.1}、責任著者は{N.2}である。;{L.1}の休暇申請を承認しました。;{N.1}の便が二時間遅れています。;議事録：{L.1}は延期を提案、{L.2}は反対。;{F.1}、お誕生日おめでとう！;担任の{L.1}先生が家庭訪問に来ます。;裁判官は{N.1}に当夜の行動を尋ねた。;【当番】月曜 {L.1} 火曜 {L.2};姉の{F.1}は銀行で働いています。;鍵は{L.1}さんに預けてください。;{F.1}ちゃんの運動会は来週です。;先月{A}に引っ越しました。",
    "ru": "Вчера вечером звонила {N.1}.;Мы с {N5.1} учились вместе.;Рейс {N2.1} задержали на два часа.;Первый автор статьи {N.1}, редактор {N.2}.;Начальник одобрил отпуск {N3.1}.;Протокол: {L.1} предлагает перенести запуск, {L.2} против.;С днём рождения, {F.1}!;Классный руководитель {N.1} придёт к нам домой.;Судья спросил {N2.1} о том вечере.;Дежурства: понедельник {L.1}, вторник {L.2};Сестра {F.1} работает в банке.;Оставьте ключи {F3.1}.;{F.1}, сможешь завтра прийти?;Без {F2.1} мы не справимся.;Мы переехали на новый адрес: {A}.",
    "ar": "اتصل بي {N.1} ليلة أمس.;درست مع {N.1} في الجامعة.;تأخرت رحلة {N.1} ساعتين.;المؤلف الأول للبحث {N.1} والمحرر {N.2}.;وافق المدير على إجازة {N.1}.;محضر الاجتماع: اقترح {N.1} التأجيل وعارض {N.2}.;عيد ميلاد سعيد يا {F.1}!;مربية الصف {N.1} ستزورنا اليوم.;سأل القاضي {N.1} عن تلك الليلة.;المناوبة: الاثنين {N.1}، الثلاثاء {N.2};أختي {F.1} تعمل في البنك.;اترك المفاتيح عند {F.1}.;{F.1}، هل تستطيع الحضور غدا؟;لن ننجح بدون {F.1}.;انتقلنا إلى {A}.",
    "pt": "A {N.1} ligou ontem à noite.;Estudei com o {G.1} na faculdade.;O voo de {G.1} atrasou duas horas.;O primeiro autor do artigo é {G.1} e a editora é {N.2}.;O chefe aprovou as férias de {N.1}.;Ata: {L.1} propõe adiar, {L.2} é contra.;Parabéns, {F.1}!;A diretora de turma, {G.1}, vem cá a casa.;O juiz perguntou a {N.1} onde estava nessa noite.;Escala: segunda {F.1}, terça {F.2};A minha irmã {F.1} trabalha no banco.;Deixa as chaves com a {F.1}.;{F.1}, podes vir amanhã?;Sem o {F.1} não conseguimos.;Mudámo-nos para a {A}.",
    "nl": "{N.1} belde gisteravond.;Ik heb met {N.1} gestudeerd.;De vlucht van {N.1} had twee uur vertraging.;De eerste auteur is {N.1} en de redacteur is {N.2}.;De chef keurde het verlof van {N.1} goed.;Notulen: {L.1} wil uitstel, {L.2} is tegen.;Gefeliciteerd, {F.1}!;Mentor {N.1} komt bij ons thuis.;De rechter vroeg {N.1} naar die avond.;Rooster: maandag {F.1}, dinsdag {F.2};Mijn zus {F.1} werkt bij de bank.;Laat de sleutels bij {F.1} liggen.;{F.1}, kun je morgen komen?;Zonder {F.1} lukt het niet.;We zijn verhuisd naar {A}.",
}
LAST["br"] = LAST["pt"].replace("vem cá a casa", "vem em casa").replace("podes vir", "você pode vir").replace("Mudámo-nos", "Nos mudamos").replace("Deixa as", "Deixe as")
NOBODY_LAST = {
    "zh": "昨晚下了一场大雨。;航班晚点了两个小时。;经理批准了休假申请。;楼下的超市关门了。;会议决定推迟上线。;祝大家新年快乐！;把钥匙留给前台。;银行今天不营业。;安全出口在左边。;和平与发展是时代主题。;高速公路正在施工。;请向前走三百米。",
    "ja": "昨夜は大雨でした。;便が二時間遅れています。;休暇申請を承認しました。;会議は延期になりました。;新年おめでとうございます。;鍵は受付に預けてください。;銀行は本日休業です。;非常口は左側です。;平和と発展が時代の主題である。;高速道路は工事中です。;小林の中を歩いた。;隣の店は閉まっています。",
    "ru": "Вчера вечером был сильный дождь.;Рейс задержали на два часа.;Начальник одобрил отпуск.;Магазин внизу закрыт.;С Новым годом!;Оставьте ключи на ресепшене.;Банк сегодня не работает.;Запасной выход слева.;Мир и развитие важны всем.;Дорога закрыта на ремонт.;Понедельник, вторник и среда свободны.;Надежда умирает последней.",
    "ar": "هطل مطر غزير ليلة أمس.;تأخرت الرحلة ساعتين.;وافق المدير على الإجازة.;المتجر في الأسفل مغلق.;كل عام وأنتم بخير!;اترك المفاتيح عند الاستقبال.;البنك مغلق اليوم.;مخرج الطوارئ على اليسار.;السلام والتنمية مهمان للجميع.;الطريق السريع قيد الصيانة.;الاثنين والثلاثاء متاحان.;هذا أمل جديد للشباب.",
    "pt": "Ontem à noite choveu muito.;O voo atrasou duas horas.;O chefe aprovou as férias.;A loja de baixo está fechada.;Feliz Ano Novo!;Deixa as chaves na Receção.;O Banco hoje não abre.;A Saída de Emergência é à esquerda.;A paz e o desenvolvimento importam a todos.;A autoestrada está em obras.;Segunda e Terça estão livres.;A Esperança é a última a morrer.",
    "nl": "Gisteravond regende het hard.;De vlucht had twee uur vertraging.;De chef keurde het verlof goed.;De winkel beneden is dicht.;Gelukkig Nieuwjaar!;Laat de sleutels bij de Receptie.;De Bank is vandaag gesloten.;De Nooduitgang is links.;Vrede en ontwikkeling zijn belangrijk.;De snelweg wordt gerepareerd.;Maandag en Dinsdag zijn vrij.;De Zon schijnt weer.",
}
NOBODY_LAST["br"] = NOBODY_LAST["pt"]

# Counted once before the last changes to the rules
THIRD = {
    "zh": "我妹妹和{N.1}订婚了。;{N.1}丢了一把雨伞，被{N.2}捡到。;昨天体检时，护士给{N.1}量了血压。;{N.1}的论文得了满分。;合唱团由{N.1}指挥。;听说{N.1}搬家了。;保单受益人为{N.1}。;{N.1}欠{N.2}五千块。;主席宣布{N.1}当选。;寻人：{N.1}，走失时穿蓝色外套。;{N.1}拍的照片真好看！;下一位，{N.1}。;汇款已转到{N.1}账户。;明年{N.1}就退休了。",
    "ja": "妹が{N.1}と婚約しました。;{N.1}が傘をなくし、{N.2}が拾った。;看護師が{N.1}の血圧を測った。;合唱団の指揮は{N.1}です。;{L.1}が引っ越したそうだ。;保険金受取人は{N.1}とする。;{L.1}は{L.2}に五万円を借りている。;議長は{N.1}の当選を告げた。;次の方、{L.1}さん、どうぞ。;{F.1}が撮った写真はきれいだ。;来年、{L.1}も定年です。;迷子のお知らせ：{F.1}ちゃん、五歳。;振込先は{N.1}名義の口座です。",
    "ru": "Моя сестра обручилась с {N5.1}.;{N.1} потеряла зонт, а {N.2} его нашла.;Медсестра измерила {N3.1} давление.;Хором дирижирует {N.1}.;Говорят, {L.1} переезжает.;Выгодоприобретатель по полису: {N.1}.;{L.1} должен {L3.2} пять тысяч.;Председатель объявил, что избран {N.1}.;Следующий, {L.1}!;Фотографии {F2.1} всем понравились.;В следующем году {F.1} выходит на пенсию.;Пропал человек: {N.1}, был в синей куртке.;Перевод ушёл на счёт {N2.1}.;Кто видел {F2.1}?",
    "ar": "خُطبت أختي إلى {N.1}.;فقدت {N.1} مظلتها فوجدها {N.2}.;قاست الممرضة ضغط {N.1} صباح اليوم.;يقود الجوقة {N.1}.;سمعت أن {N.1} سينتقل إلى مدينة أخرى.;المستفيد من الوثيقة هو {N.1}.;{F.1} مدين لـ{F.2} بخمسة آلاف.;أعلن الرئيس فوز {N.1}.;التالي، {N.1}، تفضل.;صور {F.1} جميلة جدا.;سيتقاعد {N.1} العام القادم.;مفقود: {N.1}، كان يرتدي سترة زرقاء.;أودع المبلغ في حساب {N.1}.;من رأى {F.1}؟",
    "pt": "A minha irmã ficou noiva de {N.1}.;{N.1} perdeu o guarda-chuva e {N.2} encontrou-o.;A enfermeira mediu a tensão a {G.1}.;O coro é dirigido por {N.1}.;Dizem que {L.1} vai mudar de casa.;Beneficiário da apólice: {G.1}.;{F.1} deve cinco mil euros a {F.2}.;O presidente anunciou a eleição de {G.1}.;A seguir, {N.1}!;As fotografias da {F.1} ficaram lindas.;Para o ano {F.1} reforma-se.;Desaparecido: {G.1}, vestia casaco azul.;A transferência foi para a conta de {N.1}.;Quem viu o {F.1}?",
    "nl": "Mijn zus is verloofd met {N.1}.;{N.1} verloor een paraplu en {N.2} vond hem.;De zuster mat de bloeddruk van {N.1}.;Het koor staat onder leiding van {N.1}.;Ze zeggen dat {L.1} gaat verhuizen.;Begunstigde van de polis: {N.1}.;{F.1} is {F.2} vijfduizend euro schuldig.;De voorzitter maakte bekend dat {N.1} gekozen is.;De volgende, {N.1}!;De foto's van {F.1} zijn prachtig.;Volgend jaar gaat {F.1} met pensioen.;Vermist: {N.1}, droeg een blauwe jas.;Het geld ging naar de rekening van {N.1}.;Wie heeft {F.1} gezien?",
}
THIRD["br"] = THIRD["pt"].replace("encontrou-o", "achou").replace("a tensão a", "a pressão de").replace("euros", "reais").replace("Para o ano {F.1} reforma-se", "Ano que vem {F.1} se aposenta").replace("A seguir", "Próximo")
NOBODY_THIRD = {
    "zh": "护士给病人量了血压。;合唱团下周演出。;听说楼上搬家了。;主席宣布会议开始。;下一位，请进。;明年房租会上涨。;照片拍得真好看！;保单将于下月到期。;金属和石油都涨价了。;田里的庄稼长高了。;他住在江边的老房子里。;时间来得及，别着急。",
    "ja": "看護師が血圧を測った。;合唱団は来週公演します。;議長は開会を告げた。;次の方、どうぞ。;来年、家賃が上がります。;写真はきれいに撮れた。;保険は来月で切れます。;金と銀が値上がりした。;田の稲が伸びた。;川の近くの古い家に住む。;森の空気はおいしい。;中の人に聞いてください。",
    "ru": "Медсестра измерила давление.;Хор выступает на следующей неделе.;Говорят, соседи переезжают.;Председатель открыл собрание.;Следующий, пожалуйста!;В следующем году вырастет аренда.;Фотографии всем понравились.;Полис заканчивается через месяц.;Золото и нефть подорожали.;Любовь к музыке у нас общая.;Дом стоит у реки.;Роман вышел в прошлом году.",
    "ar": "قاست الممرضة ضغط المريض.;تغني الجوقة الأسبوع القادم.;سمعت أن الجيران سينتقلون.;افتتح الرئيس الجلسة.;التالي، تفضل.;سترتفع الإيجارات العام القادم.;الصور جميلة جدا.;تنتهي الوثيقة بعد شهر.;ارتفع سعر الذهب والنفط.;البيت قريب من النهر.;صدرت الرواية العام الماضي.;نور القمر ساطع الليلة.",
    "pt": "A enfermeira mediu a tensão.;O coro atua na próxima semana.;Dizem que os vizinhos vão mudar.;O Presidente abriu a sessão.;A seguir, por favor!;Para o ano a renda sobe.;As fotografias ficaram lindas.;A apólice termina daqui a um mês.;O Ouro e o Petróleo subiram.;A casa fica perto do Rio.;O Romance saiu no ano passado.;A Lua está cheia.",
    "nl": "De zuster mat de bloeddruk.;Het koor treedt volgende week op.;Ze zeggen dat de buren verhuizen.;De Voorzitter opende de zitting.;De volgende, graag!;Volgend jaar stijgt de huur.;De foto's zijn prachtig.;De polis loopt over een maand af.;Goud en Olie werden duurder.;Het huis staat bij de Rivier.;De Roman verscheen vorig jaar.;De Maan is vol.",
}
NOBODY_THIRD["br"] = NOBODY_THIRD["pt"]

# Written after the rules were finished, and only ever counted: no rule was made from what is missed here
UNSEEN = {
    "zh": "电梯里遇到{N.1}，聊了几句。;{N.1}弹钢琴弹得很好。;驾驶证上的名字是{N.1}。;{N.1}因病请假三天。;仓库钥匙由{N.1}保管。;请{N.1}到二楼领取包裹。;表演者：{N.1}（小提琴）;{N.1}骑车摔伤了膝盖。;这张照片里左边是{N.1}，右边是{N.2}。;姑姑{N.1}从外地回来了。;教练{N.1}安排了训练计划。;群主{N.1}禁言了{N.2}。;信封上写着“{N.1}亲启”。",
    "ja": "エレベーターで{N.1}に会った。;{N.1}はピアノが上手だ。;免許証の名前は{N.1}になっている。;{L.1}は病気で三日休んだ。;倉庫の鍵は{L.1}が管理しています。;演奏者：{N.1}（バイオリン）;{L.1}が自転車で転んだ。;左が{N.1}、右が{N.2}です。;叔母の{F.1}が帰ってきた。;コーチの{N.1}が練習を組んだ。;封筒に「{N.1}様」と書いてある。;{N.1}、三十二歳、会社員。",
    "ru": "В лифте встретил {N2.1}.;{F.1} прекрасно играет на пианино.;В правах указано имя {N.1}.;{L.1} болеет третий день.;Ключи от склада хранит {N.1}.;Исполнитель: {N.1} (скрипка);{F.1} упала с велосипеда.;Слева на фото {N.1}, справа {N.2}.;Приехала тётя {F.1}.;Тренер {L.1} составил план.;На конверте написано: {N3.1} лично в руки.;Познакомьтесь, это {N.1}.;Я видела {F2.1} с {F5.2} в парке.",
    "ar": "قابلت {N.1} في المصعد.;{F.1} تعزف على البيانو ببراعة.;الاسم في رخصة القيادة هو {N.1}.;{N.1} مريض منذ ثلاثة أيام.;يحتفظ {N.1} بمفاتيح المخزن.;العازف: {N.1} (كمان);سقطت {F.1} عن الدراجة.;على يسار الصورة {N.1} وعلى يمينها {N.2}.;وصلت خالتي {F.1} من السفر.;المدرب {N.1} وضع الخطة.;كتب على الظرف: إلى {N.1} شخصيا.;أعرفك على {N.1}، زميلنا الجديد.;رأيت {F.1} مع {F.2} في الحديقة.",
    "pt": "Encontrei {N.1} no elevador.;A {F.1} toca piano muito bem.;O nome na carta de condução é {G.1}.;O {L.1} está doente há três dias.;As chaves do armazém estão com {N.1}.;Intérprete: {G.1} (violino);A {F.1} caiu da bicicleta.;À esquerda na foto {N.1}, à direita {N.2}.;Chegou a tia {F.1}.;O treinador {L.1} fez o plano.;No envelope lê-se: para {G.1}, em mão.;Apresento-te {N.1}, o novo colega.;Vi a {F.1} com o {F.2} no parque.",
    "nl": "In de lift kwam ik {N.1} tegen.;{F.1} speelt prachtig piano.;Op het rijbewijs staat {N.1}.;{L.1} is al drie dagen ziek.;{N.1} bewaart de sleutels van het magazijn.;Uitvoerende: {N.1} (viool);{F.1} viel van de fiets.;Links op de foto {N.1}, rechts {N.2}.;Tante {F.1} is aangekomen.;Trainer {L.1} maakte het schema.;Op de envelop staat: aan {N.1}, persoonlijk.;Dit is {N.1}, onze nieuwe collega.;Ik zag {F.1} met {F.2} in het park.",
}
UNSEEN["br"] = UNSEEN["pt"].replace("carta de condução", "carteira de motorista").replace("lê-se", "está escrito").replace("Apresento-te", "Te apresento")
NOBODY_UNSEEN = {
    "zh": "电梯坏了，请走楼梯。;弹钢琴需要耐心。;驾驶证下个月到期。;因病请假需要证明。;仓库钥匙在前台。;包裹请到二楼领取。;教练安排了训练计划。;左边是超市，右边是银行。;高铁和飞机都晚点。;白菜和萝卜便宜了。;安静一点，孩子睡了。;万事如意，身体健康！",
    "ja": "エレベーターは故障中です。;ピアノの練習には根気がいる。;免許証は来月で切れます。;倉庫の鍵は受付にあります。;左が銀行、右が駅です。;コーチが練習を組んだ。;病気で三日休んだ。;自転車は裏に止めてください。;公園の桜が満開だ。;山田駅で降りてください。;天気は晴れ、風は北から。;会社員、三十二歳。",
    "ru": "Лифт сломан.;Играть на пианино непросто.;Права действуют до осени.;Ключи от склада на вахте.;Слева банк, справа вокзал.;Тренер составил план.;Велосипед стоит во дворе.;В парке цветёт сирень.;Третий день идёт дождь.;Тётя приехала вчера.;Слава победителям!;Майя и ацтеки строили пирамиды.",
    "ar": "المصعد معطل.;العزف على البيانو يحتاج إلى صبر.;تنتهي الرخصة الشهر القادم.;مفاتيح المخزن عند الحارس.;على اليسار بنك وعلى اليمين محطة.;وضع المدرب الخطة.;الدراجة خلف المبنى.;أزهرت الأشجار في الحديقة.;السماء صافية اليوم.;وصلت الطائرة في موعدها.;هذا شريف وعادل في حكمه.;شكرا جزيلا لكم.",
    "pt": "O elevador está avariado.;Tocar piano exige paciência.;A carta caduca em maio.;As chaves estão na Portaria.;À esquerda o Banco, à direita a Estação.;O treinador fez o plano.;A bicicleta está lá fora.;As flores do Parque abriram.;Chove há três dias.;A tia chegou ontem.;Vitória no último minuto!;O Pinheiro caiu com o vento.",
    "nl": "De lift is kapot.;Piano spelen vraagt geduld.;Het rijbewijs verloopt in mei.;De sleutels liggen bij de Portier.;Links de Bank, rechts het Station.;De trainer maakte het schema.;De fiets staat buiten.;De bloemen in het Park bloeien.;Het regent al drie dagen.;Tante kwam gisteren aan.;Winst in de laatste minuut!;De Eik viel om door de storm.",
}
NOBODY_UNSEEN["br"] = NOBODY_UNSEEN["pt"]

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


def _long(fake, lang, first, last, dice):
    """Given names, family names of both sides and the words between them: "Ana Rita da Costa Reis"."""
    if lang not in ("pt", "br"):
        return f"{first} {last}"
    name = f"{first}{dice.choice(['', ' ' + fake.first_name()])} {dice.choice(['', 'de ', 'da ', 'dos '])}{fake.last_name()} {last}"
    return name.upper() if dice.random() < .3 else name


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
        for part, texts in (("more", MORE), ("last", LAST), ("third", THIRD), ("unseen", UNSEEN)):
            for i, layout in enumerate(texts[lang].split(";") * 4):
                fake.seed_instance(zlib.crc32(f"{lang}{part}{i}".encode()))
                yield (lang, part, *_filled(layout, lang, fake, random.Random(f"{lang}{part}{i}")))
        for x in NOBODY[lang].split(";"):
            yield lang, "nobody", x, []
        for x in NOBODY_MORE[lang].split(";"):
            yield lang, "nobody more", x, []
        for x in NOBODY_LAST[lang].split(";"):
            yield lang, "nobody last", x, []
        for x in NOBODY_THIRD[lang].split(";"):
            yield lang, "nobody third", x, []
        for x in NOBODY_UNSEEN[lang].split(";"):
            yield lang, "nobody unseen", x, []


def _filled(layout, lang, fake, dice):
    people, text, spans, at = {}, "", [], 0
    for m in re.finditer(r"\{([NGFLEAW])(\d?)(?:\.(\d))?\}", layout):
        text, at = text + layout[at:m.start()], m.end()
        if m[1] in "AW":
            value = _address(fake, lang, dice)
        else:
            first, last, female, login = people.setdefault(m[3], _person(fake, lang))
            f, s = _case(first, m[2], female), _case(last, m[2], female)
            glue = "" if lang == "zh" or lang == "ja" and zlib.crc32(layout.encode()) % 2 else " "
            value = {"N": s + glue + f if lang in ("zh", "ja") else f"{f} {s}", "F": f, "L": s, "E": login + "@example.com"}[m[1]] if m[1] != "G" else _long(fake, lang, f, s, dice)
        spans.append((len(text), len(text) + len(value), {"N": "full", "G": "full", "F": "first", "L": "last", "E": "email", "A": "address", "W": "address"}[m[1]]))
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
        if part.startswith("nobody"):
            nobody[lang, part] += [(text[a:b], kind, rule) for a, b, kind, rule in got if kind in ("PERSON", "LOCATION", "COMPANY", "ADDRESS")]
        for a, b, kind in spans:
            ok = all(i in hidden for i in range(a, b) if text[i].isalnum())
            score[lang, part, kind][0] += ok
            score[lang, part, kind][1] += 1
            if not ok and part in ("read", "more", "last"):
                value = "".join("█" if i in hidden else text[i] for i in range(a, b))
                missed[lang].append(f"{kind:8s} {text[max(0, a - 30):a]}[[{value}]]{text[b:b + 20]}".replace("\n", "/"))
    kinds = ("full", "first", "last", "address")
    print("         " + "".join(f"{k:>18s}" for k in kinds) + "      all   needless")
    for lang in LOCALES:
        for part in ("read", "check", "more", "last", "third", "unseen"):
            rows = [score[lang, part, k] for k in kinds]
            print(f"{lang} {part:6s}" + "".join(f"{ok:10d}/{n:<4d}{ok / max(n, 1):4.0%}" for ok, n in rows) + f"   {sum(r[0] for r in rows) / sum(r[1] for r in rows):6.1%}" + ({"read": f"   {len(nobody[lang, 'nobody'])}", "more": f"   {len(nobody[lang, 'nobody more'])}", "last": f"   {len(nobody[lang, 'nobody last'])}", "third": f"   {len(nobody[lang, 'nobody third'])}", "unseen": f"   {len(nobody[lang, 'nobody unseen'])}"}.get(part, "")))
    for lang in args.misses.split(",") if args.misses else ():
        print(f"## {lang}: {len(missed[lang])}")
        for x in random.Random(2).sample(missed[lang], min(args.count, len(missed[lang]))):
            print("  ", x)
    if args.needless:
        for (lang, part), x in nobody.items():
            if part in ("nobody", "nobody more"):
                print(lang, x)


if __name__ == "__main__":
    main()
