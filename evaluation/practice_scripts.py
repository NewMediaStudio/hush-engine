"""Names and addresses in other writing systems, in English documents and in their own language.

    python -m evaluation --split scripts          tune on these
    python -m evaluation --split scripts-check    other names, addresses and sentences: scores only
    python -m evaluation --split scripts-clean    nothing private, also with -check

All names, addresses and sentences were made up for this file.
"""

import random
import re
from typing import List

from .documents import Document

# half -> language -> names ("own writing|Latin letters") and addresses
NAMES = {
    "tune": {
        "zh": "王雅琳|Wang Yalin;李俊豪|Li Junhao;张思远|Zhang Siyuan;陈美玲|Chen Meiling;欧阳志强|Ouyang Zhiqiang;周杰|Zhou Jie;黃淑芬|Huang Shufen;林建国|Lin Jianguo",
        "ja": "佐藤健太|Sato Kenta;鈴木 美咲|Suzuki Misaki;高橋陽子|Takahashi Yoko;田中さくら|Tanaka Sakura;ヤマモト ケイコ|Yamamoto Keiko;渡辺 翔|Watanabe Sho",
        "ko": "김민지|Kim Minji;이준호|Lee Junho;박서연|Park Seoyeon;최영수|Choi Youngsoo;정다은|Jung Daeun;남궁민수|Namgung Minsu",
        "ru": "Иван Петров|Ivan Petrov;Ольга Сергеевна Кузнецова|Olga Kuznetsova;Дмитрий Волков|Dmitry Volkov;Мария Соколова|Maria Sokolova;Тарас Шевчук|Taras Shevchuk;Смирнов Алексей Игоревич|Alexei Smirnov",
        "ar": "محمد العتيبي|Mohammed Al-Otaibi;فاطمة الزهراني|Fatima Al-Zahrani;أحمد بن خالد السالم|Ahmed Al-Salem;نورة القحطاني|Noura Al-Qahtani;يوسف حداد|Youssef Haddad;ليلى منصور|Layla Mansour",
        "th": "สมชาย ใจดี|Somchai Jaidee;นางสาวพิมพ์ชนก ศรีสุข|Pimchanok Srisuk;นายวีระ ทองคำ|Weera Thongkham;อรุณี แสงทอง|Arunee Saengthong",
        "el": "Γιώργος Παπαδόπουλος|Giorgos Papadopoulos;Ελένη Νικολάου|Eleni Nikolaou", "he": "יוסי כהן|Yossi Cohen;מיכל לוי|Michal Levi", "hi": "राजेश कुमार|Rajesh Kumar;प्रिया शर्मा|Priya Sharma",
    },
    "check": {
        "zh": "刘诗涵|Liu Shihan;赵明|Zhao Ming;吴佳怡|Wu Jiayi;徐浩然|Xu Haoran;司马子轩|Sima Zixuan;郭麗華|Guo Lihua;何晓东|He Xiaodong;罗宇航|Luo Yuhang",
        "ja": "伊藤大輔|Ito Daisuke;中村 結衣|Nakamura Yui;小林直樹|Kobayashi Naoki;加藤ひろし|Kato Hiroshi;ヨシダ マリ|Yoshida Mari;松本 蓮|Matsumoto Ren",
        "ko": "강현우|Kang Hyunwoo;조은지|Cho Eunji;윤성민|Yoon Sungmin;임하늘|Lim Haneul;한지훈|Han Jihoon;황보라|Hwang Bora",
        "ru": "Сергей Лебедев|Sergei Lebedev;Анна Викторовна Морозова|Anna Morozova;Павел Зайцев|Pavel Zaitsev;Екатерина Орлова|Ekaterina Orlova;Оксана Бондаренко|Oksana Bondarenko;Новиков Андрей Павлович|Andrei Novikov",
        "ar": "عبد الله الشمري|Abdullah Al-Shammari;سارة الحربي|Sara Al-Harbi;خالد بن سعود المطيري|Khalid Al-Mutairi;مريم الدوسري|Maryam Al-Dosari;عمر نجار|Omar Najjar;هند صالح|Hind Saleh",
        "th": "ประเสริฐ วงศ์สว่าง|Prasert Wongsawang;นางมาลี บุญมา|Malee Boonma;นายณัฐพล รักไทย|Nattapon Rakthai;สุดา พรหมมา|Suda Phromma",
        "el": "Νίκος Αντωνίου|Nikos Antoniou;Μαρία Κωνσταντινίδη|Maria Konstantinidi", "he": "דוד מזרחי|David Mizrahi;שרה פרידמן|Sara Friedman", "hi": "अमित वर्मा|Amit Verma;सुनीता गुप्ता|Sunita Gupta",
    },
}
ADDRESSES = {
    "tune": {
        "zh": "北京市朝阳区建国路88号3单元502室;广东省深圳市南山区科技园路12号;台北市大安區和平東路三段45號7樓;浙江省杭州市西湖区文三路199号",
        "ja": "東京都渋谷区神南1-19-11;〒530-0001 大阪府大阪市北区梅田2丁目5番10号 サンビル302号室;神奈川県横浜市中区山下町31", "ko": "서울특별시 강남구 테헤란로 152, 1204호;부산광역시 해운대구 센텀로 45;경기도 성남시 분당구 정자동 178-1",
        "ru": "г. Москва, ул. Лесная, д. 14, кв. 52;190000, Санкт-Петербург, Невский проспект, дом 28;м. Київ, вул. Садова, буд. 7, кв. 15", "ar": "شارع الملك فهد، حي العليا، الرياض 12214;مبنى 45، شارع التحرير، مدينة القاهرة;ص.ب 2241، طريق الشيخ زايد، دبي",
        "th": "99/12 หมู่ 5 ถนนสุขุมวิท แขวงคลองเตย เขตคลองเตย กรุงเทพมหานคร 10110;45 ซอยลาดพร้าว 71 เขตวังทองหลาง กรุงเทพฯ 10310;12/3 ต.สุเทพ อ.เมือง จ.เชียงใหม่ 50200",
    },
    "check": {
        "zh": "上海市浦东新区世纪大道1568号2201室;四川省成都市锦江区春熙路27号;香港九龍彌敦道238號12樓;江苏省南京市鼓楼区中山北路6号院3栋101",
        "ja": "京都府京都市中京区河原町通三条4-8;〒460-0008 愛知県名古屋市中区栄3丁目15番33号;北海道札幌市中央区南1条西5", "ko": "인천광역시 남동구 구월로 88, 305호;대구광역시 수성구 범어동 21-7;경상남도 창원시 의창구 원이대로 320번길 12",
        "ru": "г. Казань, ул. Баумана, д. 9, кв. 31;620014, Екатеринбург, проспект Ленина, дом 50, офис 12;м. Львів, вул. Франка, буд. 22", "ar": "حي النزهة، شارع الأمير سلطان، جدة 23532;شقة 12، عمارة 8، شارع النيل، الجيزة;طريق المطار، منطقة السالمية، الكويت",
        "th": "188 ถนนพหลโยธิน แขวงจตุจักร เขตจตุจักร กรุงเทพมหานคร 10900;7/21 หมู่ 2 ต.ราไวย์ อ.เมืองภูเก็ต จ.ภูเก็ต 83130;56 ซอยอารีย์ 4 แขวงสามเสนใน เขตพญาไท กรุงเทพฯ 10400",
    },
}
# {n} the name, {l} the same in Latin letters, {a} the address
AROUND = {
    "tune": ['{{"id": 7, "customer_name": "{n}", "status": "open"}}', "2026-03-02 10:14:22 INFO user={n} action=login ok", "Customer: {n}\nPlan: Basic", "Ticket 4411: {n} reports that the app does not start.",
             "Please call {l} ({n}) about the delivery.", "The form was signed by {n} on Monday.", "id,contact,total\n7,{n},44.10", "Thanks,\n{n}", '{{"user": {{"displayName": "{n}", "lang": "en"}}}}', "{l} wrote to us.\n\nLater {n} called again."],
    "check": ['{{"order": {{"recipient": "{n}", "items": 2}}}}', "[warn] session of {n} expired", "Patient name = {n}; ward = 7", "We spoke with {n} about the refund yesterday.", "{n} ({l}) opened the account.", "| 12 | {n} | paid |",
              "From: {n} <info@example.org>", "assignee: {n}\npriority: low", '{{"fullName":"{n}","age":41}}', "Meeting notes: {l} / {n}, and two guests."],
}
AROUND_ADDRESS = {
    "tune": ['{{"shipping_address": "{a}", "qty": 2}}', "Ship to: {a}\nItems: 3", "The customer lives at {a} and wants it by Friday.", "addr={a}"],
    "check": ['{{"location": {{"street": "{a}"}}}}', "Home address: {a}", "Our driver went to {a}, but nobody was there.", "Ticket 88: wrong address\n{a}\nPlease correct it."],
}
OWN = {
    "tune": {"zh": ["客户{n}昨天提交了申请。", "我叫{n}，住在{a}。", "尊敬的{n}先生：您的订单已发货。"], "ja": ["お客様の{n}様からお電話がありました。", "氏名：{n}\n住所：{a}", "担当の{n}さんは明日休みです。"],
             "ko": ["고객 {n} 님이 환불을 요청했습니다.", "이름: {n}\n주소: {a}", "{n} 씨는 내일 출근합니다."], "ru": ["Клиент {n} подал заявку вчера.", "ФИО: {n}\nАдрес: {a}", "Уважаемый {n}, ваш заказ отправлен."],
             "ar": ["اتصل العميل {n} أمس بخصوص الطلب.", "الاسم: {n}\nالعنوان: {a}"], "th": ["ชื่อ: {n}\nที่อยู่: {a}", "ลูกค้าชื่อ {n} ขอคืนเงิน"], "el": ["Ο πελάτης {n} τηλεφώνησε χθες."], "he": ["שם: {n}"], "hi": ["नाम: {n}"]},
    "check": {"zh": ["联系人：{n}，地址：{a}", "患者{n}女士今天出院。", "这份合同由{n}签字。"], "ja": ["{n}様、ご注文ありがとうございます。", "患者名：{n}", "配送先は{a}です。"],
              "ko": ["안녕하세요, 저는 {n}입니다.", "환자명: {n}", "배송지는 {a}입니다."], "ru": ["Договор подписала {n}.", "Получатель: {n}, {a}", "Меня зовут {n}, я живу в городе."],
              "ar": ["اسمي {n} وأريد إلغاء الطلب.", "المريض: {n}", "يسكن السيد {n} في {a}"], "th": ["ผู้ป่วย: {n}", "จัดส่งไปที่ {a} ภายในวันศุกร์"], "el": ["Ονοματεπώνυμο: {n}"], "he": ["הלקוח {n} התקשר אתמול."], "hi": ["ग्राहक: {n}"]},
}
CLEAN = {
    "tune": ["请在三天内完成付款，谢谢。", "公司计划明年扩大业务，方便更多用户。", "天气很好，我们去公园吧。", "高质量的产品需要严格的管理。", "元旦期间商店正常营业。", "本店周末开门，欢迎光临。", "毎日、新しい製品を作っています。", "会議は来週の月曜日に始まります。", "ご利用ありがとうございます。",
             "주문이 완료되었습니다. 감사합니다.", "이메일을 확인하고 비밀번호를 변경하세요.", "한국어 안내문은 다음 페이지에 있습니다.", "Спасибо за покупку! Заказ будет доставлен завтра.", "Инструкция находится на второй странице.", "Компания открыла новый магазин в центре города.",
             "شكرا لتواصلكم معنا، سنرد قريبا.", "يجب دفع الفاتورة قبل نهاية الشهر.", "كانت الخدمة ممتازة والسعر مناسب.", "ขอบคุณที่ใช้บริการของเรา", "กรุณาชำระเงินภายในสามวัน", "คุณสามารถเปลี่ยนรหัสผ่านได้ที่หน้านี้", "Ευχαριστούμε για την αγορά σας.", "תודה על ההזמנה שלך.", "आपके ऑर्डर के लिए धन्यवाद।",
             '{"greeting": "你好", "lang": "zh"}', "The button says 确定 in Chinese.", "The Korean word 사랑 means love.", "Error text: Ошибка сервера (server error)", "The menu lists 宮保雞丁 and 麻婆豆腐.", "The sign said شكرا in large letters.", "Product name: 高级绿茶", "Language: 日本語 / 한국어 / Русский / العربية / ไทย"],
    "check": ["系统将于今晚进行维护，请提前保存文件。", "方法很简单，按照说明操作即可。", "这本书介绍了中国的历史和文化。", "安全问题必须马上解决。", "任何人都可以参加这个活动。", "商品に問題がある場合はご連絡ください。", "電車は十分遅れています。", "新しい機能が追加されました。",
              "서비스 이용 시간은 오전 아홉 시부터입니다.", "지하철을 타고 오시면 편리합니다.", "새로운 기능을 추가했습니다.", "Пожалуйста, проверьте введённые данные.", "Сегодня хорошая погода, и мы идём в парк.", "Россия и Китай подписали соглашение.",
              "يرجى إدخال رقم الطلب في الحقل أدناه.", "الطقس جميل اليوم في المدينة.", "تم تحديث التطبيق بنجاح.", "ร้านเปิดทุกวันเวลาเก้าโมงเช้า", "สินค้าหมดชั่วคราว กรุณารอสักครู่", "อาหารไทยมีรสชาติเผ็ด", "Το κατάστημα ανοίγει στις εννέα.", "החנות פתוחה בכל יום.", "दुकान हर दिन खुली रहती है।",
              '{"label": "提交", "action": "submit"}', "Click 保存 to save your work.", "The app shows 로그인 on the first screen.", "Status: Выполнено (completed)", "She ordered 寿司 and 味噌汁 for lunch.", "Title: مرحبا بكم", "Category: 家用电器", "The word สวัสดี is a greeting.", "Supported: 中文 / 日本語 / Українська"],
}
SCRIPTS = ["scripts", "scripts-check", "scripts-clean", "scripts-clean-check"]


def _fill(form: str, **values):
    text, spans = "", []
    for piece in re.split(r"(\{[nla]\})", form.replace("{{", "\0").replace("}}", "\1")):
        if re.fullmatch(r"\{[nla]\}", piece):
            value = values[piece[1]]
            spans.append((len(text), len(text) + len(value), "ADDRESS" if piece[1] == "a" else "PERSON"))
            piece = value
        text += piece.replace("\0", "{").replace("\1", "}")
    return text, spans


def scripts(split: str) -> List[Document]:
    half, docs = "check" if split.endswith("-check") else "tune", []
    first = "check-" * (half == "check")
    if "clean" in split:
        return [Document(f"{first}{split}-{i}", text, [], f"{split}-{i}", ["scripts"]) for i, text in enumerate(CLEAN[half])]
    rng = random.Random(split)
    for lang, names in NAMES[half].items():
        places = [a for a in ADDRESSES[half].get(lang, "").split(";") if a]
        jobs = [(form, name) for name in names.split(";") for form in AROUND[half]] + [(form, name) for form in OWN[half][lang] for name in names.split(";")]
        jobs += [(form, None) for form in AROUND_ADDRESS[half] for _ in places]
        for i, (form, name) in enumerate(jobs):
            own, latin = (name or "|").split("|")
            place = places[i % len(places)] if places else ""
            text, spans = _fill(form, n=own, l=latin, a=place)
            docs.append(Document(f"{first}{split}-{lang}-{i}", text, spans, f"{split}-{lang}-{form[:12]}", ["scripts", lang]))
    rng.shuffle(docs)
    return docs
