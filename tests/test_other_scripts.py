"""Names and addresses in other writing systems. All names and addresses are invented."""

import pytest

from hush_engine.detectors.pii_detector import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text):
    shown = list(text)
    for e in detector.analyze_text(text):
        shown[e.start:e.end] = "_" * (e.end - e.start)
    return "".join(shown)


@pytest.mark.parametrize("text, value", [
    ('{"id": 7, "customer_name": "王雅琳", "status": "open"}', "王雅琳"),
    ("Ticket 6093: 김민지 reports that the app does not start.", "김민지"),
    ("2026-03-02 10:14:22 INFO user=Ольга Рябинина action=login", "Ольга Рябинина"),
    ("Please call Ahmed Al-Salem (أحمد السالم) about the delivery.", "أحمد السالم"),
    ("The form was signed by สมชาย ใจดี on Monday.", "สมชาย ใจดี"),
    ("Contact: ヤマモト ケイコ\nPlan: Basic", "ヤマモト ケイコ"),
    ("Name: Ελένη Νικολάου", "Ελένη Νικολάου"),
    ("Ship to: 广东省深圳市南山区科技园路12号\nItems: 3", "广东省深圳市南山区科技园路12号"),
    ("The customer lives at 서울특별시 강남구 테헤란로 152, 1204호 and wants it by Friday.", "테헤란로 152, 1204호"),
    ("Клиент живёт по адресу: г. Москва, ул. Лесная, д. 14, кв. 52.", "ул. Лесная, д. 14, кв. 52"),
    ("نرسل الطلب إلى شارع التحرير، مدينة القاهرة", "شارع التحرير، مدينة القاهرة"),
    ("東京都渋谷区神南1-19-11 へ送ってください。", "東京都渋谷区神南1-19-11"),
])
def test_name_or_address_is_hidden_whole(detector, text, value):
    shown = hidden(detector, text)
    start = text.index(value)
    assert not any(c.isalnum() for c in shown[start:start + len(value)]), shown


def test_later_mentions_are_hidden_too(detector):
    shown = hidden(detector, '{"customer_name": "李俊豪"}\nThe parcel came back. We wrote to 李俊豪 twice.')
    assert "李" not in shown


def test_arabic_family_name_by_itself(detector):
    shown = hidden(detector, "تواصلنا مع نزار الطرابيشي أمس. يرى الطرابيشي أن العقد واضح.")
    assert "الطرابيشي" not in shown and "العقد واضح" in shown


@pytest.mark.parametrize("text", [
    "公司计划明年扩大业务，方便更多用户。",
    "会議は来週の月曜日に始まります。",
    "주문이 완료되었습니다. 감사합니다.",
    "Инструкция находится на второй странице.",
    "يجب دفع الفاتورة قبل نهاية الشهر.",
    "กรุณาชำระเงินภายในสามวัน",
    "आपके ऑर्डर के लिए धन्यवाद।",
    "Product name: 高级绿茶",
    "Click 保存 to save your work. The app shows 로그인 first.",
])
def test_ordinary_text_stays(detector, text):
    assert hidden(detector, text) == text


@pytest.mark.parametrize("text, value", [
    ("[2025-04-02 09:12] 陈晓梅: 早上好，文件收到了吗？", "陈晓梅"),
    ("请让张建华检查一下昨天的报告。", "张建华"),
    ("承辦人：吳淑惠\n日期：今天", "吳淑惠"),
    ("昨日中村 さゆりさんから電話がありました。", "中村 さゆり"),
    ("작성자: 이미정\n부서: 영업", "이미정"),
    ("피고 박성훈은 위 사실을 인정하였다.", "박성훈"),
    ("Ответственный — Варлаам Тихонов, срок до пятницы.", "Варлаам Тихонов"),
    ("Ему передали документы на имя Рябининой Веры Ильиничны.", "Рябининой Веры Ильиничны"),
    ("مع التحية،\nنادر الخطيب", "نادر الخطيب"),
    ("हमने कल संजय शर्मा से बात की थी।", "संजय शर्मा"),
    ("出生日期: 1971年10月9日", "1971年10月9日"),
    ("생년월일: 1969년 11월 06일", "1969년 11월 06일"),
    ("Дата рождения: 3 октября 1974 г.", "3 октября 1974"),
    ("تاريخ الميلاد: ٠٣/١٠/١٩٦٦", "٠٣/١٠/١٩٦٦"),
    ("जन्म तिथि: 27 नवंबर 1968", "27 नवंबर 1968"),
    ("확인 후 haneul.k92@example.com으로 회신해 주세요.", "haneul.k92@example.com"),
])
def test_whole_documents_in_another_language(detector, text, value):
    shown = hidden(detector, text)
    start = text.index(value)
    assert not any(c.isalnum() for c in shown[start:start + len(value)]), shown
    assert any(c.isalpha() for c in shown), "the rest stays readable"


@pytest.mark.parametrize("text", [
    "日期: 今天\n价格: 面议\n日期: 明天\n价格: 面议",
    "时间不够，请马上联系客服中心。高级功能需要安装新程序。",
    "新しい喫茶店は駅の近くにあります。山や川もきれいです。",
    "이 기능은 정보를 저장하지 않으며 설정에서 변경할 수 있습니다.",
    "Россия и Китай подписали соглашение. Вера в успех помогла команде.",
    "المكتبة مفتوحة كل يوم ما عدا الجمعة والخدمة جميلة.",
    "विकास और आशा हमारे लक्ष्य हैं। पुस्तकालय हर दिन खुलता है।",
])
def test_plain_documents_in_another_language_stay(detector, text):
    assert hidden(detector, text) == text


def test_digits_of_other_scripts_keep_their_place():
    from hush_engine.preprocessing.text_normalizer import normalize_with_offsets
    text = "护照号EK7716402，رقم ١٢٣"
    clean, offsets = normalize_with_offsets(text)
    a = clean.index("EK7716402")
    assert text[slice(*offsets.to_original(a, a + 9))] == "EK7716402"
    a = clean.index("123")
    assert text[slice(*offsets.to_original(a, a + 3))] == "١٢٣"


@pytest.mark.parametrize("text, value", [
    ("电话：+86 21 6001 2233 转 314", "+86 21 6001 2233 转 314"),
    ("Тел.: 8 (495) 900-11-22, звоните утром", "8 (495) 900-11-22"),
    ("昵称：海边的风\n年龄：30", "海边的风"),
    ("地址：杭州市西湖区文二路77号银泰大厦9楼B座", "杭州市西湖区文二路77号银泰大厦9楼B座"),
    ("주소는 부산광역시 해운대구 해운대로 88, 우동 아파트 302호입니다", "부산광역시 해운대구 해운대로 88, 우동 아파트 302호"),
    ("密碼: blue77sky!", "blue77sky!"),
    ("Пароль: sun2031moon", "sun2031moon"),
    ("家庭住址: Storgata 12, 0184 Oslo", "Storgata 12, 0184 Oslo"),
    ("Спросите у Кости, когда он вернётся.", "Кости"),
    ("他1979年3月5日出生于杭州", "1979年3月5日"),
    ("[10:31] 상담원: 생년월일이 어떻게 되세요?\n[10:32] 고객: 1981년 2월 9일이요", "1981년 2월 9일"),
])
def test_parts_that_used_to_stay_visible(detector, text, value):
    at = text.index(value)
    assert not any(c.isalnum() for c in hidden(detector, text)[at:at + len(value)])


@pytest.mark.parametrize("text, name", [
    ("مرحبا تالين، كيف حالك اليوم؟", "تالين"),
    ("قال لقمان إنه سيحضر غدا.", "لقمان"),
    ("नमस्ते ओजस, आप कैसे हैं?", "ओजस"),
    ("Мы с Эльзой обсудили договор.", "Эльзой"),
    ("Вчера Гурген сказал, что приедет.", "Гурген"),
    ("어제 소율한테 전화했어요.", "소율"),
    ("美咲さん、お疲れ様です。", "美咲"),
    ("你好梓涵，最近怎么样？", "梓涵"),
])
def test_first_name_where_only_a_person_fits(detector, text, name):
    assert name not in hidden(detector, text)


@pytest.mark.parametrize("text", [
    "مرحبا جميعا، نبدأ الآن.", "नमस्ते दोस्तों, कैसे हैं आप?", "Спасибо, коллеги. Привет, Друзья!", "고객에게 안내문을 보냈습니다.",
    "お客さん、お母さん、皆さん、こちらへどうぞ。", "谢谢大家，再见。",
])
def test_greetings_to_nobody_by_name_stay(detector, text):
    assert hidden(detector, text) == text


@pytest.mark.parametrize("text, values", [
    ("住在新竹市東區光復路二段101巷5弄12號3樓之1，電話是", ["新竹市東區光復路二段101巷5弄12號3樓之1"]),
    ("分機 2207，市話 (04) 2233-9087", ["2207", "2233-9087"]),
    ("IG帳號 moon.walker_22 昨天發文", ["moon.walker_22"]),
    ("那個Monica的直播很好笑，我跟Brandon都笑翻了。", ["Monica", "Brandon"]),
    ("與會者：曾國禎、范雅淇、詹博宇", ["曾國禎", "范雅淇", "詹博宇"]),
    ("3. 羅振宏（男，55歲）", ["羅振宏"]),
    ("淑惠阿姨住在二樓，文雄叔叔住三樓。", ["淑惠", "文雄"]),
    ("민지야, 내일 봐. 친구 하윤, 그리고 동생 서준은", ["민지", "하윤", "서준"]),
    ("회사: 경기도 수원시 영통구 삼성로 129번길 8", ["경기도 수원시 영통구 삼성로 129번길 8"]),
    ("العنوان: 14 نهج الياسمين، صفاقس", ["14 نهج الياسمين", "صفاقس"]),
    ("ابن عمي حازم يعمل هناك.", ["حازم"]),
    ("हमारे पड़ोसी गजेंद्र कल आए थे।", ["गजेंद्र"]),
])
def test_everyday_ways_to_name_people_and_places(detector, text, values):
    shown = hidden(detector, text)
    assert [v for v in values if v in shown] == []


def test_programs_and_products_are_no_names(detector):
    text = "用Excel打開，再用Python處理，Windows版。"
    assert hidden(detector, text) == text
    assert "طابعة ليزر" in hidden(detector, "الاسم: طابعة ليزر X200 ملونة")


@pytest.mark.parametrize("text, values", [
    ("老公叫建志，兒子小宇今年五歲。", ["建志", "小宇"]),
    ("這是佩君，她負責專案。感謝宗翰協助", ["佩君", "宗翰"]),
    ("病患林○玲，女，42歲", ["林○玲"]),
    ("أبو فيصل وصل قبل قليل.", ["فيصل"]),
    ("القاهرة، مصر الجديدة، 18 ش الحجاز", ["القاهرة", "18 ش الحجاز"]),
    ("저를 그냥 콩이라고 불러 주세요. 소율이라고 불러도 돼요.", ["소율"]),
])
def test_more_everyday_ways(detector, text, values):
    shown = hidden(detector, text)
    assert [v for v in values if v in shown] == []


def test_assistant_and_years_are_no_names_or_numbers(detector):
    text = "在设定中启用Siri。"
    assert hidden(detector, text) == text
    assert "1992-2005" in hidden(detector, "저작권 1992-2005 모든 권리 보유")


_ATTENDANCE = ("ATTENDANCE REVIEW\n[2031-02-15 08:41:07 KST] INFO: Terminal 3 online. Nightly sync finished without errors.\n"
               "[2031-02-15 08:45:30 KST] NOTE: {} requested schedule change for next week and the supervisor approved it.\n"
               "[2031-02-15 09:10:45 KST] INFO: {} — partial pay period, adjusted hours loaded and pro-rated calculation applied.\n"
               "[2031-02-15 09:12:02 KST] ALERT: Auto-generated absence notification sent to manager {} by the payroll service.\n"
               "[2031-02-15 09:15:00 KST] INFO: Report saved to archive. End of log.")
_QUEUE = ("FOLLOW_UP_SCHEDULED queue=outpatient status=pending provider={} room=4 retry=0 channel=sms\nREMINDER_SENT queue=outpatient status=done provider={} room=2 retry=1 channel=mail\n"
          "FOLLOW_UP_CLOSED queue=inpatient status=done provider={} room=7 retry=0 channel=phone\nEXPORT finished for all departments, no further action is required by the staff today.")


@pytest.mark.parametrize("form, names", [
    (_ATTENDANCE, ("이수진", "김민수", "박소영")), (_ATTENDANCE, ("최지훈", "정민재", "윤서현")), (_ATTENDANCE, ("王美麗", "林志明", "陳怡君")), (_QUEUE, ("محمد الحربي", "فاطمة الزهراني", "خالد العتيبي")),
])
def test_the_english_reader_leaves_other_scripts_hidden(form, names):
    """It learned English only, and took back Korean, Chinese and Arabic names inside English logs."""
    text = form.format(*names)
    found = PIIDetector().analyze_text(text)
    for name in names:
        a = text.index(name)
        assert {*range(a, a + len(name))} - {text.index(" ", a)} <= {i for e in found for i in range(e.start, e.end)}, name


def test_korean_button_labels_in_an_english_text_stay_readable():
    text = "RELEASE NOTES\nThe first screen now shows 로그인 and 비밀번호 in Korean. The second screen shows 확인 and 취소. We tested both pages on three phones, and nothing else changed in this version."
    found = PIIDetector().analyze_text(text)
    assert not any(e.start < text.index(w) + len(w) and text.index(w) < e.end for e in found for w in ("로그인", "비밀번호", "확인", "취소"))
