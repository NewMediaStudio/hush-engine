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
