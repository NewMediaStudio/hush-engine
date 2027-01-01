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
    ("Ticket 4411: 김민지 reports that the app does not start.", "김민지"),
    ("2026-03-02 10:14:22 INFO user=Ольга Кузнецова action=login", "Ольга Кузнецова"),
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
