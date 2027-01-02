"""People told by the role beside them, in six languages with their own writing. All examples are invented."""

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


@pytest.mark.parametrize("text, names", [
    # Chinese: a role, a field, a rare last name with a title, a pet form, two friends, a given name again
    ("護理師詹詠晴表示病人已入睡。", ["詹詠晴"]), ("司机冉志强将车停在门口。", ["冉志强"]), ("住戶巫淑芬反映漏水。", ["巫淑芬"]),
    ("值班人員：塗家豪", ["塗家豪"]), ("經辦人員：溫雅婷", ["溫雅婷"]), ("户主：亓建华", ["亓建华"]),
    ("郎老师今天请假。", ["郎"]), ("请联系冉医生。", ["冉"]), ("麻煩轉給粘先生。", ["粘"]),
    ("請阿凱明天帶鑰匙。", ["阿凱"]), ("找小倩問一下。", ["小倩"]), ("跟老周说一声。", ["老周"]),
    # Japanese: a role with の, a rare last name with a title, a name in two parts
    ("担当の榊原が伺います。", ["榊原"]), ("上司の鷲尾に報告した。", ["鷲尾"]), ("看護師の蓮見が対応しました。", ["蓮見"]), ("折原 千鶴様", ["折原 千鶴"]),
    # Korean: a role before the name, a title after it, a greeting
    ("피의자 봉민수는 혐의를 부인했다.", ["봉민수"]), ("간호사 탁지은이 확인했습니다.", ["탁지은"]), ("목격자 편서준은 그날 집에 있었다.", ["편서준"]), ("안녕하세요, 토토리님!", ["토토리"]),
    # Russian: a role in any case, two names after a word for several people
    ("Подсудимый Коваль вину не признал.", ["Коваль"]), ("Показания потерпевшей Гончар приобщены.", ["Гончар"]), ("Курьер Чиж оставил посылку.", ["Чиж"]), ("Понятые Ким и Цой расписались.", ["Ким", "Цой"]),
    # Arabic: a role, a greeting, a field, a given name alone
    ("العريف حنظلة أفاد بذلك.", ["حنظلة"]), ("يا جود أرسلي الملف.", ["جود"]), ("الأم: رفيدة الأب: علوان", ["رفيدة", "علوان"]), ("أرسلت الفاتورة إلى ديمة أمس.", ["ديمة"]),
    # Hindi: a role before, a small word after
    ("ड्राइवर इकबाल को फ़ोन करें।", ["इकबाल"]), ("नर्स फुलवा ने दवा दी।", ["फुलवा"]), ("गवाह तुफैल ने बयान दिया।", ["तुफैल"]),
])
def test_a_person_beside_a_role(detector, text, names):
    out = hidden(detector, text)
    for name in names:
        at = text.index(name)
        assert not any(c.isalnum() for c in out[at:at + len(name)]), out


@pytest.mark.parametrize("text", [
    "客户高度重视此事。", "病人常见的症状包括发热。", "司机经常在这里停车。", "老师和学生都很高兴。", "今天和明天都可以，请说明原因。", "同事们一起去吃饭。", "请小心地滑。", "小雨转多云。",
    "患者の多くは高齢者です。", "担当の方にお渡しください。", "友人の話によると、店は閉まっています。",
    "고객 만족도 조사 결과입니다.", "직원 수가 늘었습니다.", "정상이 아닌 경우 지방 형 간염을 의심합니다.",
    "Сотрудники и Руководство согласны.", "Участники: Россия и Китай.", "Курьер приедет завтра утром.",
    "البطاقة سارية المفعول حتى نهاية العام.", "قدم أسبابا وجيهة للتأجيل.", "شهد العام الماضي ارتفاعا في الأسعار.", "نداء: يرجى إخلاء المبنى.", "العميل الجديد يريد تعديل العنوان.",
    "ग्राहक सेवा केंद्र कल बंद रहेगा।", "छात्र संघ ने बैठक बुलाई।", "शिक्षक दिवस को छुट्टी है।",
])
def test_ordinary_text_about_people_stays_readable(detector, text):
    assert hidden(detector, text) == text
