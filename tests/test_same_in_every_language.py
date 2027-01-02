"""The same facts are hidden in every language: a file is not treated differently because it is in Japanese."""
import pytest

from hush_engine.detectors.pii_detector import PIIDetector

# A sentence, then: date, month with year, day with month, time with words, amount
LANGUAGES = {
    "English": ("We met on {}.", "5 March 2031", "March 2031", "5 March", "3:30 pm", "$4,250.00"),
    "Spanish": ("Nos vimos el {}.", "5 de marzo de 2031", "marzo de 2031", "5 de marzo", "3:30 p. m.", "4.250,00 €"),
    "Portuguese": ("Nós nos vimos em {}.", "5 de março de 2031", "março de 2031", "5 de março", "15h30", "R$ 4.250,00"),
    "French": ("Nous nous sommes vus le {}.", "5 mars 2031", "mars 2031", "5 mars", "15h30", "4 250,00 €"),
    "Italian": ("Ci siamo visti il {}.", "5 marzo 2031", "marzo 2031", "5 marzo", "15:30", "4.250,00 €"),
    "German": ("Wir trafen uns am {}.", "5. März 2031", "März 2031", "5. März", "15:30 Uhr", "4.250,00 €"),
    "Dutch": ("We zagen elkaar op {}.", "5 maart 2031", "maart 2031", "5 maart", "15.30 uur", "€ 4.250,00"),
    "Russian": ("Мы встретились {}.", "5 марта 2031 года", "марте 2031 года", "5 марта", "3:30 дня", "4 250,00 ₽"),
    "Arabic": ("التقينا في {} هناك.", "5 مارس 2031", "مارس 2031", "5 مارس", "3:30 مساء", "4,250.00 ريال"),
    "Hindi": ("हम {} को मिले थे।", "5 मार्च 2031", "मार्च 2031", "5 मार्च", "शाम 3:30 बजे", "₹4,250.00"),
    "Chinese": ("我们见面的时间是{}。", "2031年3月5日", "2031年3月", "3月5日", "下午3点30分", "¥4,250.00"),
    "Traditional Chinese": ("我們見面的時間是{}。", "民國120年3月5日", "2031年3月", "3月5日", "下午3點30分", "NT$4,250"),
    "Japanese": ("会ったのは{}です。", "2031年3月5日", "令和13年3月", "3月5日", "午後3時30分", "4,250円"),
    "Korean": ("만난 때는 {}입니다.", "2031년 3월 5일", "2031년 3월", "3월 5일", "오후 3시 30분", "₩4,250,000"),
}
EVERYWHERE = ("15:30", "2031-03-05", "05/03/2031", "2031-03-05 15:30:07", "2031-03-05T15:30:07Z", "+14165550182", "nadia.b@fernhill.ca")


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def hidden(detector, text):
    shown = list(text)
    for e in detector.analyze_text(text):
        shown[e.start:e.end] = "_" * (e.end - e.start)
    return "".join(shown)


@pytest.mark.parametrize("language, fact", [(name, fact) for name, (_, *own) in LANGUAGES.items() for fact in (*own, *EVERYWHERE)])
def test_fact_is_hidden_whole(detector, language, fact):
    text = LANGUAGES[language][0].format(fact)
    at = text.index(fact)
    assert not any(c.isalnum() for c in hidden(detector, text)[at:at + len(fact)])


@pytest.mark.parametrize("text", [
    "The shop is open 10:30-18:00 and has been since 2031.", "营业时间是10:30-18:00，从2031年开始。", "営業時間は10:30〜18:00です。",
    "영업 시간은 10:30-18:00입니다.", "Мы открыты 10:30-18:00 уже три месяца.", "दुकान 10:30-18:00 खुली रहती है।",
])
def test_opening_hours_and_years_stay_as_in_english(detector, text):
    assert hidden(detector, text) == text


# English hides "Dr. Karen Whitfield" whole. A title or a rank before a hidden name goes with it elsewhere too
TITLES = {
    "English": ("The report was signed by {} yesterday.", ["Dr. Karen Whitfield", "Mrs. Whitfield", "Sergeant Karen Whitfield"]),
    "Spanish": ("El informe de la reunión fue firmado ayer por {} en la oficina.", ["Dr. Ramón Ortiz", "señora Lucía Peña", "capitán Ramón Ortiz"]),
    "Portuguese": ("O relatório da reunião foi assinado ontem por {} no escritório.", ["Dr. João Pereira", "Sra. Ana Pereira", "capitão João Pereira"]),
    "French": ("Le rapport de la réunion a été signé hier par {} dans le bureau.", ["Mme Claire Moreau", "docteur Luc Moreau", "capitaine Luc Moreau"]),
    "Italian": ("Il verbale della riunione è stato firmato ieri da {} in ufficio.", ["Dott. Marco Rinaldi", "signora Anna Rinaldi", "capitano Marco Rinaldi"]),
    "German": ("Der Bericht über die Sitzung wurde gestern von {} im Büro unterschrieben.", ["Dr. Klaus Brandt", "Frau Anja Brandt", "Kommissar Klaus Brandt"]),
    "Dutch": ("Het verslag van de vergadering is gisteren door {} op kantoor getekend.", ["Dr. Pieter Bakker", "mevrouw Anna Bakker", "inspecteur Pieter Bakker"]),
    "Russian": ("Вчера отчёт подписал {} в офисе.", ["доктор Иван Петров", "г-н Иван Петров", "капитан Иван Петров", "старший сержант Иван Петров"]),
    "Arabic": ("وقع التقرير أمس {} في المكتب.", ["د. سعاد البدوي", "المحقق طارق الحسيني", "النقيب طارق الحسيني", "الضابط سعاد البدوي"]),
    "Hindi": ("कल रिपोर्ट पर {} ने हस्ताक्षर किए।", ["डॉ. राजेश कुमार", "श्रीमती सुनीता शर्मा", "इंस्पेक्टर राजेश कुमार"]),
    "Korean": ("보고서는 어제 {} 확인했습니다.", ["Dr. 박지현", "Prof. 김민수", "Det. 이수진"]),
}


@pytest.mark.parametrize("language, name", [(language, name) for language, (_, names) in TITLES.items() for name in names])
def test_title_goes_with_the_name(detector, language, name):
    text = TITLES[language][0].format(name)
    at = text.index(name)
    assert not any(c.isalnum() for c in hidden(detector, text)[at:at + len(name)]), hidden(detector, text)


@pytest.mark.parametrize("text, words", [
    ("طلب الضابط من السائق التوقف.", ["الضابط", "السائق"]), ("اتصل العميل نواف الشمري أمس.", ["العميل"]), ("حضر المحقق أمس إلى المكتب.", ["المحقق"]),
    ("Капитан корабля подписал отчёт.", ["Капитан"]), ("Клиент Иван Петров подписал договор.", ["Клиент"]), ("Доктор принимает по вторникам.", ["Доктор"]),
    ("डॉक्टर आज छुट्टी पर हैं।", ["डॉक्टर"]), ("ग्राहक राजेश कुमार ने फ़ोन किया।", ["ग्राहक"]), ("इंस्पेक्टर ने गाड़ी रोकी।", ["इंस्पेक्टर"]),
    ("El capitán del equipo habló con la prensa después del partido.", ["capitán"]), ("Le capitaine est parti hier avec les joueurs et il revient demain.", ["capitaine"]), ("Der Richter hat die Sitzung auf den nächsten Tag verschoben.", ["Richter"]),
])
def test_title_without_a_name_and_a_part_that_a_person_plays_stay(detector, text, words):
    out = hidden(detector, text)
    assert all(word in out for word in words), out
