"""Names and addresses in other languages, told by where they stand, and hidden at every later mention."""

import pytest

from hush_engine.detectors import PIIDetector


@pytest.fixture(scope="module")
def detector():
    return PIIDetector()


def covered(detector, text, value, which=0, kinds=None):
    at = -1
    for _ in range(which + 1):
        at = text.index(value, at + 1)
    found = [e for e in detector.analyze_text(text) if not kinds or e.entity_type in kinds]
    return all(any(e.start <= i < e.end for e in found) for i in range(at, at + len(value)) if text[i].isalnum())


@pytest.mark.parametrize("text, values", [
    ("| 姓 | 名 | 职位 |\n|---|---|---|\n| 沈 | 国栋 | 经理 |\n| 邵 | 蕙 | 会计 |", ["沈", "国栋", "邵", "蕙"]),
    ("姓名,部门\n邹帅,仓库\n阎晓岚,采购", ["邹帅", "阎晓岚"]),
    ("甲方代表邹帅与乙方代表阎晓岚签订合同。", ["邹帅", "阎晓岚"]),
    ("参会人员：邹帅、阎晓岚、柏文静", ["邹帅", "阎晓岚", "柏文静"]),
    ("今天的手术由邹国栋主刀，麻醉师是阎晓岚。", ["邹国栋", "阎晓岚"]),
    ("遗失声明：本人邵慧不慎遗失护照一本。", ["邵慧"]),
    ("三浦、高橋の両名が現場に向かった。", ["三浦", "高橋"]),
    ("隣の吉田ですが、鍵を預かっていませんか。", ["吉田"]),
    ("Это Агафья из соседнего магазина.", ["Агафья"]),
    ("Ратмир и Феврония поженились летом.", ["Ратмир", "Феврония"]),
    ("تزوج بلقيس وعبد الجليل في الصيف.", ["بلقيس", "عبد الجليل"]),
    ("جاء سمير بنو هلال أمس إلى المكتب.", ["سمير بنو هلال"]),
    ("أرسلوا الفاتورة باسم دريد حرب.", ["دريد حرب"]),
    ("昨夜井上 さゆりから電話があった。", ["井上 さゆり"]),
    ("【当番】月曜 石井 火曜 吉田", ["石井", "吉田"]),
    ("楼下的阎晓岚把快递拿错了。", ["阎晓岚"]),
    ("С днём рождения, Мстислава!", ["Мстислава"]),
    ("سامح، هل تستطيع الحضور غدا؟", ["سامح"]),
    ("تحدثت مع منيف القلموني في المكتب.", ["منيف القلموني"]),
    ("听说邵婷搬家了。", ["邵婷"]),
    ("وافق المدير على إجازة دريد حرب.", ["دريد حرب"]),
    ("| 姓 | 名 | 役職 |\n|---|---|---|\n| 阿部 | 楓 | 課長 |", ["阿部", "楓"]),
    ("娘の美咲は来年小学生になります。", ["美咲"]),
    ("あだ名はゆうっちです。", ["ゆう"]),
    ("Передайте Захару, что машина готова.", ["Захару"]),
    ("Моя племянница Устинья переехала в другой город.", ["Устинья"]),
    ("ФИО;Отдел\nРатмир Зимин;склад\nФёкла Лугова;касса", ["Ратмир Зимин", "Фёкла Лугова"]),
    ("قال مهند إنه سيتأخر.", ["مهند"]),
    ("عائلة المرزوقي انتقلت إلى بيت جديد.", ["المرزوقي"]),
    ("الاسم,القسم\nنواف المرزوقي,المخزن\nلجين المنصوري,الحسابات", ["نواف المرزوقي", "لجين المنصوري"]),
    ("Apelido: Nascimento\nFunção: gestor", ["Nascimento"]),
    ("Responsável;Tarefa\nIolanda;rever as faturas\nGaspar;arrumar o arquivo", ["Iolanda", "Gaspar"]),
    ("[09:12] Floor van de Velden: goedemorgen allemaal\n[09:13] Floor: ik kom niet", ["Floor van de Velden", "Floor: ik"[:5]]),
])
def test_people(detector, text, values):
    for value in values:
        assert covered(detector, text, value), value


@pytest.mark.parametrize("text, value, mentions", [
    ("Договор подписала Зинаида Лугова. Позже Зинаиду видели в офисе, и подпись Луговой проверена.", "Лугов", 2),
    ("患者名：山口 陽菜\n陽菜さんは元気です。山口さんは今日退院します。", "山口", 2),
    ("联系人：阎晓岚\n阎晓岚说她明天到。请把文件交给阎晓岚。", "阎晓岚", 3),
    ("السيد نواف المرزوقي حضر أمس. ثم اتصلنا بنواف مرة أخرى.", "نواف", 2),
])
def test_every_later_mention(detector, text, value, mentions):
    assert all(covered(detector, text, value, n) for n in range(mentions))


def test_russian_cases(detector):
    text = "Сотрудник: Захар Зимин\nНет ответа от Захара Зимина. Мы писали Захару и говорили с Захаром Зиминым."
    for form in ("Захар Зимин", "Захара Зимина", "Захару", "Захаром Зиминым"):
        assert covered(detector, text, form), form


@pytest.mark.parametrize("text, value", [
    ("Nosso escritório fica na Rua Bento Leal, 48, apto 12, Vila Aurora, Campo Largo - PR, 83601-250.", "Rua Bento Leal, 48, apto 12, Vila Aurora, Campo Largo - PR, 83601-250"),
    ("Ik woon op Molenwerf 21 bis, 9311 KX Roderwolde, naast de bakker.", "Molenwerf 21 bis, 9311 KX Roderwolde"),
    ("Kantooradres: Lindelaan 7-2\n8051 RT Hattem", "Lindelaan 7-2\n8051 RT Hattem"),
    ("Наш офис: 410012, Старая Русса, Полевая улица, дом 8, офис 14.", "410012, Старая Русса, Полевая улица, дом 8, офис 14"),
])
def test_whole_addresses(detector, text, value):
    assert covered(detector, text, value)


@pytest.mark.parametrize("text, word", [
    ("参会人员：全体员工\n负责人：待定", "待定"),
    ("黄金价格上涨，方法简单，安全可靠。", "黄金"),
    ("项目,状态\n整理档案,完成\n核对账目,待定", "核对账目"),
    ("医師の診断書を提出してください。", "診断書"),
    ("先生は来週お休みです。", "先生"),
    ("جاء في قرار المحكمة أن المدعي خسر الدعوى ضد الشركة.", "المدعي"),
    ("他的研究方向是东方哲学。", "方哲"),
    ("この時代、何が必要ですか？", "時代"),
    ("Встретимся в кафе Жан-Жак у метро.", "Жан"),
    ("Cliente: Perfeito, obrigado pela ajuda.", "Perfeito"),
    ("مرحبا، كيف يمكنني المساعدة؟", "مرحبا"),
    ("اترك المفاتيح عند الاستقبال.", "الاستقبال"),
    ("安全的地方，明亮的房间。", "安全"),
    ("祝大家新年快乐！", "大家"),
    ("山口は海に近い町です。", "山口"),
    ("Вера в успех важна. Надежда есть всегда.", "Вера"),
    ("Проверка подтвердила ошибку. Агент объяснил порядок.", "Проверка"),
    ("Задача,Статус\nпроверить счета,готово", "проверить счета"),
    ("Гражданин Российской Федерации имеет право на отпуск.", "Федерации"),
    ("العمل الجيد سعيد بنتائجه. هذا حل جميل وكريم.", "سعيد"),
    ("يا جماعة، الاجتماع غدا. صباح الخير للجميع.", "جماعة"),
    ("الحضور: جميع الموظفين", "الموظفين"),
    ("حسب السجل المدني تمت مراجعة الملف.", "السجل"),
    ("Tarefa;Estado\nrever as faturas;feito", "rever as faturas"),
    ("Nome;Preço\nCadeira Lisboa;20\nMesa Porto;35", "Cadeira"),
    ("Ontem ligou o técnico. Depois disse que volta.", "Depois"),
    ("Taak;Status\nfacturen nakijken;klaar", "facturen"),
    ("Mijn collega heeft Morgen vrij. Gisteren belde de klant.", "Gisteren"),
])
def test_nobody(detector, text, word):
    at = text.index(word)
    assert not [e for e in detector.analyze_text(text) if e.pattern_name == "name_abroad" and e.start < at + len(word) and at < e.end]
