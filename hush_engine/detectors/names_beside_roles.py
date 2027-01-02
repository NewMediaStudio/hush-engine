"""People in Chinese, Japanese, Korean, Russian, Arabic and Hindi, told by the role beside them.

"護理師詹詠晴", "피의자 봉만수는", "Подсудимый Коваль", "customer هبة", "ड्राइवर इकबाल को": a role is followed by a
person, when what follows can be a name. Rarer last names, and given names that are words as well, count only in
such a place, so ordinary sentences stay readable. Later mentions of the same person are found by `names_abroad`.

Roles, last names, given names and the words that are no names were written by hand.
"""

import re
from typing import Iterable, Iterator, List, Set, Tuple

from .names_abroad import _JA_SHAPE, _JA_THINGS, _ZH_COMMON, _ZH_OFTEN
from .other_scripts import _JA_LAST, _KO_WORDS, _ZH_DOUBLE, _ZH_LAST, _ZH_WORDS
from .own_language import _KO_FIRST, _KO_NOT, _KO_SECOND, _KO_TOP, _UNIT, _ZH_NOT, _ZH_SURE, _ZH_WEAK, not_a_person
from .structured import Match

Span = Tuple[int, int]

_H, _K, _G, _C = "\u3400-\u9fff\uf900-\ufaff々ヶ", "\u3041-\u309f\u30a1-\u30fa\u30fc", "\uac00-\ud7a3", "\u0400-\u052f"
_A, _D = "\u0620-\u065f\u0670-\u06d3\u06fa-\u06ff", "\u0900-\u0963\u0970-\u097f"
_ENGLISH = (r"(?i:\b(?:customer|client|agent|patient|nurse|driver|student|teacher|employee|manager|officer|witness|tenant|caller|guest|passenger|colleague|user|member|resident|applicant|doctor|dr\.|mr\.|ms\.|mrs\.|with|by|dear|hi|hello|from|name is|named))")


# --- Chinese ------------------------------------------------------------------------------------------

_ZH_RARE = ("陳林黃張李王吳劉蔡楊許鄭謝洪郭邱曾廖賴徐周葉蘇莊呂江何蕭羅高潘簡朱鍾游彭詹胡施沈余盧梁趙顏柯翁魏孫戴范方宋鄧杜傅侯曹薛丁卓阮馬董溫唐藍石蔣古紀姚連馮歐程湯田康姜白汪鄒尤巫鐘黎涂龔嚴韓袁金童陸夏柳凃邵"
            "塗卓连連粘屠冉闫苟亓尤巫藍蓝簡简鄞游丘邸隋郎丛叢匡柴宫宮褚兰蘭蒲敖娄婁駱湯辜紀纪古阙闕伊佟冼冷凃卞原商国花麦麥麻晏栾欒桑池沙沃濮燕牛狄甯盖穆練练羿翟臧荀蓝藺蔺虞蒙谌諶谯豆边邊邬鄔郗酈郦鄂鄢釋钮鈕閔闵闻聞阚闞雍靳顓鲜鳳党仇仝井亢仲佘佴修储儲佀兀初别卯厉厲双雙咸國图圖")
_ZH_FAMILY = "".join(dict.fromkeys(_ZH_LAST + _ZH_RARE))
_ZH_TWICE = f"{_ZH_DOUBLE}|鲜于|鮮于|呼延|申屠|闻人|聞人|太史|澹台|淳于|钟离|鍾離|万俟|濮阳"
_ZH_ROLE = ("客户|客戶|顾客|顧客|住户|住戶|业主|業主|乘客|旅客|病人|病患|患者|伤者|傷者|死者|護理師|护理师|护士|護士|护士长|護理長|醫師|医师|医生|醫生|大夫|警员|警員|刑警|辅警|輔警|民警|警官|警长|警長|探员|探員|证人|證人|嫌犯|嫌疑人|被害人|受害人|受害者|被告|原告|当事人|當事人|"
            "报案人|報案人|报修人|投诉人|投訴人|申请人|申請人|联系人|聯絡人|收件人|寄件人|负责人|負責人|经办人|承辦人|师傅|師傅|司机|司機|快递员|快遞員|外送員|店长|店長|老板|老闆|组长|組長|队长|隊長|导师|導師|教练|教練|老师|老師|同学|同學|同事|学生|學生|学员|學員|家属|家屬|其妻|其夫|妻子|丈夫|"
            "儿子|兒子|女儿|女兒|父亲|父親|母亲|母親|地勤|客服|专员|專員|物业|物業|律师|律師|法官|检察官|檢察官|房东|房東|房客|租客|会员|會員|员工|員工|店员|店員|保安|保全|志工|技师|技師|工程师|工程師|主管|主任|经理|經理|总监|總監|助理|秘书|秘書|夥伴|室友|网友|網友|邻居|鄰居|朋友|主治")
# What follows a name in a sentence and is no part of it
_ZH_ENDS = "的了是在不有没沒我你他她它们們这這那和与與说說表示已将將因向对對於于到来來把被也都未曾称稱回报報请請要想问問打电電去给給从從跟及等需会會应應该該提出申投诉訴住送收取看就先再又仍很上下今昨明后後前反主签簽发發交代负負其进進找开開买買告通指认認確确协協处處工办辦身涉持离離用接预預約约"
_ZH_ROLE_NAME = re.compile(rf"(?:{_ZH_ROLE})(?=(?P<n>(?:{_ZH_TWICE}|[{_ZH_FAMILY}])[{_H}]{{1,2}}))")
_ZH_FIELD = re.compile(rf"[{_H}]{{0,5}}(?:[人员員师師长長户戶主生]|抬[头頭]|姓名)[ ]?[:：][ \u3000]*(?P<n>(?:{_ZH_TWICE}|[{_ZH_FAMILY}])[{_H}]{{1,2}})(?![{_H}])")
_ZH_APART = re.compile(rf"(?<![{_H}{_K}])(?:{_ZH_TWICE}|[{_ZH_FAMILY}])[{_H}]{{2}}(?![{_H}{_K}])")
# 阿凱, 小雨, 老周: a friendly form between words that stand beside a person
_ZH_BESIDE = "請|请|找|叫|跟|和|與|与|给|給|讓|让|接|問|问|幫|帮|謝謝|谢谢|、|，|,|。|：|:|\\s|^"
_ZH_THEN = "[說说问問會会在和與与跟也的幫帮來来去开開请請今明昨已，,。：:、！!？?]|\\s|$|叔叔|阿姨|妈妈|媽媽|爸爸|生日"
_ZH_PET = re.compile(rf"(?:(?<={')|(?<='.join(_ZH_BESIDE.split('|')[:-1])})|^)(?P<n>阿[{_H}]|老[{_ZH_LAST}]|小[{_H}])(?={_ZH_THEN})")
_ZH_NO_PET = set("阿姨 阿嬤 阿嬷 阿婆 阿公 阿爸 阿妈 阿媽 阿伯 阿嬸 阿叔 阿哥 阿姐 阿弟 阿妹 阿里 阿富 阿拉 阿根 阿联 阿聯 老师 老師 老公 老婆 老板 老闆 老家 老年 老人 老毛 老江 老方 老高 老路 老马 老古 老史 老金 老龙 小心 小学 小學 小时 小時 小组 小組 小区 小區 小孩 小姐 小说 小說 小型 小吃 小费 小費 小米 小麦 小麥 小票 小计 小計 小于 "
                 "小於 小程 小店 小事 小数 小數 小字 小写 小寫 小便 小腿 小雪 小雨 小夜 小满 小滿 小寒 小暑 小红 小紅 小包 小盒 小件 小幅 小量 小额 小額 小狗 小猫 小貓 小鸟 小鳥 小朋 小弟 小妹 小巷 小路 小镇 小鎮 小车 小車 小窗 小号 小號 小白 小黄 小册 小冊 小时 小节 小節 小众 小結 小结 小心 小偷 小提 小编 小編 小帮 小幫 小儿 小兒 小两 小三 小二 小六 小五 小四 小一".split())
_ZH_PAIR = re.compile(rf"(?:(?<=[跟和與与請请找讓让叫幫帮給给接、])|(?<=謝謝)|(?<=谢谢)|(?<![{_H}]))(?P<n>[{_H}]{{2}})(?=[和與与、的說说，,。！!？?：:]|今天|明天|昨天|生日|[妈爸]|媽媽|同[学學]|準備|准备|$|\s)")


def _zh_word(name: str) -> bool:
    words = _ZH_WORDS | _ZH_NOT | _ZH_COMMON
    return bool({name, name[:2], name[1:], name[-2:]} & words) or not_a_person(name) or bool(_UNIT.search(name))


def _chinese(text: str) -> Iterator[Span]:
    for m in _ZH_ROLE_NAME.finditer(text):
        name = m["n"]
        last = 2 if re.match(_ZH_TWICE, name) else 1
        given = name[last:]
        cut = next((i for i, c in enumerate(given) if c in _ZH_ENDS), len(given))
        name = name[:last + cut]
        # One character, or a last name that is also a word, must look like a name by itself
        sure = all(c in _ZH_OFTEN for c in name[last:])
        if cut and not _zh_word(name) and (sure or len(name) == 3 and name[0] not in _ZH_WEAK):
            yield m.start("n"), m.start("n") + len(name)
    for m in _ZH_FIELD.finditer(text):
        if not _zh_word(m["n"]):
            yield m.span("n")
    for m in re.finditer(rf"(?:(?<![{_H}])|(?<=[系请請给給找问問跟和與与]))(?P<n>[{_ZH_FAMILY}])(?=老师|老師|先生|女士|小姐|太太|医生|醫生|医师|醫師|律师|律師|警官|经理|經理|主任|教授|师傅|師傅)", text):
        yield m.span("n")
    for m in _ZH_APART.finditer(text):
        name = m.group()
        if name[0] not in _ZH_WEAK and all(c in _ZH_OFTEN for c in name[1:]) and not _zh_word(name):
            yield m.span()
    for m in _ZH_PET.finditer(text):
        if m["n"] not in _ZH_NO_PET:
            yield m.span("n")
    for m in _ZH_PAIR.finditer(text):
        if all(c in _ZH_OFTEN for c in m["n"]) and _ZH_SURE & set(m["n"]) and m["n"][0] not in _ZH_WEAK and not _zh_word(m["n"]):
            yield m.span("n")


def _given_again(text: str, names: Set[Span]) -> Iterator[Span]:
    """"詠晴" after "詹詠晴", in the middle of a sentence too."""
    for name in {text[a:b] for a, b in names if re.fullmatch(f"[{_H}]{{3}}", text[a:b])}:
        given = name[1:]
        if name[0] in _ZH_FAMILY and not _zh_word(given) and given[0] not in _ZH_WEAK and all(c in _ZH_OFTEN for c in given):
            for m in re.finditer(given, text):
                yield m.span()


# --- Japanese -----------------------------------------------------------------------------------------

_JA_RARE = ("柏木|榊原|榊|折原|真鍋|瀬戸|久我|蓮見|堂島|芹沢|勝又|八木沢|鷲尾|轟|安斎|比嘉|金城|宮城|大城|知念|島袋|仲村|玉城|桐生|神谷|神田|若林|若松|綾瀬|綾部|飯島|飯塚|五十嵐|石黒|石塚|泉|今村|岩本|岩瀬|植田|宇野|内山|梅田|梅原|江口|江藤|大石|大川|大沢|大山|大和田|岡|岡崎|岡村|奥田|奥村|小倉|小田|小沢|小澤|小野|小原|織田|"
            "笠原|梶原|片桐|勝田|加納|神山|川端|川原|河合|河村|河原|岸本|北川|北野|北村|木原|木本|桐山|草野|工藤|国分|久米|倉田|栗原|黒川|黒沢|小池|小西|小森|佐久間|桜庭|笹川|塩田|塩谷|志村|篠崎|篠田|篠原|柴崎|島崎|嶋田|下田|庄司|城田|杉田|杉原|杉浦|鈴村|須田|瀬川|関根|相田|高井|高瀬|高梨|高畑|高村|滝沢|滝川|竹下|竹中|竹田|"
            "立花|田辺|田村|谷川|谷本|千田|塚田|塚本|津田|土屋|土田|堤|坪井|寺田|寺島|土井|徳永|戸田|富田|冨田|外山|内藤|永田|長井|長田|長尾|中沢|中津|永野|長野|中本|中谷|西野|西尾|西山|西岡|二宮|野崎|野田|野中|萩原|橋口|長谷部|畑中|花田|羽田|浜口|林田|原口|日高|平井|平岡|平川|平田|平山|広田|深沢|福永|福山|福本|藤岡|藤川|藤木|藤村|藤野|"
            "古田|古谷|古賀|細川|堀内|堀田|堀川|前川|前原|牧野|増井|町田|松山|松沢|松崎|松村|松永|松浦|丸田|三上|三木|三島|水谷|溝口|三谷|南|峰岸|宮川|宮田|宮下|宮原|武藤|村井|村松|室井|森川|森下|森岡|守屋|諸星|八木|安井|安田|保田|柳|柳田|矢島|山岸|山川|山際|山村|山根|湯浅|横井|横田|吉岡|吉野|吉原|米田|若井|脇田|渡瀬")
_JA_ROLE = ("看護師|医師|担任|上司|部下|担当|社員|記者|店長|監督|選手|秘書|講師|教授|通訳|容疑者|被害者|被告人?|原告|証人|弁護士|患者|巡査|巡査部長|巡査長|警部補?|刑事|目撃者|隣人|保護者|介護士|薬剤師|運転手|同僚|友人|部長|課長|係長|組の|教諭|生徒|児童|新人|後輩|先輩|責任者|代表|娘|息子|妻|夫|母|父|兄|弟|姉|妹|祖母|祖父|叔父|叔母|孫")
_JA_END = r"(?=さん|さま|様|氏|先生|くん|君|ちゃん|殿|は|が|を|に|と|も|の|へ|から|によ|です|、|。|[\s\"」）),]|$)"
_JA_PART = re.compile(r"(?:部|課|係|室|店|県|市|区|町|村|駅|社|館|院|校|番|号|円|時|分|日|月|年|階|様|氏|者|員|長|会|書|的|性|化|用|中|後|前)$")


def _japanese(text: str) -> Iterator[Span]:
    family = set(_JA_RARE.split("|")) | set(_JA_LAST.split("|"))
    for m in re.finditer(rf"(?:{_JA_ROLE})の(?P<n>[{_H}]{{1,3}}){_JA_END}", text):
        if m["n"] in family:
            yield m.span("n")
    for m in re.finditer(rf"(?:娘|息子|妻|夫|兄|弟|姉|妹)(?P<n>[{_H}]{{2}}){_JA_END}", text):
        if re.fullmatch(_JA_SHAPE, m["n"]) and m["n"] not in _JA_THINGS and not _JA_PART.search(m["n"]):
            yield m.span("n")
    # "折原 千鶴様": Japanese has no spaces but between the two parts of a name
    for m in re.finditer(rf"(?<![{_H}])(?P<a>[{_H}]{{1,3}})[ \u3000](?P<b>[{_H}]{{1,3}}?|[\u3041-\u309f]{{2,4}}|[\u30a1-\u30fc]{{2,5}}|[{_H}][\u3041-\u309f]{{1,2}}){_JA_END}", text):
        titled = re.match(r"さん|さま|様|氏|くん|君|ちゃん|殿", text[m.end():m.end() + 3])
        if (m["a"] in family or titled and not _JA_PART.search(m["a"])) and not _JA_PART.search(m["b"]) and not not_a_person(m["a"]) and not not_a_person(m["b"]):
            yield m.span()
    for m in re.finditer(rf"(?<![{_H}])(?P<n>[{_H}]{{2,3}})(?:さん|様|くん|ちゃん|氏)(?![{_H}])", text):
        if m["n"] in family:
            yield m.span("n")
    for m in re.finditer(rf"(?m)(?:^|(?<=\] )|(?<=\]))(?P<n>[{_H}]{{1,3}})[ ]?[:：]", text):
        if m["n"] in family:
            yield m.span("n")


# --- Korean -------------------------------------------------------------------------------------------

_KO_FAMILY = _KO_TOP + "탁편봉국예경사부빈동온견감어은복목형피두팽승간상시갈계대화창옹좌방류라"
_KO_ROLE = ("담임|피의자|피해자|목격자|참고인|증인|용의자|환자|고객|간호사|의사|집도의|주치의|경위|경장|경사|순경|형사|기사|상담원|상담사|직원|담당자|담당|팀장|과장|대리|부장|사원|매니저|강사|교사|학생|보호자|신청인|세입자|집주인|변호사|판사|검사|동료|친구|이웃|"
            "남편|아내|아들|딸|어머니|아버지|엄마|아빠|동생|누나|언니|오빠|형|손님|회원|승객|작업자|점검자|마취과|내과|외과|소아과")
_KO_TITLE = "과장|대리|사원|부장|차장|팀장|대표|이사|실장|주임|선임|책임|상무|전무|교수|선생님|선생|간호사|의사|원장|기사|경위|경장|경사|순경|형사|변호사|매니저|강사|상담원|씨|님|군|양|오빠|언니|형|누나|어머님|아버님|어머니|아버지|엄마|아빠|학생|고객님"
_KO_ENDS = r"(?:은|는|이|가|을|를|의|에게|께서|께|과|와|도|입니다|이며|이고|이라고|라고|한테|이라는|였다|이었다|로|으로)?"
_KO_NO_GIVEN = set("하나 우리 자기 누구 나라 여기 거기 소리 보름 이슬 이지 인정 고운 수정 지금 미리 모두 나나 기도 도시 주인 유지 나무 바다 하늘 사랑 가을 여름 겨울 이미 수요 사이 친구 동생 아이 엄마 아빠 언니 오빠 누나 어디 이거 그거 저기 아기 영어 국어 수학 과학 음악 미술 체육 공부 숙제 학교 회사 가지 상자 사진 지도 소식 "
                   "미소 가요 고지 영화 인사 다리 조리 보리 미도 상아 수선 지아 다래 나래 송이 단비 기자 하루 시로 유기 소유 이동 이용 정상 성적 지원 주소 영상 정보 경제 세계 문자 도로 신호 기계 기간 만기 미래 방송 사과 전기 지하 수도 고기 고수 대기 대로 무기 선수 소년 소녀 예의 예지 용기 은혜 의지 이성 인연 자리 자유 재미 재주 조화 진리 진주 철수 청소 평화 한창 해석 현상 호수 효도 희소".split())


def _ko_given(name: str) -> bool:
    return name not in _KO_NO_GIVEN and name not in _KO_NOT and name[0] in _KO_FIRST and name[1] in _KO_SECOND


def _korean(text: str) -> Iterator[Span]:
    for m in re.finditer(rf"(?<![{_G}])(?P<n>[{_G}]{{3}})(?:(?=[ ]?(?:{_KO_TITLE}){_KO_ENDS}(?![{_G}]))|(?P<r>{_KO_ENDS}(?![{_G}])))", text):
        name = m["n"]
        if name[0] not in _KO_FAMILY or not _ko_given(name[1:]) or name in _KO_WORDS or name in _KO_NOT or name[:2] in _KO_NOT or _UNIT.search(name) or not_a_person(name):
            continue
        before = re.search(rf"(?:^|[^{_G}])(?:{_KO_ROLE})[ :]{{1,2}}$", text[max(0, m.start() - 8):m.start()])
        if m["r"] is None or before:
            yield m.span("n")
    # "가온아,", "슬기랑 같이", "서준이가", "다온이 어머님": a given name alone, with what Korean hangs on it
    for m in re.finditer(rf"(?<![{_G}])(?P<n>[{_G}]{{2}})(?:[아야](?=[,!~?])|이?랑(?=[ ])|이(?:가|는|를|의|한테|도|랑)(?![{_G}])|이?[ ](?=(?:어머님|아버님|엄마|아빠|오빠|언니|누나|형|편에|선배|후배)(?![{_G}]{{2}})))", text):
        if _ko_given(m["n"]):
            yield m.span("n")
    # "안녕하세요, 토토님": whom a message greets by a name of their own choice
    for m in re.finditer(rf"(?:안녕하세요|반갑습니다|감사합니다)[,.!]?[ ](?P<n>[{_G}A-Za-z0-9_]{{2,10}})[ ]?님(?![{_G}])", text):
        if not re.search(r"고객|선생|손님|회원|사장|부장|과장|팀장|대표|이용자|여러분|담당자|어머|아버|교수|원장|기사", m["n"]):
            yield m.span("n")


# --- Russian ------------------------------------------------------------------------------------------

_RU = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
_RU_ROLE = (r"(?:подсудим(?:ый|ая|ого|ой|ому|ым)|обвиняем(?:ый|ая|ого|ой|ому|ым)|подозреваем(?:ый|ая|ого|ой|ому|ым)|потерпевш(?:ий|ая|его|ей|ему|им)|задержанн(?:ый|ая|ого|ой|ому|ым)|защитни(?:к|ка|ку|ком|ца|цы|це)|прокурор(?:а|у|ом)?|судь(?:я|и|е|ёй|ей)|сержант(?:а|у|ом)?|"
            r"лейтенант(?:а|у|ом)?|майор(?:а|у|ом)?|капитан(?:а|у|ом)?|полковник(?:а|у|ом)?|рядов(?:ой|ого|ому)|инспектор(?:а|у|ом)?|участков(?:ый|ого|ому|ым)|оператор(?:а|у|ом)?|курьер(?:а|у|ом)?|арендатор(?:а|у|ом)?|жил(?:ец|ьца|ьцу|ьцом)|житель(?:ница)?|заявител(?:ь|я|ю|ем|ьница|ьницы)|"
            r"воспитател(?:ь|я|ю|ьница|ьницы)|учител(?:ь|я|ю|ьница|ьницы|ьнице)|преподавател(?:ь|я|ю|ьница)|медсестр(?:а|ы|е|ой)|гражданин(?:а|у|ом)?|гражданк(?:а|и|е|ой|у)|господин(?:а|у|ом)?|госпож(?:а|и|е|ой|у)|понят(?:ые|ой|ая|ого)|тренер(?:а|у|ом)?)")
_RU_INITIALS = r"[А-ЯЁ]\.[ ]?(?:[А-ЯЁ]\.)?"
_RU_NO = re.compile(r"(?:Управлени|Отдел|Министерств|Федера|Росси|Москв|Суд|Служб|Компани|Банк|Центр|Групп|Департамент|Поддержк|Системы?$|Приложени|Пункт|Статья|Раздел|Корпус|Дом$|Улица|Проспект|Литера|Вход|Блок|Склад|Касс|Терминал|Канал|Отч[её]т|Заявк|Договор|Ответ|Вопрос)")


def _russian(text: str) -> Iterator[Span]:
    for m in re.finditer(rf"(?<![{_C}])(?i:{_RU_ROLE})[ ](?P<n>{_RU}(?:[ ]{_RU}|[ ]{_RU_INITIALS})?)(?![{_C}])", text):
        if not _RU_NO.match(m["n"]):
            yield m.span("n")
    for m in re.finditer(rf"(?<![{_C}.])(?P<n>{_RU}[ ][А-ЯЁ]\.[ ]?[А-ЯЁ]\.)(?![{_C}])", text):
        if not _RU_NO.match(m["n"]):
            yield m.span("n")
    # "Понятые: Ким и Ершова"
    for m in re.finditer(rf"(?i:понят(?:ые|ых)|свидетел(?:и|ей)|присутствовал[и]?|участник(?:и|ов)|дежурн(?:ые|ых)|сотрудник(?:и|ов)|пациент(?:ы|ов))[ ]?[:：]?[ ](?P<a>{_RU}(?:[ ]{_RU}|[ ]{_RU_INITIALS})?)[ ]и[ ](?P<b>{_RU}(?:[ ]{_RU}|[ ]{_RU_INITIALS})?)(?![{_C}])", text):
        if not any(_RU_NO.match(m[g]) for g in "ab"):
            yield from (m.span("a"), m.span("b"))


# --- Arabic -------------------------------------------------------------------------------------------

_AR = f"[{_A}]"
_AR_RANK = "(?:العريف|الرقيب|الملازم|الجندي|الوكيل|المدربة?|المأذون|الممرضة?|المعلمة?|الكابتن|المشرفة?|السائق|الموظفة?|العميلة?|الزبونة?|المريضة?|الطالبة?|المتهمة?|الشاهدة?|الجارة?|المندوبة?|المستخدمة?|المشتركة?|المستأجرة?|الراكبة?|ولي أمر الطالبة?|يدعى|تدعى|اسمه|اسمها|أخوها|أختها|زميلنا|زميلتنا)"
# Given names that are no words of every day: hidden wherever they stand. Common ones are in `names_abroad`
_AR_SURE = set("""تيم تيما جاسر حنظلة ديالا رتيل رفيدة رنده روزين ريتا زيدون زيدان سدين عروب عروة عمير غيثاء كنده كندة لورين ليلاس مقداد ميرال ميسم نائلة ناديه نايا ندين نورهان نيروز هازم هايدي وليم ديمة رفل روزان عنود كارما كارين لتين مارية نيرة ياسمينا جيداء ألين جبران جرير خزام سمعان شداد عتيبة عساف علوان قتادة كميل مهران نبهان بسيم كنان أوس جمانة جهينة رزان رهف ريماس ريناد سجى سيلين صهيب عبيدة عكرمة قتيبة لجين لمار ميار ميرنا نسرين هديل يعرب يمان ريتاج ماريا إيلاف أفنان آلاء بيسان تولين جوليا دارين راما راميا لانا ليان مريام نايف نوران هالة أريج""".split())
# Given names that are words as well: only beside a role, a greeting, or where somebody speaks
_AR_BOTH = set("""يزن يامن جود حلا حلى سما سنا سهم شام شفاء صخر عنان فلاح محمدي مرح ميلاد نغم نداء همسة هدير إسلام اسلام أنوار تمام حارث درع ذيب طيف غلا فجر وجد يقين مطر نهاد عصمت محارب منهل ناهض عواد غيث ليث تقى جنى براءة رؤى سراج سيف رعد بدر نصر صقر فهد نمر أسد حلم أحلام أفراح انتصار اعتدال اعتماد ابتهال امتثال إخلاص وعد عهد نور هدى منى ندى رغد سلمى أمل رجاء صفاء سناء علا عفاف وفاء هناء هند ريم دعاء مثنى غنى فرح شهد رونق زينة زينه خلود سوار ميسرة مرهف مهيب وئام يمنى وجيهة سديم شهم أيهم سارية ساجد ضرار ياسمين دانية لميس هيام بتول رنيم جوري شذا""".split())
# As a heading before a colon these are words
_AR_HEADINGS = set("ميلاد نداء اعتماد انتصار شفاء درع وعد عهد فجر حلم أحلام أفراح اعتدال امتثال إخلاص ابتهال يقين وفاء براءة إسلام اسلام أنوار تمام نصر أمل نور هدى رجاء دعاء صفاء شهد فرح زينة أيهم سارية ميسرة مثنى".split())
_AR_KINDS = "(?:الأم|الأب|الزوجة?|الابنة?|الأخت?|الطالبة?|المعلمة?|الطبيبة?|المديرة?|مديرة? القسم|رئيسة? القسم|ولي الأمر|المحرر|المدقق|المرسلة?|المستلمة?|المسؤولة?|السائق|المندوب|الموظفة?|العميلة?|المريضة?|الكفيل|الوصي|الشاهدة?|المراجعة?)"


def _arabic(text: str) -> Iterator[Span]:
    def name(word):
        return word in _AR_SURE or word in _AR_BOTH

    for m in re.finditer(rf"(?<!{_AR})(?P<n>{_AR}{{2,}})(?!{_AR})", text):
        cut = 0 if m["n"] in _AR_SURE else 1 if m["n"][0] in "وفبلك" and m["n"][1:] in _AR_SURE else None
        if cut is not None:
            yield m.start() + cut, m.end()
    for m in re.finditer(rf"(?<!{_AR})و?{_AR_RANK}[ ](?P<n>{_AR}{{2,}})(?P<l>[ ]{_AR}{{3,}})?(?!{_AR})", text):
        if name(m["n"]):
            yield m.start("n"), m.end("l") if m["l"] and re.match(r" ال.*[يةن]$", m["l"]) else m.end("n")
    for m in re.finditer(rf"{_ENGLISH}[ ]+(?P<n>{_AR}{{2,}}(?:[ ]{_AR}{{2,}}){{0,2}})(?!{_AR})", text):
        if name(m["n"].split(" ")[0]):
            yield m.span("n")
    # "[10:12] جود: ...", "يا جود", "مرحبا جود،", "مع تحيات جود"
    for m in re.finditer(rf"(?m)(?:^[ \t>*\-]*|\][ ]?)(?P<n>{_AR}{{3,}})(?=[ ]?:)|(?<!{_AR})(?:يا|عزيزي|عزيزتي|مرحبا|أهلا|اهلا|طيبة|تحيات|صباح الخير|مساء الخير)،?[ ](?P<m>{_AR}{{3,}})(?!{_AR})|معك[م]?[ ](?P<o>{_AR}{{3,}})(?= من)", text):
        if name(m[m.lastgroup]) and not (m.lastgroup == "n" and m["n"] in _AR_HEADINGS):
            yield m.span(m.lastgroup)
    # "الأم: رفيدة الأب: علوان"
    for m in re.finditer(rf"(?<!{_AR}){_AR_KINDS}[ ]?[:：][ ]?(?P<n>(?!ال){_AR}{{3,}}(?P<l>[ ]{_AR}{{3,}})?)(?!{_AR})", text):
        words = m["n"].split(" ")
        if name(words[0]):
            yield m.start("n"), m.end("n") if len(words) > 1 and (words[1].startswith("ال") or name(words[1])) and not text[m.end("n"):].startswith(":") else m.start("n") + len(words[0])


# --- Hindi --------------------------------------------------------------------------------------------

_HI_ROLE = ("ग्राहक|मरीज़|मरीज|रोगी|नर्स|ड्राइवर|चालक|एजेंट|गवाह|आरोपी|पीड़ित|छात्रा?|विद्यार्थी|शिक्षक|शिक्षिका|अध्यापक|अध्यापिका|मैनेजर|प्रबंधक|कर्मचारी|इंस्पेक्टर|कांस्टेबल|सिपाही|दरोगा|वकील|पड़ोसी|दोस्त|सहकर्मी|किरायेदार|यात्री|मकान मालिक|"
            "माँ|मां|पिता|भाई|बहन|पति|पत्नी|बेटा|बेटे|बेटी|चाचा|चाची|मामा|मामी|दादा|दादी|नाना|नानी")
_HI_W = f"[{_D}]{{2,16}}"
_HI_NO = set("""दिवस संघ वर्ग बैठक समिति दल समूह विभाग कार्यालय प्रशिक्षण पद सूची लाइसेंस संतुष्टि शिकायत खाते खाता पोर्टल भर्ती संगठन ने को से का की के है हैं हूँ हूं और या में पर जी तो भी नहीं यह वह मैं हम आप था थी थे द्वारा एक इस उस कि लिए सेवा सहायता संख्या नाम विभाग केंद्र केन्द्र प्रतिनिधि पहचान आईडी अनुभव संबंध शिकायत सूची जानकारी विवरण खाता रिकॉर्ड फ़ाइल फाइल
    साहब सर मैडम लोग दोनों सभी कोई कुछ अपने अपनी अपना मेरे मेरी मेरा उसके उनके इसके आज कल अब फिर यहाँ वहाँ बहुत नया नई नए पुराना पुराने ठीक परेशान खुश नाराज़ नाराज बीमार वाले वाली वाला तक बाद पहले साथ बिना सुरक्षा कार्ड बीमा परिषद संघ कल्याण बनने होने चलाने""".split())


def _hindi(text: str) -> Iterator[Span]:
    for m in re.finditer(rf"(?:(?<![{_D}])(?:{_HI_ROLE})|{_ENGLISH})[ ](?P<n>{_HI_W})(?P<l>[ ]{_HI_W})?(?![{_D}])", text):
        words = [m["n"], *([m["l"][1:]] if m["l"] else [])]
        if words[0] in _HI_NO:
            continue
        end = m.end("n")
        if len(words) > 1 and words[1] not in _HI_NO:
            end = m.end("l")
        # A noun that is no name is seldom followed by these small words right after a role
        if re.match(r"[ ](?:ने|को|जी)(?![\u0900-\u097f])", text[end:end + 5]):
            yield m.start("n"), end


def names_beside_roles(text: str, people: Iterable[Span] = ()) -> List[Match]:
    """`people` are the spans found so far."""
    people = set(people)
    new: Set[Span] = set()
    kana = len(re.findall(f"[{_K}]", text))
    if re.search(f"[{_H}]", text):
        new |= set(_japanese(text)) if kana * 8 >= len(re.findall(f"[{_H}]", text)) or "様" in text else set(_chinese(text))
        new |= set(_given_again(text, new | people))
    for letters, rule in ((_G, _korean), (_C, _russian), (_A, _arabic), (_D, _hindi)):
        if re.search(f"[{letters}]", text):
            new |= set(rule(text))
    for first in {text[a:b].split(" ")[0] for a, b in new | people if re.match(rf"{_RU}[ ]{_RU}", text[a:b])}:
        if len(first) == 2:
            new |= {m.span() for m in re.finditer(rf"(?<![{_C}]){first}(?![{_C}\-])", text)}
    return [Match(a, b, "PERSON", 0.85, "beside_role") for a, b in sorted(new)]
