"""First names alone in Arabic, Hindi, Russian, Korean, Chinese and Japanese, told by where they stand.

A greeting, "X said that", "X and I", the Korean endings that only people take, Japanese さん: a word
there is a person unless it is a role or an ordinary form of address, which the lists here leave out.
"""
import re
from typing import Iterator, Tuple

Span = Tuple[int, int]

_A = r"[\u0620-\u064a\u064b-\u0655\u0670-\u06d3]"
_D = r"[\u0900-\u0963\u0970-\u097f]"
_H, _K, _G = "\u3400-\u9fff々", "\u3041-\u30ff", "\uac00-\ud7a3"

_AR_NOT = set("""جميعا جميعاً بك بكم لك لكم جزيلا جزيلاً سيدي سيدتي دكتور دكتورة أستاذ أستاذة استاذ صديقي صديقتي حبيبي حبيبتي أخي اخي أختي اختي رجل شباب جماعة ناس
    إخوان اخوان بنات أولاد رب إلهي سلام هلا والله طبعا طبعاً مرة ثانية مجددا مجدداً مرحبا أهلا وسهلا وسهلاً وعليكم كثيرا كثيراً مقدما مقدماً عزيزي عزيزتي زميلي معلم كابتن باشا عم خال بابا ماما
    مصدر شاهد مسؤول خبير مدير طبيب ضابط محام محامي متحدث ناطق رئيس وزير أحد بعض كل هذا هذه ذلك هو هي أنه لي له لها لنا لهم لكن على في من إلى عن مع بعد قبل عندما أمس اليوم كما ما لا نعم أيضا فقط حول صاحب عضو عامل
    موظف موظفة مواطن سائق زوج زوجة والد والدة جار زميل طالب عميل مريض محلل باحث كاتب شخص رجال نساء مسافر متهم ضحية الخير النور عليكم علينا حياك ويلا طيب تمام""".split())
_ARABIC = [re.compile(p) for p in (
    rf"(?<!{_A})(?:مرحبا|مرحباً|أهلا|أهلاً|اهلا|هلا|صباح الخير|مساء الخير|السلام عليكم|شكرا|شكراً|شكرًا|تحياتي)(?: لك)?[ ،]{{1,2}}(?:يا )?(?P<n>{_A}{{3,10}})(?=[ ]?[،,!؟.\n]|[ ]?$)",
    rf"(?<!{_A})يا (?P<n>{_A}{{3,10}})(?=[ ]?[،,!؟\n]|[ ]?$)",
    rf"(?<!{_A})(?:و|ف)?(?:قال|قالت|أخبرني|أخبرتني|أخبرنا|أكد لي|أكدت لي|سألني|سألتني|ذكر لي|ذكرت لي|أبلغني|أبلغتني) (?P<n>{_A}{{3,10}}) (?=(?:إن|أن|بأن|إنه|إنها|أنه|أنها|بأنه|بأنها|لي|عن)(?!{_A}))",
    rf"(?<!{_A})(?:اسمه|اسمها|اسمي|تدعى|يدعى|تسمى|يسمى|المدعو|المدعوة) (?P<n>{_A}{{3,10}})(?!{_A})")]

_HI_NOT = set("""जी सर मैडम दोस्त दोस्तों भाई बहन आप सभी सब मित्र मित्रों ग्राहक महोदय महोदया साथियों अंकल आंटी दादा दादी माँ मां पापा बेटा यार डॉक्टर टीम सदस्य यात्री छात्र छात्रों अभिभावक कर्मचारी उपयोगकर्ता आपका आपको बहुत
    भारत दुनिया दोबारा फिर गुरुजी सहयोगी पाठक पाठकों नागरिक अतिथि सहकर्मी""".split())
_HINDI = [re.compile(p) for p in (
    rf"(?<!{_D})(?:नमस्ते|नमस्कार|हैलो|हेलो|हाय|प्रिय|धन्यवाद|शुक्रिया|सुनो|अरे)[ ,]{{1,2}}(?P<n>{_D}{{2,12}})(?=[ ]?[,।!?\n]|[ ]?$)",
    rf"(?<!{_D})(?P<n>{_D}{{2,12}}) (?:भाई|दीदी|भैया|साहब|बेन|अंकल|आंटी)(?!{_D})")]

_RU_NOT = re.compile(r"(?:Всем|Все|Коллег|Друз|Друг|Подруг|Клиент|Покупател|Пользовател|Мам|Пап|Бабушк|Дедушк|Брат|Сестр|Доктор|Господ|Товарищ|Сосед|Дет|Мир|Бог|Росси|Москв|Участник|Родител|Студент|Гост|"
                     r"Заранее|Большо|Огромн|Вам|Вас|Тебе|Это|Да|Нет|Как|Что|Сэр|Мэм|Читател|Партн|Абонент|Ваш|Наш|Уважаем|Дорог|Компан|Банк|Администрац|Команд|Отдел|Директор|Президент|Министр|Полици|Суд)")
_RUSSIAN = [re.compile(p) for p in (
    r"(?<!\w)(?:[Пп]ривет|[Зз]дравствуй(?:те)?|[Сс]пасибо|[Дд]обрый день|[Дд]оброе утро|[Дд]обрый вечер|[Пп]ока|[Сс]лушай|[Пп]рости|[Ии]звини|[Дд]орог(?:ой|ая)|[Уу]важаем(?:ый|ая)),? (?P<n>[А-ЯЁ][а-яё]{2,11})(?=[,!.?\n]|$)",
    r"(?<=[а-яё,] )(?P<n>[А-ЯЁ][а-яё]{2,11}) (?=(?:сказал|ответил|написал|позвонил|попросил|приш[её]л|приехал|уш[её]л|купил|родил|женил|спросил|думает|говорит|живёт|живет|учится|обещал|забыл|заболел|уволил)(?:а|ся|ась)?(?![а-яё]))",
    r"(?<!\w)(?:[Мм]ы|[Вв]ы) с[о]? (?P<n>[А-ЯЁ][а-яё]{2,11}(?:ом|ем|ём|ой|ей|ью))(?![\w])(?! [А-ЯЁ])",
    r"(?<!\w)(?:по имени|зовут|зову|звать|звали) (?P<n>[А-ЯЁ][а-яё]{2,11})(?!\w)")]

_KO_PEOPLE = set("""고객 직원 친구 환자 회원 본인 상대 부모 가족 선생 학생 동생 선배 후배 아내 남편 의사 기사 교수 사장 주인 시민 주민 국민 여자 남자 여성 남성 아이 아들 형제 자매 이모 고모 삼촌 팀장 대표 과장 차장
    부장 사원 변호 판사 검사 경찰 군인 가수 배우 작가 기자 감독 선수 코치 승객 손님 독자 관객 신부 신랑 노인 청년 소년 소녀 아동 유아 정부 회사 은행 학교 병원 우리 저희 누구 모두 서로 각자 하나 자신 타인 성인 인간
    신입 임원 주주 조합 원고 피고 증인 범인 하청 지인 연인 애인 조카 사위 며느 장모 장인 시모 의원 장관 총리 시장 지사 동료 이웃 유족 상인 점주 담당 관리""".split())


def _korean(text: str, first: str, no_names) -> Iterator[Span]:
    for m in re.finditer(rf"(?<![{_G}])(?P<n>{first})(?:한테|이한테|에게|이에게|이가|이는|이랑|이도|이를|이네|이의|아[!,~]|아 (?=[{_G}]+(?:워|해|줘|자|니|어|마|지)[ .!?~]))|(?<![{_G}])(?:친구|동생|동료|아들|딸|남편|아내|조카|룸메이트|후배|선배)(?:인|이름은)?[ ](?P<k>{first})(?=은|는|이|가|을|를|의|도|와|과|랑|[,.!?\n]|$)", text):
        if m["k"]:
            if m["k"] not in no_names and m["k"] not in _KO_PEOPLE:
                yield m.span("k")
            continue
        if m["n"] not in no_names and m["n"] not in _KO_PEOPLE:
            yield m.span("n")


_JA_NOT = re.compile(r"(?:お|ご|皆|みな|みんな|神|奥|娘|息子|赤|患者|業者|店員|医者|看護|社員|担当|運転|警察|先輩|後輩|友達|取引|大家|隣|何|王|仏|殿|諸|同|客|母|父|兄|姉|弟|妹|祖|叔|伯|孫|嫁|婿|爺|婆|職人|学生|生徒|先方|相手|本人|会員|利用|配達|管理|受付|会社|"
                     r"農家|魚屋|本屋|花屋|肉屋|パン屋|不動産|保険|銀行|弁護士|税理士|薬剤師|大工|坊|猫|犬|うさぎ|ねこ|いぬ|ぞう|くま|たく|オーナー|スタッフ|ドライバー|ユーザー|メンバー|リーダー|マネージャー|ワンちゃん|ネコ|メーカー|サンタ|ママ|パパ)")
_JAPANESE = re.compile(rf"(?:(?<![{_H}])[{_H}]{{1,4}}|(?<![{_H}\u3041-\u309f])[\u3041-\u3096]{{2,4}}|(?<![\u30a1-\u30fc])[\u30a1-\u30fc]{{2,7}})(?=(?:さん|ちゃん|くん)(?!じゅう|ざん))")

# Characters that first names are made of, beyond those that vouch for a name in running text
_ZH_MORE = set("嵐岚慈慕政敦景朗朋杉楓枫楚泰湘源溪滢漢汉炎炫烈熙爵玄盈禾秉程穆竣竹筠紀纪紫絲維维緯纬翠聖圣苓葉蒂藝艺裕豐丰迪逸鎮闊阔陶隆震霆頌颂麒淑惠佩芸雄豪家志明達达建国國华華桂英玉兰蘭凤鳳平红紅秀珍春梅小明志刚剛强強军軍勇文辉輝成龙龍海燕雪梅冬夏秋阳陽晨宇浩轩軒涵梓欣怡佳雅静靜婷婷丽麗敏洁潔莉莉倩倩丹丹帅帥帆磊鑫淼森林峰波涛濤鹏鵬飞飛博超杰傑俊豪健康宁寧安琪思雨若曦子墨一诺諾可馨诗詩语語嫣然美玲淑芬惠如慧颖穎芳芳霞云雲莹瑩晶瑞祥福贵貴金银銀宝寶荣榮富德仁义義礼禮智信永昌盛兴興旺")
_ZH_ORDINARY = set("大家 朋友 老师 老師 同学 同學 各位 请问 請問 先生 女士 小姐 客服 我们 你们 他们 平安 健康 国家 國家 文明 海龙 红色 金银 春雨 小雨 明志 语文 語文 美国 英国 英语 英語 华语 中国 雨雪 安静 安靜 成龙 永福 福利 智能 礼金 林海 信义 银行 銀行 明天 今天 安康 富贵 小明 国安 荣幸 云海 晚安 宝宝 寶寶 思想 语言 語言 海军 海軍 国军 國軍 美女 帅哥 帥哥 可信 安宁 平静 平靜 森林 建文 文建 冬雪 春秋 夏日 海波 波涛 智慧 仁义 富强 强健 小林 小龙 子文".split()) - {"小明", "成龙", "小龙", "小林", "建文", "文建", "春雨", "冬雪", "小雨", "思雨", "永福", "林海", "海波", "智慧"}

_ZH_KIN = (r"(?:阿姨|叔叔|伯伯|伯母|舅舅|舅妈|舅媽|姑姑|婶婶|嬸嬸|奶奶|爷爷|爺爺|外婆|外公|妈妈|媽媽|爸爸|哥哥|姐姐|姊姊|弟弟|妹妹|学长|學長|学姐|學姐|学弟|學弟|学妹|學妹|同学|同學|老师|老師|医师|醫師|"
           r"的(?:妈妈|媽媽|爸爸|家长|家長|老公|老婆|先生|太太|儿子|兒子|女儿|女兒|哥哥|姐姐|弟弟|妹妹|手机|手機|电话|電話|生日|地址))")
_CHINESE = [re.compile(p) for p in (
    rf"(?:老公|老婆|先生|太太|丈夫|妻子|儿子|兒子|女儿|女兒|室友|男友|女友|朋友|同事|同学|同學|学生|學生|妹妹|弟弟|姐姐|姊姊|哥哥)(?:叫|名叫)?(?P<n>[{_H}]{{2}})(?=今年|[，,。、！!\n]|$)",
    rf"(?:这是|這是|这位是|這位是|我是|@|Re:[ ]?|FW:[ ]?)(?P<n>[{_H}]{{2}})(?=[，,。的 \n]|$)",
    rf"(?:感謝|感谢|麻煩|麻烦|拜托|拜託)(?P<n>[{_H}]{{2}})(?=協助|协助|帮忙|幫忙|支持|提供|處理|处理|的(?:协助|協助|帮助|幫助))",    rf"(?<![{_H}])(?P<n>[{_H}]{{2}})(?={_ZH_KIN})", rf"(?<![{_H}])(?P<n>[{_H}]{{2}})(?=你好|您好)",
    rf"(?:^|\n)[ ]?(?:致|给|給|亲爱的|親愛的)[ ]?(?P<n>[{_H}]{{2}})(?=[ ]?[:，,！!])", rf"(?i:hi|hello|dear)[ ](?P<n>[{_H}]{{2}})(?=[ ]?[,，!！:\n])",
    rf"(?:敬上|敬啟|敬启|祝好|上)[，, ]?\n[ ]?(?P<n>[{_H}]{{2}})[ ]?(?=\n|$)", rf"(?:中文名字|名字|本名|小名|全名)(?:是|叫|为|為|:)[ ]?(?P<n>[{_H}]{{2}})(?![{_H}])", rf"[联聯][系絡络]人[ ]?:?[ ]?(?P<n>[{_H}]{{2}})(?![{_H}])",
    rf"(?:你好|您好|谢谢|謝謝|多谢|多謝|嗨|哈喽|哈囉|早安|晚安|亲爱的|親愛的|对不起|對不起|恭喜|拜拜|再见|再見)[，, ]?(?P<n>[{_H}]{{2}})(?=[，,。!！~？?\n]|[ ]?$)",
    rf"(?:和|跟|找|问|問|陪|约|約|给|給|帮|幫|昨天|今天|刚才|剛才|听|聽)(?P<n>[{_H}]{{2}})(?=一起|说|說|讲|講|打电话|打電話|聊|见面|見面|借|发(?:消息|微信)|發訊息|告诉|告訴)",
    rf"(?<![^。，,！!？?\n ])(?P<n>[{_H}]{{2}})(?=昨天|今天|明天|刚才|剛才|已经|已經|说他|說他|说她|說她|告诉我|告訴我|问我|問我)")]


_KIN_KO = r"(?:엄마|아빠|어머니|아버지|할머니|할아버지|이모|삼촌|언니|오빠|형|누나|선배|학생|어머님|아버님)"
_KIN_AR = (r"(?:ابن عمي|ابنة عمي|ابن خالي|بنت خالتي|خالي|عمي|صديقي|صديقتي|زميلي|زميلتي|جاري|جارتي|أخي|أختي|زوجي|زوجتي|ابني|ابنتي|والدي|والدتي|الطالبة?|الموظفة?|المريضة?|المعلمة?|الممرضة?|السائق|العميلة?|الطفلة?|السكرتيرة|الرائد|النقيب|العقيد|العميد|اللواء|الملازم|الرقيب|الحاج|الحاجة|القاضي|الوزير|المحقق|المحققة|الضابط|الضابطة|الشاهد|الشاهدة|المتهم|المتهمة|الكابتن|الأخ|الأخت|المحاسبة?)")


# A Korean who asks to be called something, in quotes or not
_KO_CALL = re.compile(rf"(?<![{_G}])['\"‘“]?(?P<n>[{_G}]{{2,6}}?)['\"’”]?(?:이라고|라고|으로|로)(?:만)? (?:불러|부르|불리|알아)")


_THINGS = set("Rosetta Siri Alexa Cortana Bixby Gemini Claude Max Pro Plus Mini Air Apple Face Tesla Nike Samsung Chrome Safari Java Ruby Julia Swift Delta Chase Lee Levi Wells Mercedes Ford Honda Lincoln Dell Sony Nokia Marvel Disney Zoom Slack "
              "Teams Word Excel Access Outlook Windows Office Google Amazon Uber Netflix Costa Paris London Sydney Milan Florence Vienna Victoria Georgia Dakota Jordan Israel Chad China India Kenya Asia America Austin Dallas Houston Charlotte "
              "Jackson Madison Washington Christmas Easter April May June August Monday Sunday Will Mark Bill Rich Grant Chip Art Page Case Star Sky Sunny Summer Joy Hope Faith Grace Angel Prince King Queen Major Sterling Golden Happy Van".split())


def _latin(text: str, is_first_name) -> Iterator[Span]:
    """"Kevin昨天", "跟Monica說": an English first name that touches Chinese, Japanese or Korean writing."""
    east = f"[{_H}{_K}{_G}]"
    for m in re.finditer(r"(?<![A-Za-z0-9_@./\-])[A-Z][a-z]{2,11}(?:[ ][A-Z][a-z]{1,11})?(?![A-Za-z0-9_@./\-])", text):
        if (re.match(east, text[m.end():m.end() + 1]) or re.search(east + "$", text[:m.start()][-1:])) and is_first_name(m.group().split(" ")[0]) and m.group().split(" ")[0] not in _THINGS:
            yield m.span()


def called_by_name(text: str, korean_first: str, korean_not, chinese_given, chinese_not, arabic_given, is_first_name) -> Iterator[Span]:
    if re.search(f"[{_H}{_K}{_G}]", text):
        yield from _latin(text, is_first_name)
    if re.search(_A, text):
        for m in re.finditer(rf"(?<!{_A}){_KIN_AR} (?P<n>{_A}{{3,10}})(?!{_A})", text):
            if m["n"] in arabic_given:
                yield m.span("n")
        for pattern in _ARABIC:
            for m in pattern.finditer(text):
                if m["n"] not in _AR_NOT and not m["n"].startswith("ال") and not re.search(r"(?:ون|...ين|كم|نا|تك|ات)$", m["n"][1:]):
                    yield m.span("n")
    if re.search(_D, text):
        for pattern in _HINDI:
            for m in pattern.finditer(text):
                if m["n"] not in _HI_NOT and not re.search(r"(?:ों|यों|ना|ता|ते|ती)$", m["n"]):
                    yield m.span("n")
        for m in re.finditer(rf"(?<!{_D})(?P<n>{_D}{{2,8}}(?:ेंद्र|ेन्द्र|ांशु))(?!{_D})", text):
            if m["n"] not in ("केंद्र", "केन्द्र", "उपकेंद्र", "राजकेंद्र"):
                yield m.span("n")
    if re.search("[А-я]", text):
        for pattern in _RUSSIAN:
            for m in pattern.finditer(text):
                if not _RU_NOT.match(m["n"]):
                    yield m.span("n")
    if re.search(f"[{_G}]", text):
        for m in _KO_CALL.finditer(text):
            if m["n"] not in korean_not and m["n"] not in _KO_PEOPLE and not re.search(r"(?:것|이름|별명|그냥|편하게|으)$", m["n"]):
                yield m.span("n")
        for m in re.finditer(rf"(?<![{_G}])(?P<n>{korean_first})이?(?=[ ]{_KIN_KO}(?:은|는|이|가|을|를|의|도|와|과|랑|한테|께서|,|[.]|$))", text):
            if m["n"] not in korean_not and m["n"] not in _KO_PEOPLE:
                yield m.span("n")
        for m in re.finditer(rf"(?<![{_G}])(?P<n>{korean_first})(?=네[ ](?:집|가족|엄마|아빠|부모)|야,)", text):
            if m["n"] not in korean_not and m["n"] not in _KO_PEOPLE:
                yield m.span("n")
        yield from _korean(text, korean_first, korean_not)
    if re.search(f"[{_K}]", text):
        for m in _JAPANESE.finditer(text):
            if not _JA_NOT.match(m.group()):
                yield m.span()
    elif re.search(f"[{_H}]", text):
        for pattern in _CHINESE:
            for m in pattern.finditer(text):
                if m["n"] not in chinese_not and m["n"] not in _ZH_ORDINARY and set(m["n"]) <= chinese_given | _ZH_MORE:
                    yield m.span("n")
