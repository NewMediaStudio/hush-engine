"""Names and addresses in writing systems other than the Latin one.

Inside an English document a few characters after a label ("customer_name"), beside a name in
Latin letters, or in the shape of a name are hidden whole. In a text in its own language a name
needs more: a label, a title, a patronymic, or a listed given name with a last name beside it.
Ordinary sentences stay readable. An address is followed from its first to its last part.

The short lists hold common last and given names and words of each language, from general
knowledge. No data set went into them.
"""

import re
from typing import Iterable, Iterator, List, Set, Tuple

from hush_engine.data.names_database import get_names_database

from .addresses import _UP
from .called_by_name import called_by_name
from .own_language import (
    _KO_FIRST,
    _KO_NOT,
    _KO_SECOND,
    _ZH_GIVEN,
    _ZH_NOT,
    _ZH_SURE,
    _ZH_WEAK,
    birth_dates,
    ko_name,
    names_in,
    not_a_person,
    zh_name,
)
from .structured import Match

_HAN, _KANA, _HANGUL = "\u3400-\u9fff\uf900-\ufaff々〆ヶ", "\u3041-\u309f\u30a1-\u30fa\u30fc", "\uac00-\ud7a3"
_CYR, _GREEK, _HEB = "\u0400-\u052f", "\u0370-\u03ff\u1f00-\u1fff", "\u05d0-\u05ea\u05f3\u05f4\u0591-\u05c7"
_ARAB, _THAI, _DEVA = "\u0620-\u064a\u064b-\u065f\u0670-\u06d3\u06fa-\u06ff\u200c", "\u0e01-\u0e3a\u0e40-\u0e4e", "\u0900-\u0963\u0970-\u0dff"
_OTHER = _HAN + _KANA + _HANGUL + _CYR + _GREEK + _HEB + _ARAB + _THAI + _DEVA + "\u0530-\u058f\u10a0-\u10ff"
_ANY = re.compile(f"[{_OTHER}]")
# A few words of one field or sentence: "Иван Петров", "أحمد بن خالد", "ヤマモト・ケイコ"
_RUN = re.compile(rf"[{_OTHER}]+(?:(?:[ \u00a0]|[・·•\-]|\.[ ]?|['’])[{_OTHER}]+)*\.?")

# --- Labels ---------------------------------------------------------------------------------

_NOT_OF_A_PERSON = (r"(?:product|company|file|item|brand|event|project|menu|store|shop|bank|hotel|school|class|course|department|dept|org(?:ani[sz]ation)?|country|song|movie|film|dish|book|host|domain|"
                    r"service|plan|team|app|city|field|table|column|variable|server|template|category|tag|language|street|district|province|state|font|game|channel)")
_NAME_LABEL = (rf"(?:(?<![a-z])(?!{_NOT_OF_A_PERSON}[ _\-]?name)(?:[a-z]+[ _\-]){{0,3}}?(?:[a-z]*name)(?:[ _\-](?:native|local|original|cn|zh|jp|ja|kr|ko|ru|ar|th|kanji|kana|hangul|cyrillic|arabic|chinese|japanese|korean|russian|thai))?|"
               r"(?<![a-z])(?:customer|client|contact|patient|user|owner|recipient|sender|employee|author|assignee|assigned[ _]to|assigned|agent|attn|attention|reporter|reported[ _]by|requester|requested[ _]by|applicant|tenant|beneficiary|holder|"
               r"card[ _]?holder|account[ _]holder|passenger|guest|student|teacher|doctor|physician|manager|member|buyer|seller|shipper|consignee|caller|signed|signed[ _]by|created[ _]by|updated[ _]by|by|from|to|cc|dear|mr|mrs|ms|dr|nickname|alias|"
               r"signature|signatory|witness|spouse|emergency[ _]contact|next[ _]of[ _]kin|nurse|inspector|driver|insured|payee|payer|person|actor|operator|speaker|host|interviewer|participant|attendee)s?)")
_OWN_NAME_LABEL = (r"(?:姓名|名字|客户姓名|客户|客戶|顾客|患者姓名|患者名|患者|病人|联系人|聯絡人|收件人|寄件人|收货人|持卡人|申请人|员工|員工|负责人|签名|用户|报案人|報案人|投诉人|投訴人|经办人|经手人|承办人|承辦人|建立者|创建人|审批人|法定代表人|监护人|紧急联系人|参会人员|出席|出席者|参加者|申込者|依頼者|作成者|承認者|氏名|お名前|名前|お客様名|お客様|ご担当者|担当者|受取人|送り主|署名|フリガナ|"
                   r"성명|성함|이름|고객명|고객|환자명|환자|수신인|수령인|받는 ?사람|보내는 ?사람|담당자|참석자|작성자|대표자|신고인|보호자|신청인|예금주|"
                   r"ФИО|(?:Полное )?[Ии]мя пользователя|Полное имя|Автор|Исполнитель|Ответственный|Куратор|Присутствовали|Истец|Ответчик|Свидетель|Оператор|Водитель|Ф\.[ ]?И\.[ ]?О\.|Имя|Фамилия|Отчество|Клиент|Пациент|Получатель|Отправитель|Сотрудник|Заявитель|Контактное лицо|Подпись|Ім['’]?я|Прізвище|ПІБ|Одержувач|Клієнт|Име|Фамилно име|"
                   r"الاسم[ _]الكامل|الاسم|اسم العميل|اسم المريض|اسم المستخدم|اسم|العميل|المريض|المستلم|المرسل|الموظف|المدعي|المدعى عليه|الحضور|الحاضرون|الشاهد|الكفيل|المالك|المستأجر|المستخدم|المُبلّغ|المبلغ عنه|الاسم المفضل|الاسم_المفضل|اسم_العائلة|اللقب|اسم العائلة|الاسم الأول|الضابط المسؤول|مقدم الطلب|التوقيع|"
                   r"ชื่อ-?[ ]?นามสกุล|ชื่อ-สกุล|ชื่อผู้รับ|ชื่อลูกค้า|ชื่อ|ผู้ป่วย|ลูกค้า|ผู้รับ|ผู้ส่ง|พนักงาน|ผู้ติดต่อ|Ονοματεπώνυμο|Όνομα|Επώνυμο|Πελάτης|Ασθενής|Παραλήπτης|שם מלא|שם פרטי|שם משפחה|שם|לקוח|מטופל|नाम|ग्राहक|रोगी|मरीज)")
_ADDRESS_LABEL = (r"(?:(?<![a-z])(?:[a-z]+[ _\-]){0,3}?(?:address|addr|residence|street|domicile)(?:[ _\-]?(?:line|native|local)?[ _\-]?\d?)?|(?<![a-z])(?:ship(?:ped)?[ _]to|deliver(?:ed)?[ _]to|bill[ _]to|pick-?up(?:[ _]location)?|drop-?off(?:[ _]location)?|location)|"
                  r"地址|住址|通讯地址|收货地址|住所|ご住所|所在地|届け先|주소|배송지|거주지|Адрес(?: доставки| проживания| регистрации)?|Адреса|العنوان|عنوان|ที่อยู่|Διεύθυνση|כתובת|पता)")
_MARK = r"[\"'*_`]{0,3}[ \t]*(?:[:：=|]|->|=>|[>])[ \t]*[\[{]?[\"'*_`]{0,3}[ \t]*"
_NAME_FIELD = re.compile(rf"(?:(?i:{_NAME_LABEL})|{_OWN_NAME_LABEL}){_MARK}(?=\S)")
_THING_NAME = re.compile(rf"(?i)(?<![a-z]){_NOT_OF_A_PERSON}[ _\-]?name\W*$")
_ADDRESS_FIELD = re.compile(rf"(?i:{_ADDRESS_LABEL}){_MARK}(?=\S)")
_VALUE = re.compile(r"[^\n\"|;<>{}()\[\],，、=]{1,60}")
_ADDRESS_VALUE = re.compile(r"[^\n\"|;<>{}\[\]=]{3,120}")
_GREETS = re.compile(r"(?:^|[\n>])[ \t]*(?i:dear|hi|hello|regards,?|thanks,?|thank you,?|sincerely,?|best,?|cheers,?|signed,?)[ ]*\n?[ \t]*$")

# --- Chinese and Japanese -------------------------------------------------------------------

_ZH_LAST = ("王李张張刘劉陈陳杨楊赵趙黄黃周吴吳徐孙孫胡朱高林何郭马馬罗羅梁宋郑鄭谢謝韩韓唐冯馮于董萧蕭程曹袁邓鄧许許傅沈曾彭吕呂苏蘇卢盧蒋蔣蔡贾賈丁魏薛叶葉阎閻余潘杜戴夏钟鍾汪田任姜范方石姚谭譚廖邹鄒熊金陆陸郝孔白崔康毛邱秦江史顾顧侯邵孟龙龍万萬段雷钱錢"
            "汤湯尹黎易常武乔喬贺賀赖賴龚龔文庞樊兰殷施陶洪翟安颜倪严牛温芦季俞章鲁葛伍韦申尤毕聂焦向柳邢骆岳齐梅莫庄辛管祝左涂谷祁时舒耿牟卜路詹关苗凌费纪靳盛童欧甄项曲成游阳裴席卫查屈鲍位覃霍翁隋植甘景薄单包司柏宁柯阮桂闵解强丛褚娄敖荆")
_ZH_DOUBLE = "欧阳|歐陽|司马|司馬|诸葛|諸葛|上官|皇甫|令狐|尉迟|慕容|司徒|东方|东郭|夏侯|端木|公孙|独孤|南宫|轩辕|长孙|宇文"
_ZH_TITLE = r"(?:先生|女士|小姐|太太|老师|老師|医生|醫生|大夫|经理|律师|教授|博士|主任|同学|同志|护士|总监|院长|校长|工程师|师傅|会计)"
_ZH_BEFORE = (r"(?:我叫|名叫|叫做|我是|本人|联系|致电|尊敬的|亲爱的|客户|客戶|患者|病人|用户|顾客|员工|学生|老师|医生|律师|经理|申请人|收件人|联系人|持卡人|房东|租客|由|与|和|给|向|经办人|签署人|业主|司机|乘客|证人|原告|被告|同事|朋友|妻子|丈夫|儿子|女儿|母亲|父亲)")
_ZH_AFTER = (r"(?:说|表示|申请|提交|来电|签字|签名|签署|先生|女士|小姐|昨天|今天|明天|已经|住在|出生|于|在|的(?:电话|手机|地址|账户|护照|身份证|邮箱|订单|病历|生日)|购买|支付|反映|投诉|要求|预约|负责|打电话|[,，。.;；:：、()（）\s]|$)")
# Words that begin with a character that is also a last name
_ZH_WORDS = set("""谢谢 謝謝 查到 查无 查無 高兴 高级 高度 高质 高清 高效 高中 高端 高温 高速 方法 方便 方面 方向 方案 方式 安全 安排 安装 安静 安心 时间 时候 时期 时代 明天 平台 成功 成为 成本 成员 成都 成绩 成分 白色 白天 白菜 白酒 黄色 黄金 黄油 黄瓜 金额 金融 金属 金牌 温度 温馨 温水 项目
    计划 关于 关系 关闭 关注 关键 关机 和平 任务 任何 任意 常见 常用 常规 常识 马上 马路 马来 江苏 江西 江南 华为 于是 毛巾 毛衣 石油 石头 万元 万一 钱包 钱币 古代 文件 文化 文字 文章 文本 文档 单位 单价 单独 单元 单击 单号 水果 国家 东西 南京 北京 海南 商品 商店 商业 解决 解释 解锁
    解除 应用 强大 强度 强调 经济 通知 通过 连接 路线 路由 路径 车辆 能力 相关 公司 公里 空间 生活 生日 田园 林业 汤圆 汤面 牛肉 牛奶 牛排 梅花 梅子 兰花 向上 向下 向前 左右 左侧 左边 武器 武术 武汉 康复 雷达 雷雨 金黄 易用 易于 程序 程度 段落 章节 管理 管道 包括 包装 包含 包裹 包子 盛大 盛开 游戏 游客
    游泳 游览 曲线 曲目 阳光 阳台 费用 纪念 纪录 查询 查看 查找 查收 位置 位于 景点 景色 成人 成熟 成立 龙虾 龙井 龙年 童年 童装 童话 谷物 谷歌 季节 季度 严格 严重 祝福 祝您 祝你 贺卡 陶瓷 夏天 夏季 夏日 秦朝 唐朝 宋朝 周末 周一 周二 周三 周四 周五 周六 周日 周年 周期 周围 胡椒 胡萝 朱红 杨梅 杨树 柳树 李子 杜绝 桂花 柏林 莫名 甘蔗 宁静 宁夏 强烈
    江山 何时 何处 何种 何必 余额 余下 沈阳 施工 施行 申请 申报 申诉 史上 史前 尤其 焦点 焦糖 洪水 康乐 顾客 顾问 齐全 庄园 辛苦 辛辣 司机 司法 乔迁 席位 席卷 屈服 凌晨 苗条 舒适 舒服 路口 路边 路灯 白糖 白米 元旦 元件 元素 叶子 毛利 毛重 金针 文具 温泉 温暖 明年""".split())
_JA_LAST = ("佐藤|鈴木|高橋|田中|伊藤|伊東|渡辺|渡邊|渡部|山本|中村|小林|加藤|吉田|山田|佐々木|山口|松本|井上|木村|林|斎藤|斉藤|齋藤|清水|山崎|森|池田|橋本|阿部|石川|山下|中島|石井|小川|前田|岡田|長谷川|藤田|後藤|近藤|村上|遠藤|青木|坂本|福田|太田|西村|藤井|金子|岡本|藤原|三浦|中野|中川|原田|松田|竹内|小野|田村|"
            "中山|和田|石田|森田|上田|原|内田|柴田|酒井|宮崎|横山|高木|安藤|宮本|大野|小島|谷口|今井|工藤|高田|増田|丸山|杉山|村田|大塚|新井|小山|平野|藤本|河野|上野|野口|武田|松井|千葉|菅原|岩崎|久保|木下|佐野|野村|松尾|菊地|菊池|杉本|市川|古川|大西|島田|水野|桜井|渡邉|高野|吉川|山内|西田|飯田|菊川|北村|五十嵐|福島|安田|中田|平田|"
            "川口|本田|久保田|川崎|岩田|中西|服部|福井|樋口|秋山|田口|永井|山中|中尾|川上|川村|大橋|石原|松岡|馬場|森本|矢野|浜田|大久保|吉村|松下|荒木|小松|大島|熊谷|片山|関口|尾崎|星野|須藤|黒田|堀|西川|東|南|辻|沢田|菅野|早川|広瀬|関|白石|石橋|成田|三宅|堀江|望月|根本|榎本|桑原|岸|結城|黒木|相馬")
_JA_TITLE = r"(?:さん|様|さま|氏|先生|君|くん|ちゃん|殿|部長|課長|社長|医師|教授)"
_HAN_NAME = re.compile(rf"(?<![{_HAN}{_KANA}])(?:(?:{_ZH_DOUBLE})[{_HAN}]{{1,2}}|[{_ZH_LAST}][{_HAN}]{{1,2}})(?![{_HAN}{_KANA}])")
_ZH_TITLED = re.compile(rf"(?P<name>(?:{_ZH_DOUBLE}|[{_ZH_LAST}])[{_HAN}]{{0,2}}?)(?={_ZH_TITLE})")
_ZH_SAID = re.compile(rf"{_ZH_BEFORE}(?P<name>(?:{_ZH_DOUBLE}|[{_ZH_LAST}])[{_HAN}]{{1,2}}?)(?={_ZH_AFTER})")
_JA_NAME = re.compile(rf"(?<![{_HAN}{_KANA}])(?:{_JA_LAST})[ ]?[{_HAN}{_KANA}]{{1,4}}(?![{_HAN}{_KANA}])")
_JA_TITLED = re.compile(rf"(?P<name>(?<![{_HAN}])(?:{_JA_LAST})(?:[ ]?[{_HAN}{_KANA}]{{1,4}}?)?|[\u30a1-\u30fc]{{2,6}}[ ・][\u30a1-\u30fc]{{2,6}})(?={_JA_TITLE})")
_JA_KATAKANA = re.compile(r"(?<![\u30a1-\u30fc])[\u30a1-\u30fa][\u30a1-\u30fc]{1,6}[ ][\u30a1-\u30fa][\u30a1-\u30fc]{1,6}(?![\u30a1-\u30fc])")

# --- Korean ---------------------------------------------------------------------------------

_KO_LAST = "김이박최정강조윤장임한오서신권황안송전홍유고문양손배백허남심노하곽성차주우구민진지엄채원천방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모류나"
_KO_DOUBLE = "남궁|황보|제갈|사공|선우|서문|독고|동방"
_KO_NAME = re.compile(rf"(?<![{_HANGUL}])(?P<name>(?:{_KO_DOUBLE})[{_HANGUL}]{{1,2}}|[{_KO_LAST}][{_HANGUL}]{{2}})(?P<end>(?:은|는|이|가|을|를|의|에게|과|와|입니다|이라고|라고|께서|께)?)(?![{_HANGUL}])")
_KO_TITLED = re.compile(rf"(?<![{_HANGUL}])(?P<name>(?:(?:{_KO_DOUBLE})|[{_KO_LAST}])[{_HANGUL}]{{1,2}})(?=[ ]?(?:씨|님|군|양|선생님|선생|과장|부장|대리|사원|팀장|대표|교수|원장|박사|변호사|간호사|의사|기사|고객님)(?:은|는|이|가|을|를|의|에게|께서|께|과|와)?(?![{_HANGUL}]))")
_KO_BEFORE = re.compile(r"(?:고객|환자|저는|제 이름은|이름은|직원|학생|담당자|의사|교수|변호사|친구|남편|아내|아들|딸|어머니|아버지|신청인|수령인|임차인|임대인|기사)[은는이가]?[ ]$")
_KO_WORDS = set("""이메일 주문서 전화기 고객님 지하철 안내문 서비스 한국어 이용자 전자레 한국인 한국의 한글로 고속도 고등어 김치찌 김치전 김밥집 유치원 도서관 선생님 대학교 이번주 이번에 이것은 이거는 이상의 이전에 이후에 이름은 이름이 전화번 주소는 주소가 주소를 전체의 전자책 신청서 신용카 신제품 정보는 정보를 정보가 정수기 정류장 정상적 오늘은 오늘의 오후에
    오전에 오징어 오이지 사용자 우체국 우리의 우리는 우유를 구매자 구독자 구급차 여행사 여행자 여권을 배송지 배송은 배달원 성공적 성인용 안전한 안전모 안녕히 안경점 장바구 장난감 장소는 조미료 조건은 조회수 강아지 강의실 임대료 임시로 최신의 최대한 최소한 최고의 홍보물 홍차를 문의는 문자로 문서를 문서가 손님이 손세정 백화점 백신은 남자의 남성용 심사를 노트북
    노래방 하루에 하나의 하나로 차량의 차단된 주문은 주문을 주문이 주차장 주말에 주의하 민원실 민감한 진행중 진료비 진료실 지금은 지역의 지원금 지불한 지난주 원하는 원피스 천천히 방문자 방법은 방법을 공항에 공휴일 공지를 현금을 현재는 변경된 도착한 도시락 소방서 소개서 소고기 석유를 선택한 선물을 설명서 설정을 마지막 마감일 마스크 길찾기 연락처 연결된 위치는 위험한
    표시된 명함을 기다려 기본적 기능을 기능이 기차역 반품은 반드시 금액을 금액은 금요일 인터넷 인증서 인삼차 제품은 제품의 제품을 제출한 모든것 모바일 모니터 나중에 나무로 신선한 신발장 장학금 전기차 전시회 유기농 유효한 고추장 고구마 양파를 양념장 정육점 한우를""".split())

# --- Cyrillic -------------------------------------------------------------------------------

_RU_GIVEN = """Александр Алексей Анатолий Андрей Антон Аркадий Артём Артем Богдан Борис Вадим Валентин Валерий Василий Виктор Виталий Владимир Владислав Вячеслав Геннадий Георгий Герман Глеб Григорий Данил Даниил Денис Дмитрий Евгений Егор Иван Игорь Илья Кирилл Константин Леонид Максим Матвей Михаил Никита Николай Олег Павел Пётр Петр Роман Руслан
    Сергей Станислав Степан Тимофей Тимур Фёдор Федор Эдуард Юрий Яков Ярослав Александра Алёна Алина Алиса Алла Анастасия Анна Антонина Валентина Валерия Варвара Вера Вероника Виктория Галина Дарья Диана Евгения Екатерина Елена Елизавета Жанна Зинаида Зоя Инна Ирина Карина Кристина Ксения Лариса Лидия Любовь Людмила Маргарита Марина Мария Милана Надежда Наталья Наталия Нина Оксана Олеся
    Ольга Полина Раиса Светлана София Софья Таисия Тамара Татьяна Ульяна Эльвира Юлия Тарас Остап Андрій Сергій Олексій Олександр Олександра Микола Михайло Петро Павло Юрій Іван Ігор Дмитро Володимир Василь Ярослава Наталія Юлія Ірина Олена Катерина Марія Ганна Тетяна Надія Любов Богдана Георги Димитър Христо Стоян Иванка Мариана Петър Йордан Никола Стефан Милан Драган Зоран Горан Милош Агния Аделина Аида Айгуль Айдар Алан Альберт Альбина Альфия Анжела Анжелика Арсений Артур Ася Афанасий Азамат Белла Булат Василиса Виолетта Виталина Влада Владлен Всеволод Вениамин Гульнара Гузель Давид Дамир Демьян Динара Дина Ева Евдокия Елисей Ефим Захар Злата Ильдар Ильяс Инга Иннокентий Иосиф Камила Клавдия Клим Клара Лада Лаврентий Лев Лейла Леся Лиана Лилия Лия Лука Магомед Майя Макар Мария Марат Марк Мирон Мирослав Мирослава Мурат Нелли Ника Нонна Платон Прохор Рамиль Ренат Ринат Рената Родион Роза Розалия Ростислав Руслана Рустам Савелий Семён Семен Снежана Святослав Тигран Тихон Трофим Фаина Фарида Филипп Эдгар Элина Элла Эльдар Эмилия Эмма Эмиль Эрик Юлиана Юлиан Яна Ян Ярослав Јован Марко Јелена Марија Душан""".split()
# Also words: "Вера" faith, "Надежда" hope, "Любовь" love, "Роман" a novel. They need a last name beside them
_RU_WORD_TOO = re.compile(r"(?:Вер|Надежд|Любов|Роман|Милан|Побед|Петр|Марин|Валентин|Роз|Ник|Мирон|Лад|Ян|Лев|Льв|Марк|Лук|Ев|Клим|Ас|Ди?н|Ли|Майя|Май|Эрик|Захар|Влад|Макар|Давид|Платон|Лил|Лес|Злат)")
_RU_STEMS = sorted({re.sub(r"(?:ий|ій|ей|ай|ь|я|а|й)$", "", n) for n in _RU_GIVEN}, key=len, reverse=True)
_RU_CAP, _RU_LOW = "А-ЯЁІЇЄҐЂЈЉЊЋЏ", "а-яёіїєґђјљњћџ"
_CW = rf"[{_RU_CAP}][{_RU_LOW}'’]+(?:-[{_RU_CAP}][{_RU_LOW}]+)?"
_RU_FIRST = rf"(?:{'|'.join(_RU_STEMS)})(?:ий|ій|ия|ія|ию|ии|ием|ея|еем|ее|ей|ай|ею|ем|ом|ой|ою|ої|ью|ї|ь|я|а|й|у|ю|е|ы|и|і)?(?![{_RU_LOW}])"
_PATRONYMIC = rf"[{_RU_CAP}][{_RU_LOW}'’]{{2,}}(?:ович|евич|йович|ьич|ич|овн|евн|ичн|инічн|івн|ївн)(?:а|у|ем|ом|е|ы|ой|ою|и|і)?(?![{_RU_LOW}])"
_RU_LAST = rf"[{_RU_CAP}][{_RU_LOW}'’]{{2,}}(?:-[{_RU_CAP}][{_RU_LOW}]+)?(?:ов|ев|ёв|ин|ын|ск|цк|ськ|цьк|енко|ко|чук|юк|ук|як|ян|дзе|швили|ић|ец|ой|ых)(?:ий|ій|ая|а|у|ым|ом|ой|ого|ому|ую|им|ої)?(?![{_RU_LOW}])"
_CYRILLIC = [re.compile(rf"(?<!\w){p}(?!\w)") for p in (
    rf"(?:{_CW}[ ])?{_CW}[ ]{_PATRONYMIC}(?:[ ]{_RU_LAST})?", rf"{_RU_FIRST}[ ]{_RU_LAST}", rf"{_RU_LAST}[ ]{_RU_FIRST}", rf"{_RU_LAST}[ ]?[{_RU_CAP}]\.[ ]?[{_RU_CAP}]\.?", rf"[{_RU_CAP}]\.[ ]?(?:[{_RU_CAP}]\.[ ]?)?{_RU_LAST}")]
_RU_TITLED = re.compile(rf"\b(?:[Гг]-н|[Гг]-жа|[Гг]осподин|[Гг]оспожа|[Уу]важаем(?:ый|ая)|[Дд]орог(?:ой|ая)|[Кк]лиент(?:ка)?|[Пп]ациент(?:ка)?|[Сс]отрудни(?:к|ца)|[Дд]октор|[Вв]рач|[Пп]ан|[Пп]ані|[Шш]ановн(?:ий|а)|[Мм]еня зовут|[Мм]ене звати|[Пп]одписал[аи]?|[Гг]осподар) (?P<name>{_CW}(?: {_CW}){{0,2}})(?!\w)")
_RU_ALONE = re.compile(rf"(?<!\w){_RU_FIRST}")

# --- Arabic ---------------------------------------------------------------------------------

_AR_GIVEN = set("""محمد محمود أحمد احمد مصطفى علي عمر عثمان خالد سعود فهد فيصل سلطان سلمان عبدالله عبدالرحمن عبدالعزيز إبراهيم ابراهيم إسماعيل اسماعيل يوسف يعقوب موسى عيسى داود سليمان حسن حسين حمزة طارق طلال بندر تركي نايف ناصر منصور ماجد مازن وليد هاني هشام سامي سمير رامي زياد ياسر ياسين كمال جمال بلال أنس انس أيمن ايمن أسامة اسامة عادل
    عماد عمار نبيل نادر رائد رشيد راشد صالح صلاح ضياء غسان فادي فارس قاسم لؤي مروان معاذ معتز مهند وائل وسيم بسام باسم جابر جاسم حاتم حازم حامد رياض زكريا زيد سعد سعيد شادي عباس عدنان عصام كريم فاطمة عائشة خديجة مريم زينب نورة نورا نور سارة سلمى ليلى لينا لمى منى مها هدى هند هناء هالة دينا دانا رنا رانيا ريم رشا رغد سعاد سميرة سمية
    شيماء عبير غادة كوثر لطيفة ملك نادية نجلاء نسرين نوال وفاء ياسمين حنان حصة جميلة بشرى بسمة أسماء اسماء أميرة اميرة إيمان ايمان آمنة رقية روان شهد جواهر موضي نوف العنود أروى إسراء رؤى
    عزيز صدام صدّام فاتح ساطع راجح نزار منتصر ظافر زهير زاهر سيف سامر سليم صقر ضاري طه عاصم عامر عباد عبدالملك عبدالكريم عبدالرحيم عبداللطيف عبدالمجيد عبدالحميد عبدالوهاب عبدالناصر عبدالقادر عبدالإله عزام غازي غانم فؤاد فواز فوزي قصي قيس كامل لطفي مؤيد مالك مبارك متعب مجدي محسن محيي مراد مشاري مشعل مصعب معن مقرن ممدوح منذر منير مهدي ناجي نواف هادي هيثم وديع وجدي وسام
    يحيى يزيد يونس أديب أسعد أشرف أكرم أمجد أمين أنور إدريس إلياس إياد بدر بشار بشير بكر تامر توفيق ثامر جعفر جلال جواد حبيب حسام حسني حكيم حمد حمدان خليفة خليل داني درويش ذياب رأفت رؤوف رافع ربيع رجب رضا رفيق رمزي رمضان آية ابتسام ابتهال أحلام إلهام أمل أماني أميمة بتول تغريد ثريا جمانة جنى حليمة حنين خلود دلال رباب رحاب رزان رنيم روعة رويدا زكية ساجدة سحر سلوى سناء سندس سهام سهى شذى شروق صفاء
    صفية عفاف علياء فدوى فريدة فيروز لبنى لمياء لين مايا مديحة مروة ميساء ميسون نجوى ندى نهى نهلة نوره هيا هيفاء وداد وجدان يسرى
    آدم أيهم أيوب إيهاب إيهام باسل براء برهان تيسير جهاد جورج حذيفة حسان حمود حميد حيدر خلدون دانيال رعد رمزي ريان زين سراج سفيان سنان شاكر شريف شكري شهاب صبحي صبري طالب طاهر طلحة عارف عاطف عبدالباسط عبدالحكيم عبدالحليم عبدالرؤوف عبدالرزاق عبدالسلام عبدالغني عبدالفتاح عبدالمنعم عبيد عبيدة عدي عرفات عقيل علاء عمرو عوض فايز فرج فرحان فريد فهمي قتيبة كاظم كرم كنان لقمان ليث ماهر مثنى محفوظ مروان مسعود مشهور معمر مفلح مهند ميخائيل نديم نذير نصر نعيم نوح هارون هشام همام وهيب ياقوت يعرب
    أروى أسيل أفنان ألاء آلاء أماني إنعام باسمة بدرية بيان تسنيم تماضر تهاني جودي جيهان حياة خولة دارين دعاء دنيا رانية رهف ريما ريناد زهراء زهرة زينة ساره سالي سلام سلافة سوسن سيرين شادية شيرين صابرين ضحى عايدة عهود غدير غزل غيداء فاتن فاديا فايزة فرح فوزية كارمن لارا لجين لطفية ماجدة ماريا مرام مريام ملاك منال منيرة مها ميرنا ناديا نانسي نبيلة نجاة نوران هاجر هبة هيام وسن وعد يارا يمنى""".split())
_AR_WORD_TOO = set("علي كريم سعيد صالح جمال كمال نور ملك منى بسمة بشرى جميلة وفاء حنان شهد عادل راشد نادر ناصر لطيفة أميرة إيمان رياض عباس أسماء اسماء حسن فارس قاسم سعد منصور ماجد جواهر ضياء صلاح هند أيمن ايمن آمنة حصة باسم رائد زياد وسيم حازم حاتم شادي ريم مها هدى عبير سلطان عزيز فاتح سليم سيف عامر كامل مالك مبارك محسن منير هادي أمين أنور أسعد بدر بكر جلال جواد حبيب حكيم خليفة خليل رجب رضا رفيق رمضان ربيع آية أحلام إلهام أمل حليمة خلود دلال زكية سحر سناء سهام شروق صفاء وداد يسرى لين هيا ندى غازي غانم صقر منذر مراد يزيد ساطع معمر رامي فريدة رحاب وعد طالب طاهر شريف شاكر حميد فريد كرم ماهر مسعود مشهور محفوظ نصر نوح عوض فرج جهاد براء برهان سلام حياة دعاء دنيا زهرة زين زينة بيان فرح غزل ملاك هبة وعد ضحى عهود سراج شهاب طاهر رعد باسل ليث عقيل تهاني إنعام نجاة أماني ريان عارف عاطف همام ضحى علاء مرام منال".split())
_AW = r"[\u0620-\u064a\u064b-\u0655\u0670-\u06d3]+"
_AR_TITLED = re.compile(rf"(?<![{_ARAB}])(?:السيدة?|الآنسة|الدكتورة?|دكتورة?|د\.|الأستاذة?|أستاذة?|أ\.|المهندسة?|م\.|الشيخ|المحامي|اسمي|يدعى|أخي|أختي|زوجي|زوجتي|ابني|ابنتي|عزيزي|عزيزتي) (?P<name>{_AW}(?: {_AW}){{0,5}})")
_AR_SEQUENCE = re.compile(rf"(?<![{_ARAB}]){_AW}(?: {_AW}){{0,30}}")
_AR_JOINS = {"بن", "ابن", "بنت", "أبو", "ابو", "أبي", "أم", "آل", "عبد", "بو"}
_AR_PEOPLE = set("أنا اسمي زوجها زوجته زوجتي زوجي ابنها ابنه ابنته ابنتها أخوه أخته شقيقه صديقي زميلي جاري السيد السيدة الدكتور الدكتورة الأستاذ المهندس المحامي القاضي".split())
_AR_STOP = set("""في من على إلى الى عن مع هذا هذه ذلك التي الذي أن إن كان كانت قد تم لم لن لا ما هو هي وأريد وأنا وهو وهي أمس اليوم غدا بخصوص بشأن حول بعد قبل عند منذ حتى ثم أو لقد حيث بسبب يريد يرغب طلب اتصل وصل قال قالت ذهب يسكن يعمل تعمل يعيش تعيش كل بعض غير بين خلال ولكن لكن وصلت اتصلت أرسل أرسلت وقع وقعت دفع دفعت أريد الطلب العنوان الرقم الهاتف رقم هاتف عنوان
    البريد العمر الفاتورة الشركة المدينة الملك الأمير شارع طريق حي مدينة مبنى شقة بالأمس صباح مساء الآن""".split())

# --- Thai, Greek, Hebrew, Hindi -------------------------------------------------------------

_TW = r"[\u0e01-\u0e3a\u0e40-\u0e4e]"
_TH_GIVEN = ("สมชาย|สมหญิง|สมศักดิ์|สมพร|สมบัติ|สมปอง|สมเกียรติ|สมจิตร|สมใจ|ประเสริฐ|ประยุทธ์|ประสิทธิ์|ประภา|วิชัย|วิไล|วีระ|วีรพล|วรรณา|วรพจน์|สุดา|สุชาติ|สุรชัย|สุนีย์|สุวรรณ|สุภาพร|สุทธิ|สุพจน์|สุมาลี|นภา|นิภา|นันทนา|นัฐพล|ณัฐพล|ณัฐ|ณัฐวุฒิ|ธนพล|ธนา|ธีรพงษ์|ธงชัย|อรุณี|อรุณ|อนุชา|อนันต์|อภิชาติ|อัญชลี|อารี|"
             "กิตติ|กิตติพงษ์|กมล|กนกวรรณ|กาญจนา|จิราพร|จันทร์เพ็ญ|ชัยวัฒน์|ชาญ|ชลธิชา|ดวงใจ|ทองดี|บุญมี|บุญชู|ปราณี|ปรีชา|พงษ์ศักดิ์|พิชัย|พิมพ์ชนก|พรทิพย์|พัชรี|ภัทร|มานะ|มานพ|มาลี|รัตนา|ลัดดา|วันเพ็ญ|ศิริพร|ศักดิ์ชัย|สายฝน|เกรียงไกร|เอกชัย")
_TH_TITLED = re.compile(rf"(?<!{_TW})(?P<name>(?:นางสาว|นาย|นาง|น\.ส\.|ด\.ช\.|ด\.ญ\.|ดร\.|นพ\.|พญ\.)[ ]?{_TW}{{2,20}}(?: {_TW}{{2,20}})?)")
_TH_NAME = re.compile(rf"(?:(?<!{_TW})|(?<=คุณ)|(?<=ชื่อ)|(?<=นาย)|(?<=นาง)|(?<=ลูกค้า))(?P<name>(?:{_TH_GIVEN})(?: {_TW}{{2,20}})?)(?!{_TW})")
_TH_AFTER_LABEL = re.compile(rf"(?:ชื่อ|คุณ|ลูกค้าชื่อ) ?(?P<name>{_TW}{{2,14}} {_TW}{{3,18}})(?= )")
_GCAP, _GLOW = "Α-ΩΆΈΉΊΌΎΏ", "α-ωάέήίόύώϊϋΐΰς"
_GREEK_NAME = re.compile(rf"(?<!\w)(?:[{_GCAP}][{_GLOW}]+ ){{1,2}}[{_GCAP}][{_GLOW}]*(?:πουλος|πούλου|ίδης|ίδη|ιδης|άδης|άδη|άκης|άκη|έλης|έας|ίου|άου|ου|ος|ης|ας)(?!\w)")
_HEB_GIVEN = "יוסי|יוסף|דוד|משה|אברהם|יצחק|יעקב|שרה|רחל|רבקה|לאה|מיכל|מיכאל|דניאל|אורי|נועם|איתי|עומר|תמר|נועה|יעל|רונית|אבי|אלי|חיים|שלמה|רות|מרים|גיל|רון|עידו|שירה|מאיה|אסתר|חנה|בנימין|יונתן|גדעון"
_HEB_NAME = re.compile(rf"(?<![{_HEB}])(?:{_HEB_GIVEN}) [{_HEB}]{{2,12}}(?![{_HEB}])")
_HI_GIVEN = "राजेश|राकेश|रमेश|सुरेश|महेश|दिनेश|अमित|अनिल|सुनील|संजय|विजय|अजय|राहुल|रोहित|मोहन|सोहन|राम|श्याम|कृष्ण|प्रिया|पूजा|नेहा|सुनीता|अनीता|कविता|सीता|गीता|रीता|मीना|आशा|उषा|रेखा|दीपक|मनोज|विकास|अरुण|वरुण|अंजलि|स्वाति|ज्योति|रवि|नितिन|सचिन"
_HI_NAME = re.compile(rf"(?<![{_DEVA}])(?:{_HI_GIVEN}) (?:शर्मा|वर्मा|गुप्ता|कुमारी|कुमार|सिंह|यादव|पटेल|मिश्रा|पांडे|जोशी|अग्रवाल|खान|चौधरी|देवी|नायर|रेड्डी|राव|मेहता|शाह|त्रिपाठी|तिवारी|चौहान|ठाकुर|जैन|दास)(?![{_DEVA}])")

# --- Addresses ------------------------------------------------------------------------------

_D = r"[\d一二三四五六七八九十百]"
_ZC = rf"[{_HAN}]"
_ZH_ADDRESS = re.compile(
    rf"(?:(?<!\d)\d{{3,6}}[ ]?(?={_ZC}{{2,3}}(?:市|縣|县|省)))?(?:(?:中国|中國|台灣|台湾)[ ,]?)?(?:{_ZC}{{1,7}}?(?:特别行政区|自治区|自治州|省|市|区|區|县|縣|镇|鎮|乡|鄉|街道|新区|九龍|九龙|新界|港岛|村)[ ,]?){{0,5}}"
    rf"{_ZC}{{1,10}}?(?:大道|大街|路|街|道|巷|弄|胡同|里)(?:{_ZC}{{0,3}}段)?[ ,]?{_D}+(?:[\-之]\d+)?[ ]?(?:号院|號|号|弄|巷)(?:[ ]?{_D}+(?:[\-之]\d+)?[ ]?(?:弄|(?:號|号)(?![楼樓院])))*"
    rf"(?:[ ,]?(?:[{_HAN}A-Za-z]{{0,10}}?(?:大厦|大廈|小区|花园|花園|广场|廣場|中心|公寓|苑|城|大樓|大楼|园区|園區))?[ ,]?(?:[A-Za-z][ ]?(?:座|栋|棟|区|區|室|幢)(?![{_HAN}]{{2}}(?<![室层層楼樓]))|[A-Za-z]?[ ]?{_D}+(?:[\-之]\d+)?[ ]?[A-Z]?[ ]?(?:号楼|栋|棟|幢|座|单元|單元|楼|樓|层|層|室|房|号|號|户)?(?:之\d+)?))*")
_ZH_REGION = re.compile(rf"(?:中国|中國)?(?:{_ZC}{{2,3}}(?:省|自治区))?{_ZC}{{2,4}}市{_ZC}{{1,4}}(?:区|區|县|縣)(?:{_ZC}{{1,6}}(?:街道|镇|鎮|乡|路|街))?")
_KO_REGION = re.compile(rf"(?:서울특별시|서울시|서울|[{_HANGUL}]{{2}}광역시|세종특별자치시|[{_HANGUL}]{{2,4}}도)[ ](?:[{_HANGUL}]{{1,5}}(?:시|군|구)[ ]){{1,2}}[{_HANGUL}\d]{{1,6}}(?:동|읍|면|로|길)(?:[ ][{_HANGUL}]{{2,10}}[ ]?(?:아파트|빌라|빌딩|타워|오피스텔))?(?:[ ]\d{{1,4}}(?:동|호|층)){{0,3}}")
_JA_ADDRESS = re.compile(
    rf"(?:〒?\d{{3}}-\d{{4}}[ ]?)?(?:東京都|北海道|(?:京都|大阪)府|{_ZC}{{2,3}}県)[ ]?(?:[{_HAN}{_KANA}]{{1,8}}?(?:市|区|郡|町|村)){{0,4}}[{_HAN}{_KANA}]{{0,10}}?(?:\d+|[一二三四五六七八九十]+(?=丁目|番|条))"
    rf"(?:丁目|番地|番|号|条[東西南北]?|[\-−ー]|[東西南北]|\d+)*(?:[ ]?[{_KANA}{_HAN}A-Za-z]{{2,14}}[ ]?\d{{1,4}}(?:号室|階|号|F)?|[ ]?\d{{1,4}}(?:号室|階))?")
_JA_POSTCODE = re.compile(r"〒[ ]?\d{3}-?\d{4}")
_KO_ADDRESS = re.compile(
    rf"(?:\(?\d{{5}}\)?[ ])?(?:(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충청[남북]|충[남북]|전라[남북]|전[남북]|경상[남북]|경[남북]|제주)(?:특별자치시|특별자치도|특별시|광역시|시|도)?[ ])?(?:[{_HANGUL}]{{1,5}}(?:시|군|구|읍|면)[ ]){{0,3}}"
    rf"(?!대로)[{_HANGUL}\d]{{1,9}}(?:대로|(?<!으)(?<!과)로|길|(?<=[{_HANGUL}]{{2}})(?:동|리|(?<=\d)가))[ ]?\d{{1,4}}(?!,\d{{3}}|일|\.\d|%|개|회|명|원)(?:번?길[ ]?\d{{1,4}})?(?:-\d{{1,4}})?(?:번지)?(?:[ ,]{{1,2}}(?:[{_HANGUL}]{{2,10}}(?:아파트|빌딩|빌라|타워|오피스텔|센터|본사|푸르지오|자이|래미안)\d?|(?:아파트|빌라|빌딩|[{_HANGUL}]{{2,8}}[ ]아파트)(?=[ ]\d)|[{_HANGUL}]{{2,10}}[ ]?(?:본사|사옥|지사|캠퍼스)|[{_HANGUL}]{{2,4}}동(?=[ ,]|$)|\d{{1,4}}(?:동|호|층)|지하[ ]?\d층?))*(?!\d)")
_RU_STREET = (r"(?:[Уу]л\.|[Уу]лица|[Вв]ул\.|[Вв]улиця|[Пп]р\.|[Пп]р-т\.?|[Пп]росп\.|[Пп]роспект|[Пп]ер\.|[Пп]ереулок|[Пп]ров\.|[Нн]аб\.|[Нн]абережная|[Бб]-р|[Бб]ул\.|[Бб]ульвар|[Шш]\.|[Шш]оссе|[Пп]л\.|[Пп]лощадь|[Пп]р-д|[Пп]роезд|[Мм]кр\.?|[Тт]упик)")
_RU_TAIL = (r"(?:,?[ ](?:(?:[Дд]ом|[Дд]\.|[Бб]уд\.|[Бб]удинок)[ ]?)?\d{1,4}[А-Яа-яA-Za-z]?(?:/\d{1,4})?(?!\w)|,?[ ](?:корпус|корп\.|к\.|стр\.|строение|литера|лит\.|подъезд|под\.|этаж|эт\.|кв\.|квартира|оф\.|офис|комн\.)[ ]?[\dА-Яа-я]{1,5}(?!\w))")
_RU_TOWN = rf"(?:(?:г\.|город|м\.|місто|с\.|село|пос\.|пгт|д\.)[ ]?{_CW}|{_CW}(?:-[а-я]+)?(?:-{_CW})?(?:[ ](?:область|обл\.|край|район|р-н))?)"
_RU_ADDRESS = re.compile(rf"(?<!\w)(?:\d{{5,6}},?[ ])?(?:{_RU_TOWN},[ ]){{0,4}}(?:{_RU_STREET}[ ]?(?:\d{{1,3}}(?:-[а-я]+)?[ ])?{_CW}(?:[ ](?:{_CW}|проспект|шоссе|бульвар|переулок|[а-я]+(?:ого|ой|ых))){{0,2}}|(?:{_CW}[ ]){{1,2}}{_RU_STREET}){_RU_TAIL}{{0,6}}(?:,[ ](?:БЦ|ТЦ|бизнес-центр|БЦ[ ])[ ]?[«\"]?[\w \-]{{2,24}}[»\"]?)?{_RU_TAIL}{{0,3}}(?:,[ ](?:{_RU_TOWN}|\d{{5,6}}|(?:Россия|Украина|Україна|Беларусь|Казахстан)))*")
_AR_PLACE = r"(?:شارع|طريق|حي|مدينة|مبنى|عمارة|بناية|برج|شقة|الشقة|الطابق|الدور|منطقة|محافظة|قرية|مجمع|فيلا|منزل رقم|ص\.ب\.?|صندوق بريد|ميدان|كورنيش|ضاحية)"
_ADIGIT = r"[\d\u0660-\u0669\u06f0-\u06f9]"
_AR_PART = rf"{_AR_PLACE}[ ]?(?:رقم )?(?:{_ADIGIT}{{1,6}}|{_AW}(?:[ ](?!(?:و|في|على|من|إلى|قبل|بعد|يوم|أمس)\b){_AW}){{0,3}}(?:[ ]{_ADIGIT}{{1,6}})?)"
_AR_SEP = r"(?:[ ]?[،,\-–][ ]?|[ ](?=" + _AR_PLACE + r"))"
_AR_ADDRESS = re.compile(rf"(?<![{_ARAB}])(?:{_ADIGIT}{{1,5}}[ ])?{_AR_PART}(?:{_AR_SEP}(?:{_AR_PART}|(?:ال{_AW}|دبي|جدة|مكة|أبوظبي|أبو ظبي|الشارقة|عمّان|عمان|بيروت|دمشق|بغداد|تونس|مصر|وسط البلد)(?:[ ](?:ال{_AW}))?(?:[ ]{_ADIGIT}{{1,6}})?|{_ADIGIT}{{4,6}}))+")
_TH_MARK = r"(?:หมู่บ้าน|หมู่ที่|หมู่|ม\.|ซอย|ซ\.|ถนน|ถ\.|ตำบล|ต\.|แขวง|อำเภอ|อ\.|เขต|จังหวัด|จ\.|อาคาร|ชั้น)"
_TH_ADDRESS = re.compile(rf"(?:(?:บ้านเลขที่|เลขที่)[ ]?)?(?:\d{{1,4}}(?:/\d{{1,4}})?[ ])?(?:{_TH_MARK}[ ]?(?:{_TW}{{2,24}}|\d{{1,4}})(?:[ ]\d{{1,3}}(?![\d/]))?[ ,]{{0,2}}){{2,8}}(?:กรุงเทพ(?:มหานคร|ฯ)?\.?[ ]?|{_TW}{{3,18}}[ ](?=\d{{5}}))?(?:\d{{5}})?"
                         rf"|{_TH_MARK}[ ]?{_TW}{{2,24}}[ ,]{{1,2}}กรุงเทพ(?:มหานคร|ฯ)?(?:[ ]\d{{5}})?")
# A house number in front of a street: "31 شارع الورد، لوند، السويد"
_AR_HOUSE = re.compile(rf"(?<![{_ARAB}\d]){_ADIGIT}{{1,4}} (?:شارع|ش|طريق|نهج|زنقة) {_AW}(?: (?!(?:و|في|على|من|إلى|قبل|بعد|يوم)(?![{_ARAB}])){_AW}){{0,2}}(?:، {_AW}(?: {_AW})?(?=[،\n.\"]|$)){{0,3}}")
_AR_TOWN = re.compile(rf"(?<![{_ARAB}])(?:القاهرة|الجيزة|الإسكندرية|الرياض|جدة|الدمام|مكة|المدينة المنورة|دبي|أبوظبي|الشارقة|عمان|عمّان|إربد|بيروت|دمشق|حلب|بغداد|البصرة|الموصل|الكويت|الدوحة|المنامة|مسقط|تونس|صفاقس|الجزائر|وهران|الدار البيضاء|الرباط|مراكش|طرابلس|الخرطوم|صنعاء)(?:[ ]?[،,\-][ ]?(?!شارع|حي|طريق){_AW}(?: {_AW})?)?[ ]?[،,\-][ ]?(?=(?:{_ADIGIT}{{1,4}} )?(?:شارع|ش|طريق|حي|نهج|مبنى|عمارة|برج) )")
_PO_BOX = re.compile(r"(?<![A-Za-z])P\.?[ ]?O\.? Box(?: is| No\.?)? \d{2,6}")
_ADDRESSES = [_AR_HOUSE, _AR_TOWN, _PO_BOX, _ZH_ADDRESS, _ZH_REGION, _JA_ADDRESS, _JA_POSTCODE, _KO_ADDRESS, _KO_REGION, _RU_ADDRESS, _AR_ADDRESS, _TH_ADDRESS]
# "客户住在上海市...": the words in front are not part of the place
_LEAD = re.compile(rf"^.*?(?:没有住过|沒有住過|住过|住過|我住在|居住[於于在]|住在|位于|位於|地址[是为為]|为|為|是|送到|寄到|寄往|搬到|来自|在|到|至|は|が|に)(?=[{_HAN}])")

_WORK = re.compile(r"\b(?:Lead|Admin|Manager|Team|Services?|Engineer|Director|Officer|Support|Analyst|ID|Infrastructure|Security|Head|Developer|Designer|Department|Desk|Center|Centre|Operations?|Senior|Junior|Assistant|Specialist|Consultant|Coordinator|Agent|Nurse|Doctor|Registrar|Claims|Finance|Sales|Marketing|HR|IT|Product|Project|Chief|Vice|President|Employee|Customer|Client|Status|Priority)\b")
_LATIN_WORD = rf"[{_UP}][^\W\d_{_OTHER}]*(?:[\-'’][^\W\d_{_OTHER}]+)?"
_LATIN_NAME = rf"{_LATIN_WORD}(?:[ ](?:(?:al|el|bin|van|de)[ \-])?{_LATIN_WORD}){{1,3}}"
_OWN = rf"(?P<own>[{_OTHER}]+(?:[ ・·.\-][{_OTHER}]+){{0,4}})"
_LATIN_FIRST = re.compile(rf"(?<!\w)(?P<latin>{_LATIN_NAME})(?:[ ]?[(/|,\-–\[][ ]?|[ ]){_OWN}")
_LATIN_LAST = re.compile(rf"{_OWN}(?:[ ]?[(/|,\-–\[][ ]?|[ ])(?P<latin>{_LATIN_NAME})(?!\w)")


def in_another_script(text: str) -> bool:
    return bool(_ANY.search(text))


def _sentence(run: str) -> bool:
    """Too long for a name, or with the small words of a sentence."""
    if re.match(f"[{_HAN}{_KANA}]", run):
        return len(run) > 12 or len(run) > 3 and bool(re.search(r"[的了是在们请您吗吧]|です|ます|ました|して|ください|から|まで|[をはがにで](?=[\u3400-\u9fff])", run))
    if re.match(f"[{_HANGUL}]", run):
        return len(run) > 12 or bool(re.search(r"(?:니다|세요|하는|했다|해요|에서|으로)$", run.split()[-1]))
    if re.match(f"[{_THAI}]", run):
        return len(run) > 45
    words = run.split()
    if re.match(f"[{_ARAB}]", run):
        return len(words) > 6 or any(w in _AR_STOP for w in words)
    if re.match(f"[{_CYR}{_GREEK}]", run):
        return len(words) > 4 or any(w[0].islower() for w in words)
    return len(words) > 4


def _shaped_as_name(run: str) -> bool:
    """A short run by itself, in another writing system than the rest of the document."""
    run = run.strip(" .")
    if _HAN_NAME.fullmatch(run):
        known = run[:2] in _ZH_WORDS | _ZH_NOT or run in _ZH_WORDS or len(run) == 3 and run[2] in "区區县縣市镇鎮村路街省局厂廠店員员"
        return not known and (len(run) > 2 and run[0] not in _ZH_WEAK or zh_name(run) or len(run) == 4)
    if _JA_NAME.fullmatch(run) or _JA_KATAKANA.fullmatch(run):
        return True
    if m := _KO_NAME.fullmatch(run):
        return ko_name(m["name"]) and m["name"] not in _KO_WORDS and run not in _KO_WORDS and run[:2] not in {"고객", "주문", "이메", "전화", "안내", "서비", "한국", "정보"}
    if re.match(f"[{_ARAB}]", run):
        words = run.split()
        return 1 < len(words) < 7 and not any(w in _AR_STOP for w in words) and (any(w in _AR_GIVEN for w in words) or any(w in _AR_JOINS for w in words[:-1]))
    if re.match(f"[{_CYR}]", run):
        return any(p.fullmatch(run) for p in _CYRILLIC)
    return any(p.fullmatch(run) for p in (_TH_NAME, _TH_TITLED, _GREEK_NAME, _HEB_NAME, _HI_NAME))


def plain(word: str) -> str:
    return re.sub("[\u064b-\u0655\u0670]", "", word)


def _arabic_names(text: str) -> Iterator[Tuple[int, int]]:
    """The words after a title, and given names with the words that belong to them."""
    for m in _AR_TITLED.finditer(text):
        end = m.start("name")
        for w in list(re.finditer(_AW, m["name"]))[:5]:
            if w.group() in _AR_STOP or re.match(r"و(?:أ|ي|ت|ق)", w.group()):
                break
            end = m.start("name") + w.end()
        if end > m.start("name"):
            yield m.start("name"), end
    for m in _AR_SEQUENCE.finditer(text):
        words = [(w.group(), m.start() + w.start(), m.start() + w.end()) for w in re.finditer(_AW, m.group())]
        i = 0
        while i < len(words):
            word = words[i][0]
            compound = word in ("عبد", "أبو", "ابو", "أم") and i + 1 < len(words)
            if plain(word) not in _AR_GIVEN and not compound:
                i += 1
                continue
            j, parts = i + (2 if compound else 1), 1
            while j < len(words) and parts < 5:
                w = words[j][0]
                if w in _AR_JOINS and j + 1 < len(words):
                    j += 2
                elif plain(w) in _AR_GIVEN or re.fullmatch(r"ال\w{2,}ي", w) or parts > 1 and re.fullmatch(r"ال\w{3,}", w) and w not in _AR_STOP:
                    j += 1
                else:
                    break
                parts += 1
            told = i and words[i - 1][0] in _AR_PEOPLE
            after = text[words[j][2]:words[j][2] + 2] if j < len(words) else "-"
            if parts == 1 and not compound and (told or plain(word) not in _AR_WORD_TOO) and j < len(words) and words[j][0] not in _AR_STOP and (told or not after.strip(" ") or after[0] in "\n,،.;:)(\"" or re.fullmatch(r"ال\w{3,}", words[j][0])):
                j, parts = j + 1, 2
            if parts > 1 or word == "عبد" or compound and plain(words[i + 1][0]) in _AR_GIVEN or not compound and word not in _AR_WORD_TOO and len(word) > 2:
                yield words[i][1], words[j - 1][2]
            i = j


def _whole_value(text: str, label: "re.Match", run: str) -> bool:
    """What somebody says after "Customer:" goes on; a name ends the field."""
    after = text[label.end() + len(run):][:2]
    if re.search("(?:고객|환자|담당자|직원|학생|수신인|신청인|ग्राहक|रोगी|मरीज)[ ]$", label.group()) and not _shaped_as_name(run):
        return False
    return len(run) > 1 and (bool(re.search(r"(?i)name|名|이름|성명|имя|фио|اسم|नाम|ชื่อ", label.group())) or not re.match(r"[ ]?[,.!?。！？،]", after) or after[:2] == ", " and '"' in label.group())


def _in_fields(text: str) -> Iterator[Tuple[int, int]]:
    for m in _NAME_FIELD.finditer(text):
        if _THING_NAME.search(text[max(0, m.start() - 16):m.end()]):
            continue
        value = _VALUE.match(text, m.end())
        run = value.group().rstrip(" .'*") if value else ""
        own = _RUN.search(run)
        if own and re.search(r"\d", run) and len(own.group()) < len(run):
            continue  # a product: "Nordic 鱼油 200"
        if own and not _sentence(own.group()) and len(run) < 46 and not not_a_person(run) and not not_a_person(own.group()) and (
                _shaped_as_name(own.group()) or _whole_value(text, m, run)):
            yield m.end(), m.end() + len(run)


def _names(text: str, mixed: bool) -> Iterator[Tuple[int, int]]:
    yield from _in_fields(text)
    if mixed:
        for m in _RUN.finditer(text):
            run = m.group().rstrip(" .")
            if re.match(r"[\"']?[ ]?[:]", text[m.end():m.end() + 3]):
                continue
            greeted = _GREETS.search(text[max(0, m.start() - 24):m.start()]) and re.match(r"[ ]*(?:$|[,\n!])", text[m.end():m.end() + 6])
            if _shaped_as_name(run) or greeted and not _sentence(run):
                yield m.start(), m.start() + len(run)
    if re.search(f"[{_HAN}{_KANA}]", text):
        for pattern in (_ZH_SAID, _ZH_TITLED):
            for m in pattern.finditer(text):
                if m["name"][:2] not in _ZH_WORDS and m["name"] not in _ZH_WORDS and (len(m["name"]) > 1 or not re.search(f"{_ZC}$", text[:m.start("name")][-1:])):
                    yield m.span("name")
        for m in _JA_TITLED.finditer(text):
            yield m.span("name")
    if re.search(f"[{_HANGUL}]", text):
        for m in _KO_TITLED.finditer(text):
            if m["name"] not in _KO_WORDS and m["name"] not in ("고객", "선생", "손님", "주인", "여러분", "이용자"):
                yield m.span("name")
        for m in _KO_NAME.finditer(text):
            if m["name"] not in _KO_WORDS and _KO_BEFORE.search(text[max(0, m.start() - 8):m.start()]):
                yield m.span("name")
    if re.search(f"[{_CYR}]", text):
        for pattern in _CYRILLIC:
            for m in pattern.finditer(text):
                yield m.span()
        for m in _RU_TITLED.finditer(text):
            yield m.span("name")
        for m in _RU_ALONE.finditer(text):
            if not _RU_WORD_TOO.match(m.group()):
                yield m.span()
    if re.search(f"[{_ARAB}]", text):
        yield from _arabic_names(text)
    for pattern in (_TH_TITLED, _TH_NAME, _TH_AFTER_LABEL):
        for m in pattern.finditer(text):
            yield m.span("name")
    for pattern in (_GREEK_NAME, _HEB_NAME, _HI_NAME):
        for m in pattern.finditer(text):
            yield m.span()


_CHAT_NAME = re.compile(r"(?:昵称|昵稱|暱稱|暱称|网名|網名|微信名|微信号|微信號|微博名|用户名|使用者名稱|ニックネーム|ユーザー名|ハンドルネーム|닉네임|사용자명|대화명|아이디|[Нн]икнейм|[Нн]ик|[Лл]огин|اسم المستخدم|اسم_المستخدم|यूज़रनेम|यूजरनेम|उपयोगकर्ता नाम)(?:\"?[ ]?(?:[:是为為]|=)[ ]?[\"「『“]?|[「『“\"])(?P<v>[^\s\"「」『』“”,，;；|。()<>]{2,24})")
_EXTENSION = re.compile(r"(?:\+?\d[\d ()\-]{5,18}\d|(?<=[:：] )|(?<=[:：]))[ ,]{0,2}\(?(?:转|轉|分机|分機|內線|内线|内線|내선|доб\.?|вн\.|تحويلة|داخلي|एक्सटेंशन|एक्स\.|ext\.?)[ :：]{0,2}(?:号|號)?\d{2,6}\)?")


_NETWORK = re.compile(
    r"(?:(?<![A-Za-z])(?i:line|ig|instagram|wechat|weibo|telegram|tiktok|twitter|kakao(?:talk)?|snapchat)|微信|微博|抖音|小红书|小紅書|推特|脸书|臉書|ツイッター|インスタ(?:グラム)?|ライン|인스타(?:그램)?|트위터|카카오톡|카톡|텔레그램|페이스북|"
    r"[إا]نستغرام|[إا]نستجرام|تويتر|تلغرام|تيليجرام|سناب ?شات|इंस्टाग्राम|टेलीग्राम|ट्विटर|[Ии]нстаграм[а-я]{0,2}|[Тт]елеграм[а-я]{0,2}|[Вв]контакте|[Тт]виттер[а-я]{0,2})"
    r"[ ]?(?:号|號|帳號|帐号|账号|賬號|ID|アカウント|아이디|계정|حساب|аккаунт)?(?:[ ]?[:=是为為は]?[ ]?@?)(?P<v>[A-Za-z][A-Za-z0-9]*(?:[._\-]?[A-Za-z0-9]+){1,6})(?![\w@])")


def _chat_names(text: str) -> Iterator[Tuple[int, int]]:
    for m in _NETWORK.finditer(text):
        if re.search(r"[\d_]|[a-z][.\-][a-z]", m["v"]) and len(m["v"]) > 4 and not re.search(r"\.(?:com|net|org|io|cn|jp|kr|ru)\b", m["v"]):
            yield m.span("v")
    for m in re.finditer(rf"(?:별명[은이:]?|닉네임[은이]?)[ ](?P<v>[{_HANGUL}]{{2,8}}?)(?=이?예요|이에요|입니다|이고|[,.\n]|$)", text):
        yield m.span("v")
    for m in _CHAT_NAME.finditer(text):
        if not not_a_person(m["v"]):
            yield m.span("v")


def _extensions(text: str) -> Iterator[Tuple[int, int]]:
    for m in _EXTENSION.finditer(text):
        yield m.span()
    for m in re.finditer(r"(?<![\w.])8[ ]?\(\d{3,5}\)[ ]?\d{2,3}[\- ]\d{2}[\- ]\d{2}(?!\d)|(?<=[ ])ext\.[ ]?\d{3,5}(?!\d)|(?:分机|分機|內線|内线|내선)[ ]?\d{3,5}(?!\d)|(?<![\d(])\(0\d{1,3}\)[ ]?\d{3,4}[\- ]?\d{4}(?!\d)|(?<![\d\-])1[5-9]\d{2}-(?!19|20)\d{4}(?![\d\-])", text):
        yield m.span()


_PASSWORD = re.compile(r"(?:密码|密碼|口令|パスワード|비밀번호|패스워드|[Пп]ароль|كلمة المرور|كلمة السر|كلمة_المرور|पासवर्ड)\"?(?:[ ]?[:=是为為は는은][ ]?|[ ])[\"「『'(]?(?P<v>(?=[!-~]{0,30}\d)(?=[!-~]{0,30}[A-Za-z])[!-~]{6,40}?)(?=[\s\"'」』),，。;；]|[.]?$)")


def _passwords(text: str) -> Iterator[Tuple[int, int]]:
    for m in _PASSWORD.finditer(text):
        yield m.span("v")


# An office in India, written in English inside a Hindi document; the six digits of the PIN code end it
_INDIAN = re.compile(r"(?m)(?:^|(?<=[:] ))(?=[^\n]{0,90}\d)(?:(?:Building|Tower|Block|Plot|Floor|Flat|House|Shop|Office|Conference Hall|Sector|Unit)\b[^\n:|]{2,110}(?:\n[A-Z][^\n:|]{2,50})??)[ ,\-][1-9]\d{5}$")


def _addresses(text: str) -> Iterator[Tuple[int, int]]:
    for m in _ADDRESS_FIELD.finditer(text):
        value = _ADDRESS_VALUE.match(text, m.end())
        if not value or not _ANY.search(value.group()) and not (_ANY.search(m.group()) and re.search(r"[^\W\d_]{3}.*\d|\d.*[^\W\d_]{3}", value.group()) and "@" not in value.group() and "://" not in value.group()) or re.match(r"(?:同上|上記と同じ|위와 같음|То же|Тот же|نفس|उपरोक्त|वही)", value.group()):
            continue
        plain = not re.search(r"\d|[\u0660-\u0669]", value.group()) and (re.search(r"[的了请您]|です|ます|니다|세요", value.group()) or len(value.group().split()) > 8)
        if not plain:
            run = re.split(r"[。]|, ?[^\W\d_]{2,8}[:]" + ("" if "(" in value.group() else r"|\)"), value.group())[0]
            yield m.end(), m.end() + len(run.rstrip(" .,'*"))
    for pattern in _ADDRESSES:
        for m in pattern.finditer(text):
            lead = _LEAD.match(m.group())
            start = m.start() + (lead.end() if lead else 0)
            end = m.start() + len(m.group().rstrip(" ,،"))
            if end > start:
                yield start, end


def other_scripts(text: str, people: Iterable[Tuple[int, int]] = ()) -> List[Match]:
    """`people` are the names found so far, as start and end."""
    if not _ANY.search(text):
        return []
    mixed = 2 * len(re.findall(r"[A-Za-z]", text)) >= len(re.findall(f"[{_OTHER}]", text))
    names: Set[Tuple[int, int]] = {(a, b) for a, b in _names(text, mixed) if b > a and not not_a_person(text[a:b])} | names_in(text, _JA_LAST)
    names |= set(called_by_name(text, f"[{_KO_FIRST}][{_KO_SECOND}]", _KO_NOT | _KO_WORDS, _ZH_GIVEN | _ZH_SURE, _ZH_NOT | _ZH_WORDS, _AR_GIVEN, get_names_database().is_first_name))
    known = sorted({*people, *names})
    # "Wang Yalin (王雅琳)": either one vouches for the other
    for pattern in (_LATIN_FIRST, _LATIN_LAST):
        for m in pattern.finditer(text):
            run, (a, b) = m["own"], m.span("latin")
            if _sentence(run) or len(run) > 40 or not re.search(r"[(/|\[]", text[m.start():m.end()]) and not _shaped_as_name(run):
                continue
            if any(x < b and a < y for x, y in known) and run[:2] not in _ZH_WORDS and run not in _KO_WORDS:
                names.add(m.span("own"))
            elif m.span("own") in names and not _WORK.search(m["latin"]):
                names.add((a, b))
    result = {Match(a, b, "PERSON", 0.85, "other_script") for a, b in names} | {Match(a, b, "LOCATION", 0.9, "whole_address") for a, b in _addresses(text)}
    result |= {Match(a, b, "DATE_TIME", 0.9, "birth_date") for a, b in birth_dates(text)}
    result |= {Match(a, b, "USERNAME", 0.9, "chat_name") for a, b in _chat_names(text)} | {Match(a, b, "PHONE_NUMBER", 0.9, "with_extension") for a, b in _extensions(text)}
    result |= {Match(a, b, "CREDENTIAL", 0.9, "password") for a, b in _passwords(text)}
    if re.search("[\u0904-\u0939]", text):
        result |= {Match(*m.span(), "LOCATION", 0.9, "whole_address") for m in _INDIAN.finditer(text)}
    # Every later mention, also without the space
    for value in {text[a:b] for a, b in names if _ANY.search(text[a:b])}:
        parts = [w for w in re.split(r"[ ・·]+", value) if w]
        if len(value) > 2 and text.count(parts[0]) > 1:
            edge = "" if re.match(f"[{_HAN}{_KANA}{_HANGUL}{_THAI}]", value) else r"\b"
            for m in re.finditer(edge + r"[ ・·]?".join(map(re.escape, parts)) + edge, text):
                result.add(Match(m.start(), m.end(), "PERSON", 0.85, "other_script"))
    for a, b in names:
        value = text[a:b]
        # An Arabic family name by itself
        last = re.search(rf"[ ](ال{_AW})$", value)
        if last and len(last[1]) > 4 and last[1] not in _AR_STOP | {"الشهري"}:
            result |= {Match(m.start(), m.end(), "PERSON", 0.8, "other_script") for m in re.finditer(rf"(?<![{_ARAB}]){last[1]}(?![{_ARAB}])", text)}
        given = value[1:] if re.fullmatch(f"[{_HAN}]{{3}}|[{_HANGUL}]{{3}}", value) else value if re.fullmatch(f"[{_HANGUL}]{{2}}", value) else ""
        if given and given not in _ZH_WORDS | _KO_WORDS and (text.count(given) > text.count(value) or len(value) == 2):
            ends = f"(?:이|아|야|은|는|가|를|을|의|에게|이는|이가|랑|이랑)?(?![{_HANGUL}])" if re.match(f"[{_HANGUL}]", given) else f"(?![{_HAN}])"
            for m in re.finditer(f"(?<![{_HAN}{_HANGUL}])(?P<g>{given}){ends}", text):
                result.add(Match(*m.span("g"), "PERSON", 0.8, "other_script"))
    return sorted(result)
