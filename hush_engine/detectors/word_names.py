"""People whose names are also ordinary words: Grace, Hope, Mark, Baker, Young, Price, Banks.

The word alone says nothing, so the words around it decide: a title, a label, a greeting, a second
name next to it, a column of names, "asked Hope to", "Price said". Once a word is proven to be a name,
every other mention with a capital is hidden too, unless it is clearly used as a word there:
"May 2026", "Will you", "Mark the box", "Price: 20", "Young people".
"""

import re
from functools import lru_cache
from typing import Dict, Iterable, Iterator, List, Set, Tuple

from hush_engine.data.names_database import get_names_database

from .name_evidence import _ordinary_words, _unusual, _words_in_lower_case, work_words
from .structured import Match

# First names that are also words, put together from word fields, not from any data
_FIRST = frozenset((
    # virtues and wishes
    "grace hope faith joy charity patience prudence constance honor honour mercy verity amity felicity harmony destiny trinity serenity clemency temperance justice chance "
    "blessing precious treasure promise unity liberty noble earnest true merit journey haven heaven divine genesis bliss comfort "
    # flowers, trees, spices, stones
    "rose lily daisy violet ivy iris olive holly heather hazel willow laurel jasmine poppy fern flora clover primrose marigold dahlia camellia magnolia petunia rosemary basil sage "
    "ginger saffron juniper rowan ash aspen cedar linden myrtle olive bryony cherry clementine plum amber ruby pearl crystal jade opal garnet coral jet diamond emerald sapphire topaz "
    "gemma beryl sterling flint slate "
    # seasons, months, sky and land
    "may june april august autumn summer winter spring dawn eve sky skye star stella sunny stormy rain misty gale dusty rusty sandy river brook lake forest heath cliff dale glen "
    "glenn vale ridge lane wade ford bay savannah sierra "
    # trades, ranks and things that are given names too
    "hunter mason carter cooper tanner parker porter archer fisher tyler taylor tucker sawyer chandler spencer marshall dean earl duke king prince major baron royal judge ace "
    "angel christian bishop deacon miles pierce lance blaze chase chip buck colt drake fox wolf robin jay wren birdie phoenix raven leo lark buddy sonny junior "
    # short forms and verbs
    "will mark bill rob pat sue drew jack nick gene guy art frank grant peg dot penny rich curt hank skip rod ray gus bud chuck don buster max tad tab ken bea bee nell kit "
    "reed miller wally patty carol melody aria cadence harper piper viola gloria victor earl red dash finch ryder gray grey blue scarlet sienna ebony ivory olive clay woody "
    "bonnie jolly merry gay happy").split())
# Last names that are also words
_LAST = frozenset((
    # trades and ranks
    "baker cook butcher brewer farmer gardener shepherd fisher hunter archer bowman carpenter mason miller potter smith taylor tailor turner walker weaver wheeler wright sawyer slater "
    "thatcher tanner barber butler carter carver chandler clerk cooper cutler draper driver dyer fowler fuller glover harper hooper joiner marshall mercer painter parker piper plumber "
    "porter ranger reader roper sadler sailor sargent saddler singer skinner spicer squire steward stringer tyler waller webber king prince duke earl baron bishop pope abbott abbot dean "
    "deacon priest monk nunn judge knight major constable page chancellor proctor forester fletcher sheriff messenger spinner tinker tucker walkers "
    # land, water, places and buildings
    "hill hills field fields wood woods forest lake rivers river brook brooks bush marsh moss moor moore meadows meadow heath dale glen glenn cliff stone stones rock sands banks "
    "bank shore ford bridge bridges wells pool pond waters park parks garden orchard grove groves hedge lane street road gates gate church temple castle house hall chapel cross abbey "
    "towers tower mills mill barnes barn kirk west north south east england holland poole fountain island highland rowland lowe ridge valley holt croft garth green mount "
    # plants, food and animals
    "reed rice bean beans berry cherry pepper salt root roots rose flowers flower branch leaf oakes ash birch cotton hay corn barley bacon ham peach plum lemon onions olive ginger fox wolf "
    "wolfe bird crane drake swan finch hawk hawkes hawkins bull lamb hogg fish pike bass salmon herring buck hart hare badger beaver byrd crow crowe dove eagle falcon jay lyon lyons lion "
    "martin nightingale parrott partridge peacock raven robins sparrow starling stork wren bee "
    # what someone is like
    "young long short small little large strong swift wise good best noble sharp hardy bright savage moody gay gentry goodman rich power powers stout stark blunt bold brave early "
    "grand grave hale keen merry new old low high light darling sweet tart wild wilde worthy trueman self blind smart true "
    # colours, weather and time
    "black brown green gray grey gold golden white silver blue redd snow frost winter winters summer summers day days may march noon weeks monday friday spring storm gale flood rains "
    "raine showers sunday christmas easter "
    # things and words
    "price bond case child children cash money penny pennington sellers love joy hope grace bliss blessing law laws post bell bells ball battle wall walls board key keys lock race rush speed "
    "steel glass silk bills parts sales grant ward chase carey mark marks block blocks brand bond buckle cannon cards care cole combs crisp dance dash dent duty fry gamble game glass "
    "hammer hand hands head holder hook hope hunt ivory jewel joy land lance lott lovejoy lucas mears means mead mold nail neal nail pack paine peel pace pages pitts pitt "
    "person plant power purchase quick rains ray read register rude sage seal sellers service shade shield ship sides speaks spear staples stamp steed still street stroud story style "
    "swain tells tice tongue trice trout twigg vent vest vice voice wade waits wake ware watts way webb wheel wind wing wise wolf worth yarn youngs york").split())

# A second word that makes a thing, a place or a day of the first: "Hope Street", "Summer Sales", "May Day"
_MAKES_A_THING = frozenset((
    "street road lane park parks garden gardens grove hall house church chapel temple castle bridge tower towers mill mills hill hills field fields lake river rivers pool forest wood woods valley island bay "
    "court ridge shore meadow meadows gate gates west north south east day days weeks sales sale service services parts bills board case law laws light list order orders power price prices "
    "cards care game games race post pages page register stamp story style purchase plant link block blocks land bank banks branch root roots key keys lock glass steel gold silver ball bell bells "
    "flowers flower water waters salt pepper rice bean beans berry cherry cotton silk money cash head hands hand way read reader green blue red black white brown gray grey rose walker child children "
    "wind storm snow frost rain rains self best good new old high low long short small large wall walls duty holder seal shield voice wing wheel fish bird person driver messenger hook "
    "clerk steward love hope").split())
# These do so after any first name. The others only after a season, a plant or a stone: "Rose Gold", "Olive Green"
_MAKES_A_PLACE = frozenset((
    "street road lane park garden gardens grove hall house church chapel temple castle bridge tower towers mill mills hills lake river forest valley island bay court gate gates day days weeks sales sale service "
    "services parts bills board case law laws list order orders power price prices cards care game games page pages register purchase land light bank high school").split())
_GROWS_OR_SHINES = frozenset("rose olive ginger amber ruby pearl violet basil poppy holly heather jasmine saffron rosemary hazel lily daisy iris ivy jade opal garnet sapphire topaz gemma jet sage clover fern "
                             "willow laurel juniper rowan aspen linden myrtle bryony clementine river stone wood clay mason hunter".split())
# First names that are mostly words, and need a person's surroundings even in front of a last name
_MOSTLY_A_WORD = frozenset((
    "summer winter spring autumn may june april august river lake forest star crystal diamond royal major justice chance cash precious treasure promise unity liberty noble king prince duke judge "
    "general true merit journey heaven divine comfort blue red gray grey ash cedar cherry plum olive rain sky ridge lane bay ford coral emerald ivory scarlet sterling slate flint blaze dash skip "
    "chip tab dot will bill mark grant art honor honour genesis phoenix earnest happy merry jolly noble baron buck don victor trinity blessing bishop junior buddy").split()) - {"bill", "mark", "grant"}
# No single word of these is a person because of a label or a column alone
_RATHER_A_THING = frozenset(
    "cash price sales service order parts bills bill money power bank banks board house church list register case key duty care new old high low good best open read post page pages link block head "
    "north south east west person child children driver clerk messenger reader holder steward monday friday sunday spring summer autumn winter christmas easter street road park hall garden "
    "way plant land light means style story purchase speed law laws general major major standard gold silver steel glass cotton silk wood salt pepper rice fish red blue black white "
    "green brown gray grey small large short long list self".split())
# Who speaks for an institution at the start of a sentence: "Church said no", "Banks asked for more"
_INSTITUTION = frozenset("church board house judge court bank banks service law laws police king pope bishop sheriff duty parts sales bills post ward case list young children child people voice england holland "
                         "street parks care game cards power powers head constable dean major prince earl duke speaker chancellor clerk driver drivers painter singer farmer baker cook".split())
_MONTHS = frozenset("may june april august march spring summer autumn winter".split())
_TEAMS = frozenset("sales service support order parts bills post bank board house info office admin help customer contact care law ward register read way new list".split())

_TEAM_WORDS = frozenset("team support desk group department office call services center centre hotline line store shop company ltd inc".split())

_TOKEN = re.compile(r"(?<![\w@./\\\-'’])(?:[A-Z][a-z]{1,13}|[A-Z]{3,14})(?![\w@]|[\-./\\]\w)")
_NEXT = re.compile(r" (?:[A-Z]\.? )?([A-Z][^\W\d_]*(?:['\-][^\W\d_]+)*)(?![\w@]|[\-./\\]\w)")
_PREVIOUS = re.compile(r"(?<![\w@./\\\-])([A-Z][^\W\d_]*(?:['\-][^\W\d_]+)*) (?:[A-Z]\.? )?$")

_SAYS = (r"(?:said|says|asked|asks|wrote|writes|told|tells|called|calls|phoned|e-?mailed|texted|replied|answered|mentioned|explained|agreed|signed|joined|brought|apologi[sz]ed|thinks|thought|"
         r"wants|wanted|knows|knew|met|forgot|promised|offered|booked|ordered|noticed|suggested|reported|confirmed|arrived|resigned|retired|laughed|smiled|nodded|lives|works|worked|moved|paid|took|"
         r"gave|sent|went|came|left|picked|dropped|found|lost|made|has (?:the|a|an|not|already|never|just|been|seen|sent|asked|called|signed|left|agreed|done|his|her|our|my)|had (?:to|a|an|already|been|his|her)|"
         r"is (?:on (?:leave|holiday|vacation)|away|ill|sick|late|coming|going|working|waiting|our|my|his|her|the new)|was (?:ill|sick|late|away|born|hired|absent|our|my|the one))")
_ACTS = (r"(?:bring|send|call|phone|e-?mail|text|pick|drop|meet|join|check|mark|sign|write|ask|tell|help|drive|cook|cover|take|make|order|book|print|clean|order|pay|come|leave|arrive|present|lead|"
         r"prepare|review|collect|return|talk|speak|handle|know|want|need|look|give|get|do|have|attend|visit|reply|confirm|finish|start|stay|move|work)")
_DONE = r"(?:seen|sent|signed|called|phoned|replied|answered|asked|told|left|arrived|finished|read|heard|paid|met|agreed|confirmed|been (?:told|asked|paid|informed|in touch)|written|started|returned|spoken|received|got)"
_KIN = (r"(?:brother|sister|mother|father|mom|mum|dad|wife|husband|son|daughter|partner|children|kids|parents|family|team|friend|friends|colleague|colleagues|boss|aunt|uncle|cousin|assistant|"
        r"girlfriend|boyfriend|fianc[eé]e?|neighbou?r|manager)")
_BELONGINGS = (rf"(?:{_KIN}|jacket|coat|car|phone|laptop|desk|office|idea|house|flat|apartment|birthday|wedding|e-?mail|number|address|signature|passport|badge|keys?|bag|bike|shift|absence|salary|"
               r"application|account|contract|appointment|message|letter|question|suggestion|report|notes|name|leave|holiday|lunch|dog|cat|room|locker|computer|glasses|umbrella|scarf|hat|wallet|van)")

_AFTER_SAYS = re.compile(rf"(?: (?:also|just|then|later|kindly|never|already|always|once))?,? {_SAYS}\b(?! (?:for|by)\b)")
_AFTER_ACTS = re.compile(rf" (?:will|can|could|should|must|might|would|won['’]t|can['’]t|did|does|didn['’]t|doesn['’]t)(?: (?:not|also|then|probably|have to))? {_ACTS}\b")
_AFTER_KIN = re.compile(rf" and (?:his|her|my|their|our) {_KIN}\b")
_AFTER_OWNS = re.compile(rf"['’]s (?:new |old |own |first |last )?{_BELONGINGS}\b")
_AFTER_WHO = re.compile(r",? who (?:is|was|has|had|works|lives|will|said|asked)\b|,? (?:he|she) (?:is|was|has|had|will|said|asked|works|lives)\b| \((?:he|she|they)/")
# "a field called Price" is none, "she called Price" is
_BEFORE_VERB = re.compile(r"(?:\b(?:asked|told|met|thanked|reminded|invited|interviewed|e-?mailed|phoned|texted|contacted|visited|informed|hired|married|helped|ask|tell|meet|thank|remind|invite|phone|e-?mail|text|"
                          r"according to|thanks to|sp(?:oke|eak|eaking|oken) (?:to|with)|talk(?:ed|ing|s)? (?:to|with)|wrote to|writ(?:e|ten) to|heard from|lunch with|meeting with|call with|worked with|works with|"
                          r"working with|sat with|went with|lives with|married to|engaged to|cc(?:['’]?d)?|(?:sent|signed|written|taken|made|prepared|approved|reviewed|reported|submitted|requested|drawn|painted|"
                          r"recorded|designed|checked|witnessed|handled|translated|edited|photographed|managed|led|owned|completed|delivered|collected|booked|paid|ordered|cooked|baked|organi[sz]ed|presented|"
                          r"supervised|covered|replaced|accompanied|treated|seen|examined|found|drafted) by)"
                          r"|\b(?:I|we|We|he|He|she|She|they|They|to|please|Please)(?:['’]ve|['’]ll| have| had| will)? call(?:ed)?|\b(?:my|his|her|our|their) (?:" + _KIN + r"),?) $", re.IGNORECASE)
_BEFORE_ASK = re.compile(r"(?:^|[.!?\n] ?|[\"“(] ?)(?:Has|Have|Did|Does|Is|Was|Can|Could|Would|Should|Will|When did|When does|When will|Why did|Where did|Where is|How did|What did|What does) $")
_AFTER_ASK = re.compile(rf" (?:{_DONE}|{_ACTS}|already {_DONE}|coming|going|still (?:here|ill|sick|away|working)|(?:here|ill|sick|away|in today|back)\b[ ?])(?![a-z])")
_BEFORE_SPEAKS = re.compile(r"^[ \t]*(?:[-*•] )?[\[(]?\d{1,2}[:.]\d{2}(?::\d{2})?(?: ?[APap][Mm])?[\])]?,? ?[-–—]? ?<?$")
_LINE_START = re.compile(r"^[ \t>]*(?:\*{2}|__)?$")
_HELLO = re.compile(r"(?:^|[\n.!?>*\"“] ?)(?i:hi|hello|hey|hiya|dear|good (?:morning|afternoon|evening|day)|morning|evening|thanks|thank you|thanks again|sorry|welcome|congratulations|congrats|happy birthday|bye|goodbye),? $")
_AFTER_HELLO = re.compile(r"(?: (?:and|&) [A-Z][a-z]+)?(?:[,!]|[.:]? *(?:\n|$)| ?[-–—] )")
_SIGNED = re.compile(r"(?i:regards|best|best wishes|all the best|thanks|many thanks|thank you|cheers|sincerely|yours|yours truly|yours faithfully|yours sincerely|love|take care|respectfully|cordially|"
                     r"warmly|see you|see you soon|talk soon|with thanks|signed|xoxo)[,.!]? *\n(?: *\n)?[ \t*_\-–—]*$")
_DASH = re.compile(r"[.!?][\"”]?(?: |\n) ?(?:[-–—]|--) ?$")
_END = re.compile(r"(?:,? (?:Jr|Sr|MD|PhD|RN|II|III)\.?)?[ \t*_]*(?:\n|$)")
_TITLE = re.compile(r"\b(?P<sure>Mr|Mrs|Ms|Mx)\.? $|\b(?P<maybe>Miss|Prof|Professor|Rev|Reverend|Sgt|Capt|Sir|Madam|Lady|Lord|Uncle|Aunt|Auntie|Nurse|Coach|Officer|Detective|Inspector|Judge|Justice|Senator|Councillor|Captain|Sergeant)\.? $|"
                    r"(?<![A-Z][a-z] )(?<![a-z]{2} )(?<![a-z]{2}, )(?P<street>Dr)\.? $|(?P<seen>(?:by|with|to|from|see|saw|and|that|when|as|but|if|for|of|ask|called|today) Dr)\.? $")
# "Has Hope", "Ask Mark": the word before has its capital from the start of the sentence
_OPENERS = frozenset(("has have had did does do is was can could would should will when why where how what who if and but so then later today yesterday while because since after before with for from to by as at on in that "
                      "ask tell call meet thank remind invite contact email phone text please let hi hello hey dear hiya mr mrs ms mx dr miss prof professor thanks sorry welcome morning evening maybe perhaps yes no ok okay "
                      "also only even like not according cc attn nurse coach uncle aunt auntie sir officer captain sergeant judge lady lord rev reverend our my his her their").split())
# A label on the line, in a cell or as a key: "Customer: Hope", "| Assigned to | Mark |", {"author": "Brook Lake"}
_LABEL = re.compile(
    r"(?:^|[\n|;,{(\[\t] ?|[.] |[-*•] )[ \t>]*(?:\*{2}|__|[\"'])?(?i:(?:(?:main|primary|emergency|account|project|team|line|site|shift|store|case|lead|new|current|previous|sales|billing|assigned|customer|client|patient|"
    r"office|department|product|office|second|first|issue|ticket|report|senior|deputy|hiring|general)[ _\-])*"
    r"(?:customer|client|patient|contact|contact person|manager|owner|author|assignee|assigned[ _]to|reviewer|reviewed[ _]by|supervisor|employee|tenant|landlord|guest|host|attendee|driver|student|teacher|coach|doctor|"
    r"nurse|agent|buyer|seller|supplier contact|applicant|candidate|interviewer|interviewee|requester|requested[ _]by|reporter|reported[ _]by|prepared[ _]by|approved[ _]by|created[ _]by|updated[ _]by|submitted[ _]by|"
    r"written[ _]by|signed[ _]by|checked[ _]by|received[ _]by|completed[ _]by|handled[ _]by|taken[ _]by|sent[ _]by|posted[ _]by|modified[ _]by|booked[ _]by|ordered[ _]by|paid[ _]by|witness(?:ed by)?|representative|rep|coordinator|"
    r"organi[sz]er|chair|chairperson|secretary|treasurer|director|lead|responsible|responsible person|person in charge|point of contact|poc|attn|cc|from|to|recipient|sender|signatory|speaker|presenter|instructor|"
    r"trainer|mentor|cashier|server|operator|technician|engineer|analyst|developer|designer|editor|photographer|member|player|spouse|partner|husband|wife|mother|father|guardian|parent|child|name|full[ _]name|"
    r"display[ _]name|real[ _]name|who|first|last|surname|nickname|(?:first|last|given|family|middle|maiden|user|customer|client|patient|employee|contact|member|guest|account holder|student|author)[ _]?names?))"
    r"(?:\*{2}|__|[\"'])?[ ]?(?:[:=|]|=>)[ ]?(?:\*{2}|__)?[ ]?[\"']?$")
_ONLY_A_NAME = re.compile(r"(?i:name|from|to|lead|last|first|child|general|product[ _]name|project[ _]name)(?:\*{2}|__|[\"'])?[ ]?(?:[:=|]|=>)[ ]?(?:\*{2}|__)?[ ]?[\"']?$")
_SAFE_NAME = re.compile(r"(?i:first|last|given|family|middle|maiden|full|display|real|customer|client|patient|employee|contact|member|guest|holder|student|author)[ _]?names?(?:\*{2}|__|[\"'])?[ ]?(?:[:=|]|=>)[ ]?(?:\*{2}|__)?[ ]?[\"']?$")
_FIELD_END = re.compile(r"(?:\*{2}|__|[\"'])? ?(?:$|[\n|;,\t}\])(/]|[-–—] |\.(?:\s|$))")

# Lists whose heading asks for people
_OF_PEOPLE = re.compile(r"\b(?:who|present|absent|attend(?:ees|ing|ed)|guests?|duty|members|participants|coming|staff|volunteers|drivers|winners|speakers|on shift|invited|invitees|players|crew|people|signed up|names|employees|"
                        r"students|patients|candidates|applicants|assigned|in charge|contacts|meeting with|colleagues|neighbou?rs|tenants|visitors|passengers|team|squad|on leave|on holiday|birthdays|witnesses|interviewed|"
                        r"regrets|apologies|cc|thanks to|hosts|trainers|coaches|teachers)\b", re.IGNORECASE)
_ITEM = re.compile(r"^[ \t]*(?:[-*•–+]|\d{1,2}[.)]|\[[ xX]?\])[ \t]+(?:\[[ xX]\][ \t]+)?(?:\*\*)?")
_ITEM_END = re.compile(r"(?:\*\*)? ?(?:$|[\n(,;:]|[-–—=] |->)")

_A_WORD_HERE = re.compile(
    r" (?:the|a|an|this|that|these|those|your|our|my|his|her|their|its|it|all|any|each|every|both|you|we|they|I|he|she|there|no|not|one|some|to|of|for|per|in|on|at|up|down|out|off|as|from|into|with|"
    r"people|person|adults?|women|men|boys|girls|children|time|term|ago|enough|list|range|change|changes|increase|permission|access|is (?:the|a|an|not|no|included|due|subject|based|set|low|high)|"
    r"are|include[sd]?|excludes?|contain|be|not|have|apply|vary|result|require|cause|also|only|\d|[$€£%])(?![a-z])|[:/] ?[\d$€£]|[:] *(?:\n|$)|, ?\d{4}|\.? \d|:\*\*|\*\*:")
_BEFORE_MONTH = re.compile(r"(?i:\b(?:in|on|since|until|till|by|from|to|of|during|last|next|this|early|mid|late|before|after|every|each|between|and|through|\d{1,2}(?:st|nd|rd|th)?,?)[ \-])$|[\d/\-–]\s?$")
_THING_BEFORE = re.compile(r"(?i:\b(?:the|a|an|this|no|any|each|every|per|your|our|unit|total|net|sale|list)) \*{0,2}$")


@lru_cache(maxsize=8192)
def _is_word(word: str) -> bool:
    return word.lower() in _FIRST or word.lower() in _LAST


@lru_cache(maxsize=8192)
def _first(word: str) -> bool:
    return word.lower() in _FIRST or get_names_database().is_first_name(word)


@lru_cache(maxsize=8192)
def _last(word: str) -> bool:
    low = word.lower()
    return low in _LAST or get_names_database().is_last_name(re.sub(r"['’][sS]$", "", word))


def _name(word: str) -> bool:
    return _first(word) or _last(word)


def _starts_a_sentence(before: str) -> bool:
    return not before.strip(" *_\"“(#>-") or bool(re.search(r"(?:[.!?:]|\n)[\s*_\"“(#>•\-]*$", before))


def _in_a_title(text: str, a: int, b: int) -> bool:
    """Most words of the line start with a capital, so a capital says nothing."""
    start, end = text.rfind("\n", 0, a) + 1, text.find("\n", b)
    words = [w for w in re.findall(r"[^\W\d_]{4,}", text[start:a] + " " + text[b:len(text) if end < 0 else end])]
    return len(words) > 1 and sum(w[0].isupper() for w in words) * 2 > len(words)


def _one(text: str, a: int, b: int, word: str) -> bool:
    """Do the surroundings of this single word leave only a person?"""
    low, before, after = word.lower(), text[max(0, a - 70):a], text[b:b + 60]
    title = _TITLE.search(before)
    if title:
        if title["sure"] or title["seen"]:
            return True
        return _last(word) or bool(title["maybe"] and low in _FIRST)
    if _THING_BEFORE.search(before):
        return False
    begins = _starts_a_sentence(before)
    if re.search(r"(?:^|[.!?\n] ?)Call $", before):
        return _first(word) and low not in _RATHER_A_THING and not re.match(r" [A-Z]", after)
    owns = _AFTER_OWNS.match(after)
    if _HELLO.search(before) and _AFTER_HELLO.match(after) and low not in _TEAMS:
        return True
    if (_SIGNED.search(before) or _DASH.search(before)) and _END.match(after) and low not in _TEAMS - {"ward", "law", "way"}:
        return True
    if low in _MONTHS and (re.match(r",? \d", after) or _BEFORE_MONTH.search(before)):
        return False
    if _LABEL.search(before) and _FIELD_END.match(after) and (_SAFE_NAME.search(before) or low not in _RATHER_A_THING and not _ONLY_A_NAME.search(before)):
        return True
    if _BEFORE_SPEAKS.search(before[before.rfind("\n") + 1:]) and re.match(r">?: ?\S|> \S", after) and low not in _RATHER_A_THING:
        return True
    if _in_a_title(text, a, b):
        return False
    if _BEFORE_ASK.search(before) and _AFTER_ASK.match(after):
        return low not in _RATHER_A_THING
    if begins:
        if _AFTER_KIN.match(after) or _AFTER_WHO.match(after):
            return low not in _INSTITUTION
        if owns:
            return _first(word) and low not in _MONTHS and low not in _INSTITUTION
        if _AFTER_SAYS.match(after):
            # "Bill signed yesterday", "Grant paid", "Art moved on"
            return low not in _INSTITUTION and not (low in {"bill", "grant", "art", "cash", "price", "order", "faith", "star", "rice", "bond", "rain", "light"} | _MONTHS
                                                    and not re.match(r",? (?:said|asked|wrote|told|called (?!for)|phoned|e-?mailed|texted|replied|says|thinks|wants)\b", after))
        if _AFTER_ACTS.match(after):
            return _first(word) and low != "ford" and low not in _INSTITUTION and low not in _MONTHS and low not in _RATHER_A_THING
        return False
    if low == "ford" and _AFTER_ACTS.match(after):        # the firm
        return False
    if _BEFORE_VERB.search(before):
        return not re.match(r" [A-Z]", after) and not (low in _RATHER_A_THING and re.search(r"\b(?:cc\S*|paid|by) $", before) and not re.match(r"[,.;'’)]| (?:on|in|at|and|yesterday|today|last)\b", after))
    if _first(word) and low not in _RATHER_A_THING and re.match(r" (?:does(?:n['’]t| not)|did(?:n['’]t| not))\b", after):
        return True
    return bool(owns or _AFTER_SAYS.match(after) or _AFTER_KIN.match(after) or _AFTER_ACTS.match(after) and low not in _RATHER_A_THING)


def _two(text: str, a: int, b: int, one: str, two: str) -> bool:
    """Are these two words a first and a last name?"""
    first, last = one.lower(), re.sub(r"['’]s$", "", two.lower())
    before, after = text[max(0, a - 70):a], text[b:b + 60]
    if re.match(r" [A-Z][a-z]", after) and not re.match(r" (?:Jr|Sr|MD|PhD|RN)\b", after) or re.match(r" ?& ?[A-Z]|,? (?:Inc|LLC|Ltd|Co|Corp|GmbH)\b", after) or _THING_BEFORE.search(before):
        return False
    if first in _MONTHS and _BEFORE_MONTH.search(before) and last in _MAKES_A_THING:
        return False
    if last not in (_MAKES_A_THING if first in _MOSTLY_A_WORD | _GROWS_OR_SHINES else _MAKES_A_PLACE):
        return True
    if (_TITLE.search(before) or _HELLO.search(before) and _AFTER_HELLO.match(after) or _SIGNED.search(before) and _END.match(after)
            or _LABEL.search(before) and _FIELD_END.match(after) and (not _ONLY_A_NAME.search(before) or _SAFE_NAME.search(before) or last not in _MAKES_A_THING)
            or _BEFORE_SPEAKS.search(before[before.rfind("\n") + 1:]) and re.match(r">?: ?\S", after)):
        return True
    if not one.isupper() and _in_a_title(text, a, b):
        return False
    return bool(_BEFORE_VERB.search(before) or _AFTER_SAYS.match(after) or _AFTER_ACTS.match(after) or _AFTER_KIN.match(after) or _AFTER_OWNS.match(after) or _AFTER_WHO.match(after))


def _only_people_here(text: str, a: int, b: int) -> bool:
    """Whatever the second word is: {"author": "Hope Buyers"}, "Assigned to: Grace Service"."""
    before, after = text[max(0, a - 70):a], text[b:b + 60]
    return bool(_LABEL.search(before) and _FIELD_END.match(after) and (_SAFE_NAME.search(before) or not _ONLY_A_NAME.search(before)))


_SPEAKER = re.compile(r"^[ \t]*(?:\*\*)?(?P<who>[A-Za-z][a-z]+)(?:\*\*)?:(?:\*\*)? (?P<said>\S.*)$", re.MULTILINE)


def _speakers(text: str) -> Iterator[Tuple[int, int]]:
    """ "Hope: are you coming?" next to "me: yes" is a conversation, "Price: 20" next to "Mark: 80" is a form."""
    lines = list(_SPEAKER.finditer(text))
    known = {"me", "you"} | {m["who"].lower() for m in lines if get_names_database().is_first_name(m["who"]) and not _is_word(m["who"])}
    others = [m for m in lines if m["who"].lower() in known]
    if not others:
        return
    for m in lines:
        if m["who"][0].isupper() and _is_word(m["who"]) and m["who"].lower() not in _RATHER_A_THING and len(m["said"].split()) > 1 and any(
                abs(text.count("\n", min(m.start(), o.start()), max(m.start(), o.start()))) <= 3 for o in others):
            yield m.span("who")


def _lists(text: str, people: Set[int]) -> Iterator[Tuple[int, int]]:
    """Items that start with a name, under a heading that asks for people or next to other people."""
    at, rows, heading = 0, [], ""
    lines = text.split("\n")
    for line in [*lines, ""]:
        item = _ITEM.match(line)
        if item:
            rows.append((at + item.end(), line[item.end():]))
        elif line.strip() or at >= len(text):
            if rows:
                yield from _people_in(rows, heading, people)
            rows, heading = [], line
        at += len(line) + 1


def _people_in(rows, heading: str, people: Set[int]) -> Iterator[Tuple[int, int]]:
    asked = bool(_OF_PEOPLE.search(heading)) and len(heading) < 90 and not heading.rstrip(" *").endswith("?")
    if not asked and sum(a in people for a, _ in rows) * 2 < len(rows):
        return
    for a, value in rows:
        m = re.match(r"([A-Z][a-z]+)(?: (?:[A-Z]\. )?([A-Z][a-z]+(?:-[A-Z][a-z]+)?))?", value)
        if not m or not _ITEM_END.match(value, m.end()):
            continue
        one, two = m[1], m[2]
        if two and (_first(one) and _last(two)) and (_is_word(one) or _is_word(two)):
            yield a, a + m.end()
        elif not two and _is_word(one) and (one.lower() not in _RATHER_A_THING) and (_first(one) or not re.match(r"(?:\*\*)? ?:", value[m.end():])):
            yield a, a + m.end()


# --- Columns ---------------------------------------------------------------------------

_PERSON_COLUMN = re.compile(r"(?:(?:team|staff|crew|family|board|club|shift|main|assigned|account|project|sales|night|day|truck|bus|contact|customer|client|patient|guest|employee|student|full|first|last|given|family|"
                            r"member|driver|player|tenant|author|display|legal|preferred|middle|maiden)[ _\-])*"
                            r"(?:members?|who|drivers?|employees?|first|last|surname|forename|players?|students?|assigned(?: to)?|assignee|owner|contact(?: person)?|manager|author|attendees?|guests?|participants?|volunteers?|"
                            r"patients?|customers?|clients?|tenants?|supervisor|reviewer|reporter|requester|person|responsible|teachers?|doctors?|nurses?|agents?|rep|representative|speakers?|candidates?|applicants?|"
                            r"passengers?|cashier|operator|technician|(?:done|signed|approved|reviewed|created|submitted|requested|prepared|checked|handled|reported|booked|paid) by|on duty|lead|host|coach|instructor|"
                            r"(?:full|first|last|given|family|middle|maiden|display|legal|preferred|employee|customer|client|patient|student|guest|member|contact|driver|player|author|tenant)[ _]?names?)", re.IGNORECASE)
_SURE_COLUMN = re.compile(r"(?:first|last|given|family|middle|maiden)(?:[ _]?names?)?|surname|forename|(?:full|employee|customer|client|patient|student|guest|member|driver|player|tenant|author|contact)[ _]?names?", re.IGNORECASE)
# Headings that other tables use too, and words that are nobody in any column
_VAGUE = {"name", "names", "contact", "customer", "client", "owner", "lead", "rep", "operator", "customers", "clients", "contacts"}
_NO_ONE = frozenset("cash price sales service order parts bills bill power bank board register case duty new old high low open page pages list person child children self way general standard".split())
_ABOUT_PEOPLE = re.compile(r"\b(?:team|department|dept|role|position|job|title|e-?mail|phone|mobile|extension|ext|age|dob|birth|gender|shift|hours|days off|salary|seat|class|grade|score|attendance|manager|hired|start date|"
                           r"relationship|address|last|surname|signature|signed|room|desk|availability|allerg(?:y|ies)|diet|vote|present)\b", re.IGNORECASE)


def find_word_columns(text: str) -> List[Match]:
    """Names in a column that is meant for people, in tables with bars or tabs."""
    out, table, at, mark = [], [], 0, ""
    for line in [*text.split("\n"), ""]:
        now = "|" if line.count("|") > 1 else "\t" if "\t" in line.strip() else ""
        if not now or now != mark:
            out += _table(text, table)
            table, mark = [], now
        if now:
            cells, x = [], at
            for cell in line.split(now):
                inner = cell.strip(" *_\"")
                cells.append((x + (cell.index(inner) if inner else 0), inner))
                x += len(cell) + 1
            table.append(cells)
        at += len(line) + 1
    return out


def _table(text: str, rows: List) -> Iterator[Match]:
    if len(rows) < 2:
        return
    head = [v for _, v in rows[0]]
    for i, title in enumerate(head):
        sure = bool(_SURE_COLUMN.fullmatch(title))
        named = title.lower() in ("name", "names")
        if not (sure or _PERSON_COLUMN.fullmatch(title) or named and any(_ABOUT_PEOPLE.search(h) for h in head)):
            continue
        for cells in rows[1:]:
            if i >= len(cells):
                continue
            a, value = cells[i]
            m = re.fullmatch(r"([A-Z][a-z]+|[A-Z]{3,})(?: (?:[A-Z]\.? )?([A-Z][a-z]+(?:-[A-Z][a-z]+)?|[A-Z]{2,}))?", value)
            if not m or value.lower() in ("total", "none", "open", "nobody", "vacant", "other"):
                continue
            one, two = m[1], m[2]
            if two:
                fits = _first(one) and _last(two) and (_is_word(one) or _is_word(two))
            else:
                fits = _is_word(one) and (sure or one.lower() not in (_RATHER_A_THING if title.lower() in _VAGUE else _NO_ONE))
            if fits:
                yield Match(a, a + len(value), "PERSON", 0.85, "word_name")


# --- All of it -------------------------------------------------------------------------

_LOCAL = re.compile(r"(?<![\w.+\-])([A-Za-z]{2,14})(?:[._\-]([A-Za-z]{2,14}))?\d{0,4}(?=@[A-Za-z0-9])")
_TURNED = re.compile(r"(?<![A-Z][a-z]{2} )(?<!, )(?<![\w@./\-])([A-Z][a-z]+), ([A-Z][a-z]+)(?= ?(?:$|[\n|;(.)])| (?:on|in|at|from|is listed)\b)", re.MULTILINE)


def _of_logins(text: str) -> Set[str]:
    """Words that an email address pairs up as a name: mark.temple@, hope@."""
    out: Set[str] = set()
    for m in _LOCAL.finditer(text):
        one, two = m[1].lower(), (m[2] or "").lower()
        if two:
            if (_first(one) and _last(two) or _first(two) and _last(one)) and not {one, two} & _TEAMS:
                out |= {one, two}
        elif one in _FIRST and one not in _RATHER_A_THING and one not in _TEAMS:
            out.add(one)
    return out


def word_names(text: str, found: Iterable) -> List[Match]:
    """`found` are the people detected so far, with start, end and kind."""
    tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text) if _is_word(m.group())]
    if not tokens:
        return []
    found = list(found)
    lower, proven = _words_in_lower_case(text), _of_logins(text)
    spans: Dict[int, int] = {}

    def add(a: int, b: int) -> None:
        spans[a] = max(b, spans.get(a, 0))
        proven.update(w.lower() for w in re.findall(r"[^\W\d_]{2,}", text[a:b]) if _is_word(w))

    for a, b, word in tokens:
        after, before = _NEXT.match(text, b), _PREVIOUS.search(text[max(0, a - 40):a])
        if after and (after[1].isupper() == word.isupper()):
            other = re.sub(r"['’]s$", "", after[1])
            end = after.start(1) + len(other)
            first_only = word.lower() not in _MOSTLY_A_WORD and not _in_a_title(text, a, end)
            if _first(word) and (_two(text, a, end, word, other) if _last(other) or first_only and _unusual(other, lower) else other.lower() not in _TEAM_WORDS and _only_people_here(text, a, end)):
                add(a, after.start(1) + len(other))
                continue
        if before and before[1].lower() not in _OPENERS and before[1].isupper() == word.isupper():
            start = max(0, a - 40) + before.start(1)
            if _last(word) and _first(before[1]) and _two(text, start, b, before[1], word):
                add(start, b)
            continue
        if not after and not word.isupper() and _one(text, a, b, word):
            add(a, b)
    for m in _TURNED.finditer(text):
        if (_last(m[1]) and _first(m[2]) and (_is_word(m[1]) or _is_word(m[2])) and m[2].lower() not in _MOSTLY_A_WORD and not _BEFORE_MONTH.search(text[max(0, m.start() - 12):m.start()])
                and not _in_a_title(text, *m.span())):
            add(*m.span())
    for a, b in _speakers(text):
        add(a, b)
    for a, b in _lists(text, {f.start for f in found}):
        add(a, b)
    for m in found:
        value = text[m.start:m.end]
        if plainly_a_word(text, m.start, m.end):
            continue
        kind = getattr(m, "kind", None) or getattr(m, "pattern_name", None) or ""
        words = re.findall(r"[^\W\d_]{2,}", value)
        if len(words) == 2 and "\n" not in value and _first(words[0]) and _last(words[1]) or kind in ("labelled_name", "titled", "name_of_email", "name_before_email", "word_name"):
            proven.update(w.lower() for w in words if _is_word(w) and len(words) < 4)
    if proven:
        for a, b, word in tokens:
            if word.lower() in proven and a not in spans and not _used_as_a_word(text, a, b, word, proven):
                spans[a] = b
    return [Match(a, b, "PERSON", 0.85, "word_name") for a, b in sorted(spans.items())]


def _used_as_a_word(text: str, a: int, b: int, word: str, proven: Set[str]) -> bool:
    low, before, after = word.lower(), text[max(0, a - 30):a], text[b:b + 30]
    if word.isupper() or _THING_BEFORE.search(before) or _A_WORD_HERE.match(after):
        return True
    if low in _MONTHS and _BEFORE_MONTH.search(before):
        return True
    beside = [m[1].lower() for m in (_NEXT.match(text, b), _PREVIOUS.search(before)) if m]
    # "Grace Period", "Price List", but "Ask Hope" and "With Mark"
    if any(w not in proven and (w in _ordinary_words() and len(w) > 4 or w in work_words() or w in _MAKES_A_THING) for w in beside):
        return True
    return _in_a_title(text, a, b) and low in _MAKES_A_THING | _RATHER_A_THING


# --- The other way round ---------------------------------------------------------------

_DOES = re.compile(r" (?:the|a|an|your|our|this|that|these|those|all|each|every|any|both|access|permission|up|it|for (?:a|the|damages)|you|we|I|they|there)(?![\w'’])")
# Fixed pairs of the language, with and without a capital on the second word
_FIXED = {
    "grace": "period periods", "mark": "scheme schemes up down", "young": "adult adults people person children workers women men offenders learners", "price": "list lists range change changes tag tags increase match quote",
    "art": "gallery supplies class classes history director department", "will": "power", "bill": "payment payments date total amount", "rose": "garden bushes petals wine", "grant": "application applications funding "
    "agreement money scheme proposal writing", "law": "firm firms enforcement school department", "sales": "team manager report tax", "service": "level levels fee fees charge desk provider", "faith": "groups group leaders", "frank": "words "
    "discussion exchange talk", "joy": "ride", "hope": "chest", "charity": "shop shops event gala number donation", "winter": "tyres tires coat coats season break", "summer": "camp break season holiday holidays job term party",
    "river": "cruise cruises bank banks boat", "sunny": "spells day days weather", "holly": "bush", "cash": "flow payment payments register", "miles": "driven per", "page": "number numbers up down", "case": "number "
    "study studies file", "street": "name parking address", "cook": "book time", "amber": "light alert", "ruby": "red", "hunter": "green", "forest": "green fires", "crystal": "clear glasses",
    "violet": "light", "olive": "oil green", "angel": "investor investors", "dawn": "raid", "brown": "sugar bread rice paper", "green": "tea paint energy light", "white": "paper bread wine", "black": "ink tea box",
}
_VERBS = frozenset("mark bill grant chase rob jack pat drew park cook skip sue will may hope post order frank price rose page stone brook lance nick carol".split())
_DESCRIBES = frozenset("young long green brown white black gray grey red blue gold silver summer winter autumn spring art sunny stormy early rich sharp short small little large strong crystal forest river lake "
                       "price sales amber ruby olive holly street church house field stone wood glass cotton light rice pepper power cash".split())
_SEASON = re.compile(r"(?i:\b(?:in|last|next|this|every|early|late|mid|all|per|since|until|by|during)[ \-])$")
_BE = re.compile(r" (?:is|was|are|were) (?:the|a|an|at|in|over|near|not|due|needed|required|included|fixed|when|our (?:busiest|best)|also the)\b| (?:driven|travell?ed|covered|went (?:up|down)|rose|fell|are|were)\b")
_PEOPLE_AFTER = re.compile(r"['’]s\b| (?:family|household|residence|brothers|sisters|twins|estate|matter|couple)\b| [A-Z]")
_TITLE_LINE = re.compile(r"^[ \t]*(?:#{1,6} |\*\*|__)?(?P<words>[A-Z][a-z]+(?: (?:[A-Z][a-z]+|and|of|for|in|to|the|&)){1,4})(?:\*\*|__)?:?(?:\*\*)?[ \t]*$")


def plainly_a_word(text: str, a: int, b: int) -> bool:
    """ "Mark the box", "Young people", "In Summer", "the Price is": a name on the list, and no person."""
    word = text[a:b]
    low = word.lower()
    if re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+", word):
        # "Summer Sales", "May Day"
        one, two = low.split()
        return two in _FIXED.get(one, "").split() or one in _MONTHS and low.split()[1] in {"sale", "sales", "day", "days", "service", "services", "house", "street", "school", "holidays", "camp"}
    # A faith is worth hiding, whatever it was taken for
    if not _is_word(word) or word.isupper() or low == "christian":
        return False
    before, after = text[max(0, a - 30):a], text[b:b + 40]
    begins = _starts_a_sentence(before)
    beside = re.match(r" ([A-Za-z]+)", after)
    if beside and beside[1].lower() in _FIXED.get(low, "").split() or re.search(r"(?i:\b(?:field|column|label|button|tab|key|option|menu|variable|cell|heading|header|section)(?: (?:called|named|labell?ed))? [\"'“‘]?)$", before):
        return True
    if begins and low in _VERBS and _DOES.match(after):
        return True
    if low in _MONTHS and _SEASON.search(before) or _BE.match(after) and (low in _DESCRIBES or low in _MONTHS or low in {"miles", "parts", "bills", "dawn", "wells", "banks", "faith", "patience", "joy"}):
        return True
    if re.search(r"(?<![\w.])[Tt]he $", before) and not _PEOPLE_AFTER.match(after):
        return True
    if begins and low in _DESCRIBES:
        # "Young people pay half", and not "Young hesitated", "Young runs the shop"
        m = re.match(r" ([a-z]{3,})(?: ([a-z]+))?", after)
        if m and m[1] in _ordinary_words() and not m[1].endswith(("ed", "ly")) and not _AFTER_SAYS.match(after) and not _AFTER_ACTS.match(after) and not re.match(
                r" (?:and|or|has|had|is|was|will|who|from|with|for|about|can|could|would|should|did|does|did|must|might|got|ran|held|kept|felt|stood|sat|began|became|put|let|read|saw|spoke|chose|drove|"
                r"grew|led|won|broke|built|bought|taught|caught|understands?|fell|rose|drew|threw|bore|wore|tore|cut|set|hit|quit|then|also|just|never|always|now|later|says|said|a|an|in|on|at|to|of|as|but)\b", after) and not (
                m[1].endswith("s") and m[2] in ("the", "a", "an", "his", "her", "their", "our", "my", "your", "to", "in", "on", "at", "with", "that", "for", "it", "them", "us", "me")):
            return True
    start, end = text.rfind("\n", 0, a) + 1, text.find("\n", b)
    title = _TITLE_LINE.match(text[start:len(text) if end < 0 else end])
    if title and low not in _ONLY_EVER_NAMED:
        others = [w for w in title["words"].split() if w[0].isupper() and w != word]
        return all((w.lower() in _ordinary_words() or w.lower() in work_words()) and (w.lower() in _MAKES_A_PLACE or not _name(w)) for w in others)
    return False


# Names first, words hardly ever at the top of a page
_ONLY_EVER_NAMED = frozenset("rob pat sue jack nick gene robin jay wade drew holly violet lily daisy heather hazel bonnie tyler taylor spencer marshall glen dale".split())
