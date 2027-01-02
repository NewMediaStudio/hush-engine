"""Passwords that are ordinary words, and user names without an @, in short notes, chats and cards.

"the password is marmalade" against "the password is required"; "pw qwerty"; "admin / letmein"; "find us under hollowkilns on
Etsy"; "Telegram - gregor_m_k". The word before says what it is; lists of what people say about a password keep the rest readable.
"""

import re
from typing import Iterator, List, Sequence, Tuple

from .name_evidence import _ordinary_words, work_words
from .same_again import _ALSO_WORDS
from .structured import Match

_I = re.IGNORECASE
_SECRET = r"(?:pass ?words?|passwd|pass ?phrase|pass ?code|pwd|pw|pass|secret (?:answer|word)|security answer)"
# What is said about a password, not the password
_ABOUT = re.compile(
    r"(?:\w*(?:ed|ing|able|ible|ive|ful|less|ly|tion|ment|ity|ous|ary)|required|incorrect|correct|wrong|invalid|valid|mandatory|optional|weak|strong|secret|reset|empty|blank|missing|too|not|no|none|null|nil|case|the|on|in|at|to|for|of|by|with|from|your|my|his|her|our|their|its|a|an|and|"
    r"or|but|if|when|while|until|where|who|what|which|why|how|that|this|these|those|same|sent|set|kept|held|shown|given|written|known|lost|safe|secure|private|visible|unique|confidential|temporary|new|old|here|there|below|above|fine|ok|okay|good|bad|long|short|ready|"
    r"only|also|always|never|now|then|still|just|yet|already|all|any|some|every|each|must|should|shall|can|cannot|may|might|will|would|could|has|have|had|is|was|are|were|be|been|do|does|did|don't|i|you|he|she|we|they|it|policy|policies|rules?|fields?|managers?|"
    r"protection|link|page|box|hint|strength|length|history|expiry|screen|prompt|request|requests|change|changes|help|see|ask|enter|type|use|uses|please|contact|sensitive|between|after|before|hash|hashes|security|important|part|key|easy|hard|simple|complex|n/a|na|tbd|"
    r"up|off|out|so|as|like|than|more|less|very|really|again|later|today|tomorrow|yesterday|next|last|first|one|two|three|someone|something|anything|nothing|user|users|username|account|email|characters?|letters?|digits?|numbers?|access|login|sharing|guard|notes?|vault|yes|"
    r"unknown|pending|expired|default|different|identical|hidden|public|stronger|weaker|longer|shorter|minimum|maximum|min|max|at least)", _I)
_END = r"(?=[ \t]*(?:[.,;:!?)\n\"'”(]|$)| (?:until|for now|btw|all|with|and|but|as|or|expires|on)\b)"
_SAID = re.compile(rf"(?<![\w\-])(?P<label>{_SECRET})(?:['’]s)?(?P<about>(?: (?:for|to|of|on) (?:the |my |our |your )?[\w\-]+(?: [\w\-]+){{0,3}}?| this (?:week|month|year|time)| today)?)(?P<link> (?:is|was)(?: now| still| just| currently| set to)?[: ]{{1,2}}| ?[:=] ?|\?{{1,3}} (?:it['’]?s|it is) | )[\"'“*`]{{0,3}}(?P<v>[^\W_][\w'&$!@#%*\-]{{2,30}}(?: [a-z]{{3,12}}){{0,4}}?){_END}", _I)
_PAIR = re.compile(r"(?m)(?:^|[:;,(] ?|\b(?:login|log in|credentials|wifi|wi-fi|router|user)\b:? )(?P<u>admin|root|guest|user|[A-Za-z][\w.\-]{2,24}) ?/ ?(?P<v>[^\s/,;]{4,24})(?=[ \t]*(?:[,;)\n]|$))")
_TYPE = re.compile(rf"\b(?:type|enter|use|try|key in|put in) [\"'“]?(?P<v>[^\W_][\w'&$!@#%*\-]{{4,30}})[\"'”]? (?:when|if|where|once)\b[^\n.]{{0,30}}\b(?:{_SECRET}|prompt(?:ed)?|log[ -]?in|wi-?fi)\b", _I)
_U_AND_P = re.compile(r"(?<!\w)(?:u|user|un|login) ?[:=] ?(?P<u>[\w.@\-]{3,40}),? +(?:p|pw|pass|pwd) ?[:=] ?(?P<v>\S{4,40})(?=\s|$)", _I)
_ROOM_CODE = re.compile(r"\b(?:(?:key ?safe|door|gate|alarm|unlock|entry|lock ?box|safe|garage|dial-in|access|locker) ?(?:code|pin|combination)?|alarm)(?: (?:was|has been|is)?(?: ?(?:changed|set|reset))?(?: ?to)?| is| now|:| ?=)? {1,3}[\"'“]?(?P<v>[A-Z]?\d{4,6}#?|\d{3} \d{3})(?![\w\-/:%]|[.,]\d| (?:km|miles|people|hours|am|pm))", _I)
_NETWORK_CARD = re.compile(r"(?m)^[ \t]*(?:key|password|pass|code|pw)(?: {1,4}|\t+|: ?)(?P<v>[^\n]{4,40}?)[ \t]*$", _I)

_SITE = r"(?:instagram|insta|ig|tik ?tok|twitter|facebook|fb|snap(?:chat)?|discord|telegram|skype|twitch|steam|reddit|youtube|yt|threads|mastodon|blue ?sky|pinterest|etsy|ebay|vinted|depop|strava|kik|whatsapp|wechat|github|gitlab|linkedin|psn|xbox|spotify|soundcloud|patreon|onlyfans|venmo|cash ?app)"
_NAME = r"(?P<v>@?[A-Za-z][\w.\-]{2,34}\w(?:#\d{4})?)(?![\w@/])"
_HANDLES = [re.compile(p, _I) for p in (
    rf"\b{_SITE}\b(?: (?:handle|user(?: ?name)?|account|name|profile|id|me|page|gamertag|tag))?(?: is| as| at| under|,? search|[ ]?[:=\-–>/]| \()? {{1,2}}{_NAME}",
    rf"\b(?:find|follow|add|message|dm|look up|reach|see|tag) (?:me|us|him|her|them) (?:under|as|at|on|by)(?: {_SITE}(?: as| at|,|:)?)? {_NAME}",
    rf"{_NAME}(?= (?:on|over on) (?:my |his |her |our )?{_SITE}\b)",
    rf"{_NAME}(?= ?[\-–(] ?{_SITE}\b)",
    r"\b(?:opened|posted|reported|created|closed|moved|edited|uploaded|commented|submitted|pushed|merged|deleted|flagged|approved|changed|updated|written|sent|shared) by (?:user )?" + _NAME,
    r"\b(?:comment|post|reply|message|photo|review|upload|thread|answer|video)s? (?:by|from|to) " + _NAME,
    rf"\b{_SITE} (?:seller|buyer|shop|store|page|channel|group|member) {_NAME}",
    # Who speaks: "[10:44] gorgonzolagus: hi", "<nils_h> brb"
    r"(?m)^\[\d\d?:\d\d(?::\d\d)?(?: ?[ap]m)?\] ?<?" + _NAME + r"(?=>|:)",
    r"(?m)^[<\[](?P<v>[a-z][\w.\-]{3,30})[>\]] (?=[^\W\d])",
    r"\blinkedin\b[^\n]{0,12}?\bin/" + _NAME,
    r"(?:facebook|instagram|twitter|linkedin|t|github|tiktok|pinterest|etsy)\.(?:com|me)/(?:in/|@|shop/)?" + _NAME,
    r"\b(?P<v>live:[\w.\-]{3,40}\w)",
    r"\bhandle(?: is |: ?| - )" + _NAME,
    r"\b(?:user ?name|user|login|(?:logged|signed) (?:in|up|on) as|screen ?name|gamertag|known (?:on|in) (?:the|this) (?:forum|site|chat|server|group) as) (?:is |= ?|: ?)?" + _NAME,
)]


# A home folder: "/home/mpetrov/", "C:\\Users\\hkarlsen\\", "~jsorrel/"
_FOLDER = re.compile(r"(?:/(?:home|Users)/|[A-Za-z]:\\{1,2}(?:Users|Documents and Settings)\\{1,2}|(?<![\w/~])~)(?P<v>[A-Za-z][\w.\-]{2,30})(?=[/\\])")
_NO_OWNER = frozenset("shared public default admin administrator user users runner root guest ubuntu debian centos pi app apps ec2-user username name you me git www data all common test build jenkins docker node vagrant".split())
# In a text about social media, words in the form of a handle: "old_salty_dog", "moth.and.rust"
_SOCIAL = re.compile(rf"\b(?:{_SITE}|followers?|following|dm|dms|blocked|handles?|gamertag|socials|unfollow(?:ed)?)\b", _I)
_BARE_HANDLE = re.compile(r"(?<![\w@./\-=:&?$#])(?P<v>[a-z]{2,15}(?:_[a-z\d]{2,15}){1,3}|[a-z]{3,15}(?:\.[a-z]{2,15}){1,3})(?![\w@/=(:\-]|\.\w)")


def _ordinary(word: str) -> bool:
    low = word.lower()
    return len(low) < 3 or any(w in words for w in (low, low[:-1] if low.endswith("s") else low) for words in (_ordinary_words(), work_words(), _ALSO_WORDS))


def _a_handle(value: str) -> bool:
    """"gregor_m_k", "tjoelker-dev", "OldTownCyclist", "cmaddox"; not "follow-up", "iPhone" or "account"."""
    value = value.lstrip("@")
    if value.lower() in ("runners", "snake_case", "camel_case", "kebab-case"):
        return False
    parts = [p for p in re.split(r"[._\-\d]+", value) if p]
    if value.startswith("live:") or re.search(r"[#_]", value) and len(value) > 4:
        return True
    if not parts or re.fullmatch(r"[\d.\-]+|v\d.*|[A-Z\-]+\d*", value) or re.search(r"\.(?:com|org|net|pdf|docx?|txt|html?|js|py|json|ya?ml|csv|png|jpe?g|exe|sh|example)$", value, _I):
        return False
    if re.search(r"\d", value) and len(value) > 5 and len(parts[0]) > 2 and not _ordinary(value):
        return True
    if re.search(r"[a-z][A-Z]", value):
        return len(value) > 8 and not re.match(r"(?:i[A-Z]|You|Tik|Git|Linked|Face|Whats|Java|Type|Power|Quick|Post|My)", value)
    if "." in value:
        return len(parts) > 1 and value.islower()
    if "-" in value:
        return not all(_ordinary(p) for p in parts) and len(value) > 7 and value.islower()
    return value.islower() and len(value) > 5 and not _ordinary(value) and not re.search(r"(?:ing|ed|ly|tion|ment|ness|able|ity|ic|al|ous|ates?)$", value)


def secrets_and_handles(text: str, seen: Sequence[Tuple[int, int, str]]) -> List[Match]:
    """Matches for letters that no find in `seen` (start, end, type) covers."""
    hidden = bytearray(len(text))
    for a, b, _ in seen:
        hidden[a:b] = b"\1" * (b - a)
    return [m for m in [*_secrets(text), *_handles(text)] if any(not hidden[i] for i in range(m.start, m.end) if text[i].isalnum())]


def _secrets(text: str) -> Iterator[Match]:
    for m in _SAID.finditer(text):
        words, link = m["v"].split(), m["link"]
        if any(_ABOUT.fullmatch(w) for w in words):
            continue
        value = m["v"].rstrip("*")
        bare, short = not re.search(r"[:=?]|is|was", link), m["label"].lower() in ("pass", "pw", "pwd", "passwd")
        # "password marmalade" says less than "password is marmalade", and "pass it on" nothing at all
        if bare and (m["about"] or len(words) > 1 and not short):
            continue
        if m["label"].lower() == "pass" and (bare or "is" in link) and words[0].isalpha() and not re.search(r"(?i)\b(?:login|user|username|wifi|admin)\b[^\n]{0,40}$", text[max(0, m.start() - 45):m.start()]):
            continue
        # "Password Reset", "password resets": the word of a heading or a form
        if bare and value.isalpha() and (not short and _ordinary(value) or value != m["v"] or not value.islower()):
            continue
        if "-" in value and all(_ordinary(w) for w in value.split("-")):
            continue
        yield Match(m.start("v"), m.start("v") + len(value), "CREDENTIAL", 0.8, "plain_password")
    for m in _TYPE.finditer(text):
        if not _ABOUT.fullmatch(m["v"]) and m["v"].lower() not in ("this", "these", "capitals", "numbers"):
            yield Match(*m.span("v"), "CREDENTIAL", 0.8, "plain_password")
    for m in _U_AND_P.finditer(text):
        yield Match(*m.span("u"), "USERNAME", 0.8, "handle")
        yield Match(*m.span("v"), "CREDENTIAL", 0.8, "plain_password")
    for m in _PAIR.finditer(text):
        known_user = m["u"].lower() in ("admin", "root", "guest", "user") or re.search(r"(?i)(?:login|credentials|wi-?fi|router)", text[max(0, m.start() - 20):m.start("v")])
        if known_user and not _ABOUT.fullmatch(m["v"]) and m["v"].lower() not in ("guest", "admin", "root", "user", "administrator", "operator", "editor", "viewer", "owner", "member", "group"):
            yield Match(*m.span("v"), "CREDENTIAL", 0.8, "plain_password")
    for m in _ROOM_CODE.finditer(text):
        # "the safe 1200 dpi setting", "Alarm 2400 models": without a word between them, the number has to end the phrase
        bare = re.fullmatch(r"(?i)(?:key ?safe|door|gate|alarm|entry|lock ?box|safe|garage|access|locker) *", m.group()[:m.start("v") - m.start()])
        if re.search(r"\d{4}|\d \d", m["v"]) and not re.fullmatch(r"(?:19|20)\d\d", m["v"]) and not (bare and re.match(r"[ \-]+\w", text[m.end("v"):])):
            yield Match(*m.span("v"), "CREDENTIAL", 0.8, "door_code")
    if re.search(r"(?i)\bwi-?fi\b|\bssid\b", text):
        for m in _NETWORK_CARD.finditer(text):
            if not any(_ABOUT.fullmatch(w) for w in m["v"].split()):
                yield Match(*m.span("v"), "CREDENTIAL", 0.8, "network_key")


def _handles(text: str) -> Iterator[Match]:
    for m in _FOLDER.finditer(text):
        if m["v"].lower() not in _NO_OWNER and not _ordinary(m["v"]):
            yield Match(*m.span("v"), "USERNAME", 0.8, "home_folder")
    if len(text) < 1500 and _SOCIAL.search(text) and not re.search(r"[{};]\s*\n|</\w+>", text):
        for m in _BARE_HANDLE.finditer(text):
            if _a_handle(m["v"]):
                yield Match(*m.span("v"), "USERNAME", 0.8, "handle")
    for pattern in _HANDLES:
        for m in pattern.finditer(text):
            if _a_handle(m["v"]):
                yield Match(*m.span("v"), "USERNAME", 0.8, "handle")
