"""A title or a rank before a hidden name goes with it, in every language.

English hides "Dr. Karen Whitfield" and "Sergeant Whitfield" whole. Here "النقيب طارق الحسيني", "श्री राजेश कुमार",
"Капитан Иван Петров" and "Dr. 박지현" follow: who reads only a rank beside a black bar still learns something.
Words for a job or a part that a person plays (customer, patient, manager) stay, and so do titles without a name.
"""

import re

_ARABIC = (
    r"(?:(?:[وفبك]?ال|لل|و)?(?:سيد[ةه]?|آنس[ةه]|دكتور[ةه]?|أستاذ[ةه]?|استاذ[ةه]?|بروفيسور[ةه]?|مهندس[ةه]?|شيخ[ةه]?|حاج[ةه]?|محامي[ةه]?|محقق[ةه]?|ضابط[ةه]?|مفتش[ةه]?|شرطي[ةه]?|جندي|عريف|رقيب|ملازم|نقيب|عقيد)|"
    # Words of every day without the article: "a father", "a dean", "a pioneer"
    r"(?:[وفبك]?ال|لل)(?:قاضي[ةه]?|مستشار[ةه]?|رائد|مقدم|عميد|لواء|أب|أخت|قس|مطران|إمام|امام|أمير[ةه]?))(?:[ ](?:أول|الأول|ثان|الثاني))?|(?:د|أ|م|أ\.د|ا\.د)\.")
_RUSSIAN = (
    r"г-н[ау]?|г-ж[аеуи]|господин(?:а|у|ом|е)?|госпож(?:а|и|е|у|ой)|д-р|доктор(?:а|у|ом|е)?|профессор(?:а|у|ом|е)?|проф\.|академик(?:а|у|ом|е)?|(?:(?:старш|младш)(?:ий|его|ему|им)[ ])?(?:лейтенант|сержант)(?:а|у|ом|е)?|"
    r"ефрейтор(?:а|у|ом|е)?|прапорщик(?:а|у|ом|е)?|капитан(?:а|у|ом|е)?|майор(?:а|у|ом|е)?|(?:под)?полковник(?:а|у|ом|е)?|генерал(?:а|у|ом|е)?|следовател(?:ь|я|ю|ем|е)|судь(?:я|и|е|ю|ёй|ей)|адвокат(?:а|у|ом|е)?|от(?:ец|ца|цу|цом)|сестр(?:а|ы|е|у|ой)")
_HINDI = r"श्री|श्रीमती|श्रीमान|सुश्री|कुमारी|डॉ\.?|डॉक्टर|प्रो\.?|प्रोफ़ेसर|प्रोफेसर|पंडित|न्यायमूर्ति|न्यायाधीश|एडवोकेट|अधिवक्ता|इंस्पेक्टर|सब-इंस्पेक्टर|निरीक्षक|उप-निरीक्षक|हवलदार|कांस्टेबल|सिपाही|कप्तान|कैप्टन|मेजर|कर्नल|जनरल|लेफ्टिनेंट"
# Written in English inside a text of another script: "Dr. 박지현"
_ENGLISH = (r"(?-i:(?:Mr|Mrs|Ms|Mx|Dr|Prof|Det|Sgt|Lt|Capt|Cpl|Col|Maj|Insp|Rev|Hon)\.?|Miss|Sir|Madam|Doctor|Professor|"
            r"Officer|Detective|Sergeant|Lieutenant|Captain|Colonel|Major|Inspector|Constable|Judge|Justice|Sheikh|Father|Sister|Attorney)")
_WESTERN = (
    # Spanish, Portuguese, Italian, French
    r"sr\.?|sra\.?|srta\.?|dra?\.?|don|doña|señor(?:a|ita)?|doctora?|senhor(?:a|ita)?|dom|dona|doutora?|prof\.?ª?|profa\.?|profesora?|professora?|sig\.(?:ra|na)?|signor(?:e|a|ina)?|dott\.(?:ssa)?|dottor(?:e|essa)?|avv\.|ing\.|professor(?:e|essa)|"
    r"mme|mlle|mm?\.|monsieur|madame|mademoiselle|docteure?|professeure?|ma[iî]tre|(?-i:Me)|capit[aá]n|capit[aã]o|capitano|capitaine|sargento|sergente|sergent|teniente|tenente|lieutenant|cabo|coronel|colonnello|colonel|comandante|commandant|inspector(?:a)?|inspe(?:c)?tora?|ispettore|ispettrice|inspect(?:eur|rice)|comisario|comiss[aá]rio|commissario|commissaire|juez|jueza|juiz|juíza|giudice|juge|padre|père|"
    # German, Dutch
    r"herrn?|frau|hr\.|fr\.|doktor|professorin|hauptmann|oberst|leutnant|feldwebel|kommissar(?:in)?|hauptkommissar(?:in)?|oberkommissar(?:in)?|richter(?:in)?|rechtsanw[aä]lt(?:in)?|pfarrer(?:in)?|pater|dhr\.?|mevr?\.?|mw\.?|mevrouw|meneer|de heer|drs\.?|mr\.|kapitein|sergeant|luitenant|kolonel|inspecteur|rechter|advocaat|pastoor")
# Arabic and Hindi words end in marks that are no letters for Python
_EDGE = r"(?<![\w\u0610-\u061a\u064b-\u065f\u0900-\u0903\u093a-\u094f.\-])"
_ABROAD = re.compile(rf"{_EDGE}(?:(?:{_ARABIC}|{_RUSSIAN}|{_HINDI}|{_ENGLISH})[ \u00a0]{{0,2}}){{1,3}}$", re.IGNORECASE)
_IN_LATIN = re.compile(rf"{_EDGE}(?:(?:{_WESTERN}|{_ENGLISH})[ \u00a0]{{1,2}}){{1,3}}$", re.IGNORECASE)
_OTHER_LETTERS = re.compile(r"[\u0370-\u1fff\u3040-\u9fff\uac00-\ud7a3]")


def with_titles(text: str, entities, language) -> None:
    """Moves the start of each person in `entities` before the titles. `language` tells the language, None for English."""
    if not language and not _OTHER_LETTERS.search(text):
        return
    for e in entities:
        if e.entity_type != "PERSON" or (e.pattern_name or "").startswith("encoded_") or not re.search(r"[^\W\d_]", e.text):
            continue
        found = (_IN_LATIN if language else _ABROAD).search(text, max(0, e.start - 50), e.start)
        if found and text[e.start - 1] in " \u00a0.":
            e.start = found.start()
            e.text = text[e.start:e.end]
