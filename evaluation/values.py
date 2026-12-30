"""Made-up personal data for evaluation documents.

Everything here is invented or drawn at random. Each split draws names, places
and domains from its own pools, so a detector cannot score well on `test` by
having memorised `dev`. Values are built from random.Random only, which keeps
the documents identical across machines and library versions.
"""

import random
import string

GIVEN = {
    "dev": """James Maria Robert Linda Wei Priya Omar Fatima Carlos Ingrid Kwame Aisha Dmitri Yuki
        Chantal Mateo Hannah Siobhan Tomasz Anjali Hassan Leila Rosa Trevor Denise Marcus Olivia
        Pierre Genevieve Arjun Mei Jamal Bridget Nadia Stefan""".split(),
    "test": """Michael Patricia Oluwaseun Xiomara Giulia Thabo Nguyen Bogdan Aoife Rajesh Soledad
        Kenji Zainab Lars Catriona Emeka Ximena Pavel Noor Desmond Beatriz Hyun-woo Mathilde
        Ravi Ewa Tariq Joanna Gareth Shanice Luc Amara Sven Dolores Ibrahim Grace""".split(),
}
FAMILY = {
    "dev": """Smith Johnson Garcia Chen Patel Hussain O'Brien Kowalski Tremblay Nakamura Mensah
        Ivanov Rodriguez Schmidt Brown Singh Al-Masri Fernandez Gagnon Lindqvist Baker Young
        Wood Bell Price Lefebvre Park Novak Rossi Banerjee""".split(),
    "test": """Williams Okonkwo Bianchi Dlamini Tran Popescu McAllister Iyer Castillo Watanabe
        Rahman Andersen Zielinska Chukwu Morales Petrov Haddad Clarke Silva Kim Bouchard Reyes
        Nowak Mahmood Evans Hill Stone Rivers Fox Delacroix-Martin""".split(),
}
STREET = {
    "dev": ["Maple", "Oak Hill", "King", "Lakeshore", "Mill", "Church", "Sherbrooke", "Dundas",
            "Pine Ridge", "Washington", "Elm", "Harbour View"],
    "test": ["Birchwood", "Queen", "St. Clair", "Rosewood", "Old Post", "Granville", "Jefferson",
             "Willow Creek", "Bathurst", "Cedar Point", "Marine", "High"],
}
SUFFIX = {
    "dev": ["Street", "St", "Avenue", "Ave.", "Road", "Drive", "Blvd", "Lane", "Court"],
    "test": ["Street", "St.", "Ave", "Rd", "Dr.", "Boulevard", "Crescent", "Way", "Place", "Terrace"],
}
PLACE = {
    "dev": [("Austin", "TX", "787"), ("Boston", "MA", "021"), ("Denver", "CO", "802"), ("Toronto", "ON", "M5V"),
            ("Montreal", "QC", "H3B"), ("Seattle", "WA", "981"), ("Ottawa", "ON", "K1P"), ("Miami", "FL", "331")],
    "test": [("Portland", "OR", "972"), ("Tucson", "AZ", "857"), ("Raleigh", "NC", "276"), ("Vancouver", "BC", "V6B"),
             ("Halifax", "NS", "B3J"), ("Columbus", "OH", "432"), ("Hamilton", "ON", "L8P"), ("Boise", "ID", "837")],
}
DOMAIN = {
    "dev": ["example.com", "mailbox.org", "northwind.ca", "acme-legal.com", "gmail.com", "clinic.example.net"],
    "test": ["example.org", "outlook.com", "harbourhealth.ca", "fenwick-law.co.uk", "proton.me", "uni.example.edu"],
}
COMPANY = {
    "dev": ["Northwind Logistics Inc.", "Baxter & Cole LLP", "Meridian Health Group", "Tremblay Construction Ltd."],
    "test": ["Harbour Dental Corp.", "Osprey Capital Partners LLC", "Kestrel Foods Limited", "Dunmore & Finch LLP"],
}
MONTHS = """January February March April May June July August September October November December""".split()


def luhn_digit(digits: str) -> str:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    return str(-total % 10)


class Values:
    """Draws one value per entity type. Types are the evaluation's own names."""

    def __init__(self, split: str, rng: random.Random):
        self.split = split
        self.r = rng

    def _pick(self, pool):
        return self.r.choice(pool[self.split])

    def _digits(self, n):
        return "".join(self.r.choice(string.digits) for _ in range(n))

    def _chars(self, n, alphabet=string.ascii_letters + string.digits):
        return "".join(self.r.choice(alphabet) for _ in range(n))

    # --- people and contact -------------------------------------------------
    def PERSON(self):
        given, family = self._pick(GIVEN), self._pick(FAMILY)
        style = self.r.random()
        if style < 0.10:
            return f"{given} {self.r.choice(string.ascii_uppercase)}. {family}"
        if style < 0.18:
            return f"{family}, {given}"
        if style < 0.24:
            return f"{given} {family}".upper()
        return f"{given} {family}"

    def GIVEN_NAME(self):
        return self._pick(GIVEN)

    def EMAIL(self):
        given, family = self._pick(GIVEN).lower(), self._pick(FAMILY).lower().replace("'", "")
        local = self.r.choice([f"{given}.{family}", f"{given[0]}{family}", f"{family}{self._digits(2)}", f"{given}_{family}"])
        return f"{local}@{self._pick(DOMAIN)}"

    def PHONE(self):
        area = self.r.choice(["416", "514", "212", "415", "604", "303", "617", "206"])
        rest = f"{self.r.randint(200, 999)}", self._digits(4)
        return self.r.choice([
            f"({area}) {rest[0]}-{rest[1]}", f"{area}-{rest[0]}-{rest[1]}", f"+1 {area} {rest[0]} {rest[1]}",
            f"{area}.{rest[0]}.{rest[1]}", f"+44 20 7{self._digits(3)} {self._digits(4)}",
        ])

    def _postal(self, prefix):
        if prefix.isdigit():
            return prefix + self._digits(2)
        return f"{prefix} {self._digits(1)}{self.r.choice('ABCEGHJKLMNPRSTVWXYZ')}{self._digits(1)}"

    def _street(self):
        unit = self.r.choice(["", "", "", f", Apt {self.r.randint(1, 40)}", f", Suite {self.r.randint(100, 900)}"])
        return f"{self.r.randint(2, 9999)} {self._pick(STREET)} {self._pick(SUFFIX)}{unit}"

    def ADDRESS(self):
        city, region, prefix = self._pick(PLACE)
        return f"{self._street()}, {city}, {region} {self._postal(prefix)}"

    def ADDRESS_LINES(self):
        city, region, prefix = self._pick(PLACE)
        return f"{self._street()}\n{city}, {region}  {self._postal(prefix)}"

    def COMPANY(self):
        return self._pick(COMPANY)

    # --- dates, ages ----------------------------------------------------------
    def DATE(self):
        y, m, d = self.r.randint(1938, 2025), self.r.randint(1, 12), self.r.randint(1, 28)
        return self.r.choice([
            f"{y}-{m:02d}-{d:02d}", f"{m:02d}/{d:02d}/{y}", f"{MONTHS[m - 1]} {d}, {y}", f"{d} {MONTHS[m - 1][:3]} {y}",
        ])

    def AGE(self):
        return str(self.r.randint(19, 97))

    # --- numbers ----------------------------------------------------------------
    def SSN(self):
        return f"{self.r.randint(100, 665)}-{self.r.randint(10, 99)}-{self.r.randint(1000, 9999)}"

    def CARD(self):
        body = self.r.choice(["4", "51", "53"])
        body += self._digits(15 - len(body))
        n = body + luhn_digit(body)
        return self.r.choice([n, " ".join(n[i:i + 4] for i in range(0, 16, 4)), "-".join(n[i:i + 4] for i in range(0, 16, 4))])

    def BANK_ACCOUNT(self):
        return self._digits(self.r.choice([9, 10, 12]))

    def IBAN(self):
        bban = "NWBK" + self._digits(14)
        rearranged = "".join(str(int(c, 36)) for c in bban + "GB00")
        iban = f"GB{98 - int(rearranged) % 97:02d}{bban}"
        return self.r.choice([iban, " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))])

    def IP(self):
        return ".".join(str(self.r.randint(11, 240)) for _ in range(4))

    def MRN(self):
        return self.r.choice([self._digits(8), f"{self._chars(2, string.ascii_uppercase)}{self._digits(6)}"])

    def HEALTH_PLAN(self):
        return f"{self._chars(3, string.ascii_uppercase)}{self._digits(9)}"

    def PASSPORT(self):
        return f"{self._chars(2, string.ascii_uppercase)}{self._digits(6)}"

    # --- IDs added in 1.13 ------------------------------------------------------
    def OHIP(self):
        body = self.r.choice("123456789") + self._digits(8)
        n = body + luhn_digit(body)
        return f"{n[:4]}-{n[4:7]}-{n[7:]}-{self._chars(2, 'ABCDEFGHJKMNPQRTVWXY')}"

    def RAMQ(self):
        name = (self._pick(FAMILY).upper().replace("'", "").replace("-", "") + "XXX")[:3] + self._pick(GIVEN)[0].upper()
        month = self.r.randint(1, 12) + self.r.choice([0, 50])
        return f"{name} {self.r.randint(30, 99)}{month:02d} {self.r.randint(1, 28):02d}{self._digits(2)}"

    def A_NUMBER(self):
        d = self._digits(9)
        return self.r.choice([f"A{d}", f"A {d[:3]} {d[3:6]} {d[6:]}", f"A{d[:3]}-{d[3:6]}-{d[6:]}"])

    def PAN(self):
        up = string.ascii_uppercase
        return f"{self._chars(3, up)}P{self._chars(1, up)}{self.r.randint(1, 9999):04d}{self._chars(1, up)}"

    def CURP(self):
        from stdnum.mx import curp
        consonants = "BCDFGHJKLMNPQRSTVWXYZ"
        body = (f"{self.r.choice(consonants)}{self.r.choice('AEIOU')}{self._chars(2, consonants)}"
                f"{self.r.randint(40, 99)}{self.r.randint(1, 12):02d}{self.r.randint(1, 28):02d}"
                f"{self.r.choice('HM')}{self.r.choice(['DF', 'JC', 'NL', 'OC'])}{self._chars(3, consonants)}0")
        return body + curp.calc_check_digit(body + "0")

    def MRZ(self):
        family = self._pick(FAMILY).upper().replace("'", "").replace("-", "<")
        line1 = f"P<CAN{family}<<{self._pick(GIVEN).upper().replace('-', '<')}".ljust(44, "<")[:44]
        doc = f"{self._chars(2, string.ascii_uppercase)}{self._digits(6)}<"
        birth, expiry = f"{self.r.randint(40, 99)}0{self.r.randint(1, 9)}1{self.r.randint(0, 9)}", f"3{self._digits(1)}0615"
        def check(s):
            return str(sum((0 if c == "<" else int(c, 36)) * (7, 3, 1)[i % 3] for i, c in enumerate(s)) % 10)
        a, b, c, opt = doc + check(doc), birth + check(birth), expiry + check(expiry), "<" * 14 + "0"
        return f"{line1}\n{a}CAN{b}{self.r.choice('MF')}{c}{opt}{check(a + b + c + opt)}"

    def ETH_WALLET(self):
        return "0x" + self._chars(40, "0123456789abcdef")

    def SEED_PHRASE(self):
        words = """abandon ability able about above absent absorb abstract absurd abuse access accident
            account accuse achieve acid acoustic acquire across act action actor actress actual""".split()
        return " ".join(self.r.choice(words) for _ in range(12))

    # --- developer keys (random, never valid) -------------------------------------
    def API_KEY(self):
        token = string.ascii_letters + string.digits + "_-"
        up = string.ascii_uppercase + string.digits
        return self.r.choice([
            lambda: "sk-" + "proj-" + self._chars(120, token) + "A",
            lambda: "sk-" + "ant-api03-" + self._chars(93, token) + "AA",
            lambda: "sk-" + "or-v1-" + self._chars(64, "0123456789abcdef"),
            lambda: "glp" + "at-" + self._chars(20),
            lambda: "github_" + "pat_" + self._chars(22) + "_" + self._chars(59),
            lambda: "gh" + "p_" + self._chars(36),
            lambda: "AK" + "IA" + self._chars(16, up),
            lambda: "SG" + "." + self._chars(22) + "." + self._chars(43),
            lambda: "xox" + "b-" + self._digits(12) + "-" + self._digits(12) + "-" + self._chars(24),
            lambda: "eyJ" + self._chars(33) + ".eyJ" + self._chars(70) + "." + self._chars(43),
            lambda: "h" + "f_" + self._chars(34, string.ascii_letters),
        ])()

    # --- sensitive categories, always next to a label ---------------------------------
    def SENSITIVE(self):
        return self.r.choice(SENSITIVE)[self.split == "test"]


SENSITIVE = [("Roman Catholic", "Sikh"), ("asylum seeker", "permanent resident"), ("bisexual", "gay"),
             ("Hispanic", "South Asian"), ("Liberal Party", "Green Party"), ("Teamsters Local 938", "Unifor Local 444"),
             ("pregnant, 14 weeks", "pregnant, 30 weeks"), ("one conviction, 2011", "assault charge, 2016"),
             ("BRCA1 positive", "Huntington gene carrier")]
SENSITIVE_LABELS = ["Religion", "Immigration status", "Sexual orientation", "Ethnicity", "Political affiliation",
                    "Union membership", "Pregnancy status", "Criminal record", "Genetic test result"]
