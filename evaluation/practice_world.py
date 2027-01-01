"""Whole addresses in the forms of many countries, in a few plain surroundings.

    python -m evaluation --split world          tune on these
    python -m evaluation --split world-check    other forms: scores only

In a form, W is an invented name, 9 a digit, A a capital letter, N a house number.
"""

import random
import re
from typing import List

from .documents import Document
from .practice import _Maker

FORMS = {
    "tune": [
        "Level N, N W Street, W NSW 2999", "N/N W Road, W VIC 3999, Australia", "Flat NB, W Towers, Sector N, W 999999", "Plot No. N, W Road, W 999 999, India", "No. N, Jalan W, 99999 W, Malaysia",
        "N-N-N W, W-ku, Tokyo 999-9999", "Av. W N, W - SP, 99999-999", "Rua W, nº N, 2º andar, 9999-999 W", "Carrera N # N-N, W, Colombia", "C/ W, N, 3º, 99999 W", "W-W-Allee N, 99999 W", "Am W N, 99999 W, Germany",
        "Via W, N, 99999 W (AA), Italy", "N ter rue de W, 99999 W Cedex", "Wstraat N bus 9, 9999 W, Belgium", "Wgatan N, 999 99 W, Sweden", "W 9 B 12, 00999 W, Finland", "Str. W nr. N, W, Romania",
        "ul. W N m. 9, 99-999 W", "N W Street, W, Co. W, Ireland", "Apt N, N W Ave, W, ON A9A 9A9", "N W St, Apt 9B\nW, NY 99999-9999", "c/o W W, N W Drive, W, TX 99999", "N W Rd W FL 99999", "Bldg 9, N W Pkwy, W, CA 99999, U.S.A.",
        "Blk N W Road #09-99, Singapore 999999", "House N, Road 9, W, Dhaka 9999", "P.O. Box 9999, W 99999, Kenya",
    ],
    "check": [
        "Suite N, Level 9, N W Parade, W QLD 4999", "Unit 9/N W Avenue, W WA 6999", "N, W Apartments, W Nagar, W - 999999", "H.No. N, W Colony, W 999999, India", "Lot N, Lorong W, 99999 W, Malaysia",
        "9-N-N W, W City, Osaka 999-9999, Japan", "Rua W, N - W, W - RJ, 99999-999", "Travessa do W N, 9999-999 W, Portugal", "Calle N No. N-N, W, Colombia", "Avda. W N, 9º A, 99999 W", "W-Straße Na, 99999 W am Main", "Zum W N, 99999 W, Germany",
        "Corso W N, 99999 W AA", "N bis avenue du W, 99999 W, France", "Wlaan N, 9999 W, Belgium", "Wvej N, 9999 W, Denmark", "Wkatu 9 A 12, 00999 W", "Bd. W nr. N, W 999999, Romania",
        "al. W N/9, 99-999 W, Poland", "N W Terrace, W, Dublin 9", "N W Crescent, Unit 99, W, BC A9A 9A9", "N W Ln #9\nW, IL 99999", "Attn W W, N W Court, W, GA 99999", "N W Blvd W OH 99999", "N W Way, Fl 9, W, WA 99999 USA",
        "N W Avenue #09-99, Singapore 999999", "Plot N, W Close, W, Lagos, Nigeria", "Private Bag 9999, W 9999, New Zealand",
    ],
}
_AROUND = {
    "tune": ["Address: {}", "Please send the contract to {}.", "The tenant lives at {} and pays monthly.", '{{"address": "{}"}}'.replace("{{", "{").replace("}}", "}"), "Name: on file\n{}\n\nDear customer,"],
    "check": ["Home address: {}", "The parcel went to {}.", "She has been registered at {} since May.", "address=\"{}\" verified=yes", "Deliver to\n{}\n\nThank you."],
}
_SLOT = re.compile(r"(?<![A-Za-z])W(?!A\b)|(?<![A-Za-z])N(?=[ ,\-/#B]|a[ ,]|$)|9|(?<![A-Za-z])A(?=9|A?\)|A?$)|(?<=9)A(?=9)|(?<=[( ]A)A")
WORLD = ["world", "world-check"]


def world(split: str) -> List[Document]:
    half = "check" if split.endswith("-check") else "tune"
    docs = []
    for t, form in enumerate(FORMS[half]):
        rng = random.Random(f"{split}/{t}")
        make = _Maker(half, rng)

        def value(m):
            piece = m.group()
            return {"W": make.word, "N": lambda: str(rng.randint(2, 240)), "9": lambda: str(rng.randint(1, 9)), "A": lambda: rng.choice("ABCEGHKLMNPRSTVX")}[piece]()
        for i, around in enumerate(_AROUND[half]):
            address = _SLOT.sub(value, form)
            a, b = around.split("{}")
            docs.append(Document(f"{'check-' * (half == 'check')}{split}-{t}-{i}", a + address + b, [(len(a), len(a) + len(address), "FULL")], f"{split}-{t}", ["world"]))
    return docs
