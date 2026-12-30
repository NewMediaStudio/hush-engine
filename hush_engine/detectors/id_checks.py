"""Check national IDs that python-stdnum does not cover, and load the ones it does.

python-stdnum has no module for UK National Insurance numbers, Singapore NRIC/FIN
or the Japanese personal My Number. The rules here come from the public
specifications: HMRC manual NIM39110, the published NRIC/FIN check letter scheme,
and Japan's My Number ordinance (Ordinance 85 of 2014, article 5).
"""

import importlib
import re
from typing import Callable, Dict, Optional


def uk_nino(value: str) -> bool:
    """Format and prefix only: a National Insurance number has no check digit."""
    v = re.sub(r"[\s\-.]", "", value).upper()
    return bool(re.fullmatch(r"(?!BG|GB|KN|NK|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\d{6}[A-D]", v))


def singapore_nric(value: str) -> bool:
    v = re.sub(r"[\s\-.]", "", value).upper()
    if not re.fullmatch(r"[STFGM]\d{7}[A-Z]", v):
        return False
    total = sum(int(d) * w for d, w in zip(v[1:8], (2, 7, 6, 5, 4, 3, 2)))
    total += {"T": 4, "G": 4, "M": 3}.get(v[0], 0)
    letters = {"S": "JZIHGFEDCBA", "T": "JZIHGFEDCBA", "F": "XWUTRQPNMLK", "G": "XWUTRQPNMLK", "M": "XWUTRQPNJLK"}
    return letters[v[0]][total % 11] == v[8]


def japan_my_number(value: str) -> bool:
    v = re.sub(r"[\s\-.]", "", value)
    if not re.fullmatch(r"\d{12}", v) or len(set(v)) == 1:
        return False
    total = sum(int(d) * (n + 1 if n <= 6 else n - 5) for n, d in enumerate(reversed(v[:11]), 1))
    return int(v[11]) == (0 if total % 11 <= 1 else 11 - total % 11)


OWN: Dict[str, Callable[[str], bool]] = {"GB": uk_nino, "SG": singapore_nric, "JP": japan_my_number}


def stdnum_check(module: str) -> Optional[Callable[[str], bool]]:
    """The check for one country, or None if this version of python-stdnum lacks it."""
    try:
        return importlib.import_module(f"stdnum.{module}").is_valid
    except ImportError:
        return None
