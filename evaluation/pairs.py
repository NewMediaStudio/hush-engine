"""Does a value stay hidden when another labelled value stands next to it?

    python -m evaluation.pairs

Filters that look at nearby words can cancel each other out: "Phone (415)
555-0147, SSN 482-91-4821" once hid neither number. The template documents
rarely put such values side by side, so this tries every pair, in both orders,
with four separators.
"""

import sys
from collections import Counter, defaultdict

VALUES = {
    "phone": ("Phone", "(415) 555-0147"),
    "phone, dashes": ("Cell", "212-555-0188"),
    "phone, intl": ("Tel", "+44 20 7946 0958"),
    "ssn": ("SSN", "482-91-4821"),
    "sin": ("SIN", "046 454 286"),
    "passport": ("Passport", "X12345678"),
    "driver's licence": ("Driver's license", "D1234567"),
    "card": ("Card", "4111 1111 1111 1111"),
    "iban": ("IBAN", "GB82 WEST 1234 5698 7654 32"),
    "account": ("Account number", "000123456789"),
    "email": ("Email", "maria.lopez@example.com"),
    "name": ("Name", "Maria Lopez"),
    "address": ("Address", "123 Main Street, Boston, MA 02110"),
    "birth date": ("DOB", "03/14/1985"),
    "ip": ("IP", "192.168.14.27"),
    "mrn": ("MRN", "MR-4482913"),
    "nhs": ("NHS number", "943 476 5919"),
}
SEPARATORS = [", ", "\n", " | ", ". "]


def leaks(detector, text, *values):
    hidden = set()
    for e in detector.analyze_text(text):
        hidden.update(range(e.start, e.end))
    return [any(i not in hidden for i in range(text.index(v), text.index(v) + len(v)) if text[i].isalnum())
            for v in values]


def run(detector):
    """Returns ({kind: leaks alone}, {(kind, neighbour): leaks out of 16})."""
    alone = {k: leaks(detector, f"{label}: {v}", v)[0] for k, (label, v) in VALUES.items()}
    beside = Counter()
    for a, (la, va) in VALUES.items():
        for b, (lb, vb) in VALUES.items():
            if a == b:
                continue
            for sep in SEPARATORS:
                for colon in (": ", " "):
                    first, second = leaks(detector, f"{la}{colon}{va}{sep}{lb}{colon}{vb}", va, vb)
                    beside[a, b] += first
                    beside[b, a] += second
    return alone, beside


def main():
    from hush_engine.detectors import PIIDetector
    alone, beside = run(PIIDetector())
    by_kind = defaultdict(list)
    for (kind, neighbour), n in beside.items():
        by_kind[kind].append((n, neighbour))
    per_kind = 16 * (len(VALUES) - 1)
    print(f"{'value':18}{'alone':>8}{'in a pair':>12}   worst neighbours")
    for kind, found in by_kind.items():
        worst = ", ".join(f"{k} {n}/16" for n, k in sorted(found, reverse=True)[:4] if n)
        print(f"{kind:18}{'LEAKS' if alone[kind] else 'hidden':>8}{sum(n for n, _ in found) / per_kind:12.0%}   {worst}")
    total = sum(beside.values()) / (per_kind * len(VALUES))
    print(f"\n{total:.1%} of values leak when they stand beside another one")
    return total


if __name__ == "__main__":
    sys.exit(0 if main() < 0.01 else 1)
