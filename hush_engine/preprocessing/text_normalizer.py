"""
Text normalization and encoded PII detection for evasion defense.

This module provides preprocessing functions to handle:
- Unicode normalization (fullwidth characters, zero-width spaces)
- Encoded PII detection (Base64, URL-encoded, Hex-encoded strings)
"""

import base64
import re
import unicodedata
from bisect import bisect_left, bisect_right
from typing import List, Optional, Tuple
from urllib.parse import unquote

# U+200B-200F: zero-width spaces, joiners and direction marks. U+2060: word
# joiner. U+FEFF: BOM. All of them can break regex patterns invisibly.
_INVISIBLE = re.compile(r'[\u200b-\u200f\u2060\ufeff]')
# U+2010-2015: hyphen, non-breaking hyphen, figure/en/em dash, horizontal bar.
_DASHES = re.compile(r'[\u2010-\u2015]')
_NEEDS_WORK = re.compile(r'[\u200b-\u200f\u2060\ufeff\u2010-\u2015]|[^\S\n ]| {2,}')


# Digits of Arabic, Persian, Hindi and Thai writing, as 0 to 9
_DIGITS = {ord(c): str(i) for row in ("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9",
                                      "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f", "\u0e50\u0e51\u0e52\u0e53\u0e54\u0e55\u0e56\u0e57\u0e58\u0e59") for i, c in enumerate(row)}
_OTHER_DIGIT = re.compile("[\u0660-\u0669\u06f0-\u06f9\u0966-\u096f\u0e50-\u0e59]")
# Chinese, Japanese and Korean put no space around a number or an email address
_NO_SPACES = "\u3041-\u309f\u30a1-\u30fa\u30fc\u3400-\u9fff\uac00-\ud7a3"
_GLUED = re.compile(rf"(?<=[{_NO_SPACES}])(?=(?=[\w.\-]*\d)[A-Za-z0-9][A-Za-z0-9.\-]{{7,}}|[A-Za-z0-9][\w.+\-]*@[A-Za-z0-9])", re.ASCII)
_GLUED_END = re.compile(rf"(?:(?<![A-Za-z0-9])(?=[\w.\-]*\d)[A-Za-z0-9][A-Za-z0-9.\-]{{6,}}[A-Za-z0-9]|@[A-Za-z0-9.\-]+\.[A-Za-z]{{2,}})(?=[{_NO_SPACES}])", re.ASCII)


class OffsetMap:
    """Maps character spans in normalized text back to the original text."""

    def __init__(self, starts: List[int], ends: List[int], original_length: int):
        self._starts = starts
        self._ends = ends
        self._original_length = original_length

    def to_original(self, start: int, end: int) -> Tuple[int, int]:
        """Return the original span covering normalized characters [start, end)."""
        if not self._starts:
            return 0, 0
        if start >= len(self._starts):
            return self._original_length, self._original_length
        original_start = self._starts[start]
        if end <= start:
            return original_start, original_start
        return original_start, self._ends[min(end, len(self._ends)) - 1]

    def to_normalized(self, start: int, end: int) -> Tuple[int, int]:
        """Return the normalized span covering original characters [start, end)."""
        return bisect_right(self._ends, start), bisect_left(self._starts, end)


def _clusters(text: str):
    """Yield (start, end) of each base character with its combining marks.

    NFKC can compose a base character with the marks after it, so they have to
    be normalized together. Hangul vowels and finals compose the same way.
    """
    start = 0
    for i in range(1, len(text)):
        ch = text[i]
        if unicodedata.category(ch)[0] == 'M' or '\u1160' <= ch <= '\u11ff':
            continue
        yield start, i
        start = i
    if text:
        yield start, len(text)


def _normalize(text: str) -> Tuple[str, Optional[OffsetMap]]:
    """
    Normalize text for PII detection and keep track of where it came from.

    Handles common evasion techniques:
    - Fullwidth characters (＠ → @, ０ → 0)
    - Zero-width characters that break patterns
    - Unusual dashes and inconsistent whitespace (newlines are preserved)

    Returns:
        (normalized, offsets). offsets is None when nothing changed, in which
        case positions are already correct.
    """
    if not text or (unicodedata.is_normalized('NFKC', text) and not _NEEDS_WORK.search(text)):
        return text, None

    chars: List[str] = []
    starts: List[int] = []
    ends: List[int] = []
    for start, end in _clusters(text):
        for ch in unicodedata.normalize('NFKC', text[start:end]):
            if _INVISIBLE.match(ch):
                continue
            if _DASHES.match(ch):
                ch = '-'
            elif ch != '\n' and ch.isspace():
                if chars and chars[-1] == ' ':
                    ends[-1] = end
                    continue
                ch = ' '
            chars.append(ch)
            starts.append(start)
            ends.append(end)

    return ''.join(chars), OffsetMap(starts, ends, len(text))


def normalize_with_offsets(text: str) -> Tuple[str, Optional[OffsetMap]]:
    """Normalize text and keep track of where it came from. See _normalize.

    Digits of other writing systems become 0 to 9, and a number or an email address that touches
    Chinese, Japanese or Korean letters is set apart with a space, so that every detector sees it.
    """
    clean, offsets = _normalize(text)
    if clean.isascii():
        return clean, offsets
    if _OTHER_DIGIT.search(clean):
        clean = clean.translate(_DIGITS)
    cuts = sorted({m.start() for m in _GLUED.finditer(clean)} | {m.end() for m in _GLUED_END.finditer(clean)})
    if not cuts:
        if offsets is None and clean != text:
            offsets = OffsetMap(list(range(len(text))), list(range(1, len(text) + 1)), len(text))
        return clean, offsets
    begin = offsets._starts if offsets else list(range(len(clean)))
    finish = offsets._ends if offsets else list(range(1, len(clean) + 1))
    chars, starts, ends, last = [], [], [], 0
    for cut in [*cuts, len(clean)]:
        chars.append(clean[last:cut])
        starts += begin[last:cut]
        ends += finish[last:cut]
        if cut < len(clean):
            chars.append(" ")
            starts.append(begin[cut])
            ends.append(begin[cut])
        last = cut
    return "".join(chars), OffsetMap(starts, ends, len(text))


def normalize_text(text: str) -> str:
    """Normalize text for PII detection. See normalize_with_offsets."""
    return normalize_with_offsets(text)[0]


def decode_and_scan(text: str) -> List[Tuple[str, str, int, int]]:
    """
    Find and decode potential encoded strings in text.

    Detects PII hidden in:
    - Base64 encoded strings
    - URL-encoded strings (percent encoding)
    - Hex-encoded strings

    Args:
        text: Text to scan for encoded content

    Returns:
        List of tuples: (encoding_type, decoded_text, start_pos, end_pos)
    """
    findings = []

    if not text:
        return findings

    # Base64 pattern: minimum 20 chars to avoid false positives
    # Must be valid base64 alphabet with optional padding
    base64_pattern = re.compile(r'[A-Za-z0-9+/]{20,}={0,2}')
    for match in base64_pattern.finditer(text):
        decoded = _try_decode_base64(match.group())
        if decoded:
            findings.append(('base64', decoded, match.start(), match.end()))

    # URL-encoded pattern: sequences of %XX (at least 3 to be meaningful)
    url_pattern = re.compile(r'(?:%[0-9A-Fa-f]{2}){3,}')
    for match in url_pattern.finditer(text):
        decoded = _try_decode_url(match.group())
        if decoded:
            findings.append(('url', decoded, match.start(), match.end()))

    # Hex pattern: continuous hex digits (min 16 for 8 bytes)
    # Optional 0x prefix
    hex_pattern = re.compile(r'(?:0x)?([0-9A-Fa-f]{16,})')
    for match in hex_pattern.finditer(text):
        decoded = _try_decode_hex(match.group(1))
        if decoded:
            findings.append(('hex', decoded, match.start(), match.end()))

    return findings


def _try_decode_base64(encoded: str) -> Optional[str]:
    """
    Attempt to decode a Base64 string.

    Args:
        encoded: Potential Base64 string

    Returns:
        Decoded string if valid UTF-8, None otherwise
    """
    try:
        # Add padding if needed
        padding = 4 - (len(encoded) % 4)
        if padding != 4:
            encoded += '=' * padding

        decoded_bytes = base64.b64decode(encoded, validate=True)
        decoded = decoded_bytes.decode('utf-8', errors='strict')

        # Sanity check: must be printable and meaningful
        if len(decoded) > 4 and decoded.isprintable():
            return decoded
    except Exception:
        pass

    return None


def _try_decode_url(encoded: str) -> Optional[str]:
    """
    Attempt to decode a URL-encoded string.

    Args:
        encoded: Potential percent-encoded string

    Returns:
        Decoded string if different from input, None otherwise
    """
    try:
        decoded = unquote(encoded)
        # Only return if decoding actually changed something
        if decoded != encoded and len(decoded) > 2:
            return decoded
    except Exception:
        pass

    return None


def _try_decode_hex(hex_string: str) -> Optional[str]:
    """
    Attempt to decode a hex string to UTF-8.

    Args:
        hex_string: Hex string (without 0x prefix)

    Returns:
        Decoded string if valid UTF-8, None otherwise
    """
    try:
        # Must have even number of characters
        if len(hex_string) % 2 != 0:
            return None

        decoded_bytes = bytes.fromhex(hex_string)
        decoded = decoded_bytes.decode('utf-8', errors='strict')

        # Sanity check: must be printable and meaningful
        if len(decoded) > 4 and decoded.isprintable():
            return decoded
    except Exception:
        pass

    return None


def normalize_and_decode(text: str) -> Tuple[str, List[Tuple[str, str, int, int]]]:
    """
    Full preprocessing pipeline: normalize text and find encoded PII.

    Args:
        text: Raw input text

    Returns:
        Tuple of (normalized_text, encoded_findings)
    """
    normalized = normalize_text(text)
    encoded = decode_and_scan(normalized)
    return normalized, encoded
