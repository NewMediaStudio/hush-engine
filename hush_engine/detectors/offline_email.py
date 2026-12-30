"""Email recognizer that validates domains without touching the network.

Presidio's EmailRecognizer calls ``tldextract.extract``, whose default extractor
downloads the public suffix list on first use. On a stalled connection that call
blocks detection indefinitely, and it breaks the promise that Hush runs offline.
tldextract ships a snapshot of the same list, which is all we need to tell a
plausible domain from a fake one.
"""

from functools import lru_cache

import tldextract
from presidio_analyzer.predefined_recognizers import EmailRecognizer


@lru_cache(maxsize=1)
def _bundled_extractor() -> tldextract.TLDExtract:
    return tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, fallback_to_snapshot=True)


class OfflineEmailRecognizer(EmailRecognizer):
    """Presidio's email patterns, validated against tldextract's bundled list."""

    def validate_result(self, pattern_text: str) -> bool:
        return bool(_bundled_extractor()(pattern_text).fqdn)
