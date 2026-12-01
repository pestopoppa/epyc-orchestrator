"""BCP-47 language normalization and per-language routing helpers for voice turns."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

DEFAULT_CASCADE_LANGUAGES: frozenset[str] = frozenset({"en", "it", "de", "fr"})

_LANGUAGE_ALIASES: Mapping[str, str] = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "it": "it",
    "ita": "it",
    "italian": "it",
    "italiano": "it",
    "de": "de",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "deutsch": "de",
    "fr": "fr",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "ja": "ja",
    "jpn": "ja",
    "japanese": "ja",
    "es": "es",
    "spa": "es",
    "spanish": "es",
    "español": "es",
    "espanol": "es",
    "pt": "pt",
    "por": "pt",
    "portuguese": "pt",
    "zh": "zh",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
    "ko": "ko",
    "kor": "ko",
    "korean": "ko",
}


def normalize_language_tag(language: str) -> str:
    """Normalize a BCP-47 tag or common language alias to lowercase hyphenated form."""
    if not isinstance(language, str):
        raise TypeError("language must be str")
    cleaned = language.strip().casefold().replace("_", "-")
    if not cleaned:
        raise ValueError("language must be a non-empty string")
    if cleaned in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[cleaned]
    parts = cleaned.split("-")
    if any(not part or not part.isalnum() for part in parts):
        raise ValueError(f"invalid language tag: {language!r}")
    primary = _LANGUAGE_ALIASES.get(parts[0], parts[0])
    if len(parts) == 1:
        return primary
    return "-".join((primary, *parts[1:]))


def primary_language_tag(language: str) -> str:
    """Return the normalized primary language subtag (for example ``de-DE`` -> ``de``)."""
    normalized = normalize_language_tag(language)
    return normalized.split("-", 1)[0]


def normalize_supported_languages(languages: Iterable[str]) -> frozenset[str]:
    """Normalize a collection of supported language codes or BCP-47 tags."""
    return frozenset(normalize_language_tag(item) for item in languages)


def language_supported(language: str, supported: frozenset[str]) -> bool:
    """Return True when ``language`` matches an entry in ``supported`` (exact or base tag)."""
    normalized = normalize_language_tag(language)
    if normalized in supported:
        return True
    primary = normalized.split("-", 1)[0]
    return primary in supported
