# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row-scoped language guidance for native-script to Latin Romanization."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_ROMANIZATION_PROMPT = Path(__file__).parent / "prompts" / "romanization_prompt.md"
DEFAULT_ROMANIZATION_LANGUAGE_RULES = Path(__file__).parent / "prompts" / "romanization_language_rules.json"

ROMANIZATION_LANGUAGE_NAMES = {
    "ar": "Arabic",
    "as": "Assamese",
    "bn": "Bengali",
    "brx": "Bodo",
    "doi": "Dogri",
    "en": "English",
    "fa": "Persian",
    "gu": "Gujarati",
    "hi": "Hindi",
    "id": "Indonesian",
    "kn": "Kannada",
    "kok": "Konkani",
    "ks": "Kashmiri",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "ms": "Malay",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "tl": "Tagalog",
    "ur": "Urdu",
}
_ALIASES = dict(
    zip(
        (
            "ara",
            "asm",
            "ben",
            "eng",
            "fas",
            "guj",
            "hin",
            "ind",
            "kan",
            "kas",
            "mal",
            "mar",
            "msa",
            "nep",
            "ori",
            "pan",
            "san",
            "snd",
            "sid",
            "tam",
            "tel",
            "tgl",
            "urd",
        ),
        (
            "ar",
            "as",
            "bn",
            "en",
            "fa",
            "gu",
            "hi",
            "id",
            "kn",
            "ks",
            "ml",
            "mr",
            "ms",
            "ne",
            "or",
            "pa",
            "sa",
            "sd",
            "sd",
            "ta",
            "te",
            "tl",
            "ur",
        ),
        strict=True,
    )
)


def normalize_romanization_language(value: str) -> str:
    """Accept source ISO codes, common ISO-3 aliases and locale suffixes."""
    if not isinstance(value, str) or not value.strip():
        message = "Romanization requires a non-empty source language"
        raise ValueError(message)
    code = value.strip().lower().replace("_", "-").split("-", 1)[0]
    names = {name.lower(): key for key, name in ROMANIZATION_LANGUAGE_NAMES.items()}
    return _ALIASES.get(code, names.get(code, code))


def load_romanization_language_rules(path: str | Path = DEFAULT_ROMANIZATION_LANGUAGE_RULES) -> dict[str, str]:
    """Load a nonempty language->text mapping without requiring key order."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        message = f"Romanization language rules must be a nonempty JSON object: {path}"
        raise ValueError(message)
    rules = {}
    for key, value in raw.items():
        code = normalize_romanization_language(key)
        if not isinstance(value, str) or not value.strip():
            message = f"Romanization language rule {key!r} must be nonempty text"
            raise ValueError(message)
        if code in rules:
            message = f"Duplicate normalized Romanization language: {code}"
            raise ValueError(message)
        rules[code] = value.strip()
    return rules


def render_romanization_prompt(
    template: str,
    user_text: str,
    task_data: dict | None = None,
    *,
    language_rules: dict[str, str],
    source_lang_key: str = "source_lang",
) -> str:
    """Render the existing prompt byte-for-byte, with aliases/full names.

    This is a prompt helper, not an inference stage. It can be bound with
    ``functools.partial`` as TextLLMStage's optional ``prompt_renderer``.
    """
    code = normalize_romanization_language((task_data or {}).get(source_lang_key))
    guide = language_rules.get(
        code, "Use a consistent natural ASCII Romanization appropriate to the actual source script."
    )
    # Text is inserted last so transcript contents never become placeholders.
    return (
        template.replace("{language_rules}", guide)
        .replace("{language}", ROMANIZATION_LANGUAGE_NAMES.get(code, code))
        .replace("{text}", user_text)
    )
