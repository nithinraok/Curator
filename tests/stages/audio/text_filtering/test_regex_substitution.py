# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from pathlib import Path

import pytest
import yaml

from nemo_curator.stages.audio.text_filtering.regex_substitution import RegexSubstitutionStage
from nemo_curator.tasks import AudioTask


def _write_rules(tmp_path: Path, rules: list[dict]) -> str:
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.dump(rules), encoding="utf-8")
    return str(p)


def test_applies_substitution(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": "\u2019", "repl": "'"}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "it\u2019s fine", "skip_me": ""})
    result = stage.process(task)
    assert "'" in result.data["cleaned_text"]
    assert result.data["skip_me"] == ""


def test_empty_text_after_rules_sets_skip_me(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": r"\w+", "repl": ""}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "hello", "skip_me": ""})
    result = stage.process(task)
    assert result.data["skip_me"] == "Empty after regex cleaning"


def test_whitespace_only_sets_skip_me(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": r"\S+", "repl": ""}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "hello world", "skip_me": ""})
    result = stage.process(task)
    assert result.data["skip_me"] == "Empty after regex cleaning"


def test_already_empty_prediction_does_not_set_skip_me(tmp_path: Path) -> None:
    # A prediction that was ALREADY empty (or whitespace-only) before cleaning must NOT be
    # flagged "Empty after regex cleaning" — the regex removed nothing, so skip_me stays "".
    rules_path = _write_rules(tmp_path, [{"pattern": r"\w+", "repl": ""}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    for empty_pred in ("", "   "):
        task = AudioTask(data={"cleaned_text": empty_pred, "skip_me": ""})
        result = stage.process(task)
        assert result.data["cleaned_text"] == ""
        assert result.data["skip_me"] == ""


def test_non_empty_text_preserves_skip_me_empty(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": r"bad", "repl": "good"}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "bad word", "skip_me": ""})
    result = stage.process(task)
    assert result.data["cleaned_text"] == "good word"
    assert result.data["skip_me"] == ""


def test_strips_extra_whitespace(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "hello   world", "skip_me": ""})
    result = stage.process(task)
    assert result.data["cleaned_text"] == "hello world"


def test_multiple_rules_applied_in_order(tmp_path: Path) -> None:
    rules_path = _write_rules(
        tmp_path,
        [
            {"pattern": "\u2014", "repl": "-"},
            {"pattern": r"\s+", "repl": " "},
        ],
    )
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "word\u2014word", "skip_me": ""})
    result = stage.process(task)
    assert result.data["cleaned_text"] == "word-word"


def test_setup_called_lazily_when_skipped(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": "\u2019", "repl": "'"}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    task = AudioTask(data={"cleaned_text": "it\u2019s fine", "skip_me": ""})
    result = stage.process(task)
    assert result.data["cleaned_text"] == "it's fine"


def test_non_string_text_returns_task_unchanged(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": r"\w+", "repl": ""}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": None, "skip_me": ""})
    result = stage.process(task)
    assert result.data["cleaned_text"] is None
    assert result.data["skip_me"] == ""


def test_requires_regex_params_yaml() -> None:
    with pytest.raises(ValueError, match="regex_params_yaml is required"):
        RegexSubstitutionStage(regex_params_yaml="")


def test_preserves_existing_skip_me_on_empty_result(tmp_path: Path) -> None:
    rules_path = _write_rules(tmp_path, [{"pattern": r"\w+", "repl": ""}])
    stage = RegexSubstitutionStage(regex_params_yaml=rules_path, text_key="cleaned_text", skip_me_key="skip_me")
    stage.setup()
    task = AudioTask(data={"cleaned_text": "hello", "skip_me": "Hallucination"})
    result = stage.process(task)
    assert result.data["skip_me"] == "Hallucination"


_COMMON_YAML = (
    Path(__file__).resolve().parents[4] / "tutorials" / "audio" / "granary_v2_postprocessing" / "common.yaml"
)


@pytest.mark.parametrize(
    "text",
    [
        "mình cũng biết mà",  # vi: ũ U+0169
        "nghĩ về chuyện cũ",  # vi: ĩ U+0129 and ũ
        "một bác sĩ giỏi",  # vi: ĩ
        "NOËL",  # fr: Ë U+00CB
        "AOÛT",  # fr: Û U+00DB
        "MAÏS",  # fr: Ï U+00CF
        "όλους τους ανθρώπους",  # el: final sigma ς U+03C2
        "Ίσως Ύστερα Ώρα",  # el: Ί U+038A, Ύ U+038E, Ώ U+038F
        "προϋπόθεση ταΐζω",  # el: ϋ U+03CB, ΐ U+0390
        "ΠΡΟΫΠΟΘΕΣΗ ΤΑΪΖΩ",  # el: Ϋ U+03AB, Ϊ U+03AA
        "naţiune Ţara",  # ro: legacy cedilla ţ U+0163, Ţ U+0162
        "Α΄ Παγκόσμιος Πόλεμος",  # el: numeral sign/keraia ΄ U+0384
        "тя ѝ каза",  # bg: ѝ U+045D
        "Ѝ и ѐ",  # bg: Ѝ U+040D, ѐ U+0450
        "ĳsje",  # nl: ĳ U+0133
        "人々は時々",  # ja: 々 U+3005
        "二〇二四年",  # zh/ja: 〇 U+3007
    ],
)
def test_production_whitelist_preserves_covered_language_letters(text: str) -> None:
    """Letters absent from the whitelist are silently replaced by a space.

    Ĩĩ/Ũũ and the uppercase Ë/Ï/Û were missing, so correct predictions lost them
    mid-word: "cũng" became "c ng" and "NOËL" became "NO L". The same gap hit the
    Greek final sigma ς ("τους" -> "του "), Romanian cedilla ţ, Bulgarian ѝ and the
    CJK iteration mark 々 ("人々" -> "人 "). Every one of these languages is in the
    rule file's declared coverage, so a covered letter must survive intact.
    """
    stage = RegexSubstitutionStage(
        regex_params_yaml=str(_COMMON_YAML),
        text_key="pred_text",
        output_text_key="cleaned_text",
    )
    stage.setup()
    task = AudioTask(data={"pred_text": text})

    stage.process(task)

    assert task.data["cleaned_text"] == text


def _run(stage: RegexSubstitutionStage, text: str, language: str | None, key: str = "source_lang") -> str:
    data = {"pred_text": text}
    if language is not None:
        data[key] = language
    return stage.process(AudioTask(data=data)).data["cleaned_text"]


def _lang_stage(tmp_path: Path, rules: list[dict], **kwargs: str) -> RegexSubstitutionStage:
    stage = RegexSubstitutionStage(regex_params_yaml=_write_rules(tmp_path, rules), **kwargs)
    stage.setup()
    return stage


@pytest.mark.parametrize(
    ("language", "expected"),
    [("el", "a; b"), ("el-GR", "a; b"), ("EL", "a; b"), ("en", "a, b"), (None, "a, b"), ("", "a, b")],
)
def test_exclude_langs_skips_listed_languages(tmp_path: Path, language: str | None, expected: str) -> None:
    stage = _lang_stage(tmp_path, [{"pattern": ";", "repl": ",", "exclude_langs": ["el"]}])
    assert _run(stage, "a; b", language) == expected


@pytest.mark.parametrize(("language", "expected"), [("el", "a; b"), ("el_GR", "a; b"), ("en", "a? b"), (None, "a? b")])
def test_langs_applies_only_to_listed_languages(tmp_path: Path, language: str | None, expected: str) -> None:
    stage = _lang_stage(tmp_path, [{"pattern": r"\?", "repl": ";", "langs": ["el"]}])
    assert _run(stage, "a? b", language) == expected


def test_language_key_is_configurable(tmp_path: Path) -> None:
    stage = _lang_stage(tmp_path, [{"pattern": "x", "repl": "y", "langs": ["el"]}], language_key="lang")
    data = {"pred_text": "x", "lang": "el", "source_lang": "en"}
    assert stage.process(AudioTask(data=data)).data["cleaned_text"] == "y"


@pytest.mark.parametrize(
    ("rule", "error", "message"),
    [
        ({"pattern": "x", "repl": "", "langs": ["el"], "exclude_langs": ["en"]}, ValueError, "both langs and"),
        ({"pattern": "x", "repl": "", "langs": "el"}, TypeError, "langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "langs": []}, TypeError, "langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "exclude_langs": [""]}, TypeError, "exclude_langs must be a non-empty list"),
        ({"pattern": "x", "repl": "", "exclude_langs": [1]}, TypeError, "exclude_langs must be a non-empty list"),
    ],
)
def test_rejects_invalid_language_filters(tmp_path: Path, rule: dict, error: type[Exception], message: str) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=_write_rules(tmp_path, [rule]))
    with pytest.raises(error, match=message):
        stage.setup()


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # Greek ';' is the question mark: kept, and Latin '?' / U+037E are unified to it.
        ("Πού τα βρήκατε;", "el", "Πού τα βρήκατε;"),
        ("Πού τα βρήκατε?", "el", "Πού τα βρήκατε;"),
        ("Πού τα βρήκατε\u037e", "el", "Πού τα βρήκατε;"),
        ("Ήρθε; Όχι ακόμα.", "el", "Ήρθε; Όχι ακόμα."),
        # Ano teleia (U+0387 / U+00B7, the Greek semicolon) becomes a comma.
        ("Ήρθε\u0387 μετά έφυγε.", "el", "Ήρθε, μετά έφυγε."),
        ("Ήρθε\u00b7 μετά έφυγε.", "el", "Ήρθε, μετά έφυγε."),
        # Repeated marks collapse to one (Greek '?' becomes ';' before the trailing cleanup).
        ("Πού ήσουν?? Εδώ;; Γιατί;;", "el", "Πού ήσουν; Εδώ; Γιατί;"),
        # Other languages keep the old behaviour.
        ("first; second", "en", "first, second"),
        ("Where is it?", "en", "Where is it?"),
        ("Where?? Here;;", "en", "Where? Here,"),
        ("premier; second", "fr", "premier, second"),
        ("first; second", None, "first, second"),
    ],
)
def test_common_yaml_keeps_greek_question_mark(text: str, language: str | None, expected: str) -> None:
    stage = RegexSubstitutionStage(regex_params_yaml=str(_COMMON_YAML))
    stage.setup()
    assert _run(stage, text, language) == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        # ro: legacy cedilla \u0163/\u0162/\u015f/\u015e -> comma-below \u021b/\u021a/\u0219/\u0218
        ("na\u0163iune \u0162ara a\u015fa \u015etefan", "ro", "na\u021biune \u021aara a\u0219a \u0218tefan"),
        ("na\u0163iune", "ro-RO", "na\u021biune"),
        # tr: the cedilla \u015f/\u015e is the correct Turkish letter and must survive
        ("ya\u015f\u0131yor \u015ei\u015fli", "tr", "ya\u015f\u0131yor \u015ei\u015fli"),
    ],
)
def test_common_yaml_romanian_cedilla_to_comma(text: str, language: str, expected: str) -> None:
    """Romanian \u0219/\u021b are often typed as the legacy cedilla forms; only Romanian is normalized."""
    stage = RegexSubstitutionStage(regex_params_yaml=str(_COMMON_YAML))
    stage.setup()
    assert _run(stage, text, language) == expected


_CJK_REGRESSION_CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "common_regex_cjk.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    "case", _CJK_REGRESSION_CASES,
    ids=[f"{case['language'] or 'missing'}-{index}" for index, case in enumerate(_CJK_REGRESSION_CASES)],
)
def test_common_yaml_cjk_punctuation_and_legacy_golden(case: dict) -> None:
    """Retain native CJK marks without introducing Han spaces; freeze other languages.

    Legacy expectations were recorded from production common.yaml before this change.
    Input transcript and audit fields must survive this derived-field cleaning step.
    """
    stage = RegexSubstitutionStage(regex_params_yaml=str(_COMMON_YAML))
    stage.setup()
    data = {"pred_text": case["text"], "additional_notes": {"existing": "kept"}}
    if case["language"] is not None:
        data["source_lang"] = case["language"]
    task = AudioTask(data=data)
    stage.process(task)
    assert task.data["cleaned_text"] == case["expected"]
    assert task.data["pred_text"] == case["text"]
    assert task.data["additional_notes"] == {"existing": "kept"}
    assert not task.data.get("_skipme")
