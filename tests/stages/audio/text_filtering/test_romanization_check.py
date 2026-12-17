# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from nemo_curator.stages.audio.text_filtering.romanization_check import (
    RomanizationVerificationStage,
    count_digits,
    max_ngram_repeat,
    non_latin_chars,
    romanization_issues,
    strip_added_markup,
)
from nemo_curator.tasks import AudioTask


def _row(src: str, rom: str, note: str = "applied (modified)", skipme: str = "") -> dict:
    return {
        "code_switched_text": src,
        "romanized_text": rom,
        "_skipme": skipme,
        "additional_notes": {"Romanization": note},
    }


def test_clean_romanization_passes() -> None:
    src = "جو آپ نے process کیا میں سمجھتا ہوں"
    rom = "jo aap ne process kiya main samajhta hoon"
    assert romanization_issues(src, rom) == []


def test_non_latin_leftover() -> None:
    issues = romanization_issues("اس شعر میں اقبال افرنگ زدہ انسان کو۔۔۔", "is sher mein iqbal افرنگ zada insaan ko...")
    assert len(issues) == 1
    assert issues[0].startswith("non_latin")


@pytest.mark.parametrize("text", ["ae munhinji", "khātrə", "naïve café"])
def test_latin_with_diacritics_is_not_non_latin(text: str) -> None:
    assert non_latin_chars(text) == []


def test_native_marks_count_as_non_latin() -> None:
    assert non_latin_chars("kitab\u064e") == ["\u064e"]  # ARABIC FATHA


def test_digits_added_from_spoken_number() -> None:
    issues = romanization_issues("صحیح مسلم حدیث نمبر چار ہزار تین سو ایک۔", "Sahih Muslim hadees number 4301.")
    assert issues == ["digits_added (0->4)"]


def test_native_digits_converted_one_for_one_pass() -> None:
    assert count_digits("سال ٢٠٢٤") == 4
    assert romanization_issues("سال ٢٠٢٤", "saal 2024") == []


def test_word_repetition_loop() -> None:
    src = "خپله خپلواکي ثابته کړی"
    rom = "khpale " + "khpala " * 12
    issues = romanization_issues(src, rom)
    assert issues == ["repetition_loop (ngram x12)"]


def test_bigram_repetition_loop() -> None:
    assert max_ngram_repeat("a b " * 7) == 7
    assert romanization_issues("ab", "x " + "ya ba " * 7)[0].startswith("repetition_loop (ngram")


def test_repetition_present_in_source_passes() -> None:
    src = " ".join(["بسم الله،"] * 6)
    rom = " ".join(["bismillah,"] * 6)
    assert romanization_issues(src, rom) == []


def test_char_loop() -> None:
    issues = romanization_issues("ويبقى سبعة", "wayabqa hatallaCCCCCCCCCCCC")
    assert issues == ["repetition_loop (char x12)"]


def test_elongated_source_word_is_not_char_loop() -> None:
    assert romanization_issues("شغال شووووووو.", "shaghal shooooooooo.") == []


def test_markup_added() -> None:
    assert romanization_issues("ہے۔", "hai.*") == ["markup_added (*)"]


@pytest.mark.parametrize(
    ("rom", "cleaned"),
    [
        ("kahi axis insaanas yeeleh.*", "kahi axis insaanas yeeleh."),
        ("ala ha.**", "ala ha."),
        ("in qaala rabbuka lil-malaaika*ti", "in qaala rabbuka lil-malaaikati"),
        ("# heading * text", "heading text"),
    ],
)
def test_strip_added_markup(rom: str, cleaned: str) -> None:
    assert strip_added_markup("ہے", rom)[0] == cleaned


def test_markup_in_source_is_kept() -> None:
    assert strip_added_markup("C# زبان", "C# zabaan") == ("C# zabaan", [])


def test_empty_output() -> None:
    assert romanization_issues("ہے", "  ") == ["empty_output"]
    assert romanization_issues("", "") == []


def test_stage_sets_skipme_and_note() -> None:
    stage = RomanizationVerificationStage()
    task = AudioTask(data=_row("دس ہجری", "10 hijri"))
    stage.process(task)
    assert task.data["_skipme"] == "Bad romanization:RomanizationVerification"
    assert task.data["additional_notes"]["RomanizationVerification"] == "skipped (digits_added (0->2))"


def test_stage_cleans_markup_and_keeps_row() -> None:
    data = _row("خدائی پیغام برحق ہے۔", "khudayi paigham barhaq hai.*")
    assert RomanizationVerificationStage().check_row(data) == []
    assert data["romanized_text"] == "khudayi paigham barhaq hai."
    assert data["_skipme"] == ""
    assert data["additional_notes"]["RomanizationVerification"] == "cleaned (markup_removed (*))"


def test_stage_cleans_markup_on_skipped_row() -> None:
    data = _row("دس ہجری", "10 hijri.**")
    assert RomanizationVerificationStage().check_row(data) == ["digits_added (0->2)"]
    assert data["romanized_text"] == "10 hijri."
    assert data["_skipme"] == "Bad romanization:RomanizationVerification"
    assert (
        data["additional_notes"]["RomanizationVerification"]
        == "skipped (digits_added (0->2)); cleaned (markup_removed (*))"
    )


def test_stage_skips_markup_only_output() -> None:
    data = _row("ہے", "**")
    assert RomanizationVerificationStage().check_row(data) == ["empty_output"]
    assert data["_skipme"] == "Bad romanization:RomanizationVerification"


def test_stage_keeps_existing_skipme() -> None:
    stage = RomanizationVerificationStage()
    data = _row("دس ہجری", "10 hijri", skipme="Wrong language:LLMLanguageVerification")
    assert stage.check_row(data) == ["digits_added (0->2)"]
    assert data["_skipme"] == "Wrong language:LLMLanguageVerification"
    assert data["additional_notes"]["RomanizationVerification"].startswith("skipped")


def test_stage_passes_clean_row() -> None:
    data = _row("ہے", "hai")
    assert RomanizationVerificationStage().check_row(data) == []
    assert data["_skipme"] == ""
    assert data["additional_notes"]["RomanizationVerification"] == "passed"


@pytest.mark.parametrize("note", ["skipped (flagged)", "skipped (already ASCII)", "skipped (empty)"])
def test_stage_ignores_rows_not_sent_to_model(note: str) -> None:
    data = _row("ہے", "", note=note)
    assert RomanizationVerificationStage().check_row(data) is None
    assert "RomanizationVerification" not in data["additional_notes"]
    assert data["_skipme"] == ""


def test_stage_flags_generation_error() -> None:
    data = _row("ہے", "", note="skipped (generation_error)")
    assert RomanizationVerificationStage().check_row(data) == ["generation_error"]
    assert data["_skipme"] == "Bad romanization:RomanizationVerification"
