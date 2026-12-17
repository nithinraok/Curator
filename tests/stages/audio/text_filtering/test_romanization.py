# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import cloudpickle
import pytest

from nemo_curator.stages.audio.text_filtering.remote_text_llm_stage import (
    RemoteTextLLMStage,
)
from nemo_curator.stages.audio.text_filtering.romanization_language_rules import (
    DEFAULT_ROMANIZATION_PROMPT,
    ROMANIZATION_LANGUAGE_NAMES,
    load_romanization_language_rules,
    normalize_romanization_language,
    render_romanization_prompt,
)
from nemo_curator.stages.audio.text_filtering.text_llm_stage import TextLLMStage
from nemo_curator.tasks import AudioTask


def _make_stage(
    stage_cls: type[TextLLMStage],
    language_rules: dict[str, str] | None = None,
    **kwargs: object,
) -> TextLLMStage:
    language_rules = (
        language_rules
        if language_rules is not None
        else load_romanization_language_rules()
    )
    config = {
        "name": "Romanization",
        "text_key": "code_switched_text",
        "output_text_key": "romanized_text",
        "prompt_file": str(DEFAULT_ROMANIZATION_PROMPT),
        "language_rules": language_rules,
        "prompt_renderer": partial(
            render_romanization_prompt,
            language_rules=language_rules,
            source_lang_key=kwargs.get("source_lang_key", "source_lang"),
        ),
        "passthrough_ascii": True,
        "enable_validation": False,
    }
    config.update(kwargs)
    return stage_cls(**config)


@pytest.fixture
def rules() -> dict[str, str]:
    return {
        "hi": "Hindi-only examples",
        "te": "Telugu-only examples",
        "en": "Copy existing English",
    }


def test_local_and_remote_defaults(rules: dict[str, str]):
    local = _make_stage(TextLLMStage, language_rules=rules)
    remote = _make_stage(
        RemoteTextLLMStage,
        language_rules=rules,
        inference_base_url="http://localhost:9999/v1",
    )
    assert local.text_key == remote.text_key == "code_switched_text"
    assert local.output_text_key == remote.output_text_key == "romanized_text"
    assert local.enable_validation is remote.enable_validation is False
    assert getattr(remote.resources, "gpus", None) in (None, 0, 0.0)
    assert remote.prompt_file == str(DEFAULT_ROMANIZATION_PROMPT)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("HI-in", "hi"),
        ("tel", "te"),
        ("Hindi", "hi"),
        ("sd_Arab", "sd"),
        ("zh-CN", "zh"),
    ],
)
def test_language_codes(value: str, expected: str):
    assert normalize_romanization_language(value) == expected


def test_only_active_language_is_rendered(rules: dict[str, str]):
    stage = _make_stage(RemoteTextLLMStage, language_rules=rules)
    stage._system_prompt = "Language: {language}\n{language_rules}\n{text}"
    result = stage._build_messages("नमस्ते {language}", {"source_lang": "hin"})
    assert result == [
        {
            "role": "user",
            "content": "Language: Hindi\nHindi-only examples\nनमस्ते {language}",
        }
    ]
    assert "Telugu-only" not in str(result)


def test_unknown_language_has_generic_fallback(rules: dict[str, str]):
    stage = _make_stage(TextLLMStage, language_rules=rules)
    stage._system_prompt = "{language}: {language_rules}: {text}"
    assert "actual source script" in stage._render_prompt_template(
        "中文", {"source_lang": "zh"}
    )
    with pytest.raises(ValueError, match="non-empty"):
        stage._render_prompt_template("नमस्ते", {})


def test_rules_loader_validates_types_and_alias_collisions(tmp_path: Path):
    path = tmp_path / "rules.json"
    path.write_text(json.dumps({"hin": "Hindi", "te-IN": "Telugu"}))
    assert load_romanization_language_rules(path) == {"hi": "Hindi", "te": "Telugu"}
    for invalid in [{}, [], {"hi": ""}, {"hi": "one", "hin": "two"}]:
        path.write_text(json.dumps(invalid))
        with pytest.raises((ValueError, TypeError)):
            load_romanization_language_rules(path)


@pytest.mark.parametrize("stage_cls", [TextLLMStage, RemoteTextLLMStage])
def test_ascii_is_unchanged_without_model_request(
    rules: dict[str, str], stage_cls: type[TextLLMStage]
):
    stage = _make_stage(stage_cls, language_rules=rules)
    stage._client = object()
    stage._llm = Mock()
    stage._generate_remote = Mock(side_effect=AssertionError("No LLM call expected"))
    text = "  Hello, ma'am! GST 3B\n"
    task = AudioTask(
        data={"source_lang": "en", "code_switched_text": text, "_skipme": ""}
    )
    result = stage.process_batch([task])[0]
    assert result.data["romanized_text"] == text
    stage._generate_remote.assert_not_called()
    stage._llm.generate.assert_not_called()


def test_native_input_uses_remote_client_and_preserves_metadata(rules: dict[str, str]):
    stage = _make_stage(RemoteTextLLMStage, language_rules=rules)
    stage._client = object()
    stage._system_prompt = "{language}: {language_rules}: {text}"
    stage._generate_remote = Mock(return_value=[("hello ma'am", True)])
    task = AudioTask(
        data={
            "source_lang": "hi",
            "code_switched_text": "हलो मैम",
            "ground_truth": "reference",
            "_skipme": "",
        }
    )
    result = stage.process_batch([task])[0]
    assert result.data["romanized_text"] == "hello ma'am"
    assert result.data["code_switched_text"] == "हलो मैम"
    assert result.data["ground_truth"] == "reference"
    assert stage._generate_remote.call_count == 1


def test_skip_empty_quality_and_existing_output(rules: dict[str, str]):
    stage = _make_stage(
        RemoteTextLLMStage,
        language_rules=rules,
        require_true_key="high_quality",
        skip_if_output_exists=True,
    )
    stage._client = object()
    stage._generate_remote = Mock(side_effect=AssertionError("No LLM call expected"))
    tasks = [
        AudioTask(
            data={
                "source_lang": "hi",
                "code_switched_text": "नमस्ते",
                "_skipme": "prior",
                "high_quality": True,
            }
        ),
        AudioTask(
            data={
                "source_lang": "hi",
                "code_switched_text": "नमस्ते",
                "_skipme": "",
                "high_quality": False,
            }
        ),
        AudioTask(
            data={
                "source_lang": "hi",
                "code_switched_text": "",
                "_skipme": "",
                "high_quality": True,
            }
        ),
        AudioTask(
            data={
                "source_lang": "hi",
                "code_switched_text": "नमस्ते",
                "_skipme": "",
                "high_quality": True,
                "romanized_text": "existing",
            }
        ),
    ]
    outputs = stage.process_batch(tasks)
    assert [x.data["romanized_text"] for x in outputs] == ["", "", "", "existing"]
    stage._generate_remote.assert_not_called()


def test_romanization_disables_itn_validation(rules: dict[str, str]):
    assert _make_stage(TextLLMStage, language_rules=rules).enable_validation is False
    assert (
        _make_stage(RemoteTextLLMStage, language_rules=rules).enable_validation is False
    )
    assert TextLLMStage().enable_validation is True


def test_generic_stage_keeps_existing_rendering_and_no_ascii_passthrough(
    rules: dict[str, str],
):
    stage = TextLLMStage(language_rules=rules)
    stage._system_prompt = "{language}: {language_rules}: {text}"
    assert stage.prompt_renderer is None
    assert stage.passthrough_ascii is False
    assert (
        stage._render_prompt_template("input", {"source_lang": "hi"})
        == "hi: Hindi-only examples: input"
    )
    task = AudioTask(data={"source_lang": "hi", "pnc_text": "English", "_skipme": ""})
    assert stage._source_language_enabled_tasks([task]) == [(0, task)]


def test_renderer_must_be_callable():
    with pytest.raises(TypeError, match="prompt_renderer"):
        TextLLMStage(prompt_renderer="not callable")


@pytest.mark.parametrize("stage_cls", [TextLLMStage, RemoteTextLLMStage])
def test_render_matches_previous_wrapper_for_every_bundled_language(
    stage_cls: type[TextLLMStage],
):
    rules = load_romanization_language_rules()
    template = DEFAULT_ROMANIZATION_PROMPT.read_text().strip()
    stage = _make_stage(stage_cls, language_rules=rules)
    stage._system_prompt = template
    transcript = "literal {text} {language_rules} {language}"
    for code, guide in rules.items():
        expected = (
            template.replace("{language_rules}", guide)
            .replace("{language}", ROMANIZATION_LANGUAGE_NAMES.get(code, code))
            .replace("{text}", transcript)
        )
        assert (
            stage._render_prompt_template(transcript, {"source_lang": code}) == expected
        )
        if stage_cls is RemoteTextLLMStage:
            assert stage._build_messages(transcript, {"source_lang": code}) == [
                {"role": "user", "content": expected}
            ]


def test_renderer_serializes_and_respects_custom_language_key(rules: dict[str, str]):
    stage = _make_stage(RemoteTextLLMStage, language_rules=rules, source_lang_key="lid")
    renderer = cloudpickle.loads(cloudpickle.dumps(stage.prompt_renderer))
    assert renderer("{language}: {text}", "నమస్తే", {"lid": "tel"}) == "Telugu: నమస్తే"


@pytest.mark.parametrize("stage_cls", [TextLLMStage, RemoteTextLLMStage])
def test_ascii_passthrough_respects_source_language_allowlist(
    stage_cls: type[TextLLMStage], rules: dict[str, str]
):
    stage = _make_stage(
        stage_cls, language_rules=rules, source_lang_allowlist=frozenset({"hi"})
    )
    task = AudioTask(
        data={"source_lang": "te", "code_switched_text": "Already Latin", "_skipme": ""}
    )
    assert stage._source_language_enabled_tasks([task]) == []
    assert "romanized_text" not in task.data


def test_ignore_skipme_still_allows_ascii_copy(rules: dict[str, str]):
    stage = _make_stage(RemoteTextLLMStage, language_rules=rules, ignore_skip_me=True)
    task = AudioTask(
        data={
            "source_lang": "hi",
            "code_switched_text": "Keep exact",
            "_skipme": "old flag",
        }
    )
    assert stage._source_language_enabled_tasks([task]) == []
    assert task.data["romanized_text"] == "Keep exact"


def test_pipeline_cli_wiring_and_post_fused_order():
    root = Path(__file__).parents[4]
    path = root / "examples/audio/text_processing/run_text_pipeline.py"
    spec = importlib.util.spec_from_file_location("romanization_pipeline_test", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = runner._build_arg_parser().parse_args(
        [
            "--input_manifest",
            "input.jsonl",
            "--output_dir",
            "out",
            "--enable_romanization",
            "--romanization_text_key",
            "input",
        ]
    )
    assert args.enable_romanization
    assert args.romanization_text_key == "input"
    assert args.romanization_output_key == "romanized_text"
    assert "romanization" in runner._SAMPLING_STAGE_KEYS
    source = path.read_text()
    assert "RomanizationStage" not in source
    assert "RemoteRomanizationStage" not in source
    block = source[
        source.index("    if args.enable_romanization:") : source.index(
            "    if args.enable_instruction_packer:",
            source.index("    if args.enable_romanization:"),
        )
    ]
    assert "text_stage_cls(" in block
    assert "enable_validation=False" in block
    assert source.index("    if args.enable_romanization:") > source.index(
        "    _append_fused_stage_sequence(\n", source.index("def main")
    )
