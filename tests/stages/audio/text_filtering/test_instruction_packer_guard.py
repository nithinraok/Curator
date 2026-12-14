# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_curator.stages.audio.text_filtering.instruction_packer import InstructionPackerStage
from nemo_curator.tasks import AudioTask


def _pack(data: dict, **kwargs: object) -> dict:
    base = {"audio_filepath": "a.wav", "source_lang": "bg", "additional_notes": {}}
    task = AudioTask(data={**base, **data})
    return InstructionPackerStage(**kwargs).process(task).data


def _types(data: dict) -> list[str]:
    return [p["tags"]["type"] for p in data["preference_instructions"]]


def test_valid_code_switch_is_packed() -> None:
    data = _pack({"tn_raw": "това е компютър", "code_switched_text": "това е computer"})  # noqa: RUF001
    assert "code_switched" in _types(data)
    assert "CodeSwitchGuard" not in data["additional_notes"]


def _target(data: dict, kind: str) -> str:
    return next(p["target"] for p in data["preference_instructions"] if p["tags"]["type"] == kind)


def test_translated_words_are_put_back_in_the_packed_target() -> None:
    data = _pack({"tn_raw": "Европейския съюз е тук", "code_switched_text": "European Union е тук"})  # noqa: RUF001
    assert _types(data) == ["tn-pnc", "code_switched"]
    assert _target(data, "code_switched") == "Европейския съюз е тук"  # noqa: RUF001
    assert data["additional_notes"]["CodeSwitchGuard"].startswith("code_switched instruction: put back")
    assert data["code_switched_text"] == "European Union е тук"  # noqa: RUF001


def test_whole_translation_is_not_packed() -> None:
    data = _pack({"tn_raw": "Европейския съюз е тук", "code_switched_text": "The European Union is here"})  # noqa: RUF001
    assert _types(data) == ["tn-pnc"]
    assert data["additional_notes"]["CodeSwitchGuard"].startswith("code_switched instruction not packed")


def test_flagged_code_switch_is_not_packed() -> None:
    data = _pack(
        {
            "tn_raw": "това е компютър",  # noqa: RUF001
            "code_switched_text": "това е computer",  # noqa: RUF001
            "additional_notes": {"CodeSwitchLeakFlag": "code_switched_text is LLM output"},
        }
    )
    assert "code_switched" not in _types(data)


def test_guard_can_be_disabled() -> None:
    data = _pack(
        {"tn_raw": "Европейския съюз е тук", "code_switched_text": "European Union е тук"},  # noqa: RUF001
        code_switch_guard=False,
    )
    assert "code_switched" in _types(data)


def test_dropping_code_switch_keeps_other_prompts() -> None:
    row = {"tn_raw": "Европейския съюз е тук", "itn_raw": "Европейския съюз е тук", "captioning_text": "A caption."}  # noqa: RUF001
    kept = _pack({**row, "code_switched_text": "Европейския съюз е тук"})  # noqa: RUF001
    dropped = _pack({**row, "code_switched_text": "The European Union is here"})
    assert [p for p in kept["preference_instructions"] if p["tags"]["type"] != "code_switched"] == dropped[
        "preference_instructions"
    ]
