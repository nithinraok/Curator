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

from dataclasses import dataclass, field

from nemo_curator.stages.audio.pipeline_utils import set_note
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask


@dataclass
class ClearSkipMeStage(ProcessingStage[AudioTask, AudioTask]):
    """Reset ``_skipme`` when its value starts with one of ``prefixes``.

    Used before re-running a stage that set those flags; other flags are kept.
    """

    prefixes: list[str] = field(default_factory=list)
    skip_me_key: str = "_skipme"
    notes_key: str = "additional_notes"
    name: str = "ClearSkipMe"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], []

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.skip_me_key]

    def process(self, task: AudioTask) -> AudioTask:
        value = task.data.get(self.skip_me_key, "")
        if isinstance(value, str) and value and value.startswith(tuple(self.prefixes)):
            task.data[self.skip_me_key] = ""
            set_note(task.data, self.name, f"cleared ({value})", self.notes_key)
        return task

    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        return [self.process(t) for t in tasks]


@dataclass
class CopyFieldStage(ProcessingStage[AudioTask, AudioTask]):
    """Copy ``source_key`` to ``target_key`` (overwriting it)."""

    source_key: str = "pnc_text"
    target_key: str = "tn_raw"
    name: str = "CopyField"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.source_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.target_key]

    def process(self, task: AudioTask) -> AudioTask:
        task.data[self.target_key] = task.data.get(self.source_key, "")
        return task

    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        return [self.process(t) for t in tasks]
