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

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchaudio")

from nemo_curator.models.faster_whisper_asr import FasterWhisperASR

_SR = 16000


class _FakeWhisper:
    def __init__(self, duration_after_vad: float) -> None:
        self.duration_after_vad = duration_after_vad
        self.calls: list[bool] = []

    def transcribe(self, _audio: np.ndarray, **kwargs: object) -> tuple[list[SimpleNamespace], SimpleNamespace]:
        self.calls.append(bool(kwargs["without_timestamps"]))
        segments = [SimpleNamespace(text=" first part"), SimpleNamespace(text=" second part")]
        return segments, SimpleNamespace(duration_after_vad=self.duration_after_vad)


def _run(seconds: float, duration_after_vad: float, **kwargs: object) -> tuple[list[str], list[bool]]:
    asr = FasterWhisperASR(**kwargs)
    fake = _FakeWhisper(duration_after_vad)
    asr._model = fake
    texts, _ = asr.generate([np.zeros(int(seconds * _SR), dtype=np.float32)], [_SR], ["he"])
    return texts, fake.calls


def test_long_audio_is_decoded_with_timestamps() -> None:
    texts, calls = _run(45.0, 44.0)
    assert calls == [False]
    assert texts == ["first part second part"]


def test_audio_shorter_than_one_window_is_decoded_without_timestamps() -> None:
    _, calls = _run(29.9, 29.0)
    assert calls == [True]


def test_audio_filling_one_window_is_decoded_with_timestamps() -> None:
    # A 30 s clip decoded without timestamps stops several words before the audio ends.
    _, calls = _run(30.0, 27.0)
    assert calls == [False]


def test_long_audio_with_one_window_of_speech_is_redecoded_without_timestamps() -> None:
    _, calls = _run(45.0, 20.0)
    assert calls == [False, True]


def test_without_timestamps_true_is_kept() -> None:
    _, calls = _run(45.0, 44.0, without_timestamps=True)
    assert calls == [True]
