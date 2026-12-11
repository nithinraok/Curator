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

"""Faster-Whisper ASR for in-memory mono waveforms (language forced per sample).

Uses https://github.com/SYSTRAN/faster-whisper
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import torch
import torchaudio.functional as F_ta
from loguru import logger

from nemo_curator.models.base import ModelInterface

_TARGET_SR = 16000


class FasterWhisperASR(ModelInterface):
    """Batched-style API over sequential faster-whisper ``transcribe`` calls."""

    def __init__(
        self,
        model_size_or_path: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 5,
        vad_filter: bool = True,
        without_timestamps: bool = False,
        timestamps_min_duration_s: float = 30.0,
    ):
        # Faster-Whisper decodes 30 s windows. Without timestamp tokens it moves a fixed 30 s ahead after each
        # window and drops the words it had not finished writing before the boundary, and on a clip that fills
        # one whole window it stops several words before the audio ends. Audio of at least
        # ``timestamps_min_duration_s`` is therefore decoded with timestamps unless ``without_timestamps`` is
        # True. Shorter audio is always decoded without them. Audio longer than one window whose speech (after
        # ``vad_filter``) fits in one window is decoded without them too: in a single window, timestamps can
        # finish a sentence cut off at the clip's end with words never spoken.
        self.model_size_or_path = model_size_or_path
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.without_timestamps = without_timestamps
        self.timestamps_min_duration_s = timestamps_min_duration_s
        self._model: Any = None
        self._resolved_device: str = device

    @property
    def model_id_names(self) -> list[str]:
        return [self.model_size_or_path]

    def setup(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            msg = "faster-whisper is required for FasterWhisperASR. Install: pip install faster-whisper"
            raise ImportError(msg) from e

        resolved = self.device
        if resolved == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
        elif resolved == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested for FasterWhisper but unavailable; using CPU.")
            resolved = "cpu"

        compute_type = self.compute_type
        if resolved == "cpu" and compute_type == "float16":
            compute_type = "int8"

        self._resolved_device = resolved
        logger.info(
            f"Loading FasterWhisper model={self.model_size_or_path} "
            f"device={resolved} compute_type={compute_type}"
        )
        self._model = WhisperModel(
            self.model_size_or_path,
            device=resolved,
            compute_type=compute_type,
        )
        logger.info("FasterWhisper model loaded")

    def teardown(self) -> None:
        del self._model
        self._model = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001, S110
            pass

    def generate(
        self,
        waveforms: list[np.ndarray],
        sample_rates: list[int],
        whisper_language_codes: list[str],
    ) -> tuple[list[str], list[str]]:
        """Transcribe with a fixed Whisper ``language`` code per sample (ISO-style, e.g. ``tl``, ``fa``)."""
        if self._model is None:
            msg = "Model not initialized. Call setup() first."
            raise RuntimeError(msg)

        texts: list[str] = []
        langs_out: list[str] = []

        transcribe_kw: dict[str, Any] = {
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
        }

        for w, sr, wlang in zip(waveforms, sample_rates, whisper_language_codes, strict=True):
            if w.size == 0:
                texts.append("")
                langs_out.append(wlang)
                continue

            wav = torch.from_numpy(np.asarray(w, dtype=np.float32))
            if wav.ndim > 1:
                wav = wav.mean(dim=-1)
            wav = wav.unsqueeze(0)
            if int(sr) != _TARGET_SR:
                wav = F_ta.resample(wav, orig_freq=int(sr), new_freq=_TARGET_SR)
            audio_fp32 = wav.squeeze(0).contiguous().numpy()

            window_samples = self.timestamps_min_duration_s * _TARGET_SR
            use_timestamps = not self.without_timestamps and audio_fp32.size >= window_samples
            segments, info = self._model.transcribe(
                audio_fp32, language=wlang, without_timestamps=not use_timestamps, **transcribe_kw
            )
            if (
                use_timestamps
                and audio_fp32.size > window_samples
                and info.duration_after_vad <= self.timestamps_min_duration_s
            ):
                # Long audio where VAD left at most one window of speech. Segments are decoded lazily, so the
                # first call cost only VAD and feature extraction.
                segments, _ = self._model.transcribe(
                    audio_fp32, language=wlang, without_timestamps=True, **transcribe_kw
                )
            # Segment texts carry their own leading space (none in CJK), as in Whisper's full-text decode.
            texts.append("".join(seg.text for seg in segments).strip())
            langs_out.append(wlang)

        return texts, langs_out
