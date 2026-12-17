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

"""Rule-based QA of Romanization output.

Flags rows whose romanized text breaks the romanization prompt's contract:

- ``non_latin``: letters or marks of a non-Latin script left in the output.
- ``digits_added``: more decimal digits than the source (spoken numbers
  digitized; native digits map one-for-one, so they do not count).
- ``repetition_loop``: a word n-gram repeated more than in the source, or a
  character run more than twice the source's longest (degenerate generation,
  usually cut at the token limit).
- ``markup_added``: more ``*`` / ``#`` / code fences than the source.
- ``empty_output``: the model was called but returned nothing.
- ``generation_error``: the inference server failed the request.

Markup the source has none of (typically a stray trailing ``*`` / ``**``) is
deleted from the output before the checks, and the row is kept with the note
``cleaned (markup_removed (...))``. Failing rows get
``_skipme = "Bad romanization:<stage name>"`` (only when ``_skipme`` is empty)
and the note ``skipped (<failed checks>)``; passing rows get ``passed``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from nemo_curator.stages.audio.pipeline_utils import set_note
from nemo_curator.stages.base import ProcessingStage
from nemo_curator.stages.resources import Resources
from nemo_curator.tasks import AudioTask

SKIPME_PREFIX = "Bad romanization"
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_MARKUP = ("```", "*", "#")


def non_latin_chars(text: str) -> list[str]:
    """Distinct letters/marks in ``text`` that are not Latin script."""
    found: dict[str, None] = {}
    for ch in text:
        if ch.isascii() or unicodedata.category(ch)[0] not in "LM":
            continue
        name = unicodedata.name(ch, "")
        if not name.startswith(("LATIN", "COMBINING")):
            found[ch] = None
    return list(found)


def count_digits(text: str) -> int:
    return sum(unicodedata.category(ch) == "Nd" for ch in text)


def max_ngram_repeat(text: str, max_n: int = 4) -> int:
    """Longest run of one word n-gram (n <= max_n) repeated back to back."""
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    best = 1 if toks else 0
    for n in range(1, max_n + 1):
        for start in range(n):
            run, prev = 1, None
            for i in range(start, len(toks) - n + 1, n):
                gram = tuple(toks[i : i + n])
                run = run + 1 if gram == prev else 1
                prev = gram
                best = max(best, run)
    return best


def max_char_run(text: str) -> int:
    best = run = 0
    prev = ""
    for ch in text:
        if ch.isspace():
            run, prev = 0, ""
            continue
        run = run + 1 if ch == prev else 1
        prev = ch
        best = max(best, run)
    return best


def strip_added_markup(source: str, output: str) -> tuple[str, list[str]]:
    """Delete markup tokens the source has none of; return (text, removed tokens).

    Tokens are deleted, not replaced by a space, because the model also inserts
    them mid-word (``malaaika*ti``).
    """
    removed = [m for m in _MARKUP if m in output and m not in source]
    if not removed:
        return output, []
    for m in removed:
        output = output.replace(m, "")
    return re.sub(r" {2,}", " ", output).strip(), removed


def romanization_issues(  # noqa: PLR0913
    source: str,
    output: str,
    *,
    min_ngram_repeats: int = 6,
    min_char_run: int = 8,
    max_ngram: int = 4,
) -> list[str]:
    """Failed check descriptions for one source/output pair (empty = passed)."""
    if not output.strip():
        return ["empty_output"] if source.strip() else []
    issues: list[str] = []
    leftover = non_latin_chars(output)
    if leftover:
        issues.append(f"non_latin ({''.join(leftover[:10])})")
    src_digits, out_digits = count_digits(source), count_digits(output)
    if out_digits > src_digits:
        issues.append(f"digits_added ({src_digits}->{out_digits})")
    out_rep = max_ngram_repeat(output, max_ngram)
    if out_rep >= min_ngram_repeats and out_rep > max_ngram_repeat(source, max_ngram):
        issues.append(f"repetition_loop (ngram x{out_rep})")
    else:
        # Elongated source words (e.g. a stretched vowel) romanize to runs of
        # similar but not identical length, so only a much longer run counts.
        out_run = max_char_run(output)
        if out_run >= max(min_char_run, 2 * max_char_run(source) + 1):
            issues.append(f"repetition_loop (char x{out_run})")
    added = [m for m in _MARKUP if output.count(m) > source.count(m)]
    if added:
        issues.append(f"markup_added ({' '.join(added)})")
    return issues


@dataclass
class RomanizationVerificationStage(ProcessingStage[AudioTask, AudioTask]):
    """Clean stray markup from ``output_text_key`` and flag rows failing the checks.

    Only rows the Romanization stage sent to the model (note ``applied ...``
    or ``skipped (generation_error)``) are checked; flagged, empty and
    ASCII-passthrough rows are left untouched.
    """

    text_key: str = "code_switched_text"
    output_text_key: str = "romanized_text"
    romanization_note_key: str = "Romanization"
    skip_me_key: str = "_skipme"
    notes_key: str = "additional_notes"
    min_ngram_repeats: int = 6
    min_char_run: int = 8
    max_ngram: int = 4
    name: str = "RomanizationVerification"
    resources: Resources = field(default_factory=lambda: Resources(cpus=1.0))

    def inputs(self) -> tuple[list[str], list[str]]:
        return [], [self.text_key, self.output_text_key]

    def outputs(self) -> tuple[list[str], list[str]]:
        return [], [self.skip_me_key, self.notes_key]

    def check_row(self, data: dict) -> list[str] | None:
        """Apply the checks to one manifest row in place.

        Returns the checks that caused a skip (empty when the row is kept), or
        ``None`` when the row was not checked.
        """
        notes = data.get(self.notes_key)
        rom_note = str(notes.get(self.romanization_note_key, "")) if isinstance(notes, dict) else ""
        removed: list[str] = []
        if rom_note.startswith("skipped (generation_error)"):
            issues = ["generation_error"]
        elif rom_note.startswith("applied"):
            source = data.get(self.text_key) or ""
            output, removed = strip_added_markup(source, data.get(self.output_text_key) or "")
            if removed:
                data[self.output_text_key] = output
            issues = romanization_issues(
                source,
                output,
                min_ngram_repeats=self.min_ngram_repeats,
                min_char_run=self.min_char_run,
                max_ngram=self.max_ngram,
            )
        else:
            return None
        parts = []
        if issues:
            if not data.get(self.skip_me_key):
                data[self.skip_me_key] = f"{SKIPME_PREFIX}:{self.name}"
            parts.append(f"skipped ({'; '.join(issues)})")
        if removed:
            parts.append(f"cleaned (markup_removed ({' '.join(removed)}))")
        set_note(data, self.name, "; ".join(parts) or "passed", self.notes_key)
        return issues

    def process(self, task: AudioTask) -> AudioTask:
        self.check_row(task.data)
        return task

    def process_batch(self, tasks: list[AudioTask]) -> list[AudioTask]:
        return [self.process(t) for t in tasks]
