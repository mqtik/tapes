from pathlib import Path

import torch
from pyannote.audio import Pipeline

from pipeline.models import SpeakerSegment, TranscriptSegment


class DiarizationAnalyzer:
    def __init__(self, model: str = "pyannote/speaker-diarization-3.1", token: str = ""):
        self._model_name = model
        self._token = token
        self._pipeline: Pipeline | None = None

    def load(self):
        if self._pipeline is None:
            self._pipeline = Pipeline.from_pretrained(self._model_name, use_auth_token=self._token)
            if torch.cuda.is_available():
                self._pipeline.to(torch.device("cuda"))

    def unload(self):
        self._pipeline = None

    def analyze(self, audio_path: Path) -> list[SpeakerSegment]:
        self.load()
        diarization = self._pipeline(str(audio_path))

        segments = []
        for turn, _track, speaker in diarization.itertracks(yield_label=True):
            segments.append(
                SpeakerSegment(
                    speaker=speaker,
                    start=turn.start,
                    end=turn.end,
                )
            )

        return segments

    @staticmethod
    def assign_speakers(
        transcript: list[TranscriptSegment],
        speakers: list[SpeakerSegment],
    ) -> list[TranscriptSegment]:
        for seg in transcript:
            seg_mid = (seg.start + seg.end) / 2
            best_speaker = None
            best_overlap = 0.0

            for sp in speakers:
                overlap_start = max(seg.start, sp.start)
                overlap_end = min(seg.end, sp.end)
                overlap = max(0.0, overlap_end - overlap_start)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = sp.speaker

            if best_speaker is None:
                for sp in speakers:
                    if sp.start <= seg_mid <= sp.end:
                        best_speaker = sp.speaker
                        break

            seg.speaker = best_speaker

        return transcript
