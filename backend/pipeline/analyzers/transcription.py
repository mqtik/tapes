from pathlib import Path

from faster_whisper import WhisperModel

from pipeline.models import TranscriptSegment, WordSegment


class TranscriptionAnalyzer:
    def __init__(self, model_size: str = "large-v3", device: str = "cuda", compute_type: str = "float16"):
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model: WhisperModel | None = None

    def load(self):
        if self._model is None:
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )

    def unload(self):
        self._model = None

    def analyze(self, audio_path: Path) -> list[TranscriptSegment]:
        self.load()
        segments_iter, _info = self._model.transcribe(
            str(audio_path),
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        segments = []
        for segment in segments_iter:
            words = []
            if segment.words:
                words = [
                    WordSegment(
                        word=w.word.strip(),
                        start=w.start,
                        end=w.end,
                        confidence=w.probability,
                    )
                    for w in segment.words
                ]

            segments.append(
                TranscriptSegment(
                    text=segment.text.strip(),
                    start=segment.start,
                    end=segment.end,
                    words=words,
                )
            )

        return segments
