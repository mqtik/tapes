import json
import logging

import ollama

from api.config import settings
from pipeline.models import AnalysisResult, ClipCandidate
from pipeline.scoring.prompts import CLIP_SELECTION_SYSTEM, CLIP_SELECTION_USER

logger = logging.getLogger(__name__)


class ClipScorer:
    def __init__(
        self,
        model: str = "",
        base_url: str = "",
        min_duration: float = 0.0,
        max_duration: float = 0.0,
        target_count: int = 0,
    ):
        self._model = model or settings.ollama_model
        self._base_url = base_url or settings.ollama_base_url
        self._min_duration = min_duration or settings.min_clip_duration
        self._max_duration = max_duration or settings.max_clip_duration
        self._target_count = target_count or settings.target_clip_count

    def score(self, analysis: AnalysisResult) -> list[ClipCandidate]:
        prompt = self._build_prompt(analysis)

        client = ollama.Client(host=self._base_url)
        response = client.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": CLIP_SELECTION_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            format="json",
        )

        return self._parse_response(response["message"]["content"], analysis)

    def _build_prompt(self, analysis: AnalysisResult) -> str:
        transcript_lines = []
        for seg in analysis.transcript:
            speaker = f"[{seg.speaker}] " if seg.speaker else ""
            transcript_lines.append(f"[{seg.start:.1f}s - {seg.end:.1f}s] {speaker}{seg.text}")

        energy_lines = [f"  {p.time:.1f}s (intensity: {p.intensity:.1f}x)" for p in analysis.prosody.energy_peaks]
        pause_lines = [f"  {s:.1f}s - {e:.1f}s ({e - s:.1f}s)" for s, e in analysis.prosody.pauses]
        speaker_lines = [f"  {s.speaker}: {s.start:.1f}s - {s.end:.1f}s" for s in analysis.speakers]
        scene_lines = [f"  {b.time:.1f}s" for b in analysis.scene_boundaries]
        rate_lines = [f"  {t:.1f}s: {r:.1f} onsets/sec" for t, r in analysis.prosody.speech_rate]

        return CLIP_SELECTION_USER.format(
            target_count=self._target_count,
            duration=analysis.duration,
            transcript="\n".join(transcript_lines),
            energy_peaks="\n".join(energy_lines) or "  None detected",
            pauses="\n".join(pause_lines) or "  None detected",
            speaker_changes="\n".join(speaker_lines) or "  Single speaker",
            scene_boundaries="\n".join(scene_lines) or "  No scene changes detected",
            speech_rate="\n".join(rate_lines) or "  Constant",
            min_duration=self._min_duration,
            max_duration=self._max_duration,
        )

    def _parse_response(self, content: str, analysis: AnalysisResult) -> list[ClipCandidate]:
        try:
            data = json.loads(content)
            if isinstance(data, dict) and "clips" in data:
                data = data["clips"]
        except json.JSONDecodeError:
            logger.error("Failed to parse LLM response as JSON: %s", content[:500])
            return []

        clips = []
        for item in data:
            start = float(item.get("start", 0))
            end = float(item.get("end", 0))

            if end - start < self._min_duration or end - start > self._max_duration:
                continue
            if start < 0 or end > analysis.duration:
                continue

            transcript_text = " ".join(
                seg.text for seg in analysis.transcript if seg.start >= start and seg.end <= end
            )

            clips.append(
                ClipCandidate(
                    start=start,
                    end=end,
                    score=float(item.get("score", 0.5)),
                    reasoning=item.get("reasoning", ""),
                    transcript=transcript_text,
                )
            )

        clips.sort(key=lambda c: c.score, reverse=True)
        return clips
