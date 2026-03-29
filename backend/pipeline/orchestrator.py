import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from api.config import settings
from pipeline.analyzers.diarization import DiarizationAnalyzer
from pipeline.analyzers.face_tracking import FaceTrackingAnalyzer
from pipeline.analyzers.prosody import ProsodyAnalyzer
from pipeline.analyzers.scene_detect import SceneDetectionAnalyzer
from pipeline.analyzers.transcription import TranscriptionAnalyzer
from pipeline.models import AnalysisResult, ClipCandidate, RenderSettings
from pipeline.rendering.exporter import ClipExporter
from pipeline.scoring.clip_scorer import ClipScorer

logger = logging.getLogger(__name__)


@dataclass
class PipelineProgress:
    stage: str
    progress: float
    message: str


class Pipeline:
    def __init__(self, on_progress: Callable[[PipelineProgress], None] | None = None):
        self._on_progress = on_progress or (lambda _: None)

    def process(self, video_path: Path, output_dir: Path, render_settings: RenderSettings | None = None) -> list[Path]:
        render_settings = render_settings or RenderSettings()

        audio_path = self._extract_audio(video_path)
        source_width, source_height, duration = self._get_video_info(video_path)

        self._report("transcription", 0.0, "Transcribing audio...")
        transcriber = TranscriptionAnalyzer(
            model_size=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
        transcript = transcriber.analyze(audio_path)
        transcriber.unload()
        self._report("transcription", 1.0, f"Transcribed {len(transcript)} segments")

        self._report("diarization", 0.0, "Identifying speakers...")
        diarizer = DiarizationAnalyzer(
            model=settings.pyannote_model,
            token=settings.huggingface_token,
        )
        speakers = diarizer.analyze(audio_path)
        transcript = DiarizationAnalyzer.assign_speakers(transcript, speakers)
        diarizer.unload()
        self._report("diarization", 1.0, f"Found {len(set(s.speaker for s in speakers))} speakers")

        self._report("prosody", 0.0, "Analyzing audio prosody...")
        prosody_analyzer = ProsodyAnalyzer()
        prosody = prosody_analyzer.analyze(audio_path)
        self._report("prosody", 1.0, f"Found {len(prosody.energy_peaks)} energy peaks, {len(prosody.pauses)} pauses")

        self._report("face_tracking", 0.0, "Tracking faces...")
        face_tracker = FaceTrackingAnalyzer()
        faces = face_tracker.analyze(video_path)
        faces = FaceTrackingAnalyzer.smooth_positions(faces)
        self._report("face_tracking", 1.0, f"Tracked {len(faces)} face frames")

        self._report("scene_detection", 0.0, "Detecting scene changes...")
        scene_detector = SceneDetectionAnalyzer()
        scene_boundaries = scene_detector.analyze(video_path)
        self._report("scene_detection", 1.0, f"Found {len(scene_boundaries)} scene boundaries")

        analysis = AnalysisResult(
            transcript=transcript,
            speakers=speakers,
            prosody=prosody,
            faces=faces,
            scene_boundaries=scene_boundaries,
            duration=duration,
        )

        self._report("scoring", 0.0, "Selecting best clips...")
        scorer = ClipScorer()
        clips = scorer.score(analysis)
        self._report("scoring", 1.0, f"Selected {len(clips)} clips")

        self._report("rendering", 0.0, "Exporting clips...")
        exporter = ClipExporter(render_settings)
        output_paths = exporter.export_all(
            video_path, clips, transcript, faces, output_dir, source_width, source_height
        )
        self._report("rendering", 1.0, f"Exported {len(output_paths)} clips")

        audio_path.unlink(missing_ok=True)

        return output_paths

    def _extract_audio(self, video_path: Path) -> Path:
        self._report("extraction", 0.0, "Extracting audio...")
        audio_path = Path(tempfile.mktemp(suffix=".wav"))
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1",
            str(audio_path),
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        self._report("extraction", 1.0, "Audio extracted")
        return audio_path

    @staticmethod
    def _get_video_info(video_path: Path) -> tuple[int, int, float]:
        cap = cv2.VideoCapture(str(video_path))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        return width, height, duration

    def _report(self, stage: str, progress: float, message: str):
        self._on_progress(PipelineProgress(stage=stage, progress=progress, message=message))
        logger.info("[%s] %s", stage, message)
