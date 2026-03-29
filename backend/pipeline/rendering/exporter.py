import logging
import subprocess
from pathlib import Path

from pipeline.models import ClipCandidate, FaceFrame, RenderSettings, TranscriptSegment
from pipeline.rendering.captioner import CaptionGenerator
from pipeline.rendering.reframer import SmartReframer

logger = logging.getLogger(__name__)


class ClipExporter:
    def __init__(self, render_settings: RenderSettings | None = None):
        self._settings = render_settings or RenderSettings()
        self._captioner = CaptionGenerator(style=self._settings.caption_style)

    def export(
        self,
        video_path: Path,
        clip: ClipCandidate,
        segments: list[TranscriptSegment],
        faces: list[FaceFrame],
        output_dir: Path,
        clip_index: int,
        source_width: int,
        source_height: int,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"clip_{clip_index:03d}.{self._settings.output_format}"
        subs_path = output_dir / f"clip_{clip_index:03d}.ass"

        clip_segments = [s for s in segments if s.start >= clip.start and s.end <= clip.end]
        self._captioner.generate_ass(clip_segments, clip.start, subs_path, self._settings.resolution)

        reframer = SmartReframer(source_width, source_height, self._settings)
        clip_faces = [f for f in faces if clip.start <= f.time <= clip.end]
        mid_time = (clip.start + clip.end) / 2
        crop_x, crop_y, crop_w, crop_h = reframer.compute_crop(clip_faces, mid_time)

        target_w, target_h = self._settings.resolution

        filter_parts = [
            f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y}",
            f"scale={target_w}:{target_h}",
            f"ass='{subs_path}'",
        ]
        vf = ",".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(clip.start),
            "-to", str(clip.end),
            "-i", str(video_path),
            "-vf", vf,
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(output_path),
        ]

        logger.info("Exporting clip %d: %.1fs - %.1fs", clip_index, clip.start, clip.end)
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error("FFmpeg failed for clip %d: %s", clip_index, result.stderr[:500])
            raise RuntimeError(f"FFmpeg export failed: {result.stderr[:200]}")

        return output_path

    def export_all(
        self,
        video_path: Path,
        clips: list[ClipCandidate],
        segments: list[TranscriptSegment],
        faces: list[FaceFrame],
        output_dir: Path,
        source_width: int,
        source_height: int,
    ) -> list[Path]:
        paths = []
        for i, clip in enumerate(clips):
            path = self.export(
                video_path, clip, segments, faces, output_dir, i, source_width, source_height
            )
            paths.append(path)
        return paths
