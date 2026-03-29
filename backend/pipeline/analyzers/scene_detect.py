from pathlib import Path

from scenedetect import AdaptiveDetector, open_video, SceneManager

from pipeline.models import SceneBoundary


class SceneDetectionAnalyzer:
    def __init__(self, threshold: float = 27.0, min_scene_len: int = 15):
        self._threshold = threshold
        self._min_scene_len = min_scene_len

    def analyze(self, video_path: Path) -> list[SceneBoundary]:
        video = open_video(str(video_path))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            AdaptiveDetector(
                adaptive_threshold=self._threshold,
                min_scene_len=self._min_scene_len,
            )
        )
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()

        boundaries = []
        for scene_start, scene_end in scene_list:
            boundaries.append(
                SceneBoundary(
                    time=scene_start.get_seconds(),
                    score=1.0,
                )
            )

        return boundaries
