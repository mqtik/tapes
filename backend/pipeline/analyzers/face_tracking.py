from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from pipeline.models import FaceFrame


class FaceTrackingAnalyzer:
    def __init__(self, sample_fps: float = 5.0, min_detection_confidence: float = 0.5):
        self._sample_fps = sample_fps
        self._min_confidence = min_detection_confidence

    def analyze(self, video_path: Path) -> list[FaceFrame]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(video_fps / self._sample_fps))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        faces = []
        frame_idx = 0

        with mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=self._min_confidence,
        ) as face_detection:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % frame_interval == 0:
                    time = frame_idx / video_fps
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_detection.process(rgb)

                    if results.detections:
                        detection = results.detections[0]
                        bbox = detection.location_data.relative_bounding_box
                        faces.append(
                            FaceFrame(
                                time=time,
                                x=bbox.xmin * frame_width,
                                y=bbox.ymin * frame_height,
                                width=bbox.width * frame_width,
                                height=bbox.height * frame_height,
                                confidence=detection.score[0] if detection.score else 0.0,
                            )
                        )

                frame_idx += 1

        cap.release()
        return faces

    @staticmethod
    def smooth_positions(faces: list[FaceFrame], window: int = 5) -> list[FaceFrame]:
        if len(faces) < window:
            return faces

        smoothed = []
        for i, face in enumerate(faces):
            start = max(0, i - window // 2)
            end = min(len(faces), i + window // 2 + 1)
            neighborhood = faces[start:end]

            smoothed.append(
                FaceFrame(
                    time=face.time,
                    x=np.mean([f.x for f in neighborhood]),
                    y=np.mean([f.y for f in neighborhood]),
                    width=np.mean([f.width for f in neighborhood]),
                    height=np.mean([f.height for f in neighborhood]),
                    expression=face.expression,
                    confidence=face.confidence,
                )
            )

        return smoothed
