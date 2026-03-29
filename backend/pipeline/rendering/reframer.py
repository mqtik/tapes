from pipeline.models import FaceFrame, RenderSettings


class SmartReframer:
    def __init__(self, source_width: int, source_height: int, settings: RenderSettings):
        self._src_w = source_width
        self._src_h = source_height
        self._settings = settings
        self._target_w, self._target_h = settings.resolution

    def compute_crop(self, faces: list[FaceFrame], time: float) -> tuple[int, int, int, int]:
        aspect_parts = self._settings.aspect_ratio.split(":")
        target_aspect = int(aspect_parts[0]) / int(aspect_parts[1])

        if target_aspect >= self._src_w / self._src_h:
            crop_w = self._src_w
            crop_h = int(self._src_w / target_aspect)
        else:
            crop_h = self._src_h
            crop_w = int(self._src_h * target_aspect)

        face = self._find_nearest_face(faces, time)
        if face:
            center_x = face.x + face.width / 2
            center_y = face.y + face.height / 2
        else:
            center_x = self._src_w / 2
            center_y = self._src_h / 2

        x = int(max(0, min(center_x - crop_w / 2, self._src_w - crop_w)))
        y = int(max(0, min(center_y - crop_h / 2, self._src_h - crop_h)))

        return x, y, crop_w, crop_h

    def build_crop_keyframes(
        self, faces: list[FaceFrame], start: float, end: float, fps: float = 30.0
    ) -> list[tuple[float, int, int, int, int]]:
        keyframes = []
        step = 1.0 / fps * 5
        t = start

        while t <= end:
            crop = self.compute_crop(faces, t)
            keyframes.append((t, *crop))
            t += step

        return keyframes

    @staticmethod
    def _find_nearest_face(faces: list[FaceFrame], time: float) -> FaceFrame | None:
        if not faces:
            return None

        best = None
        best_dist = float("inf")
        for f in faces:
            dist = abs(f.time - time)
            if dist < best_dist:
                best_dist = dist
                best = f

        return best
