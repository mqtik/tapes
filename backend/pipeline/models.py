from dataclasses import dataclass, field


@dataclass
class WordSegment:
    word: str
    start: float
    end: float
    confidence: float


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    words: list[WordSegment] = field(default_factory=list)
    speaker: str | None = None


@dataclass
class SpeakerSegment:
    speaker: str
    start: float
    end: float


@dataclass
class EnergyPeak:
    time: float
    intensity: float


@dataclass
class ProsodyFeatures:
    energy_peaks: list[EnergyPeak]
    pitch_contour: list[tuple[float, float]]
    pauses: list[tuple[float, float]]
    speech_rate: list[tuple[float, float]]


@dataclass
class FaceFrame:
    time: float
    x: float
    y: float
    width: float
    height: float
    expression: str | None = None
    confidence: float = 0.0


@dataclass
class SceneBoundary:
    time: float
    score: float


@dataclass
class ClipCandidate:
    start: float
    end: float
    score: float
    reasoning: str
    transcript: str
    signals: dict = field(default_factory=dict)


@dataclass
class AnalysisResult:
    transcript: list[TranscriptSegment]
    speakers: list[SpeakerSegment]
    prosody: ProsodyFeatures
    faces: list[FaceFrame]
    scene_boundaries: list[SceneBoundary]
    duration: float


@dataclass
class RenderSettings:
    aspect_ratio: str = "9:16"
    caption_style: str = "bold_bottom"
    output_format: str = "mp4"
    resolution: tuple[int, int] = (1080, 1920)
