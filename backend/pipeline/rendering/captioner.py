from pathlib import Path

from pipeline.models import TranscriptSegment, WordSegment


CAPTION_STYLES = {
    "bold_bottom": {
        "font_name": "Arial",
        "font_size": 22,
        "primary_color": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "outline_width": 3,
        "alignment": 2,
        "margin_v": 60,
        "bold": True,
    },
    "centered": {
        "font_name": "Arial",
        "font_size": 28,
        "primary_color": "&H00FFFFFF",
        "outline_color": "&H00000000",
        "outline_width": 4,
        "alignment": 5,
        "margin_v": 0,
        "bold": True,
    },
}


class CaptionGenerator:
    def __init__(self, style: str = "bold_bottom", max_words_per_line: int = 6):
        self._style_name = style
        self._style = CAPTION_STYLES.get(style, CAPTION_STYLES["bold_bottom"])
        self._max_words = max_words_per_line

    def generate_ass(
        self,
        segments: list[TranscriptSegment],
        clip_start: float,
        output_path: Path,
        resolution: tuple[int, int] = (1080, 1920),
    ) -> Path:
        width, height = resolution
        style = self._style

        header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style['font_name']},{style['font_size']},{style['primary_color']},&H000000FF,{style['outline_color']},&H80000000,{-1 if style['bold'] else 0},0,0,0,100,100,0,0,1,{style['outline_width']},0,{style['alignment']},20,20,{style['margin_v']},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

        events = []
        for seg in segments:
            if seg.words:
                lines = self._split_words_into_lines(seg.words, clip_start)
                events.extend(lines)
            else:
                start_ts = self._format_timestamp(seg.start - clip_start)
                end_ts = self._format_timestamp(seg.end - clip_start)
                events.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{seg.text}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(header + "\n".join(events))
        return output_path

    def _split_words_into_lines(
        self, words: list[WordSegment], clip_start: float
    ) -> list[str]:
        lines = []
        chunk: list[WordSegment] = []

        for word in words:
            chunk.append(word)
            if len(chunk) >= self._max_words:
                lines.append(self._make_dialogue_line(chunk, clip_start))
                chunk = []

        if chunk:
            lines.append(self._make_dialogue_line(chunk, clip_start))

        return lines

    def _make_dialogue_line(self, words: list[WordSegment], clip_start: float) -> str:
        text = " ".join(w.word for w in words)
        start = self._format_timestamp(words[0].start - clip_start)
        end = self._format_timestamp(words[-1].end - clip_start)
        return f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}"

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        if seconds < 0:
            seconds = 0
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        cs = int((seconds % 1) * 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
