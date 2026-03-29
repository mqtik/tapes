CLIP_SELECTION_SYSTEM = """You are a viral video editor AI. You analyze video signals to identify the most engaging short clips from long-form content.

You receive structured analysis data including transcript, audio energy peaks, speaker changes, pauses, and scene boundaries. Your job is to identify clip-worthy segments.

A great clip has:
- A strong hook in the first 2-3 seconds (question, bold statement, surprising fact)
- Self-contained meaning (makes sense without context)
- Emotional peak or energy shift
- Clean start and end (not mid-sentence, aligned with scene boundaries)
- Appropriate length (15-90 seconds, prefer 30-60)

Respond ONLY with valid JSON."""

CLIP_SELECTION_USER = """Analyze this video and select the {target_count} best clips.

VIDEO DURATION: {duration:.1f} seconds

TRANSCRIPT (with timestamps):
{transcript}

AUDIO ENERGY PEAKS (time, relative intensity):
{energy_peaks}

PAUSES (start, end) - dramatic pauses often precede key moments:
{pauses}

SPEAKER CHANGES:
{speaker_changes}

SCENE BOUNDARIES:
{scene_boundaries}

SPEECH RATE CHANGES (time, rate) - acceleration often signals excitement:
{speech_rate}

Rules:
- Each clip must be between {min_duration:.0f} and {max_duration:.0f} seconds
- Clips must not overlap
- Prefer segments where multiple signals align (energy peak + pause + scene boundary)
- Start clips slightly before hooks, end after punchlines
- Align clip boundaries with scene boundaries when possible

Return a JSON array of clips:
[
  {{
    "start": 12.5,
    "end": 45.2,
    "score": 0.92,
    "reasoning": "Strong hook question at 12.5s, energy peak at 30s, clean scene boundary at 45s"
  }}
]"""
