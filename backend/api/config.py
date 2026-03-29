from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    upload_dir: Path = Path("data/uploads")
    output_dir: Path = Path("data/output")

    whisper_model: str = "large-v3"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"

    pyannote_model: str = "pyannote/speaker-diarization-3.1"
    huggingface_token: str = ""

    ollama_model: str = "llama3"
    ollama_base_url: str = "http://localhost:11434"

    min_clip_duration: float = 15.0
    max_clip_duration: float = 90.0
    target_clip_count: int = 10

    model_config = {"env_prefix": "CLIPPER_", "env_file": ".env"}


settings = Settings()
