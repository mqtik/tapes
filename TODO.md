# Tapes - Windows Setup (RTX 3080)

## Prerequisites

1. **Python 3.10+** — https://python.org/downloads
2. **CUDA Toolkit 12.x** — https://developer.nvidia.com/cuda-downloads
3. **FFmpeg** — https://ffmpeg.org/download.html (add to PATH)
4. **Ollama** — https://ollama.com/download/windows
5. **Git** — https://git-scm.com/download/win
6. **Node.js 20+** — https://nodejs.org (for the frontend)

## Backend Setup

```bash
git clone git@github.com:mqtik/tapes.git
cd tapes/backend

python -m venv .venv
.venv\Scripts\activate

pip install -e .

cp .env.example .env
```

Edit `.env`:
- Set `CLIPPER_HUGGINGFACE_TOKEN` — get one at https://huggingface.co/settings/tokens (need access to pyannote models)
- Set `CLIPPER_WHISPER_DEVICE=cuda`
- Set `CLIPPER_WHISPER_COMPUTE_TYPE=float16`

## PyAnnote Access

pyannote/speaker-diarization-3.1 requires accepting the license:
1. Go to https://huggingface.co/pyannote/speaker-diarization-3.1
2. Accept the terms
3. Go to https://huggingface.co/pyannote/segmentation-3.0
4. Accept the terms

## Ollama Setup

```bash
ollama pull llama3
```

Ollama runs on http://localhost:11434 by default.

## Run the Backend

```bash
cd tapes/backend
.venv\Scripts\activate
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Access from any machine on the network at `http://<windows-ip>:8000/health`

## Frontend Setup

```bash
cd tapes/frontend
npm install
npm run dev
```

## VRAM Budget (RTX 3080 = 10 GB)

Models run sequentially, not simultaneously:

| Step | VRAM |
|---|---|
| faster-whisper large-v3 | ~3 GB |
| pyannote diarization | ~2 GB |
| librosa (CPU) | 0 |
| MediaPipe (CPU) | ~0.5 GB |
| PySceneDetect (CPU) | 0 |
| Llama 3 8B Q4 (Ollama) | ~5 GB |
| FFmpeg (NVENC optional) | ~0.5 GB |

## Firewall

To access the backend from your Mac over LAN, allow port 8000 through Windows Firewall:
```powershell
netsh advfirewall firewall add rule name="Tapes API" dir=in action=allow protocol=TCP localport=8000
```

## TODO

- [ ] Frontend UI (React + Vite + Tauri)
- [ ] Docker setup for cloud deployment
- [ ] Expression analysis (OpenFace/EmotiEffLib integration)
- [ ] Virality scoring model (fine-tuned, beyond LLM prompting)
- [ ] Caption style editor
- [ ] Multi-language dubbing pipeline
- [ ] Batch processing (multiple videos)
- [ ] User authentication for cloud mode
