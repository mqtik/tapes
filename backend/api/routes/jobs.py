import asyncio
import threading
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from pipeline.models import RenderSettings
from pipeline.orchestrator import Pipeline, PipelineProgress

router = APIRouter()

job_store: dict[str, dict] = {}
job_subscribers: dict[str, list[asyncio.Queue]] = {}


def start_job(job_id: str, video_path: Path, output_dir: Path):
    thread = threading.Thread(target=_run_job, args=(job_id, video_path, output_dir), daemon=True)
    thread.start()


def _run_job(job_id: str, video_path: Path, output_dir: Path):
    job = job_store[job_id]
    job["status"] = "processing"

    def on_progress(p: PipelineProgress):
        entry = {"stage": p.stage, "progress": p.progress, "message": p.message}
        job["progress"].append(entry)
        _notify_subscribers(job_id, entry)

    try:
        pipeline = Pipeline(on_progress=on_progress)
        output_paths = pipeline.process(video_path, output_dir, RenderSettings())
        job["status"] = "completed"
        job["clips"] = [str(p) for p in output_paths]
        _notify_subscribers(job_id, {"stage": "done", "progress": 1.0, "message": "Complete"})
    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
        _notify_subscribers(job_id, {"stage": "error", "progress": 0, "message": str(e)})


def _notify_subscribers(job_id: str, data: dict):
    for queue in job_subscribers.get(job_id, []):
        try:
            queue.put_nowait(data)
        except asyncio.QueueFull:
            pass


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = job_store.get(job_id)
    if not job:
        return {"error": "Job not found"}, 404
    return {
        "id": job["id"],
        "status": job["status"],
        "progress": job["progress"],
        "clips": job.get("clips", []),
        "error": job.get("error"),
    }


@router.websocket("/jobs/{job_id}/ws")
async def job_websocket(websocket: WebSocket, job_id: str):
    await websocket.accept()

    if job_id not in job_store:
        await websocket.close(code=4004, reason="Job not found")
        return

    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    job_subscribers.setdefault(job_id, []).append(queue)

    job = job_store[job_id]
    for entry in job["progress"]:
        await websocket.send_json(entry)

    try:
        while True:
            data = await queue.get()
            await websocket.send_json(data)
            if data.get("stage") in ("done", "error"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        job_subscribers[job_id].remove(queue)
