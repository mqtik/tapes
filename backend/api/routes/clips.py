from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

from api.routes.jobs import job_store

router = APIRouter()


@router.get("/jobs/{job_id}/clips")
async def list_clips(job_id: str):
    job = job_store.get(job_id)
    if not job:
        return {"error": "Job not found"}, 404

    clips = []
    for i, path in enumerate(job.get("clips", [])):
        p = Path(path)
        clips.append({
            "index": i,
            "filename": p.name,
            "size_bytes": p.stat().st_size if p.exists() else 0,
            "download_url": f"/jobs/{job_id}/clips/{i}/download",
        })

    return {"clips": clips}


@router.get("/jobs/{job_id}/clips/{clip_index}/download")
async def download_clip(job_id: str, clip_index: int):
    job = job_store.get(job_id)
    if not job:
        return {"error": "Job not found"}, 404

    clips = job.get("clips", [])
    if clip_index >= len(clips):
        return {"error": "Clip not found"}, 404

    path = Path(clips[clip_index])
    if not path.exists():
        return {"error": "File not found"}, 404

    return FileResponse(path, media_type="video/mp4", filename=path.name)
