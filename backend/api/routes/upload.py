import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile

from api.config import settings
from api.routes.jobs import job_store, start_job

router = APIRouter()


@router.post("/upload")
async def upload_video(file: UploadFile):
    job_id = str(uuid.uuid4())
    upload_dir = settings.upload_dir / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    video_path = upload_dir / file.filename
    with open(video_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    output_dir = settings.output_dir / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    job_store[job_id] = {
        "id": job_id,
        "status": "queued",
        "video_path": str(video_path),
        "output_dir": str(output_dir),
        "progress": [],
        "clips": [],
    }

    start_job(job_id, video_path, output_dir)

    return {"job_id": job_id, "status": "queued"}
