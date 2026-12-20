"""Generation endpoints: start a job, poll it, load its mesh into the viewer,
export it as 3MF or STL."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from core import jobs
from core.model import colors_used, export_3mf_bytes, export_stl_bytes
from core.viewer import viewer_payload
from models import ExportRequest, GenerateRequest

router = APIRouter(prefix="/api", tags=["generate"])


def _job_or_404(job_id: str) -> jobs.Job:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=404, detail="Unknown job; generate the model again."
        )
    return job


def _done_job(job_id: str) -> jobs.Job:
    job = _job_or_404(job_id)
    if job.status != "done" or job.model is None:
        raise HTTPException(
            status_code=409, detail=f"The model isn't ready (status: {job.status})."
        )
    return job


@router.post("/generate")
def generate(req: GenerateRequest):
    job = jobs.start(req)
    return {"job_id": job.id}


@router.get("/jobs/{job_id}")
def job_status(job_id: str):
    return _job_or_404(job_id).summary()


@router.get("/jobs/{job_id}/mesh")
def job_mesh(job_id: str):
    job = _done_job(job_id)
    return Response(viewer_payload(job.model), media_type="application/octet-stream")


@router.post("/jobs/{job_id}/export")
def job_export(job_id: str, req: ExportRequest):
    job = _done_job(job_id)
    colors = req.colors.model_dump()
    bands = [b.model_dump() for b in req.bands]
    try:
        if req.format == "stl":
            data = export_stl_bytes(job.model, req.include)
            media, filename = "model/stl", "topo-maps.stl"
        else:
            data = export_3mf_bytes(
                job.model,
                mode=req.mode,
                colors=colors,
                bands=bands,
                include=req.include,
            )
            media, filename = "model/3mf", "topo-maps.3mf"
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    n_colors = colors_used(
        job.model, mode=req.mode, colors=colors, bands=bands, include=req.include
    )
    return Response(
        data,
        media_type=media,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Colors-Used": str(n_colors),
        },
    )
