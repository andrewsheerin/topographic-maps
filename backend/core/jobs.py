"""Generation jobs: one background thread per request, polled by the UI for
progress, holding the finished Model for the viewer and the exports.

The smallest thing that gives a progress bar and lets the viewer and the
export work from the same geometry. Only the newest jobs are kept: a
finished Model holds its parts' meshes and their caches, hundreds of
megabytes to a gigabyte for a town or Cape Cod at 10 m, and the UI only ever
reads the latest job, so the one being viewed and the one being built are
enough (F-70: six kept models reached several gigabytes)."""

import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field

from core import pipeline
from core.model import Model
from models.schemas import GenerateRequest

MAX_JOBS = 2


@dataclass
class Job:
    id: str
    request: GenerateRequest
    status: str = "running"  # running | done | error
    step: str = "queued"
    progress: float = 0.0
    detail: str = ""
    log: list[dict] = field(default_factory=list)
    error: str | None = None
    model: Model | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def summary(self) -> dict:
        out = {
            "id": self.id,
            "status": self.status,
            "step": self.step,
            "progress": round(self.progress, 3),
            "detail": self.detail,
            "log": self.log,
            "error": self.error,
            "elapsed_s": round((self.finished or time.time()) - self.started, 1),
        }
        if self.model is not None:
            out["model"] = self.model.summary()
        return out


_jobs: OrderedDict[str, Job] = OrderedDict()
_lock = threading.Lock()


def _run(job: Job) -> None:
    def progress(step: str, frac: float, detail: str) -> None:
        job.step, job.progress, job.detail = step, float(frac), detail
        job.log.append(
            {"t": round(time.time() - job.started, 1), "step": step, "detail": detail}
        )

    try:
        job.model = pipeline.generate(job.request, progress)
        job.status = "done"
    except Exception as e:  # the message goes to the UI; the trace to the console
        job.status = "error"
        job.error = str(e) or e.__class__.__name__
        traceback.print_exc()
    finally:
        job.finished = time.time()


def start(request: GenerateRequest) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], request=request)
    with _lock:
        _jobs[job.id] = job
        while len(_jobs) > MAX_JOBS:
            _jobs.popitem(last=False)
    threading.Thread(
        target=_run, args=(job,), daemon=True, name=f"job-{job.id}"
    ).start()
    return job


def get(job_id: str) -> Job | None:
    with _lock:
        return _jobs.get(job_id)
