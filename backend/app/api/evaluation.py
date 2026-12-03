from fastapi import APIRouter, HTTPException

from app.evaluation import runner
from app.evaluation.presets import preset_config
from app.schemas import EvalRunRequest

router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.post("/runs")
def create_runs(req: EvalRunRequest):
    """Run the labelled dataset against each preset/config (synchronous; first run builds indexes)."""
    jobs = []
    for name in req.presets:
        try:
            jobs.append((name, preset_config(name)))
        except KeyError as e:
            raise HTTPException(400, str(e)) from e
    jobs += [(f"custom_{i + 1}", c) for i, c in enumerate(req.configs)]
    if not jobs:
        raise HTTPException(400, "Provide at least one preset or config")
    return [runner.run_config(cfg, name=name) for name, cfg in jobs]


@router.get("/runs")
def list_runs():
    return runner.list_runs()


@router.get("/runs/{run_id}")
def get_run(run_id: int):
    run = next((r for r in runner.list_runs(with_details=True) if r["id"] == run_id), None)
    if not run:
        raise HTTPException(404, "Run not found")
    return run
