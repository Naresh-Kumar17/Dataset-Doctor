"""Opt-in local web API for the shared research lifecycle."""
from ipaddress import ip_address
import os
from pathlib import Path
import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.templating import Jinja2Templates

from doctor.loader import LoaderError, MAX_FILE_SIZE_BYTES, load_csv
from doctor.research import ExperimentNotFound, ResearchError, ResearchStore
from doctor.research_evaluation import ResearchConfig

router = APIRouter(prefix="/research", tags=["research"])
UPLOAD_LIMIT = min(MAX_FILE_SIZE_BYTES, 12 * 1024 * 1024)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


def require_local_research(request):
    if os.getenv("DATASET_DOCTOR_RESEARCH_WEB") != "1" or request.client is None:
        raise HTTPException(404, "Research API is disabled.")
    try:
        local = ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    if not local:
        raise HTTPException(404, "Research API is local-only.")


def _service():
    return ResearchStore(Path(os.getenv("DATASET_DOCTOR_RESEARCH_DB", "experiments/research.sqlite3")))


def register_legacy_exposure(frame):
    if os.getenv("DATASET_DOCTOR_RESEARCH_WEB") == "1":
        store = _call(_service)
        _call(store.record_exploratory_access, frame)


def _credential(authorization):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(404, "Experiment not found.")
    return authorization.removeprefix("Bearer ")


def _call(operation, *args):
    try:
        return operation(*args)
    except ExperimentNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except ResearchError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (LoaderError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except sqlite3.OperationalError as exc:
        raise HTTPException(503, "The local experiment store is busy or unavailable.") from exc


@router.get("/")
def research_page(request: Request):
    return templates.TemplateResponse(request, "research.html")


@router.post("/experiments", status_code=201)
def create(request: Request, file: Annotated[UploadFile, File()], target: Annotated[str, Form()],
           task: Annotated[Literal["classification", "regression"], Form()],
           seed: Annotated[int, Form()] = 42, group: Annotated[str | None, Form()] = None,
           time: Annotated[str | None, Form()] = None,
           exclude: Annotated[list[str] | None, Form()] = None,
           selector: Annotated[Literal["max_mean", "guarded"], Form()] = "max_mean"):
    store = _call(_service)
    frame, _ = _call(load_csv, file.file, "research.csv", UPLOAD_LIMIT)
    return _call(store.create, frame, ResearchConfig(target, task, seed, group, time,
                                                      excluded_features=tuple(exclude or ()), selector=selector))


@router.get("/experiments/{experiment}")
def status(request: Request, experiment: str, authorization: Annotated[str | None, Header()] = None):
    store = _call(_service)
    return _call(store.status, experiment, _credential(authorization))


@router.post("/experiments/{experiment}/{action}")
def transition(request: Request, experiment: str,
               action: Literal["explore", "freeze", "evaluate", "invalidate", "export"],
               file: Annotated[UploadFile | None, File()] = None,
               authorization: Annotated[str | None, Header()] = None):
    store = _call(_service)
    credential = _credential(authorization)
    if action in ("invalidate", "export"):
        operation = store.invalidate if action == "invalidate" else store.export
        return _call(operation, experiment, credential)
    if action == "evaluate" and _call(store.status, experiment, credential)["state"] == "FINAL_EVALUATED":
        return _call(store.evaluate, experiment, credential, None)
    if file is None:
        raise HTTPException(422, "Attach the original CSV.")
    frame, _ = _call(load_csv, file.file, "research.csv", UPLOAD_LIMIT)
    operation = {"explore": store.explore, "freeze": store.freeze, "evaluate": store.evaluate}[action]
    return _call(operation, experiment, credential, frame)
