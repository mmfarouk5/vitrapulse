"""HTTP boundaries for durable intake and role-scoped clinical access."""

import json
from collections.abc import Callable
from importlib.resources import files
from typing import TYPE_CHECKING, Annotated, Literal
from uuid import UUID, uuid4

import jwt
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

from vitrapulse.data.ptbxl import LEAD_ORDER
from vitrapulse.service.auth import Actor
from vitrapulse.service.intake import (
    Conflict,
    Forbidden,
    Intake,
    Missing,
    RecordingInput,
    accessible_record,
)
from vitrapulse.service.jobs import read_trace
from vitrapulse.service.metrics import exposition
from vitrapulse.service.observability import stage
from vitrapulse.service.reviews import Reviews, SignInput
from vitrapulse.service.storage import Row
from vitrapulse.serving import RATE

if TYPE_CHECKING:
    from vitrapulse.service.explanations import Explanations


def create_app(
    intake: Intake,
    authorize: Callable[[str], Actor],
    *,
    origin: str,
    explanations: "Explanations | None" = None,
) -> FastAPI:
    app = FastAPI(title="VitraPulse", docs_url=None, redoc_url=None, openapi_url=None)
    reviews = Reviews(intake.db)

    def current_actor(request: Request) -> Actor:
        authorization = request.headers.get("authorization", "")
        token = (
            authorization.removeprefix("Bearer ")
            if authorization.startswith("Bearer ")
            else ""
        )
        if not token:
            token = request.cookies.get("__Host-vitrapulse", "")
            if (
                token
                and request.method not in {"GET", "HEAD"}
                and request.headers.get("origin") != origin
            ):
                raise HTTPException(403, "Origin is invalid")
        if not token:
            raise HTTPException(401, "Authentication is required")
        try:
            return authorize(token)
        except jwt.PyJWTError:
            raise HTTPException(401, "Authentication is required") from None

    @app.exception_handler(RequestValidationError)
    def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = []
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"])
            message = (
                error["msg"]
                if error["type"] in {"value_error", "missing"}
                else error["type"]
            )
            details.append({"field": field, "reason": message})
        return JSONResponse({"detail": details}, status_code=422)

    @app.exception_handler(Forbidden)
    def forbidden(_: Request, exc: Forbidden) -> JSONResponse:
        return JSONResponse(
            {"detail": "Submission is outside the caller scope"}, status_code=403
        )

    @app.exception_handler(Missing)
    def missing(_: Request, exc: Missing) -> JSONResponse:
        return JSONResponse({"detail": "Record unavailable"}, status_code=404)

    @app.exception_handler(Conflict)
    def conflict(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse(
            {"detail": "Submission or review conflicts with the saved version"},
            status_code=409,
        )

    @app.middleware("http")
    async def protect_response(
        request: Request, next_handler: RequestResponseEndpoint
    ) -> Response:
        if request.method == "POST" and "content-length" not in request.headers:
            return JSONResponse(
                {"detail": "Content-Length is required"}, status_code=411
            )
        declared = request.headers.get("content-length", "0")
        if not declared.isdecimal() or int(declared) > 1_048_576:
            return JSONResponse({"detail": "Request is too large"}, status_code=413)
        response = await next_handler(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "up"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        try:
            intake.ready()
        except Exception:  # noqa: BLE001 - readiness converts dependency failures to a safe 503
            raise HTTPException(503, "Intake dependencies unavailable") from None
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics(actor: Annotated[Actor, Depends(current_actor)]) -> Response:
        if actor.role != "operations":
            raise Missing
        return Response(exposition(intake.db), media_type="text/plain; version=0.0.4")

    @app.post("/recordings", status_code=202)
    def post_recording(
        recording: RecordingInput,
        actor: Annotated[Actor, Depends(current_actor)],
        idempotency_key: Annotated[str, Header(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")],
    ) -> Row:
        correlation = uuid4()
        with stage("intake", correlation, package=intake.release):
            accepted = intake.submit(actor, recording, idempotency_key, correlation)
        return {
            "recording_id": accepted.recording_id,
            "job_id": accepted.job_id,
            "status_url": accepted.status_url,
        }

    def job_view(actor: Actor, job_id: UUID) -> Row:
        accessible_record(intake.db, actor, job_id, by_job=True)
        with intake.db.transaction() as conn:
            row = conn.execute(
                "SELECT state, failure_code FROM vp_jobs WHERE id = %s", (job_id,)
            ).fetchone()
        if row is None:
            raise Missing
        return {
            "job_id": str(job_id),
            "state": row["state"],
            "failure_code": row["failure_code"],
        }

    @app.get("/jobs/{job_id}")
    def get_job(job_id: UUID, actor: Annotated[Actor, Depends(current_actor)]) -> Row:
        return job_view(actor, job_id)

    @app.get("/jobs/{job_id}/events")
    def events(
        job_id: UUID, actor: Annotated[Actor, Depends(current_actor)]
    ) -> Response:
        state = json.dumps(job_view(actor, job_id), separators=(",", ":"))
        return Response(
            f"retry: 3000\nevent: status\ndata: {state}\n\n",
            media_type="text/event-stream",
        )

    @app.get("/recordings/{recording_id}")
    def get_recording(
        recording_id: UUID, actor: Annotated[Actor, Depends(current_actor)]
    ) -> Row:
        recording = accessible_record(intake.db, actor, recording_id)
        return {
            "recording_id": recording_id,
            "job_id": recording["job_id"],
            "captured_at": recording["captured_at"],
            "leads": LEAD_ORDER,
            "rate": RATE,
            "units": "mV",
            "waveform": read_trace(intake.storage, recording).tolist(),
        }

    @app.get("/recordings/{recording_id}/report")
    def report(
        recording_id: UUID, actor: Annotated[Actor, Depends(current_actor)]
    ) -> Row | None:
        return reviews.latest(actor, recording_id)

    @app.get("/reviews")
    def queue(actor: Annotated[Actor, Depends(current_actor)]) -> list[Row]:
        return reviews.queue(actor)

    @app.get("/reviews/{recording_id}")
    def review(
        recording_id: UUID, actor: Annotated[Actor, Depends(current_actor)]
    ) -> Row:
        return {
            **reviews.context(actor, recording_id),
            "explanations_available": explanations is not None,
        }

    @app.get("/reviews/{recording_id}/explanation")
    def explanation(
        recording_id: UUID,
        actor: Annotated[Actor, Depends(current_actor)],
        target: Literal["NORM", "MI", "ISCHEMIA", "STTC", "BBB", "OTHER_CD", "HYP"],
        method: Literal["grad-cam", "integrated-gradients"],
    ) -> Row:
        if explanations is None:
            raise Missing
        return explanations.get(actor, recording_id, target, method)

    @app.post("/reviews/{recording_id}/sign", status_code=201)
    def sign(
        recording_id: UUID,
        body: SignInput,
        actor: Annotated[Actor, Depends(current_actor)],
    ) -> Row:
        return reviews.sign(actor, recording_id, body)

    @app.get("/patient/recordings/{recording_id}", response_class=HTMLResponse)
    def patient_page(
        recording_id: UUID, actor: Annotated[Actor, Depends(current_actor)]
    ) -> HTMLResponse:
        accessible_record(intake.db, actor, recording_id)
        return HTMLResponse(
            files("vitrapulse.service")
            .joinpath("web/patient.html")
            .read_text(encoding="utf-8")
        )

    @app.get("/clinician/review", response_class=HTMLResponse)
    @app.get("/clinician/review/{recording_id}", response_class=HTMLResponse)
    def clinician_page(
        actor: Annotated[Actor, Depends(current_actor)],
        recording_id: UUID | None = None,
    ) -> HTMLResponse:
        if actor.role != "clinician":
            raise Missing
        if recording_id is not None:
            accessible_record(intake.db, actor, recording_id, clinical=True)
        return HTMLResponse(
            files("vitrapulse.service")
            .joinpath("web/clinician.html")
            .read_text(encoding="utf-8")
        )

    @app.get("/ui-assets/{name}")
    def asset(name: str) -> Response:
        allowed = {
            "review.css": "text/css",
            "patient.js": "text/javascript",
            "waveform.js": "text/javascript",
            "clinician.js": "text/javascript",
        }
        if name not in allowed:
            raise Missing
        return Response(
            files("vitrapulse.service").joinpath("web", name).read_bytes(),
            media_type=allowed[name],
        )

    return app
