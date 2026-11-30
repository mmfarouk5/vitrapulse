"""Patient and assigned-doctor views over private recordings."""

import hashlib
import logging
import pickle
import re
from pathlib import Path
from uuid import UUID, uuid4, uuid5

import numpy as np
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from vitrapulse.bundle import load_bundle
from vitrapulse.devices import prepare_upload
from vitrapulse.labels import LABEL_ORDER
from vitrapulse.logging import configure_logging
from vitrapulse.service.accounts import (
    SESSION_COOKIE,
    account_routes,
    browser_request,
    session_user,
)
from vitrapulse.service.storage import Settings, Store, model_id, token_digest
from vitrapulse.service.worker import original


class Findings(BaseModel):
    findings: str = Field(min_length=1, max_length=20000, pattern=r"\S")


class Release(Findings):
    expected_version: int = Field(ge=0)


class Target(BaseModel):
    target: str


def audit(db, actor, recording, action):
    db.execute(
        "INSERT INTO audit_event(actor_id,recording_id,action) VALUES (%s,%s,%s)",
        (actor["id"], recording, action),
    )


CASE = """
 SELECT r.*, v.version, q.findings, q.repeat_requested
 FROM recording r LEFT JOIN review q ON q.recording_id=r.id
 LEFT JOIN LATERAL (SELECT max(version) AS version FROM signed_report WHERE recording_id=r.id) v ON true
 WHERE NOT r.deleted AND r.state!='uploading' AND ((%s='patient' AND r.patient_id=%s) OR
 (%s='doctor' AND COALESCE(r.doctor_id, (SELECT a.doctor_id FROM doctor_assignment a
                                        WHERE a.patient_id=r.patient_id))=%s))
"""

DOCTOR_DIRECTORY = """
 SELECT u.id, CASE WHEN u.deleted_at IS NOT NULL THEN 'Deleted doctor'
                   WHEN u.display_name IS NOT NULL AND c.email IS NOT NULL
                        THEN u.display_name || ' · ' || c.email
                   ELSE COALESCE(u.display_name, c.email, 'Doctor ' || u.id::text) END AS label
 FROM app_user u LEFT JOIN account_credentials c ON c.user_id=u.id
 WHERE u.role='doctor'
"""


def summary(row):
    if row["version"]:
        status = "Report ready"
    elif row["repeat_requested"]:
        status = "Repeat ECG requested"
    elif row["state"] == "queued":
        status = "Received"
    else:
        status = "Waiting for doctor"
    return {"id": row["id"], "status": status}


def create_app(store=None):
    configure_logging()
    store = store or Store(Settings.environment())
    store.check_private()
    app = FastAPI(title="VitraPulse")

    @app.middleware("http")
    async def set_cache_policy(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        elif path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(RequestValidationError)
    async def validate_request(request, error):
        if request.url.path.startswith("/api/auth/"):
            return JSONResponse(
                status_code=422,
                content={"detail": "Check your account details and try again."},
            )
        return await request_validation_exception_handler(request, error)

    @app.exception_handler(BotoCoreError)
    @app.exception_handler(ClientError)
    @app.exception_handler(psycopg.Error)
    async def storage_unavailable(request, error):
        return JSONResponse(
            status_code=503,
            content={"detail": "Storage unavailable. Retry the request."},
        )

    web = Path(__file__).resolve().parents[1] / "web"
    revision = hashlib.sha256()
    for asset in sorted(web.iterdir()):
        if asset.is_file():
            revision.update(asset.name.encode())
            revision.update(hashlib.sha256(asset.read_bytes()).digest())
    static_prefix = f"/static/{revision.hexdigest()[:16]}"
    index = (web / "index.html").read_text(encoding="utf-8")
    index = index.replace('"/static/', f'"{static_prefix}/')
    app.mount(static_prefix, StaticFiles(directory=web), name="versioned_static")
    app.mount("/static", StaticFiles(directory=web), name="static")

    @app.get("/", response_class=HTMLResponse)
    def home():
        return index

    def db_session():
        with store.connect() as db:
            yield db

    def auth(
        request: Request,
        authorization: str = Header(default=""),
        db=Depends(db_session, scope="function"),
    ):
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            actor = db.execute(
                """SELECT u.id,u.role,u.display_name AS name,c.email FROM app_user u
                   LEFT JOIN account_credentials c ON c.user_id=u.id
                   WHERE u.token_hash=%s AND u.deleted_at IS NULL""",
                (token_digest(token),),
            ).fetchone()
            expected_account = request.headers.get("X-VitraPulse-Account")
            if actor and (
                expected_account is None or expected_account == str(actor["id"])
            ):
                return actor
        if not authorization and (token := request.cookies.get(SESSION_COOKIE)):
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                browser_request(request)
            if actor := session_user(db, token):
                expected_account = request.headers.get("X-VitraPulse-Account")
                if expected_account is None or expected_account == str(actor["id"]):
                    return actor
        raise HTTPException(401, "Sign in required")

    app.include_router(account_routes(db_session, auth))

    def doctor(actor=Depends(auth)):
        if actor["role"] != "doctor":
            raise HTTPException(403, "Doctor access required")
        return actor

    def case(db, actor, rid, *, lock=False):
        args = (actor["role"], actor["id"]) * 2
        sql = CASE + " AND r.id=%s"
        if lock:
            sql += " FOR UPDATE OF r"
        row = db.execute(sql, (*args, rid)).fetchone()
        if not row:
            raise HTTPException(404, "Recording unavailable")
        return row

    @app.get("/api/me")
    def me(actor=Depends(auth)):
        return {**actor, "enabled_formats": ["wfdb"]}

    @app.get("/api/doctors")
    def doctors(actor=Depends(auth), db=Depends(db_session, scope="function")):
        if actor["role"] != "patient":
            raise HTTPException(403, "Patient access required")
        assignment = db.execute(
            """SELECT a.doctor_id FROM doctor_assignment a JOIN app_user u ON u.id=a.doctor_id
               WHERE a.patient_id=%s AND u.deleted_at IS NULL""",
            (actor["id"],),
        ).fetchone()
        return {
            "doctors": db.execute(
                DOCTOR_DIRECTORY + " AND u.deleted_at IS NULL ORDER BY label, u.id"
            ).fetchall(),
            "assigned_doctor_id": assignment["doctor_id"] if assignment else None,
        }

    @app.get("/api/recordings")
    def listing(actor=Depends(auth), db=Depends(db_session, scope="function")):
        audit(db, actor, None, "list")
        return [
            {**summary(r), "created_at": r["created_at"]}
            for r in db.execute(
                CASE + " ORDER BY r.created_at DESC", (actor["role"], actor["id"]) * 2
            )
        ]

    @app.post("/api/recordings", status_code=201)
    def upload(
        files: list[UploadFile] = File(),
        format: str = Form("wfdb"),
        doctor_id: UUID = Form(),
        idempotency_key: UUID | None = Header(None),
        actor=Depends(auth),
        db=Depends(db_session, scope="function"),
    ):
        if actor["role"] != "patient":
            raise HTTPException(403, "Patient access required")
        if not db.execute(
            "SELECT id FROM app_user WHERE id=%s AND deleted_at IS NULL FOR SHARE",
            (actor["id"],),
        ).fetchone():
            raise HTTPException(401, "Sign in required")
        if not db.execute(
            """SELECT id FROM app_user WHERE id=%s AND role='doctor'
               AND deleted_at IS NULL FOR SHARE""",
            (doctor_id,),
        ).fetchone():
            raise HTTPException(422, "Choose an available doctor")
        if format != "wfdb" or len(files) != 2:
            raise HTTPException(422, "Select a paired WFDB header and data file")
        parts = {}
        for part in files:
            name = part.filename or ""
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]{1,100}\.(hea|dat)", name)
                or name in parts
            ):
                raise HTTPException(422, "Select a matching WFDB pair")
            payload = part.file.read(8 * 1024 * 1024 + 1)
            if len(payload) > 8 * 1024 * 1024 or not payload:
                raise HTTPException(422, "Empty or oversized waveform file")
            parts[name] = payload
        names = sorted(parts)
        if {Path(n).suffix for n in names} != {".hea", ".dat"} or len(
            {Path(n).stem for n in names}
        ) != 1:
            raise HTTPException(422, "Select matching .hea and .dat files")
        key = idempotency_key or uuid4()
        rid = uuid5(actor["id"], str(key))
        specs = [
            {
                "name": n,
                "key": f"originals/{rid}/{i}",
                "sha256": hashlib.sha256(parts[n]).hexdigest(),
            }
            for i, n in enumerate(names)
        ]
        request_id = uuid4()
        try:
            version = model_id(store.settings.bundle)
        except OSError:
            version = "unavailable"
        db.execute(
            "INSERT INTO model_version(id) VALUES (%s) ON CONFLICT DO NOTHING",
            (version,),
        )
        db.execute(
            """INSERT INTO recording(id,patient_id,upload_key,format,files,request_id,model_id,doctor_id,state)
                     VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'uploading') ON CONFLICT DO NOTHING""",
            (
                rid,
                actor["id"],
                key,
                format,
                Jsonb(specs),
                request_id,
                version,
                doctor_id,
            ),
        )
        row = db.execute(
            "SELECT * FROM recording WHERE id=%s FOR UPDATE", (rid,)
        ).fetchone()
        if row["deleted"]:
            raise HTTPException(409, "This upload was deleted")
        if row["files"] != specs:
            raise HTTPException(409, "Upload key already used with different files")
        if row["doctor_id"] != doctor_id:
            raise HTTPException(409, "Upload key already used with a different doctor")
        if row["state"] == "uploading":
            # Commit the reservation before the first object write. A retry can resume it.
            db.commit()
            row = db.execute(
                "SELECT * FROM recording WHERE id=%s FOR UPDATE", (rid,)
            ).fetchone()
            if row["state"] == "uploading":
                for spec in specs:
                    store.put(spec["key"], parts[spec["name"]], spec["sha256"])
                db.execute("UPDATE recording SET state='queued' WHERE id=%s", (rid,))
                db.execute(
                    "INSERT INTO inference_job(recording_id,model_id) VALUES (%s,%s)",
                    (rid, row["model_id"]),
                )
                logging.getLogger("vitrapulse.upload").info(
                    "Recording queued", extra={"correlation_id": str(row["request_id"])}
                )
        audit(db, actor, rid, "upload")
        return summary(case(db, actor, rid))

    @app.delete("/api/recordings/{rid}", status_code=204)
    def delete_recording(
        rid: UUID, actor=Depends(auth), db=Depends(db_session, scope="function")
    ):
        if actor["role"] != "patient":
            raise HTTPException(403, "Patient access required")
        row = db.execute(
            """SELECT deleted FROM recording WHERE id=%s AND patient_id=%s
               AND state!='uploading' FOR UPDATE""",
            (rid, actor["id"]),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Recording unavailable")
        if row["deleted"]:
            return
        if db.execute(
            "SELECT 1 FROM signed_report WHERE recording_id=%s", (rid,)
        ).fetchone():
            raise HTTPException(409, "A signed report exists for this recording")
        db.execute(
            """DELETE FROM explanation USING prediction p
               WHERE explanation.prediction_id=p.id AND p.recording_id=%s""",
            (rid,),
        )
        db.execute("DELETE FROM prediction WHERE recording_id=%s", (rid,))
        db.execute("DELETE FROM review WHERE recording_id=%s", (rid,))
        db.execute("DELETE FROM inference_job WHERE recording_id=%s", (rid,))
        db.execute(
            "UPDATE recording SET deleted=true,quality='[]',reason=NULL WHERE id=%s",
            (rid,),
        )
        audit(db, actor, rid, "delete")

    @app.get("/api/recordings/{rid}")
    def detail(
        rid: UUID, actor=Depends(auth), db=Depends(db_session, scope="function")
    ):
        row = case(db, actor, rid)
        audit(db, actor, rid, "view")
        result = summary(row)
        if actor["role"] == "doctor":
            result.update(
                findings=row["findings"] or "",
                quality=row["quality"],
                worker_state=row["state"],
                reason=row["reason"],
                version=row["version"] or 0,
            )
        elif row["doctor_id"]:
            result["reviewer"] = db.execute(
                DOCTOR_DIRECTORY + " AND u.id=%s", (row["doctor_id"],)
            ).fetchone()
        return result

    @app.get("/api/recordings/{rid}/original")
    def waveform(
        rid: UUID, actor=Depends(doctor), db=Depends(db_session, scope="function")
    ):
        row = case(db, actor, rid)
        try:
            leads = original(store, row)
        except ValueError:
            raise HTTPException(422, "Unreadable original waveform") from None
        audit(db, actor, rid, "waveform")
        return {
            "leads": [
                {
                    "name": lead.name,
                    "rate_hz": lead.rate_hz,
                    "unit": lead.unit,
                    "skew_samples": lead.skew_samples,
                    "samples": np.where(
                        np.isfinite(lead.samples), lead.samples, None
                    ).tolist(),
                }
                for lead in leads
            ]
        }

    def prediction(db, row):
        pred = db.execute(
            "SELECT * FROM prediction WHERE recording_id=%s AND model_id=%s",
            (row["id"], row["model_id"]),
        ).fetchone()
        if not pred:
            raise HTTPException(409, "Scores unavailable")
        return pred

    @app.get("/api/recordings/{rid}/scores")
    def scores(
        rid: UUID, actor=Depends(doctor), db=Depends(db_session, scope="function")
    ):
        pred = prediction(db, case(db, actor, rid))
        audit(db, actor, rid, "scores")
        return {
            "prediction_id": pred["id"],
            "labels": LABEL_ORDER,
            "scores": pred["scores"],
            "thresholds": pred["thresholds"],
        }

    @app.get("/api/recordings/{rid}/report")
    def report(
        rid: UUID, actor=Depends(auth), db=Depends(db_session, scope="function")
    ):
        case(db, actor, rid)
        row = db.execute(
            """SELECT recording_id,version,author,findings,signed_at,signer_name
               FROM signed_report WHERE recording_id=%s ORDER BY version DESC LIMIT 1""",
            (rid,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Report unavailable")
        audit(db, actor, rid, "report")
        if actor["role"] == "patient":
            del row["author"]
        return row

    def write_review(db, actor, rid, findings, repeat):
        db.execute(
            """INSERT INTO review VALUES (%s,%s,%s,%s) ON CONFLICT(recording_id) DO UPDATE
                    SET findings=excluded.findings,doctor_id=excluded.doctor_id,repeat_requested=excluded.repeat_requested""",
            (rid, actor["id"], findings, repeat),
        )

    @app.put("/api/recordings/{rid}/draft")
    def draft(
        rid: UUID,
        payload: Findings,
        actor=Depends(doctor),
        db=Depends(db_session, scope="function"),
    ):
        case(db, actor, rid, lock=True)
        write_review(db, actor, rid, payload.findings, False)
        audit(db, actor, rid, "draft")
        return {"saved": True}

    @app.post("/api/recordings/{rid}/repeat")
    def repeat(
        rid: UUID, actor=Depends(doctor), db=Depends(db_session, scope="function")
    ):
        row = case(db, actor, rid, lock=True)
        if row["version"]:
            raise HTTPException(409, "Report already released")
        write_review(db, actor, rid, row["findings"] or "", True)
        audit(db, actor, rid, "repeat")
        return {"status": "Repeat ECG requested"}

    @app.post("/api/recordings/{rid}/release")
    def release(
        rid: UUID,
        payload: Release,
        actor=Depends(doctor),
        db=Depends(db_session, scope="function"),
    ):
        case(db, actor, rid, lock=True)
        last = db.execute(
            "SELECT * FROM signed_report WHERE recording_id=%s ORDER BY version DESC LIMIT 1",
            (rid,),
        ).fetchone()
        current = last["version"] if last else 0
        if current != payload.expected_version:
            if (
                current == payload.expected_version + 1
                and last["findings"] == payload.findings
                and last["author"] == actor["id"]
            ):
                return last
            raise HTTPException(409, "Report changed; refresh the signed version")
        write_review(db, actor, rid, payload.findings, False)
        audit(db, actor, rid, "release" if not last else "amend")
        return db.execute(
            """INSERT INTO signed_report(recording_id,version,author,findings,signer_name)
               SELECT %s,%s,id,%s,display_name FROM app_user WHERE id=%s
               RETURNING *""",
            (rid, current + 1, payload.findings, actor["id"]),
        ).fetchone()

    @app.post("/api/recordings/{rid}/explanations")
    def explanation(
        rid: UUID,
        payload: Target,
        actor=Depends(doctor),
        db=Depends(db_session, scope="function"),
    ):
        from vitrapulse.explanations import explain

        row = case(db, actor, rid, lock=True)
        pred = prediction(db, row)
        if payload.target not in LABEL_ORDER:
            raise HTTPException(422, "Unknown score target")
        try:
            if pred["model_id"] != model_id(store.settings.bundle):
                raise ValueError("Matching model unavailable")
            model, _ = load_bundle(store.settings.bundle)
            result = explain(
                model,
                prepare_upload(original(store, row)),
                LABEL_ORDER.index(payload.target),
            )
        except (
            ValueError,
            RuntimeError,
            OSError,
            pickle.UnpicklingError,
            EOFError,
            KeyError,
        ):
            raise HTTPException(409, "Explanation unavailable") from None
        db.execute(
            "INSERT INTO explanation VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            (
                pred["id"],
                payload.target,
                pred["model_id"],
                result["method_version"],
                result["reference"],
                Jsonb(result),
            ),
        )
        audit(db, actor, rid, "explain")
        return result

    return app
