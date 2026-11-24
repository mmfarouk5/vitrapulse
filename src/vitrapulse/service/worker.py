"""Process queued recordings under a transaction-scoped PostgreSQL job lock."""

import logging
import pickle
import time
from dataclasses import asdict
from uuid import uuid4

import torch
from psycopg.types.json import Jsonb

from vitrapulse.bundle import load_bundle
from vitrapulse.devices import prepare_upload, read_upload
from vitrapulse.service.storage import Store, model_id


def original(store, recording):
    data = {
        part["name"]: store.read(part["key"], part["sha256"])
        for part in recording["files"]
    }
    return read_upload(data, recording["format"])


def process_one(store: Store, *, paused=False, loader=load_bundle) -> bool:
    start = time.monotonic()
    with store.connect() as db:
        # Keep the manifest until every object delete succeeds, so cleanup can retry.
        deleted = db.execute("""
            SELECT id,files FROM recording WHERE deleted AND files!='[]'::jsonb
            ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED
        """).fetchone()
        if deleted:
            for part in deleted["files"]:
                store.objects.delete_object(
                    Bucket=store.settings.bucket, Key=part["key"]
                )
            db.execute("UPDATE recording SET files='[]' WHERE id=%s", (deleted["id"],))
            return True
        record = db.execute("""
            SELECT r.* FROM inference_job j JOIN recording r ON r.id=j.recording_id AND j.model_id=r.model_id
            WHERE NOT r.deleted AND NOT j.done ORDER BY r.created_at LIMIT 1 FOR UPDATE OF r,j SKIP LOCKED
        """).fetchone()
        if not record:
            return False
        quality = []
        reason = None
        try:
            prepared = prepare_upload(original(store, record))
            quality = [asdict(f) for f in prepared.flags]
        except ValueError:
            state, reason = "manual_review", "unreadable_recording"
        else:
            if prepared.model_input_mv is None:
                state, reason = "manual_review", "signal_quality"
            elif all(lead.rate_hz == 500 for lead in prepared.original):
                state, reason = "manual_review", "unvalidated_500hz_profile"
                quality.append({"reason": reason, "leads": [], "blocks_scoring": True})
            elif paused:
                state, reason = "paused", "scoring_paused"
            else:
                try:
                    if model_id(store.settings.bundle) != record["model_id"]:
                        raise ValueError("bundle changed")
                    model, meta = loader(store.settings.bundle)
                    with torch.inference_mode():
                        scores = model(
                            torch.from_numpy(prepared.model_input_mv).unsqueeze(0)
                        ).sigmoid()[0]
                    if scores.shape != (7,) or not scores.isfinite().all():
                        raise ValueError("invalid model output")
                except (
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    pickle.UnpicklingError,
                    EOFError,
                ):
                    state, reason = "failed", "model_unavailable"
                else:
                    db.execute(
                        """INSERT INTO prediction VALUES (%s,%s,%s,%s,%s)
                              ON CONFLICT(recording_id,model_id) DO NOTHING""",
                        (
                            uuid4(),
                            record["id"],
                            record["model_id"],
                            Jsonb(scores.tolist()),
                            Jsonb(meta["thresholds"]),
                        ),
                    )
                    state = "scored"
        db.execute(
            "UPDATE recording SET state=%s,reason=%s,quality=%s WHERE id=%s",
            (state, reason, Jsonb(quality), record["id"]),
        )
        db.execute(
            "UPDATE inference_job SET done=true WHERE recording_id=%s AND model_id=%s",
            (record["id"], record["model_id"]),
        )
    logging.getLogger("vitrapulse.worker").info(
        "Worker outcome %s in %.3fs",
        reason or state,
        time.monotonic() - start,
        extra={"correlation_id": str(record["request_id"])},
    )
    return True
