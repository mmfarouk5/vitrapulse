"""Reproduce clinician-only ECG overlays from an exact waveform and checkpoint."""

from dataclasses import dataclass
from typing import Literal, cast
from uuid import UUID

import torch
from psycopg.types.json import Jsonb
from torch import Tensor
from torch.nn import functional

from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.data.signals import Signal
from vitrapulse.labels.mapping import LABEL_ORDER
from vitrapulse.service.auth import Actor
from vitrapulse.service.intake import Missing, accessible_record, audit
from vitrapulse.service.jobs import Packages, read_trace
from vitrapulse.service.storage import Database, Row, Waveforms
from vitrapulse.serving import Package
from vitrapulse.training import load_checkpoint

type Method = Literal["grad-cam", "integrated-gradients"]


def attribution(
    package: Package, trace: Signal, target: str, method: Method, *, steps: int = 32
) -> list[list[float]]:
    if (
        method not in ("grad-cam", "integrated-gradients")
        or target not in LABEL_ORDER
        or steps < 2
    ):
        raise ValueError("Unsupported attribution method, target, or settings")
    checkpoint = package.directory / "checkpoint.pt"
    if sha256_file(checkpoint) != package.checkpoint_sha256:
        raise ValueError("Explanation checkpoint checksum mismatch")
    model = load_checkpoint(checkpoint)
    x = torch.from_numpy(package.transform(trace)).unsqueeze(0)
    target_index = LABEL_ORDER.index(target)
    if method == "grad-cam":
        features: Tensor = model.features(x)
        logits: Tensor = model.classifier(features.mean(dim=-1))
        (gradients,) = torch.autograd.grad(logits[0, target_index], features)
        coarse = torch.relu(
            (gradients.mean(dim=-1, keepdim=True) * features).sum(dim=1, keepdim=True)
        )
        values = functional.interpolate(
            coarse, size=x.shape[-1], mode="linear", align_corners=False
        )
    else:
        total = torch.zeros_like(x)
        for i in range(steps + 1):
            interpolated = (x * (i / steps)).requires_grad_(True)
            (gradient,) = torch.autograd.grad(
                model(interpolated)[0, target_index], interpolated
            )
            total += gradient * (0.5 if i in {0, steps} else 1.0)
        values = x * total / steps
    array = values.detach().squeeze(0)
    if not torch.isfinite(array).all():
        raise ValueError("Explanation contains non-finite values")
    return cast(list[list[float]], array.tolist())


@dataclass(frozen=True)
class Explanations:
    db: Database
    storage: Waveforms
    packages: Packages

    def get(self, actor: Actor, recording_id: UUID, target: str, method: Method) -> Row:
        record = accessible_record(self.db, actor, recording_id, clinical=True)
        with self.db.transaction() as conn:
            result = conn.execute(
                "SELECT package_sha256 FROM vp_results WHERE job_id = %s",
                (record["job_id"],),
            ).fetchone()
        if result is None:
            raise Missing
        package = self.packages.get(result["package_sha256"]).package
        options = {
            "steps": 32 if method == "integrated-gradients" else None,
            "baseline": "zero_normalized" if method == "integrated-gradients" else None,
            "torch_version": torch.__version__,
            "algorithm_version": 1,
        }
        overlay = attribution(package, read_trace(self.storage, record), target, method)
        metadata = {
            "target": target,
            "method": method,
            "package_sha256": package.digest,
            "checkpoint_sha256": package.checkpoint_sha256,
            "waveform_sha256": record["waveform_sha256"],
            "object_version": record["object_version"],
            "settings": options,
        }
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO vp_explanations (job_id, target, method, metadata)
                VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING
                """,
                (record["job_id"], target, method, Jsonb(metadata)),
            )
            audit(conn, actor.subject, "create_explanation", recording_id, True)
        return {**metadata, "overlay": overlay}
