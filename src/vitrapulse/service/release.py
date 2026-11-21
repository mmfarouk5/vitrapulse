"""Prepare a human-approved release pair and compare copied traffic in isolation."""

import json
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np

from vitrapulse.data.artifacts import json_bytes, publish_artifact
from vitrapulse.data.ptbxl import sha256_file
from vitrapulse.service.storage import Row
from vitrapulse.serving import OnnxScorer, flags_at_thresholds, load_package

_DIGEST = re.compile(r"[a-f0-9]{64}")
_IMAGE = re.compile(r"[a-zA-Z0-9./:_-]+@sha256:[a-f0-9]{64}")


def release_pair(
    active: Row, previous: Row, *, approval: str, trigger: str, evidence: str
) -> Row:
    for release in (active, previous):
        if not _IMAGE.fullmatch(release["image"]) or not _DIGEST.fullmatch(
            release["package_sha256"]
        ):
            raise ValueError(
                "Each release requires a pinned image digest and package digest"
            )
    if active == previous or not all(
        item.strip() for item in (approval, trigger, evidence)
    ):
        raise ValueError(
            "Record distinct releases, authorized approval, rollback trigger and evidence"
        )
    return {
        "active": active,
        "previous": previous,
        "approval": approval,
        "rollback_trigger": trigger,
        "staging_evidence": evidence,
    }


def env_for(release: Row) -> bytes:
    image, package = release["image"], release["package_sha256"]
    if not _IMAGE.fullmatch(image) or not _DIGEST.fullmatch(package):
        raise ValueError("Invalid image or package digest")
    return f"VP_IMAGE_REF={image}\nVP_PACKAGE_SHA256={package}\n".encode()


def shadow(active: OnnxScorer, candidate: OnnxScorer, workload: Any) -> Row:
    if workload.ndim != 3 or not len(workload):
        raise ValueError("Expected a nonempty copied waveform batch")
    counts = np.zeros(7, dtype=np.int64)
    for trace in workload:
        first = flags_at_thresholds(active.scores([trace]), active.package.thresholds)
        second = flags_at_thresholds(
            candidate.scores([trace]), candidate.package.thresholds
        )
        counts += (first != second)[0]
    return {
        "active_package": active.package.digest,
        "candidate_package": candidate.package.digest,
        "copied_ecgs": len(workload),
        "per_class_flag_disagreements": counts.tolist(),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    for name in ("active", "previous"):
        plan.add_argument(f"--{name}", type=Path, required=True)
    for name in ("approval", "trigger", "evidence"):
        plan.add_argument(f"--{name}", required=True)
    experiment = commands.add_parser("shadow")
    for name in ("active", "candidate"):
        experiment.add_argument(f"--{name}", type=Path, required=True)
        experiment.add_argument(f"--{name}-sha256", required=True)
    experiment.add_argument("--workload", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        manifest = release_pair(
            json.loads(args.active.read_bytes()),
            json.loads(args.previous.read_bytes()),
            approval=args.approval,
            trigger=args.trigger,
            evidence=args.evidence,
        )
        files = {
            "release.json": json_bytes(manifest),
            "active.env": env_for(manifest["active"]),
            "rollback.env": env_for(manifest["previous"]),
        }
    else:
        current = OnnxScorer(load_package(args.active, args.active_sha256))
        proposed = OnnxScorer(load_package(args.candidate, args.candidate_sha256))
        result = shadow(current, proposed, np.load(args.workload, allow_pickle=False))
        result["workload_sha256"] = sha256_file(args.workload)
        files = {"shadow.json": json_bytes(result)}
    publish_artifact(args.output, files)
