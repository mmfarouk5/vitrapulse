from vitrapulse.service.auth import Actor


def test_recording_grants_are_site_and_patient_scoped() -> None:
    record = {"patient_ref": "first", "site": "north"}
    assert Actor("p", "patient", "north", frozenset({"first"})).permits(record)
    assert not Actor("p", "patient", "north", frozenset({"first"})).permits(
        record, clinical=True
    )
    assert not Actor("p", "patient", "north", frozenset({"second"})).permits(record)
    assert Actor("c", "clinician", "north", frozenset({"first"})).permits(
        record, clinical=True
    )
    assert not Actor("c", "clinician", "south", frozenset({"first"})).permits(record)
    assert not Actor("w", "worker", "north", frozenset({"first"})).permits(record)
    assert not Actor("o", "operations", "north", frozenset({"first"})).permits(record)


def test_private_versioned_waveforms_verify_both_bytes_and_version() -> None:
    from hashlib import sha256
    from unittest.mock import Mock, patch

    import pytest

    from vitrapulse.service.storage import S3Waveforms

    payload = bytes(48_000)
    digest = sha256(payload).hexdigest()
    client = Mock()
    with patch("vitrapulse.service.storage.boto3.client", return_value=client):
        storage = S3Waveforms("private", "kms-key")
    client.get_bucket_versioning.return_value = {"Status": "Enabled"}
    client.get_public_access_block.return_value = {
        "PublicAccessBlockConfiguration": {
            name: True
            for name in (
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            )
        }
    }
    storage.ready()
    client.put_object.return_value = {"VersionId": "1"}
    assert storage.put("k", payload, digest) == "1"
    assert client.put_object.call_args.kwargs["ServerSideEncryption"] == "aws:kms"
    body = Mock()
    body.read.return_value = payload
    client.get_object.return_value = {
        "VersionId": "1",
        "Body": body,
        "Metadata": client.put_object.call_args.kwargs["Metadata"],
    }
    assert storage.read("k", "1", digest) == payload
    body.close.assert_called_once()
    with pytest.raises(RuntimeError, match="checksum_or_version"):
        storage.read("k", "2", digest)
    with pytest.raises(RuntimeError, match="checksum_or_version"):
        storage.read("k", "1", "invalid")
