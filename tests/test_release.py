import pytest

from vitrapulse.service.release import env_for, release_pair


def test_release_pairs_image_and_package_and_rejects_unpinned_inputs() -> None:
    active = {"image": f"vitrapulse@sha256:{'a' * 64}", "package_sha256": "b" * 64}
    stable = {"image": f"vitrapulse@sha256:{'c' * 64}", "package_sha256": "d" * 64}
    plan = release_pair(
        active, stable, approval="synthetic", trigger="synthetic", evidence="fixture"
    )
    assert env_for(plan["active"]).endswith(f"VP_PACKAGE_SHA256={'b' * 64}\n".encode())
    assert env_for(plan["previous"]).endswith(
        f"VP_PACKAGE_SHA256={'d' * 64}\n".encode()
    )
    with pytest.raises(ValueError, match="pinned"):
        release_pair(
            {"image": "vitrapulse:latest", "package_sha256": "b" * 64},
            stable,
            approval="synthetic",
            trigger="synthetic",
            evidence="fixture",
        )
