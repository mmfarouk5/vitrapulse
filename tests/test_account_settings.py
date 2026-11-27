from uuid import uuid4

import pytest
from pydantic import ValidationError

from vitrapulse.service.accounts import ProfileUpdate

WEB = {"X-VitraPulse-Request": "1"}
PASSWORD = "synthetic account passphrase"


def test_profile_field_validation():
    profile = ProfileUpdate(name="  Jane Doe  ", email=" Jane@Example.Test ")
    assert profile.name == "Jane Doe"
    assert profile.email == "jane@example.test"
    for fields in (
        {"name": "   "},
        {"name": "A\nB"},
        {"name": "a" * 101},
        {"name": "Jane", "email": "no-address"},
    ):
        with pytest.raises(ValidationError):
            ProfileUpdate(**fields)


@pytest.mark.parametrize("role", ["patient", "doctor"])
def test_update_and_delete_email_account(workflow, role):
    from vitrapulse.service.accounts import SESSION_COOKIE, set_credentials

    client = workflow["client"]
    bearer = {"Authorization": "Bearer " + workflow["tokens"][role]}
    user_id = client.get("/api/me", headers=bearer).json()["id"]
    other_id = client.get(
        "/api/me", headers={"Authorization": "Bearer " + workflow["tokens"][role + "2"]}
    ).json()["id"]
    email = f"{role}@example.test"
    changed = f"updated-{role}@example.test"
    with workflow["store"].connect() as db:
        set_credentials(db, user_id, email, PASSWORD)
        set_credentials(db, other_id, "existing@example.test", PASSWORD)
    assert client.post(
        "/api/auth/login", headers=WEB, json={"email": email, "password": PASSWORD}
    ).is_success
    old_session = client.cookies.get(SESSION_COOKIE)
    form = {"name": "  Updated Name  ", "email": changed.upper(), "password": PASSWORD}
    assert client.patch("/api/auth/profile", json=form).status_code == 403
    assert (
        client.patch(
            "/api/auth/profile",
            headers={**WEB, "X-VitraPulse-Account": str(uuid4())},
            json=form,
        ).status_code
        == 401
    )
    assert (
        client.patch(
            "/api/auth/profile", headers=WEB, json={**form, "password": "wrong"}
        ).status_code
        == 403
    )
    assert (
        client.patch(
            "/api/auth/profile",
            headers=WEB,
            json={**form, "email": "existing@example.test"},
        ).status_code
        == 409
    )
    assert client.get("/api/me").json()["email"] == email
    result = client.patch("/api/auth/profile", headers=WEB, json=form)
    assert result.status_code == 200, result.text
    assert result.json() == {
        "id": user_id,
        "role": role,
        "email": changed,
        "name": "Updated Name",
    }
    assert client.get("/api/me").json()["name"] == "Updated Name"
    if role == "doctor":
        doctors = client.get(
            "/api/doctors",
            headers={"Authorization": "Bearer " + workflow["tokens"]["patient"]},
        ).json()["doctors"]
        assert {d["label"] for d in doctors} >= {"Updated Name · " + changed}
    client.cookies.clear()
    assert (
        client.post(
            "/api/auth/login", headers=WEB, json={"email": email, "password": PASSWORD}
        ).status_code
        == 401
    )
    assert client.post(
        "/api/auth/login", headers=WEB, json={"email": changed, "password": PASSWORD}
    ).is_success
    new_session = client.cookies.get(SESSION_COOKIE)
    assert (
        client.request(
            "DELETE", "/api/auth/account", headers=WEB, json={"password": "wrong"}
        ).status_code
        == 403
    )
    assert (
        client.request(
            "DELETE", "/api/auth/account", headers=WEB, json={"password": PASSWORD}
        ).status_code
        == 204
    )
    assert client.get("/api/me", headers=bearer).status_code == 401
    for session in (old_session, new_session):
        client.cookies.clear()
        client.cookies.set(SESSION_COOKIE, session)
        assert client.get("/api/me").status_code == 401
    client.cookies.clear()
    assert (
        client.post(
            "/api/auth/login",
            headers=WEB,
            json={"email": changed, "password": PASSWORD},
        ).status_code
        == 401
    )
    with workflow["store"].connect() as db:
        row = db.execute(
            "SELECT display_name,token_hash,deleted_at FROM app_user WHERE id=%s",
            (user_id,),
        ).fetchone()
        assert (
            row["display_name"] is None
            and row["token_hash"] is None
            and row["deleted_at"]
        )
        assert not db.execute(
            "SELECT 1 FROM account_credentials WHERE user_id=%s", (user_id,)
        ).fetchone()
        assert not db.execute(
            "SELECT 1 FROM account_session WHERE user_id=%s", (user_id,)
        ).fetchone()


def test_token_account_can_add_email_login(workflow):
    client = workflow["client"]
    headers = {**WEB, "Authorization": "Bearer " + workflow["tokens"]["patient"]}
    profile = {"name": "A patient", "email": "new@example.test"}
    assert (
        client.patch("/api/auth/profile", headers=headers, json=profile).status_code
        == 422
    )
    assert client.patch(
        "/api/auth/profile", headers=headers, json={"name": "A patient"}
    ).is_success
    saved = client.patch(
        "/api/auth/profile", headers=headers, json={**profile, "password": PASSWORD}
    )
    assert saved.status_code == 200, saved.text
    assert (
        client.post(
            "/api/auth/login",
            headers=WEB,
            json={"email": profile["email"], "password": PASSWORD},
        ).json()["id"]
        == saved.json()["id"]
    )
