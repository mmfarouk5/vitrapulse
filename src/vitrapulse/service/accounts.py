"""Email credentials, doctor invitations and revocable browser sessions."""

import hashlib
import re
import secrets
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from psycopg.errors import UniqueViolation
from pydantic import BaseModel, Field, SecretStr, field_validator

from vitrapulse.service.storage import create_user, token_digest

SESSION_COOKIE = "vitrapulse_session"
SESSION_SECONDS = 8 * 60 * 60
PASSWORD_HASH_SLOTS = BoundedSemaphore(4)
EMAIL = re.compile(
    r"[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+"
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
)


def normalize_email(value: str) -> str:
    value = value.strip()
    local = value.partition("@")[0]
    if (
        len(value) > 254
        or len(local) > 64
        or local.startswith(".")
        or local.endswith(".")
        or ".." in local
        or not EMAIL.fullmatch(value)
    ):
        raise ValueError("Enter a valid email address.")
    return value.lower()


def normalize_name(value: str) -> str:
    name = value.strip()
    if not name or not name.isprintable():
        raise ValueError("Enter a name.")
    return name


class Login(BaseModel):
    email: str = Field(max_length=320)
    password: SecretStr = Field(min_length=1, max_length=128)

    _normalize_email = field_validator("email")(normalize_email)


class Registration(Login):
    name: str = Field(min_length=1, max_length=100)
    password: SecretStr = Field(min_length=12, max_length=128)
    role: Literal["patient", "doctor"]
    invitation: SecretStr | None = Field(default=None, max_length=128)

    _normalize_name = field_validator("name")(normalize_name)


class AccountConfirmation(BaseModel):
    password: SecretStr | None = Field(default=None, max_length=128)


class ProfileUpdate(AccountConfirmation):
    name: str = Field(max_length=100)
    email: str | None = Field(default=None, max_length=320)

    _normalize_name = field_validator("name")(normalize_name)

    @field_validator("email")
    @classmethod
    def clean_email(cls, value):
        return normalize_email(value) if value is not None else None


def password_hash(password: str, salt: bytes) -> bytes:
    # Bound scrypt's memory usage independently of the server's thread pool.
    if not PASSWORD_HASH_SLOTS.acquire(blocking=False):
        raise HTTPException(503, "Sign-in service is busy. Try again shortly.")
    try:
        return hashlib.scrypt(
            password.encode(),
            salt=salt,
            n=2**16,
            r=8,
            p=2,
            maxmem=80 * 1024**2,
            dklen=32,
        )
    finally:
        PASSWORD_HASH_SLOTS.release()


def set_credentials(db, user_id, email: str, password: str, *, replace=False) -> bool:
    salt = secrets.token_bytes(16)
    conflict = (
        "ON CONFLICT(user_id) DO UPDATE SET email=excluded.email, "
        "password_salt=excluded.password_salt, password_hash=excluded.password_hash"
        if replace
        else "ON CONFLICT(email) DO NOTHING"
    )
    return bool(
        db.execute(
            "INSERT INTO account_credentials(user_id,email,password_salt,password_hash) "
            "VALUES (%s,%s,%s,%s) " + conflict + " RETURNING user_id",
            (user_id, email, salt, password_hash(password, salt)),
        ).fetchone()
    )


def invite_doctor(db, email: str) -> str:
    token = secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO doctor_invitation(token_hash,email) VALUES (%s,%s)",
        (token_digest(token), email),
    )
    return token


def browser_request(request: Request):
    # A cross-origin browser request cannot supply this header without CORS approval.
    if request.headers.get("X-VitraPulse-Request") != "1":
        raise HTTPException(
            403, "This request must come from the VitraPulse workspace."
        )


def session_user(db, token: str):
    return db.execute(
        """SELECT u.id,u.role,u.display_name AS name,c.email FROM account_session s
           JOIN app_user u ON u.id=s.user_id
           JOIN account_credentials c ON c.user_id=u.id
           WHERE s.token_hash=%s AND s.expires_at>now() AND u.deleted_at IS NULL""",
        (token_digest(token),),
    ).fetchone()


def end_session(db, request: Request):
    if token := request.cookies.get(SESSION_COOKIE):
        db.execute(
            "DELETE FROM account_session WHERE token_hash=%s", (token_digest(token),)
        )


def start_session(db, request: Request, response: Response, user_id):
    end_session(db, request)
    token = secrets.token_urlsafe(32)
    db.execute("DELETE FROM account_session WHERE expires_at<=now()")
    db.execute("DELETE FROM auth_attempt WHERE resets_at<=now()")
    db.execute(
        """INSERT INTO account_session(token_hash,user_id,expires_at)
           VALUES (%s,%s,now() + %s * interval '1 second')""",
        (token_digest(token), user_id, SESSION_SECONDS),
    )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=request.url.scheme == "https"
        or request.url.hostname not in ("localhost", "127.0.0.1", "::1"),
        samesite="strict",
        path="/api",
    )


def throttle(db, request: Request, action: str, limit: int):
    source = request.client.host if request.client else "unknown"
    allowed = db.execute(
        """INSERT INTO auth_attempt VALUES (%s,%s,1,now() + interval '5 minutes')
           ON CONFLICT(source,action) DO UPDATE SET
             attempts = CASE WHEN auth_attempt.resets_at<=now() THEN 1
                             ELSE auth_attempt.attempts+1 END,
             resets_at = CASE WHEN auth_attempt.resets_at<=now() THEN excluded.resets_at
                              ELSE auth_attempt.resets_at END
           WHERE auth_attempt.resets_at<=now() OR auth_attempt.attempts<%s
           RETURNING attempts""",
        (source, action, limit),
    ).fetchone()
    db.commit()  # Count rejected credentials even when the account transaction rolls back.
    if not allowed:
        raise HTTPException(429, "Too many attempts. Try again in a few minutes.")


def account_routes(db_session, auth):
    router = APIRouter(prefix="/api/auth", dependencies=[Depends(browser_request)])

    @router.post("/register", status_code=201)
    def register(
        form: Registration,
        request: Request,
        response: Response,
        db=Depends(db_session, scope="function"),
    ):
        throttle(db, request, "register", limit=12)
        if form.role == "doctor":
            invitation = (
                form.invitation.get_secret_value().strip() if form.invitation else ""
            )
            used = db.execute(
                """DELETE FROM doctor_invitation
                   WHERE token_hash=%s AND email=%s AND expires_at>now()
                   RETURNING token_hash""",
                (token_digest(invitation), form.email),
            ).fetchone()
            if not used:
                raise HTTPException(
                    403, "Enter a valid doctor invitation for this email."
                )
        user_id = create_user(db, form.role, name=form.name)
        if not set_credentials(
            db, user_id, form.email, form.password.get_secret_value()
        ):
            raise HTTPException(
                409, "An account already uses this email. Sign in instead."
            )
        start_session(db, request, response, user_id)
        return {
            "id": user_id,
            "role": form.role,
            "email": form.email,
            "name": form.name,
        }

    @router.post("/login")
    def login(
        form: Login,
        request: Request,
        response: Response,
        db=Depends(db_session, scope="function"),
    ):
        throttle(db, request, "login", limit=30)
        user = db.execute(
            """SELECT u.id,u.role,u.display_name AS name
               FROM account_credentials c JOIN app_user u ON u.id=c.user_id
               WHERE c.email=%s AND u.deleted_at IS NULL FOR SHARE OF u""",
            (form.email,),
        ).fetchone()
        credentials = (
            db.execute(
                "SELECT password_salt,password_hash FROM account_credentials WHERE user_id=%s AND email=%s",
                (user["id"], form.email),
            ).fetchone()
            if user
            else None
        )
        salt = credentials["password_salt"] if credentials else bytes(16)
        expected = credentials["password_hash"] if credentials else bytes(32)
        matches = secrets.compare_digest(
            password_hash(form.password.get_secret_value(), salt), expected
        )
        if not credentials or not matches:
            raise HTTPException(401, "Email or password is incorrect.")
        start_session(db, request, response, user["id"])
        return {
            "id": user["id"],
            "role": user["role"],
            "email": form.email,
            "name": user["name"],
        }

    def confirmed_account(db, actor, form, request):
        throttle(db, request, "account_settings", limit=30)
        if not db.execute(
            "SELECT id FROM app_user WHERE id=%s AND deleted_at IS NULL FOR UPDATE",
            (actor["id"],),
        ).fetchone():
            raise HTTPException(401, "Sign in required")
        account = db.execute(
            "SELECT email,password_salt,password_hash FROM account_credentials WHERE user_id=%s",
            (actor["id"],),
        ).fetchone() or {"email": None}
        password = form.password.get_secret_value() if form.password else ""
        if account["email"] and (
            not password
            or not secrets.compare_digest(
                password_hash(password, account["password_salt"]),
                account["password_hash"],
            )
        ):
            raise HTTPException(403, "Your current password is incorrect.")
        return account, password

    @router.patch("/profile")
    def update_profile(
        form: ProfileUpdate,
        request: Request,
        actor=Depends(auth),
        db=Depends(db_session, scope="function"),
    ):
        account, password = confirmed_account(db, actor, form, request)
        if account["email"] and not form.email:
            raise HTTPException(422, "Enter an email address.")
        try:
            if account["email"]:
                if form.email != account["email"]:
                    db.execute(
                        "UPDATE account_credentials SET email=%s WHERE user_id=%s",
                        (form.email, actor["id"]),
                    )
            elif form.email:
                if len(password) < 12:
                    raise HTTPException(
                        422, "Use a password with at least 12 characters."
                    )
                if not set_credentials(db, actor["id"], form.email, password):
                    raise HTTPException(409, "An account already uses this email.")
        except UniqueViolation:
            raise HTTPException(409, "An account already uses this email.") from None
        db.execute(
            "UPDATE app_user SET display_name=%s WHERE id=%s",
            (form.name, actor["id"]),
        )
        db.execute(
            "INSERT INTO audit_event(actor_id,action) VALUES (%s,'profile_update')",
            (actor["id"],),
        )
        return {
            "id": actor["id"],
            "role": actor["role"],
            "name": form.name,
            "email": form.email,
        }

    @router.delete("/account", status_code=204)
    def delete_account(
        form: AccountConfirmation,
        request: Request,
        actor=Depends(auth),
        db=Depends(db_session, scope="function"),
    ):
        confirmed_account(db, actor, form, request)
        if (
            actor["role"] == "doctor"
            and db.execute(
                """SELECT 1 FROM recording r LEFT JOIN doctor_assignment a ON a.patient_id=r.patient_id
               WHERE NOT r.deleted AND COALESCE(r.doctor_id,a.doctor_id)=%s
               AND NOT EXISTS (SELECT 1 FROM signed_report s WHERE s.recording_id=r.id) LIMIT 1""",
                (actor["id"],),
            ).fetchone()
        ):
            raise HTTPException(
                409, "Finish your open ECG reviews before deleting your account."
            )
        # Retain the internal clinical reference for immutable reports and audit events.
        db.execute(
            "UPDATE app_user SET deleted_at=now(),display_name=NULL,token_hash=NULL WHERE id=%s",
            (actor["id"],),
        )
        db.execute("DELETE FROM account_credentials WHERE user_id=%s", (actor["id"],))
        db.execute("DELETE FROM account_session WHERE user_id=%s", (actor["id"],))
        db.execute(
            "INSERT INTO audit_event(actor_id,action) VALUES (%s,'account_delete')",
            (actor["id"],),
        )
        response = Response(status_code=204)
        response.delete_cookie(SESSION_COOKIE, path="/api")
        return response

    @router.post("/logout", status_code=204)
    def logout(request: Request, db=Depends(db_session, scope="function")):
        end_session(db, request)
        response = Response(status_code=204)
        response.delete_cookie(SESSION_COOKIE, path="/api")
        return response

    return router
