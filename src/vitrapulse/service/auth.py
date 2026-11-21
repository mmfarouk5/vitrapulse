"""Validate issuer-signed sessions and apply recording-scoped grants."""

from dataclasses import dataclass
from typing import Literal, cast
from urllib.parse import urlsplit

import jwt

from vitrapulse.service.storage import Row

type Role = Literal["patient", "clinician", "worker", "operations"]


@dataclass(frozen=True)
class Actor:
    subject: str
    role: Role
    site: str
    patient_refs: frozenset[str]

    def permits(self, row: Row, *, clinical: bool = False) -> bool:
        return self.can_submit(str(row["site"]), str(row["patient_ref"])) and (
            not clinical or self.role == "clinician"
        )

    def can_submit(self, site: str, patient: str) -> bool:
        return (
            self.role in {"patient", "clinician"}
            and self.site == site
            and patient in self.patient_refs
        )


class Oidc:
    def __init__(self, *, issuer: str, audience: str, jwks_url: str) -> None:
        if not audience or any(
            urlsplit(url).scheme != "https" for url in (issuer, jwks_url)
        ):
            raise ValueError("OIDC requires an audience and HTTPS issuer and JWKS URLs")
        self.issuer, self.audience = issuer, audience
        self.client = jwt.PyJWKClient(jwks_url, lifespan=300, timeout=3)

    def __call__(self, token: str) -> Actor:
        key = self.client.get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=self.audience,
            issuer=self.issuer,
            options={"require": ["exp", "iat", "sub", "role", "site"]},
        )
        subject, role, site = claims["sub"], claims["role"], claims["site"]
        refs = claims.get("patient_refs", [])
        if (
            role not in ("patient", "clinician", "worker", "operations")
            or not isinstance(site, str)
            or not site
            or not subject
            or not isinstance(refs, list)
            or any(not isinstance(v, str) or not v for v in refs)
        ):
            raise jwt.InvalidTokenError("Invalid role or scope")
        return Actor(subject, cast(Role, role), site, frozenset(refs))
