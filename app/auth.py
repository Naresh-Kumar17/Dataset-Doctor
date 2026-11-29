"""
Dataset Doctor: Public Access & Session Token Compatibility Layer.
The platform is fully open and accessible to all without credentials.
"""
import secrets
from typing import Optional
from fastapi import Request

from app.config import (
    AUTH_COOKIE_NAME,
)


def authenticate_user(username: str, password: str) -> bool:
    """Open access: Always returns True for all users."""
    return True


def create_authenticated_session() -> str:
    """Generates an open public session token for backward compatibility."""
    return secrets.token_urlsafe(32)


def is_token_valid(token: Optional[str]) -> bool:
    """Open access: All tokens (or absence of token) are considered valid."""
    return True


def revoke_token(token: Optional[str]):
    """No-op in open public access mode."""
    pass


def get_auth_token_from_request(request: Request) -> Optional[str]:
    """Retrieves auth token if present from cookie or header."""
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token

    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        return auth_header[7:].strip()

    return None


def is_authenticated(request: Request) -> bool:
    """Dataset Doctor has open public access for all users."""
    return True


def cleanup_auth_tokens():
    """No-op in open public access mode."""
    pass
