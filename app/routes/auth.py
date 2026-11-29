"""
Dataset Doctor: Public Access & Redirect Routes.
Formerly authentication routes; now provides seamless open-access redirection
for legacy login, guest, and demo endpoints without credentials or auth barriers.
"""
from pathlib import Path
from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

router = APIRouter()


def is_safe_redirect_url(url: str) -> bool:
    """Verifies that redirect URL is strictly local and cannot trigger protocol-relative open redirects."""
    if not url or not url.startswith("/"):
        return False
    if url.startswith("//") or url.startswith("/\\"):
        return False
    import re
    if re.search(r"[\r\n\t]", url):
        return False
    return True


@router.get("/login")
def get_login_page(request: Request, next: str = "/"):
    """Open access mode: Redirects directly to application without credentials."""
    clean_next = next if is_safe_redirect_url(next) else "/"
    return RedirectResponse(url=clean_next, status_code=303)


@router.post("/login")
def post_login(
    request: Request,
    username: str = Form(""),
    password: str = Form(""),
    next_url: str = Form("/"),
):
    """Open access mode: Redirects directly to application without credentials."""
    clean_next = next_url if is_safe_redirect_url(next_url) else "/"
    return RedirectResponse(url=clean_next, status_code=303)


@router.post("/login/guest")
def post_guest_login(request: Request, next_url: str = Form("/")):
    """Instant 1-click open access redirect."""
    clean_next = next_url if is_safe_redirect_url(next_url) else "/"
    return RedirectResponse(url=clean_next, status_code=303)


@router.get("/demo")
def get_demo_access(request: Request):
    """Direct 1-click link redirect to home for demo visitors."""
    return RedirectResponse(url="/", status_code=303)


@router.get("/logout")
def get_logout(request: Request):
    """Open access mode: Redirects to home page."""
    return RedirectResponse(url="/", status_code=303)
