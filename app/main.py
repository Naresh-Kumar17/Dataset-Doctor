"""
Dataset Doctor: Main FastAPI Application.
Wires routes, static asset serving, session management, and comprehensive security hardening:
- Authentication & Route Guarding
- Security Headers & CORS
- IP-based Sliding-Window Rate Limiting
- Debug Mode Suppression & Safe Error Shielding
- Input Sanitization & Path Traversal Protection
"""
import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import (
    DEBUG,
    ALLOWED_ORIGINS,
    RATE_LIMIT_GLOBAL,
)
from app.auth import is_authenticated
from app.security import rate_limiter, get_client_ip
from app.routes.auth import router as auth_router
from app.routes.upload import router as upload_router
from app.routes.bench import router as bench_router
from app.routes.issues import router as issues_router
from app.routes.decide import router as decide_router
from app.routes.research import UPLOAD_LIMIT, require_local_research, router as research_router

# Setup safe server-side logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dataset_doctor")

# Instantiate FastAPI with debug mode disabled to hide stack traces in production
app = FastAPI(
    title="Dataset Doctor",
    debug=False,
    docs_url="/docs" if DEBUG else None,
    redoc_url=None,
    openapi_url="/openapi.json" if DEBUG else None,
)

# -------------------------------------------------------------------------
# CORS Configuration
# -------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Type"],
)

# -------------------------------------------------------------------------
# Security & Open Access Middleware (Authentication Disabled - Public for All)
# -------------------------------------------------------------------------
class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        research = request.url.path.startswith("/research/")
        if research:
            try:
                require_local_research(request)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
            try:
                size = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "Invalid request size."}, status_code=400)
            if request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "Research uploads require a declared request size."}, status_code=411)
            if size < 0 or size > UPLOAD_LIMIT + 65536:
                return JSONResponse({"detail": "Research upload exceeds the request limit."}, status_code=413)
        client_ip = get_client_ip(request)

        # 1. Global IP Rate Limiting Check
        is_allowed, retry_after = rate_limiter.is_allowed(f"global:{client_ip}", RATE_LIMIT_GLOBAL, 60)
        if not is_allowed:
            return JSONResponse(
                status_code=429,
                content={"error": "Rate limit exceeded. Too many requests. Please wait.", "retry_after": retry_after},
                headers={"Retry-After": str(retry_after)},
            )

        # 2. Open Public Access: Mark all requests as authenticated and accessible
        request.state.is_authenticated = True

        # 3. Process Request
        response = await call_next(request)
        if research:
            response.headers["Cache-Control"] = "no-store"

        # 4. Attach Modern HTTP Security Headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none';"
        )

        return response


SecurityAndAuthMiddleware = SecurityMiddleware
app.add_middleware(SecurityMiddleware)

# -------------------------------------------------------------------------
# Global Exception Handler (Hides stack traces and internals)
# -------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled Exception at %s: %s", request.url.path, exc, exc_info=True)
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        html_content = (
            "<!DOCTYPE html><html><head><title>System Error — Dataset Doctor</title>"
            "<link rel='stylesheet' href='/static/style.css'></head>"
            "<body style='padding: 40px;'><div class='card' style='max-width: 600px; margin: 40px auto;'>"
            "<div class='chip high' style='margin-bottom: 12px;'>SERVER ERROR</div>"
            "<h2>An unexpected error occurred</h2>"
            "<p>The request could not be completed safely. Our diagnostics have logged the issue.</p>"
            "<a href='/' class='btn' style='margin-top: 16px;'>Return Home</a>"
            "</div></body></html>"
        )
        return HTMLResponse(content=html_content, status_code=500)
    return JSONResponse(
        status_code=500,
        content={"error": "An internal error occurred. Please try again later."},
    )

# -------------------------------------------------------------------------
# Static File Serving
# -------------------------------------------------------------------------
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# -------------------------------------------------------------------------
# Register Routers
# -------------------------------------------------------------------------
app.include_router(auth_router)
app.include_router(upload_router)
app.include_router(bench_router)
app.include_router(issues_router)
app.include_router(decide_router)
app.include_router(research_router)

# -------------------------------------------------------------------------
# Health Check Endpoint (Public for Liveness & Monitoring)
# -------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {"status": "Dataset Doctor is running"}
