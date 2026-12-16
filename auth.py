import os
import base64
import hashlib
import hmac
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi.responses import JSONResponse


load_dotenv(Path(__file__).resolve().parent / ".env")

JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
if len(JWT_SECRET.encode("utf-8")) < 32:
    raise RuntimeError("JWT_SECRET 必须配置为至少 32 字节的随机密钥")
WHITELIST = {"/", "/api/health", "/docs", "/openapi.json"}


def _decode_segment(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def decode_hs256(token: str) -> dict:
    """使用标准库校验 backend_auth 生成的 HS256 JWT。"""
    try:
        header_segment, payload_segment, signature_segment = token.split(".")
        header = json.loads(_decode_segment(header_segment))
        payload = json.loads(_decode_segment(payload_segment))
        signature = _decode_segment(signature_segment)
    except (ValueError, TypeError, json.JSONDecodeError):
        raise ValueError("invalid token") from None

    if header.get("alg") != "HS256":
        raise ValueError("unsupported algorithm")

    signing_input = f"{header_segment}.{payload_segment}".encode("ascii")
    expected = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("invalid signature")

    if payload.get("exp") is not None and float(payload["exp"]) <= time.time():
        raise ValueError("expired token")
    return payload


def install_auth(app, rules) -> None:
    """按路径前缀校验 backend_auth 签发的 HS256 token 与角色。"""

    @app.middleware("http")
    async def check_token(request, call_next):
        path = request.url.path
        if request.method == "OPTIONS" or path in WHITELIST:
            return await call_next(request)

        required = next((role for prefix, role in rules if path.startswith(prefix)), None)
        if required is None:
            return await call_next(request)

        header = request.headers.get("authorization", "")
        token = header[7:] if header.startswith("Bearer ") else ""
        if not token and path.startswith("/outputs/"):
            token = request.query_params.get("token", "")
        try:
            payload = decode_hs256(token)
        except (ValueError, TypeError):
            return JSONResponse(
                {"code": 401, "detail": "token 无效或已过期"},
                status_code=401,
            )

        if payload.get("role", 0) < required:
            return JSONResponse({"code": 403, "detail": "权限不足"}, status_code=403)
        request.state.model_user = payload.get("sub")
        return await call_next(request)
