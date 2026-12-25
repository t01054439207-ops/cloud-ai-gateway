"""OpenAI-compatible FastAPI AI Gateway & Web Console server.

Supports:
- Proxying /v1/chat/completions (streaming SSE & non-streaming) to Ollama, vLLM, or any OpenAI-compatible remote server
- Optional Bearer token auth (GATEWAY_API_KEY)
- Sliding-window per-client rate limiting
- Model aliases & default system prompt injection
- Zero-GPU mock streaming mode (MOCK_MODE=true) for immediate testing
- Serving the zero-install Web AI Console at GET /
"""

from __future__ import annotations

import asyncio
import json
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class ChatMessage(BaseModel):
    role: str
    content: str
    name: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False


class RateLimiter:
    """In-memory sliding-window rate limiter keyed by client token or IP."""

    def __init__(self, limit_per_min: int) -> None:
        self.limit = limit_per_min
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        window_start = now - 60.0
        bucket = self.hits[key]
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= self.limit:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0


@dataclass
class GatewayMetrics:
    started_at: float = field(default_factory=time.time)
    total_requests: int = 0
    chat_requests: int = 0
    streaming_requests: int = 0
    errors: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0

    def snapshot(self, settings: Settings) -> dict[str, Any]:
        return {
            "uptime_sec": round(time.time() - self.started_at, 2),
            "mode": "mock" if settings.mock_mode else "proxy",
            "upstream_base_url": None if settings.mock_mode else settings.upstream_base_url,
            "default_model": settings.default_model,
            "auth_enabled": bool(settings.gateway_api_key),
            "rate_limit_per_min": settings.max_requests_per_min,
            "requests": {
                "total": self.total_requests,
                "chat_completions": self.chat_requests,
                "streaming": self.streaming_requests,
                "errors": self.errors,
            },
            "estimated_tokens": {
                "prompt": self.prompt_chars // 4,
                "completion": self.completion_chars // 4,
            },
        }


def _upstream_headers(settings: Settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if settings.upstream_api_key:
        headers["Authorization"] = f"Bearer {settings.upstream_api_key}"
    return headers


def _probe_upstream_models(settings: Settings) -> tuple[bool, list[dict[str, Any]], str | None]:
    if settings.mock_mode:
        return True, [], None
    url = f"{settings.upstream_base_url}/models"
    req = urllib.request.Request(url, headers=_upstream_headers(settings), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=min(5.0, settings.request_timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("data", []) if isinstance(data, dict) else []
            return True, models, None
    except Exception as exc:  # noqa: BLE001
        return False, [], str(exc)


def _build_mock_reply(messages: list[ChatMessage], resolved_model: str) -> str:
    last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    q = last_user.strip()
    lower = q.lower()

    if any(k in lower for k in ["안녕", "hello", "hi", "반가"]):
        return (
            f"안녕하세요! 현재 **`{resolved_model}`** 데모 게이트웨이에 연결되어 있습니다.\n\n"
            "실제 GPU 서버(Ollama / vLLM) 또는 원격 OpenAI 호환 API 주소를 `UPSTREAM_BASE_URL`에 "
            "설정하시면 동일한 `/v1/chat/completions` 엔드포인트로 즉시 실제 LLM 응답이 스트리밍됩니다."
        )
    if any(k in lower for k in ["배포", "docker", "서버", "vllm", "ollama", "gpu"]):
        return (
            "클라우드·GPU 서버 배포는 `docker compose` 프로필 한 줄로 선택할 수 있습니다:\n"
            "- Ollama 서버: `docker compose --profile ollama up -d`\n"
            "- vLLM GPU 서버: `docker compose --profile vllm up -d`\n"
            "- 무GPU 데모: `docker compose --profile demo up -d`\n\n"
            "배포 후 외부 클라이언트는 OpenAI SDK의 `base_url`만 이 게이트웨이의 `/v1` 주소로 지정하면 됩니다."
        )
    if any(k in lower for k in ["api", "sdk", "openai", "호출", "스트리밍"]):
        return (
            "이 게이트웨이는 OpenAI 호환 API(`GET /v1/models`, `POST /v1/chat/completions`)를 제공합니다.\n"
            "`stream: true` 요청 시 표준 SSE(`data: {...}\\n\\n` ... `data: [DONE]\\n\\n`)로 실시간 토큰을 전송하며, "
            "`GATEWAY_API_KEY` 환경변수로 Bearer 인증과 분당 호출 제한(Rate Limit)을 활성화할 수 있습니다."
        )
    return (
        f"[데모 응답 · {resolved_model}] 질문하신 \"{q}\"을(를) 정상 수신했습니다.\n\n"
        f"현재 대화 턴 수는 {len(messages)}개이며, `MOCK_MODE=true` 상태라 GPU 없이도 SSE 스트리밍과 "
        "API 계약을 테스트할 수 있습니다. 실제 LLM으로 전환하려면 `UPSTREAM_BASE_URL`을 설정하고 `MOCK_MODE=false`로 재시작하세요."
    )


async def _mock_sse_stream(
    completion_id: str,
    created: int,
    model: str,
    text: str,
    chunk_delay: float,
    metrics: GatewayMetrics,
) -> AsyncIterator[bytes]:
    first = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
    }
    yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n".encode("utf-8")

    # Stream in small natural chunks (4 chars) for smooth SSE demo feel
    step = 4
    for i in range(0, len(text), step):
        piece = text[i : i + step]
        metrics.completion_chars += len(piece)
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        if chunk_delay > 0:
            await asyncio.sleep(chunk_delay)

    end = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(end, ensure_ascii=False)}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"


def _prepare_upstream_payload(req: ChatCompletionRequest, settings: Settings) -> tuple[str, dict[str, Any]]:
    resolved_model = settings.resolve_model(req.model)
    payload = req.model_dump(exclude_none=True)
    payload["model"] = resolved_model

    msgs = [m.model_dump(exclude_none=True) for m in req.messages]
    if settings.system_prompt and not any(m.get("role") == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": settings.system_prompt})
    payload["messages"] = msgs
    return resolved_model, payload


def _call_upstream_sync(settings: Settings, payload: dict[str, Any]) -> tuple[int, bytes]:
    url = f"{settings.upstream_base_url}/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=_upstream_headers(settings), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=settings.request_timeout_sec) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def _is_free_chat_model(model: dict[str, Any]) -> bool:
    mid = str(model.get("id", "")).lower()
    if not mid:
        return False
    arch = model.get("architecture") or {}
    out_mods = arch.get("output_modalities")
    if isinstance(out_mods, list) and out_mods and "text" not in out_mods:
        return False
    if "lyria" in mid:
        return False
    if mid == "openrouter/free" or mid.endswith(":free"):
        return True
    pricing = model.get("pricing") or {}
    if pricing and str(pricing.get("prompt")) == "0" and str(pricing.get("completion")) == "0":
        return True
    return False


def _open_upstream_stream_sync(settings: Settings, payload: dict[str, Any]):
    url = f"{settings.upstream_base_url}/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=_upstream_headers(settings), method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=settings.request_timeout_sec)
        return resp, None, None
    except urllib.error.HTTPError as err:
        return None, err.code, err.read()


async def _proxy_open_sse_stream(
    resp: Any,
    metrics: GatewayMetrics,
) -> AsyncIterator[bytes]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()

    def worker() -> None:
        try:
            with resp:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    metrics.completion_chars += len(line)
                    loop.call_soon_threadsafe(queue.put_nowait, line)
        except Exception as exc:  # noqa: BLE001
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    future = loop.run_in_executor(None, worker)
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                metrics.errors += 1
                err_payload = {"error": {"message": f"Upstream stream error: {item}", "type": "upstream_error"}}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
                break
            yield item
    finally:
        await asyncio.shield(future)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    limiter = RateLimiter(cfg.max_requests_per_min)
    metrics = GatewayMetrics()

    app = FastAPI(
        title="Cloud AI Gateway",
        description="OpenAI-compatible AI inference gateway for Ollama, vLLM, and remote LLM servers.",
        version="1.0.0",
    )
    app.state.settings = cfg
    app.state.metrics = metrics

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Latency-Ms", "Retry-After"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        metrics.total_requests += 1

        # Rate limit API endpoints only
        if request.url.path.startswith("/v1/"):
            client_id = request.headers.get("Authorization") or (request.client.host if request.client else "unknown")
            allowed, retry_after = limiter.check(client_id)
            if not allowed:
                metrics.errors += 1
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}},
                    headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                )

        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Latency-Ms"] = str(latency_ms)
        return response

    def verify_auth(authorization: str | None = Header(default=None)) -> None:
        if not cfg.gateway_api_key:
            return
        expected = f"Bearer {cfg.gateway_api_key}"
        if authorization != expected:
            metrics.errors += 1
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error": {"message": "Invalid or missing Bearer API key", "type": "authentication_error"}},
            )

    @app.get("/")
    async def serve_console():
        if STATIC_INDEX.exists():
            return FileResponse(STATIC_INDEX, media_type="text/html; charset=utf-8")
        return {"service": "cloud-ai-gateway", "status": "ok", "docs": "/docs"}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "cloud-ai-gateway",
            "mode": "mock" if cfg.mock_mode else "proxy",
            "default_model": cfg.default_model,
            "auth_enabled": bool(cfg.gateway_api_key),
        }

    @app.get("/ready")
    async def ready():
        ok, _, err = await asyncio.to_thread(_probe_upstream_models, cfg)
        if not ok:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "upstream": cfg.upstream_base_url, "error": err},
            )
        return {"status": "ready", "mode": "mock" if cfg.mock_mode else "proxy"}

    @app.get("/v1/usage", dependencies=[Depends(verify_auth)])
    async def usage() -> dict[str, Any]:
        return metrics.snapshot(cfg)

    @app.get("/v1/models", dependencies=[Depends(verify_auth)])
    async def list_models(free_only: bool | None = None) -> dict[str, Any]:
        created = int(metrics.started_at)
        seen: set[str] = set()
        models: list[dict[str, Any]] = []
        only_free = cfg.free_only_models if free_only is None else free_only

        for alias, target in cfg.model_aliases.items():
            seen.add(alias)
            models.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": created,
                    "owned_by": "cloud-ai-gateway",
                    "target_model": target,
                    "is_free": target == "openrouter/free" or target.endswith(":free"),
                }
            )

        if not cfg.mock_mode:
            ok, upstream_models, _ = await asyncio.to_thread(_probe_upstream_models, cfg)
            if ok:
                for m in upstream_models:
                    mid = m.get("id")
                    if not mid or mid in seen:
                        continue
                    is_free = _is_free_chat_model(m)
                    if only_free and not is_free:
                        continue
                    seen.add(mid)
                    entry = dict(m)
                    entry["is_free"] = is_free
                    models.append(entry)

        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_auth)])
    async def chat_completions(body: ChatCompletionRequest):
        metrics.chat_requests += 1
        metrics.prompt_chars += sum(len(m.content) for m in body.messages)
        resolved_model, payload = _prepare_upstream_payload(body, cfg)

        if body.stream:
            metrics.streaming_requests += 1
            if cfg.mock_mode:
                cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                created = int(time.time())
                reply = _build_mock_reply(body.messages, resolved_model)
                return StreamingResponse(
                    _mock_sse_stream(cid, created, resolved_model, reply, cfg.mock_chunk_delay_sec, metrics),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )
            try:
                resp, err_code, err_raw = await asyncio.to_thread(_open_upstream_stream_sync, cfg, payload)
            except Exception as exc:  # noqa: BLE001
                metrics.errors += 1
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={"error": {"message": f"Upstream unreachable: {exc}", "type": "upstream_error"}},
                ) from exc
            if err_code is not None:
                metrics.errors += 1
                try:
                    parsed_err = json.loads((err_raw or b"{}").decode("utf-8"))
                except json.JSONDecodeError:
                    parsed_err = {"error": {"message": (err_raw or b"").decode("utf-8", errors="replace")}}
                return JSONResponse(status_code=err_code, content=parsed_err)
            return StreamingResponse(
                _proxy_open_sse_stream(resp, metrics),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        # Non-streaming response
        if cfg.mock_mode:
            reply = _build_mock_reply(body.messages, resolved_model)
            metrics.completion_chars += len(reply)
            p_tokens = max(1, sum(len(m.content) for m in body.messages) // 4)
            c_tokens = max(1, len(reply) // 4)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": resolved_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": p_tokens,
                    "completion_tokens": c_tokens,
                    "total_tokens": p_tokens + c_tokens,
                },
            }

        try:
            code, raw = await asyncio.to_thread(_call_upstream_sync, cfg, payload)
        except Exception as exc:  # noqa: BLE001
            metrics.errors += 1
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail={"error": {"message": f"Upstream unreachable: {exc}", "type": "upstream_error"}},
            ) from exc

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            metrics.errors += 1
            return JSONResponse(status_code=code, content={"error": {"message": raw.decode("utf-8", errors="replace")}})

        if code >= 400:
            metrics.errors += 1
        else:
            choices = parsed.get("choices", []) if isinstance(parsed, dict) else []
            if choices and isinstance(choices[0], dict):
                metrics.completion_chars += len(str(choices[0].get("message", {}).get("content", "")))
        return JSONResponse(status_code=code, content=parsed)

    return app


app = create_app()
