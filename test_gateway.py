"""End-to-end automated tests for Cloud AI Gateway.

Tests:
- Health & readiness endpoints
- Bearer authentication (401 on missing/wrong key, 200 on valid key)
- Sliding-window rate limiting (429 with Retry-After)
- Model alias resolution & upstream /v1/models merging
- System prompt injection & non-streaming proxy to a mock OpenAI-compatible upstream
- Real SSE streaming proxy (stream: true) verifying event chunks and [DONE]
- Zero-GPU MOCK_MODE non-streaming and streaming completions
- Usage metrics endpoint
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import uvicorn

from app.config import Settings
from app.gateway import create_app


class MockUpstreamHandler(BaseHTTPRequestHandler):
    last_payload: dict | None = None

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {"id": "upstream-llama3", "object": "model", "owned_by": "vllm", "pricing": {"prompt": "0.001", "completion": "0.002"}},
                        {"id": "openrouter/free", "object": "model", "owned_by": "openrouter", "pricing": {"prompt": "0", "completion": "0"}},
                        {"id": "demo/model:free", "object": "model", "owned_by": "openrouter", "architecture": {"output_modalities": ["text"]}},
                        {"id": "google/lyria-4", "object": "model", "owned_by": "google", "pricing": {"prompt": "0", "completion": "0"}},
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        MockUpstreamHandler.last_payload = payload

        if payload.get("model") == "rate-limited:free":
            err = json.dumps({"error": {"message": "temporarily rate-limited upstream", "code": 429}}).encode("utf-8")
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for part in ["안녕", "하세요", "!"]:
                chunk = {
                    "id": "chatcmpl-upstream",
                    "object": "chat.completion.chunk",
                    "model": payload["model"],
                    "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            resp = {
                "id": "chatcmpl-upstream",
                "object": "chat.completion",
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"upstream-ok:{payload['model']}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def _start_uvicorn(app) -> tuple[uvicorn.Server, threading.Thread, str]:
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until ready
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=1):
                break
        except Exception:  # noqa: BLE001
            import time

            time.sleep(0.05)
    return server, thread, base


def _req(url: str, method: str = "GET", body: dict | None = None, token: str | None = None):
    headers = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8"), dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8"), dict(err.headers)


def run_proxy_tests() -> None:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
    up_port = upstream.server_address[1]
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    settings = Settings(
        upstream_base_url=f"http://127.0.0.1:{up_port}/v1",
        gateway_api_key="secret-test-key",
        default_model="qwen2.5:7b-instruct",
        max_requests_per_min=20,
        mock_mode=False,
    )
    app = create_app(settings)
    server, thread, base = _start_uvicorn(app)

    try:
        code, raw, headers = _req(f"{base}/health")
        assert code == 200 and json.loads(raw)["mode"] == "proxy"
        assert "x-request-id" in {k.lower() for k in headers}

        code, raw, _ = _req(f"{base}/ready")
        assert code == 200 and json.loads(raw)["status"] == "ready"

        # Auth check
        code, _, _ = _req(f"{base}/v1/models")
        assert code == 401
        code, _, _ = _req(f"{base}/v1/models", token="wrong")
        assert code == 401

        code, raw, _ = _req(f"{base}/v1/models", token="secret-test-key")
        model_ids = [m["id"] for m in json.loads(raw)["data"]]
        assert code == 200 and "default" in model_ids and "upstream-llama3" in model_ids

        # Free-only filtering hides paid & lyria audio models
        code, raw, _ = _req(f"{base}/v1/models?free_only=true", token="secret-test-key")
        free_ids = [m["id"] for m in json.loads(raw)["data"]]
        assert code == 200
        assert "openrouter/free" in free_ids and "demo/model:free" in free_ids
        assert "upstream-llama3" not in free_ids and "google/lyria-4" not in free_ids

        # Non-streaming proxy + alias resolution + system prompt injection
        code, raw, _ = _req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "default", "messages": [{"role": "user", "content": "hi"}]},
            token="secret-test-key",
        )
        assert code == 200
        assert json.loads(raw)["choices"][0]["message"]["content"] == "upstream-ok:qwen2.5:7b-instruct"
        assert MockUpstreamHandler.last_payload is not None
        assert MockUpstreamHandler.last_payload["messages"][0]["role"] == "system"

        # Streaming SSE proxy
        code, sse_raw, _ = _req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "fast", "stream": True, "messages": [{"role": "user", "content": "안녕"}]},
            token="secret-test-key",
        )
        assert code == 200
        assert "data: [DONE]" in sse_raw
        assert "하세요" in sse_raw

        # Streaming upstream HTTP 429 propagates cleanly instead of fake 200
        code, err_raw, _ = _req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "rate-limited:free", "stream": True, "messages": [{"role": "user", "content": "안녕"}]},
            token="secret-test-key",
        )
        assert code == 429 and "rate-limited" in err_raw

        # Usage stats
        code, raw, _ = _req(f"{base}/v1/usage", token="secret-test-key")
        assert code == 200
        usage = json.loads(raw)
        assert usage["requests"]["chat_completions"] == 3
        assert usage["requests"]["streaming"] == 2
    finally:
        server.should_exit = True
        thread.join(timeout=3)
        upstream.shutdown()
        upstream.server_close()


def run_mock_and_ratelimit_tests() -> None:
    settings = Settings(mock_mode=True, mock_chunk_delay_sec=0.0, max_requests_per_min=3)
    app = create_app(settings)
    server, thread, base = _start_uvicorn(app)

    try:
        # 1) Non-streaming mock
        code, raw, _ = _req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "default", "messages": [{"role": "user", "content": "docker 배포 방법 알려줘"}]},
        )
        assert code == 200 and "docker compose" in json.loads(raw)["choices"][0]["message"]["content"]

        # 2) Streaming mock
        code, sse_raw, _ = _req(
            f"{base}/v1/chat/completions",
            "POST",
            {"model": "default", "stream": True, "messages": [{"role": "user", "content": "안녕"}]},
        )
        assert code == 200 and "data: [DONE]" in sse_raw and "chat.completion.chunk" in sse_raw

        # 3) Third /v1 call allowed
        code, _, _ = _req(f"{base}/v1/models")
        assert code == 200

        # 4) Fourth /v1 call hits rate limit
        code, raw, headers = _req(f"{base}/v1/models")
        assert code == 429 and "retry-after" in {k.lower() for k in headers}
    finally:
        server.should_exit = True
        thread.join(timeout=3)


if __name__ == "__main__":
    run_proxy_tests()
    run_mock_and_ratelimit_tests()
    print("ALL GATEWAY TESTS PASSED")
