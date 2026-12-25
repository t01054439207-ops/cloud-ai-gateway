# Cloud AI Gateway (OpenAI 호환 서버 + 배포 스택 + 웹 콘솔)

클라우드나 GPU 서버에 올려서 바로 운영할 수 있는 **OpenAI 호환 AI API 게이트웨이 + Docker(Ollama / vLLM) 배포 스택 + 브라우저 웹 AI 콘솔**입니다.

## 0) 무료 클라우드 배포 (Render + OpenRouter)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/t01054439207-ops/cloud-ai-gateway)

1. 위 버튼(또는 Render 대시보드 → **New + → Blueprint**)으로 이 저장소를 선택합니다.
2. 환경변수 `UPSTREAM_API_KEY`에 무료로 발급받은 **OpenRouter API 키**(신용카드 불필요, `openrouter/free` 모델 사용)를 입력합니다.
   - `GATEWAY_API_KEY`는 기본 비활성화(`""`)되어 키 없이 바로 호출할 수 있으며, 보안을 켜고 싶다면 Render **Environment**에서 값을 추가하면 됩니다.
   - 다른 무료 API(예: Groq)를 쓰려면 [`.env.free.example`](.env.free.example)을 참고하세요.
3. 배포가 끝나면 발급된 `https://<서비스명>.onrender.com` 주소로 접속해 웹 AI 콘솔을 바로 사용할 수 있습니다.

## 구성 파일
- [`app/gateway.py`](app/gateway.py): FastAPI 기반 OpenAI 호환 서버 (`GET /v1/models`, `POST /v1/chat/completions`, SSE 스트리밍, Bearer 인증, 분당 호출 제한, 사용량 조회, 헬스·레디 체크)
- [`app/config.py`](app/config.py): 환경변수 기반 설정 (모델 별칭, 업스트림 URL, CORS, Rate Limit, 데모 모드)
- [`app/static/index.html`](app/static/index.html): 별도 빌드 없이 `/`에서 바로 열리는 웹 AI 콘솔
- [`render.yaml`](render.yaml): Render 무료 Docker 웹 서비스 Blueprint 설정
- [`.env.free.example`](.env.free.example): OpenRouter / Groq 무료 API 프리셋
- [`Dockerfile`](Dockerfile) & [`docker-compose.yml`](docker-compose.yml): Ollama / vLLM(NVIDIA GPU) / 무GPU 데모 프로필 지원
- [`test_gateway.py`](test_gateway.py): 엔드포인트·인증·Rate Limit·SSE 스트리밍 자동 검증 테스트

## 1) GPU 서버에서 바로 실행하기

### A. Ollama + 게이트웨이
```bash
cp .env.example .env
docker compose --profile ollama up -d --build
docker exec -it ollama ollama pull qwen2.5:7b-instruct
```

### B. vLLM (NVIDIA GPU 고성능 서빙) + 게이트웨이
```bash
cp .env.example .env
# .env에서 UPSTREAM_BASE_URL=http://vllm:8000/v1 로 변경
docker compose --profile vllm up -d --build
```

### C. 원격 OpenAI 호환 서버(외부 API / 사내 추론 서버) 앞단 게이트웨이
```bash
# .env에 UPSTREAM_BASE_URL, UPSTREAM_API_KEY, GATEWAY_API_KEY 설정
docker compose up -d --build
```

### D. GPU 없이 API/스트리밍 먼저 검증하기
```bash
docker compose --profile demo up --build
```

## 2) API 호출 예시

### cURL (SSE 스트리밍)
```bash
curl -N https://your-ai-server.example.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_GATEWAY_KEY" \
  -d '{
    "model": "default",
    "stream": true,
    "messages": [{"role": "user", "content": "AI 서버 배포 방법 알려줘"}]
  }'
```

### Python (`openai` SDK)
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-ai-server.example.com/v1",
    api_key="YOUR_GATEWAY_KEY",
)

stream = client.chat.completions.create(
    model="default",
    stream=True,
    messages=[{"role": "user", "content": "안녕하세요!"}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## 3) 자동 테스트 실행
```bash
python3 test_gateway.py
```

## 운영 권장 사항
- HTTPS(TLS)는 Nginx / Caddy / Cloudflare Tunnel 앞단에 배치하세요.
- 외부 공개 시 `.env`의 `GATEWAY_API_KEY`를 반드시 설정하고 `CORS_ORIGINS`를 실제 웹 도메인으로 제한하세요.
- 쿠버네티스나 로드밸런서는 `/health`(liveness)와 `/ready`(readiness, 업스트림 연결 확인)를 연결하세요.
