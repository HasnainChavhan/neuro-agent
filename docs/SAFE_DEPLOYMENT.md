# Safe deployment: single-tenant RAG API

The Dockerfile serves `src.api.main:app`. This API keeps a shared Chroma collection and must **not** be exposed as an anonymous public multi-user application. Use an isolated private environment; all holders of its API key share the same data.

## Configuration

- `NEURO_ENV=production` requires a secret `NEURO_API_KEY` of at least 32 characters. Supply it through your hosting provider's secret manager, not a client-side bundle.
- `NEURO_CORS_ORIGINS`: comma-separated exact browser origins. Empty means no cross-origin browser access.
- `NEURO_ALLOW_RESET=true` explicitly enables the destructive reset route; leave disabled normally.
- Send `X-API-Key` for upload, chat, stats and reset. Health is public but reveals no documents.
- Do not upload personal or proprietary data to a public demo; uses a local Hugging Face model and a persistent shared database.

## Local container

```bash
docker build -t neuro-agent .
docker run --rm -p 127.0.0.1:8000:8000 --env NEURO_ENV=production --env NEURO_API_KEY neuro-agent
```

Generate and export a high-entropy key in your shell first. Container startup requires model downloads and enough memory. Set a private persistent volume for Chroma when needed. The frontend may require adaptation to send the new API header; do not expose it until integrated.

## Verification

```bash
python -m unittest tests.test_api_safety -v
python -m pytest tests/ -q
```

The first command is offline. Full API/model tests, authenticated integration tests, request-body limits at a reverse proxy, rate limits, backup/restore, monitoring, and separate user-level authorization are required before public production hosting.

The default API unit tests mock retrieval components so they run without downloading models; they do not replace end-to-end model inference or real database testing. Full model dependencies, external integrations and system resource requirements must be verified before exposing the service.
