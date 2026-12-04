# ResolveAI Local LLM Runtime & Provider Abstraction (T6.1)

## 1. Overview

`app/llm/` provides a provider-neutral asynchronous LLM inference abstraction and an `OllamaLLMProvider` implementation targeting the local `qwen2.5:3b` model.

> **Scope Note:** T6.1 establishes the LLM runtime only. No autonomous agents, LangGraph workflows, or LLM tool-calling loops are implemented yet.

## 2. Provider Architecture

- `app/llm/base.py` — `LLMProvider` `@runtime_checkable` `Protocol` (`generate`, `generate_structured`, `provider_name`, `model_name`).
- `app/llm/schemas.py` — Provider-neutral `LLMMessage`, `LLMGenerationConfig`, `LLMRequest`, `LLMResponse`, `LLMTokenUsage`, and `StructuredOutputResult`.
- `app/llm/ollama_provider.py` — `OllamaLLMProvider` using `httpx.AsyncClient` against `POST {OLLAMA_BASE_URL}/api/chat`.
- `app/llm/structured.py` — Strict JSON parsing, Pydantic validation, and bounded retry loop (`generate_structured_with_retries`).
- `app/llm/exceptions.py` — Normalized `LLMProviderError` hierarchy.
- `app/llm/factory.py` — `create_llm_provider()` and `get_llm_provider()` (extensible for future providers such as Groq without coupling callers to Ollama).

## 3. Configuration

Configured in `app/core/config.py` and documented in `.env.example`:

- `LLM_PROVIDER=ollama`
- `LLM_MODEL=qwen2.5:3b`
- `OLLAMA_BASE_URL=http://localhost:11434`
- `LLM_TIMEOUT_SECONDS=60.0`
- `LLM_TEMPERATURE=0.0`
- `LLM_MAX_TOKENS=512`
- `LLM_STRUCTURED_MAX_RETRIES=2` (bounded to `0..5`)

## 4. Structured Output Validation

- `OllamaLLMProvider.generate_structured` passes `schema.model_json_schema()` to Ollama's native `format` parameter.
- Responses are parsed with `json.loads()` and validated with `schema.model_validate()`.
- Malformed JSON or schema validation failures trigger a bounded retry (up to `max_retries` additional attempts) with corrective schema feedback.
- **Important:** Valid JSON structure never implies that business rules are satisfied; T3 services remain authoritative.

## 5. Error Handling & Privacy

- Normalized exceptions: `LLMConfigurationError`, `LLMProviderUnavailableError`, `LLMModelNotFoundError`, `LLMTimeoutError`, `LLMInvalidResponseError`, and `LLMStructuredOutputError`.
- Empty or whitespace-only responses are rejected with `LLMInvalidResponseError`.
- Prompt contents and customer messages are **never** logged.

## 6. Local Setup & Verification

1. Ensure Ollama is running locally with `qwen2.5:3b` installed (`ollama list`).
2. Run the optional live verification script:
   ```powershell
   .\venv\Scripts\python.exe scripts/verify_local_ollama.py
   ```
3. Automated unit tests (`tests/test_llm_runtime.py`) use `httpx.MockTransport` and do not require Ollama to be running.

## 7. Limitations of `qwen2.5:3b`

- As a compact 3B-parameter local model, `qwen2.5:3b` has smaller reasoning capacity and context stability than larger hosted models.
- Complex multi-step instructions or nested schemas may occasionally require structured-output retries or simpler prompt decomposition.
- Local CPU/GPU inference latency depends on host hardware, so `LLM_TIMEOUT_SECONDS=60.0` is recommended.
