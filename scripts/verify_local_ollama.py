"""Optional local verification script for Ollama (qwen2.5:3b).

Run manually with:
    .\\venv\\Scripts\\python.exe scripts/verify_local_ollama.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import (
    LLMGenerationConfig,
    LLMMessage,
    LLMMessageRole,
    LLMProviderError,
    LLMRequest,
    create_llm_provider,
)


class LocalVerificationOutput(BaseModel):
    status: str = Field(min_length=1)
    summary: str = Field(min_length=1)


async def main() -> int:
    provider = create_llm_provider()
    print(f"Verifying provider={provider.provider_name}, model={provider.model_name}")

    try:
        text_res = await provider.generate(
            LLMRequest(
                messages=[
                    LLMMessage(
                        role=LLMMessageRole.SYSTEM,
                        content="Reply concisely in one sentence.",
                    ),
                    LLMMessage(
                        role=LLMMessageRole.USER,
                        content="Confirm that the local Ollama runtime is operational.",
                    ),
                ],
                config=LLMGenerationConfig(temperature=0.0, max_tokens=64),
            )
        )
        print(f"Text generation OK: {text_res.content!r}")

        struct_res = await provider.generate_structured(
            [
                LLMMessage(
                    role=LLMMessageRole.SYSTEM,
                    content="Return a JSON object with keys 'status' and 'summary'.",
                ),
                LLMMessage(
                    role=LLMMessageRole.USER,
                    content="Report status='ok' and a short summary.",
                ),
            ],
            LocalVerificationOutput,
            config=LLMGenerationConfig(temperature=0.0, max_tokens=128),
        )
        print(
            f"Structured generation OK (attempts={struct_res.attempts}): "
            f"{struct_res.parsed.model_dump()}"
        )
        return 0
    except LLMProviderError as exc:
        print(f"Local Ollama verification failed ({exc.error_code}): {exc.message}")
        return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
