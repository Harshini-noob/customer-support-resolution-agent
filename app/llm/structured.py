from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from pydantic import BaseModel, ValidationError as PydanticValidationError

from app.llm.exceptions import LLMConfigurationError, LLMStructuredOutputError
from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMResponse,
    StructuredOutputResult,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

MAX_ALLOWED_STRUCTURED_RETRIES = 5


def parse_and_validate_structured_json(
    raw_content: str, schema: type[SchemaT]
) -> SchemaT:
    """Parse raw JSON text and strictly validate it against a Pydantic schema."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise LLMStructuredOutputError("Model returned empty structured output.")

    try:
        parsed_json = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise LLMStructuredOutputError(
            f"Model output is not valid JSON ({exc.msg})."
        ) from exc

    if not isinstance(parsed_json, dict):
        raise LLMStructuredOutputError(
            "Structured output JSON root must be an object."
        )

    try:
        return schema.model_validate(parsed_json)
    except PydanticValidationError as exc:
        error_fields = ", ".join(
            ".".join(str(part) for part in err.get("loc", ())) or "root"
            for err in exc.errors(include_url=False)
        )
        raise LLMStructuredOutputError(
            f"Structured output failed schema validation for {schema.__name__} ({error_fields})."
        ) from exc


async def generate_structured_with_retries(
    generate_fn: Callable[[LLMRequest], Awaitable[LLMResponse]],
    messages: Sequence[LLMMessage],
    schema: type[SchemaT],
    *,
    config: LLMGenerationConfig | None = None,
    max_retries: int = 2,
    use_native_json_schema: bool = True,
) -> StructuredOutputResult[SchemaT]:
    """Request structured JSON output with bounded retries on malformed/invalid JSON."""
    if max_retries < 0 or max_retries > MAX_ALLOWED_STRUCTURED_RETRIES:
        raise LLMConfigurationError(
            f"max_retries must be between 0 and {MAX_ALLOWED_STRUCTURED_RETRIES}."
        )

    base_messages = list(messages)
    if not base_messages:
        raise LLMConfigurationError("At least one message is required.")

    effective_config = config or LLMGenerationConfig()
    schema_dict = schema.model_json_schema()
    response_format = schema_dict if use_native_json_schema else None

    conversation = list(base_messages)
    last_error: LLMStructuredOutputError | None = None
    total_attempts = 1 + max_retries

    for attempt in range(1, total_attempts + 1):
        request = LLMRequest(
            messages=conversation,
            config=effective_config,
            response_format=response_format,
        )
        response = await generate_fn(request)

        try:
            validated = parse_and_validate_structured_json(response.content, schema)
            return StructuredOutputResult(
                parsed=validated,
                raw_content=response.content,
                model=response.model,
                provider=response.provider,
                attempts=attempt,
                usage=response.usage,
            )
        except LLMStructuredOutputError as exc:
            last_error = exc
            if attempt >= total_attempts:
                break
            conversation.append(
                LLMMessage(
                    role=LLMMessageRole.ASSISTANT,
                    content=response.content,
                )
            )
            conversation.append(
                LLMMessage(
                    role=LLMMessageRole.USER,
                    content=(
                        f"Your previous response was invalid ({exc.message}). "
                        "Respond with ONLY a valid JSON object matching the required schema."
                    ),
                )
            )

    assert last_error is not None
    raise LLMStructuredOutputError(
        f"Failed to produce valid {schema.__name__} after {total_attempts} attempt(s): "
        f"{last_error.message}"
    ) from last_error
