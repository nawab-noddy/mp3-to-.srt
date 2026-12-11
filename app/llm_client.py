"""Shared resilient AsyncOpenAI client wrapper with retries and JSON fence cleanup."""

import asyncio
import json
import re
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class UpstreamLLMError(Exception):
    """Normalized exception for upstream LLM/API failures."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def strip_json_fences(raw_content: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    stripped = raw_content.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def parse_json_object(raw_content: str, context: str) -> dict[str, Any]:
    """Parse JSON object from LLM output, stripping markdown fences if present."""
    cleaned = strip_json_fences(raw_content)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise UpstreamLLMError(
            f"LLM returned invalid JSON during {context}."
        ) from exc
    if not isinstance(payload, dict):
        raise UpstreamLLMError(
            f"LLM returned unexpected non-object JSON during {context}."
        )
    return payload


def map_openai_error(
    exc: Exception,
    provider_name: str,
    service_label: str = "LLM",
) -> UpstreamLLMError:
    """Translate OpenAI SDK exceptions into clear HTTP-mapped UpstreamLLMError."""
    if isinstance(exc, AuthenticationError):
        return UpstreamLLMError(
            f"Authentication failed for {service_label} provider '{provider_name}'.",
            status_code=401,
        )
    if isinstance(exc, RateLimitError):
        return UpstreamLLMError(
            f"Rate limit exceeded on {service_label} provider '{provider_name}'. Please retry shortly.",
            status_code=429,
        )
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return UpstreamLLMError(
            f"Could not connect to {service_label} provider '{provider_name}' (network/timeout).",
            status_code=502,
        )
    if isinstance(exc, APIError):
        return UpstreamLLMError(
            f"{service_label} API error ({provider_name}): {exc.message}",
            status_code=502,
        )
    return UpstreamLLMError(f"{service_label} unexpected error ({provider_name}): {exc}")


async def chat_completion_json(
    *,
    client: AsyncOpenAI,
    model: str,
    provider_name: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    temperature: float = 0.2,
    max_attempts: int = 3,
    context: str = "JSON completion",
) -> dict[str, Any]:
    """Call chat completions in JSON mode with backoff retries for rate limits & transient errors."""
    last_error: Exception | None = None
    serialized_user = json.dumps(user_payload, ensure_ascii=False)

    for attempt in range(max_attempts):
        try:
            completion = await client.chat.completions.create(
                model=model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": serialized_user},
                ],
            )
            content = completion.choices[0].message.content or ""
            return parse_json_object(content, context=context)
        except (RateLimitError, APIConnectionError, APITimeoutError) as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                raise map_openai_error(exc, provider_name, "LLM") from exc
            await asyncio.sleep(0.8 * (2**attempt))
        except (AuthenticationError, APIError) as exc:
            raise map_openai_error(exc, provider_name, "LLM") from exc
        except UpstreamLLMError as exc:
            last_error = exc
            if attempt == max_attempts - 1:
                raise
            await asyncio.sleep(0.4 * (attempt + 1))

    assert last_error is not None
    raise map_openai_error(last_error, provider_name, "LLM")
