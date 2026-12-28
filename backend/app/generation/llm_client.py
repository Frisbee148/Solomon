import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

import httpx

from app.config import Settings
from app.generation.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RETRYABLE_HTTP_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


class LLMError(Exception):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMProviderError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider: str = "",
    ) -> None:
        self.status_code = status_code
        self.provider = provider
        super().__init__(message)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    ttft_ms: float | None
    generation_ms: float
    model: str
    provider: str


@dataclass(frozen=True)
class StreamEvent:
    event_type: Literal["token", "done"]
    delta: str = ""
    response: LLMResponse | None = None


class LLMClientProtocol(Protocol):
    async def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> AsyncIterator[StreamEvent]: ...


@dataclass(frozen=True)
class _ProviderEndpoint:
    base_url: str
    model: str
    api_key: str | None
    provider: str
    breaker: CircuitBreaker

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"


def is_huggingface_router_url(base_url: str) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def infer_provider_name(base_url: str) -> str:
    if is_huggingface_router_url(base_url):
        return "huggingface"
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.port == 11434 or "ollama" in host:
        return "ollama"
    return "openai_compat"


def _validate_endpoint(endpoint: _ProviderEndpoint) -> None:
    if not endpoint.base_url.strip():
        raise LLMConfigurationError("LLM base URL must not be empty.")
    if not endpoint.model.strip():
        raise LLMConfigurationError("LLM model name must not be empty.")
    if endpoint.provider == "huggingface" and not (endpoint.api_key and endpoint.api_key.strip()):
        raise LLMConfigurationError(
            "Missing hf_token (HF_TOKEN) required for Hugging Face Router requests."
        )


def _build_headers(endpoint: _ProviderEndpoint) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key and endpoint.api_key.strip():
        headers["Authorization"] = f"Bearer {endpoint.api_key.strip()}"
    return headers


def _extract_usage(payload: Mapping[str, Any]) -> tuple[int, int]:
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    input_tokens = (
        int(prompt_tokens)
        if isinstance(prompt_tokens, (int, float)) and not isinstance(prompt_tokens, bool)
        else 0
    )
    output_tokens = (
        int(completion_tokens)
        if isinstance(completion_tokens, (int, float)) and not isinstance(completion_tokens, bool)
        else 0
    )
    return max(0, input_tokens), max(0, output_tokens)


def _truncate_error_body(
    raw_body: str,
    *,
    secret: str | None = None,
    limit: int = 300,
) -> str:
    sanitized = raw_body
    if secret and secret.strip():
        sanitized = sanitized.replace(secret.strip(), "[REDACTED]")
    compact = " ".join(sanitized.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


class OpenAICompatLLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        max_backoff_s: float = 8.0,
        circuit_breaker: CircuitBreaker | None = None,
        fallback_base_url: str | None = None,
        fallback_model: str | None = None,
        fallback_api_key: str | None = None,
        fallback_circuit_breaker: CircuitBreaker | None = None,
        include_stream_usage: bool = True,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if backoff_base_s < 0.0:
            raise ValueError("backoff_base_s must be >= 0.0")
        if max_backoff_s < 0.0:
            raise ValueError("max_backoff_s must be >= 0.0")

        self._timeout_s = float(timeout_s)
        self._max_retries = max_retries
        self._backoff_base_s = float(backoff_base_s)
        self._max_backoff_s = float(max_backoff_s)
        self._include_stream_usage = include_stream_usage
        self._sleep_fn = sleep_fn
        self._external_client = http_client is not None
        self._http_client = http_client

        primary_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=5,
            recovery_timeout_s=30.0,
        )
        self._primary = _ProviderEndpoint(
            base_url=base_url,
            model=model,
            api_key=api_key,
            provider=infer_provider_name(base_url),
            breaker=primary_breaker,
        )

        self._fallback: _ProviderEndpoint | None = None
        if fallback_base_url and fallback_base_url.strip():
            fb_breaker = fallback_circuit_breaker or CircuitBreaker(
                failure_threshold=primary_breaker.failure_threshold,
                recovery_timeout_s=primary_breaker.recovery_timeout_s,
            )
            self._fallback = _ProviderEndpoint(
                base_url=fallback_base_url,
                model=fallback_model or model,
                api_key=fallback_api_key,
                provider=infer_provider_name(fallback_base_url),
                breaker=fb_breaker,
            )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        enable_ollama_fallback: bool = False,
        fallback_model: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.5,
        circuit_breaker: CircuitBreaker | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> "OpenAICompatLLMClient":
        fb_url = settings.ollama_base_url if enable_ollama_fallback else None
        return cls(
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            api_key=settings.hf_token,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_base_s=backoff_base_s,
            circuit_breaker=circuit_breaker,
            fallback_base_url=fb_url,
            fallback_model=fallback_model if enable_ollama_fallback else None,
            http_client=http_client,
            sleep_fn=sleep_fn,
        )

    def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._external_client:
            await self._http_client.aclose()
            self._http_client = None

    async def __aenter__(self) -> "OpenAICompatLLMClient":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _backoff_delay(self, attempt: int) -> float:
        return min(self._backoff_base_s * (2**attempt), self._max_backoff_s)

    def _build_payload(
        self,
        endpoint: _ProviderEndpoint,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": [dict(message) for message in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if stream and self._include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        effective_timeout = self._timeout_s if timeout_s is None else float(timeout_s)
        try:
            return await self._complete_endpoint(
                self._primary,
                messages,
                max_tokens,
                temperature,
                effective_timeout,
            )
        except (LLMProviderError, LLMTimeoutError, CircuitBreakerOpenError):
            if self._fallback is None:
                raise
            return await self._complete_endpoint(
                self._fallback,
                messages,
                max_tokens,
                temperature,
                effective_timeout,
            )

    async def _complete_endpoint(
        self,
        endpoint: _ProviderEndpoint,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> LLMResponse:
        _validate_endpoint(endpoint)
        endpoint.breaker.before_call()
        settled = False
        headers = _build_headers(endpoint)
        payload = self._build_payload(
            endpoint,
            messages,
            max_tokens,
            temperature,
            stream=False,
        )
        client = self._get_client()
        timeout = httpx.Timeout(timeout_s)
        start = time.perf_counter()

        try:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.post(
                        endpoint.chat_url,
                        json=payload,
                        headers=headers,
                        timeout=timeout,
                    )
                except httpx.TimeoutException as exc:
                    if attempt < self._max_retries:
                        await self._sleep_fn(self._backoff_delay(attempt))
                        continue
                    endpoint.breaker.record_failure()
                    settled = True
                    raise LLMTimeoutError(
                        f"LLM request to {endpoint.provider} timed out after {timeout_s:.1f}s"
                    ) from exc
                except RETRYABLE_HTTP_ERRORS as exc:
                    if attempt < self._max_retries:
                        await self._sleep_fn(self._backoff_delay(attempt))
                        continue
                    endpoint.breaker.record_failure()
                    settled = True
                    raise LLMProviderError(
                        f"LLM transport error for {endpoint.provider}: {exc}",
                        provider=endpoint.provider,
                    ) from exc

                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt < self._max_retries:
                        await self._sleep_fn(self._backoff_delay(attempt))
                        continue
                    endpoint.breaker.record_failure()
                    settled = True
                    detail = _truncate_error_body(response.text, secret=endpoint.api_key)
                    raise LLMProviderError(
                        f"LLM provider {endpoint.provider} returned HTTP "
                        f"{response.status_code}: {detail}",
                        status_code=response.status_code,
                        provider=endpoint.provider,
                    )

                if response.status_code >= 400:
                    detail = _truncate_error_body(response.text, secret=endpoint.api_key)
                    raise LLMProviderError(
                        f"LLM provider {endpoint.provider} rejected request with HTTP "
                        f"{response.status_code}: {detail}",
                        status_code=response.status_code,
                        provider=endpoint.provider,
                    )

                try:
                    data = response.json()
                except ValueError as exc:
                    endpoint.breaker.record_failure()
                    settled = True
                    raise LLMProviderError(
                        f"LLM provider {endpoint.provider} returned invalid JSON",
                        status_code=response.status_code,
                        provider=endpoint.provider,
                    ) from exc

                try:
                    text = self._extract_completion_text(data, endpoint.provider)
                except LLMProviderError:
                    endpoint.breaker.record_failure()
                    settled = True
                    raise
                input_tokens, output_tokens = _extract_usage(data)
                raw_model = data.get("model")
                resolved_model = (
                    raw_model if isinstance(raw_model, str) and raw_model else endpoint.model
                )
                generation_ms = (time.perf_counter() - start) * 1000.0
                endpoint.breaker.record_success()
                settled = True
                return LLMResponse(
                    text=text,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    ttft_ms=None,
                    generation_ms=generation_ms,
                    model=resolved_model,
                    provider=endpoint.provider,
                )

            raise LLMProviderError(
                f"LLM request to {endpoint.provider} exhausted retries",
                provider=endpoint.provider,
            )
        finally:
            if not settled:
                endpoint.breaker.release_probe()

    def _extract_completion_text(self, data: Any, provider: str) -> str:
        if not isinstance(data, Mapping):
            raise LLMProviderError(
                f"LLM provider {provider} returned non-object response",
                provider=provider,
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMProviderError(
                f"LLM provider {provider} returned no choices",
                provider=provider,
            )
        first = choices[0]
        message = first.get("message") if isinstance(first, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            raise LLMProviderError(
                f"LLM provider {provider} returned missing message content",
                provider=provider,
            )
        return content

    async def stream(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        timeout_s: float | None = None,
    ) -> AsyncIterator[StreamEvent]:
        effective_timeout = self._timeout_s if timeout_s is None else float(timeout_s)
        emitted_any = False
        try:
            async for event in self._stream_endpoint(
                self._primary,
                messages,
                max_tokens,
                temperature,
                effective_timeout,
            ):
                if event.event_type == "token":
                    emitted_any = True
                yield event
        except (LLMProviderError, LLMTimeoutError, CircuitBreakerOpenError):
            if emitted_any or self._fallback is None:
                raise
            async for event in self._stream_endpoint(
                self._fallback,
                messages,
                max_tokens,
                temperature,
                effective_timeout,
            ):
                yield event

    async def _stream_endpoint(
        self,
        endpoint: _ProviderEndpoint,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        timeout_s: float,
    ) -> AsyncIterator[StreamEvent]:
        _validate_endpoint(endpoint)
        endpoint.breaker.before_call()
        settled = False
        emitted_any = False
        headers = _build_headers(endpoint)
        payload = self._build_payload(
            endpoint,
            messages,
            max_tokens,
            temperature,
            stream=True,
        )
        client = self._get_client()
        timeout = httpx.Timeout(timeout_s)
        start = time.perf_counter()

        try:
            for attempt in range(self._max_retries + 1):
                parts: list[str] = []
                ttft_ms: float | None = None
                input_tokens = 0
                output_tokens = 0
                resolved_model = endpoint.model

                try:
                    async with client.stream(
                        "POST",
                        endpoint.chat_url,
                        json=payload,
                        headers=headers,
                        timeout=timeout,
                    ) as response:
                        if response.status_code in RETRYABLE_STATUS_CODES:
                            raw_error = (await response.aread()).decode("utf-8", errors="replace")
                            if attempt < self._max_retries and not emitted_any:
                                await self._sleep_fn(self._backoff_delay(attempt))
                                continue
                            endpoint.breaker.record_failure()
                            settled = True
                            detail = _truncate_error_body(raw_error, secret=endpoint.api_key)
                            raise LLMProviderError(
                                f"LLM provider {endpoint.provider} returned HTTP "
                                f"{response.status_code}: {detail}",
                                status_code=response.status_code,
                                provider=endpoint.provider,
                            )

                        if response.status_code >= 400:
                            raw_error = (await response.aread()).decode("utf-8", errors="replace")
                            detail = _truncate_error_body(raw_error, secret=endpoint.api_key)
                            raise LLMProviderError(
                                f"LLM provider {endpoint.provider} rejected request with HTTP "
                                f"{response.status_code}: {detail}",
                                status_code=response.status_code,
                                provider=endpoint.provider,
                            )

                        async for line in response.aiter_lines():
                            stripped = line.strip()
                            if not stripped or stripped.startswith(":"):
                                continue
                            if not stripped.startswith("data:"):
                                continue
                            data_str = stripped[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except ValueError:
                                continue
                            if not isinstance(chunk, Mapping):
                                continue
                            raw_model = chunk.get("model")
                            if isinstance(raw_model, str) and raw_model:
                                resolved_model = raw_model
                            if isinstance(chunk.get("usage"), Mapping):
                                input_tokens, output_tokens = _extract_usage(chunk)
                            choices = chunk.get("choices")
                            if not isinstance(choices, list) or not choices:
                                continue
                            first = choices[0]
                            delta_obj = first.get("delta") if isinstance(first, Mapping) else None
                            content = (
                                delta_obj.get("content")
                                if isinstance(delta_obj, Mapping)
                                else None
                            )
                            if isinstance(content, str) and content:
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - start) * 1000.0
                                emitted_any = True
                                parts.append(content)
                                yield StreamEvent(event_type="token", delta=content)
                except httpx.TimeoutException as exc:
                    if attempt < self._max_retries and not emitted_any:
                        await self._sleep_fn(self._backoff_delay(attempt))
                        continue
                    endpoint.breaker.record_failure()
                    settled = True
                    raise LLMTimeoutError(
                        f"LLM stream from {endpoint.provider} timed out after {timeout_s:.1f}s"
                    ) from exc
                except RETRYABLE_HTTP_ERRORS as exc:
                    if attempt < self._max_retries and not emitted_any:
                        await self._sleep_fn(self._backoff_delay(attempt))
                        continue
                    endpoint.breaker.record_failure()
                    settled = True
                    raise LLMProviderError(
                        f"LLM stream transport error for {endpoint.provider}: {exc}",
                        provider=endpoint.provider,
                    ) from exc

                generation_ms = (time.perf_counter() - start) * 1000.0
                endpoint.breaker.record_success()
                settled = True
                yield StreamEvent(
                    event_type="done",
                    response=LLMResponse(
                        text="".join(parts),
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        ttft_ms=ttft_ms,
                        generation_ms=generation_ms,
                        model=resolved_model,
                        provider=endpoint.provider,
                    ),
                )
                return

            raise LLMProviderError(
                f"LLM stream from {endpoint.provider} exhausted retries",
                provider=endpoint.provider,
            )
        finally:
            if not settled:
                endpoint.breaker.release_probe()
