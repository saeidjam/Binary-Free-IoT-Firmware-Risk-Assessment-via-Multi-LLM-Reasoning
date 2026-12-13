from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from firmrisk.utils.logging import get_logger

log = get_logger("llm.client")

_PLACEHOLDER_PREFIXES = ("${", "<", "YOUR_", "sk-xxxx", "changeme")


class LLMConfigurationError(RuntimeError):
    pass


class LLMRequestError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class DecodingConfig:
    temperature: float = 0.2
    top_p: float = 0.95
    max_tokens: int = 1200
    seed: int | None = None
    json_mode: bool = True
    stop: tuple[str, ...] = ()

    def with_seed(self, seed: int | None) -> DecodingConfig:
        return DecodingConfig(self.temperature, self.top_p, self.max_tokens, seed, self.json_mode, self.stop)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> DecodingConfig:
        kw = {k: v for k, v in spec.items() if k in cls.__dataclass_fields__}
        if "stop" in kw:
            kw["stop"] = tuple(kw["stop"])
        return cls(**kw)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 6
    base_delay_s: float = 1.0
    max_delay_s: float = 60.0
    retry_statuses: tuple[int, ...] = (408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524)

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        if retry_after is not None:
            return min(self.max_delay_s, max(0.0, retry_after))
        cap = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        return random.uniform(0.0, cap)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Any]) -> RetryPolicy:
        kw = {k: v for k, v in spec.items() if k in cls.__dataclass_fields__}
        if "retry_statuses" in kw:
            kw["retry_statuses"] = tuple(int(s) for s in kw["retry_statuses"])
        return cls(**kw)


@dataclass(frozen=True)
class EndpointConfig:
    name: str
    model: str
    base_url: str
    api_key_env: str
    timeout_s: float = 120.0
    max_concurrency: int = 4
    requests_per_minute: float | None = None
    supports_seed: bool = True
    supports_json_mode: bool = True
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, name: str, spec: Mapping[str, Any]) -> EndpointConfig:
        kw = {k: v for k, v in spec.items() if k in cls.__dataclass_fields__ and k != "name"}
        return cls(name=name, **kw)

    def api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key or key.startswith(_PLACEHOLDER_PREFIXES):
            raise LLMConfigurationError(f"endpoint '{self.name}': environment variable {self.api_key_env} is not set; see .env.example")
        return key

    def validate(self) -> None:
        if not self.base_url or self.base_url.startswith(_PLACEHOLDER_PREFIXES):
            raise LLMConfigurationError(f"endpoint '{self.name}': base_url is not configured")
        if not self.model or self.model.startswith(_PLACEHOLDER_PREFIXES):
            raise LLMConfigurationError(f"endpoint '{self.name}': model identifier is not configured")
        self.api_key()


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class Completion:
    endpoint: str
    model: str
    text: str
    latency_s: float
    cpu_time_s: float
    usage: Usage
    attempts: int
    finish_reason: str | None
    request_id: str | None
    prompt_sha256: str
    seed: int | None

    def to_log(self, include_text: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_text:
            d.pop("text")
        return d


class AsyncRateLimiter:
    def __init__(self, rate_per_minute: float | None):
        self.interval = 60.0 / rate_per_minute if rate_per_minute else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        if self.interval <= 0:
            return
        async with self._lock:
            now = time.monotonic()
            wait = self._next - now
            self._next = max(now, self._next) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)


class RequestLog:
    def __init__(self, path: str | Path | None, include_text: bool = False):
        self.path = Path(path) if path else None
        self.include_text = include_text
        self._lock = asyncio.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    async def write(self, record: Mapping[str, Any]) -> None:
        if not self.path:
            return
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        async with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


class ChatClient:
    def __init__(
        self,
        endpoint: EndpointConfig,
        retry: RetryPolicy | None = None,
        request_log: RequestLog | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.endpoint = endpoint
        self.retry = retry or RetryPolicy()
        self.log = request_log or RequestLog(None)
        self._sem = asyncio.Semaphore(max(1, endpoint.max_concurrency))
        self._limiter = AsyncRateLimiter(endpoint.requests_per_minute)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> ChatClient:
        self.endpoint.validate()
        self._client = httpx.AsyncClient(
            base_url=self.endpoint.base_url.rstrip("/"),
            timeout=httpx.Timeout(self.endpoint.timeout_s),
            transport=self._transport,
            headers={
                "Authorization": f"Bearer {self.endpoint.api_key()}",
                "Content-Type": "application/json",
                **dict(self.endpoint.extra_headers),
            },
        )
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _body(self, messages: Sequence[Mapping[str, str]], decoding: DecodingConfig) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "messages": list(messages),
            "temperature": decoding.temperature,
            "top_p": decoding.top_p,
            "max_tokens": decoding.max_tokens,
        }
        if decoding.stop:
            body["stop"] = list(decoding.stop)
        if decoding.seed is not None and self.endpoint.supports_seed:
            body["seed"] = int(decoding.seed)
        if decoding.json_mode and self.endpoint.supports_json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(dict(self.endpoint.extra_body))
        return body

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        v = resp.headers.get("retry-after")
        if v is None:
            return None
        try:
            return float(v)
        except ValueError:
            return None

    async def complete(self, messages: Sequence[Mapping[str, str]], decoding: DecodingConfig) -> Completion:
        if self._client is None:
            raise RuntimeError("ChatClient must be used as an async context manager")
        body = self._body(messages, decoding)
        digest = hashlib.sha256(json.dumps(body["messages"], sort_keys=True).encode()).hexdigest()
        last: Exception | None = None
        for attempt in range(1, self.retry.max_attempts + 1):
            await self._limiter.acquire()
            async with self._sem:
                t0, c0 = time.perf_counter(), time.process_time()
                try:
                    resp = await self._client.post("/chat/completions", json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last = LLMRequestError(f"{self.endpoint.name}: transport error {exc!r}", retryable=True)
                    resp = None
                latency, cpu = time.perf_counter() - t0, time.process_time() - c0
            if resp is not None:
                if resp.status_code == 200:
                    payload = resp.json()
                    choice = (payload.get("choices") or [{}])[0]
                    text = (choice.get("message") or {}).get("content") or ""
                    u = payload.get("usage") or {}
                    comp = Completion(
                        endpoint=self.endpoint.name,
                        model=payload.get("model", self.endpoint.model),
                        text=text,
                        latency_s=latency,
                        cpu_time_s=cpu,
                        usage=Usage(int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))),
                        attempts=attempt,
                        finish_reason=choice.get("finish_reason"),
                        request_id=payload.get("id") or resp.headers.get("x-request-id"),
                        prompt_sha256=digest,
                        seed=body.get("seed"),
                    )
                    await self.log.write({"event": "completion", **comp.to_log(self.log.include_text)})
                    return comp
                retryable = resp.status_code in self.retry.retry_statuses
                last = LLMRequestError(f"{self.endpoint.name}: HTTP {resp.status_code}: {resp.text[:300]}", resp.status_code, retryable)
                if resp.status_code == 400 and "response_format" in body:
                    body.pop("response_format")
                    retryable = True
                if not retryable:
                    break
                wait = self.retry.delay(attempt, self._retry_after(resp))
            else:
                wait = self.retry.delay(attempt)
            await self.log.write({"event": "retry", "endpoint": self.endpoint.name, "attempt": attempt, "error": str(last), "wait_s": wait})
            log.warning("%s attempt %d failed (%s); retrying in %.1fs", self.endpoint.name, attempt, last, wait)
            await asyncio.sleep(wait)
        raise last or LLMRequestError(f"{self.endpoint.name}: request failed")
