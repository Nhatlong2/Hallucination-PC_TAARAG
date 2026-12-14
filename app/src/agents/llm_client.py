"""Offline-locked local HTTP LLM client for vLLM (Hermes) and llama-server (Jinja).

Enforces strict air-gapped network isolation (CON-004): refuses any external
Internet host at initialization time, disables proxy environment variables,
supports tool calling + token logprobs + guided JSON / JSON response formats,
retries once with 0.5s backoff on transient local errors, and guards batch runs
with a deterministic Circuit Breaker (TDD §7.2, §17.1).
"""

from __future__ import annotations

import ipaddress
import json
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from src.config.loader import AppConfig
    from src.contracts.models import QuestionInput

DEFAULT_ALLOWED_INTERNAL_HOSTS: frozenset[str] = frozenset(
    {
        "127.0.0.1",
        "localhost",
        "::1",
        "local-llm-server",
        "pc-taarag-llm",
        "verifier-llm-server",
        "host.docker.internal",
    }
)

_FINAL_RATIONALE_MAX_CHARS = 320
_FINAL_JSON_TAIL_TOKENS = 32
_FINAL_RATIONALE_CHARS_PER_TOKEN = 2


def _final_decision_schema(
    labels: list[str], *, multi_choice: bool, max_rationale_chars: int
) -> dict[str, Any]:
    label_schema: dict[str, Any] = {"type": "string", "enum": labels}
    label_key = "answer"
    if multi_choice:
        label_key = "answers"
        label_schema = {
            "type": "array",
            "items": label_schema,
            "minItems": 1,
            "maxItems": len(labels),
        }
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string", "minLength": 1, "maxLength": max_rationale_chars},
            label_key: label_schema,
        },
        "required": ["rationale", label_key],
        "additionalProperties": False,
    }


DEFAULT_FINAL_DECISION_SCHEMA = _final_decision_schema(
    ["A", "B", "C", "D"], multi_choice=False, max_rationale_chars=_FINAL_RATIONALE_MAX_CHARS
)
MULTI_CHOICE_FINAL_DECISION_SCHEMA = _final_decision_schema(
    ["A", "B", "C", "D"], multi_choice=True, max_rationale_chars=_FINAL_RATIONALE_MAX_CHARS
)

_XGRAMMAR_UNSUPPORTED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {"uniqueItems", "contains", "minContains", "maxContains"}
)


def _sanitize_schema_for_vllm(obj: Any) -> Any:
    """Recursively strip JSON Schema keywords rejected by vLLM XGrammar (HTTP 400)."""
    if isinstance(obj, dict):
        return {
            k: _sanitize_schema_for_vllm(v)
            for k, v in obj.items()
            if k not in _XGRAMMAR_UNSUPPORTED_SCHEMA_KEYS
        }
    if isinstance(obj, list):
        return [_sanitize_schema_for_vllm(item) for item in obj]
    return obj


def build_final_decision_schema(
    question: QuestionInput | None = None, *, max_rationale_chars: int = _FINAL_RATIONALE_MAX_CHARS
) -> dict[str, Any]:
    """Build question-type-aware guided JSON schema for constrained final-answer generation."""
    if max_rationale_chars < 1:
        raise ValueError("max_rationale_chars must be positive")
    labels = sorted(opt.label.value for opt in question.options) if question is not None else []
    return _final_decision_schema(
        labels or ["A", "B", "C", "D"],
        multi_choice=question is not None and str(question.question_type) == "multi_choice",
        max_rationale_chars=max_rationale_chars,
    )


class SecurityError(ValueError):
    """Raised when an offline security invariant (such as host allowlist) is violated."""


class LLMResponse(BaseModel):
    """Structured, exception-safe envelope returned by ``LocalLLMClient``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "error", "timeout", "circuit_open"]
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    token_logprobs: list[dict[str, Any]] = Field(default_factory=list)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_code: str | None = None
    error_message: str | None = None


def validate_local_base_url(
    base_url: str,
    *,
    allowed_hosts: Iterable[str] | None = None,
) -> str:
    """Validate that ``base_url`` targets only localhost or an internal Docker/RFC1918 host."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityError(
            f"Unsupported URL scheme {parsed.scheme!r} in base_url {base_url!r}; "
            "only local http/https allowed."
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SecurityError(f"Missing hostname in base_url {base_url!r}")

    allowlist = set(DEFAULT_ALLOWED_INTERNAL_HOSTS)
    if allowed_hosts is not None:
        allowlist.update(host.strip().lower() for host in allowed_hosts if host.strip())

    if hostname in allowlist:
        return cleaned

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError as exc:
        raise SecurityError(
            f"External or non-allowlisted LLM host {hostname!r} blocked (CON-004). "
            f"Allowed hosts: {sorted(allowlist)} or RFC1918/loopback IPs."
        ) from exc

    if ip_obj.is_link_local or not (ip_obj.is_loopback or ip_obj.is_private):
        raise SecurityError(
            f"Non-local IP address {hostname!r} blocked (CON-004); "
            "only loopback and private RFC1918 container networks are permitted."
        )
    return cleaned


class CircuitBreaker:
    """Consecutive-failure circuit breaker preventing batch hangs when LLM server fails."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 15.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if cooldown_seconds < 0.0:
            raise ValueError("cooldown_seconds must be >= 0.0")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._consecutive_failures = 0
        self._state: Literal["closed", "open", "half_open"] = "closed"
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        """Return current circuit state, transitioning open -> half_open after cooldown."""
        with self._lock:
            if (
                self._state == "open"
                and self._opened_at is not None
                and (self._clock() - self._opened_at) >= self.cooldown_seconds
            ):
                self._state = "half_open"
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def allow_request(self) -> bool:
        """Return True if a request may proceed, False if the circuit is currently open."""
        return self.state in {"closed", "half_open"}

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._consecutive_failures = 0
            self._state = "closed"
            self._opened_at = None

    def record_failure(self) -> None:
        """Increment failure counter and trip the circuit when threshold is reached."""
        with self._lock:
            self._consecutive_failures += 1
            if self._state == "half_open" or self._consecutive_failures >= self.failure_threshold:
                self._state = "open"
                self._opened_at = self._clock()


def _normalize_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]]:
    """Normalize OpenAI/vLLM/llama-server tool_calls into a uniform list of dicts."""
    if not isinstance(raw_tool_calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_tool_calls):
        if not isinstance(call, dict):
            continue
        func = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(func.get("name") or call.get("name") or "").strip()
        raw_args = func.get("arguments", call.get("arguments", "{}"))
        parsed_args: dict[str, Any] | None = None
        if isinstance(raw_args, dict):
            parsed_args = raw_args
            raw_args_str = json.dumps(raw_args, ensure_ascii=False)
        else:
            raw_args_str = "" if raw_args is None else str(raw_args)
            try:
                loaded = json.loads(raw_args_str) if raw_args_str.strip() else {}
                if isinstance(loaded, dict):
                    parsed_args = loaded
            except json.JSONDecodeError:
                parsed_args = None

        normalized.append(
            {
                "id": str(call.get("id") or f"call_{idx}"),
                "type": str(call.get("type") or "function"),
                "name": name,
                "arguments": parsed_args,
                "raw_arguments": raw_args_str,
            }
        )
    return normalized


def _normalize_token_logprobs(raw_logprobs: Any) -> list[dict[str, Any]]:
    """Normalize token logprobs across vLLM and llama-server response structures."""
    if not isinstance(raw_logprobs, dict):
        return []
    content_entries = raw_logprobs.get("content")
    if not isinstance(content_entries, list):
        return []

    normalized: list[dict[str, Any]] = []
    for entry in content_entries:
        if not isinstance(entry, dict):
            continue
        token = str(entry.get("token", ""))
        logprob_val = entry.get("logprob")
        top_map: dict[str, float] = {}
        raw_top = entry.get("top_logprobs")
        if isinstance(raw_top, list):
            for candidate in raw_top:
                if isinstance(candidate, dict) and "token" in candidate and "logprob" in candidate:
                    top_map[str(candidate["token"])] = float(candidate["logprob"])
        elif isinstance(raw_top, dict):
            for cand_tok, cand_lp in raw_top.items():
                top_map[str(cand_tok)] = float(cand_lp)

        normalized.append(
            {
                "token": token,
                "logprob": float(logprob_val) if logprob_val is not None else 0.0,
                "top_logprobs": top_map,
            }
        )
    return normalized


class LocalLLMClient:
    """Offline OpenAI-compatible HTTP client for local vLLM and llama-server endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        *,
        model_name: str = "main-agent",
        backend: Literal["vllm", "llama-server"] = "vllm",
        max_retries: int = 1,
        retry_backoff_s: float = 0.5,
        default_timeout_s: float = 18.0,
        circuit_breaker: CircuitBreaker | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        allowed_hosts: Iterable[str] | None = None,
    ) -> None:
        self.base_url = validate_local_base_url(base_url, allowed_hosts=allowed_hosts)
        self.model_name = model_name
        self.backend = backend
        self.max_retries = max(0, max_retries)
        self.retry_backoff_s = max(0.0, retry_backoff_s)
        self.default_timeout_s = default_timeout_s
        self.circuit_breaker = circuit_breaker or CircuitBreaker(
            failure_threshold=3,
            cooldown_seconds=15.0,
        )
        self._sleep_fn = sleep_fn
        self._client = httpx.Client(
            transport=transport,
            trust_env=False,
            timeout=httpx.Timeout(default_timeout_s),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )

    @classmethod
    def from_app_config(
        cls,
        config: AppConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> LocalLLMClient:
        """Instantiate ``LocalLLMClient`` directly from a validated ``AppConfig``."""
        return cls(
            base_url=config.llm.base_url,
            model_name=config.llm.model_name,
            backend=config.hardware_profile.llm_engine,
            max_retries=config.llm.http_retries,
            retry_backoff_s=config.llm.retry_backoff_s,
            default_timeout_s=config.llm.request_timeout_s,
            transport=transport,
            sleep_fn=sleep_fn,
        )

    def close(self) -> None:
        """Close the underlying httpx connection pool."""
        self._client.close()

    def __enter__(self) -> LocalLLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def _chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _health_urls(self) -> tuple[str, str]:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        return (f"{root}/health", f"{self.base_url}/models")

    def health_check(self, timeout: float = 3.0) -> bool:
        """Check whether the local LLM server is healthy without raising exceptions."""
        health_url, models_url = self._health_urls()
        try:
            resp = self._client.get(health_url, timeout=timeout)
            if resp.status_code == 200:
                return True
            if resp.status_code == 404:
                models_resp = self._client.get(models_url, timeout=timeout)
                return models_resp.status_code == 200
            return False
        except httpx.HTTPError:
            return False

    def _build_payload(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        seed: int,
        logprobs: bool,
        top_logprobs: int,
        guided_json: dict[str, Any] | None,
        response_format: dict[str, Any] | None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs

        if guided_json is not None:
            if self.backend == "vllm":
                # OpenAI-compatible json_schema works on both legacy and vLLM V1 (0.12+/0.34+),
                # where legacy top-level `guided_json` was removed and silently ignored.
                # Strip XGrammar-unsupported keywords (e.g. uniqueItems) to prevent HTTP 400.
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "pc_taarag_structured_output",
                        "schema": _sanitize_schema_for_vllm(guided_json),
                        "strict": True,
                    },
                }
            else:
                payload["response_format"] = {
                    "type": "json_object",
                    "schema": guided_json,
                }
        elif response_format is not None:
            payload["response_format"] = response_format

        if chat_template_kwargs and self.backend == "vllm":
            payload["chat_template_kwargs"] = dict(chat_template_kwargs)

        return payload

    def generate_safe(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 42,
        logprobs: bool = True,
        top_logprobs: int = 5,
        guided_json: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        """Call local ``/chat/completions`` safely with retry, timeout, and circuit breaker."""
        t_start = time.perf_counter()

        if not self.circuit_breaker.allow_request():
            return LLMResponse(
                status="circuit_open",
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                error_code="ERR_CIRCUIT_OPEN",
                error_message="Circuit breaker is open after consecutive local LLM failures.",
            )

        payload = self._build_payload(
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            guided_json=guided_json,
            response_format=response_format,
            chat_template_kwargs=chat_template_kwargs,
        )
        effective_timeout = self.default_timeout_s if timeout is None else timeout
        url = self._chat_completions_url()

        last_status: Literal["error", "timeout"] = "error"
        last_code = "ERR_LLM_REQUEST_FAILED"
        last_message = "Unknown local LLM request error"

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(
                    url,
                    json=payload,
                    timeout=httpx.Timeout(effective_timeout),
                )
            except httpx.TimeoutException as exc:
                last_status = "timeout"
                last_code = "ERR_LLM_TIMEOUT"
                last_message = f"Local LLM request timed out after {effective_timeout}s: {exc}"
                if attempt < self.max_retries:
                    self._sleep_fn(self.retry_backoff_s)
                    continue
                self.circuit_breaker.record_failure()
                return LLMResponse(
                    status="timeout",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    error_code=last_code,
                    error_message=last_message,
                )
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_status = "error"
                last_code = "ERR_LLM_CONNECTION"
                last_message = f"Local LLM connection failed: {exc}"
                if attempt < self.max_retries:
                    self._sleep_fn(self.retry_backoff_s)
                    continue
                self.circuit_breaker.record_failure()
                return LLMResponse(
                    status="error",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    error_code=last_code,
                    error_message=last_message,
                )
            except httpx.HTTPError as exc:
                self.circuit_breaker.record_failure()
                return LLMResponse(
                    status="error",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    error_code="ERR_LLM_HTTP",
                    error_message=f"Local LLM HTTP error: {exc}",
                )

            if response.status_code != 200:
                last_status = "error"
                last_code = f"ERR_LLM_HTTP_{response.status_code}"
                last_message = response.text[:500]
                if response.status_code >= 500 and attempt < self.max_retries:
                    self._sleep_fn(self.retry_backoff_s)
                    continue
                self.circuit_breaker.record_failure()
                return LLMResponse(
                    status=last_status,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    error_code=last_code,
                    error_message=last_message,
                )

            try:
                body = response.json()
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("Missing non-empty 'choices' array in LLM response")
                first_choice = choices[0]
                message = first_choice.get("message") or {}
                content = str(message.get("content") or "")
                tool_calls = _normalize_tool_calls(message.get("tool_calls"))
                token_logprobs = _normalize_token_logprobs(first_choice.get("logprobs"))
                usage = body.get("usage") or {}
                prompt_tokens = max(0, int(usage.get("prompt_tokens", 0) or 0))
                completion_tokens = max(0, int(usage.get("completion_tokens", 0) or 0))
            except (ValueError, TypeError, KeyError) as exc:
                self.circuit_breaker.record_failure()
                return LLMResponse(
                    status="error",
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    error_code="ERR_LLM_MALFORMED_RESPONSE",
                    error_message=f"Failed to parse local LLM JSON response: {exc}",
                )

            self.circuit_breaker.record_success()
            return LLMResponse(
                status="ok",
                content=content,
                tool_calls=tool_calls,
                token_logprobs=token_logprobs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            )

        self.circuit_breaker.record_failure()
        return LLMResponse(
            status=last_status,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            error_code=last_code,
            error_message=last_message,
        )

    def force_finalize(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
        logprobs: bool = True,
        timeout: float = 10.0,
    ) -> LLMResponse:
        """Issue a constrained final-answer generation using guided_json or json_object."""
        schema = json_schema or DEFAULT_FINAL_DECISION_SCHEMA
        required = schema.get("required")
        properties = schema.get("properties", {})
        rationale = properties.get("rationale")
        if isinstance(rationale, dict) and required in (
            ["rationale", "answer"],
            ["rationale", "answers"],
        ):
            # Leave room for the label key, all labels and closing delimiters.
            configured_max = rationale.get("maxLength", _FINAL_RATIONALE_MAX_CHARS)
            available_tokens = max(1, max_tokens - _FINAL_JSON_TAIL_TOKENS)
            max_chars = min(configured_max, available_tokens * _FINAL_RATIONALE_CHARS_PER_TOKEN)
            schema = {
                **schema,
                "properties": {**properties, "rationale": {**rationale, "maxLength": max_chars}},
            }
            instruction = (
                'Xuất "rationale" trước, nêu ngắn phép tính hoặc bằng chứng '
                f'(tối đa {max_chars} ký tự). Sau đó ghi nhãn khớp phương án trong '
                f'"{required[1]}" và đóng JSON.'
            )
            if messages and messages[0].get("role") == "system":
                system_message = messages[0]
                messages = [
                    {**system_message, "content": f'{system_message["content"]}\n\n{instruction}'},
                    *messages[1:],
                ]
            else:
                messages = [{"role": "system", "content": instruction}, *messages]
        return self.generate_safe(
            messages,
            tools=None,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            logprobs=logprobs,
            guided_json=schema,
            timeout=timeout,
        )
