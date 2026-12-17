"""Minimal LLM REST clients (stdlib only): JSON-schema generation with a hard deadline,
retry, rate limiting and token usage.

Providers: Gemini (default) and Groq (OpenAI-compatible, GPT-OSS). LLM_PROVIDER picks one;
both expose the same interface, so the analyzer does not know which one runs.
"""
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import urllib.error
import urllib.request

RETRYABLE = {429, 500, 502, 503, 504}
# Requests run on this pool so the per-ticket deadline is a hard wall-clock limit:
# a socket timeout alone bounds each read, not the whole response.
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm")


def _post(req, timeout: float) -> dict:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


class LLMError(RuntimeError):
    """Raised on any LLM failure. Carries the tokens already billed (e.g. for an unparseable answer)."""

    def __init__(self, msg: str = "", input_tokens: int = 0, output_tokens: int = 0):
        super().__init__(msg)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


class RateLimiter:
    """Spaces request starts to stay under a requests-per-minute quota."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.lock = threading.Lock()
        self.next_slot = 0.0

    def wait(self, max_wait: float = float("inf")) -> bool:
        """Sleep until the next free slot. Returns False (without taking the slot) if that
        would take longer than max_wait, so the caller can respect its deadline."""
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            if slot - now > max_wait:
                return False
            self.next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)
        return True


class TokenBudget:
    """Sliding 60 s window of tokens used, to stay under a tokens-per-minute quota.

    `pace()` is called BEFORE a ticket starts, so the wait is queueing time between
    tickets in a batch, reported separately from the ticket's own processing latency.
    """

    def __init__(self, tpm: float, safety: float = 0.9):
        self.limit = tpm * safety
        self.events: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()
        self.recent: deque[int] = deque(maxlen=10)

    def _used(self, now: float) -> int:
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()
        return sum(t for _, t in self.events)

    def estimate(self) -> int:
        return int(sum(self.recent) / len(self.recent)) if self.recent else 2500

    def pace(self) -> float:
        if self.limit <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self.lock:
                now = time.monotonic()
                if self._used(now) + self.estimate() <= self.limit or not self.events:
                    return waited
                delay = 60 - (now - self.events[0][0]) + 0.05
            time.sleep(delay)
            waited += delay

    def record(self, tokens: int) -> None:
        with self.lock:
            self.events.append((time.monotonic(), tokens))
            self.recent.append(tokens)


class _BaseClient:
    provider = "base"
    key_env = ""

    def __init__(self, model: str, api_key: str | None, timeout_s: float | None, deadline_s: float | None, rpm: float,
                 default_price_in: str = "0", default_price_out: str = "0"):
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(self.key_env, "")
        self.timeout_s = timeout_s or float(os.environ.get("LLM_TIMEOUT_S", "11"))
        # Total LLM time budget per ticket, keeping the ticket under the 15 s target.
        self.deadline_s = deadline_s or float(os.environ.get("LLM_DEADLINE_S", "12.5"))
        self.price_in = float(os.environ.get("PRICE_INPUT_PER_M") or default_price_in)
        self.price_out = float(os.environ.get("PRICE_OUTPUT_PER_M") or default_price_out)
        self.limiter = RateLimiter(rpm)

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000

    def pace(self) -> float:
        return 0.0

    def _build_request(self, system: str, user: str, schema: dict) -> urllib.request.Request:
        raise NotImplementedError

    def _parse(self, data: dict) -> tuple[dict, int, int]:
        raise NotImplementedError

    def _recover(self, err: urllib.error.HTTPError) -> tuple[dict, int, int] | None:
        return None

    def _retry_after(self, err: urllib.error.HTTPError) -> float | None:
        try:
            return float(err.headers.get("retry-after")) if err.headers else None
        except (TypeError, ValueError):
            return None

    def generate_json(self, system: str, user: str, response_schema: dict) -> tuple[dict, int, int]:
        if not self.available:
            raise LLMError(f"{self.key_env} is not set")
        req = self._build_request(system, user, response_schema)
        start, attempt, last = time.monotonic(), 0, None
        remaining = lambda: self.deadline_s - (time.monotonic() - start)  # noqa: E731
        while True:
            if remaining() <= 0.5:
                raise LLMError(f"deadline exceeded ({last})")
            attempt += 1
            # Rate-limit wait counts in the ticket's latency, so it may not run past the deadline.
            if not self.limiter.wait(max_wait=remaining() - 1.0):
                raise LLMError(f"deadline exceeded while rate limited ({last})")
            budget = min(self.timeout_s, remaining())
            if budget <= 0.5:
                raise LLMError(f"deadline exceeded while rate limited ({last})")
            backoff = 0.8 * 2 ** (attempt - 1)
            try:
                fut = _POOL.submit(_post, req, budget)
                try:
                    data = fut.result(timeout=budget)
                finally:
                    # No-op once the request has started; a request still queued behind hung ones
                    # must not be sent after this ticket has given up on it.
                    fut.cancel()
                break
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                recovered = self._recover(e)
                if recovered is not None:
                    return recovered
                if e.code not in RETRYABLE or attempt >= 5:
                    raise LLMError(last) from e
                backoff = self._retry_after(e) or backoff
            except (urllib.error.URLError, TimeoutError, FutureTimeout) as e:
                last = type(e).__name__
                if attempt >= 2:
                    raise LLMError(last) from e
            if backoff > remaining() - 1:
                raise LLMError(f"deadline exceeded ({last})")
            time.sleep(backoff)
        return self._parse(data)


def to_strict_json_schema(schema: dict) -> dict:
    """Gemini-style schema (OBJECT/STRING...) -> standard JSON Schema for strict mode:
    lower-case types, every property required, no additional properties."""
    out = {k: v for k, v in schema.items() if k not in ("type", "properties", "items", "required")}
    if "type" in schema:
        out["type"] = schema["type"].lower()
    if "items" in schema:
        out["items"] = to_strict_json_schema(schema["items"])
    if "properties" in schema:
        out["properties"] = {k: to_strict_json_schema(v) for k, v in schema["properties"].items()}
        out["required"] = list(schema["properties"])
        out["additionalProperties"] = False
    return out


class GroqClient(_BaseClient):
    """Groq's OpenAI-compatible chat API with strict JSON-schema output (GPT-OSS models)."""

    provider = "groq"
    key_env = "GROQ_API_KEY"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout_s: float | None = None, deadline_s: float | None = None):
        super().__init__(model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"), api_key, timeout_s,
                         deadline_s, float(os.environ.get("GROQ_RPM", "30")), "0.15", "0.60")
        self.reasoning_effort = os.environ.get("GROQ_REASONING_EFFORT", "low")
        self.max_output = int(os.environ.get("GROQ_MAX_OUTPUT_TOKENS", "2000"))
        self.budget = TokenBudget(float(os.environ.get("GROQ_TPM", "8000")))

    def pace(self) -> float:
        return self.budget.pace()

    def _recover(self, err):
        """Strict mode returns HTTP 400 json_validate_failed when a field is missing, with the
        generated JSON attached. If it parses to an object, use it: the analyzer fills missing
        fields with safe defaults and code still applies every policy check."""
        if err.code != 400:
            return None
        try:
            body = json.loads(err.read().decode("utf-8", "ignore")).get("error", {})
            if body.get("code") != "json_validate_failed":
                return None
            out = json.loads(body.get("failed_generation") or "")
        except (ValueError, AttributeError):
            return None
        if not isinstance(out, dict):
            return None
        tokens = self.budget.estimate()
        self.budget.record(tokens)  # usage is not reported on errors; count an estimate for pacing
        out["_recovered_from"] = "json_validate_failed"
        return out, int(tokens * 0.8), int(tokens * 0.2)

    def _build_request(self, system, user, schema):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_completion_tokens": self.max_output,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "ticket_analysis", "strict": True, "schema": to_strict_json_schema(schema)}},
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return urllib.request.Request(self.URL, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
            "User-Agent": "erp-ticket-assistant/1.0"})

    def _parse(self, data):
        usage = data.get("usage", {})
        in_tok, out_tok = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        self.budget.record(in_tok + out_tok)
        try:
            out = json.loads(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as e:
            raise LLMError(f"bad model output: {type(e).__name__}", in_tok, out_tok) from e
        if not isinstance(out, dict):
            raise LLMError("bad model output: not an object", in_tok, out_tok)
        return out, in_tok, out_tok


class GeminiClient(_BaseClient):
    provider = "gemini"
    key_env = "GEMINI_API_KEY"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout_s: float | None = None, deadline_s: float | None = None):
        super().__init__(model or os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"), api_key, timeout_s,
                         deadline_s, float(os.environ.get("GEMINI_RPM", "12")), "0.25", "1.50")
        self.thinking_level = os.environ.get("GEMINI_THINKING_LEVEL", "minimal")

    def _build_request(self, system, user, schema):
        gen_cfg = {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema}
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body = json.dumps({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }).encode()
        return urllib.request.Request(self.URL.format(model=self.model), data=body, method="POST",
                                      headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})

    def _parse(self, data):
        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            out = json.loads(text)
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as e:
            raise LLMError(f"bad model output: {type(e).__name__}", in_tok, out_tok) from e
        if not isinstance(out, dict):
            raise LLMError("bad model output: not an object", in_tok, out_tok)
        return out, in_tok, out_tok


PROVIDERS = {"groq": GroqClient, "gemini": GeminiClient}


def make_client() -> _BaseClient:
    name = os.environ.get("LLM_PROVIDER", "gemini").lower()
    if name not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {name!r}")
    return PROVIDERS[name]()
