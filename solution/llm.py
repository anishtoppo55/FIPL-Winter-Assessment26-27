"""Minimal Gemini REST client (stdlib only): JSON-mode generation with timeout, retry and token usage."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import urllib.error
import urllib.request

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE = {429, 500, 502, 503, 504}
# Requests run on this pool so the per-ticket deadline is a hard wall-clock limit:
# a socket timeout alone bounds each read, not the whole response.
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gemini")


def _post(req, timeout: float) -> dict:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


class LLMError(RuntimeError):
    pass


class RateLimiter:
    """Spaces request starts to stay under the provider's requests-per-minute quota (free tier: HTTP 429)."""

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


class GeminiClient:
    def __init__(self, model: str | None = None, api_key: str | None = None,
                 timeout_s: float | None = None, deadline_s: float | None = None):
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s or float(os.environ.get("LLM_TIMEOUT_S", "11"))
        # Total time budget per ticket for the LLM, keeping us under the 15 s target.
        self.deadline_s = deadline_s or float(os.environ.get("LLM_DEADLINE_S", "12.5"))
        self.price_in = float(os.environ.get("PRICE_INPUT_PER_M", "0"))
        self.price_out = float(os.environ.get("PRICE_OUTPUT_PER_M", "0"))
        self.thinking_level = os.environ.get("GEMINI_THINKING_LEVEL", "minimal")
        self.limiter = RateLimiter(float(os.environ.get("GEMINI_RPM", "12")))

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000

    def generate_json(self, system: str, user: str, response_schema: dict) -> tuple[dict, int, int]:
        if not self.available:
            raise LLMError("GEMINI_API_KEY is not set")
        gen_cfg = {"temperature": 0, "responseMimeType": "application/json", "responseSchema": response_schema}
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body = json.dumps({
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }).encode()
        req = urllib.request.Request(API_URL.format(model=self.model), data=body, method="POST",
                                     headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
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
            try:
                data = _POOL.submit(_post, req, budget).result(timeout=budget)
                break
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code not in RETRYABLE or attempt >= 5:
                    raise LLMError(last) from e
            except (urllib.error.URLError, TimeoutError, FutureTimeout) as e:
                last = type(e).__name__
                if attempt >= 2:
                    raise LLMError(last) from e
            time.sleep(max(min(0.8 * 2 ** (attempt - 1), remaining() - 1), 0))

        usage = data.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        try:
            text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            return json.loads(text), in_tok, out_tok
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            raise LLMError(f"bad model output: {type(e).__name__}") from e
