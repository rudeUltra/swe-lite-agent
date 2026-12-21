"""The model boundary. The loop talks to an LLMClient; tests swap in a scripted fake.

LiteLLMClient is the only place that knows about LiteLLM: model routing, API keys,
cost accounting, rate limiting/retries, and keeping provider-specific message fields intact.
"""

import asyncio
import random
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import litellm
from litellm import exceptions as llm_errors
from pydantic import BaseModel

# LiteLLM prints a "Give Feedback / Get Help" banner on every failed call; our client retries
# transient errors itself and logs the outcome, so the banner only buries useful output.
litellm.suppress_debug_info = True

# Transient provider/infra failures: worth waiting and retrying. Anything else (bad request,
# auth, context too long) fails immediately.
RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    llm_errors.RateLimitError,
    llm_errors.ServiceUnavailableError,
    llm_errors.InternalServerError,
    llm_errors.APIConnectionError,
    llm_errors.Timeout,
)
_RETRY_DELAY = re.compile(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"')  # Gemini's 429 hint
MAX_BACKOFF_S = 90.0


class LLMUnavailable(Exception):
    """The provider kept failing with transient errors after all retries (infrastructure)."""


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: str  # raw JSON text from the model; validated by the loop


class LLMResponse(BaseModel):
    # The assistant message EXACTLY as it must go back into the history. Providers attach
    # opaque fields (e.g. Gemini thought signatures) that break the next call if dropped.
    message: dict[str, Any]
    content: str | None
    tool_calls: list[ToolCallRequest]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    finish_reason: str | None = None
    attempts: int = 1  # >1 means transient API errors were retried


class LLMClient(Protocol):
    model: str

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse: ...


class RateLimiter:
    """Allow at most `requests_per_minute` calls in any 60-second window.

    One limiter per LiteLLMClient: to share a provider quota across concurrent agents,
    share the client (the batch runner does this).
    """

    def __init__(
        self,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be >= 1")
        self.rpm = requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        """Wait until a request may be sent. Returns how long we waited."""
        waited = 0.0
        async with self._lock:  # waiters queue up in order
            while True:
                now = self._clock()
                while self._sent and now - self._sent[0] >= 60:
                    self._sent.popleft()
                if len(self._sent) < self.rpm:
                    self._sent.append(now)
                    return waited
                delay = 60 - (now - self._sent[0]) + 0.05
                waited += delay
                await self._sleep(delay)


def retry_delay_s(error: Exception, attempt: int) -> float:
    """Seconds to wait before retry number `attempt` (0-based).

    Uses the provider's hint when it gives one, else exponential backoff with jitter.
    """
    if m := _RETRY_DELAY.search(str(error)):
        return min(float(m.group(1)) + 1.0, MAX_BACKOFF_S)
    return min(5.0 * 2**attempt + random.uniform(0, 1), MAX_BACKOFF_S)


class LiteLLMClient:
    def __init__(
        self,
        model: str,
        api_key: str,
        *,
        temperature: float | None = None,
        timeout_s: int = 120,
        retries: int = 5,
        requests_per_minute: int | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._temperature = temperature
        self._timeout_s = timeout_s
        self._retries = retries
        self._limiter = RateLimiter(requests_per_minute) if requests_per_minute else None

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        extra: dict[str, Any] = {}
        if self._temperature is not None:
            extra["temperature"] = self._temperature

        attempt = 0
        while True:
            if self._limiter:
                await self._limiter.acquire()
            try:
                resp: Any = await litellm.acompletion(
                    model=self.model,
                    messages=messages,
                    tools=tools or None,
                    api_key=self._api_key,
                    timeout=self._timeout_s,
                    num_retries=0,  # we retry ourselves, honouring the provider's delay
                    # litellm 1.108 imports the optional `mcp` package whenever `tools` is
                    # passed; we use no MCP tools, so skip that handler.
                    _skip_mcp_handler=True,
                    **extra,
                )
                break
            except RETRYABLE_ERRORS as e:
                if attempt >= self._retries:
                    raise LLMUnavailable(
                        f"{self.model} failed {attempt + 1} times: {type(e).__name__}: {e}"
                    ) from e
                await asyncio.sleep(retry_delay_s(e, attempt))
                attempt += 1

        choice = resp.choices[0]
        msg = choice.message
        # Raises if the model has no known price: never run without cost accounting.
        cost = float(litellm.completion_cost(completion_response=resp))
        return LLMResponse(
            message=msg.model_dump(exclude_none=True),
            content=msg.content,
            tool_calls=[
                ToolCallRequest(
                    id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}"
                )
                for tc in (msg.tool_calls or [])
            ],
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            cost_usd=cost,
            finish_reason=choice.finish_reason,
            attempts=attempt + 1,
        )
