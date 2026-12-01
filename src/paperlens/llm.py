"""LLM clients: a minimal chat interface over Ollama's HTTP API, plus a scripted fake.

We talk to Ollama's `/api/chat` endpoint directly with httpx instead of an SDK: the
whole contract is one JSON request/response, and seeing it is useful. Two features
matter for PaperLens:
- `format=<JSON schema>`: Ollama constrains decoding to that schema (structured output).
- `tools=[...]`: native tool calling, used by the agent in the next step.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

Message = dict[str, Any]  # {"role": "system"|"user"|"assistant"|"tool", "content": str, ...}


class LLMError(RuntimeError):
    """The model could not be reached or returned something unusable."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def as_message(self) -> Message:
        """The assistant turn to append to the conversation history."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}} for c in self.tool_calls
            ]
        return message


class LLM(Protocol):
    name: str

    def chat(
        self,
        messages: Sequence[Message],
        *,
        schema: dict[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ChatResponse: ...


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        num_ctx: int = 8192,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
    ) -> None:
        self.name = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def chat(
        self,
        messages: Sequence[Message],
        *,
        schema: dict[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.name,
            "messages": list(messages),
            "stream": False,
            # temperature 0 -> (near-)deterministic answers, needed for evaluation.
            # num_ctx: Ollama's default context window is small; prompts with 5+ chunks
            # (and later, agent tool results) need more.
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
        }
        if schema is not None:
            payload["format"] = schema
        if tools:
            payload["tools"] = list(tools)

        try:
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self._http.base_url}. Is `ollama serve` running?"
            ) from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        message = data.get("message") or {}
        calls = [
            ToolCall(
                name=c["function"]["name"],
                arguments=_as_dict(c["function"].get("arguments")),
            )
            for c in message.get("tool_calls") or []
        ]
        return ChatResponse(content=message.get("content", ""), tool_calls=calls, raw=data)


def _as_dict(arguments: Any) -> dict[str, Any]:
    # Ollama returns an object; some models/servers return a JSON string instead.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {}
    return arguments if isinstance(arguments, dict) else {}


class ScriptedLLM:
    """Test double: returns pre-written responses in order and records every call."""

    name = "scripted"

    def __init__(self, responses: Sequence[ChatResponse | str]) -> None:
        self._responses = [
            r if isinstance(r, ChatResponse) else ChatResponse(content=r) for r in responses
        ]
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, schema=None, tools=None) -> ChatResponse:
        self.calls.append({"messages": list(messages), "schema": schema, "tools": tools})
        if not self._responses:
            raise LLMError("ScriptedLLM ran out of responses")
        return self._responses.pop(0)
