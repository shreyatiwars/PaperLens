import json

import httpx
import pytest

from paperlens.llm import ChatResponse, LLMError, OllamaClient, ScriptedLLM, ToolCall


def ollama_with(handler) -> OllamaClient:
    return OllamaClient("llama3.1:8b", transport=httpx.MockTransport(handler))


def test_ollama_request_payload_and_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, body=json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "hi"}})

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    response = ollama_with(handler).chat([{"role": "user", "content": "hello"}], schema=schema)

    assert response.content == "hi" and response.tool_calls == []
    assert seen["path"] == "/api/chat"
    body = seen["body"]
    assert body["model"] == "llama3.1:8b" and body["stream"] is False
    assert body["format"] == schema
    assert body["options"]["temperature"] == 0.0
    assert "tools" not in body


def test_ollama_parses_tool_calls_including_string_arguments():
    def handler(request):
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "list_papers", "arguments": {}}},
                        {"function": {"name": "search_papers", "arguments": '{"query": "x"}'}},
                    ],
                }
            },
        )

    tools = [{"type": "function", "function": {"name": "list_papers"}}]
    response = ollama_with(handler).chat([{"role": "user", "content": "?"}], tools=tools)
    assert response.tool_calls == [
        ToolCall("list_papers", {}),
        ToolCall("search_papers", {"query": "x"}),
    ]


def test_ollama_errors_become_llm_error():
    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="Is `ollama serve` running"):
        ollama_with(refuse).chat([{"role": "user", "content": "x"}])

    with pytest.raises(LLMError, match="request failed"):
        ollama_with(lambda r: httpx.Response(404, json={"error": "model not found"})).chat([])


def test_as_message_round_trips_tool_calls():
    msg = ChatResponse(content="", tool_calls=[ToolCall("get_section", {"paper_id": "a"})])
    assert msg.as_message() == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "get_section", "arguments": {"paper_id": "a"}}}],
    }


def test_scripted_llm_replays_and_records():
    llm = ScriptedLLM(["first", ChatResponse(content="second")])
    assert llm.chat([{"role": "user", "content": "a"}]).content == "first"
    assert llm.chat([], schema={"type": "object"}).content == "second"
    assert llm.calls[1]["schema"] == {"type": "object"}
    with pytest.raises(LLMError):
        llm.chat([])
