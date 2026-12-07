"""Provider adapters, budget and catalog. No network, no real keys.

Every HTTP exchange goes through httpx.MockTransport. Coroutines are driven
with asyncio.run so the suite needs no pytest-asyncio.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from atlasfw.providers import (
    AnthropicProvider,
    Budget,
    BudgetExceeded,
    ChatResponse,
    OpenAICompatProvider,
    ProviderError,
    ScriptedProvider,
    ToolCallRejected,
    ToolDef,
    available_providers,
    build_provider,
    respond_with_text,
    respond_with_tool,
)
from atlasfw.providers import base as provider_base

FAKE_KEY = "sk-test-NOT-A-REAL-KEY-0123456789"
TOOLS = [
    ToolDef("px4_multicopter__takeoff", "Take off to altitude_m.",
            {"type": "object", "properties": {"altitude_m": {"type": "number"}},
             "required": ["altitude_m"]}),
    ToolDef("thermal_hotspot__find_hotspots", "Find hot regions.", {}),
]


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def instant_backoff(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(provider_base, "_sleep", fake_sleep)
    return sleeps


class Recorder:
    """MockTransport handler that records requests and replays canned replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            return reply(request)
        status, body = reply
        return httpx.Response(status, json=body) if not isinstance(body, str) else httpx.Response(status, text=body)

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i].content)


def anthropic(handler, **kw):
    kw.setdefault("budget", Budget(max_calls=10))
    return AnthropicProvider(model=kw.pop("model", "claude-opus-5-5"), api_key=FAKE_KEY,
                             transport=httpx.MockTransport(handler), **kw)


def openai_compat(handler, **kw):
    kw.setdefault("budget", Budget(max_calls=10))
    return OpenAICompatProvider(name=kw.pop("name", "openai"), model=kw.pop("model", "test-model"),
                                base_url=kw.pop("base_url", "https://api.example.test/v1"),
                                api_key=FAKE_KEY, transport=httpx.MockTransport(handler), **kw)


ANTHROPIC_TOOL_REPLY = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
    "stop_reason": "tool_use",
    "content": [
        {"type": "thinking", "thinking": "Battery is fine; climb first.", "signature": "sig-A"},
        {"type": "text", "text": "Taking off."},
        {"type": "tool_use", "id": "toolu_1", "name": "px4_multicopter__takeoff",
         "input": {"altitude_m": 12}},
    ],
    "usage": {"input_tokens": 120, "output_tokens": 30, "cache_read_input_tokens": 5},
}

HISTORY = [
    {"role": "system", "content": "You fly a drone."},
    {"role": "user", "content": "Take off and scan."},
    {"role": "assistant", "content": "Two things at once.",
     "tool_calls": [{"id": "t1", "name": "px4_multicopter__takeoff", "arguments": {"altitude_m": 10}},
                    {"id": "t2", "name": "thermal_hotspot__find_hotspots", "arguments": {}}]},
    {"role": "tool", "tool_call_id": "t1", "name": "px4_multicopter__takeoff", "content": '{"ok": true}'},
    {"role": "tool", "tool_call_id": "t2", "name": "thermal_hotspot__find_hotspots", "content": '{"ok": true}'},
    {"role": "user", "content": "Continue."},
]


# -- Anthropic -----------------------------------------------------------------
def test_anthropic_request_conversion():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    p = anthropic(rec)
    run(p.chat(HISTORY, TOOLS))
    req = rec.requests[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == FAKE_KEY
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = rec.body()
    assert body["system"] == "You fly a drone."
    assert body["max_tokens"] == 16000
    assert "temperature" not in body                      # current models reject sampling params
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["tools"][0]["input_schema"]["required"] == ["altitude_m"]
    assert body["tools"][1]["input_schema"] == {"type": "object", "properties": {}}
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assistant = msgs[1]["content"]
    assert assistant[0] == {"type": "text", "text": "Two things at once."}
    assert [b["type"] for b in assistant[1:]] == ["tool_use", "tool_use"]
    assert assistant[1]["input"] == {"altitude_m": 10}
    # Both tool results AND the following user text share one user message,
    # tool results first.
    last = msgs[2]["content"]
    assert [b["type"] for b in last] == ["tool_result", "tool_result", "text"]
    assert last[0]["tool_use_id"] == "t1" and last[1]["tool_use_id"] == "t2"
    assert last[2]["text"] == "Continue."


def test_anthropic_response_parsing_and_thinking():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    resp = run(anthropic(rec).chat(HISTORY[:2], TOOLS))
    assert resp.content == "Taking off."
    assert resp.reasoning == "Battery is fine; climb first."
    assert resp.finish_reason == "tool_use"
    assert resp.tool_calls[0].name == "px4_multicopter__takeoff"
    assert resp.tool_calls[0].arguments == {"altitude_m": 12}
    assert resp.prompt_tokens == 125 and resp.completion_tokens == 30
    msg = resp.assistant_message()
    assert msg["tool_calls"] == [{"id": "toolu_1", "name": "px4_multicopter__takeoff",
                                  "arguments": {"altitude_m": 12}}]
    assert msg["_replay"]["provider"] == "anthropic"


def test_anthropic_replays_thinking_verbatim_when_tools_unchanged():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    p = anthropic(rec)
    first = run(p.chat(HISTORY[:2], TOOLS))
    history = HISTORY[:2] + [first.assistant_message(),
                             {"role": "tool", "tool_call_id": "toolu_1", "name": "x", "content": "{}"}]
    run(p.chat(history, TOOLS))
    replayed = rec.body()["messages"][1]["content"]
    assert replayed[0] == {"type": "thinking", "thinking": "Battery is fine; climb first.",
                           "signature": "sig-A"}


def test_anthropic_strips_thinking_after_tool_set_changes():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    p = anthropic(rec)
    first = run(p.chat(HISTORY[:2], TOOLS))
    history = HISTORY[:2] + [first.assistant_message(),
                             {"role": "tool", "tool_call_id": "toolu_1", "name": "x", "content": "{}"}]
    run(p.chat(history, TOOLS[:1]))   # a module was detached
    replayed = rec.body()["messages"][1]["content"]
    assert [b["type"] for b in replayed] == ["text", "tool_use"]


def test_anthropic_signature_400_strips_and_retries_once():
    rejection = (400, {"type": "error", "error": {"type": "invalid_request_error", "message":
                 "messages.1.content.0: Invalid `signature` in `thinking` block. The block is "
                 "bound to a different conversation."}})
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY), rejection, (200, ANTHROPIC_TOOL_REPLY),
                   (200, ANTHROPIC_TOOL_REPLY))
    p = anthropic(rec)
    first = run(p.chat(HISTORY[:2], TOOLS))
    history = HISTORY[:2] + [first.assistant_message(),
                             {"role": "tool", "tool_call_id": "toolu_1", "name": "x", "content": "{}"}]
    run(p.chat(history, TOOLS))
    assert len(rec.requests) == 3
    assert [b["type"] for b in rec.body(2)["messages"][1]["content"]] == ["text", "tool_use"]
    # The boundary is remembered: the next turn does not hit the 400 again.
    run(p.chat(history + [{"role": "user", "content": "go on"}], TOOLS))
    assert len(rec.requests) == 4
    assert [b["type"] for b in rec.body(3)["messages"][1]["content"]] == ["text", "tool_use"]


def test_anthropic_refusal_fallback_requested_and_refusal_returned():
    refusal = {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
               "stop_reason": "refusal", "content": [],
               "stop_details": {"type": "refusal", "category": None, "explanation": "declined"},
               "usage": {"input_tokens": 10, "output_tokens": 0}}
    rec = Recorder((200, refusal))
    resp = run(anthropic(rec).chat(HISTORY[:2], TOOLS))
    req = rec.requests[0]
    assert "server-side-fallback-2026-07-01" in req.headers["anthropic-beta"]
    assert rec.body()["fallbacks"] == "default"
    assert resp.finish_reason == "refusal"
    assert resp.extra["stop_details"]["explanation"] == "declined"
    # Opting out sends neither.
    rec2 = Recorder((200, ANTHROPIC_TOOL_REPLY))
    run(anthropic(rec2, refusal_fallback=False).chat(HISTORY[:2], TOOLS))
    assert "anthropic-beta" not in rec2.requests[0].headers
    assert "fallbacks" not in rec2.body()


def test_anthropic_list_models_paginates():
    pages = iter([
        (200, {"data": [{"id": "claude-opus-5-5"}], "has_more": True, "last_id": "claude-opus-5-5"}),
        (200, {"data": [{"id": "claude-haiku-5-5"}], "has_more": False, "last_id": "claude-haiku-5-5"}),
    ])
    seen = []

    def handler(req):
        seen.append(req)
        status, body = next(pages)
        return httpx.Response(status, json=body)

    ids = run(anthropic(handler).list_models())
    assert ids == ["claude-opus-5-5", "claude-haiku-5-5"]
    assert seen[1].url.params["after_id"] == "claude-opus-5-5"


# -- OpenAI-compatible -----------------------------------------------------------
def test_openai_round_trip_missing_id_and_bad_json():
    reply = {"model": "test-model", "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "reasoning_content": "thinking out loud",
        "tool_calls": [
            {"type": "function", "function": {"name": "px4_multicopter__takeoff",
                                              "arguments": "{\"altitude_m\": 15}"},
             "extra_content": {"google": {"thought_signature": "opaque"}}},
            {"id": "c2", "type": "function", "function": {"name": "thermal_hotspot__find_hotspots",
                                                          "arguments": "{not json"}},
        ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 9}}
    rec = Recorder((200, reply))
    p = openai_compat(rec)
    resp = run(p.chat(HISTORY, TOOLS))

    body = rec.body()
    assert str(rec.requests[0].url) == "https://api.example.test/v1/chat/completions"
    assert rec.requests[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert body["tool_choice"] == "auto" and body["temperature"] == 0.0
    assert body["tools"][0]["function"]["parameters"]["required"] == ["altitude_m"]
    wire_assistant = body["messages"][2]
    assert json.loads(wire_assistant["tool_calls"][0]["function"]["arguments"]) == {"altitude_m": 10}
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "t1", "content": '{"ok": true}'}

    gen_id = resp.tool_calls[0].id
    assert gen_id.startswith("call_")                     # generated: provider omitted it
    assert resp.tool_calls[0].arguments == {"altitude_m": 15}
    assert resp.tool_calls[1].arguments == {} and resp.tool_calls[1].raw_arguments == "{not json"
    assert resp.reasoning == "thinking out loud"

    # The provider's per-call fields come back verbatim on the next request.
    history = HISTORY + [resp.assistant_message(),
                         {"role": "tool", "tool_call_id": gen_id, "name": "x", "content": "{}"}]
    run(p.chat(history, TOOLS))
    resent = rec.body()["messages"][-2]["tool_calls"][0]
    assert resent["id"] == gen_id
    assert resent["extra_content"] == {"google": {"thought_signature": "opaque"}}


def test_openai_retries_429_then_succeeds(instant_backoff):
    ok = {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}], "usage": {}}
    rec = Recorder((429, {"error": "slow down"}), (200, ok))
    resp = run(openai_compat(rec).chat([{"role": "user", "content": "hi"}]))
    assert resp.content == "hi"
    assert len(rec.requests) == 2
    assert len(instant_backoff) == 1


def test_openai_tool_validation_400_is_tool_call_rejected():
    rec = Recorder((400, {"error": {"message": "Tool call validation failed: arguments", "code": "tool_use_failed"}}))
    with pytest.raises(ToolCallRejected):
        run(openai_compat(rec).chat([{"role": "user", "content": "x"}], TOOLS))


def test_openai_drops_temperature_once_when_rejected():
    ok = {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}], "usage": {}}
    rec = Recorder((400, {"error": {"message": "Unsupported value: 'temperature' does not support 0"}}),
                   (200, ok), (200, ok))
    p = openai_compat(rec)
    run(p.chat([{"role": "user", "content": "x"}]))
    assert "temperature" in rec.body(0) and "temperature" not in rec.body(1)
    run(p.chat([{"role": "user", "content": "y"}]))
    assert "temperature" not in rec.body(2)


def test_auth_failure_names_env_var_not_key():
    rec = Recorder((401, {"error": "bad key"}))
    p = openai_compat(rec, key_env="OPENAI_API_KEY")
    with pytest.raises(ProviderError) as exc:
        run(p.chat([{"role": "user", "content": "x"}]))
    assert "OPENAI_API_KEY" in str(exc.value) and FAKE_KEY not in str(exc.value)


# -- budget ------------------------------------------------------------------------
def test_budget_refuses_unconfigured_metered_call():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    p = anthropic(rec, budget=Budget())
    with pytest.raises(BudgetExceeded):
        run(p.chat(HISTORY[:2], TOOLS))
    assert rec.requests == []                              # nothing was sent


def test_budget_stops_at_max_calls_and_estimates_cost():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    budget = Budget(max_calls=2)
    p = anthropic(rec, budget=budget)
    run(p.chat(HISTORY[:2], TOOLS))
    run(p.chat(HISTORY[:2], TOOLS))
    with pytest.raises(BudgetExceeded):
        run(p.chat(HISTORY[:2], TOOLS))
    assert len(rec.requests) == 2
    # claude-opus-5-5 at $4/$20 per Mtok: 2 * (125*4 + 30*20) / 1e6
    assert budget.summary()["estimated_usd"] == pytest.approx(2 * (125 * 4 + 30 * 20) / 1e6)


def test_budget_prices_unknown_model_high_and_honours_overrides():
    b = Budget(max_usd=1.0, prices={"my-model": (0.1, 0.2)})
    assert b.price_of("my-model") == (0.1, 0.2)
    assert b.price_of("anthropic/claude-sonnet-5-5") == (2.0, 10.0)
    assert b.price_of("mystery-model") >= (15.0, 75.0)
    assert "mystery-model" in b.summary()["unpriced_models"]
    assert Budget(max_usd=0).configured and not Budget().configured


def test_local_provider_needs_no_budget_or_key():
    ok = {"choices": [{"finish_reason": "stop", "message": {"content": "local"}}], "usage": {}}
    rec = Recorder((200, ok))
    p = build_provider("ollama", model="qwen3:8b", env={}, transport=httpx.MockTransport(rec))
    assert p.metered is False
    assert run(p.chat([{"role": "user", "content": "x"}])).content == "local"
    assert "authorization" not in rec.requests[0].headers
    assert str(rec.requests[0].url) == "http://localhost:11434/v1/chat/completions"


def test_metered_provider_without_budget_refuses_to_send():
    rec = Recorder((200, ANTHROPIC_TOOL_REPLY))
    p = build_provider("anthropic", env={"ANTHROPIC_API_KEY": FAKE_KEY},
                       transport=httpx.MockTransport(rec))
    with pytest.raises(ProviderError):
        run(p.chat(HISTORY[:2], TOOLS))
    assert rec.requests == []


# -- catalog -------------------------------------------------------------------------
def test_available_providers_never_leaks_key_values():
    env = {"ANTHROPIC_API_KEY": FAKE_KEY, "GOOGLE_API_KEY": FAKE_KEY + "-g"}
    listing = available_providers(env)
    assert FAKE_KEY not in json.dumps(listing)
    by_name = {p["name"]: p for p in listing}
    assert by_name["anthropic"]["key_present"] is True
    assert by_name["anthropic"]["default_model"] == "claude-opus-5-5"
    assert by_name["gemini"]["key_present"] is True and by_name["gemini"]["key_env"] == "GOOGLE_API_KEY"
    assert by_name["openai"]["key_present"] is False and by_name["openai"]["default_model"] is None
    assert by_name["ollama"]["metered"] is False
    assert {"anthropic", "openai", "gemini", "xai", "mistral", "deepseek", "groq", "together",
            "openrouter", "fireworks", "cerebras", "ollama", "lmstudio", "vllm", "custom"} <= set(by_name)


def test_build_provider_requires_model_for_openai():
    with pytest.raises(ProviderError) as exc:
        build_provider("openai", env={"OPENAI_API_KEY": FAKE_KEY})
    assert "atlasfw models --provider openai" in str(exc.value)
    p = build_provider("openai", env={"OPENAI_API_KEY": FAKE_KEY, "ATLASFW_LLM_MODEL": "m1"})
    assert p.model == "m1" and p.metered


def test_build_provider_missing_key_and_unknown_name():
    with pytest.raises(ProviderError) as exc:
        build_provider("xai", model="grok", env={})
    assert "XAI_API_KEY" in str(exc.value)
    with pytest.raises(ProviderError):
        build_provider("nonesuch", model="m", env={})


def test_custom_provider_kind_and_local_is_unmetered():
    p = build_provider("custom", model="m", env={"ATLASFW_LLM_BASE_URL": "http://127.0.0.1:9000/v1"})
    assert isinstance(p, OpenAICompatProvider) and p.metered is False
    q = build_provider("custom", model="claude-x", env={
        "ATLASFW_LLM_BASE_URL": "https://gateway.example.test", "ATLASFW_LLM_KIND": "anthropic",
        "ATLASFW_LLM_API_KEY": FAKE_KEY})
    assert isinstance(q, AnthropicProvider) and q.metered is True
    with pytest.raises(ProviderError):
        build_provider("custom", model="m", env={})
    # Pointing a hosted preset at this machine makes it unmetered too.
    r = build_provider("openai", model="m", env={"ATLASFW_LLM_BASE_URL": "http://localhost:8080/v1"})
    assert r.metered is False


# -- scripted ------------------------------------------------------------------------
def test_scripted_provider_replays_and_records():
    seen_tools = []

    def decide(messages, tools):
        seen_tools.append([t.name for t in tools])
        return respond_with_text(f"saw {len(messages)} messages")

    p = ScriptedProvider([respond_with_tool("px4_multicopter__takeoff", {"altitude_m": 5}), "plain", decide])
    r1 = run(p.chat([{"role": "user", "content": "go"}], TOOLS))
    assert r1.tool_calls[0].arguments == {"altitude_m": 5}
    assert run(p.chat([], TOOLS)).content == "plain"
    assert run(p.chat([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}], TOOLS)).content \
        == "saw 2 messages"
    assert seen_tools == [[t.name for t in TOOLS]]
    assert len(p.requests) == 3 and p.metered is False and p.remaining == 0
    with pytest.raises(ProviderError):
        run(p.chat([], None))


def test_scripted_provider_single_callable():
    p = ScriptedProvider(lambda messages, tools: ChatResponse(content=str(len(tools))))
    assert run(p.chat([], TOOLS)).content == "2"
    assert run(p.chat([], [])).content == "0"
