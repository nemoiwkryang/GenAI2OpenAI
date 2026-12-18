import json
from types import SimpleNamespace

from config import Config, ModelInfo, ModelRegistry
from provider import features
from provider.genai import iter_genai_stream, stream_genai_response_with_tools
from tools.prompts import select_tool_protocol


SOL_INFO = ModelInfo(
    id="GPT-6.2-Sol",
    name="GPT-6.2-Sol",
    root_ai_type="azure",
    max_tokens=32768,
    description="Sol",
    supports_thinking=True,
    thinking_field="reasoning_effort",
    thinking_field_type="String",
    thinking_field_value="high",
    pay_type="PAID",
)


def test_model_registry_fetch_parses_sol_metadata_and_get_info_is_cache_only(monkeypatch):
    class FakeResp:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {
                "success": True,
                "result": {
                    "records": [
                        {
                            "aiType": "GPT-6.2-Sol",
                            "aiName": "GPT-6.2-Sol",
                            "rootAiType": "azure",
                            "maxToken": 32768,
                            "descInfo": "sol",
                            "enableDeepThink": 1,
                            "status": "3",
                            "thinkingField": "reasoning_effort",
                            "thinkingFieldType": "String",
                            "thinkingFieldValue": "high",
                            "payType": "PAID",
                        },
                        {
                            "aiType": "chatglm",
                            "aiName": "GLM",
                            "rootAiType": "xinference",
                            "maxToken": 128000,
                            "enableDeepThink": 1,
                            "status": "3",
                            "thinkingField": "chat_template_kwargs",
                            "payType": "FREE",
                        },
                    ]
                },
            }

    monkeypatch.setattr("config.requests.get", lambda *a, **kw: FakeResp())
    registry = ModelRegistry()
    registry.fetch("token")
    sol = registry.get_model_info("GPT-6.2-Sol")
    assert sol.root_ai_type == "azure"
    assert sol.thinking_field == "reasoning_effort"
    assert sol.thinking_field_type == "String"
    assert sol.thinking_field_value == "high"
    assert sol.pay_type == "PAID"
    assert sol.is_paid and sol.is_azure
    glm = registry.get_model_info("chatglm")
    assert glm.thinking_field == "chat_template_kwargs"
    # cache-only lookup must not trigger a fetch even for unknown model
    calls = []
    monkeypatch.setattr("config.requests.get", lambda *a, **kw: calls.append(1))
    assert registry.get_model_info("unknown") is None
    assert calls == []


def test_request_options_azure_reasoning_effort_mapping():
    # chat explicit reasoning_effort
    opts = features.request_options(
        {"reasoning_effort": "low"}, "chat", model="GPT-6.2-Sol", model_info=SOL_INFO
    )
    assert "thinking" not in opts
    assert opts["reasoning_effort"] == "low"
    assert opts["netGo"] is False

    opts = features.request_options(
        {"reasoning_effort": "xhigh"}, "chat", model="GPT-6.2-Sol", model_info=SOL_INFO
    )
    assert opts["reasoning_effort"] == "high"
    opts = features.request_options(
        {"reasoning_effort": "none"}, "chat", model="GPT-6.2-Sol", model_info=SOL_INFO
    )
    assert opts["reasoning_effort"] == "minimal"

    # Anthropic thinking enabled/disabled
    opts = features.request_options(
        {"thinking": {"type": "enabled", "budget_tokens": 1024}}, "anthropic",
        model="GPT-6.2-Sol", model_info=SOL_INFO,
    )
    assert "thinking" not in opts
    assert opts["reasoning_effort"] == "high"
    opts = features.request_options(
        {"thinking": {"type": "disabled"}}, "anthropic",
        model="GPT-6.2-Sol", model_info=SOL_INFO,
    )
    assert opts["reasoning_effort"] == "minimal"

    # Responses reasoning.effort
    opts = features.request_options(
        {"reasoning": {"effort": "medium"}}, "responses",
        model="GPT-6.2-Sol", model_info=SOL_INFO,
    )
    assert opts["reasoning_effort"] == "medium"

    # explicit boolean extension
    opts = features.request_options(
        {"thinking": False}, "chat", model="GPT-6.2-Sol", model_info=SOL_INFO
    )
    assert opts["reasoning_effort"] == "minimal"
    opts = features.request_options(
        {"thinking": True}, "chat", model="GPT-6.2-Sol", model_info=SOL_INFO
    )
    assert opts["reasoning_effort"] == "high"


def test_request_options_xinference_keeps_boolean_thinking():
    glm = ModelInfo(
        id="chatglm", name="GLM", root_ai_type="xinference", max_tokens=128000,
        description="", thinking_field="chat_template_kwargs", pay_type="FREE",
    )
    opts = features.request_options(
        {"reasoning_effort": "high"}, "chat", model="chatglm", model_info=glm
    )
    assert opts == {"netGo": False, "thinking": True}
    opts = features.request_options(
        {"thinking": False}, "anthropic", model="chatglm", model_info=glm
    )
    # Anthropic chat format boolean thinking only for chat; bool accepted across formats
    assert opts == {"netGo": False, "thinking": False}


def test_request_options_azure_fallback_without_metadata():
    opts = features.request_options({"reasoning_effort": "medium"}, "chat", model="GPT-6.2-Sol")
    assert opts["reasoning_effort"] == "medium"
    assert "thinking" not in opts


def test_select_tool_protocol_routes_azure_to_action(monkeypatch):
    monkeypatch.delenv("GENAI_TOOL_PROTOCOL", raising=False)
    assert select_tool_protocol("GPT-6.2-Sol", root_ai_type="azure") == "action"
    assert select_tool_protocol("GPT-6.2-Sol", model_info=SOL_INFO) == "action"
    # fallback known GPT-6 family when metadata missing
    assert select_tool_protocol("GPT-6.2-Sol") == "action"
    # legacy GPT-5.5 without metadata remains xml for backward compatibility
    assert select_tool_protocol("GPT-5.5") == "xml"
    # env override always wins
    monkeypatch.setenv("GENAI_TOOL_PROTOCOL", "xml")
    assert select_tool_protocol("GPT-6.2-Sol", model_info=SOL_INFO) == "xml"


class _Resp:
    def __init__(self, lines, status=200, text=""):
        self.status_code = status
        self.text = text
        self._lines = lines
    def iter_lines(self):
        return iter(self._lines)
    def close(self):
        pass


def _cfg():
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    return Config(token_manager=tm, port=31100, api_key=None, debug=False)


def test_paid_model_retry_budget_and_quota(monkeypatch, caplog):
    monkeypatch.setenv("GENAI_PAID_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setenv("GENAI_PAID_RATE_LIMIT_RETRIES", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_model_info", lambda *a, **kw: SOL_INFO)
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda *a, **kw: "azure")
    calls = []
    def fake_post(*a, **kw):
        calls.append(kw["json"])
        return _Resp([
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b'data: [DONE]',
        ])
    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    events = list(iter_genai_stream("hi", [], "GPT-6.2-Sol", 100, _cfg(), tool_retries=6, protocol="action"))
    assert events[-1]["type"] == "done"
    # paid hard cap = 1 + paid_empty(1) + paid_rate(1) = 3; with empty retries only 2 calls
    assert len(calls) <= 3
    assert len(calls) == 2


def test_quota_error_is_not_retried(monkeypatch):
    monkeypatch.setattr("provider.genai.model_registry.get_model_info", lambda *a, **kw: SOL_INFO)
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda *a, **kw: "azure")
    calls = []
    def fake_post(*a, **kw):
        calls.append(1)
        return _Resp([('data: ' + json.dumps({"success": False, "message": "额度上限了"})).encode()])
    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    events = list(iter_genai_stream("hi", [], "GPT-6.2-Sol", 100, _cfg(), tool_retries=6))
    assert len(calls) == 1
    assert events[-1]["type"] == "error"
    assert "quota" in events[-1]["message"].lower()


def test_paid_stream_usage_reasoning_tokens_logged(monkeypatch, caplog):
    monkeypatch.setattr("provider.genai.model_registry.get_model_info", lambda *a, **kw: SOL_INFO)
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda *a, **kw: "azure")
    class Resp:
        status_code = 200
        text = ""
        def iter_lines(self):
            yield ('data: ' + json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 30, "total_tokens": 40, "completion_tokens_details": {"reasoning_tokens": 22}, "prompt_tokens_details": {"cached_tokens": 0}}})).encode()
            yield b"data: [DONE]"
        def close(self):
            pass
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: Resp())
    import logging
    with caplog.at_level(logging.INFO, logger="provider.genai"):
        events = list(iter_genai_stream("hi", [], "GPT-6.2-Sol", 100, _cfg()))
    assert events[-1]["type"] == "done"
    assert any("reasoning_tokens=22" in rec.message for rec in caplog.records)
