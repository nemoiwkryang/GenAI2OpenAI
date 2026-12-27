import base64
import json
import time
from types import SimpleNamespace

from auth.token_manager import TokenManager
from config import Config
from provider.genai import iter_genai_stream


def _make_jwt(exp_offset: int, user: str = "u") -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip("=")
    payload_bytes = json.dumps({"exp": int(time.time()) + exp_offset, "username": user}).encode()
    payload = base64.urlsafe_b64encode(payload_bytes).decode().rstrip("=")
    return f"{header}.{payload}.sig"


def test_token_manager_techpie_caches_and_refreshes(monkeypatch):
    calls = []

    def fake_login():
        calls.append(1)
        return _make_jwt(3600, user=f"u{len(calls)}")

    monkeypatch.setattr("auth.token_manager.login_genai_via_techpie", fake_login)
    tm = TokenManager("techpie")
    assert tm.mode == "techpie"

    tm.initial_login()
    t1 = tm.get_token()
    t2 = tm.get_token()
    assert t1 == t2
    assert len(calls) == 1

    # Simulate expiry
    tm._jwt = _make_jwt(-10)
    t3 = tm.get_token()
    assert t3 != t1
    assert len(calls) == 2

    # Force refresh
    tm.force_refresh()
    assert len(calls) == 3


def test_iter_genai_stream_surfaces_string_error_and_retries_rate_limit(monkeypatch):
    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY", "1")
    monkeypatch.setenv("GENAI_RATE_LIMIT_RETRIES", "1")
    monkeypatch.setattr("provider.genai.time.sleep", lambda _sec: None)
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    class FakeResp:
        def __init__(self, status_code, lines):
            self.status_code = status_code
            self._lines = lines
            self.text = ""

        def iter_lines(self):
            return iter(self._lines)

        def close(self):
            pass

    attempts = [
        FakeResp(200, [b'data: {"error": "\xe8\xb6\x85\xe5\x87\xba\xe8\xaf\xb7\xe6\xb1\x82\xe9\x99\x90\xe6\xb5\x81\xef\xbc\x8c\xe8\xaf\xb7\xe7\xa8\x8d\xe5\x90\x8e\xe5\x86\x8d\xe8\xaf\x95"}']),
        FakeResp(200, [b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}', b"data: [DONE]"]),
    ]
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: attempts.pop(0))

    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, cfg))

    assert any(e["type"] == "delta" and e.get("content") == "ok" for e in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["finish_reason"] == "stop"
    assert len(attempts) == 0


def test_iter_genai_stream_emits_string_error_when_not_rate_limit(monkeypatch):
    monkeypatch.setenv("GENAI_RATE_LIMIT_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    class FakeResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            return iter([b'data: {"error": "backend crashed"}'])

        def close(self):
            pass

    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: FakeResp())
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, cfg))

    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["message"] == "Upstream error: backend crashed"
    assert events[0]["status_code"] == 502
    assert events[0]["error_type"] == "upstream_error"
    assert events[0]["upstream_status"] == 200


def test_per_model_concurrency_defaults_and_env_override(monkeypatch):
    from provider.genai import _get_model_concurrency

    monkeypatch.delenv("GENAI_MODEL_CONCURRENCY", raising=False)
    monkeypatch.delenv("GENAI_MODEL_CONCURRENCY_MAP", raising=False)
    assert _get_model_concurrency("qwen-instruct") == 8
    assert _get_model_concurrency("chatglm") == 8
    assert _get_model_concurrency("deepseek-pro") == 6
    assert _get_model_concurrency("Kimi-k3") == 4
    assert _get_model_concurrency("other-model") == 6

    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY_MAP", "deepseek-pro=10,kimi-k3:2")
    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY", "5")
    assert _get_model_concurrency("deepseek-pro") == 10
    assert _get_model_concurrency("Kimi-k3") == 2
    assert _get_model_concurrency("chatglm") == 5

    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY_MAP", "off")
    assert _get_model_concurrency("qwen-instruct") == 5


def test_stream_with_tools_retries_once_on_empty_content(monkeypatch):
    from provider.genai import stream_genai_response_with_tools

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    class FakeResp:
        def __init__(self, lines):
            self.status_code = 200
            self.text = ""
            self._lines = lines

        def iter_lines(self):
            return iter(self._lines)

        def close(self):
            pass

    attempts = [
        FakeResp([
            b'data: {"choices": [{"delta": {"reasoning_content": "Thinking..."}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
        FakeResp([
            b'data: {"choices": [{"delta": {"content": "<fn_call>{\\"name\\":\\"read\\",\\"arguments\\":{\\"path\\":\\"a.txt\\"}}</fn_call>"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
    ]
    seen_chat_infos = []

    def fake_post(*args, **kwargs):
        seen_chat_infos.append(kwargs["json"]["chatInfo"])
        return attempts.pop(0)

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)

    chunks = list(
        stream_genai_response_with_tools(
            "read a.txt",
            [{"role": "user", "content": "read a.txt"}],
            "chatglm",
            1000,
            cfg,
            allowed_tool_names={"read"},
        )
    )
    assert len(seen_chat_infos) == 2
    assert "Format reminder" in seen_chat_infos[1]
    assert any('"name": "read"' in c for c in chunks)
    assert any('"finish_reason": "tool_calls"' in c for c in chunks)
