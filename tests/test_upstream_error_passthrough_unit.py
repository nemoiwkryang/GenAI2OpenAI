import json
from types import SimpleNamespace

import pytest
import requests

from app import create_app
from config import Config
from errors import (
    UpstreamError,
    classify_upstream_error,
    extract_upstream_error_detail,
    make_error_chunk,
    openai_error,
    sanitize_error_text,
)
from provider import genai
from provider.anthropic import stream_genai_as_anthropic
from provider.genai import iter_genai_stream
from provider.responses import stream_genai_as_responses


class DummyTokenManager:
    mode = "static"

    def __init__(self, refresh_result=None):
        self._refresh_result = refresh_result
        self.refresh_calls = 0

    def get_token(self):
        return "tok_dummy"

    def force_refresh(self):
        self.refresh_calls += 1
        return self._refresh_result


class FakeResponse:
    def __init__(self, status_code=200, text="", lines=None, headers=None, mid_stream_exc=None):
        self.status_code = status_code
        self.text = text
        self._lines = list(lines or [])
        self.headers = dict(headers or {})
        self._mid_stream_exc = mid_stream_exc
        self.closed = False

    def iter_lines(self):
        for line in self._lines:
            yield line
        if self._mid_stream_exc is not None:
            raise self._mid_stream_exc

    def close(self):
        self.closed = True


def _make_app(refresh_result=None):
    return create_app(
        Config(
            token_manager=DummyTokenManager(refresh_result=refresh_result),
            port=0,
            api_key=None,
            debug=False,
            api_format="both",
        )
    )


def _cfg(refresh_result=None):
    return Config(
        token_manager=DummyTokenManager(refresh_result=refresh_result),
        port=31100,
        api_key=None,
        debug=False,
    )


# ---------------- errors.py unit tests ----------------


def test_upstream_error_backward_compatible_defaults():
    err = UpstreamError("plain message")
    assert str(err) == "plain message"
    assert err.status_code == 502
    assert err.error_type == "upstream_error"
    assert err.code is None
    assert err.upstream_status is None
    assert err.upstream_body is None
    assert err.upstream_request_id is None
    assert err.retry_after is None


def test_make_error_chunk_and_openai_error_backward_compatible():
    raw = make_error_chunk("boom")
    first_line = raw.splitlines()[0]
    assert first_line.startswith("data: ")
    assert json.loads(first_line[6:]) == {
        "error": {"message": "boom", "type": "upstream_error", "code": None}
    }

    app = _make_app()
    with app.app_context():
        resp, status = openai_error("bad input")
        assert status == 400
        assert resp.get_json() == {
            "error": {"message": "bad input", "type": "invalid_request_error", "code": None}
        }
        assert "X-Upstream-Status" not in resp.headers
        assert "X-Upstream-Error-Code" not in resp.headers
        assert "X-Upstream-Request-Id" not in resp.headers
        assert "Retry-After" not in resp.headers


def test_extract_upstream_error_detail_parses_html_json_and_sanitizes_secrets():
    html_502 = (
        "<html><head><title>502 Bad Gateway</title><script>alert(1)</script></head>"
        "<body><center><h1>502 Bad Gateway</h1></center><hr><center>nginx/1.24.0</center></body></html>"
    )
    info = extract_upstream_error_detail(
        502,
        html_502,
        headers={
            "X-Request-Id": "req-abc-123",
            "Retry-After": "10",
            "Authorization": "Bearer supersecret.jwt.token",
            "Cookie": "JSESSIONID=topsecret",
            "Set-Cookie": "sid=alsosecret",
            "X-Access-Token": "tok-secret",
        },
    )
    assert info["upstream_status"] == 502
    assert info["upstream_request_id"] == "req-abc-123"
    assert info["retry_after"] == "10"
    assert "502 Bad Gateway" in info["detail"]
    assert "nginx/1.24.0" in info["detail"]
    assert "alert(1)" not in info["detail"]
    assert "[request_id=req-abc-123]" in info["message"]
    assert set(info["diagnostic_headers"].keys()) == {"x-request-id", "retry-after"}
    assert "supersecret" not in json.dumps(info)
    assert "topsecret" not in json.dumps(info)
    assert "alsosecret" not in json.dumps(info)

    # Credential redaction in JSON error body
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJ1c2VyIjoiMTIzNDU2In0.signature_part_xyz"
    secret_body = json.dumps({
        "error": {
            "message": f"Upstream rejected Bearer my-secret-token and {jwt} with Cookie: JSESSIONID=s1; sid=s2",
            "code": "bad_auth",
        },
        "access_token": "tok-value-999",
    })
    sec_info = extract_upstream_error_detail(502, secret_body)
    joined = json.dumps(sec_info, ensure_ascii=False)
    assert "my-secret-token" not in joined
    assert jwt not in joined
    assert "JSESSIONID=s1" not in joined
    assert "sid=s2" not in joined
    assert "tok-value-999" not in joined
    assert "[REDACTED]" in sec_info["detail"]
    assert sec_info["upstream_code"] == "bad_auth"

    # Length cap ~500 chars
    long_info = extract_upstream_error_detail(502, "x" * 1200)
    assert len(long_info["detail"]) <= 500
    assert len(long_info["upstream_body"]) <= 500
    assert long_info["detail"].endswith("...")

    # Normal text not mangled
    assert sanitize_error_text("Invalid token count: max_tokens exceeded") == "Invalid token count: max_tokens exceeded"


def test_upstream_error_unicode_preserves_literal_escapes_and_replaces_lone_surrogate():
    info = extract_upstream_error_detail(502, r'{"errMsg":"错误\ud800","hint":"\\u4e2d"}')
    assert info["detail"] == "错误\ufffd"
    assert json.loads(info["upstream_body"]) == {"errMsg": "错误\ufffd", "hint": r"\u4e2d"}
    plain = r"upstream sent a literal \u4e2d"
    assert extract_upstream_error_detail(502, plain)["detail"] == plain


def test_classify_upstream_error_matrix():
    assert classify_upstream_error(401, "Unauthorized") == (401, "authentication_error", "authentication_error")
    assert classify_upstream_error(403, "Forbidden") == (403, "permission_error", "permission_error")
    assert classify_upstream_error(429, "Too Many Requests") == (429, "rate_limit_error", "rate_limit_exceeded")
    assert classify_upstream_error(200, "额度上限了") == (429, "insufficient_quota", "insufficient_quota")
    assert classify_upstream_error(400, "bad param") == (400, "invalid_request_error", None)
    assert classify_upstream_error(413, "Payload Too Large") == (413, "invalid_request_error", None)
    assert classify_upstream_error(422, "Unprocessable") == (422, "invalid_request_error", None)
    assert classify_upstream_error(None, "非法的base64图片数据") == (400, "invalid_request_error", None)
    assert classify_upstream_error(None, "maximum context length is 128000 tokens") == (400, "invalid_request_error", None)
    assert classify_upstream_error(502, "Bad Gateway") == (502, "upstream_error", "bad_gateway")
    assert classify_upstream_error(503, "Service Unavailable") == (503, "upstream_error", "service_unavailable")
    assert classify_upstream_error(504, "Gateway Timeout") == (504, "upstream_error", "gateway_timeout")
    assert classify_upstream_error(500, "Internal Error") == (502, "upstream_error", "upstream_500")
    assert classify_upstream_error(None, "No available workers (all circuits open or unhealthy)") == (502, "upstream_error", None)


# ---------------- iter_genai_stream zero-retry passthrough ----------------


@pytest.mark.parametrize(
    "upstream_status,expected_status,expected_code",
    [
        (502, 502, "bad_gateway"),
        (503, 503, "service_unavailable"),
        (504, 504, "gateway_timeout"),
        (500, 502, "upstream_500"),
        (400, 400, None),
        (403, 403, "permission_error"),
        (413, 413, None),
        (422, 422, None),
    ],
)
def test_iter_genai_stream_zero_retry_on_http_errors(monkeypatch, upstream_status, expected_status, expected_code):
    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY", "1")
    monkeypatch.setenv("GENAI_RATE_LIMIT_RETRIES", "2")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    calls = []
    resps = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        r = FakeResponse(
            status_code=upstream_status,
            text=f"<html><title>{upstream_status} Error</title><body>upstream detail {upstream_status}</body></html>",
            headers={"X-Request-Id": f"rid-{upstream_status}", "Retry-After": "9"},
        )
        resps.append(r)
        return r

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, _cfg()))

    assert len(calls) == 1  # ZERO retries!
    assert len(events) == 1
    ev = events[0]
    assert ev["type"] == "error"
    assert ev["status_code"] == expected_status
    assert ev["code"] == expected_code
    assert ev["upstream_status"] == upstream_status
    assert ev["upstream_request_id"] == f"rid-{upstream_status}"
    assert ev["retry_after"] == "9"
    assert f"upstream detail {upstream_status}" in ev["upstream_body"]
    assert resps[0].closed is True


@pytest.mark.parametrize(
    "exc,expected_status,expected_code",
    [
        (requests.exceptions.ConnectionError("dial tcp failed Bearer secret_tok_123"), 502, "upstream_connection_error"),
        (requests.exceptions.ReadTimeout("read timed out"), 504, "upstream_timeout"),
        (requests.exceptions.ChunkedEncodingError("chunk broken"), 502, "upstream_connection_error"),
    ],
)
def test_iter_genai_stream_zero_retry_on_request_exceptions(monkeypatch, exc, expected_status, expected_code):
    monkeypatch.setenv("GENAI_MODEL_CONCURRENCY", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    calls = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise exc

    monkeypatch.setattr("provider.genai.requests.post", boom)
    events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, _cfg()))

    assert len(calls) == 1  # ZERO retries!
    assert len(events) == 1
    ev = events[0]
    assert ev["type"] == "error"
    assert ev["status_code"] == expected_status
    assert ev["error_type"] == "upstream_error"
    assert ev["code"] == expected_code
    assert ev["upstream_status"] is None
    assert "secret_tok_123" not in ev["message"]
    assert "secret_tok_123" not in (ev["upstream_body"] or "")

    # Verify semaphore was released (subsequent request does not deadlock!)
    monkeypatch.setattr(
        "provider.genai.requests.post",
        lambda *a, **kw: FakeResponse(
            200,
            lines=[b'data: {"choices": [{"delta": {"content": "recovered"}, "finish_reason": "stop"}]}', b"data: [DONE]"],
        ),
    )
    ok_events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, _cfg()))
    assert any(e.get("content") == "recovered" for e in ok_events)


def test_iter_genai_stream_zero_retry_on_non_json_worker_error(monkeypatch):
    monkeypatch.setenv("GENAI_RATE_LIMIT_RETRIES", "2")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    calls = []
    resp = FakeResponse(
        200,
        lines=[b"No available workers (all circuits open or unhealthy)"],
        headers={"CF-Ray": "ray-999"},
    )

    def fake_post(*args, **kwargs):
        calls.append(1)
        return resp

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    events = list(iter_genai_stream("hi", [], "chatglm", 100, _cfg()))

    assert len(calls) == 1  # ZERO retries!
    assert len(events) == 1
    ev = events[0]
    assert ev["type"] == "error"
    assert ev["status_code"] == 502
    assert ev["error_type"] == "upstream_error"
    assert ev["upstream_status"] == 200
    assert ev["upstream_request_id"] == "ray-999"
    assert "No available workers" in ev["message"]
    assert resp.closed is True


def test_iter_genai_stream_preserves_401_single_refresh(monkeypatch):
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    calls = []
    resps = [
        FakeResponse(401, text='{"message": "token expired"}'),
        FakeResponse(401, text='{"message": "still invalid"}', headers={"X-Request-Id": "rid-401"}),
    ]

    def fake_post(*args, **kwargs):
        calls.append(1)
        return resps[len(calls) - 1]

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    cfg = _cfg(refresh_result="tok_refreshed")
    events = list(iter_genai_stream("hi", [], "chatglm", 100, cfg))

    assert len(calls) == 2
    assert cfg.token_manager.refresh_calls == 1
    assert resps[0].closed and resps[1].closed
    assert events[0]["status_code"] == 401
    assert events[0]["error_type"] == "authentication_error"
    assert events[0]["upstream_request_id"] == "rid-401"


# ---------------- Deferred start events on Anthropic & Responses ----------------


def test_deferred_start_events_omitted_on_immediate_error(monkeypatch):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda _m, _t: "xinference")
    monkeypatch.setattr(
        genai.requests,
        "post",
        lambda *a, **kw: FakeResponse(502, text="<html><title>502 Bad Gateway</title></html>"),
    )

    anth_chunks = list(
        stream_genai_as_anthropic(
            [{"role": "user", "content": "hi"}], "chatglm", 100, "tok", _cfg()
        )
    )
    assert len(anth_chunks) == 1
    assert anth_chunks[0].startswith("event: error\n")
    assert "message_start" not in anth_chunks[0]

    resp_chunks = list(
        stream_genai_as_responses(
            [{"role": "user", "content": "hi"}], "chatglm", 100, _cfg()
        )
    )
    assert len(resp_chunks) == 1
    assert resp_chunks[0].startswith("event: error\n")
    assert "response.created" not in resp_chunks[0]


# ---------------- Flask route tests across all 3 endpoints ----------------


ROUTE_CASES = [
    (
        "chat",
        "/v1/chat/completions",
        lambda stream: {"model": "chatglm", "stream": stream, "messages": [{"role": "user", "content": "hi"}]},
    ),
    (
        "anthropic",
        "/v1/messages",
        lambda stream: {"model": "chatglm", "stream": stream, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]},
    ),
    (
        "responses",
        "/v1/responses",
        lambda stream: {"model": "chatglm", "stream": stream, "input": "hi"},
    ),
]


@pytest.mark.parametrize("kind,path,body_fn", ROUTE_CASES)
@pytest.mark.parametrize("stream", [True, False])
def test_all_routes_pass_through_502_503_400_429_and_connection_error(monkeypatch, kind, path, body_fn, stream):
    monkeypatch.setenv("GENAI_RATE_LIMIT_RETRIES", "0")
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda _m, _t: "xinference")
    client = _make_app().test_client()

    # 1) HTTP 502 HTML + X-Request-Id + sensitive headers (must NOT leak, zero retries, real HTTP 502)
    calls = []
    resp_502 = FakeResponse(
        502,
        text="<html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1>nginx</body></html>",
        headers={"X-Request-Id": "req-502", "Authorization": "Bearer secret-do-not-leak"},
    )
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (calls.append(1) or resp_502))
    r = client.post(path, json=body_fn(stream))
    assert len(calls) == 1
    assert resp_502.closed is True
    assert r.status_code == 502
    assert r.mimetype == "application/json"
    assert r.headers.get("X-Upstream-Status") == "502"
    assert r.headers.get("X-Upstream-Error-Code") == "bad_gateway"
    assert r.headers.get("X-Upstream-Request-Id") == "req-502"
    payload = r.get_json()
    err = payload["error"]
    assert "502 Bad Gateway" in err["message"]
    assert err["upstream_status"] == 502
    assert "nginx" in err["upstream_body"]
    assert err["upstream_request_id"] == "req-502"
    assert "secret-do-not-leak" not in r.get_data(as_text=True)

    # 2) HTTP 503 + Retry-After
    calls.clear()
    resp_503 = FakeResponse(
        503,
        text='{"message": "upstream overloaded"}',
        headers={"Retry-After": "12", "X-Trace-Id": "trace-503"},
    )
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (calls.append(1) or resp_503))
    r = client.post(path, json=body_fn(stream))
    assert len(calls) == 1
    assert r.status_code == 503
    assert r.headers.get("X-Upstream-Status") == "503"
    assert r.headers.get("Retry-After") == "12"
    assert r.headers.get("X-Upstream-Request-Id") == "trace-503"
    assert "upstream overloaded" in r.get_json()["error"]["message"]

    # 3) HTTP 200 JSON business error: 非法的base64图片数据 -> HTTP 400 invalid_request_error (zero retries)
    calls.clear()
    resp_b64 = FakeResponse(200, lines=[b'data: {"error": "\xe9\x9d\x9e\xe6\xb3\x95\xe7\x9a\x84base64\xe5\x9b\xbe\xe7\x89\x87\xe6\x95\xb0\xe6\x8d\xae"}'])
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (calls.append(1) or resp_b64))
    r = client.post(path, json=body_fn(stream))
    assert len(calls) == 1
    assert r.status_code == 400
    assert r.get_json()["error"]["type"] == "invalid_request_error"
    assert "非法的base64图片数据" in r.get_json()["error"]["message"]

    # 4) Rate limit (with GENAI_RATE_LIMIT_RETRIES=0) -> HTTP 429 rate_limit_error
    calls.clear()
    resp_429 = FakeResponse(200, lines=[b'data: {"error": "\xe8\xb6\x85\xe5\x87\xba\xe8\xaf\xb7\xe6\xb1\x82\xe9\x99\x90\xe6\xb5\x81\xef\xbc\x8c\xe8\xaf\xb7\xe7\xa8\x8d\xe5\x90\x8e\xe5\x86\x8d\xe8\xaf\x95"}'])
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (calls.append(1) or resp_429))
    r = client.post(path, json=body_fn(stream))
    assert len(calls) == 1
    assert r.status_code == 429
    assert r.get_json()["error"]["type"] == "rate_limit_error"

    # 5) ConnectionError -> HTTP 502 upstream_connection_error (zero retries)
    calls.clear()

    def raise_conn(*a, **kw):
        calls.append(1)
        raise requests.exceptions.ConnectionError("connection reset by peer")

    monkeypatch.setattr(genai.requests, "post", raise_conn)
    r = client.post(path, json=body_fn(stream))
    assert len(calls) == 1
    assert r.status_code == 502
    assert r.headers.get("X-Upstream-Error-Code") == "upstream_connection_error"
    assert "connection reset by peer" in r.get_json()["error"]["message"]


@pytest.mark.parametrize("kind,path,body_fn", ROUTE_CASES)
@pytest.mark.parametrize("stream,midstream", [(False, False), (True, False), (True, True)])
def test_all_routes_emit_upstream_unicode_as_utf8(monkeypatch, kind, path, body_fn, stream, midstream):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda _m, _t: "xinference")
    message = "模型请求失败，上游状态码:502 🚧"
    payload = json.dumps({"code": 500, "errMsg": message, "access_token": 'hidden"credential'})
    lines = []
    if midstream:
        lines.append(b'data: {"choices": [{"delta": {"content": "partial"}}]}')
    lines.append(b"data: " + payload.encode("ascii"))
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: FakeResponse(200, lines=lines))

    r = _make_app().test_client().post(path, json=body_fn(stream))
    body = r.get_data(as_text=True)
    assert body.count(message) == 2
    assert "hidden" not in body and "credential" not in body
    if midstream:
        assert r.status_code == 200
        assert r.mimetype == "text/event-stream"
        assert "partial" in body
        event = next(json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ") and "upstream_body" in line)
        err = event if kind == "responses" else event["error"]
        assert err["status_code"] == 502
    else:
        assert r.status_code == 502
        assert r.headers["X-Upstream-Status"] == "200"
        err = r.get_json()["error"]
    assert err["upstream_status"] == 200
    assert err["message"] == f"Upstream error: {message}"
    assert json.loads(err["upstream_body"])["errMsg"] == message


@pytest.mark.parametrize("kind,path,body_fn", ROUTE_CASES)
def test_all_routes_stream_normal_and_midstream_error(monkeypatch, kind, path, body_fn):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda _m, _t: "xinference")
    client = _make_app().test_client()

    # Normal stream still returns 200 text/event-stream with intact first chunk
    monkeypatch.setattr(
        genai.requests,
        "post",
        lambda *a, **kw: FakeResponse(
            200,
            lines=[
                b'data: {"choices": [{"delta": {"content": "Hello "}, "finish_reason": null}]}',
                b'data: {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}]}',
                b"data: [DONE]",
            ],
        ),
    )
    r = client.post(path, json=body_fn(True))
    assert r.status_code == 200
    assert r.mimetype == "text/event-stream"
    body = r.get_data(as_text=True)
    assert "Hello " in body and "world" in body
    if kind == "anthropic":
        assert body.startswith("event: message_start\n")
    elif kind == "responses":
        assert body.startswith("event: response.created\n")

    # Mid-stream error after content started stays HTTP 200 SSE and emits enriched error event
    monkeypatch.setattr(
        genai.requests,
        "post",
        lambda *a, **kw: FakeResponse(
            200,
            lines=[
                b'data: {"choices": [{"delta": {"content": "partial"}, "finish_reason": null}]}',
            ],
            mid_stream_exc=requests.exceptions.ChunkedEncodingError("midstream drop"),
        ),
    )
    r_mid = client.post(path, json=body_fn(True))
    assert r_mid.status_code == 200
    assert r_mid.mimetype == "text/event-stream"
    mid_body = r_mid.get_data(as_text=True)
    assert "partial" in mid_body
    assert "midstream drop" in mid_body
    assert "upstream_connection_error" in mid_body


def test_chat_stream_with_tools_prestream_502_and_local_auth_no_upstream_header(monkeypatch):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda _m, _t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    calls = []
    resp_502 = FakeResponse(502, text="bad gateway from worker", headers={"X-Request-Id": "rid-tool-502"})
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (calls.append(1) or resp_502))

    client = _make_app().test_client()
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "chatglm",
            "stream": True,
            "tools": [{
                "type": "function",
                "function": {"name": "Read", "description": "Read", "parameters": {"type": "object"}},
            }],
            "messages": [{"role": "user", "content": "read file"}],
        },
    )
    assert len(calls) == 1
    assert resp_502.closed is True
    assert r.status_code == 502
    assert r.mimetype == "application/json"
    assert r.headers.get("X-Upstream-Status") == "502"
    assert r.headers.get("X-Upstream-Request-Id") == "rid-tool-502"
    assert "bad gateway from worker" in r.get_json()["error"]["message"]

    # Local API-key rejection must NOT emit X-Upstream-Error-Code
    authed_client = create_app(
        Config(token_manager=DummyTokenManager(), port=0, api_key="secret", debug=False, api_format="both")
    ).test_client()
    r_unauth = authed_client.post("/v1/chat/completions", json={"model": "chatglm", "messages": [{"role": "user", "content": "hi"}]})
    assert r_unauth.status_code == 401
    assert "X-Upstream-Error-Code" not in r_unauth.headers
    assert "X-Upstream-Status" not in r_unauth.headers

