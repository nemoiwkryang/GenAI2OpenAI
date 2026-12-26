import json
from types import SimpleNamespace

from config import Config
from provider.genai import iter_genai_stream, stream_genai_response_with_tools
from tools.parsing import extract_tool_calls, find_tool_call_open, tool_call_prefix_len
from tools.prompts import (
    build_tool_retry_reminder,
    compact_system_prompt_for_json,
    format_compact_tool_signatures,
    format_json_tool_examples,
    inject_tool_prompt,
    select_tool_protocol,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text\nwith newline",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
]


def test_select_tool_protocol_defaults_and_env(monkeypatch):
    monkeypatch.delenv("GENAI_TOOL_PROTOCOL", raising=False)
    monkeypatch.delenv("GENAI_JSON_TOOL_MODELS", raising=False)
    assert select_tool_protocol("chatglm") == "action"
    assert select_tool_protocol("qwen-instruct") == "action"
    assert select_tool_protocol("deepseek-pro") == "action"
    assert select_tool_protocol("Kimi-k3") == "action"
    assert select_tool_protocol("GPT-5.5") == "xml"

    monkeypatch.setenv("GENAI_TOOL_PROTOCOL", "xml")
    assert select_tool_protocol("chatglm") == "xml"

    monkeypatch.setenv("GENAI_TOOL_PROTOCOL", "json")
    assert select_tool_protocol("Kimi-k3") == "json"


def test_compact_tool_signatures_and_examples():
    signatures = format_compact_tool_signatures(TOOLS)
    assert "- read(filePath: string, limit?: integer) — Read a file" in signatures
    assert "- echo(text: string) — Echo text with newline" in signatures

    examples = format_json_tool_examples(TOOLS)
    assert '{"call": "read", "arguments": {"filePath":"/path/to/file"}}' in examples
    assert '{"call": "echo", "arguments": {"text":"value"}}' in examples


def test_compact_system_prompt_strips_code_mode_and_compacts_skills(monkeypatch):
    monkeypatch.setenv("GENAI_JSON_COMPACT_SYSTEM", "1")
    content = (
        "You are opencode.\n"
        "# Code Mode\n"
        "Huge JS catalog that should disappear.\n"
        "<available_skills>\n"
        "  <skill>\n    <id>foo</id>\n    <name>Foo</name>\n"
        "    <description>" + "long description " * 30 + "</description>\n  </skill>\n"
        "</available_skills>\n\n"
        "<env>\ncwd=/tmp\n</env>"
    )
    compacted = compact_system_prompt_for_json(content)
    assert "Huge JS catalog" not in compacted
    assert "<available_skills>" not in compacted
    assert "- foo: long description" in compacted
    assert "<env>\ncwd=/tmp\n</env>" in compacted


def test_inject_tool_prompt_json_protocol_rewrites_messages():
    messages = [
        {"role": "system", "content": "Base instructions"},
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"filePath":"a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
    ]

    result = inject_tool_prompt(messages, TOOLS, protocol="action")
    system = result[0]["content"]

    assert "Base instructions" in system
    assert "- read(filePath: string, limit?: integer) — Read a file" in system
    assert '```action' in system
    assert '{"call": "<operation-name>", "arguments": {<arguments-as-json>}}' in system
    assert "<fn_call>" not in system
    assert "<available_functions>" not in system

    assistant = next(m for m in result if m["role"] == "assistant" and "a.py" in m["content"])
    assert '{"call":"read","arguments":{"filePath":"a.py"}}' in assistant["content"]
    assert "<fn_call>" not in assistant["content"]

    tool_msg = next(m for m in result if "Step result for step_id=c1:" in m["content"])
    assert "<fn_result>" not in tool_msg["content"]
    # action protocol inserts a short pseudo-history few-shot right after system
    assert result[1]["role"] == "user"
    assert "```action" in result[2]["content"]


def test_json_action_parsing_and_stream_detection():
    content = '准备中\n{"call":"read","arguments":{"filePath":"a.py"}}\n{"call": "echo", "args": {"text": "hi"}}'
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"read", "echo"})

    assert [c["function"]["name"] for c in tool_calls] == ["read", "echo"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"filePath": "a.py"}
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"text": "hi"}
    assert remaining == "准备中"

    filtered, _ = extract_tool_calls(content, allowed_tool_names={"read"})
    assert [c["function"]["name"] for c in filtered] == ["read"]

    assert find_tool_call_open('text {"call": "read"') == 5
    assert tool_call_prefix_len('prefix {"call": ') > 0
    assert tool_call_prefix_len('prefix {"ca') > 0


def test_build_tool_retry_reminders():
    action_reminder = build_tool_retry_reminder("action")
    assert "Output format retry" in action_reminder
    assert "```action" in action_reminder
    assert "special tags" not in action_reminder
    action_second = build_tool_retry_reminder("action", attempt=2)
    assert "attempt=2" in action_second
    assert "special tags" in action_second
    json_reminder = build_tool_retry_reminder("json")
    assert "Output format retry" in json_reminder
    assert '"call"' in json_reminder
    assert "```action" in build_tool_retry_reminder("json", attempt=2)
    invoke_reminder = build_tool_retry_reminder("invoke")
    assert "Output format retry" in invoke_reminder
    assert "<invoke" in invoke_reminder
    xml_reminder = build_tool_retry_reminder("xml")
    assert "Format reminder" in xml_reminder
    assert "<fn_call>" in xml_reminder


def test_inject_tool_prompt_invoke_protocol():
    messages = [
        {"role": "system", "content": "Base instructions"},
        {"role": "user", "content": "inspect"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"filePath":"a<1>.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "print(1)"},
    ]
    result = inject_tool_prompt(messages, TOOLS, protocol="invoke")
    system = result[0]["content"]
    assert "- read(filePath: string, limit?: integer) — Read a file" in system
    assert '<invoke name="<operation-name>">' in system
    assert "<fn_call>" not in system
    assistant = next(m for m in result if m["role"] == "assistant")
    assert '<invoke name="read">' in assistant["content"]
    assert '<parameter name="filePath">a&lt;1&gt;.py</parameter>' in assistant["content"]
    tool_msg = next(m for m in result if m["content"].startswith("Step result"))
    assert "Step result for step_id=c1:" in tool_msg["content"]


class _FakeResp:
    def __init__(self, lines):
        self.status_code = 200
        self.text = ""
        self._lines = lines

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        pass


def test_json_protocol_stream_retries_short_preamble(monkeypatch):
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    attempts = [
        _FakeResp([
            b'data: {"choices": [{"delta": {"content": "\\u6211\\u5148\\u67e5\\u770b\\u76ee\\u5f55\\u3002\\n\\n"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
        _FakeResp([
            b'data: {"choices": [{"delta": {"content": "{\\"call\\":\\"read\\",\\"arguments\\":{\\"filePath\\":\\"a.txt\\"}}"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
    ]
    seen = []

    def fake_post(*args, **kwargs):
        seen.append(kwargs["json"]["chatInfo"])
        return attempts.pop(0)

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)

    chunks = list(stream_genai_response_with_tools(
        "read a.txt",
        [{"role": "user", "content": "read a.txt"}],
        "chatglm",
        1000,
        cfg,
        allowed_tool_names={"read"},
        protocol="json",
    ))

    assert len(seen) == 2
    assert seen[0] == "read a.txt"
    assert "Output format retry" in seen[1]
    assert '"call"' in seen[1]
    assert any('"name": "read"' in chunk for chunk in chunks)
    assert any('"finish_reason": "tool_calls"' in chunk for chunk in chunks)


def test_json_protocol_stream_does_not_retry_normal_short_answer(monkeypatch):
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    attempts = [
        _FakeResp([
            b'data: {"choices": [{"delta": {"content": "Done."}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
    ]
    seen = []

    def fake_post(*args, **kwargs):
        seen.append(kwargs["json"]["chatInfo"])
        return attempts.pop(0)

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)

    chunks = list(stream_genai_response_with_tools(
        "say done",
        [{"role": "user", "content": "say done"}],
        "chatglm",
        1000,
        cfg,
        allowed_tool_names={"read"},
        protocol="json",
    ))

    assert len(seen) == 1
    assert any('"content": "Done."' in chunk for chunk in chunks)
    assert any('"finish_reason": "stop"' in chunk for chunk in chunks)


def test_extract_invoke_xml_tool_calls():
    content = (
        "\n\n<invoke name=\"shell\">\n"
        "<parameter name=\"command\">sed -n '1400,1710p' /tmp/lec.txt</parameter>\n"
        "<parameter name=\"workdir\">/tmp/demo</parameter>\n"
        "</invoke>"
    )
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"shell"})
    assert remaining is None
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "shell"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {
        "command": "sed -n '1400,1710p' /tmp/lec.txt",
        "workdir": "/tmp/demo",
    }
    assert find_tool_call_open(content) == 2
    assert tool_call_prefix_len("prefix <inv") > 0


def test_extract_json_action_repairs_unescaped_quotes_and_newlines():
    content = '{"call":"write","arguments":{"path":"out.md","content":"He said "hello" and left.\nNext line."}}'
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"write"})
    assert remaining is None
    assert len(tool_calls) == 1
    arguments = json.loads(tool_calls[0]["function"]["arguments"])
    assert arguments == {
        "path": "out.md",
        "content": 'He said "hello" and left.\nNext line.',
    }


def test_action_fenced_parse_multiple_and_mixed_text():
    content = (
        "先说明一下。\n"
        "```action\n"
        '{"call":"read","arguments":{"filePath":"a.py"}}\n'
        "```\n"
        "中间文字\n"
        "```action\n"
        '{"call":"echo","arguments":{"text":"hi"}}\n'
        "```\n"
        "结束"
    )
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"read", "echo"})
    assert [c["function"]["name"] for c in tool_calls] == ["read", "echo"]
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"filePath": "a.py"}
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"text": "hi"}
    assert remaining == "先说明一下。\n中间文字\n结束"


def test_action_fenced_stream_detection_and_holdback():
    from tools.parsing import find_tool_call_open, tool_call_prefix_len

    assert find_tool_call_open('look\n```action\n{"call":"read"}') == 5
    # partial fence must be held back while streaming
    assert tool_call_prefix_len("text ```act") == len("```act")
    assert tool_call_prefix_len("text ```") == len("```")
    assert tool_call_prefix_len("text `") == len("`")


def test_action_fenced_stream_emits_tool_calls_without_template_leak(monkeypatch):
    from provider.genai import stream_genai_response_with_tools
    from tests.test_json_protocol_unit import _FakeResp

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    content_chunks = [
        "我先看一下。\n",
        "```act",
        "ion\n",
        '{"call":"read","arguments":{"filePath":"a.txt"}}',
        "\n```",
    ]
    lines = []
    for piece in content_chunks:
        lines.append(("data: " + json.dumps({"choices": [{"delta": {"content": piece}, "finish_reason": None}]})).encode())
    lines.append(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}')
    lines.append(b"data: [DONE]")
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: _FakeResp(lines))
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    chunks = list(stream_genai_response_with_tools(
        "read a.txt", [{"role": "user", "content": "read a.txt"}], "chatglm", 1000, cfg,
        allowed_tool_names={"read"}, protocol="action",
    ))
    joined = "".join(chunks)
    assert "```action" not in joined
    assert '"name": "read"' in joined
    assert '"finish_reason": "tool_calls"' in joined


def test_action_protocol_few_shot_and_multi_system(monkeypatch):
    from tools.prompts import inject_tool_prompt

    messages = [
        {"role": "system", "content": "First system"},
        {"role": "system", "content": "Second system"},
        {"role": "user", "content": "read"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "read", "arguments": '{"filePath":"a"}'}}],
        },
        {"role": "tool", "tool_call_id": "s1", "content": "data"},
    ]
    result = inject_tool_prompt(messages, TOOLS, protocol="action")
    # leading systems merge cleanly into result[0] with a single protocol injection
    assert "```action" in result[0]["content"] or "action" in result[0]["content"]
    assert "First system" in result[0]["content"]
    assert "Second system" in result[0]["content"]
    assert result[0]["content"].count("You complete tasks") == 1
    # pseudo-history inserted right after merged leading system
    assert result[1]["role"] == "user" and result[2]["role"] == "assistant"
    assert result[2]["content"].startswith("```action")
    assert any("Step result for step_id=s1" in m["content"] for m in result if m["role"] == "user")


def test_action_retry_reminder_changes_nonce_per_attempt(monkeypatch):
    from provider.genai import build_tool_retry_reminder

    first = build_tool_retry_reminder("action", attempt=1)
    second = build_tool_retry_reminder("action", attempt=2)
    assert "Output format retry" in first and "Output format retry" in second
    assert "```action" in first and "```action" in second
    assert "attempt=2" in second and "attempt=2" not in first
    assert "special tags" in second
    # IDs differ across calls
    import re
    assert re.search(r"id=[0-9a-f]{8}", first).group(0) != re.search(r"id=[0-9a-f]{8}", second).group(0)


def test_action_schema_coerces_types():
    schema = {"read": {"type": "object", "properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}}
    content = '```action\n{"call":"read","arguments":{"filePath":"a.txt","limit":"50"}}\n```'
    tool_calls, _ = extract_tool_calls(content, allowed_tool_names={"read"}, tool_schemas=schema)
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"filePath": "a.txt", "limit": 50}


def test_action_fenced_calls_in_anthropic_stream(monkeypatch):
    from tests.test_json_protocol_unit import _FakeResp

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    lines = [
        ("data: " + json.dumps({"choices": [{"delta": {"content": '看目录\n```action\n{"call":"shell","arguments":{"command":"ls"}}\n```'}, "finish_reason": None}]})).encode(),
        b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
        b"data: [DONE]",
    ]
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: _FakeResp(lines))
    from provider.anthropic import stream_genai_as_anthropic
    from types import SimpleNamespace
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    chunks = list(stream_genai_as_anthropic(
        [{"role": "user", "content": "ls"}], "chatglm", 1000, "tok", cfg,
        allowed_tool_names={"shell"}, upstream_options={},
    ))
    joined = "\n".join(chunks)
    assert "```action" not in joined
    assert '"name":"shell"' in joined or '"name": "shell"' in joined
    assert '"stop_reason":"tool_use"' in joined


def test_action_stream_retries_use_new_nonce_and_second_attempt_hint(monkeypatch):
    from tests.test_json_protocol_unit import _FakeResp

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "2")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    attempts = [
        _FakeResp([
            ("data: " + json.dumps({"choices": [{"delta": {"content": "\u6211\u5148\u67e5\u770b\u3002\n\n"}, "finish_reason": None}]})).encode(),
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
        ]),
        _FakeResp([
            ("data: " + json.dumps({"choices": [{"delta": {"content": "\u6211\u5148\u67e5\u770b\u3002\n\n"}, "finish_reason": None}]})).encode(),
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
        ]),
        _FakeResp([
            ("data: " + json.dumps({"choices": [{"delta": {"content": '```action\n{"call":"read","arguments":{"filePath":"a.txt"}}\n```'}, "finish_reason": None}]})).encode(),
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
        ]),
    ]
    seen = []
    def fake_post(*a, **kw):
        seen.append(kw["json"]["chatInfo"])
        return attempts.pop(0)
    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    chunks = list(stream_genai_response_with_tools(
        "read a.txt", [{"role": "user", "content": "read a.txt"}], "chatglm", 1000, cfg,
        allowed_tool_names={"read"}, protocol="action",
    ))
    assert len(seen) == 3
    assert "special tags" not in seen[1]
    assert "special tags" in seen[2]
    import re
    id1 = re.search(r"id=([0-9a-f]{8})", seen[1]).group(1)
    id2 = re.search(r"id=([0-9a-f]{8})", seen[2]).group(1)
    assert id1 != id2
    assert any('"name": "read"' in c for c in chunks)


def test_action_schema_coercion_in_anthropic_and_responses(monkeypatch):
    from tools.parsing import extract_tool_calls
    # anthropic provider streaming coercion
    from provider.anthropic import stream_genai_as_anthropic
    from types import SimpleNamespace

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    lines = [
        ("data: " + json.dumps({"choices": [{"delta": {"content": '```action\n{"call":"read","arguments":{"filePath":"a.txt","limit":"42"}}\n```'}, "finish_reason": None}]})).encode(),
        b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
        b"data: [DONE]",
    ]
    import tests.test_json_protocol_unit as self_mod
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: _FakeResp(lines))
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    events = list(stream_genai_as_anthropic(
        [{"role": "user", "content": "read"}], "chatglm", 1000, "tok", cfg,
        allowed_tool_names={"read"},
        tool_schemas={"read": {"type": "object", "properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}},
    ))
    partial = None
    for chunk in events:
        for line in chunk.splitlines():
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                delta = payload.get("delta") or {}
                if delta.get("type") == "input_json_delta":
                    partial = delta.get("partial_json")
    assert json.loads(partial) == {"filePath": "a.txt", "limit": 42}

    # responses provider streaming coercion
    from provider.responses import stream_genai_as_responses
    events2 = list(stream_genai_as_responses(
        [{"role": "user", "content": "read"}], "chatglm", 1000, cfg,
        allowed_tool_names={"read"},
        tool_schemas={"read": {"type": "object", "properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}},
    ))
    arguments = None
    for chunk in events2:
        for line in chunk.splitlines():
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                if payload.get("type") == "response.function_call_arguments.done":
                    arguments = payload.get("arguments")
    assert json.loads(arguments) == {"filePath": "a.txt", "limit": 42}


def test_action_schema_coercion_via_anthropic_and_responses_routes(monkeypatch):
    from app import create_app
    from config import Config as AppConfig
    from types import SimpleNamespace

    class FakeResp:
        status_code = 200
        text = ""
        def iter_lines(self):
            yield ("data: " + json.dumps({"choices": [{"delta": {"content": '```action\n{"call":"read","arguments":{"filePath":"a.txt","limit":"7"}}\n```'}, "finish_reason": None}]})).encode()
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"
        def close(self):
            pass

    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda model, token: "xinference")
    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: FakeResp())
    tm = SimpleNamespace(get_token=lambda: "token", force_refresh=lambda: None)
    client = create_app(AppConfig(token_manager=tm, port=0, api_key=None, debug=False, api_format="both")).test_client()

    anthropic = client.post("/v1/messages", json={
        "model": "chatglm", "stream": False, "max_tokens": 100,
        "tools": [{"name": "read", "description": "Read", "input_schema": {"type": "object", "properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}}],
        "messages": [{"role": "user", "content": "read"}],
    })
    assert anthropic.status_code == 200
    body = anthropic.get_json()
    tool = next(b for b in body["content"] if b["type"] == "tool_use")
    assert tool["input"] == {"filePath": "a.txt", "limit": 7}

    responses = client.post("/v1/responses", json={
        "model": "chatglm", "stream": False, "input": "read",
        "tools": [{"type": "function", "name": "read", "description": "Read", "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}}],
    })
    assert responses.status_code == 200
    output = responses.get_json()["output"]
    fc = next(item for item in output if item["type"] == "function_call")
    assert json.loads(fc["arguments"]) == {"filePath": "a.txt", "limit": 7}


OPENCODE_SYSTEM = """\
You are an AI agent running in OpenCode, a coding agent harness. Help the user accomplish their goals using the tools you have available.

# Harness
- Run independent tool calls in parallel.
- Prefer dedicated tools over shell commands.

# Communication
- Use clear file paths when referring to files.

# Working in codebases
- Keep changes consistent with the surrounding code.

# Your Model
- Name: DeepSeek-V4.1-Flash
- Provider ID: genai
- Model ID: deepseek-pro
# Code Mode

The tools listed below cannot be called directly: they only work as JavaScript inside the `execute` tool.

Skills provide specialized instructions and workflows for specific tasks.
<available_skills>
  <skill>
    <id>foo</id>
    <name>Foo</name>
    <description>Long skill description.</description>
  </skill>
</available_skills>
"""


def test_deepseek_system_sanitization_removes_triggers_and_preserves_other_models():
    from tools.prompts import sanitize_system_prompt_for_model

    sanitized = sanitize_system_prompt_for_model(OPENCODE_SYSTEM, "deepseek-pro")
    assert sanitized.startswith("You are a helpful AI assistant.")
    assert "OpenCode" not in sanitized
    assert "# Harness" not in sanitized
    assert "# Code Mode" not in sanitized
    assert "available_skills" not in sanitized
    assert "Available skills" not in sanitized
    assert "# Communication" in sanitized
    assert "# Working in codebases" in sanitized
    assert "# Your Model" in sanitized

    # 默认对四大免费 xinference 模型均启用精简系统提示词（降低原生工具触发并节省缓存前缀）。
    for model in ("chatglm", "qwen-instruct", "kimi-k3"):
        sanitized_m = sanitize_system_prompt_for_model(OPENCODE_SYSTEM, model)
        assert sanitized_m.startswith("You are a helpful AI assistant.")
        assert "OpenCode" not in sanitized_m
        assert "# Harness" not in sanitized_m
        assert "<available_skills>" not in sanitized_m

    # env 可关闭
    import os
    os.environ["GENAI_SYSTEM_SANITIZE_MODELS"] = ""
    try:
        assert sanitize_system_prompt_for_model(OPENCODE_SYSTEM, "deepseek-pro") == OPENCODE_SYSTEM
    finally:
        os.environ.pop("GENAI_SYSTEM_SANITIZE_MODELS", None)


def test_inject_tool_prompt_deepseek_sanitizes_system_and_drops_fewshot(monkeypatch):
    from tools.prompts import (
        ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR,
        ACTION_TAIL_ANCHOR,
    )

    result = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="deepseek-pro",
    )
    system = result[0]["content"]
    assert "OpenCode" not in system
    assert "# Harness" not in system
    assert "available_skills" not in system
    assert '```action' in system
    assert "@call" in system
    assert "Action:" in system
    # deepseek-pro 默认开启固定 1-Pos/1-Neg 平衡 few-shot（6 条消息），且前缀固定不伤缓存
    assert result[1]["role"] == "user"
    assert "```action" in result[2]["content"]
    assert result[2]["content"].startswith("Action:")
    assert result[-1] == {"role": "user", "content": "inspect" + ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR}

    # 可通过 GENAI_ACTION_FEW_SHOT_MODELS=off 关闭
    monkeypatch.setenv("GENAI_ACTION_FEW_SHOT_MODELS", "off")
    result_off = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="deepseek-pro",
    )
    assert result_off[1] == {"role": "user", "content": "inspect" + ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR}
    monkeypatch.delenv("GENAI_ACTION_FEW_SHOT_MODELS", raising=False)

    # chatglm 同样默认启用 heredoc + landing pad + 1-Pos/1-Neg few-shot
    chatglm = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="chatglm",
    )
    assert "OpenCode" not in chatglm[0]["content"]
    assert "@call" in chatglm[0]["content"]
    assert chatglm[1]["role"] == "user"
    assert chatglm[-1] == {"role": "user", "content": "inspect" + ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR}

    # qwen-instruct 保持 L1 JSON-in-action，不启用 heredoc / landing pad / few-shot
    qwen = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="qwen-instruct",
    )
    assert "OpenCode" not in qwen[0]["content"]
    assert '```action' in qwen[0]["content"]
    assert "@call" not in qwen[0]["content"]
    assert qwen[1] == {"role": "user", "content": "inspect" + ACTION_TAIL_ANCHOR}


def test_retry_rewrites_system_to_minimal_protocol_prompt(monkeypatch):
    from provider.genai import iter_genai_stream

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setenv("GENAI_TOOL_PROTOCOL", "action")
    monkeypatch.setenv("GENAI_RETRY_REWRITE_SYSTEM", "1")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    class FakeResp:
        status_code = 200
        text = ""
        def __init__(self, lines):
            self._lines = lines
        def iter_lines(self):
            return iter(self._lines)
        def close(self):
            pass

    attempts = [
        FakeResp([b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}', b"data: [DONE]"]),
        FakeResp([
            b'data: {"choices": [{"delta": {"content": "```action\\n{\\"call\\":\\"read\\",\\"arguments\\":{\\"filePath\\":\\"a\\"}}\\n```"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
    ]
    seen_systems = []

    def fake_post(*args, **kwargs):
        payload = kwargs["json"]
        seen_systems.append(payload["messages"][0]["content"])
        return attempts.pop(0)

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    messages = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="chatglm",
    )
    from provider.genai import split_history_messages
    history = split_history_messages(messages)
    events = list(iter_genai_stream(
        "inspect", history, "chatglm", 500, cfg, tool_retries=1, protocol="action",
    ))
    assert len(seen_systems) == 2
    # first attempt keeps the fuller system; retry collapses to minimal protocol prompt
    assert "# Communication" in seen_systems[0]
    assert seen_systems[1].startswith("You are a helpful AI assistant.")
    assert "# Communication" not in seen_systems[1]
    assert "All operations in this environment are executed exclusively" in seen_systems[1]
    assert "You complete tasks by invoking operations" in seen_systems[1]
    assert any(e["type"] == "delta" and e.get("content") for e in events)


def test_retry_preserves_prefix_cache_by_default(monkeypatch):
    """默认重试只追加 chatInfo 提醒，不改写 system，避免打断上游 Prefix Cache。"""
    from provider.genai import iter_genai_stream

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "1")
    monkeypatch.setenv("GENAI_TOOL_PROTOCOL", "action")
    monkeypatch.delenv("GENAI_RETRY_REWRITE_SYSTEM", raising=False)
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")

    class FakeResp:
        status_code = 200
        text = ""
        def __init__(self, lines):
            self._lines = lines
        def iter_lines(self):
            return iter(self._lines)
        def close(self):
            pass

    attempts = [
        FakeResp([b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}', b"data: [DONE]"]),
        FakeResp([
            b'data: {"choices": [{"delta": {"content": "```action\\n{\\"call\\":\\"read\\",\\"arguments\\":{\\"filePath\\":\\"a\\"}}\\n```"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ]),
    ]
    seen_systems = []
    seen_chat_infos = []

    def fake_post(*args, **kwargs):
        payload = kwargs["json"]
        seen_systems.append(payload["messages"][0]["content"])
        seen_chat_infos.append(payload["chatInfo"])
        return attempts.pop(0)

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    messages = inject_tool_prompt(
        [{"role": "system", "content": OPENCODE_SYSTEM}, {"role": "user", "content": "inspect"}],
        TOOLS,
        protocol="action",
        model="chatglm",
    )
    from provider.genai import split_history_messages
    history = split_history_messages(messages)
    events = list(iter_genai_stream(
        "inspect", history, "chatglm", 500, cfg, tool_retries=1, protocol="action",
    ))
    assert len(seen_systems) == 2
    assert seen_systems[0] == seen_systems[1]
    assert "# Communication" in seen_systems[1]
    assert "Output format retry" in seen_chat_infos[1]
    assert any(e["type"] == "delta" and e.get("content") for e in events)


def test_upstream_usage_merges_cached_tokens_across_frames(monkeypatch, caplog):
    """中间帧不含 prompt_tokens_details 时，不应抹掉首帧的 cached_tokens。"""
    from provider.genai import iter_genai_stream

    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    monkeypatch.setattr("provider.genai.model_registry.get_model_info", lambda *a, **kw: None)

    class FakeResp:
        status_code = 200
        text = ""
        def iter_lines(self):
            return iter([
                json.dumps({
                    "choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                    "usage": {
                        "prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 64, "created_cache_tokens": 36},
                    },
                }, ensure_ascii=False).encode(),
                json.dumps({
                    "choices": [{"delta": {"content": "OK"}, "finish_reason": None}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101},
                }, ensure_ascii=False).encode(),
                json.dumps({
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
                }, ensure_ascii=False).encode(),
                json.dumps({
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102,
                        "prompt_tokens_details": {"cached_tokens": 64, "created_cache_tokens": 36},
                    },
                }, ensure_ascii=False).encode(),
                b"data: [DONE]",
            ])
        def close(self):
            pass

    monkeypatch.setattr("provider.genai.requests.post", lambda *a, **kw: FakeResp())
    tm = SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: "tok2")
    cfg = Config(token_manager=tm, port=31100, api_key=None, debug=False)
    import logging
    with caplog.at_level(logging.INFO, logger="provider.genai"):
        events = list(iter_genai_stream("hi", [], "qwen-instruct", 100, cfg))
    assert events[-1]["type"] == "done"
    assert events[-1]["finish_reason"] == "stop"
    assert events[-1]["upstream_usage"]["prompt_tokens_details"]["cached_tokens"] == 64
    assert any("cached_tokens=64" in rec.message for rec in caplog.records)


def test_schema_type_preserves_short_enum_and_dynamic_action_examples():
    from tools.prompts import _format_schema_type, inject_tool_prompt, sanitize_system_prompt_for_model

    assert _format_schema_type({"type": "string", "enum": ["use_default", "require_escalated"]}) == (
        '"use_default"|"require_escalated"'
    )
    assert _format_schema_type({"type": "string", "enum": [f"v{i}" for i in range(8)]}) == "string"

    agy_sys = (
        "<identity>\nYou are Antigravity, a powerful agentic AI assistant.\n</identity>\n"
        "<guidelines>\nFollow user rules.\n</guidelines>\n"
        "<subagents>\nSubagent docs\n</subagents>\n"
        "<skills>\nSkill list\n</skills>\n"
        "<slash_commands>\n/plan\n</slash_commands>\n"
        "<messaging>\nMsg docs\n</messaging>\n"
    )
    sanitized = sanitize_system_prompt_for_model(agy_sys, "deepseek-pro")
    assert sanitized.startswith("You are a helpful AI assistant.")
    assert "Antigravity" not in sanitized
    assert "<subagents>" not in sanitized
    assert "<skills>" not in sanitized
    assert "<slash_commands>" not in sanitized
    assert "<messaging>" not in sanitized
    assert "<guidelines>" in sanitized

    agy_tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents.",
            "parameters": {"type": "object", "properties": {"Path": {"type": "string"}}, "required": ["Path"]},
        },
    }]
    injected = inject_tool_prompt(
        [{"role": "system", "content": agy_sys}, {"role": "user", "content": "hi"}],
        agy_tools,
        protocol="action",
        model="qwen-instruct",
    )
    sys_out = injected[0]["content"]
    assert "use ONLY exact names from this list" in sys_out
    assert '"call":"read_file"' in sys_out
    assert '"call":"read"' not in sys_out


def test_strip_unparsed_action_fence_only_strips_outer_fence():
    from tools.parsing import strip_unparsed_action_fence

    raw = '```action\n{"call": "list_directory", "arguments": {"path": "/x"}}\n```\n'
    cleaned = strip_unparsed_action_fence(raw)
    assert "```action" not in cleaned
    assert not cleaned.endswith("```")
    assert '{"call": "list_directory", "arguments": {"path": "/x"}}' in cleaned
