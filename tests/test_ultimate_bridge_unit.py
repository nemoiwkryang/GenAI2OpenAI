"""Comprehensive unit tests for the Ultimate Combo (A1) bridge upgrade (Components 1–5)."""

import json
from types import SimpleNamespace

from app import create_app
from config import Config
from provider import anthropic as panthropic
from provider import format_rescue
from provider import genai as pgenai
from provider import preamble_judge
from provider import responses as presponses
from provider.features import prepare_request
from tools import parsing as tparse
from tools import prompts as tp


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write file contents",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "TodoWrite",
            "description": "Update task list",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {"type": "array"},
                    "meta": {"type": "object"},
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp__node_repl__js",
            "description": "Evaluate JavaScript",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "code": {"type": "string"},
                    "scale": {"type": "number"},
                },
                "required": ["code"],
            },
        },
    },
]

TOOL_SCHEMAS = {
    t["function"]["name"]: t["function"]["parameters"] for t in SAMPLE_TOOLS
}

BANNED_PINK_ELEPHANT_TOKENS = (
    "DSML",
    "fn_call",
    "fn_*",
    "<fn_",
    "<invoke",
    "<tool_call",
    "<system-reminder",
    "<|open|>",
    "<|DSML",
    "<｜DSML",
)


class _DummyResp:
    def __init__(self, lines, status_code=200):
        self.status_code = status_code
        self.text = ""
        self._lines = lines

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            if decode_unicode and isinstance(line, bytes):
                yield line.decode("utf-8")
            elif not decode_unicode and isinstance(line, str):
                yield line.encode("utf-8")
            else:
                yield line

    def close(self):
        pass


def _real_jwt_config():
    tm = SimpleNamespace(
        get_token=lambda: "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0ZXN0In0.sig_real_len",
        force_refresh=lambda: None,
    )
    return Config(token_manager=tm, port=31100, api_key=None, debug=False)


# ---------------------------------------------------------------------------
# Component 1: Templates, Kimi-k3 Routing, Feature Gates & Balanced Few-Shot
# ---------------------------------------------------------------------------


def test_component1_zero_pink_elephant_audit():
    templates = {
        "ACTION_TOOL_SYSTEM_PROMPT": tp.ACTION_TOOL_SYSTEM_PROMPT,
        "ACTION_LANDING_PAD_SYSTEM_PROMPT": tp.ACTION_LANDING_PAD_SYSTEM_PROMPT,
        "ACTION_HEREDOC_SYSTEM_PROMPT": tp.ACTION_HEREDOC_SYSTEM_PROMPT,
        "ACTION_HEREDOC_LANDING_PAD_SYSTEM_PROMPT": tp.ACTION_HEREDOC_LANDING_PAD_SYSTEM_PROMPT,
        "ACTION_TAIL_ANCHOR": tp.ACTION_TAIL_ANCHOR,
        "ACTION_LANDING_PAD_TAIL_ANCHOR": tp.ACTION_LANDING_PAD_TAIL_ANCHOR,
        "ACTION_HEREDOC_TAIL_ANCHOR": tp.ACTION_HEREDOC_TAIL_ANCHOR,
        "ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR": tp.ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR,
    }
    for attempt in (1, 2):
        for after_empty in (False, True):
            for h in (False, True):
                for lp in (False, True):
                    key = f"retry(a={attempt},e={after_empty},h={h},lp={lp})"
                    templates[key] = tp.build_tool_retry_reminder(
                        "action",
                        attempt=attempt,
                        after_reasoning_empty=after_empty,
                        use_heredoc=h,
                        use_landing_pad=lp,
                    )

    for name, text in templates.items():
        for banned in BANNED_PINK_ELEPHANT_TOKENS:
            assert banned.lower() not in text.lower(), f"Pink-elephant token {banned!r} leaked into {name}"


def test_component1_model_routing_feature_gates_and_balanced_few_shot(monkeypatch):
    for var in (
        "GENAI_TOOL_PROTOCOL",
        "GENAI_ACTION_TOOL_MODELS",
        "GENAI_ACTION_HEREDOC_MODELS",
        "GENAI_ACTION_LANDING_PAD_MODELS",
        "GENAI_ACTION_FEW_SHOT_MODELS",
    ):
        monkeypatch.delenv(var, raising=False)

    # All 4 free models route to action
    for m in ("chatglm", "deepseek-pro", "qwen-instruct", "Kimi-k3"):
        assert tp.select_tool_protocol(m) == "action"

    # Thinking models enable heredoc + landing pad + balanced few-shot
    for m in ("deepseek-pro", "chatglm", "Kimi-k3"):
        assert tp.model_uses_action_heredoc(m) is True
        assert tp.model_uses_action_landing_pad(m) is True
        assert tp.model_needs_action_few_shot(m) is True

    # qwen-instruct stays on L1 JSON-in-action with all 3 gates OFF
    assert tp.model_uses_action_heredoc("qwen-instruct") is False
    assert tp.model_uses_action_landing_pad("qwen-instruct") is False
    assert tp.model_needs_action_few_shot("qwen-instruct") is False

    # Balanced 1-Pos/1-Neg few-shot structure and determinism
    fs_a = tp.build_action_few_shot(SAMPLE_TOOLS, use_heredoc=True, use_landing_pad=True)
    fs_b = tp.build_action_few_shot(list(reversed(SAMPLE_TOOLS)), use_heredoc=True, use_landing_pad=True)
    assert fs_a == fs_b
    assert len(fs_a) == 6
    assert fs_a[1]["content"].startswith("Action:")
    assert "@call Bash" in fs_a[1]["content"]
    assert "<<<RAW" in fs_a[1]["content"]
    assert "Step result for step_id=call_demo_1:" in fs_a[2]["content"]
    # Negative turn has NO Action: and NO ```action
    assert "Action:" not in fs_a[5]["content"]
    assert "```action" not in fs_a[5]["content"]

    # Historical assistant tool calls use Action: + heredoc for thinking models
    hist_msgs = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "Checking directory",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"echo \\"hi\\""}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "hi"},
        {"role": "user", "content": "next"},
    ]
    out_kimi = tp.inject_tool_prompt(hist_msgs, SAMPLE_TOOLS, protocol="action", model="Kimi-k3")
    hist_assistant = next(m for m in out_kimi if m["role"] == "assistant" and "Checking directory" in m["content"])
    assert hist_assistant["content"].startswith("Action: Checking directory\n```action\n@call Bash")
    assert "<<<RAW\necho \"hi\"\nRAW>>>" in hist_assistant["content"]

    # Env disable switches work cleanly
    monkeypatch.setenv("GENAI_ACTION_HEREDOC_MODELS", "off")
    monkeypatch.setenv("GENAI_ACTION_LANDING_PAD_MODELS", "none")
    monkeypatch.setenv("GENAI_ACTION_FEW_SHOT_MODELS", "0")
    assert tp.model_uses_action_heredoc("deepseek-pro") is False
    assert tp.model_uses_action_landing_pad("deepseek-pro") is False
    assert tp.model_needs_action_few_shot("deepseek-pro") is False


# ---------------------------------------------------------------------------
# Component 2: Mid-Conversation role="system" Prefix-Cache & Duplication Fix
# ---------------------------------------------------------------------------


def test_component2_trailing_mid_conversation_system_no_dup_no_anchor_leak():
    messages = [
        {"role": "system", "content": "System A"},
        {"role": "system", "content": "System B"},
        {"role": "user", "content": "Turn 1 user"},
        {"role": "assistant", "content": "Turn 1 assistant"},
        {"role": "user", "content": "Turn 2 user"},
        {"role": "system", "content": "Mid-convo trailing reminder"},
    ]

    injected = tp.inject_tool_prompt(messages, SAMPLE_TOOLS, protocol="action", model="deepseek-pro")
    prepared, _opts = prepare_request(injected, "deepseek-pro", None, {}, "chat")
    chat_info = pgenai.convert_messages_to_genai_format(prepared)
    history = pgenai.split_history_messages(prepared)

    # (a) Leading systems merged cleanly into history[0]
    assert history[0]["role"] == "system"
    assert "System A" in history[0]["content"]
    assert "System B" in history[0]["content"]
    assert all(m["role"] != "system" for m in history[1:])

    # (b) Trailing mid-conversation system becomes final user -> chatInfo with tail anchor
    assert chat_info.startswith("<system-update>\nMid-convo trailing reminder\n</system-update>")
    assert chat_info.endswith(tp.ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR)

    # (c) Turn 2 user is in history ONCE, with NO tail anchor leaked!
    turn2_in_hist = [m for m in history if "Turn 2 user" in tp.flatten_message_content(m.get("content", ""))]
    assert len(turn2_in_hist) == 1
    assert turn2_in_hist[0] == {"role": "user", "content": "Turn 2 user"}
    assert "Turn 2 user" not in chat_info
    assert all(
        "[Response format:" not in tp.flatten_message_content(m.get("content", ""))
        for m in history
    )

    # (d) Responses _split_chat_info handles trailing mid-conversation system identically
    resp_ci, resp_hist = presponses._split_chat_info(prepared)
    assert resp_ci == chat_info
    assert resp_hist == history

    # (e) Prefix-Cache invariance: appending another turn preserves exact history prefix
    next_turn = messages + [
        {"role": "assistant", "content": "Got reminder."},
        {"role": "user", "content": "Turn 3 user"},
    ]
    next_injected = tp.inject_tool_prompt(next_turn, SAMPLE_TOOLS, protocol="action", model="deepseek-pro")
    next_history = pgenai.split_history_messages(next_injected)
    assert next_history[: len(history)] == history
    assert next_history[len(history)] == {
        "role": "user",
        "content": "<system-update>\nMid-convo trailing reminder\n</system-update>",
    }


def test_component2_anthropic_stream_coerces_trailing_mid_system(monkeypatch):
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    seen = []

    def fake_post(*_a, **kw):
        seen.append(kw["json"])
        return _DummyResp([
            b'data: {"choices": [{"delta": {"content": "OK"}, "finish_reason": null}]}',
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ])

    monkeypatch.setattr("provider.genai.requests.post", fake_post)
    msgs = [
        {"role": "system", "content": "Lead 1"},
        {"role": "system", "content": "Lead 2"},
        {"role": "user", "content": "U1"},
        {"role": "system", "content": "Trailing sys"},
    ]
    list(panthropic.stream_genai_as_anthropic(msgs, "qwen-instruct", 100, "tok", _real_jwt_config()))
    assert len(seen) == 1
    assert seen[0]["chatInfo"] == "<system-update>\nTrailing sys\n</system-update>"
    assert seen[0]["messages"] == [
        {"role": "system", "content": "Lead 1\n\nLead 2"},
        {"role": "user", "content": "U1"},
    ]


# ---------------------------------------------------------------------------
# Component 3: Full Heredoc Parser + 3 Surgical Parser Hardening Fixes
# ---------------------------------------------------------------------------


def test_component3_heredoc_inner_backticks_parallel_and_coercion():
    inner_md = (
        "# Example\n"
        "```python\n"
        "def hi():\n"
        "    print('hello \"world\"')\n"
        "```\n"
        "@call FakeToolInsideRaw\n"
        "Done."
    )
    reply = (
        "Action: Write file with markdown fences and run parallel check.\n"
        "```action\n"
        "@call Write\n"
        "@arg file_path: /tmp/doc.md\n"
        "@arg overwrite: true\n"
        "@arg content:\n"
        "<<<RAW\n"
        f"{inner_md}\n"
        "RAW>>>\n"
        "@call Bash\n"
        "@arg timeout: 30\n"
        "@arg command: <<<RAW\n"
        'python3 -c "print(\'ok\')"\n'
        "RAW>>>\n"
        "```\n"
        "```action\n"
        "@call TodoWrite\n"
        '@arg todos: [{"content": "Step 1", "status": "in_progress"}]\n'
        '@arg meta: {"priority": 1}\n'
        "```\n"
        "```action\n"
        "@call mcp__node_repl__js\n"
        "@arg title: true\n"
        "@arg scale: 2.5\n"
        "@arg code:\n"
        "<<<RAW\n"
        'const x = "```js\\n1+1\\n```";\nconsole.log(x);\n'
        "RAW>>>\n"
        "```"
    )
    allowed = {"Write", "Bash", "TodoWrite", "mcp__node_repl__js"}
    calls, rem = tparse.extract_tool_calls(
        reply, allowed_tool_names=allowed, tool_schemas=TOOL_SCHEMAS, require_marker=True
    )
    assert calls is not None and len(calls) == 4
    assert [c["function"]["name"] for c in calls] == ["Write", "Bash", "TodoWrite", "mcp__node_repl__js"]

    write_args = json.loads(calls[0]["function"]["arguments"])
    assert write_args["file_path"] == "/tmp/doc.md"
    assert write_args["overwrite"] is True
    assert write_args["content"] == inner_md

    bash_args = json.loads(calls[1]["function"]["arguments"])
    assert bash_args["timeout"] == 30
    assert bash_args["command"] == 'python3 -c "print(\'ok\')"'

    todo_args = json.loads(calls[2]["function"]["arguments"])
    assert todo_args["todos"] == [{"content": "Step 1", "status": "in_progress"}]
    assert todo_args["meta"] == {"priority": 1}

    js_args = json.loads(calls[3]["function"]["arguments"])
    # String schema field "title" must stay string even when value is "true"
    assert js_args["title"] == "true"
    assert js_args["scale"] == 2.5
    assert 'const x = "```js\\n1+1\\n```";' in js_args["code"]
    assert rem == "Action: Write file with markdown fences and run parallel check."

    # Without schema: `{`/`[` single-line values parse safely, plain strings remain untouched
    no_schema_reply = (
        "```action\n"
        "@call TodoWrite\n"
        '@arg todos: [{"id": 1}]\n'
        "@arg note: plain text 123\n"
        "```"
    )
    calls_ns, _ = tparse.extract_tool_calls(no_schema_reply, allowed_tool_names={"TodoWrite"}, require_marker=True)
    assert json.loads(calls_ns[0]["function"]["arguments"]) == {"todos": [{"id": 1}], "note": "plain text 123"}

    # Truncated EOF without RAW>>> still recovers gracefully
    trunc = "```action\n@call Bash\n@arg command:\n<<<RAW\necho ok"
    calls_tr, _ = tparse.extract_tool_calls(trunc, allowed_tool_names={"Bash"}, require_marker=True)
    assert json.loads(calls_tr[0]["function"]["arguments"]) == {"command": "echo ok"}


def test_component3_surgical_hardening_fixes():
    # 1a) Extra trailing 1-2 '}' between JSON end and closing ``` must not leak
    extra_brace = (
        "Action: Check session.\n"
        "```action\n"
        '{"call":"Bash","arguments":{"command":"techpie_session.py --check"}}}\n'
        "```\n"
        "<(system appeared to have ended early - continuing)>"
    )
    calls, rem = tparse.extract_tool_calls(extra_brace, allowed_tool_names={"Bash"}, require_marker=True)
    assert calls and calls[0]["function"]["name"] == "Bash"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "techpie_session.py --check"}
    assert rem == "Action: Check session."
    assert "}" not in (rem or "")
    assert "system appeared to have ended early" not in (rem or "")

    # 1b) GLM EOS hallucination stripped in assistant history sanitization too
    hist_cleaned = tp.sanitize_assistant_history_text(
        "Done checking.\n<(system appeared to have ended early - continuing)>",
        has_tool_calls=False,
    )
    assert hist_cleaned == "Done checking."

    # 2) Malformed payload recovery for code / script / expression / source keys (+ extra '}')
    for key in ("code", "script", "expression", "source"):
        raw = (
            "```action\n"
            '{"call":"mcp__node_repl__js","arguments":{"title":"Check","'
            + key
            + '":"const u = "https://piazza.com"; console.log(u);"}}}\n'
            "```"
        )
        c, r = tparse.extract_tool_calls(raw, allowed_tool_names={"mcp__node_repl__js"}, require_marker=True)
        assert c and c[0]["function"]["name"] == "mcp__node_repl__js"
        args = json.loads(c[0]["function"]["arguments"])
        assert args["title"] == "Check"
        assert args[key] == 'const u = "https://piazza.com"; console.log(u);'
        assert r is None

    # 3) Narrow <fn_<allowed_tool>>{...}</fn_<allowed_tool>> strictly gated on allowed_tool_names
    fn_named = (
        'Checking Piazza.\n'
        '<fn_mcp__node_repl__js>{"title":"Piazza","code":"console.log(1)"}</fn_mcp__node_repl__js>'
    )
    assert tparse.find_tool_call_open(fn_named, allowed_tool_names={"mcp__node_repl__js"}) >= 0
    assert tparse.find_tool_call_open(fn_named, allowed_tool_names={"Bash"}) == -1
    assert tparse.find_tool_call_open(fn_named, allowed_tool_names=None) == -1
    assert tparse.tool_call_prefix_len("Checking <fn_mcp__node_") > 0

    calls_ok, rem_ok = tparse.extract_tool_calls(
        fn_named, allowed_tool_names={"mcp__node_repl__js"}, require_marker=True
    )
    assert calls_ok and calls_ok[0]["function"]["name"] == "mcp__node_repl__js"
    assert json.loads(calls_ok[0]["function"]["arguments"]) == {"title": "Piazza", "code": "console.log(1)"}
    assert rem_ok == "Checking Piazza."

    calls_disallowed, _ = tparse.extract_tool_calls(
        fn_named, allowed_tool_names={"Bash"}, require_marker=True
    )
    assert calls_disallowed is None
    calls_none_allowed, _ = tparse.extract_tool_calls(
        fn_named, allowed_tool_names=None, require_marker=True
    )
    assert calls_none_allowed is None


# ---------------------------------------------------------------------------
# Component 4: L4 Surgical 2-Hop Format Rescue
# ---------------------------------------------------------------------------


def test_component4_l4_syntax_gate_and_rescue_unit(monkeypatch):
    # Gate: positive cases
    assert format_rescue.looks_like_attempted_tool_syntax("```action\nbroken\n```") is True
    assert format_rescue.looks_like_attempted_tool_syntax("@call Bash\n@arg cmd: ls", {"Bash"}) is True
    assert format_rescue.looks_like_attempted_tool_syntax("<fn_Bash>broken") is True
    assert format_rescue.looks_like_attempted_tool_syntax('<invoke name="Bash">broken') is True
    assert format_rescue.looks_like_attempted_tool_syntax("<tool_call>broken") is True
    assert format_rescue.looks_like_attempted_tool_syntax("<|open|>call tool=Bash") is True
    assert format_rescue.looks_like_attempted_tool_syntax("<｜DSML｜invoke>broken") is True
    assert format_rescue.looks_like_attempted_tool_syntax('{"call": "Bash", broken') is True
    assert format_rescue.looks_like_attempted_tool_syntax('{"name": "Bash", "arguments": broken') is True

    # Gate: negative cases (MUST NEVER trigger on plain text / planning prose / normal code blocks)
    assert format_rescue.looks_like_attempted_tool_syntax("All tests passed and the build is green.") is False
    assert format_rescue.looks_like_attempted_tool_syntax("Plan:\n1. Inspect main.py\n2. Edit config") is False
    assert format_rescue.looks_like_attempted_tool_syntax("```python\nprint('hello')\n```") is False
    assert format_rescue.looks_like_attempted_tool_syntax('{"name": "Alice", "age": 30}') is False

    cfg = _real_jwt_config()
    broken_draft = '```action\ncall => Bash :: command => ls -la\n```'

    # Positive rescue via mocked qwen-instruct SSE
    seen_payloads = []

    def fake_post(*_a, **kw):
        seen_payloads.append(kw["json"])
        return _DummyResp([
            'data: {"choices": [{"delta": {"content": "```action\\n{\\"call\\":\\"Bash\\",\\"arguments\\":{\\"command\\":\\"ls -la\\"}}\\n```"}}]}',
            "data: [DONE]",
        ])

    monkeypatch.setattr(format_rescue.requests, "post", fake_post)
    rescued = format_rescue.rescue_malformed_tool_calls(
        broken_draft, {"Bash"}, tool_schemas=TOOL_SCHEMAS, config=cfg
    )
    assert rescued and len(rescued) == 1
    assert rescued[0]["function"]["name"] == "Bash"
    assert json.loads(rescued[0]["function"]["arguments"]) == {"command": "ls -la"}
    assert seen_payloads[0]["aiType"] == "qwen-instruct"
    assert seen_payloads[0]["thinking"] is False
    assert seen_payloads[0]["netGo"] is False
    assert seen_payloads[0]["maxToken"] == 2048

    # Fail-open on NONE
    monkeypatch.setattr(
        format_rescue.requests,
        "post",
        lambda *_a, **_kw: _DummyResp(['data: {"choices": [{"delta": {"content": "NONE"}}]}', "data: [DONE]"]),
    )
    assert format_rescue.rescue_malformed_tool_calls(broken_draft, {"Bash"}, config=cfg) is None

    # Fail-open on exception/timeout
    def boom(*_a, **_kw):
        raise RuntimeError("timeout")

    monkeypatch.setattr(format_rescue.requests, "post", boom)
    assert format_rescue.rescue_malformed_tool_calls(broken_draft, {"Bash"}, config=cfg) is None

    # Fail-open when disabled via env
    monkeypatch.setenv("GENAI_FORMAT_RESCUE_MODE", "off")
    called = []
    monkeypatch.setattr(format_rescue.requests, "post", lambda *_a, **_kw: called.append(1))
    assert format_rescue.rescue_malformed_tool_calls(broken_draft, {"Bash"}, config=cfg) is None
    assert not called
    monkeypatch.delenv("GENAI_FORMAT_RESCUE_MODE", raising=False)

    # Fail-open when config is None or dummy short token (prevents accidental live network in unit tests)
    dummy_cfg = Config(
        token_manager=SimpleNamespace(get_token=lambda: "tok", force_refresh=lambda: None),
        port=0,
        api_key=None,
        debug=False,
    )
    assert format_rescue.rescue_malformed_tool_calls(broken_draft, {"Bash"}, config=None) is None
    assert format_rescue.rescue_malformed_tool_calls(broken_draft, {"Bash"}, config=dummy_cfg) is None
    assert not called


def test_component4_l4_rescue_integrated_in_all_four_paths(monkeypatch):
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "0")
    monkeypatch.setattr("provider.genai.model_registry.get_root_ai_type", lambda _m, _t: "xinference")
    monkeypatch.setattr("provider.genai.model_registry.get_model_info", lambda *_a, **_kw: None)

    broken = "```action\nbroken_tool_syntax_not_json_or_heredoc\n```"
    rescued_sse = [
        'data: {"choices": [{"delta": {"content": "```action\\n{\\"call\\":\\"Bash\\",\\"arguments\\":{\\"command\\":\\"pwd\\"}}\\n```"}}]}',
        "data: [DONE]",
    ]

    def fake_upstream(*_a, **_kw):
        return _DummyResp([
            ("data: " + json.dumps({"choices": [{"delta": {"content": broken}, "finish_reason": None}]})).encode(),
            b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}',
            b"data: [DONE]",
        ])

    monkeypatch.setattr("provider.genai.requests.post", fake_upstream)
    monkeypatch.setattr(format_rescue.requests, "post", lambda *_a, **_kw: _DummyResp(rescued_sse))
    cfg = _real_jwt_config()

    # 1) Chat streaming
    chat_chunks = list(
        pgenai.stream_genai_response_with_tools(
            "run pwd",
            [{"role": "user", "content": "run pwd"}],
            "deepseek-pro",
            1000,
            cfg,
            allowed_tool_names={"Bash"},
            protocol="action",
            tool_schemas=TOOL_SCHEMAS,
        )
    )
    joined_chat = "".join(chat_chunks)
    assert '"name": "Bash"' in joined_chat
    assert '"finish_reason": "tool_calls"' in joined_chat

    # 2) Chat non-streaming (/v1/chat/completions)
    client = create_app(
        Config(token_manager=cfg.token_manager, port=0, api_key=None, debug=False, api_format="both")
    ).test_client()
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "deepseek-pro",
            "stream": False,
            "tools": [SAMPLE_TOOLS[1]],
            "messages": [{"role": "user", "content": "run pwd"}],
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Bash"

    # 3) Anthropic streaming
    anth_chunks = list(
        panthropic.stream_genai_as_anthropic(
            [{"role": "user", "content": "run pwd"}],
            "deepseek-pro",
            1000,
            cfg.token_manager.get_token(),
            cfg,
            allowed_tool_names={"Bash"},
            tool_schemas=TOOL_SCHEMAS,
        )
    )
    joined_anth = "\n".join(anth_chunks)
    assert '"name":"Bash"' in joined_anth
    assert '"stop_reason":"tool_use"' in joined_anth

    # 4) Responses streaming
    resp_chunks = list(
        presponses.stream_genai_as_responses(
            [{"role": "user", "content": "run pwd"}],
            "deepseek-pro",
            1000,
            cfg,
            allowed_tool_names={"Bash"},
            tool_schemas=TOOL_SCHEMAS,
        )
    )
    joined_resp = "\n".join(resp_chunks)
    assert '"type":"function_call"' in joined_resp
    assert '"name":"Bash"' in joined_resp


# ---------------------------------------------------------------------------
# Component 5: Landing-Pad Preamble Guard & Fast thinking=False Default
# ---------------------------------------------------------------------------


def test_component5_landing_pad_preamble_guard_and_fast_thinking_default(monkeypatch):
    called = []
    monkeypatch.setattr(preamble_judge.requests, "post", lambda *_a, **_kw: called.append(1))
    cfg = _real_jwt_config()

    # Short stop with ONLY Action: landing pad -> immediate Tier-1 retry (no LLM call!)
    ok, reason = preamble_judge.classify_short_stop("Action: Inspect the config file.", config=cfg)
    assert ok is True and reason == "tier1_regex" and not called

    # Even if intent mentions "completed.", an Action: landing pad without ```action must retry!
    ok2, reason2 = preamble_judge.classify_short_stop("Action: Verify the build completed.", config=cfg)
    assert ok2 is True and reason2 == "tier1_regex" and not called

    # Plain final answer without Action: still fast-DONE
    ok3, reason3 = preamble_judge.classify_short_stop("All checks completed. Let me know if you need more.", config=cfg)
    assert ok3 is False and reason3 == "tier1_tail_done" and not called

    # Fast thinking=False default is 1
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)
    assert pgenai._get_retry_disable_thinking_attempt() == 1
