import json

from provider import genai
from provider.genai import stream_genai_response, stream_genai_response_with_tools
from tools.parsing import extract_tool_calls


class DummyTokenManager:
    def get_token(self):
        return "token"

    def force_refresh(self):
        return None


class DummyConfig:
    token_manager = DummyTokenManager()


def _fake_response(chunks):
    class FakeResponse:
        status_code = 200
        text = ""

        def iter_lines(self):
            for chunk in chunks:
                yield ("data: " + json.dumps(chunk)).encode()

    return FakeResponse()


def _patch_upstream(monkeypatch, chunks):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda model, token: "xinference")
    monkeypatch.setattr(genai.requests, "post", lambda *args, **kwargs: _fake_response(chunks))


def _data_chunks(raw_chunks):
    result = []
    for line in raw_chunks:
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            continue
        result.append(json.loads(payload))
    return result


def test_stream_genai_response_uses_fixed_id_and_keeps_reasoning(monkeypatch):
    _patch_upstream(monkeypatch, [
        {"choices": [{"delta": {"reasoning_content": "想一想"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "答案"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])

    chunks = _data_chunks(stream_genai_response(
        "提问", [{"role": "user", "content": "提问"}], "chatglm", 100, DummyConfig()
    ))

    assert {chunk["id"] for chunk in chunks} == {chunks[0]["id"]}
    reasoning = "".join(
        chunk["choices"][0]["delta"].get("reasoning_content", "") for chunk in chunks
    )
    content = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks)
    assert reasoning == "想一想"
    assert content == "答案"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_stream_genai_response_with_tools_keeps_reasoning_and_tool_calls(monkeypatch):
    _patch_upstream(monkeypatch, [
        {"choices": [{"delta": {"reasoning_content": "需要执行命令"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": '<tool_call>{"name": "Bash", "arguments": {"command": "pwd"}}</tool_call>'}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])

    chunks = _data_chunks(stream_genai_response_with_tools(
        "跑一下", [{"role": "user", "content": "跑一下"}], "chatglm", 100,
        DummyConfig(), allowed_tool_names={"Bash"},
    ))

    reasoning = "".join(
        chunk["choices"][0]["delta"].get("reasoning_content", "") for chunk in chunks
    )
    assert reasoning == "需要执行命令"

    tool_call_deltas = [
        tc for chunk in chunks
        for tc in chunk["choices"][0]["delta"].get("tool_calls", [])
    ]
    names = [tc.get("function", {}).get("name") for tc in tool_call_deltas if tc.get("function", {}).get("name")]
    arguments = "".join(
        tc.get("function", {}).get("arguments", "") for tc in tool_call_deltas
    )
    assert names == ["Bash"]
    assert json.loads(arguments) == {"command": "pwd"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    # 工具标记不应泄漏到正文
    assert all(
        "<tool_call>" not in chunk["choices"][0]["delta"].get("content", "")
        for chunk in chunks
    )


def test_extract_tool_calls_normalizes_string_arguments_to_json_object():
    tool_calls, _ = extract_tool_calls(
        '<tool_call>{"name": "Read", "arguments": "README.md"}</tool_call>',
        allowed_tool_names={"Read"},
    )
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"arguments": "README.md"}


def test_extract_tool_calls_maps_bare_bash_string_to_command():
    tool_calls, _ = extract_tool_calls(
        '<tool_call>{"name": "Bash", "arguments": "pwd"}</tool_call>',
        allowed_tool_names={"Bash"},
    )
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"command": "pwd"}


def test_looks_like_tool_preamble_skips_closing_replies():
    from provider.genai import _looks_like_tool_preamble

    assert _looks_like_tool_preamble("Done! Let me know if you need anything else.") is False
    assert _looks_like_tool_preamble("I'll be happy to help.") is False
    assert _looks_like_tool_preamble("文件已修改完成，让我知道是否还需要调整。") is False
    assert _looks_like_tool_preamble("Here are the results:\n") is False
    assert _looks_like_tool_preamble("Let me check the files.") is True
    assert _looks_like_tool_preamble("我先查看一下配置。") is True


def test_iter_genai_stream_buffers_reasoning_across_empty_tool_retries(monkeypatch):
    class FakeResp:
        status_code = 200
        text = ""

        def __init__(self, chunks):
            self._chunks = chunks

        def iter_lines(self):
            for c in self._chunks:
                yield ("data: " + json.dumps(c)).encode()

    responses = [
        FakeResp([
            {"choices": [{"delta": {"reasoning_content": "丢弃的思考"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        FakeResp([
            {"choices": [{"delta": {"reasoning_content": "最终思考"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": '<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>'}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
    ]
    calls = {"n": 0}

    def fake_post(*args, **kwargs):
        resp = responses[calls["n"]]
        calls["n"] += 1
        return resp

    class DummyTokenManager:
        def get_token(self):
            return "tok"

        def force_refresh(self):
            return None

    class DummyConfig:
        token_manager = DummyTokenManager()

    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.requests, "post", fake_post)

    events = list(genai.iter_genai_stream(
        "hi", [], "chatglm", 1000, DummyConfig(), tool_retries=2, protocol="xml",
    ))
    reasoning = "".join(e["reasoning"] for e in events if e["type"] == "delta" and e.get("reasoning"))
    assert calls["n"] == 2
    assert reasoning == "最终思考"


def test_stub_stop_guard_retries_degenerate_dots_and_history_strips_filler(monkeypatch):
    from provider.genai import _looks_like_stub_stop
    from tools.prompts import inject_tool_prompt

    assert _looks_like_stub_stop(".") is True
    assert _looks_like_stub_stop(".\n\n\n\n") is True
    assert _looks_like_stub_stop("...") is True
    assert _looks_like_stub_stop("OK") is False
    assert _looks_like_stub_stop("完成。") is False

    # 历史 assistant 消息中的退化点号占位应被清洗掉，防止上下文模仿退化。
    msgs = inject_tool_prompt(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do it"},
            {
                "role": "assistant",
                "content": ".\n\n\n\n",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "body"},
        ],
        [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
        protocol="action",
        model="qwen-instruct",
    )
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"].startswith("```action")

    # iter_genai_stream 遇到 "." / "..." 早停时不应吐出，而应重试直到拿到正常输出。
    class FakeResp:
        status_code = 200
        text = ""

        def __init__(self, chunks):
            self._chunks = chunks

        def iter_lines(self):
            for c in self._chunks:
                yield ("data: " + json.dumps(c)).encode()

    responses = [
        FakeResp([
            {"choices": [{"delta": {"content": "."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        FakeResp([
            {"choices": [{"delta": {"content": "完整总结"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
    ]
    calls = {"n": 0}

    def fake_post(*args, **kwargs):
        resp = responses[calls["n"]]
        calls["n"] += 1
        return resp

    class DummyTokenManager:
        def get_token(self):
            return "tok"

        def force_refresh(self):
            return None

    class DummyConfig:
        token_manager = DummyTokenManager()

    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.requests, "post", fake_post)
    events = list(genai.iter_genai_stream(
        "hi", [], "qwen-instruct", 1000, DummyConfig(), tool_retries=2, protocol="action",
    ))
    content = "".join(e["content"] for e in events if e["type"] == "delta" and e.get("content"))
    assert calls["n"] == 2
    assert content == "完整总结"


def test_late_retry_rewrite_preserves_cache_until_attempt_4(monkeypatch):
    monkeypatch.delenv("GENAI_RETRY_REWRITE_SYSTEM", raising=False)
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")

    seen_systems = []

    class EmptyResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"

    def fake_post(*args, **kwargs):
        seen_systems.append(kwargs["json"]["messages"][0]["content"])
        return EmptyResp()

    monkeypatch.setattr(genai.requests, "post", fake_post)

    class DummyTokenManager:
        def get_token(self):
            return "tok"

        def force_refresh(self):
            return None

    class DummyConfig:
        token_manager = DummyTokenManager()

    base_sys = (
        "You are a helpful AI assistant.\n\n# Communication\nBe concise.\n\n"
        "IMPORTANT: Native/built-in tool and function calling is DISABLED in this interface.\n\n"
        "You complete tasks by invoking operations from this list:"
    )
    list(genai.iter_genai_stream(
        "hi", [{"role": "system", "content": base_sys}], "deepseek-pro", 1000, DummyConfig(),
        tool_retries=5, protocol="action",
    ))
    assert len(seen_systems) == 6
    # attempts 0..3 preserve system prompt identically (retries 2-3 try thinking=False without busting Prefix Cache!)
    assert seen_systems[0] == seen_systems[1] == seen_systems[2] == seen_systems[3]
    assert "# Communication" in seen_systems[3]
    # attempts 4+ escalate to minimal protocol prompt to break deadlock
    assert "# Communication" not in seen_systems[4]
    assert "# Communication" not in seen_systems[5]
    assert "DISABLED" in seen_systems[4]


def test_repetition_loop_circuit_breaker_aborts_and_retries(monkeypatch):
    from provider.genai import _has_repetition_loop

    assert _has_repetition_loop("duct" * 30) == ("duct", 24)
    assert _has_repetition_loop("-" * 120) is None
    assert _has_repetition_loop(" " * 120) is None
    assert _has_repetition_loop("normal prose sentence repeated nothing here " * 3) is None

    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")

    class LoopResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            for _ in range(200):
                yield b'data: {"choices": [{"delta": {"content": "duct"}, "finish_reason": null}]}'
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"

    class GoodResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            yield b'data: {"choices": [{"delta": {"content": "Clean summary done."}, "finish_reason": null}]}'
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"

    attempts = [LoopResp(), GoodResp()]
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: attempts.pop(0))

    class DummyTokenManager:
        def get_token(self):
            return "tok"

        def force_refresh(self):
            return None

    class DummyConfig:
        token_manager = DummyTokenManager()

    events = list(genai.iter_genai_stream(
        "hi", [], "qwen-instruct", 1000, DummyConfig(), tool_retries=2, protocol="action",
    ))
    content = "".join(e["content"] for e in events if e["type"] == "delta" and e.get("content"))
    assert "duct" * 10 not in content
    assert content == "Clean summary done."


def test_fake_system_reminder_guard_aborts_and_retries(monkeypatch):
    from provider.genai import _looks_like_fake_system_reminder

    assert _looks_like_fake_system_reminder(
        "<system-reminder>\nBackground task exec_893282c4-df58-4a30-a62a-3dfa5becf7d6 completed. Output:\nREF_READY"
    )
    assert _looks_like_fake_system_reminder(
        "Background task exec_682cb6b6-9d92-4209-99f5-ce993b961fd8 completed. Output: cat: missing"
    )
    assert not _looks_like_fake_system_reminder("The background task finished nicely.")
    assert not _looks_like_fake_system_reminder("I will wait until the background task completes.")

    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")

    class FakeReminderResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            yield b'data: {"choices": [{"delta": {"content": "<system-reminder>\\nBackground task exec_682cb6b6-9d92-4209-99f5-ce993b961fd8 completed. Output: cat: missing\\n</system-reminder>"}, "finish_reason": null}]}'
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"

    class GoodResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            yield b'data: {"choices": [{"delta": {"content": "Waiting for the real background task."}, "finish_reason": null}]}'
            yield b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'
            yield b"data: [DONE]"

    attempts = [FakeReminderResp(), GoodResp()]
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: attempts.pop(0))

    class DummyTokenManager:
        def get_token(self):
            return "tok"

        def force_refresh(self):
            return None

    class DummyConfig:
        token_manager = DummyTokenManager()

    events = list(genai.iter_genai_stream(
        "hi", [], "chatglm", 1000, DummyConfig(), tool_retries=2, protocol="action",
    ))
    content = "".join(e["content"] for e in events if e["type"] == "delta" and e.get("content"))
    assert "exec_682cb6b6" not in content
    assert content == "Waiting for the real background task."


def test_tool_preamble_catches_subagent_dispatch_and_trailing_colon():
    from provider.genai import _looks_like_tool_preamble

    assert _looks_like_tool_preamble(
        "文本都提取好了。现在并行派 9 个 subagent，各自精读对应课件 PDF 文本，并对照我给它们的现有总结段落，核对遗漏与错误。"
    )
    assert _looks_like_tool_preamble("查看 /tmp/file_6.py：")
    assert not _looks_like_tool_preamble("已完成全部 9 个章节的核对，有需要调整请随时告诉我。")


def test_preamble_judge_tier2_llm_and_a2_fallback(monkeypatch):
    from provider import preamble_judge

    class FakeTM:
        def get_token(self):
            return "eyJ_real_looking_jwt"

    class FakeCfg:
        token_manager = FakeTM()

    # 1) Tier 1a: tail-sentence wait/done fast-path (no LLM call!)
    called = []
    monkeypatch.setattr(preamble_judge.requests, "post", lambda *a, **kw: called.append(1))
    ok, reason = preamble_judge.classify_short_stop("并行重导已生效，继续等待其收尾汇报即可。", config=FakeCfg())
    assert ok is False and reason == "tier1_tail_done" and not called

    # 2) Tier 1b: clear regex preamble (no LLM call!)
    ok, reason = preamble_judge.classify_short_stop("现在并行派 9 个 subagent 分别检查。", config=FakeCfg())
    assert ok is True and reason == "tier1_regex" and not called

    # 3) Tier 2 (B): gray-zone sentence invokes LLM judge and respects RETRY / DONE
    class MockSSEResp:
        def __init__(self, verdict):
            self.status_code = 200
            self._verdict = verdict

        def iter_lines(self, decode_unicode=True):
            yield f'data: {{"choices": [{{"delta": {{"content": "{self._verdict}"}}}}]}}'
            yield "data: [DONE]"

        def close(self):
            pass

    gray_pos = "翻一下 genai2api.log 末尾确认有没有 parse_fail 告警。"
    monkeypatch.setattr(preamble_judge.requests, "post", lambda *a, **kw: MockSSEResp("RETRY"))
    ok, reason = preamble_judge.classify_short_stop(gray_pos, config=FakeCfg())
    assert ok is True and reason.startswith("tier2_llm")

    monkeypatch.setattr(preamble_judge.requests, "post", lambda *a, **kw: MockSSEResp("DONE"))
    ok, reason = preamble_judge.classify_short_stop("Sheet 01：四个角色三视角均正常，无异常。", config=FakeCfg())
    assert ok is False and reason.startswith("tier2_llm")

    # 4) Fallback -> A2 when LLM judge times out or errors
    def boom(*a, **kw):
        raise RuntimeError("timeout")

    monkeypatch.setattr(preamble_judge.requests, "post", boom)
    ok, reason = preamble_judge.classify_short_stop("接下来用 Write 重写 s06_search.py 并运行验证。", config=FakeCfg())
    assert ok is True and reason.startswith("tier2_a2_fallback")

    ok_neg, reason_neg = preamble_judge.classify_short_stop("Sheet 01：四个角色三视角均正常，无异常。", config=FakeCfg())
    assert ok_neg is False and reason_neg.startswith("tier2_a2_fallback")

    # 5) Mode switch: off
    monkeypatch.setenv("GENAI_PREAMBLE_JUDGE_MODE", "off")
    assert preamble_judge.classify_short_stop(gray_pos, config=FakeCfg()) == (False, "disabled")


def test_salvage_trapped_action_from_reasoning_subcause_1b(monkeypatch):
    from provider.genai import _salvage_trapped_action_from_reasoning

    # 1) Pure ```action block in reasoning_content (pos == 0)
    pure_action = '```action\n{"call":"Read","arguments":{"file_path":"/tmp/a.py"}}\n```'
    salvaged = _salvage_trapped_action_from_reasoning(pure_action)
    assert salvaged == ("", pure_action, 1)

    # 2) Short prefix (<= 80 chars) + complete ```action ending with ```
    prefixed = 'Read README_RULES.md.```action\n{"call":"Read","arguments":{"file_path":"README_RULES.md"}}\n```'
    salvaged2 = _salvage_trapped_action_from_reasoning(prefixed)
    assert salvaged2 is not None
    assert salvaged2[0] == "Read README_RULES.md."
    assert salvaged2[1].startswith("```action")
    assert salvaged2[2] == 1

    # 3) Negative guards: normal CoT discussion must NEVER be salvaged
    long_cot = ("Let me carefully analyze the entire repository structure before deciding what to read next. " * 2) + "\n" + pure_action
    assert _salvage_trapped_action_from_reasoning(long_cot) is None
    trailing_prose = pure_action + "\nWait, actually I should check another file first."
    assert _salvage_trapped_action_from_reasoning(trailing_prose) is None
    invalid_action = "```action\nnot valid json at all\n```"
    assert _salvage_trapped_action_from_reasoning(invalid_action) is None

    # 4) End-to-end streaming: trapped action in reasoning_content salvaged in 0 retries!
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "3")
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(kwargs["json"])
        return _fake_response([
            {"choices": [{"delta": {"reasoning_content": prefixed}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])

    monkeypatch.setattr(genai.requests, "post", fake_post)
    chunks = _data_chunks(stream_genai_response_with_tools(
        "read rules", [{"role": "user", "content": "read rules"}], "deepseek-pro", 1000,
        DummyConfig(), allowed_tool_names={"Read"}, protocol="action",
    ))
    assert len(calls) == 1
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
    assert reasoning == "Read README_RULES.md."
    tool_deltas = [tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    names = [tc["function"]["name"] for tc in tool_deltas if tc.get("function", {}).get("name")]
    args_str = "".join(tc["function"].get("arguments", "") for tc in tool_deltas)
    assert names == ["Read"]
    assert json.loads(args_str) == {"file_path": "README_RULES.md"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 5) Truncated (finish_reason == "length") must NOT salvage
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: _fake_response([
        {"choices": [{"delta": {"reasoning_content": pure_action}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]))
    events = list(genai.iter_genai_stream(
        "read", [], "deepseek-pro", 1000, DummyConfig(), tool_retries=2, protocol="action",
    ))
    assert not any(e["type"] == "delta" and e.get("content") for e in events)
    assert events[-1]["finish_reason"] == "length"


def test_adaptive_thinking_false_fallback_on_reasoning_only_empty_retries(monkeypatch):
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)
    monkeypatch.delenv("GENAI_RETRY_REWRITE_SYSTEM", raising=False)
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    responses = [
        # attempt 0 (thinking=True): CoT + empty content (DSML swallowed)
        _fake_response([
            {"choices": [{"delta": {"reasoning_content": "Let me inspect files."}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "\n\n"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        # attempt 1 (still thinking=True + anti-DSML reminder): still empty
        _fake_response([
            {"choices": [{"delta": {"reasoning_content": "Still thinking..."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        # attempt 2 (adaptive thinking=False, system intact): succeeds!
        _fake_response([
            {"choices": [{"delta": {"content": '```action\n{"call":"Bash","arguments":{"command":"pwd"}}\n```'}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
    ]
    seen_payloads = []

    def fake_post(*args, **kwargs):
        seen_payloads.append(kwargs["json"])
        return responses.pop(0)

    monkeypatch.setattr(genai.requests, "post", fake_post)
    caller_opts = {"thinking": True, "netGo": False}
    base_sys = (
        "You are a helpful AI assistant.\n\n# Communication\nBe concise.\n\n"
        "IMPORTANT: Native/built-in tool and function calling is DISABLED in this interface."
    )
    events = list(genai.iter_genai_stream(
        "run pwd", [{"role": "system", "content": base_sys}], "deepseek-pro", 1000, DummyConfig(),
        upstream_options=caller_opts, tool_retries=4, protocol="action",
    ))

    # Caller dict must NEVER be mutated
    assert caller_opts == {"thinking": True, "netGo": False}
    assert len(seen_payloads) == 3
    # Default GENAI_RETRY_DISABLE_THINKING=1 drops thinking on retry attempt 1
    assert seen_payloads[0]["thinking"] is True
    assert seen_payloads[1]["thinking"] is False
    assert seen_payloads[2]["thinking"] is False
    # System prompt stays byte-identical across attempts 0, 1, 2 (Prefix Cache safe!)
    assert seen_payloads[0]["messages"] == seen_payloads[1]["messages"] == seen_payloads[2]["messages"]
    assert "DSML" not in seen_payloads[1]["chatInfo"]
    assert "empty visible output" in seen_payloads[1]["chatInfo"]
    content = "".join(e["content"] for e in events if e["type"] == "delta" and e.get("content"))
    assert '"call":"Bash"' in content

    # Env GENAI_RETRY_DISABLE_THINKING=2 preserves thinking on attempt 1 and drops on attempt 2
    monkeypatch.setenv("GENAI_RETRY_DISABLE_THINKING", "2")
    delay2_payloads = []
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (
        delay2_payloads.append(kw["json"]) or _fake_response([
            {"choices": [{"delta": {"reasoning_content": "CoT"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
    ))
    list(genai.iter_genai_stream(
        "run pwd", [], "deepseek-pro", 1000, DummyConfig(),
        upstream_options={"thinking": True}, tool_retries=2, protocol="action",
    ))
    assert [p["thinking"] for p in delay2_payloads] == [True, True, False]
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)

    # Env GENAI_RETRY_DISABLE_THINKING=off keeps thinking=True on attempt 2
    monkeypatch.setenv("GENAI_RETRY_DISABLE_THINKING", "off")
    off_payloads = []
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (
        off_payloads.append(kw["json"]) or _fake_response([
            {"choices": [{"delta": {"reasoning_content": "CoT"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
    ))
    list(genai.iter_genai_stream(
        "run pwd", [], "deepseek-pro", 1000, DummyConfig(),
        upstream_options={"thinking": True}, tool_retries=2, protocol="action",
    ))
    assert [p["thinking"] for p in off_payloads] == [True, True, True]
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)

    # Empty WITHOUT reasoning must NOT force thinking=False
    no_reason_payloads = []
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (
        no_reason_payloads.append(kw["json"]) or _fake_response([
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
    ))
    list(genai.iter_genai_stream(
        "run pwd", [], "deepseek-pro", 1000, DummyConfig(),
        upstream_options={"thinking": True}, tool_retries=2, protocol="action",
    ))
    assert [p["thinking"] for p in no_reason_payloads] == [True, True, True]

    # Azure / reasoning_effort model must NEVER get boolean thinking=False injected
    azure_payloads = []
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (
        azure_payloads.append(kw["json"]) or _fake_response([
            {"choices": [{"delta": {"reasoning_content": "CoT"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ])
    ))
    list(genai.iter_genai_stream(
        "run pwd", [], "custom-azure", 1000, DummyConfig(),
        upstream_options={"reasoning_effort": "high"}, tool_retries=2, protocol="action",
    ))
    assert all("thinking" not in p for p in azure_payloads)


def test_non_streaming_chat_route_uses_fresh_retry_nonce_and_thinking_fallback(monkeypatch):
    import re
    from app import create_app
    from config import Config as AppConfig

    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "2")
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    responses = [
        _fake_response([
            {"choices": [{"delta": {"reasoning_content": "Thinking 1"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        _fake_response([
            {"choices": [{"delta": {"reasoning_content": "Thinking 2"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
        _fake_response([
            {"choices": [{"delta": {"content": '```action\n{"call":"Read","arguments":{"file_path":"a.py"}}\n```'}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]),
    ]
    seen = []

    def fake_post(*args, **kwargs):
        seen.append(kwargs["json"])
        return responses.pop(0)

    monkeypatch.setattr(genai.requests, "post", fake_post)
    client = create_app(
        AppConfig(token_manager=DummyTokenManager(), port=0, api_key=None, debug=False, api_format="both")
    ).test_client()

    resp = client.post("/v1/chat/completions", json={
        "model": "deepseek-pro",
        "stream": False,
        "thinking": True,
        "tools": [{
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
            },
        }],
        "messages": [{"role": "user", "content": "read a.py"}],
    })
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "Read"

    assert len(seen) == 3
    assert seen[0]["thinking"] is True
    assert seen[1]["thinking"] is False
    assert seen[2]["thinking"] is False
    id1 = re.search(r"id=([0-9a-f]{8})", seen[1]["chatInfo"]).group(1)
    id2 = re.search(r"id=([0-9a-f]{8})", seen[2]["chatInfo"]).group(1)
    assert id1 != id2
    assert "attempt=2" in seen[2]["chatInfo"]
    assert "empty visible output" in seen[1]["chatInfo"]
    assert "DSML" not in seen[1]["chatInfo"]


def test_live_reasoning_streams_immediately_before_content_arrives(monkeypatch):
    """长思维链越过 80 字符 1B 打捞窗口后应立即实时流出，不阻塞 TTFT。"""
    from errors import prime_sse_generator
    from provider.anthropic import stream_genai_as_anthropic
    from provider.responses import stream_genai_as_responses

    monkeypatch.delenv("GENAI_STREAM_REASONING", raising=False)
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    long_cot_part1 = "First let us carefully inspect the repository structure and review all modules before choosing a command. "
    long_cot_part2 = "Continuing deep analysis of dependencies and configuration files."
    assert len(long_cot_part1) > 80

    # 1) Chat Completions streaming: first chunk yielded BEFORE content chunk is even pulled from upstream!
    pulled = []

    class SteppingResp:
        status_code = 200
        text = ""

        def iter_lines(self):
            pulled.append("r1")
            yield ("data: " + json.dumps({"choices": [{"delta": {"reasoning_content": long_cot_part1}, "finish_reason": None}]})).encode()
            pulled.append("r2")
            yield ("data: " + json.dumps({"choices": [{"delta": {"reasoning_content": long_cot_part2}, "finish_reason": None}]})).encode()
            pulled.append("c1")
            yield ("data: " + json.dumps({"choices": [{"delta": {"content": 'Action: Check pwd\n```action\n{"call":"Bash","arguments":{"command":"pwd"}}\n```'}, "finish_reason": None}]})).encode()
            pulled.append("done")
            yield ("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})).encode()

    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: SteppingResp())

    gen = stream_genai_response_with_tools(
        "run pwd", [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000,
        DummyConfig(), allowed_tool_names={"Bash"}, protocol="action",
    )
    first_chunk, rest = prime_sse_generator(gen)
    assert first_chunk is not None
    # 首块已在仅消费 r1 时立刻吐出，尚未拉取 r2 / c1 / done！
    assert pulled == ["r1"]
    first_payload = json.loads(first_chunk[len("data: "):])
    assert first_payload["choices"][0]["delta"]["reasoning_content"] == long_cot_part1

    # 消费完整流，确认第二段思考与最终工具调用完整无损
    all_chunks = [first_chunk] + list(rest)
    data_objs = [json.loads(c[len("data: "):]) for c in all_chunks if c.startswith("data: ") and not c.strip().endswith("[DONE]")]
    full_reasoning = "".join(o["choices"][0]["delta"].get("reasoning_content", "") for o in data_objs)
    assert full_reasoning == long_cot_part1 + long_cot_part2
    assert data_objs[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 2) Anthropic streaming: prime_sse_generator 同样在 r1 阶段立刻放行 message_start
    pulled.clear()
    anth_gen = stream_genai_as_anthropic(
        [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000, "tok", DummyConfig(),
        allowed_tool_names={"Bash"},
    )
    anth_first, anth_rest = prime_sse_generator(anth_gen)
    assert anth_first is not None and "message_start" in anth_first
    assert pulled == ["r1"]
    anth_all = anth_first + "".join(list(anth_rest))
    assert '"thinking_delta"' in anth_all
    assert '"stop_reason":"tool_use"' in anth_all

    # 3) Responses streaming: prime_sse_generator 同样在 r1 阶段立刻放行 response.created
    pulled.clear()
    resp_gen = stream_genai_as_responses(
        [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000, DummyConfig(),
        allowed_tool_names={"Bash"},
    )
    resp_first, resp_rest = prime_sse_generator(resp_gen)
    assert resp_first is not None and "response.created" in resp_first
    assert pulled == ["r1"]
    resp_all = resp_first + "".join(list(resp_rest))
    assert "response.reasoning_summary_text.delta" in resp_all
    assert '"type":"function_call"' in resp_all


def test_live_reasoning_retry_fallback_and_non_streaming_and_opt_out(monkeypatch):
    """Attempt 0 流式输出长思考后遇空正文：
    - 流式端无缝衔接 Attempt 1 (thinking=False) 的工具调用；
    - 非流式 collect_genai_response 仍丢弃 Attempt 0 废思考；
    - GENAI_STREAM_REASONING=0 时回退全量缓冲。
    """
    monkeypatch.delenv("GENAI_STREAM_REASONING", raising=False)
    monkeypatch.delenv("GENAI_RETRY_DISABLE_THINKING", raising=False)
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    long_cot = "Deeply analyzing the workspace files and git history to determine which exact test target should be executed first."
    assert len(long_cot) > 80

    def make_pair():
        return [
            _fake_response([
                {"choices": [{"delta": {"reasoning_content": long_cot}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]),
            _fake_response([
                {"choices": [{"delta": {"content": 'Action: Run pwd\n```action\n{"call":"Bash","arguments":{"command":"pwd"}}\n```'}, "finish_reason": None}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]),
        ]

    # 1) Streaming path: Attempt 0 streams reasoning live, Attempt 1 (thinking=False) produces tool_calls
    resps = make_pair()
    payloads = []
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: (payloads.append(kw["json"]) or resps.pop(0)))
    chunks = _data_chunks(stream_genai_response_with_tools(
        "run pwd", [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000,
        DummyConfig(), allowed_tool_names={"Bash"}, upstream_options={"thinking": True}, protocol="action",
    ))
    assert [p["thinking"] for p in payloads] == [True, False]
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
    assert reasoning == long_cot
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 2) Non-streaming collect_genai_response: stream_reasoning=False keeps Attempt 0 reasoning discarded
    resps2 = make_pair()
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: resps2.pop(0))
    content, rsn, fin = genai.collect_genai_response(
        "run pwd", [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000,
        DummyConfig(), upstream_options={"thinking": True}, tool_retries=2, protocol="action",
    )
    assert rsn == ""
    assert '"call":"Bash"' in content

    # 3) Env GENAI_STREAM_REASONING=0 buffers long reasoning across retries
    monkeypatch.setenv("GENAI_STREAM_REASONING", "0")
    resps3 = make_pair()
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: resps3.pop(0))
    chunks_off = _data_chunks(stream_genai_response_with_tools(
        "run pwd", [{"role": "user", "content": "run pwd"}], "deepseek-pro", 1000,
        DummyConfig(), allowed_tool_names={"Bash"}, upstream_options={"thinking": True}, protocol="action",
    ))
    reasoning_off = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks_off)
    assert reasoning_off == ""
    assert chunks_off[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_salvage_1b_still_holds_chunked_action_within_first_80_chars(monkeypatch):
    """分片流式下，若前 80 字符内出现 ```action，仍能完整暂存并 0 重试打捞，不泄漏进 reasoning_content。"""
    monkeypatch.delenv("GENAI_STREAM_REASONING", raising=False)
    monkeypatch.setenv("GENAI_EMPTY_TOOL_RETRIES", "3")
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    prefixed = (
        'Read config.py now.\n```action\n'
        '{"call":"Read","arguments":{"file_path":"/tmp/very_long_filename_for_testing_chunked_salvage_path.py"}}\n'
        '```'
    )
    # 故意按 10 字符切分，验证跨片 ```action 与 >80 总长下依然能完整打捞不外泄
    pieces = [prefixed[i:i + 10] for i in range(0, len(prefixed), 10)]
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(kwargs["json"])
        return _fake_response(
            [{"choices": [{"delta": {"reasoning_content": p}, "finish_reason": None}]} for p in pieces]
            + [{"choices": [{"delta": {}, "finish_reason": "stop"}]}]
        )

    monkeypatch.setattr(genai.requests, "post", fake_post)
    chunks = _data_chunks(stream_genai_response_with_tools(
        "read config", [{"role": "user", "content": "read config"}], "deepseek-pro", 1000,
        DummyConfig(), allowed_tool_names={"Read"}, protocol="action",
    ))
    assert len(calls) == 1
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
    assert reasoning == "Read config.py now."
    assert "```action" not in reasoning
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
