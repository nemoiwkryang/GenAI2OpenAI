import json

from app import create_app
from config import Config
from provider import genai
from provider.responses import (
    responses_input_to_genai_messages,
    responses_tool_choice_to_chat,
    responses_tools_to_chat_tools,
    stream_genai_as_responses,
)


def _events(chunks):
    events = []
    for chunk in chunks:
        event_name = None
        data = None
        for line in chunk.strip().splitlines():
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if event_name and data is not None:
            events.append((event_name, data))
    return events


def _fake_response(chunks):
    class FakeResponse:
        status_code = 200
        text = ""

        def iter_lines(self):
            for chunk in chunks:
                yield ("data: " + json.dumps(chunk)).encode()

    return FakeResponse()


class DummyTokenManager:
    def get_token(self):
        return "token"

    def force_refresh(self):
        return None


class DummyConfig:
    token_manager = DummyTokenManager()


def _patch_upstream(monkeypatch, chunks):
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda model, token: "xinference")
    monkeypatch.setattr(genai.requests, "post", lambda *args, **kwargs: _fake_response(chunks))


# ---------------- 请求转换 ----------------

def test_responses_input_conversion_with_tools_and_reasoning_history():
    messages = responses_input_to_genai_messages(
        [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "你好"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "好的"}]},
            {"type": "function_call", "name": "shell", "arguments": '{"command":["ls"]}', "call_id": "call_1"},
            {"type": "function_call_output", "call_id": "call_1", "output": "file.txt"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "思考中"}]},
            {"type": "message", "role": "user", "content": "继续"},
        ],
        instructions="你是助手",
    )

    assert messages[0] == {"role": "system", "content": "你是助手"}
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert "<fn_call>" in messages[2]["content"]
    assert '"name": "shell"' in messages[2]["content"]
    assert "<call_id>call_1</call_id>" in messages[3]["content"]
    assert "file.txt" in messages[3]["content"]
    assert "继续" in messages[3]["content"]
    # 历史 reasoning 不该重新喂给上游
    assert all("思考中" not in m["content"] for m in messages)


def test_responses_input_accepts_plain_string():
    messages = responses_input_to_genai_messages("直接提问")
    assert messages == [{"role": "user", "content": "直接提问"}]


def test_responses_tools_flatten_namespace_and_mark_custom():
    chat_tools, custom_names = responses_tools_to_chat_tools([
        {"type": "namespace", "name": "functions", "description": "", "tools": [
            {"type": "function", "name": "shell", "description": "run", "parameters": {"type": "object"}},
            {"type": "custom", "name": "apply_patch", "description": "patch",
             "format": {"type": "grammar", "syntax": "lark", "definition": "start: patch"}},
        ]},
        {"type": "function", "name": "top_level", "description": "", "parameters": {}},
    ])

    assert [tool["function"]["name"] for tool in chat_tools] == ["shell", "apply_patch", "top_level"]
    assert custom_names == {"apply_patch"}
    assert chat_tools[1]["function"]["parameters"]["required"] == ["input"]
    assert "start: patch" in chat_tools[1]["function"]["description"]


def test_responses_tool_choice_mapping():
    assert responses_tool_choice_to_chat("none") == "none"
    assert responses_tool_choice_to_chat("required") == "required"
    assert responses_tool_choice_to_chat("auto") is None
    assert responses_tool_choice_to_chat({"type": "function", "name": "shell"}) == {
        "type": "function",
        "function": {"name": "shell"},
    }


# ---------------- 流式事件 ----------------

def _run_stream(monkeypatch, chunks, **kwargs):
    _patch_upstream(monkeypatch, chunks)
    return _events(
        stream_genai_as_responses(
            [{"role": "user", "content": "看看目录"}],
            "chatglm",
            1000,
            DummyConfig(),
            **kwargs,
        )
    )


def test_responses_stream_text_and_reasoning_sequence(monkeypatch):
    events = _run_stream(monkeypatch, [
        {"choices": [{"delta": {"reasoning_content": "先看目录。"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "有两个文件。"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])

    names = [name for name, _ in events]
    assert names[0] == "response.created"
    assert names[1] == "response.in_progress"
    assert names[-1] == "response.completed"
    assert names.count("response.output_item.done") == 2

    sequence_numbers = [data["sequence_number"] for _, data in events]
    assert sequence_numbers == list(range(len(sequence_numbers)))

    completed = events[-1][1]["response"]
    assert completed["status"] == "completed"
    assert completed["object"] == "response"
    assert [item["type"] for item in completed["output"]] == ["reasoning", "message"]
    assert completed["usage"]["output_tokens"] > 0
    assert completed["usage"]["output_tokens_details"]["reasoning_tokens"] > 0

    reasoning_done = next(
        data for name, data in events if name == "response.reasoning_summary_text.done"
    )
    assert reasoning_done["summary_index"] == 0
    assert reasoning_done["item_id"] == completed["output"][0]["id"]
    assert reasoning_done["text"] == "先看目录。"


def test_responses_stream_function_call_arguments_are_json_string(monkeypatch):
    events = _run_stream(
        monkeypatch,
        [
            {"choices": [{"delta": {"content": '<tool_call>{"name": "shell", "arguments": {"command": ["ls"]}}</tool_call>'}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ],
        allowed_tool_names={"shell"},
    )

    done_item = next(
        data["item"] for name, data in events if name == "response.output_item.done"
    )
    assert done_item["type"] == "function_call"
    assert isinstance(done_item["arguments"], str)
    assert json.loads(done_item["arguments"]) == {"command": ["ls"]}
    assert done_item["call_id"]
    assert done_item["id"].startswith("fc_")

    arguments_done = next(
        data for name, data in events if name == "response.function_call_arguments.done"
    )
    assert arguments_done["arguments"] == done_item["arguments"]

    completed = events[-1][1]["response"]
    assert completed["output"] == [done_item]
    assert "<tool_call>" not in json.dumps(completed)


def test_responses_stream_custom_tool_call(monkeypatch):
    events = _run_stream(
        monkeypatch,
        [
            {"choices": [{"delta": {"content": '<tool_call>{"name": "apply_patch", "arguments": {"input": "*** Begin Patch"}}</tool_call>'}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ],
        allowed_tool_names={"apply_patch"},
        custom_tool_names={"apply_patch"},
    )

    done_item = next(
        data["item"] for name, data in events if name == "response.output_item.done"
    )
    assert done_item["type"] == "custom_tool_call"
    assert done_item["name"] == "apply_patch"
    assert done_item["input"] == "*** Begin Patch"

    input_done = next(
        data for name, data in events if name == "response.custom_tool_call_input.done"
    )
    assert input_done["input"] == "*** Begin Patch"


def test_responses_stream_error_event(monkeypatch):
    _patch_upstream(monkeypatch, [{"success": False, "message": "额度上限了"}])
    events = _events(
        stream_genai_as_responses(
            [{"role": "user", "content": "hi"}], "chatglm", 100, DummyConfig()
        )
    )
    assert events[-1][0] == "error"
    assert "额度上限了" in events[-1][1]["message"]


# ---------------- 路由 ----------------

def test_responses_route_non_streaming(monkeypatch):
    _patch_upstream(monkeypatch, [
        {"choices": [{"delta": {"content": "你好"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])

    app = create_app(
        Config(token_manager=DummyTokenManager(), port=0, api_key=None, debug=False, api_format="both")
    )
    client = app.test_client()

    response = client.post("/v1/responses", json={
        "model": "chatglm",
        "stream": False,
        "input": "你好",
    })

    assert response.status_code == 200
    data = response.get_json()
    assert data["object"] == "response"
    assert data["status"] == "completed"
    assert data["output"][0]["content"][0]["text"] == "你好"


def test_responses_route_requires_input():
    app = create_app(
        Config(token_manager=DummyTokenManager(), port=0, api_key=None, debug=False, api_format="both")
    )
    client = app.test_client()

    response = client.post("/v1/responses", json={"model": "chatglm"})
    assert response.status_code == 400
    assert response.get_json()["error"]["type"] == "invalid_request_error"


def test_responses_stream_truncation_emits_incomplete(monkeypatch):
    events = _run_stream(monkeypatch, [
        {"choices": [{"delta": {"content": "半句"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ])

    assert events[-1][0] == "response.incomplete"
    completed = events[-1][1]["response"]
    assert completed["status"] == "incomplete"
    assert completed["incomplete_details"] == {"reason": "max_output_tokens"}


def test_responses_completed_echoes_request_fields(monkeypatch):
    _patch_upstream(monkeypatch, [
        {"choices": [{"delta": {"content": "ok"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ])

    events = _events(stream_genai_as_responses(
        [{"role": "user", "content": "hi"}], "chatglm", 100, DummyConfig(),
        response_meta={
            "tools": [{"type": "function", "name": "shell"}],
            "tool_choice": "required",
            "store": True,
            "parallel_tool_calls": False,
        },
    ))

    completed = events[-1][1]["response"]
    assert completed["tools"] == [{"type": "function", "name": "shell"}]
    assert completed["tool_choice"] == "required"
    assert completed["store"] is True
    assert completed["parallel_tool_calls"] is False


def test_responses_merges_instructions_and_developer_and_formats_action_history():
    msgs = responses_input_to_genai_messages(
        [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "dev rule"}]},
            {"type": "message", "role": "user", "content": "list dir"},
            {"type": "function_call", "name": "exec_command", "arguments": '{"cmd":"ls"}', "call_id": "c1"},
            {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
        ],
        instructions="base inst",
        protocol="action",
    )
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "base inst" in msgs[0]["content"] and "dev rule" in msgs[0]["content"]
    assert "```action" in msgs[2]["content"]
    assert '"call":"exec_command"' in msgs[2]["content"]
    assert msgs[3]["content"].startswith("Step result for step_id=c1:")


def test_split_history_messages_merges_leading_and_converts_mid_system():
    from provider.genai import split_history_messages

    history = split_history_messages([
        {"role": "system", "content": "sys1"},
        {"role": "system", "content": "sys2"},
        {"role": "user", "content": "u1"},
        {"role": "system", "content": "mid"},
        {"role": "user", "content": "u2"},
    ])
    assert [m["role"] for m in history] == ["system", "user", "user"]
    assert "sys1" in history[0]["content"] and "sys2" in history[0]["content"]
    assert history[2]["content"] == "<system-update>\nmid\n</system-update>"


def test_features_disables_auto_netgo_on_responses_with_local_tools():
    from provider.features import request_options

    body_mixed = {
        "model": "qwen-instruct",
        "tools": [
            {"type": "function", "name": "exec_command"},
            {"type": "web_search", "external_web_access": True},
        ],
    }
    assert request_options(body_mixed, "responses", model_info=None)["netGo"] is False

    body_explicit = {**body_mixed, "web_search": True}
    assert request_options(body_explicit, "responses", model_info=None)["netGo"] is True

    body_search_only = {
        "model": "qwen-instruct",
        "tools": [{"type": "web_search", "external_web_access": True}],
    }
    assert request_options(body_search_only, "responses", model_info=None)["netGo"] is True
