from provider.genai import convert_messages_to_genai_format, estimate_text_tokens
from tools.prompts import (
    format_tool_examples,
    flatten_message_content,
    inject_tool_prompt,
    normalize_message_content,
)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo text",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"}
                },
                "required": ["text"],
            },
        },
    }
]


def test_inject_tool_prompt_accepts_block_content():
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "System instructions"},
                {"type": "text", "text": "Second line"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
            ],
        },
    ]

    result = inject_tool_prompt(messages, TOOLS)

    assert result[0]["role"] == "system"
    assert isinstance(result[0]["content"], str)
    assert "System instructions" in result[0]["content"]
    assert "Second line" in result[0]["content"]
    assert "<available_functions>" in result[0]["content"]
    assert "<fn_call>" in result[0]["content"]
    assert result[1]["role"] == "user"
    assert result[1]["content"] == "Hello"


def test_inject_tool_prompt_includes_claude_code_tool_examples():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "Grep",
                "description": "Search files",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    result = inject_tool_prompt([{"role": "user", "content": "search"}], tools)

    assert '"name": "Grep"' in result[0]["content"]
    assert '"pattern": "search text"' in result[0]["content"]
    assert "<tool_call>" not in result[0]["content"]
    assert "emit <fn_call> immediately" in result[0]["content"]


def test_inject_tool_prompt_formats_history_calls_and_results():
    messages = [
        {"role": "user", "content": "read foo"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"filePath":"foo"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "bar"},
    ]

    result = inject_tool_prompt(messages, TOOLS)

    assert "<fn_call>" in result[2]["content"]
    assert "<tool_call>" not in result[2]["content"]
    assert "<fn_result>" in result[3]["content"]
    assert "<call_id>c1</call_id>" in result[3]["content"]


def test_format_tool_examples_omits_unknown_tools():
    assert format_tool_examples(TOOLS) == ""


def test_flatten_message_content_handles_nested_blocks():
    content = [
        {"type": "text", "text": "Line 1"},
        {
            "type": "tool_result",
            "content": [
                {"type": "text", "text": "Nested"},
                {"type": "text", "text": "Blocks"},
            ],
        },
        {"type": "tool_use", "input": {"value": 1}},
    ]

    result = flatten_message_content(content)

    assert result == 'Line 1\nNested\nBlocks\n{"value": 1}'


def test_normalize_message_content_converts_blocks_to_string():
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Alpha"},
            {"type": "text", "text": "Beta"},
        ],
    }

    result = normalize_message_content(message)

    assert result == {"role": "user", "content": "Alpha\nBeta"}


def test_convert_messages_to_genai_format_uses_latest_user_block_content():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Older"}]},
        {"role": "assistant", "content": "ignored"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Latest"},
                {"type": "text", "text": "Prompt"},
            ],
        },
    ]

    result = convert_messages_to_genai_format(messages)

    assert result == "Latest\nPrompt"


def test_estimate_text_tokens_handles_mixed_text():
    result = estimate_text_tokens("Hello, 世界!")

    assert result == 5


def test_normalize_orphan_tool_messages_converts_all_tool_roles():
    from tools.prompts import normalize_orphan_tool_messages

    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file body"},
        {"role": "tool", "content": "orphan result"},
    ]

    result = normalize_orphan_tool_messages(messages)

    assert all(m["role"] != "tool" for m in result)
    assert "tool_calls" not in result[1]
    assert result[1]["role"] == "assistant"
    assert "<fn_call>" in result[1]["content"]
    assert result[2]["role"] == "user"
    assert "<call_id>call_1</call_id>" in result[2]["content"]
    assert "file body" in result[2]["content"]
    assert result[3]["role"] == "user"
    assert "<call_id>unknown</call_id>" in result[3]["content"]
    assert "orphan result" in result[3]["content"]


def test_sanitize_assistant_history_blocks_contagion_and_preserves_prefix_cache():
    from tools.prompts import inject_tool_prompt, sanitize_assistant_history_text

    # 1) 清洗 <pre></pre>```action、</arg_value>、假 <system-reminder>、坏 ```action\n```call
    assert sanitize_assistant_history_text("查看文件：\n\n<pre>\n</pre>```action\n", has_tool_calls=True) == "查看文件："
    assert sanitize_assistant_history_text(
        "<system-reminder>\nBackground task exec_893282c4 completed. Output:\nREF_READY\n</system-reminder>",
        has_tool_calls=False,
    ) == ""
    assert sanitize_assistant_history_text(
        '写入：</arg_value>\n````action\n{"call":"Write","content":"x</arg_value><arg_key>file_path":"/a.py"}\n````',
        has_tool_calls=False,
    ) == "写入：\n[previous malformed action omitted]"

    # 2) user 里的真实 <system-reminder> 必须原样保留，且多轮前缀字节级一致（Prefix Cache 友好）
    tools = [{"type": "function", "function": {"name": "Bash", "description": "Run", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
    turn_k = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "<system-reminder>Real harness notice</system-reminder>\nCheck status."},
        {
            "role": "assistant",
            "content": "Checking:\n\n<pre>\n</pre>```action\n",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {
            "role": "assistant",
            "content": "<system-reminder>\nBackground task exec_123 completed. Output: fake\n</system-reminder>",
        },
        {"role": "user", "content": "Next step"},
    ]
    out_k = inject_tool_prompt(turn_k, tools, protocol="action", model="chatglm")
    # chatglm 插入 6 条平衡 few-shot 后接真实消息
    real_offset = 7
    # user 角色的真实 <system-reminder> 未被破坏
    assert "<system-reminder>Real harness notice</system-reminder>" in out_k[real_offset]["content"]
    # assistant 角色的 <pre> 与假 <system-reminder> 已被清除
    assert "<pre>" not in out_k[real_offset + 1]["content"]
    assert "<system-reminder>" not in out_k[real_offset + 3]["content"]
    assert out_k[real_offset + 3]["content"] == "[omitted]"

    # 追加第 k+1 轮，历史前缀（除临时末尾 user/chatInfo 外）必须与第 k 轮完全字节一致，
    # 且 tail anchor 仅出现在当前轮最后一条 user 消息，绝不写入历史轮次。
    from provider.genai import split_history_messages
    from tools.prompts import ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR, ACTION_TAIL_ANCHOR

    assert out_k[-1]["content"] == "Next step" + ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR
    turn_k1 = turn_k + [
        {"role": "assistant", "content": "All good."},
        {"role": "user", "content": "Another step"},
    ]
    out_k1 = inject_tool_prompt(turn_k1, tools, protocol="action", model="chatglm")
    hist_k = split_history_messages(out_k)
    hist_k1 = split_history_messages(out_k1)
    assert hist_k1[: len(hist_k)] == hist_k
    assert out_k1[len(out_k) - 1] == {"role": "user", "content": "Next step"}
    assert out_k1[-1] == {"role": "user", "content": "Another step" + ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR}
    # qwen-instruct 保持 L1 JSON-in-action 与无 few-shot
    out_qwen = inject_tool_prompt(turn_k, tools, protocol="action", model="qwen-instruct")
    assert out_qwen[-1]["content"] == "Next step" + ACTION_TAIL_ANCHOR


def test_prefix_cache_invariants_sorted_tools_ephemeral_tool_choice_and_tail_anchor():
    from provider.features import prepare_request
    from provider.genai import convert_messages_to_genai_format, split_history_messages
    from tools.prompts import ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR, ACTION_TAIL_ANCHOR, get_action_tail_anchor

    tools_a = [
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Run shell",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read file",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
            },
        },
    ]
    tools_b = [tools_a[2], tools_a[0], tools_a[1]]
    orig_order = [t["function"]["name"] for t in tools_b]

    base_msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "second"},
    ]

    # 1) 工具列表顺序抖动不得改变 system、few-shot 或任何历史消息（各协议均生效，且不修改原列表）
    for proto in ("action", "json", "invoke", "xml"):
        out_a = inject_tool_prompt(base_msgs, tools_a, protocol=proto, model="deepseek-pro")
        out_b = inject_tool_prompt(base_msgs, tools_b, protocol=proto, model="deepseek-pro")
        assert out_a == out_b
    assert [t["function"]["name"] for t in tools_b] == orig_order

    # 2) 切换 tool_choice 时 system + history 必须字节级完全一致，指令只追加到最后一条 user（chatInfo）
    for proto in ("action", "json", "invoke", "xml"):
        out_auto = inject_tool_prompt(base_msgs, tools_a, tool_choice=None, protocol=proto, model="chatglm")
        out_req = inject_tool_prompt(base_msgs, tools_a, tool_choice="required", protocol=proto, model="chatglm")
        out_one = inject_tool_prompt(
            base_msgs,
            tools_a,
            tool_choice={"type": "function", "function": {"name": "Bash"}},
            protocol=proto,
            model="chatglm",
        )
        assert out_auto[0] == out_req[0] == out_one[0]
        assert split_history_messages(out_auto) == split_history_messages(out_req) == split_history_messages(out_one)
        assert "action_policy" not in out_req[0]["content"]
        assert "You MUST call" not in out_req[0]["content"]
        assert "action_policy" not in out_one[0]["content"]
        assert "You MUST call" not in out_one[0]["content"]
        if proto == "action":
            chatglm_anchor = get_action_tail_anchor("chatglm")
            assert chatglm_anchor == ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR
            assert "[action_policy=required]" in out_req[-1]["content"]
            assert 'named "Bash"' in out_one[-1]["content"]
            assert out_auto[-1]["content"].endswith(chatglm_anchor)
            assert out_req[-1]["content"].endswith(chatglm_anchor)
            assert out_one[-1]["content"].endswith(chatglm_anchor)
        elif proto in ("json", "invoke"):
            assert "[action_policy=required]" in out_req[-1]["content"]
            assert 'named "Bash"' in out_one[-1]["content"]
            assert ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR not in out_auto[-1]["content"]
            assert ACTION_TAIL_ANCHOR not in out_auto[-1]["content"]
        else:
            assert "You MUST call at least one tool" in out_req[-1]["content"]
            assert 'tool named "Bash"' in out_one[-1]["content"]
            assert ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR not in out_auto[-1]["content"]
            assert ACTION_TAIL_ANCHOR not in out_auto[-1]["content"]

    # tool_choice="none" 不应追加任何 tail anchor
    out_none = inject_tool_prompt(base_msgs, tools_a, tool_choice="none", protocol="action", model="chatglm")
    assert ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR not in out_none[-1]["content"]
    assert ACTION_TAIL_ANCHOR not in out_none[-1]["content"]
    assert out_none[-1]["content"] == "second"

    # 3) tail anchor 仅挂在最后一条 user 消息，跨 3 轮对话 history 严格单调递增、字节一致
    turn1 = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "u1"}]
    turn2 = turn1 + [{"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}]
    turn3 = turn2 + [{"role": "assistant", "content": "a2"}, {"role": "user", "content": "u3"}]
    h1 = split_history_messages(inject_tool_prompt(turn1, tools_a, protocol="action", model="deepseek-pro"))
    h2 = split_history_messages(inject_tool_prompt(turn2, tools_a, protocol="action", model="deepseek-pro"))
    h3 = split_history_messages(inject_tool_prompt(turn3, tools_a, protocol="action", model="deepseek-pro"))
    assert h2[: len(h1)] == h1
    assert h3[: len(h2)] == h2
    assert all(
        ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR not in flatten_message_content(m.get("content", ""))
        and ACTION_TAIL_ANCHOR not in flatten_message_content(m.get("content", ""))
        for m in h3
    )

    # 4) 多模态最后一条 user 消息（text + image_url / 纯 image_url / text + file）不破坏附件块
    img_url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    mm_msgs = [
        {"role": "system", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect screenshot"},
                {"type": "image_url", "image_url": {"url": img_url}},
            ],
        },
    ]
    mm_injected = inject_tool_prompt(mm_msgs, tools_a, tool_choice="required", protocol="action", model="chatglm")
    assert isinstance(mm_injected[-1]["content"], list)
    assert any(p.get("type") == "image_url" and p["image_url"]["url"] == img_url for p in mm_injected[-1]["content"])
    prepared, opts = prepare_request(mm_injected, "chatglm", None, {"messages": mm_msgs}, "chat")
    assert opts["imageUrls"] == [img_url]
    chat_info = convert_messages_to_genai_format(prepared)
    assert chat_info.startswith("Inspect screenshot")
    assert "[action_policy=required]" in chat_info
    assert chat_info.endswith(ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR)

    # 纯图片（无文本）消息仍能安全附带默认提示 + tail anchor 并提取图片
    img_only_msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}]},
    ]
    img_only_injected = inject_tool_prompt(img_only_msgs, tools_a, protocol="action", model="chatglm")
    prepared_img_only, opts_img_only = prepare_request(
        img_only_injected, "chatglm", None, {"messages": img_only_msgs}, "chat"
    )
    assert opts_img_only["imageUrls"] == [img_url]
    img_only_chat_info = convert_messages_to_genai_format(prepared_img_only)
    assert "请分析所附内容。" in img_only_chat_info
    assert img_only_chat_info.endswith(ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR)

    # 空文本无附件的非法请求仍由 prepare_request 拦截为 ValueError
    empty_injected = inject_tool_prompt(
        [{"role": "system", "content": "Be concise."}, {"role": "user", "content": ""}],
        tools_a,
        protocol="action",
        model="chatglm",
    )
    assert empty_injected[-1]["content"] == ""
    import pytest
    with pytest.raises(ValueError, match="没有文本或附件"):
        prepare_request(empty_injected, "chatglm", None, {}, "chat")
