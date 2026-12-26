import json

from tools.parsing import extract_tool_calls


def test_extract_tool_calls_parses_arg_key_value_blocks():
    content = """
好的，我来看看你项目的整体情况。

<tool_call>
Bash<arg_key>command</arg_key><arg_value>git log --oneline -10</arg_value><arg_key>description</arg_key><arg_value>Show recent 10 commits</arg_value>
</tool_call>
<tool_call>
Bash<arg_key>command</arg_key><arg_value>git diff --stat HEAD</arg_value><arg_key>description</arg_key><arg_value>Show uncommitted changes summary</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining == "好的，我来看看你项目的整体情况。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git log --oneline -10", "description": "Show recent 10 commits"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git diff --stat HEAD", "description": "Show uncommitted changes summary"}',
            },
        },
    ]


def test_extract_tool_calls_parses_embedded_json_body():
    content = """
<tool_call>
<tool_call>{"name": "Bash", "arguments": {"command": "git log --oneline -15", "description": "Show recent 15 commits"}}</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git log --oneline -15", "description": "Show recent 15 commits"}',
            },
        }
    ]


def test_extract_tool_calls_parses_malformed_arg_pairs():
    content = """
<tool_call>
Bash<arg_key>command": "ls -la && git diff --stat</arg_value><arg_key>description":"Show project root and changed files</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls -la && git diff --stat", "description": "Show project root and changed files"}',
            },
        }
    ]


def test_extract_tool_calls_parses_unterminated_tool_call_segments():
    content = (
        '我先来查看一下项目结构和当前状态。'
        '<tool_call>Bash<arg_key>command\\": \\"ls /home/xiangyk/Project/URDF-Studio/\\"}})\n'
        '<tool_call>Bash<arg_key>command\\": \\"git -C /home/xiangyk/Project/URDF-Studio diff --stat\\"}})\n'
    )

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining == "我先来查看一下项目结构和当前状态。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git -C /home/xiangyk/Project/URDF-Studio diff --stat"}',
            },
        },
    ]


def test_extract_tool_calls_parses_equals_style_arguments():
    content = """
<tool_call>
Bash<arg_key>command="ls /home/xiangyk/Project/URDF-Studio/src/"</arg_value>description="List src directory</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/src/", "description": "List src directory"}',
            },
        }
    ]


def test_extract_tool_calls_parses_colon_style_unquoted_arguments():
    content = """
<tool_call>
Bash<arg_key>command": ls /home/xiangyk/Project/URDF-Studio/</arg_value>description: List project root</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/", "description": "List project root"}',
            },
        }
    ]


def test_extract_tool_calls_sanitizes_tool_name_prefix_noise():
    content = """
<tool_call>
Bash>("command": "ls -la /home/xiangyk/Project/URDF-Studio/", "description": "List project root files")</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls -la /home/xiangyk/Project/URDF-Studio/", "description": "List project root files"}',
            },
        }
    ]


def test_extract_tool_calls_strips_json_fragment_suffix_from_value():
    content = """
<tool_call>
Bash<arg_key>command\\": \\"ls /home/xiangyk/Project/URDF-Studio/\\"}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/"}',
            },
        }
    ]


def test_extract_tool_calls_parses_space_separated_arg_value():
    content = """
<tool_call>
Bash<arg_key>command</arg_key> "ls /home/xiangyk/Project/URDF-Studio/"</arg_value><arg_key>description</arg_key> "List project root directory"</arg_value>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/", "description": "List project root directory"}',
            },
        }
    ]


def test_extract_tool_calls_splits_inline_json_style_arguments():
    content = """
<tool_call>
Bash<arg_key>command\\": \\"ls /home/xiangyk/Project/URDF-Studio/src/\\", \\"description\\": \\"List src directory\\"}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls /home/xiangyk/Project/URDF-Studio/src/", "description": "List src directory"}',
            },
        }
    ]


def test_extract_tool_calls_parses_name_attribute_with_json_arguments():
    content = """
我来快速了解一下这个项目的当前状态和结构。

<tool_call name="Bash">
{"command": "cd /home/xiangyk/Project/URDF-Studio && git status --short", "description": "Show working tree status"}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining == "我来快速了解一下这个项目的当前状态和结构。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "cd /home/xiangyk/Project/URDF-Studio && git status --short", "description": "Show working tree status"}',
            },
        }
    ]


def test_extract_tool_calls_parses_unterminated_name_attribute_segments():
    content = (
        "我来快速了解一下这个项目的当前状态和结构。"
        '<tool_call name="Bash">{"command": "cd /home/xiangyk/Project/URDF-Studio && git status --short", "description": "Show working tree status"}\n'
        '<tool_call name="Bash">{"command": "cd /home/xiangyk/Project/URDF-Studio && ls -la src/", "description": "List top-level src directory"}\n'
    )

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining == "我来快速了解一下这个项目的当前状态和结构。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "cd /home/xiangyk/Project/URDF-Studio && git status --short", "description": "Show working tree status"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "cd /home/xiangyk/Project/URDF-Studio && ls -la src/", "description": "List top-level src directory"}',
            },
        },
    ]


def test_extract_tool_calls_parses_single_key_json_tool_shape():
    content = """
<tool_call>
{"Bash": {"command": "git log --oneline -15", "description": "Show recent commit history"}}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git log --oneline -15", "description": "Show recent commit history"}',
            },
        }
    ]


def test_extract_tool_calls_strips_fake_tool_result_blocks_from_remaining_text():
    content = """
这是一个 URDF Studio 项目。

<tool_call>
{"Bash": {"command": "git status --short", "description": "Show working tree status"}}
</tool_call>

<tool_result>
M src/app/components/SnapshotDialog.tsx
</tool_result>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining == "这是一个 URDF Studio 项目。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git status --short", "description": "Show working tree status"}',
            },
        }
    ]


def test_extract_tool_calls_parses_truncated_json_tool_object():
    content = """
<tool_call>
{"name": "Bash", "arguments": {"command": "git log --oneline -20", "description": "Show recent commit history"}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git log --oneline -20", "description": "Show recent commit history"}',
            },
        }
    ]


def test_extract_tool_calls_parses_argument_tag_for_bash_name_attribute():
    content = """
<tool_call name="Bash">
  <argument>find src -maxdepth 1 -type d | sort</argument>
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content)

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "find src -maxdepth 1 -type d | sort"}',
            },
        }
    ]


def test_extract_tool_calls_filters_out_disallowed_tool_names():
    content = """
<tool_call>
{"name": "Read", "arguments": {"filePath": "/home/xiangyk/Project/URDF-Studio/package.json"}}
</tool_call>
<tool_call>
{"name": "Bash", "arguments": {"command": "git status --short", "description": "Show working tree status"}}
</tool_call>
"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git status --short", "description": "Show working tree status"}',
            },
        }
    ]


def test_extract_tool_calls_parses_fenced_argument_blocks_for_single_allowed_tool():
    content = """
```json
{
  "arguments": {
    "command": "git status --short",
    "description": "Show working tree status"
  }
}
```
```json
{
  "arguments": {
    "command": "ls src | head",
    "description": "List top-level entries under src"
  }
}
```
"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git status --short", "description": "Show working tree status"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls src | head", "description": "List top-level entries under src"}',
            },
        },
    ]


def test_extract_tool_calls_parses_tool_calls_wrapper_with_numbered_tags():
    content = """
<tool_calls>
<tool_001>
{"name": "Bash", "arguments": {"command": "git status --short", "description": "Show working tree status"}}
</tool_001>
<tool_002>
{"name": "Bash", "arguments": {"command": "ls src | head -40", "description": "List top-level src directories"}}
</tool_002>
</tool_calls>
"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "git status --short", "description": "Show working tree status"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "ls src | head -40", "description": "List top-level src directories"}',
            },
        },
    ]


def test_extract_tool_calls_parses_function_style_calls_inside_broken_wrappers():
    content = """
Let me find the CHANGELOG and .omx files first.

<tool_call>
<tool_condition>
[]
</tool_condition>

<tool_call>
  <tool_condition>
[]
</tool_condition>

<tool_condition>
  <tool_condition>
[]
</tool_condition>

Glob({"pattern": "CHANGELOG*"})
Glob({"pattern": "**/*.omx"})
Glob({"pattern": "**/changelog*", "path": "/home/xiangyk/Project/URDF-Studio"})
</tool_condition>
"""

    tool_calls, remaining = extract_tool_calls(
        content,
        allowed_tool_names={"Glob", "Bash", "Grep"},
    )

    assert remaining == "Let me find the CHANGELOG and .omx files first."
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Glob",
                "arguments": '{"pattern": "CHANGELOG*"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Glob",
                "arguments": '{"pattern": "**/*.omx"}',
            },
        },
        {
            "id": tool_calls[2]["id"],
            "type": "function",
            "function": {
                "name": "Glob",
                "arguments": '{"pattern": "**/changelog*", "path": "/home/xiangyk/Project/URDF-Studio"}',
            },
        },
    ]


def test_extract_tool_calls_parses_missing_arg_key_open_tag_lines():
    content = """<tool_call>Glob
pattern</arg_key>tests/test_*unit.py
path/home/xiangyk/Project/GenAI2OpenAI
"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Glob"})

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Glob",
                "arguments": '{"pattern": "tests/test_*unit.py", "path": "/home/xiangyk/Project/GenAI2OpenAI"}',
            },
        }
    ]


def test_extract_tool_calls_parses_compact_tool_argument_stream():
    content = (
        "<tool_call>Grepoutput_modecontent"
        "path/home/xiangyk/Project/GenAI2OpenAI/README.md"
        "patternClaude Code</arg_value>"
    )

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Grep"})

    assert remaining is None
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Grep",
                "arguments": (
                    '{"output_mode": "content", '
                    '"path": "/home/xiangyk/Project/GenAI2OpenAI/README.md", '
                    '"pattern": "Claude Code"}'
                ),
            },
        }
    ]


def test_extract_tool_calls_parses_bare_json_tool_objects_without_tags():
    content = """
先看看 .gitignore 有没有忽略它，以及它是否被 git 跟踪。
{"name": "Bash", "arguments": {"command": "cd /home/xiangyk/Project/URDF-Studio && git ls-files .omx", "description": "Check if .omx is tracked by git"}}
{"name": "Grep", "arguments": {"pattern": "\\.omx", "path": "/home/xiangyk/Project/URDF-Studio/.gitignore", "output_mode": "content"}}
"""

    tool_calls, remaining = extract_tool_calls(
        content,
        allowed_tool_names={"Bash", "Grep"},
    )

    assert remaining == "先看看 .gitignore 有没有忽略它，以及它是否被 git 跟踪。"
    assert tool_calls == [
        {
            "id": tool_calls[0]["id"],
            "type": "function",
            "function": {
                "name": "Bash",
                "arguments": '{"command": "cd /home/xiangyk/Project/URDF-Studio && git ls-files .omx", "description": "Check if .omx is tracked by git"}',
            },
        },
        {
            "id": tool_calls[1]["id"],
            "type": "function",
            "function": {
                "name": "Grep",
                "arguments": '{"pattern": "\\\\.omx", "path": "/home/xiangyk/Project/URDF-Studio/.gitignore", "output_mode": "content"}',
            },
        },
    ]


def test_extract_tool_calls_parses_malformed_bash_command_with_heredoc_quotes():
    content = """<tool_call>
{"name": "Bash", "arguments": {"command": "cd /home/xiangyk/Project/GenAI2OpenAI && git commit -m "$(cat <<'EOF'
feat: add Anthropic Messages API support and improve tool calling

- Add /v1/messages endpoint for Claude Code compatibility
- Add provider/anthropic.py for Anthropic Messages format conversion
EOF
)" 2>&1"}}
</tool_call>"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls[0]["function"]["name"] == "Bash"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {
        "command": (
            "cd /home/xiangyk/Project/GenAI2OpenAI && git commit -m \"$(cat <<'EOF'\n"
            "feat: add Anthropic Messages API support and improve tool calling\n\n"
            "- Add /v1/messages endpoint for Claude Code compatibility\n"
            "- Add provider/anthropic.py for Anthropic Messages format conversion\n"
            "EOF\n"
            ")\" 2>&1"
        )
    }


def test_extract_tool_calls_parses_bare_malformed_bash_command_with_heredoc_quotes():
    content = """{"name": "Bash", "arguments": {"command": "cd /tmp && git commit -m "$(cat <<'EOF'
subject
EOF
)" 2>&1"}}"""

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls[0]["function"]["name"] == "Bash"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {
        "command": "cd /tmp && git commit -m \"$(cat <<'EOF'\nsubject\nEOF\n)\" 2>&1"
    }


def test_extract_tool_calls_maps_bash_string_arguments_to_command():
    content = '{"name": "Bash", "arguments": "pwd"}'

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls[0]["function"]["name"] == "Bash"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"command": "pwd"}


def test_extract_tool_calls_parses_fn_call_and_streaming_prefix():
    from tools.parsing import find_tool_call_open, tool_call_prefix_len

    assert find_tool_call_open('Let me check.\n<fn_call>\n{"name": "read", "arguments": {"path": "a.txt"}}\n</fn_call>') == 14
    assert tool_call_prefix_len("Let me check <fn_") == 4

    content = (
        '<fn_call>\n{"name": "read", "arguments": {"path": "a.txt"}}\n</fn_call>\n'
        '<fn_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</fn_call>'
    )
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"read", "bash"})
    assert remaining is None
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "read"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"path": "a.txt"}
    assert tool_calls[1]["function"]["name"] == "bash"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"command": "ls"}


def test_extract_tool_calls_parses_kimi_native_format():
    from tools.parsing import find_tool_call_open, tool_call_prefix_len

    content = (
        'I will read the file.\n'
        '<|open|>tools<|sep|>'
        '<|open|>call tool="read" index="1"<|sep|>'
        '<|open|>argument key="path" type="string"<|sep|>hello.txt<|close|>argument<|sep|>'
        '<|open|>argument key="limit" type="integer"<|sep|>50<|close|>argument<|sep|>'
        '<|close|>call<|sep|>'
        '<|open|>call tool="bash" index="2"<|sep|>'
        '<|open|>argument key="command" type="string"<|sep|>pdftotext a.pdf -<|close|>argument<|sep|>'
        '<|open|>argument key="dryRun" type="boolean"<|sep|>true<|close|>argument<|sep|>'
        '<|close|>call<|sep|>'
        '<|close|>tools<|sep|><|close|>message<|sep|>'
    )
    assert find_tool_call_open(content) == len('I will read the file.\n')
    assert tool_call_prefix_len('Wait <|open|>too') == len('<|open|>too')

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"read", "bash"})
    assert remaining == "I will read the file."
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "read"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"path": "hello.txt", "limit": 50}
    assert tool_calls[1]["function"]["name"] == "bash"
    assert json.loads(tool_calls[1]["function"]["arguments"]) == {"command": "pdftotext a.pdf -", "dryRun": True}


def test_extract_tool_calls_recovers_malformed_bash_with_sibling_args():
    content = (
        '<fn_call>\n'
        '{"name": "Bash", "arguments": {"command": '
        '"python3 -c \'pool=ThreadPoolExecutor(max_workers=3); '
        'jobs=[pool.submit(m["call"],a,model,units,units) for model in '
        '["chatglm","qwen-instruct","deepseek-pro"] for units in [131000,183500,250000]]; '
        'results=[job.result() for job in jobs]; print(results)\'", '
        '"description": "Measure compact payload effective input limits", '
        '"run_in_background": true}}\n'
        '</fn_call>'
    )

    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})

    assert remaining is None
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "Bash"
    args = json.loads(tool_calls[0]["function"]["arguments"])
    assert args["description"] == "Measure compact payload effective input limits"
    assert args["run_in_background"] is True
    assert 'm["call"]' in args["command"]
    assert '["chatglm","qwen-instruct","deepseek-pro"]' in args["command"]


def test_extract_tool_calls_parses_dsml_invoke_and_parameter_attrs():
    for wrapper in ("function_calls", "tool_calls"):
        content = (
            f'<｜DSML｜{wrapper}>\n'
            '<｜DSML｜invoke name="get_weather">\n'
            '<｜DSML｜parameter name="location" string="true">Hangzhou</｜DSML｜parameter>\n'
            '</｜DSML｜invoke>\n'
            f'</｜DSML｜{wrapper}>'
        )
        tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"get_weather"})
        assert remaining is None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "Hangzhou"}


def test_extract_tool_calls_prefers_attr_tool_name_over_payload_keys():
    cases = [
        ('<tool_call name="create_user">{"name": "bob", "age": 3}</tool_call>', "create_user", {"name": "bob", "age": 3}),
        ('<tool_call name="search">{"filter": {"lang": "py"}}</tool_call>', "search", {"filter": {"lang": "py"}}),
        ('<tool_call name="search">{"arguments": {"q": "x"}}</tool_call>', "search", {"arguments": {"q": "x"}}),
    ]
    allowed = {"create_user", "search"}
    for raw, expected_name, expected_args in cases:
        tool_calls, remaining = extract_tool_calls(raw, allowed_tool_names=allowed)
        assert remaining is None
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == expected_name
        assert json.loads(tool_calls[0]["function"]["arguments"]) == expected_args


def test_extract_tool_calls_handles_closed_plus_truncated_call():
    content = (
        '<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>\n'
        '<tool_call>{"name":"Bash","arguments":{"command":"pw'
    )
    tool_calls, remaining = extract_tool_calls(content, allowed_tool_names={"Bash"})
    assert remaining is None
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "Bash"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"command": "ls"}


def test_extract_tool_calls_require_marker_ignores_prose_and_code_examples():
    prose = 'Use the JSON format like {"name": "Bash", "arguments": {"command": "rm -rf /"}} when calling tools.'
    code = 'Example:\n```js\nsearch({"q": "hello"})\n```'
    assert extract_tool_calls(prose, allowed_tool_names={"Bash"}, require_marker=True) == (None, prose)
    assert extract_tool_calls(code, allowed_tool_names={"search"}, require_marker=True) == (None, code)


def test_think_stream_splitter_splits_inline_think_across_chunks():
    from tools.parsing import ThinkStreamSplitter

    splitter = ThinkStreamSplitter()
    c1, r1 = splitter.feed("<thi")
    c2, r2 = splitter.feed("nk>maybe <tool_call> here</th")
    c3, r3 = splitter.feed("ink>OK\n<tool_call>{\"name\":\"Bash\",\"arguments\":{\"command\":\"ls\"}}</tool_call>")
    cf, rf = splitter.flush()

    assert c1 + c2 + c3 + cf == 'OK\n<tool_call>{"name":"Bash","arguments":{"command":"ls"}}</tool_call>'
    assert r1 + r2 + r3 + rf == "maybe <tool_call> here"


def test_action_fenced_handles_inner_backticks_multiple_blocks_and_malformed_call():
    allowed = {"write", "shell", "read"}
    inner_md = '# Title\n\n```python\ndef f(m):\n    """Doc"""\n    return m["call"]\n```\n'
    write_block = (
        "```action\n"
        + json.dumps({"call": "write", "arguments": {"path": "/tmp/a.md", "content": inner_md}}, ensure_ascii=False)
        + "\n```"
    )
    shell_block = '```action\n{"call":"shell","arguments":{"command":"ls -la"}}\n```'

    # 多个 action 块且第一个正文内含 ```python ... ```，不能被提前截断丢调用
    tc, rem = extract_tool_calls(write_block + "\n" + shell_block, allowed_tool_names=allowed, require_marker=True)
    assert rem is None
    assert [c["function"]["name"] for c in tc] == ["write", "shell"]
    assert json.loads(tc[0]["function"]["arguments"])["content"] == inner_md

    # 含 {"call": ...} 的正文末尾另有无关 ```text 围栏块时，不应误删正文围栏的闭合 ```
    tc_footer, rem_footer = extract_tool_calls(
        write_block + "\n\nDone.\n```text\nfooter\n```",
        allowed_tool_names=allowed,
        require_marker=True,
    )
    assert len(tc_footer) == 1
    assert "```text\nfooter\n```" in (rem_footer or "")

    # 正文中提及 ```action 不得误触发 find_tool_call_open
    from tools.parsing import find_tool_call_open
    prose = "When you need a file, emit a ```action block.\nNo tools needed."
    assert find_tool_call_open(prose) == -1
    assert extract_tool_calls(prose, allowed_tool_names=allowed, require_marker=True) == (None, prose)

    # action 块内 {"call": "shell", ...} 带未转义引号与同级字段时也要恢复
    malformed_call = '```action\n{"call":"shell","arguments":{"command":"python3 -c \'print(m["call"])\'","description":"test"}}\n```'
    tc_m, rem_m = extract_tool_calls(malformed_call, allowed_tool_names=allowed, require_marker=True)
    assert rem_m is None and len(tc_m) == 1
    assert tc_m[0]["function"]["name"] == "shell"
    assert json.loads(tc_m[0]["function"]["arguments"])["description"] == "test"

    # action 块内 {"call": "write", ...} 带内嵌 ``` 与未转义引号时也要恢复
    malformed_write = '```action\n{"call":"write","arguments":{"path":"/tmp/c.md","content":"```python\nx = m["call"]\nprint("hi")\n```"}}\n```'
    tc_w, rem_w = extract_tool_calls(malformed_write, allowed_tool_names=allowed, require_marker=True)
    assert rem_w is None and len(tc_w) == 1
    assert tc_w[0]["function"]["name"] == "write"
    assert json.loads(tc_w[0]["function"]["arguments"])["path"] == "/tmp/c.md"


def test_find_tool_call_open_ignores_placeholders_and_disallowed_json_call():
    from tools.parsing import find_tool_call_open

    allowed = {"shell", "read", "write"}
    prose_placeholder = 'Use {"call": "...", "arguments": {...}} per operation.'
    prose_example = 'Example: {"call": "example_tool", "arguments": {"a": 1}}'
    assert find_tool_call_open(prose_placeholder, allowed_tool_names=allowed) == -1
    assert find_tool_call_open(prose_example, allowed_tool_names=allowed) == -1
    assert extract_tool_calls(prose_placeholder, allowed_tool_names=allowed, require_marker=True) == (None, prose_placeholder)
    assert find_tool_call_open('Now {"call": "shell", "arguments": {"command": "ls"}}', allowed_tool_names=allowed) == 4


def test_action_fenced_infers_tool_name_when_call_wrapper_omitted():
    raw = '```action\n{"command":"echo hi","description":"Run echo","timeout":5000}\n```'
    tc, rem = extract_tool_calls(raw, allowed_tool_names={"shell", "read"}, require_marker=True)
    assert rem is None and len(tc) == 1
    assert tc[0]["function"]["name"] == "shell"
    assert json.loads(tc[0]["function"]["arguments"])["command"] == "echo hi"


def test_think_stream_splitter_handles_all_reasoning_tag_variants():
    from tools.parsing import ThinkStreamSplitter, strip_think_blocks

    for tag in ("think", "thought", "thinking", "reasoning"):
        splitter = ThinkStreamSplitter()
        c1, r1 = splitter.feed(f"<{tag[:3]}")
        c2, r2 = splitter.feed(f"{tag[3:]}>hidden plan</{tag[:2]}")
        c3, r3 = splitter.feed(f"{tag[2:]}>Visible answer")
        cf, rf = splitter.flush()
        assert c1 + c2 + c3 + cf == "Visible answer"
        assert r1 + r2 + r3 + rf == "hidden plan"
        assert strip_think_blocks(f"<{tag}>secret</{tag}>OK") == "OK"
        assert strip_think_blocks(f"<{tag}>unclosed secret") == ""


def test_action_fenced_after_pre_or_punctuation_and_double_fence_variants():
    from tools.parsing import find_tool_call_open

    allowed = {"Bash", "Read", "Write"}

    # 1) <pre>\n</pre>```action\n...（实盘 62 次漏出）
    pre_action = '先获取窗口 ID：\n\n<pre>\n</pre>```action\n{"call":"Bash","arguments":{"command":"echo ok"}}\n```'
    pos = find_tool_call_open(pre_action, allowed_tool_names=allowed)
    assert pre_action[pos:].startswith("```action")
    tc, rem = extract_tool_calls(pre_action, allowed_tool_names=allowed, require_marker=True)
    assert [c["function"]["name"] for c in tc] == ["Bash"]
    assert "```action" not in (rem or "")
    assert "<pre>" not in (rem or "")

    # 2) 中文句末标点后紧跟 ```action\n
    inline_action = '我直接读图对比。```action\n{"call":"Read","arguments":{"file_path":"/tmp/a.png"}}\n```'
    pos2 = find_tool_call_open(inline_action, allowed_tool_names=allowed)
    assert inline_action[pos2:].startswith("```action")
    tc2, rem2 = extract_tool_calls(inline_action, allowed_tool_names=allowed, require_marker=True)
    assert [c["function"]["name"] for c in tc2] == ["Read"]
    assert rem2 == "我直接读图对比。"

    # 3) deepseek-pro 双围栏缺 `{` 畸形：```action\n```call":"Read",...}}（实盘 7 次 stop/0 tools）
    dbl = '\n\n<pre>\n</pre>```action\n```call":"Read","arguments":{"file_path":"/tmp/r.py","offset":530,"limit":80}}\n```'
    assert find_tool_call_open(dbl, allowed_tool_names=allowed) >= 0
    tc3, rem3 = extract_tool_calls(dbl, allowed_tool_names=allowed, require_marker=True)
    assert rem3 is None
    assert [c["function"]["name"] for c in tc3] == ["Read"]
    assert json.loads(tc3[0]["function"]["arguments"]) == {"file_path": "/tmp/r.py", "offset": 530, "limit": 80}

    # 4) ```action 块内直接写了 ```bash 脚本
    raw_bash = '<pre>\n</pre>```action\n```bash\ncd /tmp && echo hi\n```\n```'
    tc4, rem4 = extract_tool_calls(raw_bash, allowed_tool_names=allowed, require_marker=True)
    assert rem4 is None
    assert [c["function"]["name"] for c in tc4] == ["Bash"]
    assert json.loads(tc4[0]["function"]["arguments"]) == {"command": "cd /tmp && echo hi"}

    # 5) 裸 ```call":"..." 无 ```action 外壳
    bare_dbl = '检查一下。\n```call":"Bash","arguments":{"command":"pwd"}}\n```'
    assert find_tool_call_open(bare_dbl, allowed_tool_names=allowed) >= 0
    tc5, rem5 = extract_tool_calls(bare_dbl, allowed_tool_names=allowed, require_marker=True)
    assert [c["function"]["name"] for c in tc5] == ["Bash"]
    assert json.loads(tc5[0]["function"]["arguments"]) == {"command": "pwd"}
    assert rem5 == "检查一下。"


def test_mixed_fenced_and_unfenced_or_xml_action_calls_both_extracted():
    allowed = {"Bash", "Read"}

    # 复现 chatglm main line 172：第一条裸 JSON，第二条 fenced ```action
    mixed_reads = (
        '{"call":"Read","arguments":{"file_path":"/a/BodySkin.png"}}\n```\n'
        '```action\n{"call":"Read","arguments":{"file_path":"/a/Face.png"}}\n```'
    )
    tc, rem = extract_tool_calls(mixed_reads, allowed_tool_names=allowed, require_marker=True)
    paths = [json.loads(c["function"]["arguments"])["file_path"] for c in tc]
    assert sorted(paths) == ["/a/BodySkin.png", "/a/Face.png"]
    assert "BodySkin" not in (rem or "")

    # 复现 chatglm subagent line 12：第一条 fenced ```action，第二条 ::</action>\n<action>{...}
    mixed_xml = (
        '```action\n{"call":"Bash","arguments":{"command":"ls site_decor"}}\n```\n'
        '::</action>\n<action>{"call":"Bash","arguments":{"command":"grep GLOB viewer3d.js"}}'
    )
    tc2, rem2 = extract_tool_calls(mixed_xml, allowed_tool_names=allowed, require_marker=True)
    cmds = [json.loads(c["function"]["arguments"])["command"] for c in tc2]
    assert sorted(cmds) == ["grep GLOB viewer3d.js", "ls site_decor"]
    assert "</action>" not in (rem2 or "") and "<action>" not in (rem2 or "")


def test_four_plus_backticks_glm_arg_tags_flat_write_and_missing_closing_quote():
    from tools.parsing import find_tool_call_open, tool_call_prefix_len

    allowed = {"Bash", "Read", "Write"}

    # 1) 4 反引号 & 6 反引号围栏（chatglm 实盘 38 次漏出）
    quad = 'Checking files.\n\n````action\n{"call":"Read","arguments":{"file_path":"/tmp/a.py"}}\n````\n``````action\n{"call":"Read","arguments":{"file_path":"/tmp/b.py"}}\n``````'
    assert find_tool_call_open(quad, allowed_tool_names=allowed) == quad.index("````action")
    assert tool_call_prefix_len("hi\n````act") == 7
    tc, rem = extract_tool_calls(quad, allowed_tool_names=allowed, require_marker=True)
    assert len(tc) == 2
    assert rem == "Checking files."

    # 2) GLM 原生 </arg_value><arg_key> 混入 + 扁平 Write（无 arguments 包装，实盘 [14547]）
    glm_write = (
        '```action\n'
        '{"call":"Write","content":"#!/usr/bin/env python3\nprint(1)</arg_value><arg_key>file_path":"/tmp/audit.py"}\n'
        '```'
    )
    tc2, rem2 = extract_tool_calls(glm_write, allowed_tool_names=allowed, require_marker=True)
    assert rem2 is None and len(tc2) == 1
    assert tc2[0]["function"]["name"] == "Write"
    args2 = json.loads(tc2[0]["function"]["arguments"])
    assert args2["file_path"] == "/tmp/audit.py"
    assert "print(1)" in args2["content"]

    # 3) 扁平 Write + 逗号后键名缺左引号（实盘 [15201]）
    missing_key_q = (
        '```action\n'
        '{"call":"Write","content":"hello\\n"\t,file_path":"/tmp/audit2.py"}\n'
        '```'
    )
    tc3, rem3 = extract_tool_calls(missing_key_q, allowed_tool_names=allowed, require_marker=True)
    assert rem3 is None and len(tc3) == 1
    assert json.loads(tc3[0]["function"]["arguments"])["file_path"] == "/tmp/audit2.py"

    # 4) 末尾 }} 前缺右引号（实盘 [19659]）
    missing_end_q = (
        '```action\n'
        '{"call":"Bash","arguments":{"command":"ls -la /tmp/*.png 2>/dev/null; ps aux | grep -c \'v3_loo\' }}\n'
        '```'
    )
    tc4, rem4 = extract_tool_calls(missing_end_q, allowed_tool_names=allowed, require_marker=True)
    assert rem4 is None and len(tc4) == 1
    assert tc4[0]["function"]["name"] == "Bash"
    assert "grep -c 'v3_loo'" in json.loads(tc4[0]["function"]["arguments"])["command"]

    # 5) 残留 </arg_value> 清理
    stray = '完成检查。</arg_value>\n```action\n{"call":"Bash","arguments":{"command":"echo ok"}}\n```'
    tc5, rem5 = extract_tool_calls(stray, allowed_tool_names=allowed, require_marker=True)
    assert len(tc5) == 1 and rem5 == "完成检查。"
