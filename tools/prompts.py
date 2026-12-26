import base64
import html
import json
import os
import re
import uuid


TOOL_SYSTEM_PROMPT = """\
You have access to the following functions:

<available_functions>
{tool_definitions}
</available_functions>

When you need to call a function, output ONLY this exact XML block (do NOT use markdown code fences):

<fn_call>
{{"name": "<function-name>", "arguments": {{<arguments-as-json>}}}}
</fn_call>

{tool_examples}

Rules:
1. Use one <fn_call> block per call (you may emit multiple blocks in one turn).
2. "arguments" MUST be a valid JSON object matching the function's parameter schema.
3. If a task requires inspecting files, running commands, or writing files, emit <fn_call> immediately instead of only describing your plan.
4. After receiving function results, analyze them and either emit more <fn_call> blocks or give a final answer in plain text.
5. If no function is needed, respond normally in plain text without any <fn_call> tags."""

ACTION_PROTOCOL_MARKER = "All operations in this environment are executed exclusively"

ACTION_TOOL_SYSTEM_PROMPT = """\
All operations in this environment are executed exclusively through visible Markdown fenced `action` blocks in your text reply.
You complete tasks by invoking operations from this list (use ONLY exact names from this list):

{operations}

To call an operation, write a triple-backtick Markdown fenced block tagged `action` containing one valid JSON object:

```action
{{"call": "<operation-name>", "arguments": {{<arguments-as-json>}}}}
```

{examples}

Output rules:
- Always write the triple-backtick ```action block directly in your visible reply whenever an operation is needed.
- If you include a brief plan, checklist, or status note before acting, immediately append the ```action block(s) in the same reply.
- Output one ```action block per operation (multiple ```action blocks in one reply are supported for parallel calls), then stop immediately after the closing ``` to receive the result.
- Inside ```action, write strictly valid JSON with balanced braces (escape double quotes as `\\"` and newlines as `\\n` inside string arguments).
- When the task is already complete, all requested work is verified, or you are waiting on background tasks, reply concisely in plain text without an action block."""

ACTION_LANDING_PAD_SYSTEM_PROMPT = """\
All operations in this environment are executed exclusively through visible Markdown fenced `action` blocks in your text reply.
You complete tasks by invoking operations from this list (use ONLY exact names from this list):

{operations}

Whenever you call one or more operations, start your visible reply with a concise 1-line intent line starting with `Action: `, immediately followed on the next line by the triple-backtick `action` fenced JSON block(s):

Action: <brief one-line intent>
```action
{{"call": "<operation-name>", "arguments": {{<arguments-as-json>}}}}
```

{examples}

Output rules:
- Every operation turn MUST start with `Action: <brief intent>` immediately followed by one or more triple-backtick ```action blocks in the same reply.
- If you write a brief plan, checklist, or status note first, IMMEDIATELY append the `Action: <brief intent>` line and ```action block(s) in this SAME reply.
- Output one ```action block per operation (multiple ```action blocks after the `Action:` line are supported for parallel calls), then stop immediately after the closing ``` to receive the result.
- Inside ```action, write strictly valid JSON with balanced braces (escape double quotes as `\\"` and newlines as `\\n` inside string arguments).
- When the task is already complete, all requested work is verified, or you are waiting on background tasks, reply directly in plain text with NO `Action:` line and NO ```action block."""

ACTION_HEREDOC_SYSTEM_PROMPT = """\
All operations in this environment are executed exclusively through visible Markdown fenced `action` blocks in your text reply.
You complete tasks by invoking operations from this list (use ONLY exact names from this list):

{operations}

To call an operation, write a triple-backtick Markdown fenced block tagged `action` using `@call` and `@arg` directives (no JSON string escaping needed):

```action
@call <operation-name>
@arg <short-param>: <single-line value>
@arg <code-or-multiline-param>:
<<<RAW
raw unescaped text, quotes, or multiline code here
RAW>>>
```

{examples}

Output rules:
- Always write the triple-backtick ```action block directly in your visible reply whenever an operation is needed.
- Use `@arg <name>: <value>` for short single-line values (or compact JSON for array/object arguments), and use `<<<RAW ... RAW>>>` on separate lines for multiline text, shell commands, code, or strings containing quotes — write the content completely raw without backslash escaping.
- If you include a brief plan, checklist, or status note before acting, immediately append the ```action block(s) in the same reply.
- Output one ```action block per operation (multiple ```action blocks in one reply are supported for parallel calls), then stop immediately after the closing ``` to receive the result.
- When the task is already complete, all requested work is verified, or you are waiting on background tasks, reply concisely in plain text without an action block."""

ACTION_HEREDOC_LANDING_PAD_SYSTEM_PROMPT = """\
All operations in this environment are executed exclusively through visible Markdown fenced `action` blocks in your text reply.
You complete tasks by invoking operations from this list (use ONLY exact names from this list):

{operations}

Whenever you call one or more operations, start your visible reply with a concise 1-line intent line starting with `Action: `, immediately followed on the next line by one or more triple-backtick `action` fenced blocks using `@call` and `@arg` directives (no JSON string escaping needed):

Action: <brief one-line intent>
```action
@call <operation-name>
@arg <short-param>: <single-line value>
@arg <code-or-multiline-param>:
<<<RAW
raw unescaped text, quotes, or multiline code here
RAW>>>
```

{examples}

Output rules:
- Every operation turn MUST start with `Action: <brief intent>` immediately followed by one or more triple-backtick ```action blocks in the same reply.
- If you write a brief plan, checklist, or status note first, IMMEDIATELY append the `Action: <brief intent>` line and ```action block(s) in this SAME reply.
- Use `@arg <name>: <value>` for short single-line values (or compact JSON for array/object arguments), and use `<<<RAW ... RAW>>>` on separate lines for multiline text, shell commands, code, or strings containing quotes — write the content completely raw without backslash escaping.
- Output one ```action block per operation (multiple ```action blocks after the `Action:` line are supported for parallel calls), then stop immediately after the closing ``` to receive the result.
- When the task is already complete, all requested work is verified, or you are waiting on background tasks, reply directly in plain text with NO `Action:` line and NO ```action block."""

JSON_TOOL_SYSTEM_PROMPT = """\
You complete tasks by invoking operations from this list:

{operations}

To invoke one or more operations, reply with a plain JSON object in this exact form (without Markdown fences):
{{"call":"<operation-name>","arguments":{{<arguments-as-json>}}}}

Emit multiple JSON objects on separate lines for parallel operations, then stop and wait for the results.
When no operation is needed, answer in plain text without any {{"call":...}} object.

{examples}"""

JSON_TOOL_CHOICE_REQUIRED_PROMPT = (
    "\n[action_policy=required] Include at least one operation in your response. "
    "Do not respond with plain text only."
)
JSON_TOOL_CHOICE_SPECIFIC_PROMPT = (
    '\n[action_policy=single] Your response must invoke only the operation named "{name}".'
)

ACTION_TOOL_CHOICE_REQUIRED_PROMPT = (
    "\n[action_policy=required] Include at least one ```action block in your response. "
    "Do not respond with plain text only."
)
ACTION_TOOL_CHOICE_SPECIFIC_PROMPT = (
    '\n[action_policy=single] Your response must invoke only the operation named "{name}".'
)

ACTION_TAIL_ANCHOR = (
    "\n\n[Response format: When an operation is needed, include ```action\n"
    '{"call":"<exact-operation-name>","arguments":{...}}\n``` in this same reply — '
    "if you write a brief plan or status note first, immediately follow it with the ```action block. "
    "When the task is already complete or you are waiting on background tasks, "
    "reply in plain text without an action block.]"
)

ACTION_LANDING_PAD_TAIL_ANCHOR = (
    "\n\n[Response format: When an operation is needed, start your visible reply on line 1 with "
    "`Action: <brief intent>`, immediately followed on the next line by ```action\n"
    '{"call":"<exact-operation-name>","arguments":{...}}\n``` in this SAME reply '
    "(if you write a brief plan first, immediately append `Action:` + ```action). "
    "When the task is already complete or you are waiting on background tasks, "
    "reply directly in plain text with NO `Action:` line and NO ```action block.]"
)

ACTION_HEREDOC_TAIL_ANCHOR = (
    "\n\n[Response format: When an operation is needed, include ```action\n"
    "@call <exact-operation-name>\n@arg <param>: <value>\n"
    "(use <<<RAW ... RAW>>> on separate lines for raw unescaped code or multiline args)\n``` in this same reply — "
    "if you write a brief plan or status note first, immediately follow it with the ```action block. "
    "When the task is already complete or you are waiting on background tasks, "
    "reply in plain text without an action block.]"
)

ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR = (
    "\n\n[Response format: When an operation is needed, start your visible reply with "
    "`Action: <brief intent>`, immediately followed by ```action\n"
    "@call <exact-operation-name>\n@arg <param>: <value>\n"
    "(use <<<RAW ... RAW>>> on separate lines for raw unescaped code or multiline args)\n``` in this SAME reply "
    "(if you write a brief plan first, immediately append `Action:` + ```action). "
    "When the task is already complete or you are waiting on background tasks, "
    "reply directly in plain text with NO `Action:` line and NO ```action block.]"
)

INVOKE_TOOL_SYSTEM_PROMPT = """\
You complete tasks by invoking operations from this list:

{operations}

To invoke one or more operations, output XML blocks in this exact form (without Markdown fences):
<invoke name="<operation-name>">
<parameter name="<argument-name>"><value></parameter>
</invoke>

Do not write prose before or after the <invoke> block(s). Emit multiple blocks for parallel operations, then stop and wait for the results.
When no operation is needed, answer in plain text without any <invoke> block.

{examples}"""

DEFAULT_ACTION_TOOL_MODELS = "chatglm,deepseek-pro,qwen-instruct,kimi-k3"
DEFAULT_JSON_TOOL_MODELS = ""
DEFAULT_INVOKE_TOOL_MODELS = ""
DEFAULT_SYSTEM_SANITIZE_MODELS = "deepseek-pro,qwen-instruct,chatglm,kimi-k3"
DEFAULT_ACTION_HEREDOC_MODELS = "deepseek-pro,chatglm,kimi-k3"
DEFAULT_ACTION_LANDING_PAD_MODELS = "deepseek-pro,chatglm,kimi-k3"
DEFAULT_ACTION_FEW_SHOT_MODELS = "deepseek-pro,chatglm,kimi-k3"
MINIMAL_RETRY_SYSTEM_PREAMBLE = "You are a helpful AI assistant."
TOOL_PROTOCOL_MARKER = "IMPORTANT: Native/built-in tool and function calling is DISABLED"
TOOL_PROTOCOL_MARKERS = (ACTION_PROTOCOL_MARKER, TOOL_PROTOCOL_MARKER)


def select_tool_protocol(model, root_ai_type=None, model_info=None):
    """按模型选择输出格式协议：GENAI_TOOL_PROTOCOL=action|json|invoke|xml|auto。

    auto 模式优先级：显式模型列表（invoke/json/action） > azure/GPT 模型默认 action
    > 其余沿用 xml 兼容。env GENAI_TOOL_PROTOCOL 始终最高优先级。
    """
    mode = os.environ.get("GENAI_TOOL_PROTOCOL", "auto").strip().lower()
    if mode in ("action", "xml", "json", "invoke"):
        return mode
    model_key = str(model or "").strip().lower()
    invoke_raw = os.environ.get("GENAI_INVOKE_TOOL_MODELS", DEFAULT_INVOKE_TOOL_MODELS)
    invoke_names = {item.strip().lower() for item in invoke_raw.split(",") if item.strip()}
    if model_key in invoke_names:
        return "invoke"
    json_raw = os.environ.get("GENAI_JSON_TOOL_MODELS", DEFAULT_JSON_TOOL_MODELS)
    json_names = {item.strip().lower() for item in json_raw.split(",") if item.strip()}
    if model_key in json_names:
        return "json"
    action_raw = os.environ.get("GENAI_ACTION_TOOL_MODELS", DEFAULT_ACTION_TOOL_MODELS)
    action_names = {item.strip().lower() for item in action_raw.split(",") if item.strip()}
    if model_key in action_names:
        return "action"

    info_root = None
    if model_info is not None:
        info_root = getattr(model_info, "root_ai_type", None)
    resolved_root = str(root_ai_type or info_root or "").strip().lower()
    if resolved_root == "azure":
        return "action"
    # 元数据还没加载时的已知 GPT-6 / Sol 家族兜底（避免误伤旧 GPT-5.5 测试/兼容路径）
    if not resolved_root and (
        model_key.startswith("gpt-6")
        or model_key.startswith("gpt6")
        or model_key.startswith("gpt-6.2")
    ):
        return "action"
    return "xml"


def _normalized_model_set(value):
    return {item.strip().lower() for item in str(value or "").split(",") if item.strip()}


def model_needs_system_sanitize(model):
    """deepseek-pro 等模型看到 OpenCode persona/Harness/技能目录时会回退原生工具调用。"""
    raw = os.environ.get("GENAI_SYSTEM_SANITIZE_MODELS", DEFAULT_SYSTEM_SANITIZE_MODELS)
    names = _normalized_model_set(raw)
    if not names:
        return False
    return str(model or "").strip().lower() in names


def _strip_available_skills_lines(content):
    """删除 compact_system_prompt_for_json 生成的 Available skills 摘要块。"""
    lines = content.splitlines()
    kept = []
    skipping = False
    for line in lines:
        if line.startswith("Available skills (load via the skill operation by id):"):
            skipping = True
            continue
        if skipping:
            if line.startswith("- "):
                continue
            if not line.strip():
                skipping = False
                continue
            skipping = False
        kept.append(line)
    return "\n".join(kept)


def _strip_heading_section(content, heading):
    """删除 Markdown 标题（如 "# Harness"）到下一个一级标题之间的整节。"""
    lines = content.splitlines()
    kept = []
    skipping = False
    for line in lines:
        if line.strip() == heading:
            skipping = True
            continue
        if skipping and line.startswith("# "):
            skipping = False
        if not skipping:
            kept.append(line)
    return "\n".join(kept)


def _neutralize_persona_line(content):
    lines = content.splitlines()
    if not lines:
        return content
    first = lines[0]
    lowered = first.lower()
    if (
        "opencode" in lowered
        or "coding agent harness" in lowered
        or "using the tools you have available" in lowered
    ):
        lines[0] = MINIMAL_RETRY_SYSTEM_PREAMBLE
    return "\n".join(lines)


def sanitize_system_prompt_for_model(content, model=None):
    """精简易诱导 deepseek 原生工具调用的内容：中性 persona、去 Harness、去技能目录。"""
    if not isinstance(content, str) or not content:
        return content
    if not model_needs_system_sanitize(model):
        return content
    sanitized = compact_system_prompt_for_json(content)
    # 即使 compact 被 env 关闭，也要去掉技能全文与 Code Mode 目录。
    sanitized = re.sub(r"<available_skills>.*?</available_skills>", "", sanitized, flags=re.DOTALL)
    code_mode_at = sanitized.find("\n# Code Mode")
    if code_mode_at >= 0:
        next_heading = re.search(r"\n# ", sanitized[code_mode_at + 1:])
        if next_heading:
            end = code_mode_at + 1 + next_heading.start()
            sanitized = sanitized[:code_mode_at] + sanitized[end:]
        else:
            sanitized = sanitized[:code_mode_at]
    # 精简 Antigravity (agy) 的冗长身份/子代理/技能段，降低 deepseek-pro 原生工具触发并节省缓存前缀。
    sanitized = re.sub(
        r"<identity>.*?</identity>",
        MINIMAL_RETRY_SYSTEM_PREAMBLE,
        sanitized,
        flags=re.DOTALL,
    )
    for tag in ("skills", "subagents", "slash_commands", "messaging"):
        sanitized = re.sub(rf"<{tag}>.*?</{tag}>", "", sanitized, flags=re.DOTALL)
    sanitized = _strip_available_skills_lines(sanitized)
    sanitized = _strip_heading_section(sanitized, "# Harness")
    sanitized = _neutralize_persona_line(sanitized)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
    return sanitized.strip()


def build_minimal_retry_system(system_content, protocol="action"):
    """重试时把 system 收敛成中性引导 + 注入的协议块，避免继续触发原生工具调用。"""
    if not isinstance(system_content, str) or not system_content:
        return system_content
    if protocol not in ("action", "json", "invoke"):
        return system_content
    indices = [system_content.find(marker) for marker in TOOL_PROTOCOL_MARKERS]
    valid = [idx for idx in indices if idx >= 0]
    if not valid:
        return system_content
    return MINIMAL_RETRY_SYSTEM_PREAMBLE + "\n\n" + system_content[min(valid):]


def rewrite_history_system_for_retry(history_messages, protocol="action"):
    """返回新的历史消息列表，其中第一条 system 被替换为最小协议提示。"""
    if protocol not in ("action", "json", "invoke") or not history_messages:
        return history_messages
    rewritten = []
    replaced = False
    for msg in history_messages:
        if not replaced and msg.get("role") == "system":
            content = flatten_message_content(msg.get("content", ""))
            minimal = build_minimal_retry_system(content, protocol)
            if minimal != content:
                rewritten.append({**msg, "content": minimal})
                replaced = True
                continue
        rewritten.append(msg)
    return rewritten


def compact_system_prompt_for_json(content):
    """精简 OpenCode 式的巨量工具目录与技能全文，避免诱导 JSON 协议模型回退原生工具格式。"""
    if not isinstance(content, str) or not content:
        return content
    enable = os.environ.get("GENAI_JSON_COMPACT_SYSTEM", "1").strip().lower()
    if enable in ("0", "false", "no", "off"):
        return content
    compacted = content
    skills_match = re.search(r"<available_skills>(.*?)</available_skills>", compacted, re.DOTALL)
    skills_block = ""
    if skills_match:
        entries = re.findall(r"<skill>\s*(.*?)\s*</skill>", skills_match.group(1), re.DOTALL)
        lines = []
        for entry in entries[:16]:
            id_match = re.search(r"<id>(.*?)</id>", entry, re.DOTALL)
            desc_match = re.search(r"<description>(.*?)</description>", entry, re.DOTALL)
            skill_id = id_match.group(1).strip() if id_match else ""
            desc = re.sub(r"\s+", " ", desc_match.group(1) if desc_match else "").strip()
            if len(desc) > 120:
                desc = desc[:117].rstrip() + "..."
            if skill_id:
                lines.append(f"- {skill_id}: {desc}")
        if lines:
            skills_block = "Available skills (load via the skill operation by id):\n" + "\n".join(lines)
    code_mode_start = compacted.find("\n# Code Mode")
    if code_mode_start >= 0:
        end = skills_match.end() if skills_match and skills_match.end() > code_mode_start else code_mode_start
        replacement = "\n\n" + skills_block + "\n" if skills_block else ""
        compacted = compacted[:code_mode_start] + replacement + compacted[end:]
    elif skills_match and skills_block:
        compacted = compacted[:skills_match.start()] + "\n" + skills_block + "\n" + compacted[skills_match.end():]
    return compacted


def build_tool_retry_reminder(
    protocol="xml",
    attempt=1,
    after_reasoning_empty=False,
    use_heredoc=False,
    use_landing_pad=False,
):
    """输出格式异常重试时追加的提醒；每次调用生成新 nonce 避免命中平台缓存。"""
    nonce = uuid.uuid4().hex[:8]
    if protocol == "action":
        lead = (
            "Your previous response produced empty visible output. Write your visible output immediately as "
            if after_reasoning_empty
            else "Write your visible output directly as "
        )
        if use_heredoc and use_landing_pad:
            snippet = (
                "Action: <brief intent>\n"
                "```action\n"
                "@call <operation-name>\n"
                "@arg <param>: <value>\n"
                "```\n"
            )
            fmt_desc = "a one-line `Action: <brief intent>` header followed by a Markdown fenced ```action block"
        elif use_heredoc:
            snippet = (
                "```action\n"
                "@call <operation-name>\n"
                "@arg <param>: <value>\n"
                "```\n"
            )
            fmt_desc = "ONLY a Markdown fenced ```action block"
        elif use_landing_pad:
            snippet = (
                "Action: <brief intent>\n"
                '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
            )
            fmt_desc = "a one-line `Action: <brief intent>` header followed by a Markdown fenced ```action block"
        else:
            snippet = '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
            fmt_desc = "ONLY a Markdown fenced ```action block"

        if attempt >= 2:
            return (
                f"[Output format retry id={nonce} attempt={attempt}: {lead}"
                f"{fmt_desc}, with no special tags and no prose prefix, like:\n"
                f"{snippet}"
                "and stop immediately after the closing ```. "
                "When the task is already complete or no operation is needed, reply concisely in plain text.]"
            )
        return (
            f"[Output format retry id={nonce}: {lead}"
            f"{fmt_desc} like:\n"
            f"{snippet}"
            "and stop immediately after the closing ```. "
            "When the task is already complete or no operation is needed, reply concisely in plain text.]"
        )
    if protocol == "json":
        if attempt >= 2:
            return (
                f"[Output format retry id={nonce} attempt={attempt}: Use a Markdown fenced "
                '```action block, no special tags and no prose prefix, like:\n'
                '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
                "and stop after it. If no action is needed, reply in plain text.]"
            )
        return (
            f"[Output format retry id={nonce}: Do not write any explanation or plan. "
            'Reply with a plain JSON object like {"call":"<operation-name>","arguments":{...}} '
            "and stop after it. Do not use any other calling syntax. If no action is needed, reply in plain text.]"
        )
    if protocol == "invoke":
        if attempt >= 2:
            return (
                f"[Output format retry id={nonce} attempt={attempt}: Use a Markdown fenced "
                '```action block, no special tags and no prose prefix, like:\n'
                '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
                "and stop after it. If no action is needed, reply in plain text.]"
            )
        return (
            f"[Output format retry id={nonce}: Do not write any explanation or plan. "
            'Reply with an XML block like <invoke name="<operation-name>"><parameter name="<argument-name>">value</parameter></invoke> '
            "and stop after it. Do not use any other calling syntax. If no action is needed, reply in plain text.]"
        )
    return (
        f"[Format reminder id={nonce}: Output ONLY "
        '<fn_call>{"name":"...","arguments":{...}}</fn_call> to invoke a function.]'
    )


def _format_schema_type(schema):
    if not isinstance(schema, dict):
        return "any"
    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and 0 < len(enum_values) <= 6:
        return "|".join(json.dumps(v, ensure_ascii=False) for v in enum_values)
    typ = schema.get("type")
    if isinstance(typ, list):
        typ = "|".join(str(item) for item in typ)
    if not typ:
        if "properties" in schema:
            typ = "object"
        elif "items" in schema:
            typ = "array"
        else:
            typ = "any"
    return str(typ)


def _sort_tools(tools):
    """按函数名做确定性排序，避免客户端工具列表抖动破坏上游 KV Prefix Cache。"""
    if not tools:
        return []
    indexed = []
    for idx, tool in enumerate(tools):
        name = ""
        if isinstance(tool, dict):
            func = tool.get("function")
            if isinstance(func, dict) and isinstance(func.get("name"), str):
                name = func["name"]
            elif isinstance(tool.get("name"), str):
                name = tool["name"]
        indexed.append((name, idx, tool))
    indexed.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in indexed]


def format_compact_tool_signatures(tools):
    """把 JSON Schema 压成一行一个操作的紧凑签名，减少提示词体积与原生工具模式触发。"""
    lines = []
    for tool in _sort_tools(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        func = tool.get("function") or {}
        name = func.get("name")
        if not name:
            continue
        params = func.get("parameters") or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        args = []
        if isinstance(props, dict):
            for key, schema in props.items():
                marker = "" if key in required else "?"
                args.append(f"{key}{marker}: {_format_schema_type(schema)}")
        desc = (func.get("description") or "").strip().replace("\n", " ")
        if len(desc) > 360:
            desc = desc[:357].rstrip() + "..."
        line = f"- {name}({', '.join(args)})"
        if desc:
            line += f" — {desc}"
        lines.append(line)
    return "\n".join(lines)


def _sample_arg_value(key):
    lowered = key.lower()
    if "path" in lowered:
        return "/path/to/file"
    if lowered in ("command", "cmd"):
        return "pwd"
    if "pattern" in lowered:
        return "*.py"
    if "query" in lowered:
        return "search query"
    if "url" in lowered:
        return "https://example.com"
    return "value"


def _tool_example_args(func):
    params = func.get("parameters") or {}
    props = params.get("properties") or {}
    name = func.get("name")
    args = None
    if name in COMMON_TOOL_EXAMPLES:
        candidate = dict(COMMON_TOOL_EXAMPLES[name])
        if isinstance(props, dict) and props:
            filtered = {key: value for key, value in candidate.items() if key in props}
            if filtered:
                args = filtered
        else:
            args = candidate
    if args is None and isinstance(props, dict):
        required = params.get("required") or []
        chosen = list(required[:2]) if required else list(props)[:1]
        if chosen:
            args = {key: _sample_arg_value(key) for key in chosen}
    return args or {}


def _format_action_call(call_name, arguments):
    payload = {
        "call": call_name,
        "arguments": arguments if isinstance(arguments, dict) else {},
    }
    return "```action\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n```"


def _format_heredoc_action_call(call_name, arguments):
    """Format a tool call in deterministic L3 @call / @arg / <<<RAW ... RAW>>> syntax."""
    lines = ["```action", f"@call {call_name}"]
    for key, value in (arguments or {}).items():
        if isinstance(value, (dict, list)):
            val_json = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if "\n" in val_json or len(val_json) > 100:
                lines.append(f"@arg {key}:")
                lines.append("<<<RAW")
                lines.append(val_json)
                lines.append("RAW>>>")
            else:
                lines.append(f"@arg {key}: {val_json}")
        elif isinstance(value, bool):
            lines.append(f"@arg {key}: {'true' if value else 'false'}")
        elif isinstance(value, (int, float)):
            lines.append(f"@arg {key}: {value}")
        else:
            text = str(value)
            if "\n" in text or '"' in text or "'" in text or len(text) > 80:
                lines.append(f"@arg {key}:")
                lines.append("<<<RAW")
                lines.append(text)
                lines.append("RAW>>>")
            else:
                lines.append(f"@arg {key}: {text}")
    lines.append("```")
    return "\n".join(lines)


def _format_landing_pad_prefix(pre_text, call_names):
    """Ensure a deterministic single-line `Action: ...` landing pad precedes fenced call(s)."""
    if pre_text:
        first_line = pre_text.splitlines()[0].strip()[:120]
        if first_line.startswith("Action:"):
            return pre_text
        return f"Action: {first_line}"
    names = ", ".join(n for n in call_names if n) or "operation"
    return f"Action: Run {names}."


def format_action_tool_examples(tools, use_heredoc=False, use_landing_pad=False):
    sorted_tools = _sort_tools(tools)
    if not use_heredoc and not use_landing_pad:
        examples = []
        for tool in sorted_tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            func = tool.get("function") or {}
            name = func.get("name")
            if not name:
                continue
            examples.append(_format_action_call(name, _tool_example_args(func)))
            if len(examples) >= 4:
                break
        if not examples:
            return ""
        return "Example format:\n" + "\n".join(examples)

    by_name = {}
    for tool in sorted_tools:
        if isinstance(tool, dict) and tool.get("type") == "function":
            func = tool.get("function") or {}
            if func.get("name"):
                by_name[func["name"]] = func

    def _render_one(name, func, intent):
        props = (func.get("parameters") or {}).get("properties") or {}
        if name == "Bash" and (not props or "command" in props):
            args = {"command": 'python3 -c "print(\'ok\')"'}
        elif name == "shell" and (not props or "command" in props):
            args = {"command": 'python3 -c "print(\'ok\')"'}
        elif name == "mcp__node_repl__js" and (not props or "code" in props):
            args = {"title": "Check status", "code": 'const ok = "ready";\nconsole.log(ok);'}
            if props and "title" not in props:
                args = {"code": args["code"]}
        else:
            args = _tool_example_args(func)
        block = _format_heredoc_action_call(name, args) if use_heredoc else _format_action_call(name, args)
        return f"Action: {intent}\n{block}" if use_landing_pad else block

    examples = []
    preferred_specs = (
        ("Read", "Read the target file."),
        ("Bash", "Run the verification command."),
        ("mcp__node_repl__js", "Run the script."),
        ("read", "Read the target file."),
        ("shell", "Run the verification command."),
    )
    max_examples = 3 if use_heredoc else 2
    for pref_name, intent in preferred_specs:
        if pref_name in by_name and len(examples) < max_examples:
            examples.append(_render_one(pref_name, by_name[pref_name], intent))
    if not examples:
        for tool in sorted_tools:
            if not isinstance(tool, dict) or tool.get("type") != "function":
                continue
            func = tool.get("function") or {}
            name = func.get("name")
            if name:
                examples.append(_render_one(name, func, f"Run {name}."))
            if len(examples) >= 2:
                break
    if not examples:
        return ""
    sep = "\n\n" if use_landing_pad else "\n"
    return "Example valid output:\n" + sep.join(examples)


def _env_explicitly_disabled(env_var):
    raw = os.environ.get(env_var)
    if raw is None:
        return False
    return raw.strip().lower() in ("", "0", "off", "false", "none")


def _model_in_feature_gate(env_var, default_value, model):
    raw = os.environ.get(env_var, default_value).strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        return False
    model_key = str(model or "").strip().lower()
    if not model_key:
        return False
    targets = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return "*" in targets or model_key in targets


def model_uses_action_heredoc(model):
    """是否对该模型启用 L3 Heredoc (`@call` / `@arg` / `<<<RAW ... RAW>>>`) action 格式。"""
    return _model_in_feature_gate("GENAI_ACTION_HEREDOC_MODELS", DEFAULT_ACTION_HEREDOC_MODELS, model)


def model_uses_action_landing_pad(model):
    """是否对该模型启用 L2 Landing Pad (`Action: <brief intent>` 首行引导)。"""
    return _model_in_feature_gate("GENAI_ACTION_LANDING_PAD_MODELS", DEFAULT_ACTION_LANDING_PAD_MODELS, model)


def model_needs_action_few_shot(model):
    """是否强制为该模型在初始 system 后插入固定 1-Pos/1-Neg 平衡 user/assistant action few-shot。

    固定插入在初始 system 之后、真实 user 之前，第 1..N 轮前缀完全一致，不破坏 Prefix Cache。
    可通过环境变量 GENAI_ACTION_FEW_SHOT_MODELS 覆盖（设为 0/off/none 关闭）。
    """
    return _model_in_feature_gate("GENAI_ACTION_FEW_SHOT_MODELS", DEFAULT_ACTION_FEW_SHOT_MODELS, model)


def get_action_tail_anchor(model=None, *, use_heredoc=None, use_landing_pad=None):
    """返回与当前 action 子模式匹配的临时尾部锚点（仅挂在最终 chatInfo 上）。"""
    heredoc = model_uses_action_heredoc(model) if use_heredoc is None else bool(use_heredoc)
    landing_pad = model_uses_action_landing_pad(model) if use_landing_pad is None else bool(use_landing_pad)
    if heredoc and landing_pad:
        return ACTION_HEREDOC_LANDING_PAD_TAIL_ANCHOR
    if heredoc:
        return ACTION_HEREDOC_TAIL_ANCHOR
    if landing_pad:
        return ACTION_LANDING_PAD_TAIL_ANCHOR
    return ACTION_TAIL_ANCHOR


def _pick_few_shot_demo_tool(sorted_tools):
    """确定性地挑选一个代表性工具与含引号/代码的示例参数，用于平衡 few-shot。"""
    by_name = {}
    for tool in sorted_tools:
        if isinstance(tool, dict) and tool.get("type") == "function":
            func = tool.get("function") or {}
            if func.get("name"):
                by_name[func["name"]] = func
    for preferred, demo_args in (
        ("Bash", {"command": 'python3 -c "print(\'ok\')"'}),
        ("shell", {"command": 'python3 -c "print(\'ok\')"'}),
        ("mcp__node_repl__js", {"title": "Verify ok", "code": 'const msg = "ok";\nconsole.log(msg);'}),
    ):
        if preferred in by_name:
            props = (by_name[preferred].get("parameters") or {}).get("properties") or {}
            if isinstance(props, dict) and props:
                filtered = {k: v for k, v in demo_args.items() if k in props}
                if filtered:
                    return preferred, filtered
            else:
                return preferred, dict(demo_args)
    for name in sorted(by_name):
        if name in COMMON_TOOL_EXAMPLES:
            return name, _tool_example_args(by_name[name])
    for tool in sorted_tools:
        if isinstance(tool, dict) and tool.get("type") == "function":
            func = tool.get("function") or {}
            name = func.get("name")
            if name:
                return name, _tool_example_args(func)
    return None, None


def build_action_few_shot(tools, use_heredoc=False, use_landing_pad=False):
    """插入 system 之后的固定 1-Pos / 1-Neg 平衡伪历史示例（100% 确定性、Prefix-Cache 友好）。

    - Turn 1 (Positive): 请求执行检查 -> 示范完整 `Action:` + ```action 调用（含引号/代码参数）-> Step result -> 简洁结论；
    - Turn 2 (Negative): 任务已完成/无需再调用 -> 示范简洁纯文本回复（无 `Action:`、无 ```action），压低误触发 FP。
    """
    sorted_tools = _sort_tools(tools)
    tool_name, tool_args = _pick_few_shot_demo_tool(sorted_tools)
    if not tool_name:
        return []

    call_block = (
        _format_heredoc_action_call(tool_name, tool_args)
        if use_heredoc
        else _format_action_call(tool_name, tool_args)
    )
    pos_reply = f"Action: Run the verification check.\n{call_block}" if use_landing_pad else call_block

    return [
        {"role": "user", "content": "Run a quick verification check that prints ok."},
        {"role": "assistant", "content": pos_reply},
        {"role": "user", "content": "Step result for step_id=call_demo_1:\nok"},
        {"role": "assistant", "content": "Verified: the check succeeded and printed `ok`."},
        {
            "role": "user",
            "content": "Thanks — that confirms it. No need to re-run anything; just summarize the verified state.",
        },
        {
            "role": "assistant",
            "content": "The verification check already completed cleanly (`ok`). No further operations are needed.",
        },
    ]


def format_json_tool_examples(tools):
    examples = []
    for tool in _sort_tools(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        func = tool.get("function") or {}
        name = func.get("name")
        if not name:
            continue
        args = _tool_example_args(func)
        examples.append(
            '{"call": %s, "arguments": %s}'
            % (
                json.dumps(name, ensure_ascii=False),
                json.dumps(args, ensure_ascii=False, separators=(",", ":")),
            )
        )
        if len(examples) >= 4:
            break
    if not examples:
        return ""
    return "Example valid output:\n" + "\n".join(examples)


def _format_invoke_xml(name, arguments):
    lines = [f'<invoke name="{html.escape(str(name))}">']
    for key, value in (arguments or {}).items():
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False)
        else:
            text = str(value)
        lines.append(
            f'<parameter name="{html.escape(str(key))}">'
            f"{html.escape(text, quote=False)}</parameter>"
        )
    lines.append("</invoke>")
    return "\n".join(lines)


def format_invoke_tool_examples(tools):
    examples = []
    for tool in _sort_tools(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        func = tool.get("function") or {}
        name = func.get("name")
        if not name:
            continue
        examples.append(_format_invoke_xml(name, _tool_example_args(func)))
        if len(examples) >= 4:
            break
    if not examples:
        return ""
    return "Example valid output:\n" + "\n".join(examples)

TOOL_CHOICE_REQUIRED_PROMPT = "\nYou MUST call at least one tool in your response. Do NOT respond with plain text only."
TOOL_CHOICE_SPECIFIC_PROMPT = (
    '\nYou MUST call the tool named "{name}" in your response, '
    "and you MUST NOT call any other tool."
)

COMMON_TOOL_EXAMPLES = {
    "Bash": {"command": "pwd"},
    "Read": {"file_path": "/absolute/path/to/file"},
    "Glob": {"pattern": "**/*.py", "path": "/absolute/project/path"},
    "Grep": {
        "pattern": "search text",
        "path": "/absolute/project/path",
        "output_mode": "content",
    },
    "LS": {"path": "/absolute/project/path"},
    "shell": {"command": "pwd"},
    "read": {"path": "/absolute/path/to/file"},
    "glob": {"pattern": "**/*.py"},
    "grep": {"pattern": "search text"},
}


def normalize_content(content):
    """将三种 API 的文本、图片和文档转换成统一内容块，不丢失附件。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("message content 必须是字符串或内容块数组")
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise ValueError("content 中的每一项必须是内容块")
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text", "summary_text"):
            if not isinstance(part.get("text", ""), str):
                raise ValueError("text 内容必须是字符串")
            parts.append({"type": "text", "text": part.get("text", "")})
        elif kind in ("thinking", "redacted_thinking"):
            continue
        elif kind in ("image_url", "input_image", "image"):
            source = part.get("source") or {}
            if not isinstance(source, dict):
                raise ValueError("图片 source 必须是对象")
            image = part.get("image_url") or source.get("url")
            if isinstance(image, str):
                image = {"url": image}
            if source.get("type") == "base64":
                image = {"url": f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"}
            if not isinstance(image, dict) or not isinstance(image.get("url"), str) or not image["url"]:
                raise ValueError("图片需要 image_url、URL source 或 base64 source；不支持 file_id")
            parts.append({"type": "image_url", "image_url": dict(image)})
        elif kind in ("file", "input_file", "document"):
            source = part.get("source") or {}
            if not isinstance(source, dict) or not isinstance(part.get("file", {}), dict):
                raise ValueError("文档 source/file 必须是对象")
            file = dict(part.get("file") or part)
            if kind == "document":
                file = {"filename": part.get("title") or "document"}
                if source.get("type") == "base64":
                    file["file_data"] = f"data:{source.get('media_type', 'application/pdf')};base64,{source.get('data', '')}"
                elif source.get("type") == "url":
                    file["file_url"] = source.get("url")
                elif source.get("type") == "text":
                    encoded = base64.b64encode(source.get("data", "").encode()).decode()
                    file["file_data"] = "data:text/plain;base64," + encoded
                else:
                    raise ValueError("文档 source 需要 base64、url 或 text")
            if not file.get("file_data") and not file.get("file_url"):
                raise ValueError("文件需要 file_data 或 file_url；代理不提供 Files API/file_id 存储")
            parts.append({"type": "file", "file": file})
        else:
            raise ValueError(f"不支持的消息内容类型: {kind}")
    if all(part["type"] == "text" for part in parts):
        return "\n".join(part["text"] for part in parts if part["text"])
    return parts


def merge_content(first, second):
    """合并同一轮的内容并保留图片和文档。"""
    if isinstance(first, str) and isinstance(second, str):
        return "\n".join(text for text in (first, second) if text)
    left = [{"type": "text", "text": first}] if isinstance(first, str) else first
    right = [{"type": "text", "text": second}] if isinstance(second, str) else second
    return (left or []) + (right or [])


def flatten_message_content(content):
    """仅提取可读文本，用于当前问题和用量估算，不把附件编码当提示词。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(filter(None, (flatten_message_content(item) for item in content)))
    if isinstance(content, dict):
        if content.get("type") in ("image_url", "input_image", "image", "file", "input_file", "document"):
            return ""
        if isinstance(content.get("text"), str):
            return content["text"]
        if "content" in content:
            return flatten_message_content(content["content"])
        if "input" in content:
            return json.dumps(content["input"], ensure_ascii=False)
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def normalize_message_content(message):
    """规范化消息而不压平多模态内容。"""
    return {**message, "content": normalize_content(message.get("content", ""))}


def coerce_mid_conversation_system_messages(messages):
    """合并前置连续 system 消息，并将非首位（中途）system 消息确定性转换为 user 的 `<system-update>`。

    必须在追加临时 `tool_choice` / tail anchor 以及拆分 `chatInfo` / `history_messages` 之前执行，
    防止末尾中途 `role="system"` 导致 `<system-update>` 被静默丢弃、前一条 `user`（含临时 tail anchor）
    被重复写入 `history_messages` 破坏 Prefix Cache。该操作幂等。
    """
    coerced = []
    seen_non_system = False
    for msg in messages:
        norm = normalize_message_content(msg)
        role = norm.get("role")
        if role == "system":
            if not seen_non_system:
                if coerced and coerced[-1].get("role") == "system":
                    prev_text = flatten_message_content(coerced[-1].get("content", ""))
                    cur_text = flatten_message_content(norm.get("content", ""))
                    joined = f"{prev_text}\n\n{cur_text}".strip() if prev_text else cur_text
                    coerced[-1] = {**coerced[-1], "content": joined}
                else:
                    coerced.append(norm)
            else:
                cur_text = flatten_message_content(norm.get("content", ""))
                coerced.append({
                    "role": "user",
                    "content": f"<system-update>\n{cur_text}\n</system-update>",
                })
        else:
            seen_non_system = True
            coerced.append(norm)
    return coerced


def normalize_orphan_tool_messages(messages):
    """把所有 `role=tool` 与带 `tool_calls` 的 `role=assistant` 消息转为纯文本消息。

    GenAI 上游在转发给 LiteLLM/vLLM 时会剥掉 `tool_call_id`（以及 `tool_calls`），
    如果请求未声明 `tools`（不会走 `inject_tool_prompt`），原样发送 `role=tool`
    会让 vLLM 直接报 `missing field 'tool_call_id'` (HTTP 502)。
    """
    out = []
    changed = False
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            step_id = msg.get("tool_call_id") or "unknown"
            tool_parts = normalize_content(msg.get("content", ""))
            tool_content = flatten_message_content(tool_parts)
            attachments = (
                [part for part in tool_parts if part["type"] != "text"]
                if isinstance(tool_parts, list) else []
            )
            result_text = (
                f"<fn_result>\n"
                f"  <call_id>{step_id}</call_id>\n"
                f"  <result>\n{tool_content}\n  </result>\n"
                f"</fn_result>"
            )
            out.append({
                "role": "user",
                "content": merge_content(result_text, attachments) if attachments else result_text,
            })
            changed = True
        elif role == "assistant" and msg.get("tool_calls"):
            tc_text = sanitize_assistant_history_text(
                flatten_message_content(msg.get("content")) or "",
                has_tool_calls=True,
            )
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                raw_args = func.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    try:
                        parsed_args = json.loads(raw_args or "{}")
                    except (json.JSONDecodeError, TypeError):
                        parsed_args = {"raw": str(raw_args)}
                call_text = (
                    "<fn_call>\n"
                    f"{json.dumps({'name': func.get('name', ''), 'arguments': parsed_args}, ensure_ascii=False)}\n"
                    "</fn_call>"
                )
                tc_text = f"{tc_text}\n{call_text}" if tc_text.strip() else call_text
            out.append({"role": "assistant", "content": tc_text.strip()})
            changed = True
        else:
            out.append(msg)
    return out if changed else messages


def format_tool_definitions(tools):
    definitions = []
    for tool in _sort_tools(tools):
        if tool.get("type") != "function":
            continue
        func = tool["function"]
        definitions.append(
            json.dumps(
                {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "parameters": func.get("parameters", {}),
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(definitions)


def format_tool_examples(tools):
    examples = []
    for tool in _sort_tools(tools):
        if tool.get("type") != "function":
            continue
        name = tool.get("function", {}).get("name")
        if name not in COMMON_TOOL_EXAMPLES:
            continue
        call_obj = {
            "name": name,
            "arguments": COMMON_TOOL_EXAMPLES[name],
        }
        examples.append(
            "<fn_call>\n"
            f"{json.dumps(call_obj, ensure_ascii=False)}\n"
            "</fn_call>"
        )

    if not examples:
        return ""
    return "Examples of valid tool calls:\n" + "\n".join(examples)


_HIST_FAKE_SYS_REMINDER_BLOCK_RE = re.compile(
    r'<system-reminder\b[^>]*>.*?</(?:system|script)-reminder\s*>',
    re.DOTALL | re.IGNORECASE,
)
_HIST_FAKE_BG_LINE_RE = re.compile(
    r'(?m)^[ \t]*(?:<system-reminder>\s*)?Background\s+task\s+[A-Za-z0-9_.:-]+\s+'
    r'(?:completed|failed|exited|finished)\b.*$',
    re.IGNORECASE,
)
_HIST_LEAKED_ACTION_FENCE_BLOCK_RE = re.compile(
    r'(?m)^[ \t]*`{3,}action[ \t]*\r?\n.*?(?:^[ \t]*`{3,}[ \t]*$|\Z)',
    re.DOTALL | re.IGNORECASE,
)
_HIST_ORPHAN_ACTION_HEADER_RE = re.compile(
    r'(?:(?m:^[ \t]*)|(?<=</pre>)[ \t]*|(?<=[。！？；：.!?;:”）\)\]])[ \t]*)`{3,}action[ \t]*(?:\r?\n|$)',
    re.IGNORECASE,
)
_HIST_THINK_BLOCK_RE = re.compile(
    r'<(think|thought|thinking|reasoning)\b[^>]*>.*?</\1\s*>',
    re.DOTALL | re.IGNORECASE,
)
_HIST_GLM_EOS_HALLUCINATION_RE = re.compile(
    r'<\(\s*system appeared to have ended early[^)]*\)[^>]*>',
    re.IGNORECASE,
)


def sanitize_assistant_history_text(text, has_tool_calls=False):
    """对历史 assistant 正文做纯单条确定性清洗，阻断长上下文中的模板/标签/假通知模仿放大。

    只用于 role == "assistant"，绝不触碰 user 中的真实 harness <system-reminder>；
    因完全不依赖 len(messages) 或轮次号，第 1..N 轮前缀字节级一致，不破坏 Prefix Cache。
    """
    if not text:
        return ""
    cleaned = text
    # 1) 剥离历史 assistant 中误混入的思考块、假 <system-reminder> 与后台任务幻觉通知
    cleaned = _HIST_THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _HIST_FAKE_SYS_REMINDER_BLOCK_RE.sub("", cleaned)
    cleaned = _HIST_FAKE_BG_LINE_RE.sub("", cleaned)
    cleaned = re.sub(r'</?(?:system|script)-reminder\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
    # 2) 剥离空 <pre></pre>、GLM 原生 <arg_key>/<arg_value>、EOS 幻觉与残留 </?action>
    cleaned = _HIST_GLM_EOS_HALLUCINATION_RE.sub("", cleaned)
    cleaned = re.sub(r'<pre>\s*</pre>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'</?arg_(?:key|value)>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'(?:::\s*)?</?action>', '', cleaned, flags=re.IGNORECASE)
    # 3) 清理漏出的 action 围栏残片或未解析的坏 action 块（避免模型照抄坏语法）
    if has_tool_calls:
        cleaned = _HIST_ORPHAN_ACTION_HEADER_RE.sub("", cleaned)
    else:
        if re.search(r'`{3,}action\b', cleaned, re.IGNORECASE):
            cleaned = _HIST_LEAKED_ACTION_FENCE_BLOCK_RE.sub(
                "[previous malformed action omitted]", cleaned
            )
            cleaned = _HIST_ORPHAN_ACTION_HEADER_RE.sub("", cleaned)
    # 4) 过滤退化的纯标点/点号占位文本（如 ".\n\n\n\n"、"...."）
    if re.fullmatch(r"[\s.。…·,，]+", cleaned):
        return ""
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _append_ephemeral_suffix(content, suffix):
    """把临时提示（tool_choice / ACTION_TAIL_ANCHOR）安全追加到最后一条 user 消息，不破坏多模态块。"""
    if not suffix:
        return content
    if isinstance(content, str):
        if not content.strip():
            return content
        return content + suffix
    if isinstance(content, list):
        has_attachments = any(
            isinstance(part, dict) and part.get("type") != "text"
            for part in content
        )
        last_text_idx = None
        for idx, part in enumerate(content):
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                and part["text"].strip()
            ):
                last_text_idx = idx
        if last_text_idx is not None:
            updated = list(content)
            target = updated[last_text_idx]
            updated[last_text_idx] = {**target, "text": target["text"] + suffix}
            return updated
        if has_attachments:
            return list(content) + [{"type": "text", "text": "请分析所附内容。" + suffix}]
        return content
    return content


def inject_tool_prompt(messages, tools, tool_choice=None, protocol="xml", model=None):
    sorted_tools = _sort_tools(tools)
    use_action = protocol == "action"
    use_json = protocol == "json"
    use_invoke = protocol == "invoke"
    use_fenced_action = use_action or use_json or use_invoke
    use_heredoc = use_action and model_uses_action_heredoc(model)
    use_landing_pad = use_action and model_uses_action_landing_pad(model)
    sanitize_system = use_fenced_action and model_needs_system_sanitize(model)
    allow_action_few_shot = use_action and (
        model_needs_action_few_shot(model)
        or (not sanitize_system and not _env_explicitly_disabled("GENAI_ACTION_FEW_SHOT_MODELS"))
    )

    if use_action:
        if use_heredoc and use_landing_pad:
            action_template = ACTION_HEREDOC_LANDING_PAD_SYSTEM_PROMPT
        elif use_heredoc:
            action_template = ACTION_HEREDOC_SYSTEM_PROMPT
        elif use_landing_pad:
            action_template = ACTION_LANDING_PAD_SYSTEM_PROMPT
        else:
            action_template = ACTION_TOOL_SYSTEM_PROMPT
        tool_prompt = action_template.format(
            operations=format_compact_tool_signatures(sorted_tools),
            examples=format_action_tool_examples(
                sorted_tools,
                use_heredoc=use_heredoc,
                use_landing_pad=use_landing_pad,
            ),
        )
    elif use_json:
        tool_prompt = JSON_TOOL_SYSTEM_PROMPT.format(
            operations=format_compact_tool_signatures(sorted_tools),
            examples=format_json_tool_examples(sorted_tools),
        )
    elif use_invoke:
        tool_prompt = INVOKE_TOOL_SYSTEM_PROMPT.format(
            operations=format_compact_tool_signatures(sorted_tools),
            examples=format_invoke_tool_examples(sorted_tools),
        )
    else:
        tool_prompt = TOOL_SYSTEM_PROMPT.format(
            tool_definitions=format_tool_definitions(sorted_tools),
            tool_examples=format_tool_examples(sorted_tools),
        )

    # 先统一合并前置 system 并把中途 system 转为 <system-update> user，
    # 保证后续 last_real_user_index 与临时 tail anchor 严格落在真正的最终 user/chatInfo 上。
    coerced_messages = coerce_mid_conversation_system_messages(messages)

    # tool_choice 与 tail anchor 仅追加到最后一条 user 消息（最终 chatInfo），
    # 绝不写入 system 或历史轮次，确保切换 tool_choice 或跨轮对话时上游 KV Prefix Cache 字节一致。
    ephemeral_parts = []
    if tool_choice == "required":
        if use_action:
            ephemeral_parts.append(ACTION_TOOL_CHOICE_REQUIRED_PROMPT.lstrip("\n"))
        elif use_json or use_invoke:
            ephemeral_parts.append(JSON_TOOL_CHOICE_REQUIRED_PROMPT.lstrip("\n"))
        else:
            ephemeral_parts.append(TOOL_CHOICE_REQUIRED_PROMPT.lstrip("\n"))
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        if name:
            if use_action:
                ephemeral_parts.append(ACTION_TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name).lstrip("\n"))
            elif use_json or use_invoke:
                ephemeral_parts.append(JSON_TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name).lstrip("\n"))
            else:
                ephemeral_parts.append(TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name).lstrip("\n"))

    if use_action and sorted_tools and tool_choice != "none":
        tail_anchor = get_action_tail_anchor(
            model, use_heredoc=use_heredoc, use_landing_pad=use_landing_pad
        )
        ephemeral_parts.append(tail_anchor.lstrip("\n"))

    ephemeral_suffix = ("\n\n" + "\n\n".join(ephemeral_parts)) if ephemeral_parts else ""

    new_messages = []
    has_system = False
    system_injected = False
    few_shot_pending = False
    last_real_user_index = None

    def flush_few_shot():
        nonlocal few_shot_pending
        if few_shot_pending:
            new_messages.extend(
                build_action_few_shot(
                    sorted_tools,
                    use_heredoc=use_heredoc,
                    use_landing_pad=use_landing_pad,
                )
            )
            few_shot_pending = False

    for msg in coerced_messages:
        role = msg.get("role")

        if role == "system":
            system_content = flatten_message_content(msg.get("content", ""))
            if not system_injected:
                if sanitize_system:
                    system_content = sanitize_system_prompt_for_model(system_content, model)
                elif use_fenced_action:
                    system_content = compact_system_prompt_for_json(system_content)
                appended = (system_content + "\n\n" + tool_prompt).strip() if system_content else tool_prompt
                new_messages.append({"role": "system", "content": appended})
                system_injected = True
                has_system = True
                if allow_action_few_shot:
                    few_shot_pending = True
            else:
                new_messages.append(normalize_message_content(msg))
                has_system = True
            continue

        flush_few_shot()
        if role == "tool":
            step_id = msg.get("tool_call_id", "unknown")
            tool_parts = normalize_content(msg.get("content", ""))
            tool_content = flatten_message_content(tool_parts)
            attachments = [part for part in tool_parts if part["type"] != "text"] if isinstance(tool_parts, list) else []
            if use_fenced_action:
                result_text = f"Step result for step_id={step_id}:\n{tool_content}"
            else:
                result_text = (
                    f"<fn_result>\n"
                    f"  <call_id>{step_id}</call_id>\n"
                    f"  <result>\n{tool_content}\n  </result>\n"
                    f"</fn_result>"
                )
            new_messages.append({
                "role": "user",
                "content": merge_content(result_text, attachments) if attachments else result_text,
            })
            last_real_user_index = len(new_messages) - 1

        elif role == "assistant" and msg.get("tool_calls"):
            tc_text = sanitize_assistant_history_text(
                flatten_message_content(msg.get("content")) or "",
                has_tool_calls=True,
            )
            call_blocks = []
            call_names = []
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                raw_args = func.get("arguments", "{}")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    try:
                        parsed_args = json.loads(raw_args or "{}")
                    except (json.JSONDecodeError, TypeError):
                        parsed_args = {"raw": str(raw_args)}
                call_name = func.get("name", "")
                call_names.append(call_name)
                if use_action:
                    call_text = (
                        _format_heredoc_action_call(call_name, parsed_args)
                        if use_heredoc
                        else _format_action_call(call_name, parsed_args)
                    )
                elif use_json:
                    call_text = json.dumps(
                        {"call": call_name, "arguments": parsed_args},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                elif use_invoke:
                    call_text = _format_invoke_xml(call_name, parsed_args)
                else:
                    call_text = f"<fn_call>\n{json.dumps({'name': call_name, 'arguments': parsed_args}, ensure_ascii=False)}\n</fn_call>"
                call_blocks.append(call_text)
            if use_action and use_landing_pad:
                pad = _format_landing_pad_prefix(tc_text, call_names)
                body = pad + "\n" + "\n".join(call_blocks)
            else:
                joined_blocks = "\n".join(call_blocks)
                body = (tc_text + "\n" + joined_blocks).strip() if tc_text.strip() else joined_blocks
            new_messages.append({"role": "assistant", "content": body})

        elif role == "assistant":
            norm_msg = normalize_message_content(msg)
            raw_content = norm_msg.get("content")
            if isinstance(raw_content, str):
                cleaned_text = sanitize_assistant_history_text(raw_content, has_tool_calls=False)
                if raw_content.strip() and not cleaned_text:
                    cleaned_text = "[omitted]"
                norm_msg = {**norm_msg, "content": cleaned_text}
            new_messages.append(norm_msg)

        else:
            norm_msg = normalize_message_content(msg)
            new_messages.append(norm_msg)
            if role == "user":
                last_real_user_index = len(new_messages) - 1

    flush_few_shot()
    if not has_system:
        inserted = [{"role": "system", "content": tool_prompt}]
        if allow_action_few_shot:
            inserted.extend(
                build_action_few_shot(
                    sorted_tools,
                    use_heredoc=use_heredoc,
                    use_landing_pad=use_landing_pad,
                )
            )
        new_messages[0:0] = inserted
        if last_real_user_index is not None:
            last_real_user_index += len(inserted)

    if ephemeral_suffix and last_real_user_index is not None:
        target = new_messages[last_real_user_index]
        new_messages[last_real_user_index] = {
            **target,
            "content": _append_ephemeral_suffix(target.get("content", ""), ephemeral_suffix),
        }

    return new_messages
