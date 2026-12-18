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

ACTION_TOOL_SYSTEM_PROMPT = """\
You complete tasks by invoking operations from this list:

{operations}

To invoke an operation, write a Markdown fenced block tagged `action` containing one JSON object:

```action
{{"call": "<operation-name>", "arguments": {{<arguments-as-json>}}}}
```

Emit one fenced block per operation; multiple blocks in one reply are allowed. After the block(s), stop and wait for the result. When no operation is needed, answer in plain text without an action block."""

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

DEFAULT_ACTION_TOOL_MODELS = "chatglm,deepseek-pro,qwen-instruct"
DEFAULT_JSON_TOOL_MODELS = ""
DEFAULT_INVOKE_TOOL_MODELS = ""
DEFAULT_SYSTEM_SANITIZE_MODELS = "deepseek-pro"
MINIMAL_RETRY_SYSTEM_PREAMBLE = "You are a helpful AI assistant."
TOOL_PROTOCOL_MARKER = "You complete tasks by invoking operations from this list:"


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
    sanitized = _strip_available_skills_lines(sanitized)
    sanitized = _strip_heading_section(sanitized, "# Harness")
    sanitized = _neutralize_persona_line(sanitized)
    return sanitized.strip()


def build_minimal_retry_system(system_content, protocol="action"):
    """重试时把 system 收敛成中性引导 + 注入的协议块，避免继续触发原生工具调用。"""
    if not isinstance(system_content, str) or not system_content:
        return system_content
    if protocol not in ("action", "json", "invoke"):
        return system_content
    index = system_content.find(TOOL_PROTOCOL_MARKER)
    if index < 0:
        return system_content
    return MINIMAL_RETRY_SYSTEM_PREAMBLE + "\n\n" + system_content[index:]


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


def build_tool_retry_reminder(protocol="xml", attempt=1):
    """输出格式异常重试时追加的提醒；每次调用生成新 nonce 避免命中平台缓存。"""
    nonce = uuid.uuid4().hex[:8]
    if protocol == "action":
        if attempt >= 2:
            return (
                f"[Output format retry id={nonce} attempt={attempt}: Reply with ONLY a Markdown fenced "
                '```action block, no special tags and no prose prefix, like:\n'
                '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
                "and stop after it. If no action is needed, reply in plain text.]"
            )
        return (
            f"[Output format retry id={nonce}: Write ONLY a Markdown fenced ```action block like:\n"
            '```action\n{"call":"<operation-name>","arguments":{...}}\n```\n'
            "and stop after it. Do not write explanations or use any other calling syntax. "
            "If no action is needed, reply in plain text.]"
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


def format_compact_tool_signatures(tools):
    """把 JSON Schema 压成一行一个操作的紧凑签名，减少提示词体积与原生工具模式触发。"""
    lines = []
    for tool in tools:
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
        if len(desc) > 240:
            desc = desc[:237].rstrip() + "..."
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


def format_action_tool_examples(tools):
    examples = []
    for tool in tools:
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


def build_action_few_shot(tools):
    """插入 system 之后的小型伪历史示例：用户请求 -> 动作块 -> 结果 -> 简短收尾。"""
    chosen = None
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        func = tool.get("function") or {}
        name = func.get("name")
        if not name:
            continue
        if name in COMMON_TOOL_EXAMPLES:
            chosen = (name, _tool_example_args(func))
            break
        if chosen is None:
            chosen = (name, _tool_example_args(func))
    if not chosen:
        return []
    name, args = chosen
    return [
        {"role": "user", "content": "Inspect the demo file."},
        {"role": "assistant", "content": _format_action_call(name, args)},
        {"role": "user", "content": "Result: demo data."},
        {"role": "assistant", "content": "Done."},
    ]


def format_json_tool_examples(tools):
    examples = []
    for tool in tools:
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
    for tool in tools:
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


def format_tool_definitions(tools):
    definitions = []
    for tool in tools:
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
    for tool in tools:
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


def inject_tool_prompt(messages, tools, tool_choice=None, protocol="xml", model=None):
    use_action = protocol == "action"
    use_json = protocol == "json"
    use_invoke = protocol == "invoke"
    use_fenced_action = use_action or use_json or use_invoke
    sanitize_system = use_fenced_action and model_needs_system_sanitize(model)
    allow_action_few_shot = use_action and not sanitize_system

    if use_action:
        tool_prompt = ACTION_TOOL_SYSTEM_PROMPT.format(
            operations=format_compact_tool_signatures(tools),
            examples=format_action_tool_examples(tools),
        )
    elif use_json:
        tool_prompt = JSON_TOOL_SYSTEM_PROMPT.format(
            operations=format_compact_tool_signatures(tools),
            examples=format_json_tool_examples(tools),
        )
    elif use_invoke:
        tool_prompt = INVOKE_TOOL_SYSTEM_PROMPT.format(
            operations=format_compact_tool_signatures(tools),
            examples=format_invoke_tool_examples(tools),
        )
    else:
        tool_prompt = TOOL_SYSTEM_PROMPT.format(
            tool_definitions=format_tool_definitions(tools),
            tool_examples=format_tool_examples(tools),
        )

    if tool_choice == "required":
        if use_action:
            tool_prompt += ACTION_TOOL_CHOICE_REQUIRED_PROMPT
        elif use_json or use_invoke:
            tool_prompt += JSON_TOOL_CHOICE_REQUIRED_PROMPT
        else:
            tool_prompt += TOOL_CHOICE_REQUIRED_PROMPT
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = tool_choice["function"]["name"]
        if use_action:
            tool_prompt += ACTION_TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name)
        elif use_json or use_invoke:
            tool_prompt += JSON_TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name)
        else:
            tool_prompt += TOOL_CHOICE_SPECIFIC_PROMPT.format(name=name)

    new_messages = []
    has_system = False
    system_injected = False
    few_shot_pending = False

    def flush_few_shot():
        nonlocal few_shot_pending
        if few_shot_pending:
            new_messages.extend(build_action_few_shot(tools))
            few_shot_pending = False

    for msg in messages:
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
                # 后续 system 消息原样保留，不重复注入协议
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

        elif role == "assistant" and msg.get("tool_calls"):
            tc_text = flatten_message_content(msg.get("content")) or ""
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
                if use_action or use_json:
                    call_text = _format_action_call(call_name, parsed_args) if use_action else json.dumps(
                        {"call": call_name, "arguments": parsed_args},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                elif use_invoke:
                    call_text = _format_invoke_xml(call_name, parsed_args)
                else:
                    call_text = f"<fn_call>\n{json.dumps({'name': call_name, 'arguments': parsed_args}, ensure_ascii=False)}\n</fn_call>"
                if tc_text.strip():
                    tc_text += "\n" + call_text
                else:
                    tc_text = call_text
            new_messages.append({"role": "assistant", "content": tc_text.strip()})

        else:
            new_messages.append(normalize_message_content(msg))

    flush_few_shot()
    if not has_system:
        new_messages.insert(0, {"role": "system", "content": tool_prompt})
        if allow_action_few_shot:
            new_messages[1:1] = build_action_few_shot(tools)

    return new_messages
