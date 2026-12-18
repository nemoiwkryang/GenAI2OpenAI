import ast
import html
import json
import logging
import re
import uuid

logger = logging.getLogger(__name__)

# 部分上游模型会自行输出 GenAI 原生的 DSML 工具标记，而不是代理注入的
# <tool_call> 格式；同一模型还可能把标签写成 call / _call 等变体。
# 这里把所有以 call 结尾的 DSML 标签归一化成 <tool_call>，让解析器与流式检测统一处理。
# 同时接受全角 ｜ 与半角 | 两种竖线。
DSML_OPEN_PREFIX_FULLWIDTH = "<｜DSML｜"
DSML_OPEN_PREFIX_ASCII = "<|DSML|"
KIMI_TOOLS_OPEN_PREFIX = "<|open|>tools"
KIMI_CALL_OPEN_PREFIX = "<|open|>call"
ACTION_FENCE_MARKER = "```action"
TOOL_CALL_OPEN_MARKERS = (
    ACTION_FENCE_MARKER,
    "<fn_call",
    "<tool_call",
    "<invoke",
    KIMI_TOOLS_OPEN_PREFIX,
    KIMI_CALL_OPEN_PREFIX,
    DSML_OPEN_PREFIX_FULLWIDTH,
    DSML_OPEN_PREFIX_ASCII,
)
JSON_ACTION_OPEN_RE = re.compile(r'\{\s*"call"\s*:\s*"', re.IGNORECASE)
ACTION_FENCE_OPEN_RE = re.compile(r'```action[ \t]*\r?\n?', re.IGNORECASE)
ACTION_FENCE_BLOCK_RE = re.compile(r'```action[ \t]*\r?\n?(.*?)```', re.DOTALL | re.IGNORECASE)
ACTION_FENCE_UNCLOSED_RE = re.compile(r'```action[ \t]*\r?\n?(.*)$', re.DOTALL | re.IGNORECASE)
FN_OPEN_TAG_RE = re.compile(r"<\s*fn_call\b([^>]*)>", re.IGNORECASE)
FN_CLOSE_TAG_RE = re.compile(r"</\s*fn_call\s*>", re.IGNORECASE)
KIMI_CALL_BLOCK_RE = re.compile(
    r'<\|open\|>call\s+tool="([^"]+)"[^<]*<\|sep\|>(.*?)<\|close\|>call<\|sep\|>',
    re.DOTALL,
)
KIMI_CALL_UNCLOSED_RE = re.compile(
    r'<\|open\|>call\s+tool="([^"]+)"[^<]*<\|sep\|>(.*)$',
    re.DOTALL,
)
KIMI_ARG_RE = re.compile(
    r'<\|open\|>argument\s+key="([^"]+)"(?:\s+type="([^"]+)")?\s*<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>',
    re.DOTALL,
)
KIMI_WRAPPER_TAG_RE = re.compile(
    r'<\|(?:open|close)\|>(?:tools|message|call|argument)(?:\s+[^<]*)?<\|sep\|>',
)
DSML_OPEN_TAG_RE = re.compile(r"<\s*[|｜]\s*DSML\s*[|｜]\s*([A-Za-z_][A-Za-z0-9_]*)?\s*>", re.IGNORECASE)
DSML_CLOSE_TAG_RE = re.compile(r"</\s*[|｜]\s*DSML\s*[|｜]\s*([A-Za-z_][A-Za-z0-9_]*)?\s*>", re.IGNORECASE)
# 变体：<｜DSML｜ name="read">{...}，工具名写在属性里。
DSML_ATTR_OPEN_TAG_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]\s*name\s*=\s*[\"']([^\"']+)[\"']\s*>",
    re.IGNORECASE,
)
# 带属性的 DSML 标签（如 <｜DSML｜invoke name="x">），仅用于删除非 call 标签。
DSML_ANY_TAG_RE = re.compile(r"</?\s*[|｜]\s*DSML\s*[|｜]\s*[^>]*>", re.IGNORECASE)
INVOKE_BLOCK_RE = re.compile(
    r'<invoke\s+name\s*=\s*["\']([^"\']+)["\']\s*>(.*?)</invoke>',
    re.DOTALL | re.IGNORECASE,
)
INVOKE_PARAM_RE = re.compile(
    r'<parameter\s+name\s*=\s*["\']([^"\']+)["\']\s*>(.*?)</parameter>',
    re.DOTALL | re.IGNORECASE,
)


def _is_tool_call_tag_name(name):
    # tool_call / call / _call / l_call 都算；空标签名 <｜DSML｜> 当普通工具标签处理；
    # 复数 tool_calls 是外层包裹标签，不算。
    if not name:
        return True
    return name.lower().endswith("call")


def normalize_tool_call_tags(text):
    """把 <fn_call> 与 DSML 工具标记归一化为 <tool_call>，其余文本原样保留。"""
    if not text:
        return text
    normalized = text
    if "fn_call" in normalized.lower():
        normalized = FN_OPEN_TAG_RE.sub(r"<tool_call\1>", normalized)
        normalized = FN_CLOSE_TAG_RE.sub("</tool_call>", normalized)
    if "DSML" not in normalized:
        return normalized
    changed = False

    def replace_open(match):
        nonlocal changed
        if _is_tool_call_tag_name(match.group(1)):
            changed = True
            return "<tool_call>"
        return match.group(0)

    def replace_close(match):
        nonlocal changed
        if _is_tool_call_tag_name(match.group(1)):
            changed = True
            return "</tool_call>"
        return match.group(0)

    normalized = DSML_OPEN_TAG_RE.sub(replace_open, normalized)
    normalized = DSML_CLOSE_TAG_RE.sub(replace_close, normalized)
    # 工具名在属性里的变体：归一化成 <tool_call name="...">，复用属性解析路径。
    normalized = DSML_ATTR_OPEN_TAG_RE.sub(r'<tool_call name="\1">', normalized)
    if changed or normalized != text:
        logger.info("Normalized DSML tool tag(s) to <tool_call>")
    return normalized


def strip_dsml_tags(text):
    """删除所有 DSML 标签（含带属性的 invoke / parameter），保留其中正文。"""
    if not text or "DSML" not in text:
        return text
    return DSML_ANY_TAG_RE.sub("", text)


def find_tool_call_open(text):
    """返回最早的完整工具调用起始下标（原生标签、DSML 或 JSON {"call": 形式）。"""
    best = -1
    for marker in TOOL_CALL_OPEN_MARKERS:
        position = text.find(marker)
        if position >= 0 and (best < 0 or position < best):
            best = position
    fence_match = ACTION_FENCE_OPEN_RE.search(text)
    if fence_match and (best < 0 or fence_match.start() < best):
        best = fence_match.start()
    match = JSON_ACTION_OPEN_RE.search(text)
    if match and (best < 0 or match.start() < best):
        best = match.start()
    return best


def _json_action_prefix_len(text):
    """识别末尾是否可能是 {"call": 的前缀，流式时先 hold back。"""
    if not text:
        return 0
    start = text.rfind("{")
    if start < 0:
        return 0
    tail = text[start:]
    if len(tail) > 24:
        return 0
    idx = 1
    size = len(tail)
    while idx < size and tail[idx].isspace():
        idx += 1
    if idx >= size:
        return len(tail)
    if tail[idx] != '"':
        return 0
    idx += 1
    for ch in "call":
        while idx < size and tail[idx].isspace():
            idx += 1
        if idx >= size:
            return len(tail)
        if tail[idx] != ch:
            return 0
        idx += 1
    while idx < size and tail[idx].isspace():
        idx += 1
    if idx < size:
        if tail[idx] != '"':
            return 0
        idx += 1
        while idx < size and tail[idx].isspace():
            idx += 1
        if idx < size:
            if tail[idx] != ":":
                return 0
            idx += 1
            while idx < size and tail[idx].isspace():
                idx += 1
            if idx < size and tail[idx] != '"':
                return 0
            if idx < size:
                idx += 1
                return len(tail) if idx >= size else 0
    return len(tail)


def _action_fence_prefix_len(text):
    """大小写不敏感地识别末尾是否可能是 ```action 的前缀。"""
    if not text:
        return 0
    lowered = text.lower()
    marker = ACTION_FENCE_MARKER
    max_len = min(len(marker) - 1, len(text))
    for length in range(max_len, 0, -1):
        if lowered[-length:] == marker[:length]:
            return length
    return 0


def tool_call_prefix_len(text):
    """返回末尾属于某个工具标记前缀的长度，供流式解析回退（hold back）使用。"""
    longest = _json_action_prefix_len(text)
    longest = max(longest, _action_fence_prefix_len(text))
    for marker in TOOL_CALL_OPEN_MARKERS:
        length = _tag_prefix_len(text, marker)
        if length > longest:
            longest = length
    return longest


COMMON_TOOL_ARG_KEYS = (
    "notebook_path",
    "new_string",
    "old_string",
    "file_path",
    "head_limit",
    "output_mode",
    "edit_mode",
    "description",
    "command",
    "pattern",
    "offset",
    "limit",
    "path",
)

COMMON_TOOL_NAMES = (
    "NotebookEdit",
    "TodoWrite",
    "MultiEdit",
    "WebFetch",
    "WebSearch",
    "Bash",
    "Read",
    "Glob",
    "Grep",
    "Edit",
    "Write",
    "LS",
)

TOOL_ARG_KEYS_BY_TOOL = {
    "Bash": ("command", "description"),
    "Read": ("file_path", "path", "offset", "limit"),
    "Glob": ("pattern", "path"),
    "Grep": ("pattern", "path", "output_mode", "head_limit"),
    "LS": ("path",),
}


def strip_think_blocks(content):
    return re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()


def _extract_json_object(raw):
    start = raw.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(raw)):
            ch = raw[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = raw[start:idx + 1]
                    try:
                        return json.loads(candidate)
                    except (json.JSONDecodeError, ValueError):
                        break
        start = raw.find("{", start + 1)
    return None


def _extract_balanced_brace_segment(text, start):
    if start < 0 or start >= len(text) or text[start] != "{":
        return None, None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1], idx + 1

    return None, None


def _sanitize_json_escapes(raw):
    return re.sub(r'\\(?=[^"\\/bfnrtu])', r'\\\\', raw)


def _repair_unescaped_json_quotes(raw):
    """模型常在 JSON 字符串内容里直接写未转义的双引号，按后继字符判断是否该转义。"""
    out = []
    in_string = False
    escaped = False
    index = 0
    size = len(raw)
    changed = False
    while index < size:
        ch = raw[index]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            index += 1
            continue
        if escaped:
            escaped = False
            out.append(ch)
            index += 1
            continue
        if ch == "\\":
            escaped = True
            out.append(ch)
            index += 1
            continue
        if ch == '"':
            look = index + 1
            while look < size and raw[look] in " \t\r\n":
                look += 1
            if look >= size or raw[look] in ",}]:\t":
                in_string = False
                out.append(ch)
            else:
                out.append('\\"')
                changed = True
            index += 1
            continue
        out.append(ch)
        index += 1
    return "".join(out) if changed else raw


def _load_relaxed_json(raw):
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        pass

    # 模型常把真实换行/制表符直接写进 JSON 字符串；strict=False 允许控制字符。
    try:
        return json.loads(raw, strict=False)
    except (json.JSONDecodeError, ValueError):
        pass

    repaired = _repair_unescaped_json_quotes(raw)
    if repaired != raw:
        try:
            return json.loads(repaired, strict=False)
        except (json.JSONDecodeError, ValueError):
            raw = repaired

    sanitized = _sanitize_json_escapes(raw)
    if sanitized != raw:
        try:
            return json.loads(sanitized)
        except (json.JSONDecodeError, ValueError):
            pass

    stripped = sanitized.strip()

    # 部分模型会把工具参数写成 Python 字面量（单引号、True/False/None），
    # 这里回退到 ast.literal_eval 兼容这种形态。
    if stripped[:1] in ("{", "["):
        try:
            literal = ast.literal_eval(stripped)
            if isinstance(literal, (dict, list)):
                return literal
        except (ValueError, SyntaxError):
            pass

    if not stripped.startswith("{"):
        return None

    depth = 0
    in_string = False
    escape = False
    for ch in stripped:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(depth - 1, 0)

    if depth <= 0:
        return None

    try:
        return json.loads(stripped + ("}" * depth))
    except (json.JSONDecodeError, ValueError):
        return None


def _clean_arg_value(value):
    cleaned = value.strip()
    cleaned = re.sub(r'</?tool_call>\s*$', '', cleaned, flags=re.DOTALL).strip()
    cleaned = re.sub(r'</?arg_value>\s*$', '', cleaned, flags=re.DOTALL).strip()

    for suffix in ('"}})', '"}}', '"})', '"}', '">', '"'):
        if cleaned.endswith(suffix):
            cleaned = cleaned[:-len(suffix)].rstrip()
            break

    return cleaned


def _clean_tool_name(name):
    cleaned = name.strip()
    match = re.search(r'[A-Za-z_][A-Za-z0-9_.-]*', cleaned)
    return match.group(0) if match else cleaned


def _extract_tool_name_from_attrs(attrs):
    if not attrs:
        return None

    match = re.search(r'\bname\s*=\s*["\']([^"\']+)["\']', attrs)
    if not match:
        return None

    return _clean_tool_name(match.group(1))


def _normalize_tool_payload(payload, tool_name=None):
    if not isinstance(payload, dict):
        return None

    if "name" in payload:
        name = _clean_tool_name(payload["name"])
        if "arguments" in payload:
            arguments = payload["arguments"]
        else:
            # 有些模型会把参数直接平铺在 name 旁边（缺少 arguments 包裹）。
            arguments = {key: value for key, value in payload.items() if key != "name"}
        if name == "Bash" and isinstance(arguments, str):
            arguments = {"command": arguments}
        return {
            "name": name,
            "arguments": arguments,
        }

    if len(payload) == 1:
        candidate_name, candidate_args = next(iter(payload.items()))
        cleaned_name = _clean_tool_name(candidate_name)
        if cleaned_name and isinstance(candidate_args, dict):
            return {"name": cleaned_name, "arguments": candidate_args}

    if tool_name:
        return {"name": tool_name, "arguments": payload}

    return None


def _parse_malformed_named_tool_payload(raw, tool_name=None):
    """Recover common model-emitted JSON with unescaped quotes inside Bash command."""
    normalized = raw.strip()
    name = tool_name
    if not name:
        name_match = re.search(r'"name"\s*:\s*"([^"]+)"', normalized)
        if name_match:
            name = _clean_tool_name(name_match.group(1))
    if not name or '"arguments"' not in normalized:
        return None

    command_match = re.search(r'"command"\s*:\s*"', normalized, re.DOTALL)
    if not command_match:
        return None

    tail = normalized[command_match.end():]
    value_match = re.match(r'(?s)(.*)"\s*}\s*}?\s*$', tail)
    if not value_match:
        return None

    command = value_match.group(1).replace('\\"', '"')
    return {"name": name, "arguments": {"command": command}}


def _parse_tagged_arguments(raw, tool_name=None):
    normalized = raw.replace('\\"', '"').strip()
    if '<arg_key>' not in normalized:
        return None

    name, remainder = normalized.split('<arg_key>', 1)
    name = _clean_tool_name(name)
    if not name:
        name = tool_name
    if not name:
        return None

    remainder = re.sub(
        r'</arg_value>\s*([A-Za-z0-9_]+)\s*(?=(?:":\s*"|":\s*|="\s*|=\s*|:\s*"|:\s*))',
        r'</arg_value><arg_key>\1',
        remainder,
    )
    remainder = re.sub(
        r'"\s*,\s*"([A-Za-z0-9_]+)"\s*:',
        r'"</arg_value><arg_key>\1":',
        remainder,
    )

    arg_pattern = re.compile(
        r'<arg_key>\s*"?([^<":=]+)"?\s*'
        r'(?:</arg_key>\s*<arg_value>\s*|</arg_key>\s*"|":\s*"|":\s*|="\s*|=\s*"|=\s*|:\s*"|:\s*)'
        r'(.*?)'
        r'(?=(?:</arg_value>\s*<arg_key>)|(?:</arg_value>)|(?:<arg_key>)|(?:</tool_call>)|$)',
        re.DOTALL,
    )

    arguments = {}
    for key, value in arg_pattern.findall('<arg_key>' + remainder):
        key = key.strip()
        if not key:
            continue
        arguments[key] = _clean_arg_value(value)

    if not arguments:
        return None

    return {"name": name, "arguments": arguments}


def _parse_broken_arg_key_lines(raw, tool_name=None):
    normalized = raw.replace('\\"', '"').strip()
    if '</arg_key>' not in normalized:
        return None

    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    if not lines:
        return None

    name = tool_name or _clean_tool_name(lines[0])
    if not name:
        return None

    arguments = {}
    for line in lines[1:]:
        line = re.sub(r'</?tool_call\b[^>]*>', '', line).strip()
        line = re.sub(r'</?arg_value>', '', line).strip()
        if not line:
            continue

        if '</arg_key>' in line:
            key, value = line.split('</arg_key>', 1)
            key = re.sub(r'</?arg_key>', '', key).strip().strip('"')
            if key and value:
                arguments[key] = _clean_arg_value(value)
            continue

        for key in COMMON_TOOL_ARG_KEYS:
            if line.startswith(key) and len(line) > len(key):
                value = line[len(key):]
                if value:
                    arguments[key] = _clean_arg_value(value)
                    break

    if not arguments:
        return None

    return {"name": name, "arguments": arguments}


def _extract_compact_tool_name(text, tool_name=None):
    if tool_name:
        return tool_name, text

    for candidate in COMMON_TOOL_NAMES:
        if text.startswith(candidate):
            return candidate, text[len(candidate):]

    return None, text


def _parse_compact_tool_arguments(raw, tool_name=None):
    normalized = raw.replace('\\"', '"').strip()
    normalized = re.sub(r'</?tool_call\b[^>]*>', '', normalized).strip()
    normalized = re.sub(r'</?arg_value>', '', normalized).strip()
    if not normalized:
        return None

    name, remainder = _extract_compact_tool_name(normalized, tool_name=tool_name)
    if not name or not remainder:
        return None
    remainder = remainder.strip()

    keys = TOOL_ARG_KEYS_BY_TOOL.get(name, COMMON_TOOL_ARG_KEYS)
    sorted_keys = sorted(keys, key=len, reverse=True)
    matches = []
    position = 0
    while position < len(remainder):
        matched_key = None
        for key in sorted_keys:
            if remainder.startswith(key, position):
                matched_key = key
                break
        if matched_key:
            matches.append((position, matched_key))
            position += len(matched_key)
            continue
        position += 1

    if not matches:
        return None
    if matches[0][0] != 0:
        return None

    arguments = {}
    for index, (start, key) in enumerate(matches):
        value_start = start + len(key)
        value_end = matches[index + 1][0] if index + 1 < len(matches) else len(remainder)
        value = remainder[value_start:value_end].strip()
        if value:
            arguments[key] = _clean_arg_value(value)

    if not arguments:
        return None

    return {"name": name, "arguments": arguments}


def _parse_argument_tag(raw, tool_name=None):
    if not tool_name:
        return None

    match = re.search(r'<argument>\s*(.*?)\s*</argument>', raw, re.DOTALL)
    if not match:
        return None

    argument = match.group(1).strip()
    if not argument:
        return None

    key = "command" if tool_name == "Bash" else "argument"
    return {"name": tool_name, "arguments": {key: argument}}


def _parse_tool_call_body(raw, tool_name=None):
    raw = raw.strip()
    normalized_raw = raw.replace('\\"', '"')

    call = _load_relaxed_json(raw)
    normalized_call = _normalize_tool_payload(call, tool_name=tool_name)
    if normalized_call:
        return normalized_call

    embedded_json = _extract_json_object(raw)
    normalized_call = _normalize_tool_payload(embedded_json, tool_name=tool_name)
    if normalized_call:
        return normalized_call

    embedded_json = _extract_json_object(normalized_raw)
    normalized_call = _normalize_tool_payload(embedded_json, tool_name=tool_name)
    if normalized_call:
        return normalized_call

    malformed_call = _parse_malformed_named_tool_payload(raw, tool_name=tool_name)
    if malformed_call:
        return malformed_call

    # 变体：标签内先写裸工具名，再直接跟参数 JSON（缺少 {"name": ...} 包裹）。
    named_json = re.match(
        r'^([A-Za-z_][A-Za-z0-9_.-]*)\s*\n\s*(\{.*\})\s*$',
        normalized_raw,
        re.DOTALL,
    )
    if named_json:
        arguments = _load_relaxed_json(named_json.group(2))
        if isinstance(arguments, dict):
            return {
                "name": _clean_tool_name(named_json.group(1)),
                "arguments": arguments,
            }

    tagged_arguments = _parse_tagged_arguments(raw, tool_name=tool_name)
    if tagged_arguments:
        return tagged_arguments

    broken_arg_key_lines = _parse_broken_arg_key_lines(raw, tool_name=tool_name)
    if broken_arg_key_lines:
        return broken_arg_key_lines

    compact_tool_arguments = _parse_compact_tool_arguments(raw, tool_name=tool_name)
    if compact_tool_arguments:
        return compact_tool_arguments

    argument_tag = _parse_argument_tag(raw, tool_name=tool_name)
    if argument_tag:
        return argument_tag

    inline_pairs = re.findall(
        r'([A-Za-z0-9_]+)"\s*:\s*"([^"]*)"',
        normalized_raw,
        re.DOTALL,
    )
    if inline_pairs:
        name = _clean_tool_name(
            normalized_raw.split('<arg_key>', 1)[0].split('{', 1)[0].strip()
        )
        if not name:
            name = tool_name
        if name and not name.startswith('"'):
            arguments = {
                key.strip(): value.strip()
                for key, value in inline_pairs
                if key.strip()
            }
            if arguments:
                return {"name": name, "arguments": arguments}

    name_m = re.search(r'<name>\s*(.*?)\s*</name>', raw, re.DOTALL)
    args_m = re.search(r'<arguments>\s*(.*?)\s*</arguments>', raw, re.DOTALL)
    if name_m:
        name = _clean_tool_name(name_m.group(1))
        arguments = {}
        if args_m:
            args_str = args_m.group(1).strip()
            try:
                arguments = json.loads(args_str)
            except (json.JSONDecodeError, ValueError):
                arguments = {"raw": args_str}
        return {"name": name, "arguments": arguments}

    return None


def _clean_remaining_text(text, keep_action_fence=False):
    if not text:
        return None

    cleaned = re.sub(r'<tool_result>.*?</tool_result>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'<fn_result>.*?</fn_result>', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'<tool_condition>.*?</tool_condition>', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'<agent-other-thinking>.*?</agent-other-thinking>', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'</?tool_condition\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?tool_call\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?fn_call\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?invoke\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?parameter\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?tool_calls\b[^>]*>', '', cleaned)
    cleaned = re.sub(r'</?tool_\d+>', '', cleaned)
    cleaned = re.sub(r'</?tool_utils\b[^>]*>', '', cleaned)
    cleaned = KIMI_WRAPPER_TAG_RE.sub('', cleaned)
    cleaned = strip_dsml_tags(cleaned)
    cleaned = cleaned.replace('</think>', '')
    cleaned = re.sub(r'^\s*\[\]\s*$', '', cleaned, flags=re.MULTILINE)
    if not keep_action_fence:
        cleaned = re.sub(r'(?m)^\s*```action\s*$', '', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    cleaned = cleaned.strip()
    return cleaned or None


def _extract_function_style_calls(cleaned, allowed_tool_names):
    call_pattern = re.compile(r'([A-Za-z_][A-Za-z0-9_.-]*)\(\s*{')
    matches = list(call_pattern.finditer(cleaned))
    if not matches:
        return [], None

    spans = []
    tool_calls = []
    for i, match in enumerate(matches):
        tool_name = _clean_tool_name(match.group(1))
        json_text, end_idx = _extract_balanced_brace_segment(cleaned, match.end() - 1)
        if not json_text:
            continue

        payload = _load_relaxed_json(json_text)
        if not isinstance(payload, dict):
            continue
        if allowed_tool_names and tool_name not in allowed_tool_names:
            logger.warning("Skipping disallowed function-style tool_call[%d] name=%s", i, tool_name)
            continue

        span_end = end_idx
        while span_end < len(cleaned) and cleaned[span_end].isspace():
            span_end += 1
        if span_end < len(cleaned) and cleaned[span_end] == ")":
            span_end += 1

        spans.append((match.start(), span_end))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(payload, ensure_ascii=False),
            }
        })

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in sorted(spans):
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])

    return tool_calls, _clean_remaining_text("".join(remaining_parts))


def _extract_bare_json_tool_calls(cleaned, allowed_tool_names):
    tool_calls = []
    spans = []
    idx = 0
    while idx < len(cleaned):
        start = cleaned.find("{", idx)
        if start == -1:
            break

        json_text, end_idx = _extract_balanced_brace_segment(cleaned, start)
        if not json_text:
            idx = start + 1
            continue

        payload = _load_relaxed_json(json_text)
        call = _normalize_tool_payload(payload)
        if not call:
            idx = start + 1
            continue
        if allowed_tool_names and call["name"] not in allowed_tool_names:
            logger.warning("Skipping disallowed bare-json tool_call name=%s", call["name"])
            idx = end_idx
            continue

        spans.append((start, end_idx))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
            }
        })
        idx = end_idx

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])

    return tool_calls, _clean_remaining_text("".join(remaining_parts))


def _coerce_invoke_arg_value(key, value):
    lowered = key.lower()
    stripped = value.strip()
    if lowered in ("offset", "limit", "timeout", "head_limit"):
        try:
            return int(stripped)
        except ValueError:
            return value
    if lowered in ("replaceall", "background", "literal", "casesensitive", "hidden"):
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    return value


def _extract_invoke_xml_calls(cleaned, allowed_tool_names):
    """解析 <invoke name="shell"><parameter name="command">...</parameter></invoke> 变体。"""
    matches = list(INVOKE_BLOCK_RE.finditer(cleaned))
    if not matches:
        return [], None

    tool_calls = []
    spans = []
    for index, match in enumerate(matches):
        name = _clean_tool_name(match.group(1))
        if not name:
            continue
        if allowed_tool_names and name not in allowed_tool_names:
            logger.warning("Skipping disallowed invoke tool_call[%d] name=%s", index, name)
            continue
        body = match.group(2)
        arguments = {}
        params = list(INVOKE_PARAM_RE.finditer(body))
        if params:
            for param in params:
                key = param.group(1).strip()
                if not key:
                    continue
                value = html.unescape(param.group(2))
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                # 类型还原统一交给 JSON Schema（extract_tool_calls 的 tool_schemas），
                # 不再按少量硬编码键猜测整型/布尔。
                arguments[key] = value
        else:
            parsed = _load_relaxed_json(body.strip())
            if isinstance(parsed, dict):
                arguments = parsed
        spans.append((match.start(), match.end()))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in sorted(spans):
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])
    return tool_calls, _clean_remaining_text("".join(remaining_parts))


def _parse_action_payload(payload, allowed_tool_names, log_prefix="action"):
    """把 {"call": name, "arguments": {...}} 对象规范化为 OpenAI tool_call。"""
    if not isinstance(payload, dict):
        return None
    # 也兼容 {"name": ..., "arguments": ...} 形式
    if "call" not in payload and "name" in payload:
        normalized = _normalize_tool_payload(payload)
        if not normalized:
            return None
        if allowed_tool_names and normalized["name"] not in allowed_tool_names:
            logger.warning("Skipping disallowed %s call name=%s", log_prefix, normalized["name"])
            return None
        return normalized
    if "call" not in payload:
        return None
    raw_name = payload.get("call")
    if isinstance(raw_name, dict):
        raw_name = raw_name.get("name")
    arguments = payload.get("arguments", payload.get("args", {}))
    if isinstance(arguments, str):
        parsed = _load_relaxed_json(arguments)
        arguments = parsed if isinstance(parsed, dict) else {"raw": arguments}
    if arguments is None:
        arguments = {}
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    name = _clean_tool_name(raw_name)
    if allowed_tool_names and name not in allowed_tool_names:
        logger.warning("Skipping disallowed %s call name=%s", log_prefix, name)
        return None
    return {"name": name, "arguments": _coerce_tool_arguments(name, arguments)}


def _extract_action_fenced_calls(cleaned, allowed_tool_names):
    """解析 Markdown ```action 围栏块（可多个，可混合正文）。"""
    matches = list(ACTION_FENCE_BLOCK_RE.finditer(cleaned))
    spans = [(m.start(), m.end()) for m in matches]
    entries = [m.group(1) for m in matches]
    tail = cleaned[spans[-1][1]:] if spans else cleaned
    tail_lower = tail.lower()
    fence_at = tail_lower.find("```action")
    if fence_at >= 0 and "```" not in tail_lower[fence_at + len("```action"):]:
        unclosed = ACTION_FENCE_UNCLOSED_RE.search(tail)
        if unclosed:
            base = spans[-1][1] if spans else 0
            spans.append((base + unclosed.start(), base + unclosed.end()))
            entries.append(unclosed.group(1))
    if not entries:
        return [], None

    tool_calls = []
    for raw_body in entries:
        payload = _load_relaxed_json(raw_body.strip())
        call = _parse_action_payload(payload, allowed_tool_names, log_prefix="action-fenced") if payload else None
        if not call:
            continue
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
            },
        })

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])
    remaining = "".join(remaining_parts)
    # 移除围栏块后，前后各留一个换行会形成多余空行；仅折叠非空行之间的单个空行。
    remaining = re.sub(r"(?<=\S)\n[ \t]*\n(?=\S)", "\n", remaining)
    return tool_calls, _clean_remaining_text(remaining, keep_action_fence=True)


def _extract_json_action_calls(cleaned, allowed_tool_names):
    """解析 JSON 动作协议：{"call":"<name>","arguments":{...}}（可多个并可带 args 别名）。"""
    tool_calls = []
    spans = []
    idx = 0
    length = len(cleaned)
    while idx < length:
        start = cleaned.find("{", idx)
        if start < 0:
            break
        obj_text, end_idx = _extract_balanced_brace_segment(cleaned, start)
        if not obj_text:
            idx = start + 1
            continue
        payload = _load_relaxed_json(obj_text)
        if not isinstance(payload, dict) or "call" not in payload:
            idx = start + 1
            continue
        raw_name = payload.get("call")
        if isinstance(raw_name, dict):
            raw_name = raw_name.get("name")
        arguments = payload.get("arguments", payload.get("args", {}))
        if isinstance(arguments, str):
            parsed = _load_relaxed_json(arguments)
            arguments = parsed if isinstance(parsed, dict) else {"raw": arguments}
        if arguments is None:
            arguments = {}
        if not isinstance(raw_name, str) or not raw_name.strip():
            idx = end_idx
            continue
        name = _clean_tool_name(raw_name)
        if allowed_tool_names and name not in allowed_tool_names:
            logger.warning("Skipping disallowed JSON action call name=%s", name)
            idx = end_idx
            continue
        spans.append((start, end_idx))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(
                    _coerce_tool_arguments(name, arguments),
                    ensure_ascii=False,
                ),
            },
        })
        idx = end_idx

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])
    remaining = "".join(remaining_parts)
    # 清理调用对象被移除后留下的空数组括号、逗号行与空 code fence 行。
    remaining = re.sub(r"(?m)^\s*[\[\],]+\s*$", "", remaining)
    remaining = re.sub(r"(?m)^\s*```(?:json|action)?\s*$", "", remaining)
    return tool_calls, _clean_remaining_text(remaining)


def _apply_schema_to_calls(tool_calls, tool_schemas):
    if not tool_calls or not tool_schemas:
        return tool_calls
    for call in tool_calls:
        name = call.get("function", {}).get("name")
        schema = tool_schemas.get(name)
        if not schema:
            continue
        try:
            args = json.loads(call["function"]["arguments"])
        except (TypeError, ValueError, KeyError):
            continue
        rewritten = _coerce_by_schema(args, schema)
        if rewritten != args:
            call["function"]["arguments"] = json.dumps(rewritten, ensure_ascii=False)
    return tool_calls


def _run_fallback_extractors(cleaned, allowed_tool_names, tool_schemas=None):
    for extractor in (
        _extract_action_fenced_calls,
        _extract_json_action_calls,
        _extract_invoke_xml_calls,
        _extract_numbered_tool_calls,
        _extract_function_style_calls,
        _extract_bare_json_tool_calls,
        _extract_malformed_named_tool_calls,
        _extract_fenced_argument_calls,
    ):
        tool_calls, remaining = extractor(cleaned, allowed_tool_names)
        if tool_calls:
            return _apply_schema_to_calls(tool_calls, tool_schemas), remaining
    return None, None


def _extract_fenced_argument_calls(cleaned, allowed_tool_names):
    if not allowed_tool_names or len(allowed_tool_names) != 1:
        return [], None

    tool_name = next(iter(allowed_tool_names))
    fence_pattern = re.compile(r'```(?:json)?\s*({.*?})\s*```', re.DOTALL)
    matches = list(fence_pattern.finditer(cleaned))
    if not matches:
        return [], None

    tool_calls = []
    for match in matches:
        payload = _load_relaxed_json(match.group(1))
        if not isinstance(payload, dict) or "arguments" not in payload:
            continue

        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(payload["arguments"], ensure_ascii=False),
            }
        })

    if not tool_calls:
        return [], None

    remaining = fence_pattern.sub('', cleaned).strip()
    return tool_calls, _clean_remaining_text(remaining)


def _extract_malformed_named_tool_calls(cleaned, allowed_tool_names):
    name_match = re.search(r'"name"\s*:\s*"([^"]+)"', cleaned)
    if not name_match:
        return [], None

    start = cleaned.rfind("{", 0, name_match.start())
    if start < 0:
        start = name_match.start()

    call = _parse_malformed_named_tool_payload(cleaned[start:])
    if not call:
        return [], None
    if allowed_tool_names and call["name"] not in allowed_tool_names:
        logger.warning("Skipping disallowed malformed tool_call name=%s", call["name"])
        return [], None

    return [{
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
        }
    }], _clean_remaining_text(cleaned[:start])


def _extract_numbered_tool_calls(cleaned, allowed_tool_names):
    block_pattern = re.compile(r'<tool_\d+>\s*(.*?)\s*</tool_\d+>', re.DOTALL)
    matches = list(block_pattern.finditer(cleaned))
    if not matches:
        return [], None

    tool_calls = []
    for i, match in enumerate(matches):
        call = _parse_tool_call_body(match.group(1))
        if not call:
            continue
        if allowed_tool_names and call["name"] not in allowed_tool_names:
            logger.warning("Skipping disallowed numbered tool_call[%d] name=%s", i, call["name"])
            continue
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
            }
        })

    if not tool_calls:
        return [], None

    remaining = block_pattern.sub('', cleaned)
    remaining = re.sub(r'</?tool_calls>', '', remaining).strip()
    return tool_calls, _clean_remaining_text(remaining)


def _schema_type_for(schema, key):
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties")
    if isinstance(props, dict) and key in props:
        return _schema_type_for(props[key], None) if isinstance(props[key], dict) else props[key]
    return None


def _coerce_by_schema(arguments, parameters_schema):
    """按 JSON Schema 的 properties 类型把字符串/数字/布尔还原为正确类型。"""
    if not isinstance(arguments, dict) or not isinstance(parameters_schema, dict):
        return arguments
    props = parameters_schema.get("properties")
    if not isinstance(props, dict):
        return arguments
    result = dict(arguments)
    for key, value in list(result.items()):
        prop = props.get(key)
        if not isinstance(prop, dict):
            continue
        typ = prop.get("type")
        if isinstance(typ, list):
            typ = typ[0] if typ else None
        if typ == "integer" and isinstance(value, str):
            try:
                result[key] = int(value.strip())
            except ValueError:
                pass
        elif typ == "number" and isinstance(value, str):
            try:
                result[key] = float(value.strip())
            except ValueError:
                pass
        elif typ == "boolean" and isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "false"):
                result[key] = lowered == "true"
        elif typ == "object" and isinstance(value, str):
            parsed = _load_relaxed_json(value)
            if isinstance(parsed, dict):
                result[key] = parsed
        elif typ == "array" and isinstance(value, str):
            parsed = _load_relaxed_json(value)
            if isinstance(parsed, list):
                result[key] = parsed
    return result


def _coerce_tool_arguments(tool_name, arguments):
    """把模型解析出的参数统一成 dict，保证序列化后是合法 JSON 对象。"""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        parsed = _load_relaxed_json(arguments)
        if isinstance(parsed, dict):
            return parsed
        if tool_name == "Bash":
            return {"command": arguments}
        return {"arguments": arguments}
    if arguments is None:
        return {}
    return {"arguments": arguments}


def _coerce_kimi_arg_value(arg_type, raw_value):
    if arg_type in ("integer", "number", "boolean", "object", "array"):
        try:
            return json.loads(raw_value.strip())
        except (json.JSONDecodeError, ValueError):
            return raw_value
    return raw_value


def _extract_kimi_tool_calls(cleaned, allowed_tool_names):
    """解析 Kimi K3 原生 <|open|>tools<|sep|><|open|>call tool="..." ... 语法。"""
    matches = list(KIMI_CALL_BLOCK_RE.finditer(cleaned))
    spans = [(m.start(), m.end()) for m in matches]
    entries = [(m.group(1), m.group(2)) for m in matches]

    tail_start = spans[-1][1] if spans else 0
    unclosed = KIMI_CALL_UNCLOSED_RE.search(cleaned[tail_start:])
    if unclosed:
        spans.append((tail_start + unclosed.start(), tail_start + unclosed.end()))
        entries.append((unclosed.group(1), unclosed.group(2)))

    if not entries:
        return [], None

    tool_calls = []
    for i, (raw_name, body) in enumerate(entries):
        tool_name = _clean_tool_name(raw_name)
        if allowed_tool_names and tool_name not in allowed_tool_names:
            logger.warning("Skipping disallowed Kimi tool_call[%d] name=%s", i, tool_name)
            continue
        arguments = {}
        for arg_match in KIMI_ARG_RE.finditer(body):
            key = arg_match.group(1).strip()
            arg_type = (arg_match.group(2) or "").strip().lower()
            val = arg_match.group(3)
            arguments[key] = _coerce_kimi_arg_value(arg_type, val)
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        })

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])

    return tool_calls, _clean_remaining_text("".join(remaining_parts))


def extract_tool_calls(content, allowed_tool_names=None, tool_schemas=None):
    cleaned = normalize_tool_call_tags(strip_think_blocks(content))

    if "<|open|>" in cleaned:
        kimi_calls, kimi_remaining = _extract_kimi_tool_calls(cleaned, allowed_tool_names)
        if kimi_calls:
            logger.debug("Found %d Kimi native tool_call(s)", len(kimi_calls))
            return kimi_calls, kimi_remaining

    cleaned = re.sub(
        r'```(?:xml|json|plaintext|text)?\s*\n?\s*(<tool_call\b[^>]*>.*?</tool_call>)\s*\n?\s*```',
        r'\1',
        cleaned,
        flags=re.DOTALL
    )

    match_pattern = re.compile(r'<tool_call\b([^>]*)>\s*(.*?)\s*</tool_call>', re.DOTALL)
    open_pattern = re.compile(r'<tool_call\b([^>]*)>', re.DOTALL)
    matches = list(match_pattern.finditer(cleaned))
    remaining = None

    if not matches and '<tool_call' in cleaned:
        openings = list(open_pattern.finditer(cleaned))
        if openings:
            remaining = cleaned[:openings[0].start()].strip()
            matches = []
            for index, opening in enumerate(openings):
                end = openings[index + 1].start() if index + 1 < len(openings) else len(cleaned)
                body = cleaned[opening.end():end].strip()
                if not body:
                    continue
                matches.append((opening.group(1), body))

    if not matches:
        fallback_tool_calls, fallback_remaining = _run_fallback_extractors(
            cleaned,
            allowed_tool_names,
            tool_schemas=tool_schemas,
        )
        if fallback_tool_calls:
            return fallback_tool_calls, fallback_remaining

        logger.debug("No <tool_call> tags found in content (%d chars): %s",
                     len(content), content[:500])
        if "DSML" in content:
            return None, _clean_remaining_text(cleaned) or ""
        return None, content

    logger.debug("Found %d <tool_call> match(es)", len(matches))

    tool_calls = []
    for i, match in enumerate(matches):
        if isinstance(match, tuple):
            attrs, body = match
        else:
            attrs, body = match.group(1), match.group(2)
        tool_name = _extract_tool_name_from_attrs(attrs)
        call = _parse_tool_call_body(body, tool_name=tool_name)
        if call:
            if allowed_tool_names and call["name"] not in allowed_tool_names:
                logger.warning("Skipping disallowed tool_call[%d] name=%s", i, call["name"])
                continue
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(
                        _coerce_tool_arguments(call["name"], call.get("arguments", {})),
                        ensure_ascii=False,
                    )
                }
            })
        else:
            logger.warning("Failed to parse tool_call[%d] — raw: %s", i, body[:300])
            continue

    if not tool_calls:
        fallback_tool_calls, fallback_remaining = _run_fallback_extractors(
            cleaned,
            allowed_tool_names,
            tool_schemas=tool_schemas,
        )
        if fallback_tool_calls:
            return fallback_tool_calls, fallback_remaining
        if "DSML" in content:
            return None, _clean_remaining_text(cleaned) or ""
        return None, content

    if remaining is None:
        remaining = match_pattern.sub('', cleaned).strip()
    if tool_schemas:
        for call in tool_calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                continue
            rewritten = _coerce_by_schema(args, tool_schemas.get(name))
            if rewritten != args:
                call["function"]["arguments"] = json.dumps(rewritten, ensure_ascii=False)
    return tool_calls, _clean_remaining_text(remaining)


def _tag_prefix_len(text, tag):
    max_len = min(len(tag) - 1, len(text))
    for length in range(max_len, 0, -1):
        if text[-length:] == tag[:length]:
            return length
    return 0
