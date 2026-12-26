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
    "<fn_call",
    "<tool_call",
    "<invoke",
    KIMI_TOOLS_OPEN_PREFIX,
    KIMI_CALL_OPEN_PREFIX,
    DSML_OPEN_PREFIX_FULLWIDTH,
    DSML_OPEN_PREFIX_ASCII,
)
JSON_ACTION_OPEN_RE = re.compile(r'\{\s*"call"\s*:\s*"([A-Za-z_][A-Za-z0-9_.-]*)"', re.IGNORECASE)
# 兼容 deepseek-pro 实盘畸形：```action\n```call":"Read","arguments":{...}}（开头的 { 误写成 ```）
DOUBLE_FENCE_CALL_OPEN_RE = re.compile(
    r'`{3,}\s*"?call"?\s*:\s*"([A-Za-z_][A-Za-z0-9_.-]*)"',
    re.IGNORECASE,
)
# 允许行首 3+ 反引号 ```action / ````action，也允许紧跟 </pre> 或中文/英文句末标点后的 ```action\n
# （实盘常见：`<pre>\n</pre>```action\n`、`主贴图）。```action\n`、`chatglm` 的 ````action / ``````action）；
# 仍要求其后紧接换行或字符串末尾，避免正文解释 "emit a ```action block" 误触发。
ACTION_FENCE_OPEN_RE = re.compile(
    r'(?:(?m:^[ \t]*)|(?<=</pre>)[ \t]*|(?<=[。！？；：.!?;:”）\)\]])[ \t]*)`{3,}action[ \t]*(?:\r?\n|$)',
    re.IGNORECASE,
)
ACTION_FENCE_CLOSE_LINE_RE = re.compile(r'(?m)^[ \t]*`{3,}[ \t]*(?:\r?\n|$)')
ACTION_BASH_FENCE_RE = re.compile(
    r'^\s*```(?:bash|sh|shell)\s*\r?\n(.*?)(?:\r?\n[ \t]*```[ \t]*)?$',
    re.DOTALL | re.IGNORECASE,
)
ACTION_FENCE_BLOCK_RE = re.compile(
    r'(?m)^[ \t]*```action[ \t]*\r?\n?(.*?)(?:^[ \t]*```[ \t]*$)',
    re.DOTALL | re.IGNORECASE,
)
ACTION_FENCE_UNCLOSED_RE = re.compile(r'(?m)^[ \t]*```action[ \t]*\r?\n?(.*)$', re.DOTALL | re.IGNORECASE)
FN_OPEN_TAG_RE = re.compile(r"<\s*fn_call\b([^>]*)>", re.IGNORECASE)
FN_CLOSE_TAG_RE = re.compile(r"</\s*fn_call\s*>", re.IGNORECASE)
FN_NAMED_OPEN_RE = re.compile(r"<\s*fn_([A-Za-z_][A-Za-z0-9_.-]*)\s*>", re.IGNORECASE)
FN_NAMED_BLOCK_RE = re.compile(
    r"<\s*fn_([A-Za-z_][A-Za-z0-9_.-]*)\s*>(.*?)</\s*fn_\1\s*>",
    re.DOTALL | re.IGNORECASE,
)
GLM_EOS_HALLUCINATION_RE = re.compile(
    r"<\(\s*system appeared to have ended early[^)]*\)[^>]*>",
    re.IGNORECASE,
)
HEREDOC_CALL_LINE_RE = re.compile(r"^[ \t]*@call[ \t]+([A-Za-z_][A-Za-z0-9_.:-]*)[ \t]*$")
HEREDOC_ARG_LINE_RE = re.compile(r"^[ \t]*@arg[ \t]+([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*:(.*)$")
HEREDOC_RAW_OPEN_LINE_RE = re.compile(
    r"^[ \t]*(?:<<<RAW|@arg[ \t]+[A-Za-z_][A-Za-z0-9_.-]*[ \t]*:[ \t]*<<<RAW)[ \t]*\r?\n?$"
)
HEREDOC_RAW_CLOSE_LINE_RE = re.compile(r"^[ \t]*RAW>>>[ \t]*\r?\n?$")
ACTION_FENCE_CLOSE_SINGLE_LINE_RE = re.compile(r"^[ \t]*`{3,}[ \t]*\r?\n?$")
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
DSML_INVOKE_OPEN_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]\s*invoke(\b[^>]*)>",
    re.IGNORECASE,
)
DSML_INVOKE_CLOSE_RE = re.compile(
    r"</\s*[|｜]\s*DSML\s*[|｜]\s*invoke\s*>",
    re.IGNORECASE,
)
DSML_PARAM_OPEN_RE = re.compile(
    r"<\s*[|｜]\s*DSML\s*[|｜]\s*parameter(\b[^>]*)>",
    re.IGNORECASE,
)
DSML_PARAM_CLOSE_RE = re.compile(
    r"</\s*[|｜]\s*DSML\s*[|｜]\s*parameter\s*>",
    re.IGNORECASE,
)
DSML_CONTAINER_TAG_RE = re.compile(
    r"</?\s*[|｜]\s*DSML\s*[|｜]\s*(?:tool_calls|function_calls)\s*>",
    re.IGNORECASE,
)
INVOKE_BLOCK_RE = re.compile(
    r'<invoke\s+name\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</invoke>',
    re.DOTALL | re.IGNORECASE,
)
INVOKE_PARAM_RE = re.compile(
    r'<parameter\s+name\s*=\s*["\']([^"\']+)["\'][^>]*>(.*?)</parameter>',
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

    normalized = DSML_CONTAINER_TAG_RE.sub("", normalized)
    normalized = DSML_INVOKE_OPEN_RE.sub(r"<invoke\1>", normalized)
    normalized = DSML_INVOKE_CLOSE_RE.sub("</invoke>", normalized)
    normalized = DSML_PARAM_OPEN_RE.sub(r"<parameter\1>", normalized)
    normalized = DSML_PARAM_CLOSE_RE.sub("</parameter>", normalized)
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


def find_tool_call_open(text, allowed_tool_names=None):
    """返回最早的完整工具调用起始下标（原生标签、DSML 或 JSON {"call": 形式）。

    传入 ``allowed_tool_names`` 时，裸 JSON ``{"call": "<name>"`` 只有在
    ``<name>`` 属于允许列表时才视为工具调用，避免正文中引用示例 JSON 触发 16KB 误缓冲。
    """
    best = -1
    for marker in TOOL_CALL_OPEN_MARKERS:
        position = text.find(marker)
        if position >= 0 and (best < 0 or position < best):
            best = position
    fence_match = ACTION_FENCE_OPEN_RE.search(text)
    if fence_match and (best < 0 or fence_match.start() < best):
        best = fence_match.start()
    for pattern in (JSON_ACTION_OPEN_RE, DOUBLE_FENCE_CALL_OPEN_RE):
        for match in pattern.finditer(text):
            if best >= 0 and match.start() >= best:
                break
            if allowed_tool_names:
                candidate = match.group(1)
                if candidate not in allowed_tool_names:
                    continue
            best = match.start()
            break
    if allowed_tool_names:
        for match in FN_NAMED_OPEN_RE.finditer(text):
            if best >= 0 and match.start() >= best:
                break
            candidate = match.group(1)
            if candidate.lower() != "call" and candidate in allowed_tool_names:
                best = match.start()
                break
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
    """大小写不敏感地识别末尾是否可能是 ```action / ````action / ``````action 的前缀。"""
    if not text:
        return 0
    m = re.search(r'(`{1,8})([a-z]{0,6})$', text, re.IGNORECASE)
    if not m:
        return 0
    ticks, word = m.group(1), m.group(2).lower()
    if not word:
        return len(ticks)
    if len(ticks) >= 3 and "action".startswith(word) and word != "action":
        return len(ticks) + len(word)
    return 0


def _fn_named_prefix_len(text):
    """识别末尾是否可能是跨块切分的 <fn_<tool_name> 标签前缀（尚未出现 >）。"""
    if not text:
        return 0
    m = re.search(r"<\s*fn_[A-Za-z0-9_.-]{0,60}$", text, re.IGNORECASE)
    return len(m.group(0)) if m else 0


def tool_call_prefix_len(text):
    """返回末尾属于某个工具标记前缀的长度，供流式解析回退（hold back）使用。"""
    longest = _json_action_prefix_len(text)
    longest = max(longest, _action_fence_prefix_len(text))
    longest = max(longest, _fn_named_prefix_len(text))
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


THINK_OPEN_PREFIX = "<think"
THINK_CLOSE_TAG = "</think>"


THINK_TAG_NAMES = ("think", "thought", "thinking", "reasoning")
_THINK_TAG_GROUP = "|".join(THINK_TAG_NAMES)
_THINK_BLOCK_RE = re.compile(
    rf'<({_THINK_TAG_GROUP})\b[^>]*>.*?</\1\s*>',
    re.IGNORECASE | re.DOTALL,
)
_THINK_UNCLOSED_RE = re.compile(
    rf'<({_THINK_TAG_GROUP})\b[^>]*>.*$',
    re.IGNORECASE | re.DOTALL,
)
_THINK_STRAY_CLOSE_RE = re.compile(
    rf'</(?:{_THINK_TAG_GROUP})\s*>',
    re.IGNORECASE,
)
_THINK_ANY_OPEN_RE = re.compile(
    rf'<({_THINK_TAG_GROUP})(?=[\s>/]|$)',
    re.IGNORECASE,
)


def strip_think_blocks(content):
    cleaned = _THINK_BLOCK_RE.sub('', content)
    cleaned = _THINK_UNCLOSED_RE.sub('', cleaned)
    cleaned = _THINK_STRAY_CLOSE_RE.sub('', cleaned)
    return cleaned.strip()


def _max_think_prefix_len(text):
    lower = text.lower()
    best = 0
    for name in THINK_TAG_NAMES:
        best = max(best, _tag_prefix_len(lower, f"<{name}"))
        best = max(best, _tag_prefix_len(lower, f"</{name}>"))
    return best


class ThinkStreamSplitter:
    """Split streaming content into (visible_content, reasoning_text) across chunk boundaries.

    Handles ``<think>``, ``<thought>``, ``<thinking>``, and ``<reasoning>``
    (case-insensitive, optional attributes, split chunks, and unclosed tags).
    """

    def __init__(self):
        self.in_thinking = False
        self.active_tag = None
        self.pending = ""

    def feed(self, text):
        if not text:
            return "", ""
        if self.pending:
            text = self.pending + text
            self.pending = ""

        content_out = []
        reasoning_out = []
        pos = 0
        lower = text.lower()
        size = len(text)

        while pos < size:
            if self.in_thinking:
                close_tag = f"</{self.active_tag}>"
                close_idx = lower.find(close_tag, pos)
                if close_idx < 0:
                    partial_close = _tag_prefix_len(lower[pos:], close_tag)
                    if partial_close > 0:
                        reasoning_out.append(text[pos:size - partial_close])
                        self.pending = text[size - partial_close:]
                    else:
                        reasoning_out.append(text[pos:])
                    break
                reasoning_out.append(text[pos:close_idx])
                pos = close_idx + len(close_tag)
                self.in_thinking = False
                self.active_tag = None
                continue

            open_match = _THINK_ANY_OPEN_RE.search(text, pos)
            close_match = _THINK_STRAY_CLOSE_RE.search(text, pos)
            open_idx = open_match.start() if open_match else -1
            close_idx = close_match.start() if close_match else -1

            if close_idx >= 0 and (open_idx < 0 or close_idx < open_idx):
                content_out.append(text[pos:close_idx])
                pos = close_match.end()
                continue

            if open_idx < 0:
                partial = _max_think_prefix_len(text[pos:])
                if partial > 0:
                    content_out.append(text[pos:size - partial])
                    self.pending = text[size - partial:]
                else:
                    content_out.append(text[pos:])
                break

            content_out.append(text[pos:open_idx])
            tag_name = open_match.group(1).lower()
            tag_end = text.find(">", open_match.end())
            if tag_end < 0:
                self.pending = text[open_idx:]
                break
            pos = tag_end + 1
            self.in_thinking = True
            self.active_tag = tag_name

        return "".join(content_out), "".join(reasoning_out)

    def flush(self):
        if not self.pending:
            return "", ""
        leftover = self.pending
        self.pending = ""
        if self.in_thinking:
            return "", leftover
        lower = leftover.lower()
        if any(lower.startswith(f"<{name}") for name in THINK_TAG_NAMES):
            return "", ""
        return leftover, ""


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

    # 当外层标签属性已显式指定 tool_name（如 <tool_call name="create_user">{...}</tool_call>）时，
    # 优先信任属性名，避免 JSON 里的 "name" 字段或单键对象被误判为工具名。
    if tool_name:
        if (
            "name" in payload
            and _clean_tool_name(str(payload["name"])) == tool_name
            and "arguments" in payload
        ):
            arguments = payload["arguments"]
            if tool_name == "Bash" and isinstance(arguments, str):
                arguments = {"command": arguments}
            return {"name": tool_name, "arguments": arguments}
        return {"name": tool_name, "arguments": payload}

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

    return None


def _parse_malformed_named_tool_payload(raw, tool_name=None):
    """Recover common model-emitted JSON with unescaped quotes inside string args.

    Supports both ``{"name": ..., "arguments": {...}}`` and
    ``{"call": ..., "arguments": {...}}``, and handles sibling arguments after
    ``command`` / ``content`` / ``new_string`` / ``newString`` where naive
    quote-repair fails on inner quotes such as ``m["call"]``, ``["a","b"]``, or
    triple-quoted/Markdown code blocks.
    """
    normalized = raw.strip()
    name = tool_name
    if not name:
        name_match = re.search(r'"(?:name|call)"\s*:\s*"([^"]+)"', normalized)
        if name_match:
            name = _clean_tool_name(name_match.group(1))
    if not name or '"arguments"' not in normalized:
        return None

    for key in ("command", "content", "newString", "new_string", "code", "script", "expression", "source"):
        field_match = re.search(rf'"{key}"\s*:\s*"', normalized, re.DOTALL)
        if not field_match:
            continue

        # 尽量保留该字段之前的其它简单字段（如 path）。
        pre_args = {}
        args_start_m = re.search(r'"arguments"\s*:\s*\{', normalized)
        if args_start_m and args_start_m.end() < field_match.start():
            prefix_slice = normalized[args_start_m.end():field_match.start()].strip().rstrip(",").strip()
            if prefix_slice:
                parsed_prefix = _load_relaxed_json("{" + prefix_slice + "}")
                if isinstance(parsed_prefix, dict):
                    pre_args = parsed_prefix

        tail = normalized[field_match.end():]
        # 情况 A：该字段后面还有其他同级字段，例如 `, "description": "...", "run_in_background": true}}`
        sibling_match = re.search(
            r'"\s*,\s*(?="[A-Za-z_][A-Za-z0-9_]*"\s*:)',
            tail,
        )
        if sibling_match:
            value = tail[:sibling_match.start()].replace('\\"', '"')
            rest = tail[sibling_match.end():].strip()
            extra_args = {}
            rest_trimmed = re.sub(r'(?:\s*\}){1,4}\s*$', '', rest)
            parsed_rest = _load_relaxed_json("{" + rest_trimmed + "}")
            if isinstance(parsed_rest, dict):
                extra_args = parsed_rest
            return {"name": name, "arguments": {**pre_args, key: value, **extra_args}}

        # 情况 B：该字段是最后一个字段（同时容忍 1-2 个多余闭合 `}`）。
        value_match = re.match(r'(?s)(.*)"(?:\s*\}){1,4}\s*$', tail)
        if not value_match:
            continue

        value = value_match.group(1).replace('\\"', '"')
        return {"name": name, "arguments": {**pre_args, key: value}}

    return None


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
    cleaned = re.sub(r'(?:::\s*)?</?action>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'</?arg_(?:key|value)>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'<pre>\s*</pre>', '', cleaned, flags=re.IGNORECASE)
    cleaned = GLM_EOS_HALLUCINATION_RE.sub('', cleaned)
    cleaned = KIMI_WRAPPER_TAG_RE.sub('', cleaned)
    cleaned = strip_dsml_tags(cleaned)
    cleaned = _THINK_STRAY_CLOSE_RE.sub('', cleaned)
    cleaned = re.sub(r'^\s*\[\]\s*$', '', cleaned, flags=re.MULTILINE)
    if not keep_action_fence:
        cleaned = re.sub(r'(?m)^\s*`{3,}action\s*$', '', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    cleaned = cleaned.strip()
    return cleaned or None


def strip_unparsed_action_fence(text):
    """Strip an unparsed ```action opening line and its matching trailing ``` fence."""
    if not text:
        return None
    cleaned = re.sub(r'(?im)^[ \t]*```action[ \t]*\r?\n?', '', text)
    cleaned = re.sub(r'\r?\n?[ \t]*```[ \t]*$', '', cleaned)
    return _clean_remaining_text(cleaned)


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


def _infer_action_tool_name(payload, allowed_tool_names):
    """当 ```action 内漏写 "call" 包裹直接写了参数对象时，按唯一参数签名推断工具名。"""
    if not allowed_tool_names or not isinstance(payload, dict):
        return None
    if "command" in payload:
        for cand in ("shell", "Bash", "bash"):
            if cand in allowed_tool_names:
                return cand
    if "cmd" in payload and "exec_command" in allowed_tool_names:
        return "exec_command"
    if "CommandLine" in payload and "run_command" in allowed_tool_names:
        return "run_command"
    if "oldString" in payload and "newString" in payload and "edit" in allowed_tool_names:
        return "edit"
    if "old_string" in payload and "new_string" in payload and "Edit" in allowed_tool_names:
        return "Edit"
    if "Target" in payload and "Replacement" in payload and "Path" in payload and "edit_file" in allowed_tool_names:
        return "edit_file"
    return None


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
        inferred = _infer_action_tool_name(payload, allowed_tool_names)
        if inferred:
            logger.info("Inferred %s tool name=%s from argument keys=%s", log_prefix, inferred, list(payload.keys()))
            return {"name": inferred, "arguments": payload}
        return None
    raw_name = payload.get("call")
    if isinstance(raw_name, dict):
        raw_name = raw_name.get("name")
    if "arguments" in payload or "args" in payload:
        arguments = payload.get("arguments", payload.get("args", {}))
    else:
        # 兼容 chatglm 扁平格式：{"call":"Write","file_path":"...","content":"..."}
        arguments = {k: v for k, v in payload.items() if k != "call"}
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


def _repair_action_body(raw_body):
    """修复 ```action 块内的常见模型畸形：
    1) 双围栏缺 `{`：```call":"Tool",...}} -> {"call":"Tool",...}
    2) GLM 原生标签混入：</arg_value><arg_key>file_path":"..." -> ", "file_path":"..."
    3) 逗号后键名缺左引号："\t,file_path":"..." -> ", "file_path":"..."
    4) 末尾 `}}` 前漏右引号：{"call":"Bash","arguments":{"command":"... 'x' }} -> ... 'x' "}}
    """
    stripped = raw_body.strip()
    if stripped.startswith("```"):
        m = re.match(r'^`{3,}\s*("?call"?\s*:.*)$', stripped, re.DOTALL | re.IGNORECASE)
        if m:
            tail = m.group(1)
            if not tail.startswith('"'):
                tail = '"' + tail
            stripped = "{" + tail
    if "</arg_value>" in stripped or "<arg_key>" in stripped:
        stripped = re.sub(
            r'</arg_value>\s*<arg_key>\s*"?([A-Za-z_][A-Za-z0-9_]*)"?\s*:',
            r'", "\1":',
            stripped,
            flags=re.IGNORECASE,
        )
        stripped = re.sub(r'</?arg_(?:key|value)>', '', stripped, flags=re.IGNORECASE)
    # 逗号后紧跟未加左引号的键名（如 `"\t,file_path":`）
    stripped = re.sub(
        r'"([ \t\r\n]*),([ \t]*)([A-Za-z_][A-Za-z0-9_]*)"\s*:',
        r'", "\3":',
        stripped,
    )
    # 若整体解析失败且结尾为 `}}`（或 `}`）前缺右引号，补上右引号再试
    if stripped.startswith("{") and _load_relaxed_json(stripped) is None:
        m_end = re.search(r'([^"\\}])(\s*\}+\s*)$', stripped)
        if m_end:
            candidate = stripped[:m_end.start(2)] + '"' + m_end.group(2)
            if _load_relaxed_json(candidate) is not None:
                stripped = candidate
    return stripped


def _extract_bash_fence_in_action(raw_body, allowed_tool_names):
    """当 ```action 块内直接写了 ```bash 脚本而非 JSON 时，安全回退为 Bash 调用。"""
    bash_name = None
    if allowed_tool_names:
        for cand in ("Bash", "bash", "shell"):
            if cand in allowed_tool_names:
                bash_name = cand
                break
    else:
        bash_name = "Bash"
    if not bash_name:
        return None
    m = ACTION_BASH_FENCE_RE.match(raw_body)
    if not m:
        return None
    script = m.group(1).strip()
    if not script:
        return None
    logger.info("Recovered raw bash fence inside ```action block as %s call", bash_name)
    return {"name": bash_name, "arguments": {"command": script}}


def _scan_action_fence_end(text, body_start):
    """从 body_start 起逐行扫描 ```action 闭合围栏，严格忽略 <<<RAW ... RAW>>> 内部的三反引号。

    返回 (close_line_start, close_line_end)；若直到 EOF 仍未遇到闭合围栏，返回 (None, len(text))。
    """
    pos = body_start
    length = len(text)
    in_raw = False
    while pos < length:
        nl = text.find("\n", pos)
        line_end = (nl + 1) if nl >= 0 else length
        line = text[pos:line_end]
        if in_raw:
            if HEREDOC_RAW_CLOSE_LINE_RE.match(line):
                in_raw = False
        else:
            if HEREDOC_RAW_OPEN_LINE_RE.match(line):
                in_raw = True
            elif ACTION_FENCE_CLOSE_SINGLE_LINE_RE.match(line):
                return pos, line_end
        pos = line_end
    return None, length


def _coerce_heredoc_value(raw_val, prop_schema, is_raw=False):
    """按工具 JSON Schema 或安全 JSON 字面量规则还原 heredoc `@arg` 参数值。"""
    ptype = (prop_schema or {}).get("type") if isinstance(prop_schema, dict) else None
    if isinstance(ptype, list):
        non_null = [t for t in ptype if t != "null"]
        ptype = non_null[0] if non_null else None
    stripped = raw_val.strip()
    if ptype == "string":
        return raw_val
    if ptype in ("object", "array"):
        try:
            parsed = json.loads(stripped)
            if (ptype == "object" and isinstance(parsed, dict)) or (ptype == "array" and isinstance(parsed, list)):
                return parsed
        except (json.JSONDecodeError, ValueError):
            relaxed = _load_relaxed_json(stripped)
            if (ptype == "object" and isinstance(relaxed, dict)) or (ptype == "array" and isinstance(relaxed, list)):
                return relaxed
        return raw_val
    if ptype == "boolean":
        lowered = stripped.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        return raw_val
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            return raw_val
    if ptype == "number":
        try:
            return float(stripped)
        except ValueError:
            return raw_val
    # 无 schema 时仅对单行且以 `{` 或 `[` 开头的对象/数组做安全 JSON 解析，纯字符串与 RAW 原样保留。
    if ptype is None and not is_raw and stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                return parsed
        except (json.JSONDecodeError, ValueError):
            pass
    return raw_val


def _parse_heredoc_action_block(raw_body, allowed_tool_names, tool_schemas=None):
    """解析 ```action 块内的 L3 `@call` / `@arg` / `<<<RAW ... RAW>>>` 语法（支持单块内多 @call）。"""
    lines = raw_body.splitlines()
    if not any(HEREDOC_CALL_LINE_RE.match(ln) for ln in lines):
        return []

    parsed_sections = []
    current_name = None
    current_args = []  # list of (key, value, is_raw)
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        m_call = HEREDOC_CALL_LINE_RE.match(ln)
        if m_call:
            if current_name is not None:
                parsed_sections.append((current_name, current_args))
            current_name = _clean_tool_name(m_call.group(1))
            current_args = []
            i += 1
            continue

        m_arg = HEREDOC_ARG_LINE_RE.match(ln)
        if m_arg and current_name is not None:
            key = m_arg.group(1).strip()
            rest = m_arg.group(2).strip()
            i += 1
            if rest == "<<<RAW" or (not rest and i < n and lines[i].strip() == "<<<RAW"):
                if rest != "<<<RAW":
                    i += 1  # consume <<<RAW line
                raw_buf = []
                while i < n and lines[i].strip() != "RAW>>>":
                    raw_buf.append(lines[i])
                    i += 1
                if i < n and lines[i].strip() == "RAW>>>":
                    i += 1
                current_args.append((key, "\n".join(raw_buf), True))
            else:
                val_lines = [rest] if rest else []
                while i < n and not HEREDOC_ARG_LINE_RE.match(lines[i]) and not HEREDOC_CALL_LINE_RE.match(lines[i]):
                    if lines[i].strip() == "<<<RAW":
                        i += 1
                        while i < n and lines[i].strip() != "RAW>>>":
                            val_lines.append(lines[i])
                            i += 1
                        if i < n and lines[i].strip() == "RAW>>>":
                            i += 1
                        break
                    val_lines.append(lines[i])
                    i += 1
                while len(val_lines) > 1 and not val_lines[-1].strip():
                    val_lines.pop()
                current_args.append((key, "\n".join(val_lines), False))
            continue

        i += 1

    if current_name is not None:
        parsed_sections.append((current_name, current_args))

    calls = []
    for tool_name, arg_entries in parsed_sections:
        if not tool_name:
            continue
        if allowed_tool_names and tool_name not in allowed_tool_names:
            logger.warning("Skipping disallowed heredoc action call name=%s", tool_name)
            continue
        schema = (tool_schemas or {}).get(tool_name) or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        if not isinstance(props, dict):
            props = {}
        arguments = {}
        for key, raw_val, is_raw in arg_entries:
            arguments[key] = _coerce_heredoc_value(raw_val, props.get(key), is_raw=is_raw)
        if schema:
            arguments = _coerce_by_schema(arguments, schema)
        calls.append({"name": tool_name, "arguments": arguments})
    return calls


def _extract_action_fenced_calls(cleaned, allowed_tool_names, tool_schemas=None):
    """解析 Markdown ```action 围栏块（可多个，可混合正文，支持 L3 Heredoc 与 JSON 两种负载）。

    - JSON 负载：使用字符串感知的大括号平衡扫描，并容忍 JSON 末尾与闭合围栏之间 1–2 个多余 `}`。
    - Heredoc 负载：使用 `<<<RAW ... RAW>>>` 感知的行扫描，确保内嵌 ```` ```python ```` 不会提前截断外层围栏。
    """
    spans = []
    entries = []
    cursor = 0
    length = len(cleaned)
    while cursor < length:
        open_match = ACTION_FENCE_OPEN_RE.search(cleaned, cursor)
        if not open_match:
            break
        block_start = open_match.start()
        body_start = open_match.end()
        # 跳过空白找到 JSON 起始。
        probe = body_start
        while probe < length and cleaned[probe].isspace():
            probe += 1
        obj_text = None
        obj_end = None
        if probe < length and cleaned[probe] == "{":
            obj_text, obj_end = _extract_balanced_brace_segment(cleaned, probe)
        if obj_text is not None and obj_end is not None:
            # 可选地吞掉紧随 JSON 之后的 1–2 个多余 `}` 与闭合 ``` / ```` 围栏行。
            span_end = obj_end
            close_m = re.match(
                r'(?:[ \t]*\r?\n?[ \t]*\}){0,2}[ \t]*\r?\n?[ \t]*`{3,}[ \t]*(?:\r?\n|$)',
                cleaned[obj_end:],
            )
            if close_m:
                span_end = obj_end + close_m.end()
            else:
                extra_brace = re.match(r'(?:[ \t]*\r?\n?[ \t]*\}){1,2}[ \t]*(?:\r?\n|$)', cleaned[obj_end:])
                if extra_brace:
                    span_end = obj_end + extra_brace.end()
            spans.append((block_start, span_end))
            entries.append(obj_text)
            cursor = span_end
            continue

        # 非 JSON / Heredoc / 平衡大括号失败：使用 RAW-aware 行扫描定位外层闭合 ```。
        close_start, close_end = _scan_action_fence_end(cleaned, body_start)
        if close_start is not None:
            span_end = close_end
            raw_seg = cleaned[body_start:close_start]
            # 若块内是嵌套 ```bash ... ```，吞掉紧随其后的外层闭合 ``` 行。
            if re.match(r'^\s*```(?:bash|sh|shell)\b', raw_seg, re.IGNORECASE):
                outer_close = re.match(r'[ \t]*```[ \t]*(?:\r?\n|$)', cleaned[span_end:])
                if outer_close:
                    span_end += outer_close.end()
            spans.append((block_start, span_end))
            entries.append(raw_seg)
            cursor = span_end
        else:
            spans.append((block_start, length))
            entries.append(cleaned[body_start:])
            cursor = length

    if not entries:
        return [], None

    tool_calls = []
    for raw_body in entries:
        heredoc_calls = _parse_heredoc_action_block(
            raw_body, allowed_tool_names, tool_schemas=tool_schemas
        )
        if heredoc_calls:
            for call in heredoc_calls:
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
                    },
                })
            continue

        stripped = _repair_action_body(raw_body)
        payload = _load_relaxed_json(stripped)
        call = _parse_action_payload(payload, allowed_tool_names, log_prefix="action-fenced") if payload else None
        if not call:
            malformed = _parse_malformed_named_tool_payload(stripped)
            if malformed and (not allowed_tool_names or malformed["name"] in allowed_tool_names):
                call = malformed
        if not call:
            call = _extract_bash_fence_in_action(raw_body, allowed_tool_names)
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
        if "arguments" in payload or "args" in payload:
            arguments = payload.get("arguments", payload.get("args", {}))
        else:
            arguments = {k: v for k, v in payload.items() if k != "call"}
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
        seg_start, seg_end = start, end
        # 只剥离紧挨着该调用对象的前置 ```json / ```action（含 3+ 反引号）与后置 ```，避免误删正文里的其它围栏块。
        pre_fence = re.search(r'(?m)^[ \t]*`{3,}(?:json|action)?[ \t]*\r?\n?$', cleaned[cursor:start])
        if pre_fence and pre_fence.end() == (start - cursor):
            seg_start = cursor + pre_fence.start()
        post_fence = re.match(r'[ \t]*\r?\n?[ \t]*`{3,}[ \t]*(?:\r?\n|$)', cleaned[end:])
        if post_fence:
            seg_end = end + post_fence.end()
        if seg_start > cursor:
            remaining_parts.append(cleaned[cursor:seg_start])
        cursor = max(cursor, seg_end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])
    remaining = "".join(remaining_parts)
    # 清理调用对象被移除后留下的空数组括号与逗号行。
    remaining = re.sub(r"(?m)^\s*[\[\],]+\s*$", "", remaining)
    return tool_calls, _clean_remaining_text(remaining, keep_action_fence=True)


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


def _extract_double_fence_call_blocks(cleaned, allowed_tool_names):
    """兜底解析无 ```action 外壳的 ```call":"Tool","arguments":{...}} 畸形调用。"""
    spans = []
    tool_calls = []
    cursor = 0
    length = len(cleaned)
    while cursor < length:
        m = DOUBLE_FENCE_CALL_OPEN_RE.search(cleaned, cursor)
        if not m:
            break
        start = m.start()
        repaired_tail = _repair_action_body(cleaned[start:])
        if not repaired_tail.startswith("{"):
            cursor = m.end()
            continue
        obj_text, rel_end = _extract_balanced_brace_segment(repaired_tail, 0)
        if not obj_text or not rel_end:
            cursor = m.end()
            continue
        payload = _load_relaxed_json(obj_text)
        call = _parse_action_payload(payload, allowed_tool_names, log_prefix="double-fence") if payload else None
        if not call:
            cursor = m.end()
            continue
        # 估算原文结束位置：repaired_tail 相对 cleaned[start:] 可能少 2-3 个前导字符
        close_pos = cleaned.find(obj_text[-min(24, len(obj_text)):], start)
        if close_pos >= 0:
            end = close_pos + min(24, len(obj_text))
        else:
            end = min(length, start + rel_end + 3)
        post_fence = re.match(r'[ \t]*\r?\n?[ \t]*```[ \t]*(?:\r?\n|$)', cleaned[end:])
        if post_fence:
            end += post_fence.end()
        spans.append((start, end))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
            },
        })
        cursor = end

    if not tool_calls:
        return [], None
    remaining_parts = []
    pos = 0
    for s, e in spans:
        if s > pos:
            remaining_parts.append(cleaned[pos:s])
        pos = max(pos, e)
    if pos < length:
        remaining_parts.append(cleaned[pos:])
    return tool_calls, _clean_remaining_text("".join(remaining_parts), keep_action_fence=True)


def _extract_fn_named_tool_calls(cleaned, allowed_tool_names):
    """窄范围回退：解析 `<fn_<allowed_tool>>{...}</fn_<allowed_tool>>`（严格限定在 allowed_tool_names 内）。"""
    if not allowed_tool_names:
        return [], None

    spans = []
    entries = []
    for match in FN_NAMED_BLOCK_RE.finditer(cleaned):
        tool_name = match.group(1)
        if tool_name.lower() == "call" or tool_name not in allowed_tool_names:
            continue
        spans.append((match.start(), match.end()))
        entries.append((tool_name, match.group(2)))

    tail_offset = spans[-1][1] if spans else 0
    for match in FN_NAMED_OPEN_RE.finditer(cleaned, tail_offset):
        tool_name = match.group(1)
        if tool_name.lower() == "call" or tool_name not in allowed_tool_names:
            continue
        spans.append((match.start(), len(cleaned)))
        entries.append((tool_name, cleaned[match.end():]))
        break

    if not entries:
        return [], None

    tool_calls = []
    matched_spans = []
    for (start, end), (tool_name, body) in zip(spans, entries):
        call = _parse_tool_call_body(body.strip(), tool_name=tool_name)
        if not call:
            continue
        matched_spans.append((start, end))
        tool_calls.append({
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(
                    _coerce_tool_arguments(call["name"], call.get("arguments", {})),
                    ensure_ascii=False,
                ),
            },
        })

    if not tool_calls:
        return [], None

    remaining_parts = []
    cursor = 0
    for start, end in sorted(matched_spans):
        if start > cursor:
            remaining_parts.append(cleaned[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(cleaned):
        remaining_parts.append(cleaned[cursor:])
    return tool_calls, _clean_remaining_text("".join(remaining_parts))


def _run_fallback_extractors(cleaned, allowed_tool_names, tool_schemas=None):
    fenced_calls, fenced_remaining = _extract_action_fenced_calls(
        cleaned, allowed_tool_names, tool_schemas=tool_schemas
    )
    if fenced_calls:
        combined = list(fenced_calls)
        rem = fenced_remaining
        # 避免并行/混合格式（fenced ```action + 裸 JSON {"call":...} 或 <action>{...}）漏掉另一条调用。
        if rem:
            for extra_extractor in (_extract_json_action_calls, _extract_double_fence_call_blocks):
                if not rem:
                    break
                extra_calls, extra_rem = extra_extractor(rem, allowed_tool_names)
                if extra_calls:
                    combined.extend(extra_calls)
                    rem = extra_rem
        return _apply_schema_to_calls(combined, tool_schemas), rem

    for extractor in (
        _extract_json_action_calls,
        _extract_double_fence_call_blocks,
        _extract_fn_named_tool_calls,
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


def extract_tool_calls(content, allowed_tool_names=None, tool_schemas=None, require_marker=False):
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
    unclosed_tail_start = None

    if matches:
        tail_offset = matches[-1].end()
        tail_openings = list(open_pattern.finditer(cleaned, tail_offset))
        if tail_openings:
            unclosed_tail_start = tail_openings[0].start()
            for index, opening in enumerate(tail_openings):
                end = tail_openings[index + 1].start() if index + 1 < len(tail_openings) else len(cleaned)
                body = cleaned[opening.end():end].strip()
                if not body:
                    continue
                matches.append((opening.group(1), body))
    elif '<tool_call' in cleaned:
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
        if require_marker and find_tool_call_open(cleaned, allowed_tool_names=allowed_tool_names) < 0:
            if "DSML" in content:
                return None, _clean_remaining_text(cleaned) or ""
            return None, content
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
        base_text = cleaned[:unclosed_tail_start] if unclosed_tail_start is not None else cleaned
        remaining = match_pattern.sub('', base_text).strip()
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
