"""L4 surgical 2-hop format rescue for broken/malformed tool-call drafts.

Invoked ONLY as a last-resort fallback when strict local parsing returns 0 tool calls
AND `looks_like_attempted_tool_syntax(raw_text)` confirms the draft contains broken
tool-call syntax (NEVER on normal plain text or pure planning prose).

Control via env:
  GENAI_FORMAT_RESCUE_MODE = llm (default) | off
  GENAI_FORMAT_RESCUE_MODEL = qwen-instruct (default)
  GENAI_FORMAT_RESCUE_TIMEOUT = 4.0 (seconds)
"""

import json
import logging
import os
import re

import requests

from config import GENAI_URL, build_genai_headers
from tools.parsing import extract_tool_calls
from tools.prompts import _format_schema_type

logger = logging.getLogger(__name__)

_MAX_DRAFT_CHARS = 32000

_ATTEMPTED_TOOL_SYNTAX_RE = re.compile(
    r"`{3,}(?:action|turn)\b|"
    r'`{3,}\s*"?call"?\s*:|'
    r"<\s*fn_[A-Za-z0-9_.-]+|"
    r"<\s*invoke\b|"
    r"<\s*tool_call\b|"
    r"<\|open\|>|"
    r"<\s*[|｜]\s*DSML\s*[|｜]|"
    r'\{\s*"call"\s*:',
    re.IGNORECASE,
)
_HEREDOC_CALL_LINE_RE = re.compile(r"(?m)^[ \t]*@call[ \t]+([A-Za-z_][A-Za-z0-9_.:-]*)[ \t]*$")
_JSON_NAME_KEY_RE = re.compile(r'\{\s*"name"\s*:\s*"[A-Za-z_][A-Za-z0-9_.:-]*"')
_JSON_ARGUMENTS_KEY_RE = re.compile(r'"arguments"\s*:')

_RESCUE_SYSTEM_TEMPLATE = """\
You are a fast, strict tool-call format converter.
Available operations (use ONLY exact names from this list):

{operations}

Task:
You will be given an assistant's draft output containing a malformed or non-standard tool call that failed strict parsing.
- Convert ONLY the concrete tool call(s) present in the draft into valid triple-backtick `action` JSON block(s):

```action
{{"call": "<exact-operation-name>", "arguments": {{<arguments-as-json>}}}}
```

- Preserve all commands, file paths, code, and parameters from the draft accurately; properly escape quotes and newlines in JSON strings; do NOT invent unrelated commands or fake arguments.
- If the draft is a normal final answer or does NOT contain a concrete tool call with recoverable arguments, output ONLY the single word:
NONE"""


def _is_rescue_enabled():
    mode = os.environ.get("GENAI_FORMAT_RESCUE_MODE", "llm").strip().lower()
    return mode not in ("", "0", "off", "false", "none")


def looks_like_attempted_tool_syntax(text, allowed_tool_names=None):
    """Strict gate: True ONLY when `text` contains broken/attempted tool-call syntax.

    Never matches normal plain-text replies, Markdown code snippets, or pure planning prose.
    """
    if not text or not isinstance(text, str):
        return False
    if _ATTEMPTED_TOOL_SYNTAX_RE.search(text):
        return True
    if _JSON_NAME_KEY_RE.search(text) and _JSON_ARGUMENTS_KEY_RE.search(text):
        return True
    for match in _HEREDOC_CALL_LINE_RE.finditer(text):
        if not allowed_tool_names or match.group(1) in allowed_tool_names:
            return True
    return False


def _format_rescue_operations(allowed_tool_names, tool_schemas=None):
    schemas = tool_schemas if isinstance(tool_schemas, dict) else {}
    names = sorted(str(n) for n in (allowed_tool_names or []) if n)
    lines = []
    for name in names:
        schema = schemas.get(name) if isinstance(schemas.get(name), dict) else {}
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = set(schema.get("required") or [])
        args = []
        for key, prop_schema in props.items():
            marker = "" if key in required else "?"
            args.append(f"{key}{marker}: {_format_schema_type(prop_schema)}")
        lines.append(f"- {name}({', '.join(args)})")
    return "\n".join(lines)


def _call_rescue_model(raw_text, allowed_tool_names, tool_schemas, config, rescue_model, timeout):
    if config is None or getattr(config, "token_manager", None) is None:
        return None
    try:
        token = config.token_manager.get_token()
    except Exception:
        return None
    if (
        not token
        or not isinstance(token, str)
        or len(token) < 12
        or token in ("tok", "token", "test-token", "fake-token")
    ):
        return None

    operations_text = _format_rescue_operations(allowed_tool_names, tool_schemas)
    system_prompt = _RESCUE_SYSTEM_TEMPLATE.format(operations=operations_text)
    draft = raw_text[:_MAX_DRAFT_CHARS]
    chat_info = (
        "Convert the following broken tool-call draft into valid ```action JSON block(s), "
        "or reply ONLY `NONE` if it is a final answer or lacks concrete arguments:\n\n"
        "<assistant_draft>\n"
        f"{draft}\n"
        "</assistant_draft>"
    )

    headers = build_genai_headers(token)
    payload = {
        "chatInfo": chat_info,
        "messages": [{"role": "system", "content": system_prompt}],
        "type": "3",
        "stream": True,
        "aiType": rescue_model,
        "aiSecType": "1",
        "promptTokens": 0,
        "rootAiType": "xinference",
        "maxToken": 2048,
        "thinking": False,
        "netGo": False,
    }
    resp = None
    try:
        resp = requests.post(GENAI_URL, headers=headers, json=payload, stream=True, timeout=timeout)
        if resp.status_code != 200:
            return None
        chunks = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line in ("[DONE]", "data:[DONE]", "data: [DONE]"):
                break
            if line.startswith("data:"):
                line = line[5:].strip()
                if not line or line == "[DONE]":
                    break
            try:
                frame = json.loads(line)
            except ValueError:
                continue
            if not isinstance(frame, dict):
                continue
            if frame.get("error") or frame.get("errMsg") or frame.get("success") is False:
                return None
            choices = frame.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                chunks.append(piece)
        return "".join(chunks).strip()
    except Exception as exc:
        logger.debug("L4 format rescue request failed (%s); failing open", exc)
        return None
    finally:
        if resp is not None and hasattr(resp, "close"):
            try:
                resp.close()
            except Exception:
                pass


def rescue_malformed_tool_calls(raw_text, allowed_tool_names, tool_schemas=None, config=None):
    """Attempt surgical 2-hop conversion of a broken tool-call draft into valid tool calls.

    Returns a non-empty list of OpenAI tool_call dicts on success, or ``None`` (fail-open)
    when disabled, gated out, returning ``NONE``, failing strict parsing, or on any error/timeout.
    """
    if not _is_rescue_enabled():
        return None
    if not raw_text or not allowed_tool_names:
        return None
    if not looks_like_attempted_tool_syntax(raw_text, allowed_tool_names=allowed_tool_names):
        return None

    rescue_model = os.environ.get("GENAI_FORMAT_RESCUE_MODEL", "qwen-instruct").strip() or "qwen-instruct"
    try:
        timeout = float(os.environ.get("GENAI_FORMAT_RESCUE_TIMEOUT", "4.0"))
    except ValueError:
        timeout = 4.0
    if timeout <= 0:
        timeout = 4.0

    rescued_raw = _call_rescue_model(
        raw_text,
        allowed_tool_names,
        tool_schemas,
        config,
        rescue_model,
        timeout,
    )
    if not rescued_raw:
        return None
    if rescued_raw.upper().startswith("NONE"):
        return None

    tool_calls, _remaining = extract_tool_calls(
        rescued_raw,
        allowed_tool_names=allowed_tool_names,
        tool_schemas=tool_schemas,
        require_marker=True,
    )
    if not tool_calls:
        return None
    logger.info(
        "L4 format rescue (%s) recovered %d tool call(s): %s",
        rescue_model,
        len(tool_calls),
        [c.get("function", {}).get("name") for c in tool_calls],
    )
    return tool_calls
