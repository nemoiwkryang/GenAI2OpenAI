import html
import json
import re
from typing import Any

from flask import jsonify

MAX_UPSTREAM_BODY_CHARS = 500
SAFE_DIAGNOSTIC_HEADERS = (
    "x-request-id",
    "x-trace-id",
    "cf-ray",
    "x-amzn-requestid",
    "retry-after",
)
REQUEST_ID_HEADERS = (
    "x-request-id",
    "x-trace-id",
    "cf-ray",
    "x-amzn-requestid",
)

_BEARER_RE = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_BASIC_AUTH_RE = re.compile(r"\b(Basic)\s+[A-Za-z0-9+/=]{8,}", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_SENSITIVE_JSON_KV_RE = re.compile(
    r'("(?:authorization|x-access-token|x-api-key|api[_-]?key|access[_-]?token|'
    r'refresh[_-]?token|id[_-]?token|cookie|set-cookie|password|passwd|secret)"\s*:\s*)"(?:[^"\\]|\\.)*"',
    re.IGNORECASE,
)
_COOKIE_HEADER_RE = re.compile(
    r"\b((?:set-)?cookie)(\s*:\s*)[^\r\n\"'}]*",
    re.IGNORECASE,
)
_AUTH_HEADER_RE = re.compile(
    r"\b(authorization)(\s*:\s*)(?:Bearer|Basic)?\s*[^\r\n\"',;}\]]+",
    re.IGNORECASE,
)
_SENSITIVE_KV_RE = re.compile(
    r"\b(authorization|x-access-token|x-api-key|api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|id[_-]?token|cookie|set-cookie|password|passwd|secret)"
    r"(\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,&;}\]]+)",
    re.IGNORECASE,
)

_HTML_DETECT_RE = re.compile(r"<(?:!doctype|html|head|title|body|h[1-3])\b", re.IGNORECASE)
_HTML_TITLE_RE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_STRIP_BLOCKS_RE = re.compile(
    r"<(?:script|style|head)\b[^>]*>.*?</(?:script|style|head)>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

_INVALID_INPUT_RE = re.compile(
    r"(?:"
    r"非法的?\s*base64|"
    r"非法[^\n]{0,12}(?:图片|参数|格式|数据|请求|输入)|"
    r"(?:无效|不支持)[^\n]{0,8}(?:图片|base64|参数|格式|模型)|"
    r"图片(?:格式|解析失败|数据错误|无效)|"
    r"(?:参数错误|参数无效|请求参数|缺少必填|缺少参数)|"
    r"(?:上下文过长|上下文长度|输入过长|内容过长|超出最大长度|超出上下文|超出\s*token|"
    r"超过最大[^\n]{0,6}(?:长度|token|上下文))|"
    r"invalid[_\s-]*(?:request|param|parameter|argument|input|format|base64|image|url|media|content|message|role|tool|schema|model|data)|"
    r"bad\s+request|malformed|missing\s+(?:required|field)|"
    r"context[_\s-]*length|maximum\s+context|too\s+long|token\s+limit|"
    r"payload\s+too\s+large|request\s+too\s+large|entity\s+too\s+large|"
    r"unsupported\s+(?:media|image|format)"
    r")",
    re.IGNORECASE,
)


class UpstreamError(Exception):
    """上游 GenAI 连接失败或返回错误。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_type: str = "upstream_error",
        code: str | None = None,
        upstream_status: int | None = None,
        upstream_body: str | None = None,
        upstream_request_id: str | None = None,
        retry_after: str | None = None,
    ):
        super().__init__(message)
        self.message = str(message)
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.upstream_status = upstream_status
        self.upstream_body = upstream_body
        self.upstream_request_id = upstream_request_id
        self.retry_after = retry_after


def _truncate(text: str, limit: int = MAX_UPSTREAM_BODY_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def sanitize_error_text(text: Any) -> str:
    """防御性脱敏错误信息中的 Bearer / JWT / Cookie / 密钥等凭据。"""
    if text is None:
        return ""
    s = str(text)
    if not s:
        return ""
    s = _SENSITIVE_JSON_KV_RE.sub(r'\1"[REDACTED]"', s)
    s = _COOKIE_HEADER_RE.sub(r"\1\2[REDACTED]", s)
    s = _AUTH_HEADER_RE.sub(r"\1\2[REDACTED]", s)
    s = _BEARER_RE.sub(r"\1 [REDACTED]", s)
    s = _BASIC_AUTH_RE.sub(r"\1 [REDACTED]", s)
    s = _JWT_RE.sub("[REDACTED_JWT]", s)
    s = _SK_KEY_RE.sub("[REDACTED_KEY]", s)
    s = _SENSITIVE_KV_RE.sub(r"\1\2[REDACTED]", s)
    return _SURROGATE_RE.sub("\ufffd", s)


def _sanitize_header_value(value: Any, max_len: int = 128) -> str | None:
    if value is None:
        return None
    cleaned = sanitize_error_text(value).replace("\r", "").replace("\n", "").strip()
    if not cleaned:
        return None
    return cleaned[:max_len]


def _extract_safe_headers(headers: Any) -> dict[str, str]:
    if not headers or not hasattr(headers, "items"):
        return {}
    lowered: dict[str, str] = {}
    for k, v in headers.items():
        lk = str(k).lower()
        if lk in SAFE_DIAGNOSTIC_HEADERS and lk not in lowered:
            safe_val = _sanitize_header_value(v)
            if safe_val:
                lowered[lk] = safe_val
    return lowered


def _extract_html_snippet(raw_html: str) -> str:
    title = ""
    m = _HTML_TITLE_RE.search(raw_html)
    if m:
        title = _WS_RE.sub(" ", html.unescape(_HTML_TAG_RE.sub(" ", m.group(1)))).strip()

    without_blocks = _HTML_STRIP_BLOCKS_RE.sub(" ", raw_html)
    body_text = _WS_RE.sub(" ", html.unescape(_HTML_TAG_RE.sub(" ", without_blocks))).strip()
    if title and body_text:
        if body_text.lower().startswith(title.lower()):
            return body_text
        if title.lower() in body_text.lower():
            return body_text
        return f"{title}: {body_text}"
    return title or body_text


def _clean_code(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = _sanitize_header_value(value, max_len=64)
    if not text or text in ("0", "200"):
        return None
    return text


def extract_upstream_error_detail(
    status_code: int | None,
    raw_body: Any,
    headers: Any = None,
) -> dict[str, Any]:
    """解析并脱敏上游非 200 / 非法响应体与安全诊断头，构造结构化错误摘要。"""
    diagnostic_headers = _extract_safe_headers(headers)
    upstream_request_id = None
    for header_name in REQUEST_ID_HEADERS:
        if header_name in diagnostic_headers:
            upstream_request_id = diagnostic_headers[header_name]
            break
    retry_after = diagnostic_headers.get("retry-after")

    if isinstance(raw_body, bytes):
        text = raw_body.decode("utf-8", errors="replace")
    elif raw_body is None:
        text = ""
    else:
        text = str(raw_body)
    stripped = text.strip()

    detail = ""
    upstream_code: str | None = None
    upstream_body: str | None = None

    if stripped:
        parsed_json = None
        if stripped[0] in ("{", "["):
            try:
                parsed_json = json.loads(stripped)
            except (ValueError, TypeError):
                parsed_json = None

        if isinstance(parsed_json, (dict, list)):
            # 只通过 JSON 解析还原 Unicode，保留字符串里的字面反斜杠。
            stripped = json.dumps(parsed_json, ensure_ascii=False, separators=(",", ":"))

        if isinstance(parsed_json, dict):
            err_field = parsed_json.get("error")
            if isinstance(err_field, dict):
                detail_raw = (
                    err_field.get("message")
                    or err_field.get("detail")
                    or err_field.get("msg")
                    or err_field.get("errMsg")
                )
                upstream_code = _clean_code(err_field.get("code") or err_field.get("type"))
            elif isinstance(err_field, str) and err_field.strip():
                detail_raw = err_field.strip()
            else:
                detail_raw = None

            if not detail_raw:
                for key in ("message", "errMsg", "detail", "msg"):
                    val = parsed_json.get(key)
                    if isinstance(val, str) and val.strip():
                        detail_raw = val.strip()
                        break
                    if isinstance(val, (dict, list)) and val:
                        detail_raw = json.dumps(val, ensure_ascii=False)
                        break

            if upstream_code is None:
                upstream_code = _clean_code(
                    parsed_json.get("code") or parsed_json.get("errCode")
                )

            sanitized_body = _truncate(
                _WS_RE.sub(" ", sanitize_error_text(stripped)).strip(),
                MAX_UPSTREAM_BODY_CHARS,
            )
            upstream_body = sanitized_body or None
            if detail_raw:
                detail = _truncate(
                    _WS_RE.sub(" ", sanitize_error_text(detail_raw)).strip(),
                    MAX_UPSTREAM_BODY_CHARS,
                )
            else:
                detail = sanitized_body
        elif parsed_json is None and _HTML_DETECT_RE.search(stripped):
            snippet = _extract_html_snippet(stripped)
            cleaned = _truncate(sanitize_error_text(snippet), MAX_UPSTREAM_BODY_CHARS)
            detail = cleaned
            upstream_body = cleaned or None
        else:
            cleaned = _truncate(
                _WS_RE.sub(" ", sanitize_error_text(stripped)).strip(),
                MAX_UPSTREAM_BODY_CHARS,
            )
            detail = cleaned
            upstream_body = cleaned or None

    if status_code is not None:
        message = f"Upstream API error ({status_code}): {detail}" if detail else f"Upstream API error ({status_code})"
    else:
        message = f"Upstream error: {detail}" if detail else "Upstream error"

    if upstream_request_id:
        message = f"{message} [request_id={upstream_request_id}]"

    return {
        "message": message,
        "detail": detail,
        "upstream_status": int(status_code) if status_code is not None else None,
        "upstream_body": upstream_body,
        "upstream_request_id": upstream_request_id,
        "retry_after": retry_after,
        "upstream_code": upstream_code,
        "diagnostic_headers": diagnostic_headers,
    }


def looks_like_quota_message(message: str) -> bool:
    lowered = str(message or "").lower()
    return (
        ("额度" in lowered and ("上限" in lowered or "不足" in lowered))
        or "quota" in lowered
        or "insufficient_quota" in lowered
    )


def looks_like_rate_limit_message(message: str) -> bool:
    text = str(message or "")
    lowered = text.lower()
    return "限流" in text or "rate limit" in lowered or "too many requests" in lowered


def looks_like_invalid_input_message(message: str) -> bool:
    if not message:
        return False
    return bool(_INVALID_INPUT_RE.search(str(message)))


def classify_upstream_error(
    status_code: int | None = None,
    detail: str = "",
    raw_body: str | None = None,
    *,
    default_code: str | None = None,
) -> tuple[int, str, str | None]:
    """将上游 HTTP 状态码与错误正文准确映射为 (http_status, error_type, code)。"""
    probe = detail or raw_body or ""

    if looks_like_quota_message(probe):
        return 429, "insufficient_quota", default_code or "insufficient_quota"

    if status_code == 401:
        return 401, "authentication_error", default_code or "authentication_error"

    if status_code == 403:
        return 403, "permission_error", default_code or "permission_error"

    if status_code == 429 or looks_like_rate_limit_message(probe):
        return 429, "rate_limit_error", default_code or "rate_limit_exceeded"

    if status_code is not None and 400 <= status_code < 500:
        mapped_status = status_code if status_code in (400, 404, 413, 422) else 400
        return mapped_status, "invalid_request_error", default_code

    if (status_code is None or status_code == 200) and looks_like_invalid_input_message(probe):
        return 400, "invalid_request_error", default_code

    if status_code in (502, 503, 504):
        default_5xx_codes = {
            502: "bad_gateway",
            503: "service_unavailable",
            504: "gateway_timeout",
        }
        return status_code, "upstream_error", default_code or default_5xx_codes[status_code]

    if status_code is not None and status_code >= 500:
        return 502, "upstream_error", default_code or f"upstream_{status_code}"

    return 502, "upstream_error", default_code


def infer_http_status(
    error_type: str | None = None,
    *,
    code: str | None = None,
    upstream_status: int | None = None,
    status_code: int | None = None,
) -> int:
    if isinstance(status_code, int) and 400 <= status_code < 600:
        return status_code
    if error_type == "authentication_error":
        return 401
    if error_type == "permission_error":
        return 403
    if error_type in ("rate_limit_error", "insufficient_quota") or code == "insufficient_quota":
        return 429
    if error_type == "invalid_request_error":
        if upstream_status in (400, 404, 413, 422):
            return upstream_status
        return 400
    if upstream_status in (502, 503, 504):
        return upstream_status
    return 502


def upstream_error_from_event(event: dict[str, Any]) -> UpstreamError:
    error_type = event.get("error_type") or "upstream_error"
    code = event.get("code")
    upstream_status = event.get("upstream_status")
    status_code = infer_http_status(
        error_type,
        code=code,
        upstream_status=upstream_status,
        status_code=event.get("status_code"),
    )
    return UpstreamError(
        event.get("message", "Upstream error"),
        status_code=status_code,
        error_type=error_type,
        code=code,
        upstream_status=upstream_status,
        upstream_body=event.get("upstream_body"),
        upstream_request_id=event.get("upstream_request_id"),
        retry_after=event.get("retry_after"),
    )


def apply_error_headers(
    response,
    *,
    upstream_status: int | None = None,
    code: str | None = None,
    upstream_request_id: str | None = None,
    retry_after: str | None = None,
):
    if upstream_status is not None:
        response.headers["X-Upstream-Status"] = str(upstream_status)
    safe_code = _sanitize_header_value(code, max_len=64)
    if safe_code:
        response.headers["X-Upstream-Error-Code"] = safe_code
    safe_req_id = _sanitize_header_value(upstream_request_id, max_len=128)
    if safe_req_id:
        response.headers["X-Upstream-Request-Id"] = safe_req_id
    safe_retry_after = _sanitize_header_value(retry_after, max_len=64)
    if safe_retry_after:
        response.headers["Retry-After"] = safe_retry_after
    return response


def openai_error(
    message,
    error_type="invalid_request_error",
    code=None,
    status=400,
    *,
    upstream_status=None,
    upstream_body=None,
    upstream_request_id=None,
    retry_after=None,
):
    """Return an OpenAI-formatted JSON error response."""
    error_obj = {
        "message": message,
        "type": error_type,
        "code": code,
    }
    if upstream_status is not None:
        error_obj["upstream_status"] = upstream_status
    if upstream_body is not None:
        error_obj["upstream_body"] = upstream_body
    if upstream_request_id is not None:
        error_obj["upstream_request_id"] = upstream_request_id
    if retry_after is not None:
        error_obj["retry_after"] = retry_after
    resp = jsonify({"error": error_obj})
    is_upstream = (
        upstream_status is not None
        or upstream_body is not None
        or upstream_request_id is not None
        or retry_after is not None
        or error_type in ("upstream_error", "rate_limit_error", "insufficient_quota")
        or (isinstance(code, str) and code.startswith("upstream_"))
    )
    apply_error_headers(
        resp,
        upstream_status=upstream_status,
        code=code if is_upstream else None,
        upstream_request_id=upstream_request_id,
        retry_after=retry_after,
    )
    return resp, status


def make_error_chunk(
    message,
    error_type="upstream_error",
    code=None,
    *,
    status_code=None,
    upstream_status=None,
    upstream_body=None,
    upstream_request_id=None,
    retry_after=None,
):
    """流式响应里的错误事件，采用 OpenAI 的 error 对象形态。

    不能把错误文本塞进 delta.content：那样客户端会把它当成模型正常输出。
    """
    error_obj = {
        "message": message,
        "type": error_type,
        "code": code,
    }
    if status_code is not None:
        error_obj["status_code"] = status_code
    if upstream_status is not None:
        error_obj["upstream_status"] = upstream_status
    if upstream_body is not None:
        error_obj["upstream_body"] = upstream_body
    if upstream_request_id is not None:
        error_obj["upstream_request_id"] = upstream_request_id
    if retry_after is not None:
        error_obj["retry_after"] = retry_after
    error = {"error": error_obj}
    return f"data: {json.dumps(error, ensure_ascii=False)}\n\ndata: [DONE]\n\n"


def prime_sse_generator(gen):
    """在发出 HTTP 200 SSE 响应头前预拉首个 chunk，用于首帧前错误透传。"""
    try:
        first_chunk = next(gen)
    except StopIteration:
        if hasattr(gen, "close"):
            gen.close()
        return None, None
    except Exception:
        if hasattr(gen, "close"):
            gen.close()
        raise
    return first_chunk, gen


def chain_first_chunk(first_chunk, gen):
    """将预拉的首个 chunk 与剩余生成器串联，并在提前终止时透传 close()。"""
    try:
        if first_chunk is not None:
            yield first_chunk
        if gen is not None:
            yield from gen
    finally:
        if gen is not None and hasattr(gen, "close"):
            gen.close()


def parse_openai_sse_error(chunk: str) -> dict[str, Any] | None:
    """判断 OpenAI Chat SSE 首块是否为错误事件，是则返回 error 对象。"""
    if not chunk:
        return None
    for line in chunk.strip().splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return None
        if isinstance(data, dict) and isinstance(data.get("error"), dict) and "choices" not in data:
            return data["error"]
        return None
    return None


def parse_named_sse_chunk(chunk: str) -> tuple[str | None, dict[str, Any] | None]:
    """解析带 `event:` 与 `data:` 行的 SSE 块（Anthropic / Responses 共用）。"""
    event_name = None
    event_data = None
    if not chunk:
        return None, None
    for line in chunk.strip().splitlines():
        if line.startswith("event: "):
            event_name = line[7:].strip()
        elif line.startswith("data: "):
            try:
                parsed = json.loads(line[6:])
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                event_data = parsed
    return event_name, event_data
