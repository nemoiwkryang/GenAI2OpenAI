import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime

import requests

from config import GENAI_URL, build_genai_headers, model_registry
from errors import (
    UpstreamError,
    classify_upstream_error,
    extract_upstream_error_detail,
    looks_like_quota_message,
    looks_like_rate_limit_message,
    make_error_chunk,
    sanitize_error_text,
    upstream_error_from_event,
)
from provider.features import search_sources
from provider.format_rescue import rescue_malformed_tool_calls
from provider.prefix_cache import (
    build_prompt_fingerprint,
    count_prompt_images,
    estimate_cached_tokens,
    is_simulated_cache_enabled,
    lookup_prefix_match,
    record_prompt_fingerprint,
)
from provider.token_count import count_messages_tokens, count_text_tokens
from tools.parsing import (
    ThinkStreamSplitter,
    _clean_remaining_text,
    extract_tool_calls,
    find_tool_call_open,
    strip_unparsed_action_fence,
    tool_call_prefix_len,
)
from tools.prompts import (
    build_tool_retry_reminder,
    coerce_mid_conversation_system_messages,
    flatten_message_content,
    model_uses_action_heredoc,
    model_uses_action_landing_pad,
    normalize_message_content,
)

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")

# 上游几十万 token 的大 prompt 首 token 可能远超 60s，用长超时避免被误判为失败。
UPSTREAM_TIMEOUT = 300

_SEMAPHORE_LOCK = threading.Lock()
_MODEL_SEMAPHORES: dict[tuple[str, int], threading.Semaphore] = {}


DEFAULT_MODEL_CONCURRENCY_MAP = {
    "qwen-instruct": 8,
    "chatglm": 8,
    "deepseek-pro": 6,
    "kimi-k3": 4,
}


def _parse_model_concurrency_map(raw: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in raw.split(","):
        part = item.strip()
        if not part or ("=" not in part and ":" not in part):
            continue
        sep = "=" if "=" in part else ":"
        name, val = part.split(sep, 1)
        key = name.strip().lower()
        if not key:
            continue
        try:
            limit = int(val.strip())
        except ValueError:
            continue
        if limit > 0:
            result[key] = limit
    return result


def _get_model_concurrency(model: str | None = None) -> int:
    """获取单模型并发上限：优先 GENAI_MODEL_CONCURRENCY_MAP / 默认表，否则回退 GENAI_MODEL_CONCURRENCY。"""
    if model:
        model_key = str(model).strip().lower()
        raw_map = os.environ.get("GENAI_MODEL_CONCURRENCY_MAP")
        if raw_map is None:
            if model_key in DEFAULT_MODEL_CONCURRENCY_MAP:
                return DEFAULT_MODEL_CONCURRENCY_MAP[model_key]
        else:
            raw_stripped = raw_map.strip()
            if raw_stripped and raw_stripped.lower() not in ("0", "off", "false", "none"):
                parsed = _parse_model_concurrency_map(raw_stripped)
                if model_key in parsed:
                    return parsed[model_key]
    raw = os.environ.get("GENAI_MODEL_CONCURRENCY", "6")
    try:
        value = int(raw)
    except ValueError:
        return 6
    return value if value > 0 else 6


def _get_rate_limit_retries() -> int:
    raw = os.environ.get("GENAI_RATE_LIMIT_RETRIES", "2")
    try:
        return max(0, int(raw))
    except ValueError:
        return 2


def _get_empty_tool_retries() -> int:
    raw = os.environ.get("GENAI_EMPTY_TOOL_RETRIES", "6")
    try:
        return max(0, int(raw))
    except ValueError:
        return 6


def _get_paid_empty_tool_retries() -> int:
    raw = os.environ.get("GENAI_PAID_EMPTY_TOOL_RETRIES", "1")
    try:
        return max(0, int(raw))
    except ValueError:
        return 1


def _get_paid_rate_limit_retries() -> int:
    raw = os.environ.get("GENAI_PAID_RATE_LIMIT_RETRIES", "1")
    try:
        return max(0, int(raw))
    except ValueError:
        return 1


def _get_retry_disable_thinking_attempt() -> int:
    """reasoning-only 空正文重试到第几次起降级为 thinking=False（默认 1，设 0/off 关闭）。"""
    raw = os.environ.get("GENAI_RETRY_DISABLE_THINKING", "1").strip().lower()
    if raw in ("", "0", "off", "false", "none", "no"):
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 1
    return value if value > 0 else 0


_REASONING_SALVAGE_PREFIX_LIMIT = 80
_REASONING_SALVAGE_SAFE_MARGIN = 24


def _should_stream_reasoning() -> bool:
    """工具模式下是否实时流式透传 reasoning_content（默认开启，设 0/off/false 回退全量缓冲）。"""
    raw = os.environ.get("GENAI_STREAM_REASONING", "1").strip().lower()
    return raw not in ("0", "off", "false", "none", "no")


def _can_still_salvage_reasoning(text: str) -> bool:
    """判断已累积的 reasoning 前缀是否仍有机会触发 Sub-cause 1B 打捞（pos <= 80）。

    只要去前导空白后仍可能在前 80 字符内出现工具调用起始标记就返回 True；
    一旦已越过 80 字符且排除末尾残缺前缀，1B 打捞在数学上不可能成立，可立即放开实时流式透传。
    """
    if not text:
        return True
    stripped = text.lstrip()
    if not stripped:
        return True
    pos = find_tool_call_open(stripped)
    if 0 <= pos <= _REASONING_SALVAGE_PREFIX_LIMIT:
        return True
    safe_len = len(stripped) - tool_call_prefix_len(stripped)
    if safe_len > _REASONING_SALVAGE_PREFIX_LIMIT:
        return False
    if pos < 0 and len(stripped) > _REASONING_SALVAGE_PREFIX_LIMIT + _REASONING_SALVAGE_SAFE_MARGIN:
        return False
    return True


def _salvage_trapped_action_from_reasoning(reasoning_text):
    """Sub-cause 1B：thinking=True 时模型偶发省略 </think>，把完整 ```action 块写进 reasoning_content。

    严格限定只在整段思考实质上是完整工具调用块时打捞（绝不误捞普通 CoT 讨论片段）：
    - 工具调用起点 pos == 0，或 0 < pos <= 80 且以 ``` 结尾；
    - extract_tool_calls(..., require_marker=True) 能解析出非空工具调用，且剩余可见文本为空。
    返回 (kept_reasoning, salvaged_content, call_count)；不满足条件返回 None。
    """
    if not reasoning_text:
        return None
    stripped = reasoning_text.strip()
    if not stripped:
        return None
    pos = find_tool_call_open(stripped)
    if pos < 0:
        return None
    if pos > 0 and (pos > 80 or not stripped.endswith("```")):
        return None
    candidate = stripped[pos:]
    tool_calls, remaining = extract_tool_calls(candidate, require_marker=True)
    if not tool_calls or (remaining and remaining.strip()):
        return None
    kept_reasoning = stripped[:pos].rstrip()
    return kept_reasoning, candidate, len(tool_calls)


def _model_is_paid(model: str, model_info=None) -> bool:
    if model_info is not None:
        return bool(getattr(model_info, "is_paid", False)) or bool(getattr(model_info, "is_azure", False))
    key = str(model or "").strip().lower()
    return key.startswith("gpt-6") or key.startswith("gpt6")


def _looks_like_quota_message(message: str) -> bool:
    return looks_like_quota_message(message)


def _get_model_semaphore(model: str) -> threading.Semaphore | None:
    limit = _get_model_concurrency(model)
    if limit <= 0:
        return None
    key = (model, limit)
    with _SEMAPHORE_LOCK:
        sem = _MODEL_SEMAPHORES.get(key)
        if sem is None:
            sem = threading.Semaphore(limit)
            _MODEL_SEMAPHORES[key] = sem
        return sem


def _is_rate_limit_message(message: str) -> bool:
    return looks_like_rate_limit_message(message)


def _make_error_event(
    message: str,
    *,
    status_code: int = 502,
    error_type: str = "upstream_error",
    code: str | None = None,
    upstream_status: int | None = None,
    upstream_body: str | None = None,
    upstream_request_id: str | None = None,
    retry_after: str | None = None,
) -> dict:
    return {
        "type": "error",
        "message": message,
        "status_code": status_code,
        "error_type": error_type,
        "code": code,
        "upstream_status": upstream_status,
        "upstream_body": upstream_body,
        "upstream_request_id": upstream_request_id,
        "retry_after": retry_after,
    }


def _close_response(resp) -> None:
    if resp is not None and hasattr(resp, "close"):
        try:
            resp.close()
        except Exception:
            pass


def convert_messages_to_genai_format(messages):
    """先统一转换中途 system 消息，再取最后一条 user 消息的文本作为当前提问（chatInfo）。"""
    coerced = coerce_mid_conversation_system_messages(messages)
    chat_info = ""
    for msg in reversed(coerced):
        if msg.get("role") == "user":
            chat_info = flatten_message_content(msg.get("content", ""))
            break
    return chat_info


def extract_content_from_genai(response_data):
    try:
        if "choices" in response_data and len(response_data["choices"]) > 0:
            delta = response_data["choices"][0].get("delta", {})
            content = delta.get("content") or None
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or None
            return content, reasoning
    except (KeyError, IndexError, TypeError):
        pass
    return None, None


def estimate_text_tokens(text):
    if not text:
        return 0
    return len(TOKEN_PATTERN.findall(text))


def estimate_messages_tokens(messages):
    """估算整段对话的输入 token，用于填充 usage.prompt_tokens / input_tokens。"""
    return sum(
        estimate_text_tokens(flatten_message_content(msg.get("content", "")))
        for msg in messages
    )


def log_stream_metrics(model, started_at, first_token_at, content_text, reasoning_text):
    total_elapsed = max(time.monotonic() - started_at, 1e-6)
    content_tokens = estimate_text_tokens(content_text)
    reasoning_tokens = estimate_text_tokens(reasoning_text)
    total_tokens = content_tokens + reasoning_tokens

    extra = ""
    if first_token_at is not None:
        ttft_ms = (first_token_at - started_at) * 1000
        extra = f" ttft_ms={ttft_ms:.0f}"

    logger.info(
        "stream metrics model=%s est_tokens=%d content_est=%d reasoning_est=%d toks_per_s=%.2f%s",
        model,
        total_tokens,
        content_tokens,
        reasoning_tokens,
        total_tokens / total_elapsed,
        extra,
    )


from provider.preamble_judge import (
    PREAMBLE_MAX_CHARS as TOOL_PREAMBLE_HOLD_CHARS,
    TOOL_PREAMBLE_CLOSING_RE,
    TOOL_PREAMBLE_PHRASE_RE,
    classify_short_stop,
)


_STUB_STOP_RE = re.compile(r"^[\s.。…·,，!！?？\-—_*`~]+$")


def _has_repetition_loop(text, min_total=96, max_period=16):
    """检测流式输出是否陷入短 token 死循环（如 qwen-instruct 的 'ductductduct...'）。

    仅检查包含字母或数字的周期单元，避免误伤 Markdown 分隔线（--- / ===）或缩进空格。
    """
    if len(text) < min_total:
        return None
    tail = text[-min_total:]
    for period in range(1, max_period + 1):
        unit = tail[-period:]
        if not any(ch.isalnum() for ch in unit):
            continue
        repeats = min_total // period
        if repeats < 6:
            continue
        check_len = period * repeats
        if tail[-check_len:] == unit * repeats:
            return (unit, repeats)
    return None


_FAKE_SYSTEM_REMINDER_RE = re.compile(
    r'^\s*(?:<system-reminder>\s*)?'
    r'Background\s+task\s+[A-Za-z0-9_.:-]+\s+(?:completed|failed|exited|finished)\b',
    re.IGNORECASE,
)


def _looks_like_fake_system_reminder(text):
    """检测模型模仿历史消息编造的假后台任务完成通知（如 <system-reminder>\\nBackground task exec_... completed）。"""
    if not text:
        return False
    return bool(_FAKE_SYSTEM_REMINDER_RE.match(text))


def _looks_like_stub_stop(text):
    """判断短正文是否为退化占位输出（如 '.'、'...'、'。' 等早停输出）。"""
    if not text:
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > 16:
        return False
    return bool(_STUB_STOP_RE.fullmatch(stripped))


def _looks_like_tool_preamble(text, config=None):
    """判断短正文是否很像“准备调用工具”的前言（或改写版假系统通知），采用 B + A2 降级两级判断。"""
    should_retry, _reason = classify_short_stop(text, config=config)
    return should_retry


def split_history_messages(messages):
    """规范化历史消息，合并前置 system，把中途 system 转为 user，并移除最后一条 user。"""
    coerced = coerce_mid_conversation_system_messages(messages)
    for index in range(len(coerced) - 1, -1, -1):
        if coerced[index].get("role") == "user":
            del coerced[index]
            break
    return coerced


def _merge_usage_payload(existing, incoming):
    """合并上游分段下发的 usage，避免后到的精简帧覆盖此前带缓存字段的完整帧。

    例如 qwen-instruct 在首帧和末帧给出带 prompt_tokens_details.cached_tokens 的
    usage，而中间内容帧/结束帧的 usage 只有 prompt_tokens/completion_tokens/total_tokens；
    直接覆盖会让最终日志里的 cached_tokens 恒为 0。
    """
    if not isinstance(incoming, dict):
        return existing
    merged = dict(existing) if isinstance(existing, dict) else {}
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            nested = dict(merged[key])
            nested.update(value)
            merged[key] = nested
        elif value is not None or key not in merged:
            merged[key] = value
    return merged


def iter_genai_stream(
    chat_info,
    history_messages,
    model,
    max_tokens,
    config,
    token=None,
    upstream_options=None,
    tool_retries=0,
    tool_retry_reminder=None,
    protocol=None,
    stream_reasoning=None,
):
    """统一的上游 GenAI 流迭代器，供 Chat / Anthropic / Responses 三个适配层共用。

    依次产出：
        {"type": "delta", "content": str|None, "reasoning": str|None}
        {"type": "done", "finish_reason": str|None}
        {"type": "error", "message": str}

    tool_retries > 0 时，若工具调用响应完全没有正文（典型为原生工具 token
    被上游吞掉），会用带随机 id 的提醒重试。
    """
    token = token or config.token_manager.get_token()
    model_info = model_registry.get_model_info(model)
    root_ai_type = model_registry.get_root_ai_type(model, token)
    headers = build_genai_headers(token)
    paid_model = _model_is_paid(model, model_info)
    is_azure_reasoning = (
        paid_model
        or bool((upstream_options or {}).get("reasoning_effort"))
        or (model_info is not None and getattr(model_info, "thinking_field", None) == "reasoning_effort")
    )
    disable_thinking_at = _get_retry_disable_thinking_attempt()
    effective_tool_retries = max(0, tool_retries)
    if paid_model:
        effective_tool_retries = min(effective_tool_retries, _get_paid_empty_tool_retries())

    sem = _get_model_semaphore(model)
    max_rate_retries = _get_paid_rate_limit_retries() if paid_model else _get_rate_limit_retries()
    max_retries = max_rate_retries
    # PAID 模型设置硬性总上游请求上限（加法预算），避免 (tool_retries+1)*(rate_retries+1) 乘法放大额度消耗。
    total_request_limit = 1 + effective_tool_retries + max_rate_retries if paid_model else None
    total_requests = 0
    acquired = False
    saw_thinking_empty = False
    ever_streamed_reasoning = False
    stream_reasoning_enabled = (
        _should_stream_reasoning() if stream_reasoning is None else bool(stream_reasoning)
    )

    def release_sem():
        nonlocal acquired
        if acquired and sem is not None:
            acquired = False
            sem.release()

    try:
        if sem is not None:
            sem.acquire()
            acquired = True

        for empty_attempt in range(effective_tool_retries + 1):
            current_chat_info = chat_info
            current_history = history_messages
            current_upstream_options = dict(upstream_options or {})
            if empty_attempt > 0:
                reminder = None
                if callable(tool_retry_reminder):
                    try:
                        reminder = tool_retry_reminder(
                            empty_attempt, after_reasoning_empty=saw_thinking_empty
                        )
                    except TypeError:
                        try:
                            reminder = tool_retry_reminder(empty_attempt)
                        except TypeError:
                            reminder = tool_retry_reminder()
                elif protocol:
                    from tools.prompts import build_tool_retry_reminder
                    reminder = build_tool_retry_reminder(
                        protocol,
                        attempt=empty_attempt,
                        after_reasoning_empty=saw_thinking_empty,
                        use_heredoc=(protocol == "action" and model_uses_action_heredoc(model)),
                        use_landing_pad=(protocol == "action" and model_uses_action_landing_pad(model)),
                    )
                else:
                    reminder = tool_retry_reminder
                if reminder:
                    current_chat_info = (
                        f"{chat_info}\n\n{reminder} "
                        f"[retry {empty_attempt}/{effective_tool_retries}]"
                    )
                if (
                    saw_thinking_empty
                    and disable_thinking_at > 0
                    and empty_attempt >= disable_thinking_at
                    and not is_azure_reasoning
                    and current_upstream_options.get("thinking") is not False
                ):
                    current_upstream_options["thinking"] = False
                    if empty_attempt == disable_thinking_at:
                        logger.info(
                            "model=%s retry %d: disabling thinking (thinking=False) after reasoning-only empty "
                            "content while preserving system prompt for Prefix Cache",
                            model, empty_attempt,
                        )
                # 重试策略（默认 late）：
                # - 第 1~3 次重试对 reasoning-only 空回复默认第 1 次起降级 thinking=False 且不改写 system（保护 KV Prefix Cache）；
                # - 第 4 次起仍空回复才收敛 system 到最小协议提示，打破顽固死循环。
                rewrite_mode = os.environ.get("GENAI_RETRY_REWRITE_SYSTEM", "late").strip().lower()
                if protocol in ("action", "json", "invoke") and (
                    rewrite_mode in ("1", "true", "yes", "on", "always")
                    or (rewrite_mode in ("early", "first") and empty_attempt == 1)
                    or (rewrite_mode in ("late", "fallback", "auto") and empty_attempt >= 4)
                ):
                    from tools.prompts import rewrite_history_system_for_retry
                    current_history = rewrite_history_system_for_retry(history_messages, protocol)
                    if current_history != history_messages and (empty_attempt == 1 or empty_attempt == 4):
                        logger.info(
                            "model=%s retry %d: rewrote system prompt to minimal protocol prompt (mode=%s)",
                            model, empty_attempt, rewrite_mode,
                        )
            genai_data = {
                "chatInfo": current_chat_info,
                "messages": current_history,
                "type": "3",
                "stream": True,
                "aiType": model,
                "aiSecType": "1",
                "promptTokens": 0,
                "rootAiType": root_ai_type,
                "maxToken": max_tokens or 30000,
                **current_upstream_options,
            }

            logger.debug("=== GenAI Request ===")
            logger.debug("Model: %s, rootAiType: %s", model, root_ai_type)
            logger.debug("Messages count: %d", len(current_history))

            sim_cache_enabled = is_simulated_cache_enabled()
            prefix_fp = None
            prefix_match = None
            prompt_image_count = 0
            if sim_cache_enabled:
                img_urls = current_upstream_options.get("imageUrls")
                prefix_fp = build_prompt_fingerprint(
                    current_history,
                    current_chat_info,
                    model,
                    image_urls=img_urls if isinstance(img_urls, list) else None,
                )
                prefix_match = lookup_prefix_match(model, prefix_fp)
                prompt_image_count = count_prompt_images(current_history, current_upstream_options)

            retry_empty = False
            for attempt in range(max_retries + 1):
                if total_request_limit is not None and total_requests >= total_request_limit:
                    release_sem()
                    yield _make_error_event(
                        f"PAID model request budget exhausted ({total_request_limit} attempts)",
                        status_code=429,
                        error_type="rate_limit_error",
                        code="paid_budget_exhausted",
                    )
                    return
                total_requests += 1
                response = None
                yielded_any = False
                yielded_content = False
                retry_reason = None
                attempt_post_started_at = time.monotonic()
                attempt_first_upstream_token_at = None
                try:
                    response = requests.post(
                        GENAI_URL,
                        headers=headers,
                        json=genai_data,
                        stream=True,
                        timeout=UPSTREAM_TIMEOUT,
                    )

                    if response.status_code == 401:
                        new_token = config.token_manager.force_refresh()
                        if new_token:
                            logger.info("Token refreshed after 401, retrying request")
                            headers = build_genai_headers(new_token)
                            token = new_token
                            _close_response(response)
                            response = None
                            attempt_post_started_at = time.monotonic()
                            response = requests.post(
                                GENAI_URL, headers=headers, json=genai_data, stream=True,
                                timeout=UPSTREAM_TIMEOUT,
                            )

                    if response.status_code != 200:
                        upstream_status_code = response.status_code
                        try:
                            raw_body = response.text
                        except Exception:
                            raw_body = ""
                        resp_headers = getattr(response, "headers", None)
                        info = extract_upstream_error_detail(response.status_code, raw_body, resp_headers)
                        http_status, err_type, err_code = classify_upstream_error(
                            status_code=response.status_code,
                            detail=info["detail"],
                            raw_body=info["upstream_body"],
                            default_code=info["upstream_code"],
                        )
                        logger.warning(
                            "GenAI API error model=%s upstream_status=%d mapped_status=%d error_type=%s "
                            "request_id=%s retry_after=%s detail=%s",
                            model,
                            response.status_code,
                            http_status,
                            err_type,
                            info["upstream_request_id"] or "-",
                            info["retry_after"] or "-",
                            info["detail"][:300] if info["detail"] else "(empty)",
                        )
                        if (
                            response.status_code == 429
                            and err_type != "insufficient_quota"
                            and attempt < max_retries
                        ):
                            retry_reason = "HTTP 429"
                        else:
                            req_suffix = (
                                f" [request_id={info['upstream_request_id']}]"
                                if info["upstream_request_id"]
                                else ""
                            )
                            if response.status_code == 401:
                                msg = (
                                    f"Upstream authentication failed (401): {info['detail']}{req_suffix}"
                                    if info["detail"]
                                    else f"Upstream authentication failed (401){req_suffix}"
                                )
                            elif err_type == "insufficient_quota":
                                msg = (
                                    f"Upstream quota exceeded ({response.status_code}): {info['detail']}{req_suffix}"
                                    if info["detail"]
                                    else f"Upstream quota exceeded ({response.status_code}){req_suffix}"
                                )
                            elif response.status_code == 429:
                                msg = (
                                    f"Upstream rate limit exceeded (429): {info['detail']}{req_suffix}"
                                    if info["detail"]
                                    else f"Upstream rate limit exceeded (429){req_suffix}"
                                )
                            else:
                                msg = info["message"]
                            _close_response(response)
                            response = None
                            release_sem()
                            yield _make_error_event(
                                msg,
                                status_code=http_status,
                                error_type=err_type,
                                code=err_code,
                                upstream_status=upstream_status_code,
                                upstream_body=info["upstream_body"],
                                upstream_request_id=info["upstream_request_id"],
                                retry_after=info["retry_after"],
                            )
                            return

                    if retry_reason is None:
                        resp_headers = getattr(response, "headers", None)
                        finish_reason = None
                        emitted_tokens = 0
                        truncated = False
                        degenerated_loop = None
                        fake_system_reminder = False
                        stream_content_tail = ""
                        pending_content = ""
                        pending_reasoning = ""
                        content_streamed = False
                        reasoning_streamed = False
                        received_content = False
                        received_reasoning = False
                        upstream_usage = None
                        think_splitter = ThinkStreamSplitter()
                        for line in response.iter_lines():
                            if not line:
                                continue

                            line_str = line.decode("utf-8") if isinstance(line, bytes) else line
                            line_str = line_str.strip()
                            if not line_str:
                                continue

                            # SSE 结束标记，正常收尾；其后的用量信息不再需要。
                            if line_str in ("[DONE]", "data:[DONE]", "data: [DONE]"):
                                break

                            # SSE 注释行（": keep-alive"）与其它字段行不是数据，跳过。
                            if line_str.startswith(":") or line_str.split(":", 1)[0] in ("event", "id", "retry"):
                                continue

                            if line_str.startswith("data:"):
                                line_str = line_str[5:].strip()
                                if not line_str:
                                    continue

                            try:
                                genai_json = json.loads(line_str)
                            except json.JSONDecodeError:
                                # 上游有时直接在 SSE 通道里写纯文本错误（worker 不可用时就是一行
                                # "No available workers (all circuits open or unhealthy)"）。
                                # 不再静默跳过，也不对非限流 5xx/worker 故障做静默重试，直接透传给下游代理。
                                info = extract_upstream_error_detail(None, line_str, resp_headers)
                                http_status, err_type, err_code = classify_upstream_error(
                                    status_code=None,
                                    detail=info["detail"],
                                    raw_body=info["upstream_body"],
                                    default_code=info["upstream_code"],
                                )
                                logger.warning(
                                    "GenAI 上游返回非 JSON 文本 model=%s mapped_status=%d error_type=%s request_id=%s detail=%s",
                                    model,
                                    http_status,
                                    err_type,
                                    info["upstream_request_id"] or "-",
                                    info["detail"][:300],
                                )
                                if (
                                    not yielded_any
                                    and attempt < max_retries
                                    and err_type == "rate_limit_error"
                                ):
                                    retry_reason = info["detail"][:120]
                                    break
                                req_suffix = (
                                    f" [request_id={info['upstream_request_id']}]"
                                    if info["upstream_request_id"]
                                    else ""
                                )
                                msg = (
                                    f"Upstream quota exceeded: {info['detail']}{req_suffix}"
                                    if err_type == "insufficient_quota"
                                    else info["message"]
                                )
                                _close_response(response)
                                response = None
                                release_sem()
                                yield _make_error_event(
                                    msg,
                                    status_code=http_status,
                                    error_type=err_type,
                                    code=err_code,
                                    upstream_status=200,
                                    upstream_body=info["upstream_body"],
                                    upstream_request_id=info["upstream_request_id"],
                                    retry_after=info["retry_after"],
                                )
                                return

                            if isinstance(genai_json, dict) and genai_json.get("success") is False:
                                info = extract_upstream_error_detail(None, line_str, resp_headers)
                                err_detail = info["detail"] or "Unknown upstream error"
                                http_status, err_type, err_code = classify_upstream_error(
                                    status_code=None,
                                    detail=err_detail,
                                    raw_body=info["upstream_body"],
                                    default_code=info["upstream_code"],
                                )
                                logger.warning(
                                    "GenAI business error model=%s mapped_status=%d error_type=%s request_id=%s detail=%s",
                                    model,
                                    http_status,
                                    err_type,
                                    info["upstream_request_id"] or "-",
                                    err_detail[:300],
                                )
                                if (
                                    not yielded_any
                                    and attempt < max_retries
                                    and err_type == "rate_limit_error"
                                ):
                                    retry_reason = err_detail[:120]
                                    break
                                req_suffix = (
                                    f" [request_id={info['upstream_request_id']}]"
                                    if info["upstream_request_id"]
                                    else ""
                                )
                                msg = (
                                    f"Upstream quota exceeded: {err_detail}{req_suffix}"
                                    if err_type == "insufficient_quota"
                                    else f"Upstream error: {err_detail}{req_suffix}"
                                )
                                _close_response(response)
                                response = None
                                release_sem()
                                yield _make_error_event(
                                    msg,
                                    status_code=http_status,
                                    error_type=err_type,
                                    code=err_code,
                                    upstream_status=200,
                                    upstream_body=info["upstream_body"],
                                    upstream_request_id=info["upstream_request_id"],
                                    retry_after=info["retry_after"],
                                )
                                return

                            if isinstance(genai_json, dict) and isinstance(genai_json.get("usage"), dict):
                                upstream_usage = _merge_usage_payload(upstream_usage, genai_json.get("usage"))
                            other_field = genai_json.get("other") if isinstance(genai_json, dict) else None
                            if other_field:
                                try:
                                    other_data = json.loads(other_field) if isinstance(other_field, str) else other_field
                                    if isinstance(other_data, dict) and other_data.get("totalTokens") is not None:
                                        upstream_usage = _merge_usage_payload(upstream_usage, {
                                            "prompt_tokens": other_data.get("promptTokens"),
                                            "completion_tokens": other_data.get("completionTokens"),
                                            "total_tokens": other_data.get("totalTokens"),
                                        })
                                except (TypeError, ValueError):
                                    pass
                            if isinstance(genai_json, dict) and "choices" not in genai_json:
                                error = genai_json.get("error")
                                err_msg = genai_json.get("errMsg")
                                if isinstance(error, dict):
                                    err_msg = error.get("message") or err_msg
                                elif isinstance(error, str) and error.strip():
                                    err_msg = error.strip()
                                if err_msg:
                                    info = extract_upstream_error_detail(None, line_str, resp_headers)
                                    err_detail = info["detail"] or sanitize_error_text(err_msg)
                                    http_status, err_type, err_code = classify_upstream_error(
                                        status_code=None,
                                        detail=err_detail,
                                        raw_body=info["upstream_body"],
                                        default_code=info["upstream_code"],
                                    )
                                    logger.warning(
                                        "GenAI upstream error model=%s mapped_status=%d error_type=%s request_id=%s detail=%s",
                                        model,
                                        http_status,
                                        err_type,
                                        info["upstream_request_id"] or "-",
                                        err_detail[:300],
                                    )
                                    if (
                                        not yielded_any
                                        and attempt < max_retries
                                        and err_type == "rate_limit_error"
                                    ):
                                        retry_reason = err_detail[:120]
                                        break
                                    req_suffix = (
                                        f" [request_id={info['upstream_request_id']}]"
                                        if info["upstream_request_id"]
                                        else ""
                                    )
                                    msg = (
                                        f"Upstream quota exceeded: {err_detail}{req_suffix}"
                                        if err_type == "insufficient_quota"
                                        else f"Upstream error: {err_detail}{req_suffix}"
                                    )
                                    _close_response(response)
                                    response = None
                                    release_sem()
                                    yield _make_error_event(
                                        msg,
                                        status_code=http_status,
                                        error_type=err_type,
                                        code=err_code,
                                        upstream_status=200,
                                        upstream_body=info["upstream_body"],
                                        upstream_request_id=info["upstream_request_id"],
                                        retry_after=info["retry_after"],
                                    )
                                    return
                                continue
                            choices = genai_json.get("choices") or []
                            if not choices:
                                continue

                            if finish_reason is not None:
                                # Already saw finish_reason; keep draining only for usage/other frames.
                                continue

                            content, reasoning = extract_content_from_genai(genai_json)
                            if (content or reasoning) and attempt_first_upstream_token_at is None:
                                attempt_first_upstream_token_at = time.monotonic()
                            if content:
                                visible_content, inline_reasoning = think_splitter.feed(content)
                                content = visible_content or None
                                if inline_reasoning:
                                    reasoning = (reasoning + inline_reasoning) if reasoning else inline_reasoning
                            if content or reasoning:
                                yielded_any = True
                                emitted_tokens += estimate_text_tokens(content or "") + estimate_text_tokens(reasoning or "")
                                if effective_tool_retries > 0:
                                    if reasoning:
                                        received_reasoning = True
                                        if content_streamed or reasoning_streamed:
                                            yield {"type": "delta", "content": None, "reasoning": reasoning}
                                        else:
                                            pending_reasoning += reasoning
                                            if stream_reasoning_enabled and not _can_still_salvage_reasoning(pending_reasoning):
                                                out_reasoning = (
                                                    "\n\n" + pending_reasoning
                                                    if ever_streamed_reasoning
                                                    else pending_reasoning
                                                )
                                                yield {"type": "delta", "content": None, "reasoning": out_reasoning}
                                                pending_reasoning = ""
                                                reasoning_streamed = True
                                                ever_streamed_reasoning = True
                                    if content:
                                        received_content = True
                                        stream_content_tail = (stream_content_tail + content)[-256:]
                                        if len(stream_content_tail) >= 96 and (len(stream_content_tail) % 32 < len(content) or len(content) >= 32):
                                            loop = _has_repetition_loop(stream_content_tail)
                                            if loop:
                                                degenerated_loop = loop
                                                break
                                        if content_streamed:
                                            yield {"type": "delta", "content": content, "reasoning": None}
                                        else:
                                            pending_content += content
                                            if _looks_like_fake_system_reminder(pending_content):
                                                fake_system_reminder = True
                                                break
                                            if (
                                                len(pending_content) >= TOOL_PREAMBLE_HOLD_CHARS
                                                or find_tool_call_open(pending_content) >= 0
                                            ):
                                                if pending_reasoning:
                                                    out_reasoning = (
                                                        "\n\n" + pending_reasoning
                                                        if ever_streamed_reasoning and not reasoning_streamed
                                                        else pending_reasoning
                                                    )
                                                    yield {"type": "delta", "content": None, "reasoning": out_reasoning}
                                                    pending_reasoning = ""
                                                    reasoning_streamed = True
                                                    ever_streamed_reasoning = True
                                                yield {"type": "delta", "content": pending_content, "reasoning": None}
                                                pending_content = ""
                                                content_streamed = True
                                else:
                                    if content:
                                        yielded_content = True
                                    yield {"type": "delta", "content": content, "reasoning": reasoning}
                                # 上游不执行 maxToken，长度上限只能在本地按估算 token 强制生效。
                                if max_tokens and emitted_tokens >= max_tokens:
                                    truncated = True
                                    break

                            if choices[0].get("finish_reason") is not None and finish_reason is None:
                                finish_reason = choices[0].get("finish_reason")
                                # 不立即 break：部分上游在 finish_reason 之后仍会推送
                                # 带 prompt_tokens_details.cached_tokens 的 usage 汇总帧。
                                continue

                        if retry_reason is None:
                            flush_content, flush_reasoning = think_splitter.flush()
                            if flush_reasoning:
                                received_reasoning = True
                                if effective_tool_retries > 0 and not content_streamed and not reasoning_streamed:
                                    pending_reasoning += flush_reasoning
                                else:
                                    yield {"type": "delta", "content": None, "reasoning": flush_reasoning}
                            if flush_content:
                                if effective_tool_retries > 0:
                                    received_content = True
                                    if content_streamed:
                                        yield {"type": "delta", "content": flush_content, "reasoning": None}
                                    else:
                                        pending_content += flush_content
                                else:
                                    yielded_content = True
                                    yield {"type": "delta", "content": flush_content, "reasoning": None}
                            no_content = (
                                effective_tool_retries > 0
                                and (not received_content or (not content_streamed and not pending_content.strip()))
                            ) or (
                                effective_tool_retries <= 0 and not yielded_content
                            )
                            salvaged_from_reasoning = False
                            if (
                                effective_tool_retries > 0
                                and no_content
                                and pending_reasoning
                                and not reasoning_streamed
                                and not truncated
                                and finish_reason != "length"
                            ):
                                salvaged = _salvage_trapped_action_from_reasoning(pending_reasoning)
                                if salvaged is not None:
                                    kept_reasoning, salvaged_content, salvaged_count = salvaged
                                    logger.warning(
                                        "model=%s salvaged %d trapped tool call(s) from reasoning_content "
                                        "(reasoning_chars=%d salvaged_chars=%d)",
                                        model, salvaged_count, len(pending_reasoning), len(salvaged_content),
                                    )
                                    pending_reasoning = kept_reasoning
                                    pending_content = salvaged_content
                                    received_content = True
                                    no_content = False
                                    salvaged_from_reasoning = True
                            stub_stop = (
                                effective_tool_retries > 0
                                and not content_streamed
                                and bool(pending_content)
                                and not salvaged_from_reasoning
                                and _looks_like_stub_stop(pending_content)
                            )
                            pending_has_tool_call = bool(
                                pending_content
                                and not content_streamed
                                and effective_tool_retries > 0
                                and find_tool_call_open(pending_content) >= 0
                            )
                            preamble_reason = ""
                            suspicious_preamble = False
                            if (
                                effective_tool_retries > 0
                                and not content_streamed
                                and bool(pending_content)
                                and not stub_stop
                                and not pending_has_tool_call
                                and not salvaged_from_reasoning
                            ):
                                suspicious_preamble, preamble_reason = classify_short_stop(pending_content, config=config)
                            if not fake_system_reminder and effective_tool_retries > 0 and not content_streamed and pending_content:
                                fake_system_reminder = _looks_like_fake_system_reminder(pending_content)
                            can_retry_more = empty_attempt < effective_tool_retries
                            # 模型编造假 <system-reminder> 后台任务完成通知：立刻中止并重试，防止冒充系统输出早停。
                            if fake_system_reminder and can_retry_more:
                                logger.warning(
                                    "model=%s hallucinated fake background task notification; aborting and retrying (%d/%d): %r",
                                    model, empty_attempt + 1, effective_tool_retries, pending_content[:120],
                                )
                                retry_empty = True
                                break
                            # 退化死循环熔断：立刻中止当前上游流并重试，避免挂满 200–300s 吐出 20KB 重复垃圾。
                            if degenerated_loop is not None and can_retry_more:
                                unit, reps = degenerated_loop
                                logger.warning(
                                    "model=%s entered repetition loop (%r x %d); aborting and retrying (%d/%d)",
                                    model, unit, reps, empty_attempt + 1, effective_tool_retries,
                                )
                                retry_empty = True
                                break
                            if degenerated_loop is not None and not can_retry_more:
                                unit, reps = degenerated_loop
                                logger.warning(
                                    "model=%s still entered repetition loop (%r x %d) after %d retries",
                                    model, unit, reps, effective_tool_retries,
                                )
                                release_sem()
                                yield _make_error_event(
                                    f"Upstream model entered repetition loop ({unit!r} repeated)",
                                    status_code=502,
                                    error_type="upstream_error",
                                    code="repetition_loop",
                                )
                                return
                            # 最后一次尝试仍无内容/退化占位/仅前言：不再静默丢弃，直接进入输出阶段，
                            # 并把缓冲区内容（即使为空）交给上层，让调用方能看到失败原因。
                            if (no_content or stub_stop or suspicious_preamble) and not truncated and finish_reason != "length" and can_retry_more:
                                if no_content:
                                    if received_reasoning:
                                        saw_thinking_empty = True
                                    logger.warning(
                                        "model=%s produced no content with tools enabled; retrying (%d/%d)",
                                        model, empty_attempt + 1, effective_tool_retries,
                                    )
                                elif stub_stop:
                                    logger.warning(
                                        "model=%s produced stub punctuation stop %r with tools enabled; retrying (%d/%d)",
                                        model, pending_content[:32], empty_attempt + 1, effective_tool_retries,
                                    )
                                else:
                                    logger.warning(
                                        "model=%s produced only a short preamble with tools enabled (%s); "
                                        "retrying (%d/%d): %r",
                                        model, preamble_reason or "preamble", empty_attempt + 1, effective_tool_retries, pending_content[:80],
                                    )
                                retry_empty = True
                                break
                            if (no_content or stub_stop or suspicious_preamble) and not can_retry_more:
                                reason = "no content" if no_content else ("a stub stop" if stub_stop else "only a preamble")
                                logger.warning(
                                    "model=%s still produced %s after %d retries; emitting buffered response",
                                    model, reason, effective_tool_retries,
                                )
                            if pending_reasoning:
                                out_reasoning = (
                                    "\n\n" + pending_reasoning
                                    if ever_streamed_reasoning and not reasoning_streamed
                                    else pending_reasoning
                                )
                                yield {"type": "delta", "content": None, "reasoning": out_reasoning}
                                pending_reasoning = ""
                                reasoning_streamed = True
                                ever_streamed_reasoning = True
                            if pending_content:
                                yield {"type": "delta", "content": pending_content, "reasoning": None}
                                pending_content = ""
                                content_streamed = True
                            if genai_data.get("netGo") and not truncated:
                                try:
                                    sources = search_sources(genai_data, token)
                                    # 附加来源也受本地输出预算约束，只保留完整的链接行。
                                    if max_tokens and sources:
                                        kept = []
                                        for source_line in sources.splitlines(keepends=True):
                                            count = estimate_text_tokens(source_line)
                                            if emitted_tokens + count > max_tokens:
                                                truncated = True
                                                break
                                            emitted_tokens += count
                                            kept.append(source_line)
                                        sources = "".join(kept)
                                    if sources:
                                        yield {"type": "delta", "content": sources, "reasoning": None}
                                except (requests.RequestException, UpstreamError, ValueError):
                                    logger.warning("补充检索列表获取失败；保留已返回的正文引用", exc_info=True)
                            upstream_has_cached = (
                                isinstance(upstream_usage, dict)
                                and isinstance(upstream_usage.get("prompt_tokens_details"), dict)
                                and upstream_usage["prompt_tokens_details"].get("cached_tokens") is not None
                            )
                            upstream_ttft_s = (
                                max(0.0, attempt_first_upstream_token_at - attempt_post_started_at)
                                if attempt_first_upstream_token_at is not None
                                else None
                            )
                            simulated_cache_est = None
                            if sim_cache_enabled and prefix_fp is not None:
                                if not upstream_has_cached and prefix_match is not None:
                                    simulated_cache_est = estimate_cached_tokens(
                                        model,
                                        prefix_fp.total_tokens,
                                        prefix_match,
                                        upstream_ttft_s,
                                        image_count=prompt_image_count,
                                    )
                                    upstream_usage = _merge_usage_payload(
                                        upstream_usage,
                                        {"prompt_tokens_details": {"cached_tokens": simulated_cache_est.cached_tokens}},
                                    )
                                    logger.info(
                                        "simulated prefix cache model=%s prompt_tokens=%d candidate=%d "
                                        "cached_tokens=%d ratio=%.1f%% status=%s upstream_ttft_ms=%s "
                                        "expected_hit_ms=%s expected_miss_ms=%s",
                                        model,
                                        simulated_cache_est.prompt_tokens,
                                        simulated_cache_est.candidate_tokens,
                                        simulated_cache_est.cached_tokens,
                                        simulated_cache_est.hit_ratio * 100.0,
                                        simulated_cache_est.status,
                                        f"{simulated_cache_est.upstream_ttft_ms:.0f}" if simulated_cache_est.upstream_ttft_ms is not None else "-",
                                        f"{simulated_cache_est.expected_hit_ms:.0f}" if simulated_cache_est.expected_hit_ms is not None else "-",
                                        f"{simulated_cache_est.expected_miss_ms:.0f}" if simulated_cache_est.expected_miss_ms is not None else "-",
                                    )
                                record_prompt_fingerprint(model, prefix_fp)
                            if upstream_usage and (
                                upstream_has_cached
                                or upstream_usage.get("prompt_tokens") is not None
                                or upstream_usage.get("total_tokens") is not None
                            ):
                                details = upstream_usage.get("completion_tokens_details") or {}
                                prompt_details = upstream_usage.get("prompt_tokens_details") or {}
                                logger.info(
                                    "upstream usage model=%s prompt_tokens=%s completion_tokens=%s "
                                    "total_tokens=%s reasoning_tokens=%s cached_tokens=%s paid=%s",
                                    model,
                                    upstream_usage.get("prompt_tokens"),
                                    upstream_usage.get("completion_tokens"),
                                    upstream_usage.get("total_tokens"),
                                    details.get("reasoning_tokens", 0) if isinstance(details, dict) else 0,
                                    prompt_details.get("cached_tokens", 0) if isinstance(prompt_details, dict) else 0,
                                    paid_model,
                                )
                            release_sem()
                            done_event = {"type": "done", "finish_reason": "length" if truncated else finish_reason}
                            if upstream_usage:
                                done_event["upstream_usage"] = upstream_usage
                            if upstream_ttft_s is not None:
                                done_event["upstream_ttft_ms"] = upstream_ttft_s * 1000.0
                            if simulated_cache_est is not None:
                                done_event["simulated_cache"] = simulated_cache_est.to_dict()
                            yield done_event
                            return
                except requests.exceptions.RequestException as exc:
                    exc_name = type(exc).__name__
                    sanitized = sanitize_error_text(str(exc))[:500].strip()
                    is_timeout = isinstance(exc, requests.exceptions.Timeout)
                    http_status = 504 if is_timeout else 502
                    err_code = "upstream_timeout" if is_timeout else "upstream_connection_error"
                    logger.warning(
                        "GenAI request exception model=%s exc=%s mapped_status=%d detail=%s",
                        model,
                        exc_name,
                        http_status,
                        sanitized[:300] or exc_name,
                    )
                    _close_response(response)
                    response = None
                    release_sem()
                    yield _make_error_event(
                        f"Upstream {exc_name}: {sanitized}" if sanitized else f"Upstream {exc_name}",
                        status_code=http_status,
                        error_type="upstream_error",
                        code=err_code,
                        upstream_status=None,
                        upstream_body=sanitized or None,
                    )
                    return
                finally:
                    _close_response(response)

                delay = 1.5 * (attempt + 1)
                logger.warning(
                    "Rate limited on model=%s (%s); retrying in %.1fs (%d/%d)",
                    model, retry_reason, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)

            if retry_empty:
                if sim_cache_enabled and prefix_fp is not None and yielded_any:
                    record_prompt_fingerprint(model, prefix_fp)
                continue
            # 理论上不会到达；保守退出避免死循环。
            release_sem()
            return
    except Exception as e:
        logger.exception("Error in iter_genai_stream")
        release_sem()
        sanitized = sanitize_error_text(str(e))[:500].strip()
        yield _make_error_event(
            sanitized or type(e).__name__,
            status_code=502,
            error_type="upstream_error",
            code="upstream_error",
        )
    finally:
        release_sem()


def _build_chat_usage_payload(prompt_tokens, output_tokens, ev_usage=None):
    """构造 OpenAI Chat Completions usage 对象，优先采用上游真值并附带缓存明细。"""
    usage_payload = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
    }
    if isinstance(ev_usage, dict):
        if ev_usage.get("prompt_tokens") is not None:
            usage_payload["prompt_tokens"] = ev_usage["prompt_tokens"]
            usage_payload["total_tokens"] = usage_payload["prompt_tokens"] + output_tokens
        pd = ev_usage.get("prompt_tokens_details")
        if isinstance(pd, dict):
            pd_copy = dict(pd)
            if isinstance(pd_copy.get("cached_tokens"), (int, float)):
                pd_copy["cached_tokens"] = max(
                    0, min(int(pd_copy["cached_tokens"]), usage_payload["prompt_tokens"])
                )
            usage_payload["prompt_tokens_details"] = pd_copy
    return usage_payload


def collect_genai_response_with_usage(
    chat_info, messages, model, max_tokens, config, upstream_options=None,
    tool_retries=0, tool_retry_reminder=None, protocol=None,
):
    """非流式收集上游输出，返回 (content, reasoning, finish_reason, upstream_usage)。

    上游错误直接抛 UpstreamError，不能像以前那样解析 SSE 失败就丢掉。
    """
    content_parts = []
    reasoning_parts = []
    finish_reason = None
    upstream_usage = None
    history = split_history_messages(messages)
    for event in iter_genai_stream(
        chat_info, history, model, max_tokens, config, upstream_options=upstream_options,
        tool_retries=tool_retries, tool_retry_reminder=tool_retry_reminder, protocol=protocol,
        stream_reasoning=False,
    ):
        if event["type"] == "error":
            raise upstream_error_from_event(event)
        if event["type"] == "delta":
            if event.get("content"):
                content_parts.append(event["content"])
            if event.get("reasoning"):
                reasoning_parts.append(event["reasoning"])
        elif event["type"] == "done":
            finish_reason = event.get("finish_reason")
            upstream_usage = event.get("upstream_usage")
    return "".join(content_parts), "".join(reasoning_parts), finish_reason, upstream_usage


def collect_genai_response(
    chat_info, messages, model, max_tokens, config, upstream_options=None,
    tool_retries=0, tool_retry_reminder=None, protocol=None,
):
    """非流式收集上游输出，返回 (content, reasoning, finish_reason)。"""
    content, reasoning, finish_reason, _usage = collect_genai_response_with_usage(
        chat_info, messages, model, max_tokens, config, upstream_options=upstream_options,
        tool_retries=tool_retries, tool_retry_reminder=tool_retry_reminder, protocol=protocol,
    )
    return content, reasoning, finish_reason


def _chat_finish_reason(upstream_reason):
    """把上游 finish_reason 映射成 OpenAI Chat 的取值。"""
    return "length" if upstream_reason == "length" else "stop"


def stream_genai_response(chat_info, messages, model, max_tokens, config, upstream_options=None, count_messages=None):
    """OpenAI Chat Completions 兼容的流式响应。"""
    started_at = time.monotonic()
    first_token_at = None
    content_parts = []
    reasoning_parts = []
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(datetime.now().timestamp())
    sent_role = False
    prompt_tokens = count_messages_tokens(count_messages if count_messages is not None else messages, model)

    def make_chunk(delta, finish_reason=None, usage=None):
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    def emit(delta):
        nonlocal sent_role
        if not sent_role:
            delta = {"role": "assistant", **delta}
            sent_role = True
        return make_chunk(delta)

    history = split_history_messages(messages)

    for event in iter_genai_stream(chat_info, history, model, max_tokens, config, upstream_options=upstream_options):
        if event["type"] == "error":
            yield make_error_chunk(
                event["message"],
                error_type=event.get("error_type") or "upstream_error",
                code=event.get("code"),
                status_code=event.get("status_code"),
                upstream_status=event.get("upstream_status"),
                upstream_body=event.get("upstream_body"),
                upstream_request_id=event.get("upstream_request_id"),
                retry_after=event.get("retry_after"),
            )
            return

        if event["type"] == "delta":
            if first_token_at is None:
                first_token_at = time.monotonic()
            delta = {}
            if event.get("reasoning"):
                reasoning_parts.append(event["reasoning"])
                delta["reasoning_content"] = event["reasoning"]
            if event.get("content"):
                content_parts.append(event["content"])
                delta["content"] = event["content"]
            if delta:
                yield emit(delta)
            continue

        # done
        log_stream_metrics(
            model, started_at, first_token_at, "".join(content_parts), "".join(reasoning_parts)
        )
        output_tokens = count_text_tokens("".join(content_parts) + "".join(reasoning_parts), model)
        usage_payload = _build_chat_usage_payload(prompt_tokens, output_tokens, event.get("upstream_usage"))
        yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")), usage=usage_payload)
        yield "data: [DONE]\n\n"
        return


def stream_genai_response_with_tools(
    chat_info, messages, model, max_tokens, config, allowed_tool_names=None, upstream_options=None,
    protocol="xml", tool_schemas=None, count_messages=None,
):
    """带工具调用的 Chat Completions 流式响应。

    上游模型不支持原生 function calling，因此从正文里解析自定义 JSON / <fn_call>
    标记，再转成 OpenAI 的 tool_calls 增量。
    """
    started_at = time.monotonic()
    first_token_at = None
    content_parts = []
    reasoning_parts = []
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(datetime.now().timestamp())

    buffer = ""
    tool_buffer = ""
    sent_role = False
    tool_detected = False
    prompt_tokens = count_messages_tokens(count_messages if count_messages is not None else messages, model)

    def make_chunk(delta, finish_reason=None, usage=None):
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    def emit(delta):
        nonlocal sent_role
        if not sent_role:
            delta = {"role": "assistant", **delta}
            sent_role = True
        return make_chunk(delta)

    history = split_history_messages(messages)
    model_info = model_registry.get_model_info(model)
    paid_model = _model_is_paid(model, model_info)
    max_empty_retries = _get_paid_empty_tool_retries() if paid_model else _get_empty_tool_retries()

    use_heredoc = protocol == "action" and model_uses_action_heredoc(model)
    use_landing_pad = protocol == "action" and model_uses_action_landing_pad(model)
    for event in iter_genai_stream(
        chat_info, history, model, max_tokens, config, upstream_options=upstream_options,
        tool_retries=max_empty_retries,
        tool_retry_reminder=lambda attempt, after_reasoning_empty=False: build_tool_retry_reminder(
            protocol,
            attempt=attempt,
            after_reasoning_empty=after_reasoning_empty,
            use_heredoc=use_heredoc,
            use_landing_pad=use_landing_pad,
        ),
        protocol=protocol,
    ):
        if event["type"] == "error":
            yield make_error_chunk(
                event["message"],
                error_type=event.get("error_type") or "upstream_error",
                code=event.get("code"),
                status_code=event.get("status_code"),
                upstream_status=event.get("upstream_status"),
                upstream_body=event.get("upstream_body"),
                upstream_request_id=event.get("upstream_request_id"),
                retry_after=event.get("retry_after"),
            )
            return

        if event["type"] == "delta":
            if first_token_at is None:
                first_token_at = time.monotonic()

            # 思维链单独成增量，不参与工具标记检测
            if event.get("reasoning"):
                reasoning_parts.append(event["reasoning"])
                yield emit({"reasoning_content": event["reasoning"]})

            content = event.get("content")
            if not content:
                continue
            content_parts.append(content)

            if tool_detected:
                tool_buffer += content
                continue

            buffer += content

            tag_pos = find_tool_call_open(buffer, allowed_tool_names=allowed_tool_names)
            if tag_pos >= 0:
                pre = buffer[:tag_pos]
                if pre.strip():
                    yield emit({"content": pre})
                tool_detected = True
                tool_buffer = buffer[tag_pos:]
                buffer = ""
                continue

            plen = tool_call_prefix_len(buffer)
            if plen > 0:
                safe = buffer[:-plen]
                if safe:
                    yield emit({"content": safe})
                buffer = buffer[-plen:]
            else:
                if buffer:
                    yield emit({"content": buffer})
                buffer = ""
            continue

        # done：先冲刷残留文本，再输出工具调用
        if tool_detected:
            tool_buffer += buffer
            buffer = ""
            tool_calls, remaining = extract_tool_calls(
                tool_buffer, allowed_tool_names=allowed_tool_names, tool_schemas=tool_schemas
            )
            if not tool_calls and allowed_tool_names:
                rescued = rescue_malformed_tool_calls(
                    tool_buffer,
                    allowed_tool_names,
                    tool_schemas=tool_schemas,
                    config=config,
                )
                if rescued:
                    tool_calls = rescued
                    remaining = None

            if tool_calls:
                logger.debug("Streaming tool calling: detected %d tool_call(s)", len(tool_calls))
                if remaining and remaining.strip():
                    yield emit({"content": remaining.strip()})

                for index, tool_call in enumerate(tool_calls):
                    function = tool_call.get("function", {})
                    # 先发名称与 id，再发参数，贴近原生增量顺序
                    yield make_chunk({
                        "tool_calls": [{
                            "index": index,
                            "id": tool_call.get("id"),
                            "type": "function",
                            "function": {"name": function.get("name"), "arguments": ""},
                        }]
                    })
                    yield make_chunk({
                        "tool_calls": [{
                            "index": index,
                            "function": {"arguments": function.get("arguments", "{}")},
                        }]
                    })

                log_stream_metrics(
                    model, started_at, first_token_at,
                    "".join(content_parts), "".join(reasoning_parts),
                )
                output_tokens = count_text_tokens(
                    "".join(content_parts) + "".join(reasoning_parts), model
                )
                usage_payload = _build_chat_usage_payload(prompt_tokens, output_tokens, event.get("upstream_usage"))
                yield make_chunk({}, finish_reason="tool_calls", usage=usage_payload)
                yield "data: [DONE]\n\n"
                return

            logger.warning(
                "Tool tag detected but parsing failed — emitting as text (len=%d head=%r tail=%r)",
                len(tool_buffer), tool_buffer[:200], tool_buffer[-120:],
            )
            fallback_text = remaining if remaining is not None else tool_buffer
            cleaned_fallback = strip_unparsed_action_fence(fallback_text)
            yield emit({"content": cleaned_fallback if cleaned_fallback is not None else fallback_text})
            output_tokens = count_text_tokens(
                "".join(content_parts) + "".join(reasoning_parts), model
            )
            usage_payload = _build_chat_usage_payload(prompt_tokens, output_tokens, event.get("upstream_usage"))
            yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")), usage=usage_payload)
            yield "data: [DONE]\n\n"
            return

        if buffer:
            yield emit({"content": buffer})
        if not sent_role:
            yield emit({"content": ""})
        if not "".join(content_parts).strip():
            logger.warning(
                "model=%s returned empty content with tools enabled (reasoning_chars=%d); "
                "upstream may have intercepted native tool tokens",
                model, len("".join(reasoning_parts)),
            )

        log_stream_metrics(
            model, started_at, first_token_at,
            "".join(content_parts), "".join(reasoning_parts),
        )
        output_tokens = count_text_tokens("".join(content_parts) + "".join(reasoning_parts), model)
        usage_payload = _build_chat_usage_payload(prompt_tokens, output_tokens, event.get("upstream_usage"))
        yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")), usage=usage_payload)
        yield "data: [DONE]\n\n"
        return
