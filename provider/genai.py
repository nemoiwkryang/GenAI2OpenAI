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
from errors import UpstreamError, make_error_chunk
from provider.features import search_sources
from tools.parsing import extract_tool_calls, find_tool_call_open, tool_call_prefix_len
from tools.prompts import (
    build_tool_retry_reminder,
    flatten_message_content,
    normalize_message_content,
)

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")

# 上游几十万 token 的大 prompt 首 token 可能远超 60s，用长超时避免被误判为失败。
UPSTREAM_TIMEOUT = 300

_SEMAPHORE_LOCK = threading.Lock()
_MODEL_SEMAPHORES: dict[tuple[str, int], threading.Semaphore] = {}


def _get_model_concurrency() -> int:
    raw = os.environ.get("GENAI_MODEL_CONCURRENCY", "1")
    try:
        return int(raw)
    except ValueError:
        return 1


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


def _model_is_paid(model: str, model_info=None) -> bool:
    if model_info is not None:
        return bool(getattr(model_info, "is_paid", False)) or bool(getattr(model_info, "is_azure", False))
    key = str(model or "").strip().lower()
    return key.startswith("gpt-6") or key.startswith("gpt6")


def _looks_like_quota_message(message: str) -> bool:
    lowered = str(message or "").lower()
    return "额度" in lowered and ("上限" in lowered or "不足" in lowered) or "quota" in lowered or "insufficient_quota" in lowered


def _get_model_semaphore(model: str) -> threading.Semaphore | None:
    limit = _get_model_concurrency()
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
    lowered = message.lower()
    return "限流" in message or "rate limit" in lowered or "too many requests" in lowered


def _close_response(resp) -> None:
    if resp is not None and hasattr(resp, "close"):
        try:
            resp.close()
        except Exception:
            pass


def convert_messages_to_genai_format(messages):
    """取最后一条 user 消息的文本作为当前提问（chatInfo）。"""
    chat_info = ""
    for msg in reversed(messages):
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


TOOL_PREAMBLE_HOLD_CHARS = 160
TOOL_PREAMBLE_PHRASE_RE = re.compile(
    r"(?i)(let me|i\'ll|i will|first,? i|i am going to|i\'m going to|"
    r"checking|looking at|exploring|inspecting|"
    r"我先|我来|让我|我将|首先|先查看|先看|先检查|查看一下|检查一下|接下来我)"
)


def _looks_like_tool_preamble(text):
    """判断短正文是否很像“准备调用工具”的前言（随后原生调用被上游吞掉）。"""
    if not text:
        return False
    stripped = text.strip()
    if not stripped or len(stripped) > TOOL_PREAMBLE_HOLD_CHARS:
        return False
    if any(marker in text for marker in ('{"call"', "<fn_call", "<tool_call", "<invoke", "DSML", "<|open|>")):
        return False
    if re.search(r"[：:\n]\s*$", text):
        return True
    return bool(TOOL_PREAMBLE_PHRASE_RE.search(stripped))


def split_history_messages(messages):
    """规范化历史消息，并移除最后一条 user（它已经作为 chatInfo 传入）。"""
    normalized = [normalize_message_content(msg) for msg in messages]
    for index in range(len(normalized) - 1, -1, -1):
        if normalized[index].get("role") == "user":
            del normalized[index]
            break
    return normalized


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
            if empty_attempt > 0:
                reminder = None
                if callable(tool_retry_reminder):
                    try:
                        reminder = tool_retry_reminder(empty_attempt)
                    except TypeError:
                        reminder = tool_retry_reminder()
                elif protocol:
                    from tools.prompts import build_tool_retry_reminder
                    reminder = build_tool_retry_reminder(protocol, attempt=empty_attempt)
                else:
                    reminder = tool_retry_reminder
                if reminder:
                    current_chat_info = (
                        f"{chat_info}\n\n{reminder} "
                        f"[retry {empty_attempt}/{effective_tool_retries}]"
                    )
                # 第 1 次重试起把 system 收敛为「中性引导 + 协议块」：
                # 实测 deepseek-pro 在长 OpenCode system 下会回退原生工具调用被上游吞掉，
                # 仅改 chatInfo 无效，必须同时弱化 system 才能恢复正文输出。
                if protocol in ("action", "json", "invoke"):
                    from tools.prompts import rewrite_history_system_for_retry
                    current_history = rewrite_history_system_for_retry(history_messages, protocol)
                    if empty_attempt == 1 and current_history != history_messages:
                        logger.info(
                            "model=%s retry %d: rewrote system prompt to minimal protocol prompt",
                            model, empty_attempt,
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
                **(upstream_options or {}),
            }

            logger.debug("=== GenAI Request ===")
            logger.debug("Model: %s, rootAiType: %s", model, root_ai_type)
            logger.debug("Messages count: %d", len(current_history))

            retry_empty = False
            for attempt in range(max_retries + 1):
                if total_request_limit is not None and total_requests >= total_request_limit:
                    release_sem()
                    yield {
                        "type": "error",
                        "message": f"PAID model request budget exhausted ({total_request_limit} attempts)",
                    }
                    return
                total_requests += 1
                response = None
                yielded_any = False
                yielded_content = False
                retry_reason = None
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
                            response = requests.post(
                                GENAI_URL, headers=headers, json=genai_data, stream=True,
                                timeout=UPSTREAM_TIMEOUT,
                            )

                    if response.status_code != 200:
                        logger.warning("GenAI API error %d: %s", response.status_code, response.text[:500])
                        if response.status_code == 429 and attempt < max_retries:
                            retry_reason = "HTTP 429"
                        elif response.status_code == 401:
                            release_sem()
                            yield {"type": "error", "message": "Upstream authentication failed"}
                            return
                        elif response.status_code == 429:
                            release_sem()
                            yield {"type": "error", "message": "Upstream rate limit exceeded"}
                            return
                        elif _looks_like_quota_message(response.text):
                            release_sem()
                            yield {"type": "error", "message": f"Upstream quota exceeded: {response.text[:200]}"}
                            return
                        else:
                            release_sem()
                            yield {"type": "error", "message": f"Upstream API error: {response.status_code}"}
                            return

                    if retry_reason is None:
                        finish_reason = None
                        emitted_tokens = 0
                        truncated = False
                        pending_content = ""
                        content_streamed = False
                        received_content = False
                        received_reasoning = False
                        upstream_usage = None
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
                                # "No available workers (all circuits open or unhealthy)"）。以前这里
                                # 只记 debug 日志然后跳过，结果把“上游不可用”伪装成 HTTP 200 空回复。
                                logger.warning("GenAI 上游返回非 JSON 文本: %s", line_str[:200])
                                if _looks_like_quota_message(line_str):
                                    release_sem()
                                    yield {"type": "error", "message": f"Upstream quota exceeded: {line_str[:200]}"}
                                    return
                                if not yielded_any and attempt < max_retries and _is_rate_limit_message(line_str):
                                    retry_reason = line_str[:120]
                                    break
                                release_sem()
                                yield {"type": "error", "message": f"Upstream error: {line_str[:200]}"}
                                return

                            if isinstance(genai_json, dict) and genai_json.get("success") is False:
                                err_msg = genai_json.get("message", "Unknown upstream error")
                                logger.warning("GenAI business error: %s", err_msg)
                                if _looks_like_quota_message(err_msg):
                                    release_sem()
                                    yield {"type": "error", "message": f"Upstream quota exceeded: {err_msg}"}
                                    return
                                if not yielded_any and attempt < max_retries and _is_rate_limit_message(str(err_msg)):
                                    retry_reason = str(err_msg)[:120]
                                    break
                                release_sem()
                                yield {"type": "error", "message": f"Upstream error: {err_msg}"}
                                return

                            if isinstance(genai_json, dict) and "choices" not in genai_json:
                                error = genai_json.get("error")
                                err_msg = genai_json.get("errMsg")
                                if isinstance(error, dict):
                                    err_msg = error.get("message") or err_msg
                                elif isinstance(error, str) and error.strip():
                                    err_msg = error.strip()
                                if err_msg:
                                    logger.warning("GenAI upstream error: %s", err_msg)
                                    if _looks_like_quota_message(err_msg):
                                        release_sem()
                                        yield {"type": "error", "message": f"Upstream quota exceeded: {err_msg}"}
                                        return
                                    if not yielded_any and attempt < max_retries and _is_rate_limit_message(str(err_msg)):
                                        retry_reason = str(err_msg)[:120]
                                        break
                                    release_sem()
                                    yield {"type": "error", "message": f"Upstream error: {err_msg}"}
                                    return
                                continue

                            if isinstance(genai_json, dict) and isinstance(genai_json.get("usage"), dict):
                                upstream_usage = genai_json.get("usage")
                            other_field = genai_json.get("other") if isinstance(genai_json, dict) else None
                            if other_field and upstream_usage is None:
                                try:
                                    other_data = json.loads(other_field) if isinstance(other_field, str) else other_field
                                    if isinstance(other_data, dict) and other_data.get("totalTokens") is not None:
                                        upstream_usage = {
                                            "prompt_tokens": other_data.get("promptTokens"),
                                            "completion_tokens": other_data.get("completionTokens"),
                                            "total_tokens": other_data.get("totalTokens"),
                                        }
                                except (TypeError, ValueError):
                                    pass
                            choices = genai_json.get("choices") or []
                            if not choices:
                                continue

                            content, reasoning = extract_content_from_genai(genai_json)
                            if content or reasoning:
                                yielded_any = True
                                emitted_tokens += estimate_text_tokens(content or "") + estimate_text_tokens(reasoning or "")
                                if effective_tool_retries > 0:
                                    if reasoning:
                                        received_reasoning = True
                                        yield {"type": "delta", "content": None, "reasoning": reasoning}
                                    if content:
                                        received_content = True
                                        if content_streamed:
                                            yield {"type": "delta", "content": content, "reasoning": None}
                                        else:
                                            pending_content += content
                                            if (
                                                len(pending_content) >= TOOL_PREAMBLE_HOLD_CHARS
                                                or find_tool_call_open(pending_content) >= 0
                                            ):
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

                            if choices[0].get("finish_reason") is not None:
                                finish_reason = choices[0].get("finish_reason")
                                break

                        if retry_reason is None:
                            no_content = (effective_tool_retries > 0 and not received_content) or (
                                effective_tool_retries <= 0 and not yielded_content
                            )
                            suspicious_preamble = (
                                effective_tool_retries > 0
                                and not content_streamed
                                and bool(pending_content)
                                and _looks_like_tool_preamble(pending_content)
                            )
                            pending_is_not_tool = False
                            if pending_content and not content_streamed and effective_tool_retries > 0:
                                pending_is_not_tool = find_tool_call_open(pending_content) < 0
                            can_retry_more = empty_attempt < effective_tool_retries
                            # 最后一次尝试仍无内容/仅前言：不再静默丢弃，直接进入输出阶段，
                            # 并把缓冲区内容（即使为空）交给上层，让调用方能看到失败原因。
                            if (no_content or suspicious_preamble) and not truncated and finish_reason != "length" and can_retry_more:
                                if no_content:
                                    logger.warning(
                                        "model=%s produced no content with tools enabled; retrying (%d/%d)",
                                        model, empty_attempt + 1, effective_tool_retries,
                                    )
                                else:
                                    logger.warning(
                                        "model=%s produced only a short preamble with tools enabled; "
                                        "retrying (%d/%d): %r",
                                        model, empty_attempt + 1, effective_tool_retries, pending_content[:80],
                                    )
                                retry_empty = True
                                break
                            if (no_content or suspicious_preamble) and not can_retry_more:
                                logger.warning(
                                    "model=%s still produced %s after %d retries; emitting buffered response",
                                    model, "no content" if no_content else "only a preamble", effective_tool_retries,
                                )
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
                            if upstream_usage:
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
                            yield {"type": "done", "finish_reason": "length" if truncated else finish_reason}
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
                continue
            # 理论上不会到达；保守退出避免死循环。
            release_sem()
            return
    except Exception as e:
        logger.exception("Error in iter_genai_stream")
        release_sem()
        yield {"type": "error", "message": str(e)}
    finally:
        release_sem()


def collect_genai_response(
    chat_info, messages, model, max_tokens, config, upstream_options=None,
    tool_retries=0, tool_retry_reminder=None, protocol=None,
):
    """非流式收集上游输出，返回 (content, reasoning, finish_reason)。

    上游错误直接抛 UpstreamError，不能像以前那样解析 SSE 失败就丢掉。
    """
    content_parts = []
    reasoning_parts = []
    finish_reason = None
    history = split_history_messages(messages)
    for event in iter_genai_stream(
        chat_info, history, model, max_tokens, config, upstream_options=upstream_options,
        tool_retries=tool_retries, tool_retry_reminder=tool_retry_reminder, protocol=protocol,
    ):
        if event["type"] == "error":
            raise UpstreamError(event["message"])
        if event["type"] == "delta":
            if event.get("content"):
                content_parts.append(event["content"])
            if event.get("reasoning"):
                reasoning_parts.append(event["reasoning"])
        elif event["type"] == "done":
            finish_reason = event.get("finish_reason")
    return "".join(content_parts), "".join(reasoning_parts), finish_reason


def _chat_finish_reason(upstream_reason):
    """把上游 finish_reason 映射成 OpenAI Chat 的取值。"""
    return "length" if upstream_reason == "length" else "stop"


def stream_genai_response(chat_info, messages, model, max_tokens, config, upstream_options=None):
    """OpenAI Chat Completions 兼容的流式响应。"""
    started_at = time.monotonic()
    first_token_at = None
    content_parts = []
    reasoning_parts = []
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(datetime.now().timestamp())
    sent_role = False
    prompt_tokens = estimate_messages_tokens(messages)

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
            yield make_error_chunk(event["message"])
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
        output_tokens = estimate_text_tokens("".join(content_parts) + "".join(reasoning_parts))
        yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")), usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        })
        yield "data: [DONE]\n\n"
        return


def stream_genai_response_with_tools(
    chat_info, messages, model, max_tokens, config, allowed_tool_names=None, upstream_options=None,
    protocol="xml", tool_schemas=None,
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
    prompt_tokens = estimate_messages_tokens(messages)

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

    for event in iter_genai_stream(
        chat_info, history, model, max_tokens, config, upstream_options=upstream_options,
        tool_retries=max_empty_retries,
        tool_retry_reminder=build_tool_retry_reminder(protocol, attempt=1),
        protocol=protocol,
    ):
        if event["type"] == "error":
            yield make_error_chunk(event["message"])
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

            tag_pos = find_tool_call_open(buffer)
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
                yield make_chunk({}, finish_reason="tool_calls")
                yield "data: [DONE]\n\n"
                return

            logger.warning("Tool tag detected but parsing failed — emitting as text")
            yield emit({"content": remaining if remaining is not None else tool_buffer})
            yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")))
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
        output_tokens = estimate_text_tokens("".join(content_parts) + "".join(reasoning_parts))
        yield make_chunk({}, finish_reason=_chat_finish_reason(event.get("finish_reason")), usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        })
        yield "data: [DONE]\n\n"
        return
