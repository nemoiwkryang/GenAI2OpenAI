import contextlib
import json
import logging
import time
import uuid

from flask import Blueprint, current_app, request, jsonify, stream_with_context, Response

from provider.token_count import count_messages_tokens, count_text_tokens
from provider.features import is_web_search_tool, prepare_request
from errors import (
    UpstreamError,
    apply_error_headers,
    chain_first_chunk,
    infer_http_status,
    parse_named_sse_chunk,
    prime_sse_generator,
)
from provider.anthropic import (
    COMPAT_THINKING_SIGNATURE,
    anthropic_allowed_tool_names,
    anthropic_content_to_text,
    anthropic_messages_to_genai_format,
    parse_tool_arguments,
    stream_genai_as_anthropic,
)

logger = logging.getLogger(__name__)

messages_bp = Blueprint('messages', __name__)


def anthropic_error(
    message: str,
    error_type: str = "api_error",
    code: str | None = None,
    status: int = 500,
    *,
    upstream_status: int | None = None,
    upstream_body: str | None = None,
    upstream_request_id: str | None = None,
    retry_after: str | None = None,
) -> tuple:
    """Return an Anthropic-style error response."""
    error_obj: dict = {
        "type": error_type,
        "message": message,
    }
    if code is not None:
        error_obj["code"] = code
    if upstream_status is not None:
        error_obj["upstream_status"] = upstream_status
    if upstream_body is not None:
        error_obj["upstream_body"] = upstream_body
    if upstream_request_id is not None:
        error_obj["upstream_request_id"] = upstream_request_id
    if retry_after is not None:
        error_obj["retry_after"] = retry_after
    resp = jsonify({
        "type": "error",
        "error": error_obj,
    })
    apply_error_headers(
        resp,
        upstream_status=upstream_status,
        code=code,
        upstream_request_id=upstream_request_id,
        retry_after=retry_after,
    )
    return resp, status


@messages_bp.route('/messages', methods=['POST'])
@messages_bp.route('/v1/messages', methods=['POST'])
def messages():
    """Handle Anthropic Messages API requests."""
    config = current_app.config["APP_CONFIG"]
    request_id = f"msg_{uuid.uuid4().hex[:16]}"
    start_time = time.monotonic()

    try:
        req_data = request.get_json()

        if not req_data or 'messages' not in req_data:
            return anthropic_error("Missing 'messages' field in request body", error_type="invalid_request_error", status=400)

        messages = req_data.get('messages', [])
        # Count on the client-provided messages (template already filled), not
        # the GenAI-format messages built for the upstream call.
        raw_messages = messages
        raw_system = req_data.get('system', '')
        model = req_data.get('model', 'GPT-5.5')
        stream = req_data.get('stream', True)
        max_tokens = req_data.get('max_tokens', 30000)

        logger.info("[%s] model=%s stream=%s messages=%d",
                     request_id, model, stream, len(messages))

        # Get current token
        token = config.token_manager.get_token()

        # Convert Anthropic format to GenAI format
        _, genai_messages, model = anthropic_messages_to_genai_format(req_data, token)
        allowed_tool_names = anthropic_allowed_tool_names(req_data)
        tool_schemas = {
            tool.get("name"): tool.get("input_schema") or {}
            for tool in (req_data.get("tools") or [])
            if isinstance(tool, dict) and tool.get("name") and not is_web_search_tool(tool)
        }

        if not genai_messages:
            return anthropic_error("No valid messages provided", error_type="invalid_request_error", status=400)
        genai_messages, upstream_options = prepare_request(genai_messages, model, config, req_data, "anthropic")

        if stream:
            gen = stream_genai_as_anthropic(
                genai_messages,
                model,
                max_tokens,
                token,
                config,
                allowed_tool_names=allowed_tool_names,
                upstream_options=upstream_options,
                tool_schemas=tool_schemas,
                count_messages=raw_messages,
                count_system=raw_system,
            )
            first_chunk, remaining_gen = prime_sse_generator(gen)
            if first_chunk is not None:
                event_name, event_data = parse_named_sse_chunk(first_chunk)
                if event_name == "error" and isinstance(event_data, dict):
                    if remaining_gen is not None and hasattr(remaining_gen, "close"):
                        remaining_gen.close()
                    err = event_data.get("error", {}) if isinstance(event_data.get("error"), dict) else {}
                    error_type = err.get("type") or "api_error"
                    status = infer_http_status(
                        error_type,
                        code=err.get("code"),
                        upstream_status=err.get("upstream_status"),
                        status_code=err.get("status_code"),
                    )
                    logger.warning("[%s] pre-stream upstream error (status=%d): %s", request_id, status, err.get("message"))
                    return anthropic_error(
                        err.get("message", "Upstream error"),
                        error_type=error_type,
                        code=err.get("code"),
                        status=status,
                        upstream_status=err.get("upstream_status"),
                        upstream_body=err.get("upstream_body"),
                        upstream_request_id=err.get("upstream_request_id"),
                        retry_after=err.get("retry_after"),
                    )
            return Response(
                stream_with_context(chain_first_chunk(first_chunk, remaining_gen)),
                mimetype='text/event-stream',
                headers={
                    'Cache-Control': 'no-cache',
                    'Connection': 'close',
                    'Content-Type': 'text/event-stream; charset=utf-8',
                    'X-Accel-Buffering': 'no',
                }
            )

        else:
            # 非流式响应：收集流式事件后合并成单条 message
            output_text_parts = []
            thinking_parts = []
            tool_blocks = {}
            stop_reason = "end_turn"
            cache_read_input_tokens = 0
            stream_gen = stream_genai_as_anthropic(
                genai_messages,
                model,
                max_tokens,
                token,
                config,
                allowed_tool_names=allowed_tool_names,
                upstream_options=upstream_options,
                tool_schemas=tool_schemas,
                count_messages=raw_messages,
                count_system=raw_system,
            )
            with contextlib.closing(stream_gen):
                for chunk in stream_gen:
                    event, data = parse_named_sse_chunk(chunk)
                    if not data:
                        continue
                    if event == "error":
                        err = data.get("error", {}) if isinstance(data.get("error"), dict) else {}
                        error_type = err.get("type") or "api_error"
                        status = infer_http_status(
                            error_type,
                            code=err.get("code"),
                            upstream_status=err.get("upstream_status"),
                            status_code=err.get("status_code"),
                        )
                        return anthropic_error(
                            err.get("message", "Upstream error"),
                            error_type=error_type,
                            code=err.get("code"),
                            status=status,
                            upstream_status=err.get("upstream_status"),
                            upstream_body=err.get("upstream_body"),
                            upstream_request_id=err.get("upstream_request_id"),
                            retry_after=err.get("retry_after"),
                        )
                    if event == "content_block_start" and data.get("content_block", {}).get("type") == "tool_use":
                        block = data["content_block"]
                        tool_blocks[data["index"]] = {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "_partial_json": "",
                        }
                    elif event == "content_block_delta":
                        delta = data.get("delta", {})
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            output_text_parts.append(delta["text"])
                        elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                            thinking_parts.append(delta["thinking"])
                        elif delta.get("type") == "input_json_delta":
                            tool = tool_blocks.setdefault(data.get("index", 0), {
                                "type": "tool_use",
                                "id": f"toolu_{uuid.uuid4().hex[:24]}",
                                "name": "tool",
                                "_partial_json": "",
                            })
                            tool["_partial_json"] += delta.get("partial_json", "")
                    elif event == "message_delta":
                        stop_reason = data.get("delta", {}).get("stop_reason") or stop_reason
                        delta_usage = data.get("usage")
                        if isinstance(delta_usage, dict) and isinstance(delta_usage.get("cache_read_input_tokens"), int):
                            cache_read_input_tokens = delta_usage["cache_read_input_tokens"]

            message_id = f"msg_{uuid.uuid4().hex[:24]}"
            output_text = "".join(output_text_parts)
            thinking_text = "".join(thinking_parts)
            output_tokens = count_text_tokens(output_text + thinking_text, model) if (output_text or thinking_text) else 0
            content = []
            if thinking_text:
                content.append({
                    "type": "thinking",
                    "thinking": thinking_text,
                    "signature": COMPAT_THINKING_SIGNATURE,
                })
            if output_text:
                content.append({"type": "text", "text": output_text})
            for index in sorted(tool_blocks):
                tool = tool_blocks[index]
                content.append({
                    "type": "tool_use",
                    "id": tool["id"],
                    "name": tool["name"],
                    "input": parse_tool_arguments(tool.pop("_partial_json", "")),
                })
            if not content:
                content.append({"type": "text", "text": ""})

            total_input_tokens = count_messages_tokens(
                raw_messages, model, content_extractor=lambda c: anthropic_content_to_text(c)
            ) + count_text_tokens(anthropic_content_to_text(raw_system), model)
            usage_obj = {
                "input_tokens": total_input_tokens,
                "output_tokens": output_tokens,
            }
            if cache_read_input_tokens > 0:
                clamped_cache = min(cache_read_input_tokens, total_input_tokens)
                usage_obj["input_tokens"] = max(0, total_input_tokens - clamped_cache)
                usage_obj["cache_read_input_tokens"] = clamped_cache

            response = {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": usage_obj,
            }
            return jsonify(response)

    except ValueError as e:
        return anthropic_error(str(e), error_type="invalid_request_error", status=400)
    except UpstreamError as e:
        logger.warning("[%s] upstream error (status=%d): %s", request_id, e.status_code, e)
        return anthropic_error(
            str(e),
            error_type=e.error_type,
            code=e.code,
            status=e.status_code,
            upstream_status=e.upstream_status,
            upstream_body=e.upstream_body,
            upstream_request_id=e.upstream_request_id,
            retry_after=e.retry_after,
        )
    except Exception as e:
        logger.exception("[%s] Unhandled error", request_id)
        return anthropic_error(
            str(e),
            error_type="api_error",
            status=500
        )
    finally:
        elapsed = time.monotonic() - start_time
        logger.info("[%s] completed in %.2fs", request_id, elapsed)


@messages_bp.route('/messages/count_tokens', methods=['POST'])
@messages_bp.route('/v1/messages/count_tokens', methods=['POST'])
def count_tokens():
    """Estimate token count for Anthropic Messages API."""
    try:
        req_data = request.get_json() or {}
        messages = req_data.get('messages', [])
        system = req_data.get('system', '')

        model = req_data.get('model', 'chatglm')
        # Count on the raw messages, using the model's real tokenizer.
        total = count_messages_tokens(
            messages, model, content_extractor=lambda c: anthropic_content_to_text(c)
        ) + count_text_tokens(anthropic_content_to_text(system), model)

        return jsonify({"input_tokens": max(1, total)})
    except Exception as e:
        logger.exception("Error counting tokens")
        return jsonify({"input_tokens": 1})
