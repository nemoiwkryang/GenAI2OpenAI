import contextlib
import json
import logging
import time
import uuid

from flask import Blueprint, current_app, request, jsonify, stream_with_context, Response

from provider.responses import (
    responses_input_to_genai_messages,
    responses_tool_choice_to_chat,
    responses_tools_to_chat_tools,
    stream_genai_as_responses,
)
from tools.prompts import inject_tool_prompt, select_tool_protocol
from provider.features import prepare_request
from config import model_registry
from errors import (
    UpstreamError,
    apply_error_headers,
    chain_first_chunk,
    infer_http_status,
    parse_named_sse_chunk,
    prime_sse_generator,
)

logger = logging.getLogger(__name__)

responses_bp = Blueprint('responses', __name__)


def responses_error(
    message: str,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    status: int = 400,
    *,
    upstream_status: int | None = None,
    upstream_body: str | None = None,
    upstream_request_id: str | None = None,
    retry_after: str | None = None,
) -> tuple:
    """Return an OpenAI Responses API style error response."""
    error_obj: dict = {
        "code": code,
        "message": message,
        "param": None,
        "type": error_type,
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
    apply_error_headers(
        resp,
        upstream_status=upstream_status,
        code=code,
        upstream_request_id=upstream_request_id,
        retry_after=retry_after,
    )
    return resp, status


def _build_request(body):
    """把 Responses 请求转换成 GenAI messages 和生成器参数。"""
    model = body.get("model", "GPT-5.5")
    max_output_tokens = body.get("max_output_tokens")
    max_tokens = max_output_tokens or 30000

    chat_tools, custom_tool_names = responses_tools_to_chat_tools(body.get("tools"))
    tool_choice = responses_tool_choice_to_chat(body.get("tool_choice"))
    protocol = "xml"
    if chat_tools and tool_choice != "none":
        model_info = model_registry.get_model_info(model)
        root_ai_type = model_info.root_ai_type if model_info else None
        protocol = select_tool_protocol(model, root_ai_type=root_ai_type, model_info=model_info)
    messages = responses_input_to_genai_messages(
        body.get("input"), body.get("instructions"), protocol=protocol, model=model
    )

    if chat_tools and tool_choice != "none":
        messages = inject_tool_prompt(
            messages, chat_tools, tool_choice,
            protocol=protocol,
            model=model,
        )

    allowed_tool_names = {
        tool["function"]["name"] for tool in chat_tools if tool.get("function", {}).get("name")
    }
    tool_schemas = {
        tool["function"]["name"]: tool["function"].get("parameters") or {}
        for tool in chat_tools
        if tool.get("function", {}).get("name")
    }
    # tool_choice 指定单个函数时收窄允许集合，避免模型顺手调用其它工具。
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        restricted = (tool_choice.get("function") or {}).get("name")
        if restricted in allowed_tool_names:
            allowed_tool_names = {restricted}
    return (
        messages,
        model,
        max_tokens,
        custom_tool_names,
        allowed_tool_names or None,
        max_output_tokens,
        tool_schemas,
    )


@responses_bp.route('/responses', methods=['POST'])
@responses_bp.route('/v1/responses', methods=['POST'])
def responses():
    """Handle OpenAI Responses API requests."""
    config = current_app.config["APP_CONFIG"]
    request_id = f"resp_{uuid.uuid4().hex[:16]}"
    start_time = time.monotonic()

    try:
        body = request.get_json()
        if not body or "input" not in body:
            return responses_error("Missing 'input' field in request body")

        model = body.get("model", "GPT-5.5")
        stream = body.get("stream", False)

        (
            messages,
            model,
            max_tokens,
            custom_tool_names,
            allowed_tool_names,
            max_output_tokens,
            tool_schemas,
        ) = _build_request(body)

        if not messages:
            return responses_error("No valid input provided")

        logger.info(
            "[%s] model=%s stream=%s tools=%d messages=%d",
            request_id,
            model,
            stream,
            len(allowed_tool_names or []),
            len(messages),
        )

        messages, upstream_options = prepare_request(messages, model, config, body, "responses")

        generator_args = dict(
            upstream_options=upstream_options,
            instructions=body.get("instructions"),
            custom_tool_names=custom_tool_names,
            allowed_tool_names=allowed_tool_names,
            max_output_tokens=max_output_tokens,
            response_meta={
                "tools": body.get("tools") or [],
                "tool_choice": body.get("tool_choice") or "auto",
                "parallel_tool_calls": body.get("parallel_tool_calls", True),
                "store": body.get("store", False),
                "reasoning": body.get("reasoning"),
            },
            tool_schemas=tool_schemas,
        )

        if stream:
            gen = stream_genai_as_responses(messages, model, max_tokens, config, **generator_args)
            first_chunk, remaining_gen = prime_sse_generator(gen)
            if first_chunk is not None:
                event_name, event_data = parse_named_sse_chunk(first_chunk)
                if event_name == "error" and isinstance(event_data, dict):
                    if remaining_gen is not None and hasattr(remaining_gen, "close"):
                        remaining_gen.close()
                    error_type = event_data.get("error_type") or "upstream_error"
                    status = infer_http_status(
                        error_type,
                        code=event_data.get("code"),
                        upstream_status=event_data.get("upstream_status"),
                        status_code=event_data.get("status_code"),
                    )
                    logger.warning("[%s] pre-stream upstream error (status=%d): %s", request_id, status, event_data.get("message"))
                    return responses_error(
                        event_data.get("message", "Upstream error"),
                        error_type=error_type,
                        code=event_data.get("code"),
                        status=status,
                        upstream_status=event_data.get("upstream_status"),
                        upstream_body=event_data.get("upstream_body"),
                        upstream_request_id=event_data.get("upstream_request_id"),
                        retry_after=event_data.get("retry_after"),
                    )
            return Response(
                stream_with_context(chain_first_chunk(first_chunk, remaining_gen)),
                mimetype='text/event-stream',
                headers={
                    'Cache-Control': 'no-cache',
                    'Connection': 'close',
                    'Content-Type': 'text/event-stream; charset=utf-8',
                    'X-Accel-Buffering': 'no',
                },
            )

        # 非流式：收集到 response.completed 后一次性返回
        response_object = None
        stream_gen = stream_genai_as_responses(messages, model, max_tokens, config, **generator_args)
        with contextlib.closing(stream_gen):
            for chunk in stream_gen:
                event_name, event_data = parse_named_sse_chunk(chunk)
                if not event_data:
                    continue
                if event_name == "error":
                    error_type = event_data.get("error_type") or "upstream_error"
                    status = infer_http_status(
                        error_type,
                        code=event_data.get("code"),
                        upstream_status=event_data.get("upstream_status"),
                        status_code=event_data.get("status_code"),
                    )
                    return responses_error(
                        event_data.get("message", "Upstream error"),
                        error_type=error_type,
                        code=event_data.get("code"),
                        status=status,
                        upstream_status=event_data.get("upstream_status"),
                        upstream_body=event_data.get("upstream_body"),
                        upstream_request_id=event_data.get("upstream_request_id"),
                        retry_after=event_data.get("retry_after"),
                    )
                if event_name in ("response.completed", "response.incomplete"):
                    response_object = event_data.get("response")

        if response_object is None:
            return responses_error("Upstream returned no response", error_type="api_error", status=502)
        return jsonify(response_object)

    except ValueError as e:
        return responses_error(str(e), status=400)
    except UpstreamError as e:
        logger.warning("[%s] upstream error (status=%d): %s", request_id, e.status_code, e)
        return responses_error(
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
        return responses_error(str(e), error_type="api_error", status=500)
    finally:
        elapsed = time.monotonic() - start_time
        logger.info("[%s] completed in %.2fs", request_id, elapsed)
