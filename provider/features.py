"""GenAI 网页功能：附件处理、思考开关、联网检索。"""
import base64
import binascii
from collections import OrderedDict
import hashlib
import io
import logging
import mimetypes
import threading
import time
import uuid
from urllib.parse import unquote, urljoin, urlparse

from PIL import Image, ImageOps, UnidentifiedImageError
import requests

from config import build_genai_headers, model_registry
from errors import UpstreamError
from tools.prompts import (
    coerce_mid_conversation_system_messages,
    flatten_message_content,
    normalize_content,
)

logger = logging.getLogger(__name__)
BASE_URL = "https://genai.shanghaitech.edu.cn/htk"
IMAGE_LIMIT = 20 * 1024 * 1024
DOCUMENT_LIMIT = 10 * 1024 * 1024
PNG_TRANSCODE_JPEG_THRESHOLD = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 89_478_485

_SUPPORTED_UPSTREAM_IMAGE_MIMES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "GIF": "image/gif",
}
_B64_WS_TABLE = str.maketrans("", "", " \t\r\n")
_IMAGE_PASSTHROUGH_MAX_ENTRIES = 2048
_IMAGE_CACHE_MAX_ENTRIES = 512
_IMAGE_CACHE_MAX_CHARS = 128 * 1024 * 1024
_IMAGE_CACHE_LOCK = threading.Lock()
_PASSTHROUGH_HIT = object()
# 轻量直通校验缓存：合法且无需改写的 data URL 只存 sha256(url) -> None（每条几十字节），
# 避免 300+ 张历史 PNG/JPEG 截图把转码结果 LRU 挤爆造成每轮全量重解码抖动。
_IMAGE_PASSTHROUGH_CACHE: OrderedDict[bytes, None] = OrderedDict()
# 原始字节已校验直通缓存：sha256(raw) -> canonical mime（兼容相同字节但空白/MIME 不同的重复图）。
_IMAGE_RAW_PASSTHROUGH_MIME: OrderedDict[bytes, str] = OrderedDict()
# 改写/转码后结果缓存：sha256(raw) -> normalized data URL（仅存 WebP/BMP 转码或 MIME/base64 修复结果）。
_IMAGE_NORMALIZE_CACHE: OrderedDict[bytes, str] = OrderedDict()
# 原始 url 摘要到 raw 摘要的别名表：转码图二刷时直接命中，跳过 base64 解码与 Pillow。
_IMAGE_URL_ALIAS_CACHE: OrderedDict[bytes, bytes] = OrderedDict()
_IMAGE_CACHE_TOTAL_CHARS = 0


def is_web_search_tool(tool):
    """识别客户端托管搜索声明，不将其伪装成本地函数调用。"""
    return isinstance(tool, dict) and str(tool.get("type", "")).startswith("web_search")


VALID_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")
_AZURE_FALLBACK_MODEL_PREFIXES = (
    "gpt-6",
    "gpt6",
)


def _normalize_reasoning_effort(effort):
    """xhigh 收敛为 high；none 收敛为 minimal（Azure/GPT 系不保证可关闭推理）。"""
    if effort == "xhigh":
        return "high"
    if effort == "none":
        return "minimal"
    return effort


def _is_azure_reasoning_model(model, model_info):
    if model_info is not None:
        root = str(getattr(model_info, "root_ai_type", "") or "").strip().lower()
        field = str(getattr(model_info, "thinking_field", "") or "").strip().lower()
        if root == "azure" or field == "reasoning_effort":
            return True
        if root == "xinference" or field == "chat_template_kwargs":
            return False
    key = str(model or "").strip().lower()
    return any(key.startswith(prefix) for prefix in _AZURE_FALLBACK_MODEL_PREFIXES)


def _azure_default_effort(model_info):
    value = getattr(model_info, "thinking_field_value", None) if model_info is not None else None
    if isinstance(value, str) and value.strip().lower() in VALID_REASONING_EFFORTS:
        effort = value.strip().lower()
        return _normalize_reasoning_effort(effort)
    return "high"


def _extract_reasoning_request(body, api_format):
    """返回 (kind, value)：
    kind='thinking_bool'/'thinking_anthropic'/'reasoning_effort'，未提供则为 (None, None)。
    """
    thinking = body.get("thinking")
    if thinking is not None:
        if isinstance(thinking, bool):
            return "thinking_bool", thinking
        if api_format == "anthropic" and isinstance(thinking, dict):
            mode = thinking.get("type")
            if mode not in ("enabled", "adaptive", "disabled"):
                raise ValueError("thinking.type 必须是 enabled、adaptive 或 disabled")
            return "thinking_anthropic", mode
        raise ValueError("thinking 必须是布尔值，或 Anthropic thinking 对象")
    reasoning = body.get("reasoning") or {}
    if not isinstance(reasoning, dict):
        raise ValueError("reasoning 必须是对象")
    if api_format == "chat":
        effort = body.get("reasoning_effort")
    else:
        effort = reasoning.get("effort")
        if effort is None:
            effort = body.get("reasoning_effort")
    if effort is not None:
        if effort not in VALID_REASONING_EFFORTS:
            raise ValueError("无效的 reasoning effort")
        return "reasoning_effort", effort
    return None, None


def request_options(body, api_format, model=None, model_info=None):
    """把客户端思考及搜索参数映射为平台参数。

    - xinference/chat_template 模型：保持布尔 `thinking`（chatglm/deepseek/Kimi）。
    - azure / thinkingField=reasoning_effort 模型（如 GPT-6.2-Sol）：不发送布尔
      `thinking`，而是将请求映射为顶层 `reasoning_effort` 透传。
    """
    if model_info is None and model:
        model_info = model_registry.get_model_info(model)
    azure_like = _is_azure_reasoning_model(model, model_info)
    options = {}
    kind, value = _extract_reasoning_request(body, api_format)

    if azure_like:
        effort = None
        if kind == "thinking_bool":
            effort = _azure_default_effort(model_info) if value else "minimal"
        elif kind == "thinking_anthropic":
            effort = "minimal" if value == "disabled" else _azure_default_effort(model_info)
            if value != "disabled" and isinstance(body.get("thinking"), dict) and "budget_tokens" in body["thinking"]:
                logger.warning("thinking.budget_tokens 仅映射为 reasoning_effort；Azure/GPT 系不支持精确思考预算")
        elif kind == "reasoning_effort":
            effort = _normalize_reasoning_effort(value)
        if effort is not None:
            normalized = _normalize_reasoning_effort(effort)
            options["reasoning_effort"] = normalized
            logger.info(
                "reasoning_effort=%s 直接透传（模型 thinkingField=%s）",
                normalized,
                getattr(model_info, "thinking_field", None) or "reasoning_effort",
            )
    else:
        if kind == "thinking_bool":
            options["thinking"] = value
        elif kind == "thinking_anthropic":
            options["thinking"] = value != "disabled"
            if value != "disabled" and isinstance(body.get("thinking"), dict) and "budget_tokens" in body["thinking"]:
                logger.warning("thinking.budget_tokens 仅启用思考，GenAI 不支持精确思考预算")
        elif kind == "reasoning_effort":
            options["thinking"] = value != "none"
            if value != "none":
                logger.info("reasoning effort=%s 映射为 thinking=true；平台不提供档位控制", value)

    search = body.get("web_search")
    if search is not None and not isinstance(search, bool):
        raise ValueError("web_search 必须是布尔值")
    declared = any(is_web_search_tool(tool) for tool in body.get("tools") or [])
    has_local_tools = any(
        isinstance(tool, dict) and not is_web_search_tool(tool)
        for tool in (body.get("tools") or [])
    )
    tool_choice = body.get("tool_choice")
    tools_disabled = tool_choice == "none" or (isinstance(tool_choice, dict) and tool_choice.get("type") == "none")
    selected_search = False
    if isinstance(tool_choice, dict) and tool_choice.get("type") in ("function", "tool", "custom"):
        selected_name = tool_choice.get("name") or (tool_choice.get("function") or {}).get("name")
        search_names = {tool.get("name", "web_search") for tool in body.get("tools") or [] if is_web_search_tool(tool)}
        tools_disabled = selected_name not in search_names
        selected_search = selected_name in search_names
    # Responses 客户端（如 Codex）常把 hosted web_search 与本地 exec_command 等工具
    # 一起声明；若无显式搜索请求就默认开 netGo，会把每轮本地文件操作都变成联网搜索，
    # 污染上下文、破坏 Prefix Cache 并平白增加 10s+ TTFT。
    options["netGo"] = search if search is not None else (
        "web_search_options" in body
        or selected_search
        or (declared and not tools_disabled and not (api_format == "responses" and has_local_tools))
    )
    return options


def attachment_url(url):
    """仅接受 HTTP(S) 附件地址，不读取本地文件或 URL 内的凭据。"""
    if not isinstance(url, str):
        raise ValueError("附件 URL 必须是字符串")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("附件 URL 必须是无用户凭据的 HTTP(S) 地址")
    return parsed


def decode_file(data, filename, limit):
    """解码内联 base64，并按网页的附件限制检查大小。"""
    if not isinstance(data, str):
        raise ValueError("附件 base64 必须是字符串")
    mime = mimetypes.guess_type(filename or "")[0] or "application/octet-stream"
    if data.startswith("data:"):
        header, separator, data = data.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("附件 data URL 必须使用 base64 编码")
        mime = header[5:-7] or mime
    if len(data) > (limit * 4 // 3 + 4):
        raise ValueError("附件超过大小限制")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("附件不是有效 base64") from exc
    if not raw or len(raw) >= limit:
        raise ValueError("附件为空或超过大小限制")
    return raw, mime


def download_attachment(url, limit):
    """有界下载 HTTP(S) 附件，不向源站转发平台令牌。"""
    for _ in range(6):
        parsed = attachment_url(url)
        with requests.get(url, stream=True, allow_redirects=False, timeout=(10, 30)) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            chunks, size = [], 0
            for chunk in response.iter_content(65536):
                size += len(chunk)
                if size >= limit:
                    raise ValueError(f"附件必须小于 {limit // (1024 * 1024)} MiB")
                chunks.append(chunk)
            if not size:
                raise ValueError("附件为空")
            filename = unquote(parsed.path.rsplit("/", 1)[-1])
            mime = response.headers.get("Content-Type", "application/octet-stream").split(";")[0]
            if mime == "application/octet-stream":
                mime = mimetypes.guess_type(filename)[0] or mime
            return b"".join(chunks), mime, filename
    raise ValueError("附件 URL 重定向次数过多")


def upload_json(url, token, **kwargs):
    """上传到平台业务接口并校验业务状态，不在日志暴露凭据或正文。"""
    headers = {"X-Access-Token": token}
    with requests.post(url, headers=headers, timeout=(10, 120), **kwargs) as response:
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        raise UpstreamError("附件上传失败: " + str(payload.get("message", "未知错误")))
    return payload.get("result") or {}


def upload_document(file, token, model, group):
    """上传文档以获得文件标识和解析文本，当前请求使用同一会话。"""
    filename = str(file.get("filename") or "").replace("\\", "/").rsplit("/", 1)[-1]
    if file.get("file_data"):
        raw, mime = decode_file(file["file_data"], filename, DOCUMENT_LIMIT)
    else:
        raw, mime, remote_name = download_attachment(file["file_url"], DOCUMENT_LIMIT)
        filename = filename or remote_name
    if not filename:
        filename = "document"
    if "." not in filename:
        filename += mimetypes.guess_extension(mime) or ".bin"
    result = upload_json(
        BASE_URL + "/chat/upload/chat/file", token,
        params={"chatGroupId": group, "aiType": model},
        data={"biz": "temp"}, files={"file": (filename, raw, mime)},
    )
    if not result.get("fileId"):
        raise UpstreamError("文档上传响应缺少 fileId")
    logger.info("attachment uploaded kind=document bytes=%d parsed_chars=%d", len(raw), len(result.get("content") or ""))
    return result, filename


def _lru_put_bounded(cache: OrderedDict, key, value, max_entries: int) -> None:
    if key in cache:
        cache.move_to_end(key)
        cache[key] = value
        return
    while len(cache) >= max_entries:
        cache.popitem(last=False)
    cache[key] = value


def _cache_get_by_url_digest(url_digest: bytes):
    with _IMAGE_CACHE_LOCK:
        if url_digest in _IMAGE_PASSTHROUGH_CACHE:
            _IMAGE_PASSTHROUGH_CACHE.move_to_end(url_digest)
            return _PASSTHROUGH_HIT
        raw_digest = _IMAGE_URL_ALIAS_CACHE.get(url_digest)
        if raw_digest is not None:
            cached = _IMAGE_NORMALIZE_CACHE.get(raw_digest)
            if cached is not None:
                _IMAGE_URL_ALIAS_CACHE.move_to_end(url_digest)
                _IMAGE_NORMALIZE_CACHE.move_to_end(raw_digest)
                return cached
            _IMAGE_URL_ALIAS_CACHE.pop(url_digest, None)
        return None


def _cache_get_normalized_image(digest: bytes):
    with _IMAGE_CACHE_LOCK:
        cached = _IMAGE_NORMALIZE_CACHE.get(digest)
        if cached is not None:
            _IMAGE_NORMALIZE_CACHE.move_to_end(digest)
        return cached


def _cache_get_raw_passthrough_mime(digest: bytes):
    with _IMAGE_CACHE_LOCK:
        mime = _IMAGE_RAW_PASSTHROUGH_MIME.get(digest)
        if mime is not None:
            _IMAGE_RAW_PASSTHROUGH_MIME.move_to_end(digest)
        return mime


def _cache_put_passthrough_image(url_digest: bytes, raw_digest: bytes, out_mime: str) -> None:
    with _IMAGE_CACHE_LOCK:
        _lru_put_bounded(_IMAGE_PASSTHROUGH_CACHE, url_digest, None, _IMAGE_PASSTHROUGH_MAX_ENTRIES)
        _lru_put_bounded(_IMAGE_RAW_PASSTHROUGH_MIME, raw_digest, out_mime, _IMAGE_PASSTHROUGH_MAX_ENTRIES)


def _cache_put_raw_passthrough_mime(raw_digest: bytes, out_mime: str) -> None:
    with _IMAGE_CACHE_LOCK:
        _lru_put_bounded(_IMAGE_RAW_PASSTHROUGH_MIME, raw_digest, out_mime, _IMAGE_PASSTHROUGH_MAX_ENTRIES)


def _cache_put_normalized_image(digest: bytes, data_url: str, url_digest: bytes | None = None) -> None:
    global _IMAGE_CACHE_TOTAL_CHARS
    size = len(data_url)
    if size > _IMAGE_CACHE_MAX_CHARS:
        return
    with _IMAGE_CACHE_LOCK:
        existing = _IMAGE_NORMALIZE_CACHE.pop(digest, None)
        if existing is not None:
            _IMAGE_CACHE_TOTAL_CHARS -= len(existing)
        while _IMAGE_NORMALIZE_CACHE and (
            len(_IMAGE_NORMALIZE_CACHE) >= _IMAGE_CACHE_MAX_ENTRIES
            or _IMAGE_CACHE_TOTAL_CHARS + size > _IMAGE_CACHE_MAX_CHARS
        ):
            _, evicted = _IMAGE_NORMALIZE_CACHE.popitem(last=False)
            _IMAGE_CACHE_TOTAL_CHARS -= len(evicted)
        _IMAGE_NORMALIZE_CACHE[digest] = data_url
        _IMAGE_CACHE_TOTAL_CHARS += size
        if url_digest is not None:
            _lru_put_bounded(_IMAGE_URL_ALIAS_CACHE, url_digest, digest, _IMAGE_PASSTHROUGH_MAX_ENTRIES)


def _cache_put_url_alias(url_digest: bytes, raw_digest: bytes) -> None:
    with _IMAGE_CACHE_LOCK:
        if raw_digest in _IMAGE_NORMALIZE_CACHE:
            _lru_put_bounded(_IMAGE_URL_ALIAS_CACHE, url_digest, raw_digest, _IMAGE_PASSTHROUGH_MAX_ENTRIES)


def clear_image_normalize_cache() -> None:
    """清空图片规范化缓存（主要用于单元测试）。"""
    global _IMAGE_CACHE_TOTAL_CHARS
    with _IMAGE_CACHE_LOCK:
        _IMAGE_PASSTHROUGH_CACHE.clear()
        _IMAGE_RAW_PASSTHROUGH_MIME.clear()
        _IMAGE_NORMALIZE_CACHE.clear()
        _IMAGE_URL_ALIAS_CACHE.clear()
        _IMAGE_CACHE_TOTAL_CHARS = 0


def _prepare_transcode_image(img):
    """将任意 Pillow 图像规范为可确定性编码的 RGB 或 RGBA，并返回 (image, is_opaque)。"""
    try:
        orientation = img.getexif().get(274)
        if orientation in (2, 3, 4, 5, 6, 7, 8):
            img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    has_alpha = img.mode in ("RGBA", "LA", "PA", "RGBa") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        min_alpha, _max_alpha = rgba.getchannel("A").getextrema()
        if min_alpha < 255:
            return rgba, False
        return rgba.convert("RGB"), True
    if img.mode == "RGB":
        return img, True
    return img.convert("RGB"), True


def _transcode_image_to_supported(img):
    """确定性转码非 PNG/JPEG/GIF 栅格图为 PNG（不透明且 >4 MiB 或超 20 MiB 时回退白底 JPEG q=92）。"""
    prepared, is_opaque = _prepare_transcode_image(img)
    png_buf = io.BytesIO()
    prepared.save(png_buf, format="PNG", optimize=False)
    out_bytes = png_buf.getvalue()
    out_mime = "image/png"

    if (len(out_bytes) > PNG_TRANSCODE_JPEG_THRESHOLD and is_opaque) or len(out_bytes) >= IMAGE_LIMIT:
        if prepared.mode == "RGBA":
            background = Image.new("RGB", prepared.size, (255, 255, 255))
            background.paste(prepared, mask=prepared.getchannel("A"))
            jpeg_img = background
        elif prepared.mode != "RGB":
            jpeg_img = prepared.convert("RGB")
        else:
            jpeg_img = prepared
        jpeg_buf = io.BytesIO()
        jpeg_img.save(jpeg_buf, format="JPEG", quality=92, optimize=False)
        jpeg_bytes = jpeg_buf.getvalue()
        if len(jpeg_bytes) < len(out_bytes) or len(out_bytes) >= IMAGE_LIMIT:
            out_bytes = jpeg_bytes
            out_mime = "image/jpeg"

    if not out_bytes or len(out_bytes) >= IMAGE_LIMIT:
        raise ValueError("image exceeds 20 MiB limit")
    return out_bytes, out_mime


def _decode_and_normalize_image_data_url(url: str) -> str:
    """解析、校验并规范化/转码 data: 图片 URL；失败时抛出确定性短原因的 ValueError。"""
    if len(url) > IMAGE_LIMIT * 2:
        raise ValueError("image exceeds 20 MiB limit")

    url_digest = hashlib.sha256(url.encode("utf-8")).digest()
    fast_hit = _cache_get_by_url_digest(url_digest)
    if fast_hit is _PASSTHROUGH_HIT:
        return url
    if fast_hit is not None:
        return fast_hit

    header, sep, payload = url.partition(",")
    if not sep:
        raise ValueError("malformed image data URL")
    tokens = [token.strip() for token in header[5:].split(";")]
    if len(tokens) < 2 or tokens[-1].lower() != "base64":
        raise ValueError("image data URL must be base64-encoded")

    compact = payload.translate(_B64_WS_TABLE)
    if not compact:
        raise ValueError("empty base64 image data")
    if len(compact) > IMAGE_LIMIT * 4 // 3 + 4:
        raise ValueError("image exceeds 20 MiB limit")

    normalized_b64 = compact.replace("-", "+").replace("_", "/")
    rem = len(normalized_b64) % 4
    if rem == 1:
        raise ValueError("invalid base64 image data")
    if rem:
        normalized_b64 += "=" * (4 - rem)

    try:
        raw = base64.b64decode(normalized_b64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("invalid base64 image data") from exc

    if not raw:
        raise ValueError("empty base64 image data")
    if len(raw) >= IMAGE_LIMIT:
        raise ValueError("image exceeds 20 MiB limit")

    digest = hashlib.sha256(raw).digest()
    cached = _cache_get_normalized_image(digest)
    if cached is not None:
        _cache_put_url_alias(url_digest, digest)
        return cached

    cached_mime = _cache_get_raw_passthrough_mime(digest)
    if cached_mime is not None:
        encoded = base64.b64encode(raw).decode("ascii")
        result = f"data:{cached_mime};base64,{encoded}"
        if result == url:
            _cache_put_passthrough_image(url_digest, digest, cached_mime)
        else:
            _cache_put_normalized_image(digest, result, url_digest=url_digest)
        return result

    is_passthrough_format = False
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            actual_format = (probe.format or "").upper()
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise ValueError("unsupported or corrupt image data")
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("image dimensions exceed safety limit")
            probe.verify()

        with Image.open(io.BytesIO(raw)) as img:
            img.seek(0)
            img.load()
            actual_format = (img.format or actual_format).upper()
            if actual_format in _SUPPORTED_UPSTREAM_IMAGE_MIMES:
                out_bytes = raw
                out_mime = _SUPPORTED_UPSTREAM_IMAGE_MIMES[actual_format]
                is_passthrough_format = True
            else:
                out_bytes, out_mime = _transcode_image_to_supported(img)
                logger.info(
                    "transcoded image src_format=%s dst_mime=%s raw_bytes=%d out_bytes=%d",
                    actual_format or "UNKNOWN",
                    out_mime,
                    len(raw),
                    len(out_bytes),
                )
    except ValueError:
        raise
    except Image.DecompressionBombError as exc:
        raise ValueError("image dimensions exceed safety limit") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError) as exc:
        raise ValueError("unsupported or corrupt image data") from exc

    encoded = base64.b64encode(out_bytes).decode("ascii")
    result = f"data:{out_mime};base64,{encoded}"
    if is_passthrough_format and result == url:
        _cache_put_passthrough_image(url_digest, digest, out_mime)
    else:
        if is_passthrough_format:
            _cache_put_raw_passthrough_mime(digest, out_mime)
        _cache_put_normalized_image(digest, result, url_digest=url_digest)
    return result


def normalize_image_data_url(url, *, is_history=False):
    """校验并规范化/转码 data: 图片 URL；非 data: URL 原样返回。

    - 当前轮（is_history=False）：非法、不支持或超限图片抛出 ValueError（API 层返回 400）。
    - 历史轮（is_history=True）：记录脱敏 warning（不打印 base64）并返回 None。
    """
    if not isinstance(url, str):
        if is_history:
            logger.warning("omitting invalid historical image reason=non_string_url")
            return None
        raise ValueError("invalid image URL")
    if url[:5].lower() != "data:":
        return url
    try:
        return _decode_and_normalize_image_data_url(url)
    except ValueError as exc:
        if is_history:
            logger.warning("omitting invalid historical image reason=%s len=%d", exc, len(url))
            return None
        raise


def prepare_request(messages, model, config, body, api_format):
    """在开始响应前完成附件处理，保留历史多模态输入并生成当前轮参数。"""
    messages = coerce_mid_conversation_system_messages(messages)
    model_info = model_registry.get_model_info(model)
    options = request_options(body, api_format, model=model, model_info=model_info)
    # 网页每轮都发送空图片字段；历史有图片时也保持同样的请求形状。
    options.update(imageUrl="", imageUrls=[])
    last_user = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), None)
    if last_user is None:
        raise ValueError("请求需要至少一条 user 消息")
    prepared, images, file_ids = [], [], []
    group = "proxy-" + uuid.uuid4().hex[:20]
    image_count = document_count = 0
    started = time.monotonic()
    try:
        for index, message in enumerate(messages):
            content = normalize_content(message.get("content", ""))
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            output = []
            for part in parts:
                if part["type"] == "text":
                    output.append(part)
                elif part["type"] == "image_url":
                    # 平台自己会读取 data URL 或公网 URL，不需要图片服务，也不需要宽高。
                    url = part["image_url"]["url"]
                    if isinstance(url, str) and url[:5].lower() == "data:":
                        if index == last_user:
                            url = normalize_image_data_url(url, is_history=False)
                        else:
                            try:
                                url = normalize_image_data_url(url, is_history=False)
                            except ValueError as exc:
                                logger.warning(
                                    "omitting invalid historical image msg_index=%d reason=%s len=%d",
                                    index,
                                    exc,
                                    len(url),
                                )
                                output.append({"type": "text", "text": f"[historical image omitted: {exc}]"})
                                continue
                            if url is None:
                                output.append({"type": "text", "text": "[historical image omitted: invalid or unsupported image data]"})
                                continue
                    image_count += 1
                    if index == last_user:
                        images.append(url)
                    else:
                        output.append({"type": "image_url", "image_url": {"url": url, "detail": part["image_url"].get("detail", "high")}})
                elif part["type"] == "file":
                    document_count += 1
                    result, filename = upload_document(part["file"], config.token_manager.get_token(), model, group)
                    if index == last_user:
                        file_ids.append(result["fileId"])
                    else:
                        text = result.get("content")
                        if not isinstance(text, str) or not text.strip():
                            raise UpstreamError("历史文档未返回解析文本，无法保留上下文")
                        output.append({"type": "text", "text": f"[file name]: {filename}\n[file content begin]\n{text}\n[file content end]"})
            # 与网页一致：历史内容先放一个合并文本块，再放图片块。
            text = flatten_message_content(output)
            history_images = [part for part in output if part["type"] == "image_url"]
            content = [{"type": "text", "text": text}, *history_images] if history_images else text
            if index == last_user and not flatten_message_content(parts).strip():
                if images or file_ids:
                    content = "请分析所附内容。\n" + content
                else:
                    raise ValueError("当前 user 消息没有文本或附件")
            prepared.append({**message, "content": content})
    except (requests.RequestException, KeyError) as exc:
        logger.warning("attachment preparation failed error=%s", type(exc).__name__)
        raise UpstreamError("附件服务请求失败，请稍后重试") from exc
    if image_count or document_count or options.get("netGo"):
        options["chatGroupId"] = group
    if images:
        options.update(imageUrl=images[0], imageUrls=images)
    if file_ids:
        options["fileIds"] = file_ids
    logger.info(
        "request features model=%s thinking=%s reasoning_effort=%s search=%s images=%d documents=%d prepare_ms=%.0f",
        model,
        options.get("thinking", "default"),
        options.get("reasoning_effort", "-"),
        options["netGo"],
        image_count,
        document_count,
        (time.monotonic() - started) * 1000,
    )
    return prepared, options


def search_sources(body, token):
    """获取独立检索列表，不把其编号冒充正文引用编号。"""
    with requests.post(BASE_URL + "/chat/net/search", headers=build_genai_headers(token), json=body, timeout=(10, 45)) as response:
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        raise UpstreamError("补充检索失败")
    links = (payload.get("result") or {}).get("links") or []
    lines = []
    for link in links:
        url = link.get("link", "")
        if urlparse(url).scheme in ("http", "https"):
            title = str(link.get("title") or url).replace("[", "\\[").replace("]", "\\]").replace("\n", " ")
            lines.append(f"- [{title}](<{url}>)")
    logger.info("search sources count=%d", len(lines))
    return "\n\n补充检索结果（独立于正文引用编号）：\n" + "\n".join(lines) if lines else ""
