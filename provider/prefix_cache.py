"""Simulated KV prefix-cache estimation driven by local prefix token matching + upstream TTFT.

Upstream GenAI only emits ``usage.prompt_tokens_details.cached_tokens`` for a subset of
models (e.g., ``qwen-instruct`` and Azure GPT-6.x), while free xinference models such as
``deepseek-pro``, ``chatglm``, and ``Kimi-k3`` never return usage/cache telemetry even
when their KV Prefix Cache clearly hits.

This module works as a sibling to ``provider.token_count``:
  1. **Prefix token matching**: tracks lightweight per-message + intra-message chunk
     fingerprints and exact local token counts for recent completed prompts per model,
     computing the block-aligned Longest Common Prefix (LCP) token count ``candidate``.
  2. **TTFT verification**: compares the succeeding upstream attempt's true prefill TTFT
     (from ``requests.post`` to the first raw SSE token, free of semaphore wait, image
     preparation, retries, or proxy output buffering) against each model's calibrated
     cold-prefill vs warm-hit latency envelope to classify ``hit`` / ``partial`` / ``miss``.
  3. **Real upstream precedence**: callers only apply this estimate when upstream itself
     did NOT report ``prompt_tokens_details.cached_tokens``.

Control via environment variables:
  GENAI_SIMULATED_CACHE              = 1 (default) | 0 / off / false
  GENAI_SIMULATED_CACHE_BLOCK_SIZE   = 64 (tokens; matches upstream 64-token KV blocks)
  GENAI_SIMULATED_CACHE_TTL          = 600 (seconds)
  GENAI_SIMULATED_CACHE_MAX_ENTRIES  = 64 (recent prompts kept per model)
"""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import logging
import os
import threading
import time
from typing import Any

from provider.token_count import count_text_tokens
from tools.prompts import flatten_message_content

logger = logging.getLogger(__name__)

# Calibrated from live ShanghaiTech GenAI cold-vs-warm prefill measurements:
#   model_key -> (base_overhead_s, cold_prefill_tok_per_s, cached_read_tok_per_s)
_DEFAULT_MODEL_PROFILES: dict[str, tuple[float, float, float]] = {
    "deepseek-pro": (0.50, 15_000.0, 140_000.0),
    "chatglm": (0.45, 11_000.0, 160_000.0),
    "qwen-instruct": (0.45, 15_000.0, 180_000.0),
    "kimi-k3": (1.20, 12_000.0, 120_000.0),
}
_FALLBACK_PROFILE: tuple[float, float, float] = (0.60, 15_000.0, 140_000.0)

_CHUNK_MIN_CHARS = 512
_CHUNK_SIZE_CHARS = 1024
_SEPARABLE_SPAN_MIN_S = 1.2
_SMALL_PREFIX_WARM_AGE_S = 180.0
_HIT_SPAN_RATIO = 0.45
_MISS_SPAN_RATIO = 0.80
_IMAGE_OVERHEAD_PER_IMG_S = 0.04
_COLD_CALIBRATION_MIN_TOKENS = 16_000

_CACHE_LOCK = threading.Lock()
# model_key -> OrderedDict[entry_id, PromptFingerprint]
_PREFIX_HISTORY: dict[str, OrderedDict[int, "PromptFingerprint"]] = {}
_NEXT_ENTRY_ID = 0
# model_key -> online EMA cold_prefill_tok_per_s
_ADAPTIVE_COLD_RATES: dict[str, float] = {}


def is_simulated_cache_enabled() -> bool:
    raw = os.environ.get("GENAI_SIMULATED_CACHE", "1").strip().lower()
    return raw not in ("0", "off", "false", "none", "no")


def _get_block_size() -> int:
    raw = os.environ.get("GENAI_SIMULATED_CACHE_BLOCK_SIZE", "64").strip()
    try:
        value = int(raw)
    except ValueError:
        return 64
    return value if value > 0 else 64


def _get_ttl_seconds() -> float:
    raw = os.environ.get("GENAI_SIMULATED_CACHE_TTL", "600").strip()
    try:
        value = float(raw)
    except ValueError:
        return 600.0
    return value if value > 0 else 600.0


def _get_max_entries_per_model() -> int:
    raw = os.environ.get("GENAI_SIMULATED_CACHE_MAX_ENTRIES", "64").strip()
    try:
        value = int(raw)
    except ValueError:
        return 64
    return value if value > 0 else 64


def _model_key(model: str | None) -> str:
    return str(model or "").strip().lower()


def _hash8(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=8).digest()


def _hash16(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


@dataclass(frozen=True)
class MessageFingerprint:
    role: str
    digest: bytes
    tokens: int
    # Optional intra-message chunk sequence: tuple of (chunk_digest_8B, chunk_tokens)
    # Allows prefix matching inside a diverging final user message (e.g., when an
    # ephemeral ACTION_TAIL_ANCHOR was appended on turn t and stripped on turn t+1).
    chunks: tuple[tuple[bytes, int], ...] = ()


@dataclass(frozen=True)
class PromptFingerprint:
    messages: tuple[MessageFingerprint, ...]
    total_tokens: int
    created_at: float


@dataclass(frozen=True)
class PrefixMatch:
    candidate_tokens: int
    matched_age_s: float | None
    matched_messages: int = 0


@dataclass(frozen=True)
class CacheEstimate:
    prompt_tokens: int
    candidate_tokens: int
    cached_tokens: int
    status: str
    upstream_ttft_ms: float | None
    expected_hit_ms: float | None
    expected_miss_ms: float | None

    @property
    def hit_ratio(self) -> float:
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "candidate_tokens": self.candidate_tokens,
            "cached_tokens": self.cached_tokens,
            "status": self.status,
            "hit_ratio": round(self.hit_ratio, 4),
            "upstream_ttft_ms": round(self.upstream_ttft_ms, 1) if self.upstream_ttft_ms is not None else None,
            "expected_hit_ms": round(self.expected_hit_ms, 1) if self.expected_hit_ms is not None else None,
            "expected_miss_ms": round(self.expected_miss_ms, 1) if self.expected_miss_ms is not None else None,
        }


def _extract_message_text_and_attachment_sig(content: Any) -> tuple[str, bytes]:
    """Return flattened text plus a compact digest covering any image/file attachments."""
    if isinstance(content, str):
        return content, b""
    text = flatten_message_content(content)
    if not isinstance(content, list):
        return text, b""
    sig_parts: list[bytes] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "image_url":
            url = (part.get("image_url") or {}).get("url") or ""
            if isinstance(url, str) and url:
                sig_parts.append(b"img:" + _hash8(url.encode("utf-8", errors="replace")))
        elif ptype == "file":
            fobj = part.get("file") or {}
            ref = str(fobj.get("file_id") or fobj.get("file_url") or fobj.get("filename") or "")
            sig_parts.append(b"file:" + _hash8(ref.encode("utf-8", errors="replace")))
    return text, b"|".join(sig_parts)


def _chunk_text_fingerprints(text: str, model: str | None) -> tuple[tuple[bytes, int], ...]:
    if len(text) < _CHUNK_MIN_CHARS:
        return ()
    chunks: list[tuple[bytes, int]] = []
    for start in range(0, len(text), _CHUNK_SIZE_CHARS):
        piece = text[start : start + _CHUNK_SIZE_CHARS]
        chunks.append((_hash8(piece.encode("utf-8", errors="replace")), count_text_tokens(piece, model)))
    return tuple(chunks)


def build_prompt_fingerprint(
    history_messages: list[dict[str, Any]] | None,
    chat_info: str | None,
    model: str | None,
    *,
    image_urls: list[str] | None = None,
    now: float | None = None,
) -> PromptFingerprint:
    """Build a lightweight prefix fingerprint for the exact upstream (history, chatInfo) prompt."""
    ts = time.monotonic() if now is None else now
    fps: list[MessageFingerprint] = []
    total_tokens = 0

    for msg in history_messages or []:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "")
        text, att_sig = _extract_message_text_and_attachment_sig(msg.get("content", ""))
        tokens = count_text_tokens(text, model)
        digest_input = role.encode("utf-8") + b"\x00" + text.encode("utf-8", errors="replace")
        if att_sig:
            digest_input += b"\x01" + att_sig
        chunks = _chunk_text_fingerprints(text, model)
        fps.append(MessageFingerprint(role=role, digest=_hash16(digest_input), tokens=tokens, chunks=chunks))
        total_tokens += tokens

    if chat_info is not None:
        text = str(chat_info)
        tokens = count_text_tokens(text, model)
        digest_input = b"user\x00" + text.encode("utf-8", errors="replace")
        if image_urls:
            sig = b"|".join(
                b"img:" + _hash8(str(u).encode("utf-8", errors="replace"))
                for u in image_urls
                if u
            )
            if sig:
                digest_input += b"\x01" + sig
        chunks = _chunk_text_fingerprints(text, model)
        fps.append(MessageFingerprint(role="user", digest=_hash16(digest_input), tokens=tokens, chunks=chunks))
        total_tokens += tokens

    return PromptFingerprint(messages=tuple(fps), total_tokens=total_tokens, created_at=ts)


def _common_prefix_tokens(curr: PromptFingerprint, prev: PromptFingerprint) -> tuple[int, int]:
    """Return (matched_tokens, matched_whole_messages) between two prompt fingerprints."""
    matched_tokens = 0
    matched_msgs = 0
    limit = min(len(curr.messages), len(prev.messages))
    idx = 0
    while idx < limit:
        c_msg = curr.messages[idx]
        p_msg = prev.messages[idx]
        if c_msg.digest == p_msg.digest:
            matched_tokens += c_msg.tokens
            matched_msgs += 1
            idx += 1
            continue
        # First diverging message: check chunk-level common prefix if same role
        if c_msg.role == p_msg.role and c_msg.chunks and p_msg.chunks:
            chunk_matched = 0
            for (ch_c, tok_c), (ch_p, _tok_p) in zip(c_msg.chunks, p_msg.chunks):
                if ch_c == ch_p:
                    chunk_matched += tok_c
                else:
                    break
            matched_tokens += min(chunk_matched, c_msg.tokens)
        break
    return matched_tokens, matched_msgs


def lookup_prefix_match(
    model: str | None,
    fingerprint: PromptFingerprint,
    *,
    now: float | None = None,
) -> PrefixMatch:
    """Find the longest block-aligned common prefix shared with a recent prompt for ``model``."""
    ts = time.monotonic() if now is None else now
    key = _model_key(model)
    ttl = _get_ttl_seconds()
    block_size = _get_block_size()

    best_tokens = 0
    best_age: float | None = None
    best_msgs = 0

    with _CACHE_LOCK:
        history = _PREFIX_HISTORY.get(key)
        if not history:
            return PrefixMatch(candidate_tokens=0, matched_age_s=None, matched_messages=0)
        expired_ids: list[int] = []
        for entry_id, prev in history.items():
            age = max(0.0, ts - prev.created_at)
            if age > ttl:
                expired_ids.append(entry_id)
                continue
            matched, msgs = _common_prefix_tokens(fingerprint, prev)
            if matched > best_tokens or (matched == best_tokens and matched > 0 and (best_age is None or age < best_age)):
                best_tokens = matched
                best_age = age
                best_msgs = msgs
        for entry_id in expired_ids:
            history.pop(entry_id, None)

    capped = min(best_tokens, max(0, fingerprint.total_tokens - 1))
    aligned = (capped // block_size) * block_size
    if aligned < block_size:
        return PrefixMatch(candidate_tokens=0, matched_age_s=None, matched_messages=0)
    return PrefixMatch(candidate_tokens=aligned, matched_age_s=best_age, matched_messages=best_msgs)


def record_prompt_fingerprint(
    model: str | None,
    fingerprint: PromptFingerprint,
    *,
    now: float | None = None,
) -> None:
    """Record a successfully processed prompt into the per-model prefix LRU."""
    global _NEXT_ENTRY_ID
    if not fingerprint.messages or fingerprint.total_tokens <= 0:
        return
    ts = time.monotonic() if now is None else now
    stored = PromptFingerprint(
        messages=fingerprint.messages,
        total_tokens=fingerprint.total_tokens,
        created_at=ts,
    )
    key = _model_key(model)
    max_entries = _get_max_entries_per_model()
    ttl = _get_ttl_seconds()

    with _CACHE_LOCK:
        history = _PREFIX_HISTORY.setdefault(key, OrderedDict())
        expired_ids = [eid for eid, prev in history.items() if (ts - prev.created_at) > ttl]
        for eid in expired_ids:
            history.pop(eid, None)
        _NEXT_ENTRY_ID += 1
        history[_NEXT_ENTRY_ID] = stored
        while len(history) > max_entries:
            history.popitem(last=False)


def _get_model_profile(model: str | None) -> tuple[float, float, float]:
    key = _model_key(model)
    base_s, default_cold, r_cache = _DEFAULT_MODEL_PROFILES.get(key, _FALLBACK_PROFILE)
    with _CACHE_LOCK:
        r_cold = _ADAPTIVE_COLD_RATES.get(key, default_cold)
    return base_s, r_cold, r_cache


def _update_cold_rate(model: str | None, prompt_tokens: int, upstream_ttft_s: float, image_count: int) -> None:
    """Update online EMA of cold prefill speed when observing a guaranteed cold text prompt."""
    if image_count > 0 or prompt_tokens < _COLD_CALIBRATION_MIN_TOKENS:
        return
    key = _model_key(model)
    base_s, default_cold, _ = _DEFAULT_MODEL_PROFILES.get(key, _FALLBACK_PROFILE)
    prefill_s = upstream_ttft_s - base_s
    if prefill_s <= 0.35:
        return
    observed_rate = prompt_tokens / prefill_s
    clamped = max(default_cold * 0.4, min(default_cold * 2.5, observed_rate))
    with _CACHE_LOCK:
        prev = _ADAPTIVE_COLD_RATES.get(key, default_cold)
        _ADAPTIVE_COLD_RATES[key] = prev * 0.8 + clamped * 0.2


def estimate_cached_tokens(
    model: str | None,
    prompt_tokens: int,
    prefix_match: PrefixMatch,
    upstream_ttft_s: float | None,
    *,
    image_count: int = 0,
    calibrate_cold: bool = True,
) -> CacheEstimate:
    """Judge actual KV cache hit/partial/miss from prefix-token upper bound + upstream TTFT."""
    block_size = _get_block_size()
    ttft_ms = (upstream_ttft_s * 1000.0) if (upstream_ttft_s is not None and upstream_ttft_s > 0) else None

    if prompt_tokens <= 0 or upstream_ttft_s is None or upstream_ttft_s <= 0:
        return CacheEstimate(
            prompt_tokens=max(0, prompt_tokens),
            candidate_tokens=prefix_match.candidate_tokens,
            cached_tokens=0,
            status="no_ttft" if prefix_match.candidate_tokens > 0 else "no_prefix",
            upstream_ttft_ms=ttft_ms,
            expected_hit_ms=None,
            expected_miss_ms=None,
        )

    cand = min((prefix_match.candidate_tokens // block_size) * block_size, max(0, prompt_tokens - 1))
    if cand < block_size:
        if calibrate_cold:
            _update_cold_rate(model, prompt_tokens, upstream_ttft_s, image_count)
        return CacheEstimate(
            prompt_tokens=prompt_tokens,
            candidate_tokens=0,
            cached_tokens=0,
            status="no_prefix",
            upstream_ttft_ms=ttft_ms,
            expected_hit_ms=None,
            expected_miss_ms=None,
        )

    base_s, r_cold, r_cache = _get_model_profile(model)
    base_eff = base_s + min(max(0, image_count), 500) * _IMAGE_OVERHEAD_PER_IMG_S
    delta = max(0, prompt_tokens - cand)
    t_hit = base_eff + (delta / r_cold) + (cand / r_cache)
    t_miss = base_eff + (prompt_tokens / r_cold)
    span = max(0.0, t_miss - t_hit)

    if span < _SEPARABLE_SPAN_MIN_S:
        age_ok = prefix_match.matched_age_s is not None and prefix_match.matched_age_s <= _SMALL_PREFIX_WARM_AGE_S
        if age_ok and upstream_ttft_s <= max(t_hit + 1.8, t_miss * 1.25):
            return CacheEstimate(
                prompt_tokens=prompt_tokens,
                candidate_tokens=cand,
                cached_tokens=cand,
                status="hit_small",
                upstream_ttft_ms=ttft_ms,
                expected_hit_ms=t_hit * 1000.0,
                expected_miss_ms=t_miss * 1000.0,
            )
        return CacheEstimate(
            prompt_tokens=prompt_tokens,
            candidate_tokens=cand,
            cached_tokens=0,
            status="miss_small",
            upstream_ttft_ms=ttft_ms,
            expected_hit_ms=t_hit * 1000.0,
            expected_miss_ms=t_miss * 1000.0,
        )

    hit_bound = t_hit + _HIT_SPAN_RATIO * span
    miss_bound = t_hit + _MISS_SPAN_RATIO * span

    if upstream_ttft_s <= hit_bound:
        cached = cand
        status = "hit"
    elif upstream_ttft_s >= miss_bound:
        cached = 0
        status = "miss"
    else:
        frac = (miss_bound - upstream_ttft_s) / max(miss_bound - hit_bound, 1e-6)
        cached = (int(cand * frac) // block_size) * block_size
        status = "partial" if cached >= block_size else "miss"
        if status == "miss":
            cached = 0

    return CacheEstimate(
        prompt_tokens=prompt_tokens,
        candidate_tokens=cand,
        cached_tokens=cached,
        status=status,
        upstream_ttft_ms=ttft_ms,
        expected_hit_ms=t_hit * 1000.0,
        expected_miss_ms=t_miss * 1000.0,
    )


def count_prompt_images(history_messages: list[dict[str, Any]] | None, upstream_options: dict[str, Any] | None) -> int:
    """Count total historical + current-turn images attached to an upstream request."""
    count = 0
    for msg in history_messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    count += 1
    if isinstance(upstream_options, dict):
        img_urls = upstream_options.get("imageUrls")
        if isinstance(img_urls, list):
            count += len(img_urls)
    return count


def clear_prefix_cache() -> None:
    """Reset in-memory prefix cache and adaptive cold rates (primarily for unit tests)."""
    global _NEXT_ENTRY_ID
    with _CACHE_LOCK:
        _PREFIX_HISTORY.clear()
        _ADAPTIVE_COLD_RATES.clear()
        _NEXT_ENTRY_ID = 0
