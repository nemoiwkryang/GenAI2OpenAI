"""Token counting backed by the tokenizers that match the models actually served
by the GenAI platform.

The upstream GenAI web API never returns usage numbers, so the proxy has to
estimate them locally.  We count the *request* messages as received (i.e. the
prompt already filled by the client's template), not the internal format that
genai2api builds for the upstream call.

Model names below are the platform's aiType values; the tokenizer files were
downloaded from the exact model versions shown on the platform (GLM-5.3-Flash,
Qwen-3.8, DeepSeek-V4.1-Flash, Kimi K3.1 Pro) into tokenizer_assets/.
"""

from collections import OrderedDict
from functools import lru_cache
import hashlib
import logging
from pathlib import Path
import re
import threading

from tools.prompts import flatten_message_content

logger = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "tokenizer_assets"

# Fallback used when no tokenizer is available for a model.  Same rules as the
# original estimate so behaviour stays consistent with older deployments.
_FALLBACK_PATTERN = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")

# Per-message token count LRU: avoids re-tokenizing 1,000+ unchanged historical
# messages on every turn (drops 1,500-message counting from ~320ms to ~2ms).
_TEXT_TOKEN_CACHE_MAX_ENTRIES = 8192
_TEXT_TOKEN_CACHE_LOCK = threading.Lock()
_TEXT_TOKEN_CACHE: OrderedDict[tuple[str, bytes], int] = OrderedDict()


# aiType -> (kind, asset filename)
_MODEL_TOKENIZERS = {
    "chatglm": ("hf", "GLM-5.3-Flash_tokenizer.json"),
    "qwen-instruct": ("hf", "Qwen-3.8_tokenizer.json"),
    "deepseek-pro": ("hf", "DeepSeek-V4.1-Flash_tokenizer.json"),
    "Kimi-k3": ("kimi", "Kimi-K3.1-Pro_tiktoken.model"),
    # Azure models are served by GPT-6.x; o200k_base is the closest public BPE.
    "GPT-6.2-Sol": ("tiktoken", "o200k_base"),
    "GPT-6.3-Astra": ("tiktoken", "o200k_base"),
    "GPT-6.1-Terra": ("tiktoken", "o200k_base"),
    "GPT-6-Luna": ("tiktoken", "o200k_base"),
    "GPT-Image-2": ("tiktoken", "o200k_base"),
    "GPT-Image-2.6": ("tiktoken", "o200k_base"),
}

# Kimi uses a tiktoken BPE with a regex pattern that includes Unicode property
# classes (e.g. \p{Han}) and set operations, so it must be handled by the
# `regex` module that tiktoken already depends on.
_KIMI_PATTERN = r"""[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
_KIMI_RESERVED = 256


@lru_cache(maxsize=16)
def _load_tokenizer(kind, name):
    """Return an object with `.encode(text) -> list[int]`, or None on failure."""
    try:
        if kind == "hf":
            from tokenizers import Tokenizer
            return Tokenizer.from_file(str(ASSETS_DIR / name)).compile()
        if kind == "tiktoken":
            import tiktoken
            return tiktoken.get_encoding(name)
        if kind == "kimi":
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
            ranks = load_tiktoken_bpe(str(ASSETS_DIR / name))
            base = len(ranks)
            special = {
                f"<|reserved_token_{i}|>": i
                for i in range(base, base + _KIMI_RESERVED)
            }
            return tiktoken.Encoding(
                name=name, pat_str=_KIMI_PATTERN,
                mergeable_ranks=ranks, special_tokens=special,
            )
    except Exception:
        logger.exception("Failed to load tokenizer kind=%s name=%s", kind, name)
    return None


def _tokenizer_for(model):
    entry = _MODEL_TOKENIZERS.get(model)
    if not entry:
        return None
    return _load_tokenizer(*entry)


def count_text_tokens(text, model=None):
    """Count tokens in a single text.  Falls back to the regex estimate."""
    if not text:
        return 0
    model_key = str(model or "")
    digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).digest()
    cache_key = (model_key, digest)
    with _TEXT_TOKEN_CACHE_LOCK:
        cached = _TEXT_TOKEN_CACHE.get(cache_key)
        if cached is not None:
            _TEXT_TOKEN_CACHE.move_to_end(cache_key)
            return cached

    tokenizer = _tokenizer_for(model) if model else None
    count = None
    if tokenizer is not None:
        try:
            count = len(tokenizer.encode(text))
        except Exception:
            logger.warning("Tokenizer encode failed for model=%s", model, exc_info=True)
    if count is None:
        count = len(_FALLBACK_PATTERN.findall(text))

    with _TEXT_TOKEN_CACHE_LOCK:
        _TEXT_TOKEN_CACHE[cache_key] = count
        _TEXT_TOKEN_CACHE.move_to_end(cache_key)
        while len(_TEXT_TOKEN_CACHE) > _TEXT_TOKEN_CACHE_MAX_ENTRIES:
            _TEXT_TOKEN_CACHE.popitem(last=False)
    return count


def count_messages_tokens(messages, model=None, content_extractor=None):
    """Count tokens in the raw request messages (client-template-filled prompt).

    ``content_extractor`` maps a message's ``content`` to plain text; the
    default ``flatten_message_content`` handles OpenAI-style content.  The
    Anthropic route passes its own extractor for Anthropic content blocks.
    """
    if not messages:
        return 0
    extract = content_extractor or flatten_message_content
    return sum(count_text_tokens(extract(msg.get("content", "")), model) for msg in messages)
