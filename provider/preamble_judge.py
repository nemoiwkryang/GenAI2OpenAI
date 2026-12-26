"""Two-tier semantic guard for short tool-free stops (B: 1-token LLM judge + A2: pure-Python char-ngram fallback).

Only invoked on the rare gray-zone short stop (tools enabled, 0 tool calls, finish=stop, len <= 220 chars):
  Tier 1 (0.01 ms): Tail-anchored wait/closing fast-path + action preamble regex.
  Tier 2 (~230 ms): Free `qwen-instruct` 1-token judge (strict 1.5s timeout, fail-open).
  Fallback (0.15 ms): Pure-Python char(2-3)-ngram TF-IDF + LogisticRegression linear scorer (0 external deps).

Control via env:
  GENAI_PREAMBLE_JUDGE_MODE = llm (default: B + A2 fallback) | local (A2 only) | regex (Tier 1 only) | off
  GENAI_PREAMBLE_JUDGE_MODEL = qwen-instruct (default)
  GENAI_PREAMBLE_JUDGE_TIMEOUT = 1.5 (seconds)
"""

from collections import Counter
import json
import logging
import math
import os
import re

import requests

from config import GENAI_URL, build_genai_headers

logger = logging.getLogger(__name__)

PREAMBLE_MAX_CHARS = 220

TOOL_PREAMBLE_PHRASE_RE = re.compile(
    r"(?i)((?:^|\n)[ \t]*action:[ \t]|"
    r"let me(?!\s+know\b)|i\'ll(?!\s+be\s+(?:happy|glad)\b)|i will|first,? i|i am going to|i\'m going to|"
    r"checking|looking at|exploring|inspecting|spawning|launching|dispatching|"
    r"我先|我来|让我(?!知道)|我将|首先|先查看|先看|先检查|查看一下|检查一下|接下来我|"
    r"现在(?:并行)?(?:派|派发|启动|开始|执行|调用|读取|写入|检查|查看)|并行派\s*\d*\s*个?|"
    r"[:：]\s*$)"
)

TOOL_PREAMBLE_CLOSING_RE = re.compile(
    r"(?i)(let me know|happy to help|glad to help|feel free to|"
    r"if you need anything|here are the results|done!|completed\.|"
    r"让我知道|随时告诉我|需要调整|已完成|已修改完成)"
)

# Tail-sentence fast-path for genuine waits, summaries, or user questions.
# Applied ONLY to the final non-empty sentence so "等待 gdb3 完成。检查当前状态。" is NOT short-circuited.
TAIL_WAIT_OR_DONE_RE = re.compile(
    r"(?i)(let me know|happy to help|glad to help|feel free to|if you need anything|"
    r"\bdone[.!]?$|\bwaiting for\b|"
    r"让我知道|随时告诉我|需要调整|无需进一步操作|无需干预|无新增事项|"
    r"等待.*?(?:通知|结果|完成|汇报|检查点|更多)|等(?:通知|结果|它完成|完成通知|正式结束)|"
    r"请问你|你是希望|直接告诉我就好|暂无其他需要处理)"
)

_LLM_JUDGE_SYSTEM = (
    "Classify an AI coding agent's short message (emitted with 0 tool calls). Reply ONLY:\n"
    "- 'RETRY' if (a) it announces an immediate action/tool/file/command/check/retry/subagent it is about to perform right now, "
    "OR (b) it fabricates/impersonates a system or background-task completion notice;\n"
    "- 'DONE' if it is genuinely waiting for background tasks, giving a final/status summary, or asking the user."
)

_A2_INTERCEPT = 0.04107
_A2_THRESHOLD = 0.62
_A2_WEIGHTS = {"等待": [-0.9077, 2.0664], "完成": [-0.895, 2.3383], "通知": [-0.8876, 2.5459], "任务": [-0.8467, 2.626], "知。": [-0.7391, 3.0314], "通知。": [-0.7391, 3.0314], "r3": [0.7074, 3.0314], "。现": [0.6431, 3.165], "。现在": [0.6431, 3.165], "现在": [0.6431, 3.165], "修复": [-0.6326, 2.626], "期间": [0.6066, 3.7246], "se": [0.5945, 3.165], "进度": [0.5884, 4.0123], "。等": [-0.5832, 3.0314], "，无": [-0.5805, 3.165], "er": [0.5734, 2.626], ".p": [0.5543, 2.8083], "py": [0.535, 3.0314], "果。": [-0.5327, 3.7246], "结果。": [-0.5327, 3.7246], "3a": [0.5315, 3.3191], "r3a": [0.5315, 3.3191], "代理": [-0.5306, 2.9136], "e_": [0.5292, 3.5014], "脚本": [0.5207, 3.165], "监控": [-0.5095, 3.3191], " 截": [0.5032, 3.5014], " 截图": [0.5032, 3.5014], "te": [0.5009, 2.9136], "3d": [0.4988, 3.5014], "o ": [0.4874, 2.9136], " b": [-0.4846, 3.7246], "看 ": [0.4558, 3.7246], "均正": [-0.455, 3.5014], "均正常": [-0.455, 3.5014], "确认": [0.4515, 3.0314], "2 ": [0.45, 4.0123], "查点": [-0.4467, 3.7246], "检查点": [-0.4467, 3.7246], "的 ": [0.4407, 3.165], "已完": [-0.4386, 3.7246], "已完成": [-0.4386, 3.7246], "完成通": [-0.4354, 3.165], "成通": [-0.4354, 3.165], "成通知": [-0.4354, 3.165], ".py": [0.4266, 3.0314], "本。": [0.4155, 3.7246], "脚本。": [0.4155, 3.7246], "。等待": [-0.4144, 3.3191], " t": [0.4134, 2.8083], "在等": [-0.4039, 3.5014], "，等": [-0.4028, 3.5014], "al": [0.4024, 2.2777], "f ": [0.3986, 3.5014], "任务，": [-0.3937, 3.7246], "务，": [-0.3937, 3.7246], "g ": [0.3936, 3.0314], "直接": [-0.3886, 4.0123], " d": [0.3885, 3.7246], "10": [-0.3861, 3.5014], "对比": [0.3852, 3.7246], "di": [0.3808, 3.7246], " sh": [0.3762, 3.7246], "结果": [-0.3761, 3.165], "_0": [0.3745, 4.0123], "e.": [0.3726, 3.5014], "t ": [-0.3725, 2.3383], "核对": [0.3719, 3.3191], "0 ": [-0.3714, 3.3191], "ep": [-0.3705, 3.7246], "rep": [-0.3705, 3.7246], " r": [0.3704, 2.626], "ba": [-0.3703, 2.8083], "完成，": [-0.3696, 4.0123], "成，": [-0.3696, 4.0123], "正常": [-0.3673, 2.9136], "sta": [0.3665, 3.7246], "ta": [0.3665, 3.7246], "修复 ": [-0.3664, 3.7246], "复 ": [-0.3664, 3.7246], "rs": [0.3651, 3.5014], " 31": [-0.363, 4.0123], "110": [-0.363, 4.0123], "31": [-0.363, 4.0123], "311": [-0.363, 4.0123], "其他": [-0.361, 4.0123], "3al": [0.3582, 3.5014], "ya": [0.3582, 3.5014], "der": [0.3581, 3.3191], "3d ": [0.3573, 4.0123], "d 截": [0.3573, 4.0123], "状态": [0.3571, 4.0123], "ff": [0.3554, 4.0123], "常。": [-0.355, 3.7246], " 文": [0.3514, 4.0123], " 0": [-0.3454, 3.5014], "定量": [0.3416, 4.0123], "查看": [0.3415, 4.0123], "查看 ": [0.3415, 4.0123], " 1": [-0.3406, 3.0314], "个角": [-0.34, 4.0123], "个角色": [-0.34, 4.0123], "il": [0.3399, 3.3191], "分钟": [-0.3397, 3.7246], ".m": [-0.3393, 4.0123], ".md": [-0.3393, 4.0123], "md": [-0.3393, 4.0123], " v": [0.3386, 3.5014], " p": [0.3385, 3.165], "su": [-0.3373, 2.8083], "par": [0.3331, 3.7246], "we": [0.3302, 3.7246], "对应": [0.3291, 4.0123], " u": [0.3287, 3.3191], "con": [0.3278, 4.0123], "）。等": [-0.3275, 3.7246], "le": [0.3265, 2.8083], "ate": [0.3257, 4.0123], "tat": [0.3257, 4.0123], " di": [0.3257, 4.0123], " s": [0.3243, 2.5459], "`su": [-0.3236, 3.7246], "cha": [-0.3233, 3.5014], "返回": [-0.3222, 3.7246], "li": [0.3198, 3.165], "t_": [0.3188, 4.0123], "tw": [0.3185, 3.3191], "two": [0.3185, 3.3191], "wo": [0.3185, 3.3191], "wo ": [0.3185, 3.3191], "继续": [-0.3185, 3.0314], "继续等": [-0.3165, 3.5014], "续等": [-0.3165, 3.5014], "续等待": [-0.3165, 3.5014], "he ": [0.3151, 3.5014], "b ": [0.3133, 3.7246], "db ": [0.3133, 3.7246], " 正": [-0.3126, 3.7246], "查点。": [-0.309, 4.0123], "点。": [-0.309, 4.0123], "率检": [-0.309, 4.0123], "率检查": [-0.309, 4.0123], "速率": [-0.309, 4.0123], "速率检": [-0.309, 4.0123], "n ": [-0.3084, 4.0123], "to": [0.3063, 3.3191], "四个": [-0.3055, 4.0123], "gr": [-0.3031, 4.0123], "on": [0.3021, 3.0314], "lo": [0.2993, 4.0123], "收尾": [-0.2991, 3.7246], "ali": [0.297, 3.7246], "iy": [0.297, 3.7246], "iya": [0.297, 3.7246], "liy": [0.297, 3.7246], "end": [0.2963, 3.5014], "等通": [-0.2959, 4.0123], "等通知": [-0.2959, 4.0123], "，等通": [-0.2959, 4.0123]}


def _last_sentence(text):
    parts = [p.strip() for p in re.split(r"[。！？!?\n]+", text) if p.strip()]
    return parts[-1] if parts else text.strip()


def score_local_preamble(text):
    """Pure-Python char(2-3)-ngram TF-IDF + LogReg probability in [0, 1]."""
    if not text:
        return 0.0
    lowered = text.lower()
    counts = Counter()
    for n in (2, 3):
        limit = len(lowered) - n + 1
        for i in range(max(0, limit)):
            gram = lowered[i : i + n]
            if gram in _A2_WEIGHTS:
                counts[gram] += 1
    if len(counts) < 2:
        return 0.0
    tfidfs = {}
    norm2 = 0.0
    for gram, cnt in counts.items():
        w = (1.0 + math.log(cnt)) * _A2_WEIGHTS[gram][1]
        tfidfs[gram] = w
        norm2 += w * w
    norm = math.sqrt(norm2) or 1.0
    z = _A2_INTERCEPT + sum((w / norm) * _A2_WEIGHTS[gram][0] for gram, w in tfidfs.items())
    return 1.0 / (1.0 + math.exp(-z))


def _call_llm_judge(text, config, judge_model, timeout):
    """Call GenAI upstream directly with a 1-token non-thinking judge prompt. Returns True/False or None on error."""
    if config is None or getattr(config, "token_manager", None) is None:
        return None
    try:
        token = config.token_manager.get_token()
    except Exception:
        return None
    if not token or token == "tok":
        return None

    url = GENAI_URL
    headers = build_genai_headers(token)
    payload = {
        "chatInfo": text,
        "messages": [{"role": "system", "content": _LLM_JUDGE_SYSTEM}],
        "type": "3",
        "stream": True,
        "aiType": judge_model,
        "aiSecType": "1",
        "promptTokens": 0,
        "rootAiType": "xinference",
        "maxToken": 16,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=timeout)
        if resp.status_code != 200:
            return None
        chunks = []
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            data_str = raw_line[5:].strip()
            if not data_str or data_str == "[DONE]":
                break
            try:
                frame = json.loads(data_str)
            except ValueError:
                continue
            if frame.get("error") or frame.get("errMsg"):
                return None
            choices = frame.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                chunks.append(piece)
                joined = "".join(chunks).strip().upper()
                if "RETRY" in joined:
                    resp.close()
                    return True
                if "DONE" in joined:
                    resp.close()
                    return False
                if len(joined) >= 16:
                    resp.close()
                    break
        verdict = "".join(chunks).strip().upper()
        if "RETRY" in verdict:
            return True
        if "DONE" in verdict:
            return False
        return None
    except Exception as exc:
        logger.debug("Preamble LLM judge failed (%s); falling back to local A2", exc)
        return None


def classify_short_stop(text, config=None):
    """Decide whether a short tool-free stop is an incomplete preamble / fake notice that should retry.

    Returns ``(should_retry: bool, reason: str)``.
    """
    mode = os.environ.get("GENAI_PREAMBLE_JUDGE_MODE", "llm").strip().lower()
    if mode in ("0", "off", "false", "none"):
        return False, "disabled"
    if not text:
        return False, "empty"
    stripped = text.strip()
    if not stripped or len(stripped) > PREAMBLE_MAX_CHARS:
        return False, "too_long"
    if any(marker in text for marker in ('```action', '{"call"', "<fn_call", "<tool_call", "<invoke", "DSML", "<|open|>")):
        return False, "has_tool_marker"

    # Tier 1a-pad: aborted landing-pad stop (`Action: <intent>` with no ```action block) -> immediate RETRY
    if re.match(r"^Action:\s+\S", stripped):
        return True, "tier1_regex"

    # Tier 1a: clear closing or waiting tail sentence -> fast DONE
    # (Skip fast-DONE if the text looks like a paraphrased fake background-task completion notice!)
    looks_fake_bg = bool(re.search(
        r"<system-reminder>|后台(?:任务|脚本|渲染).*?(?:已完成|执行完毕|已结束)|"
        r"background\s+task\b.*?(?:completed|finished|failed|exited)",
        stripped,
        re.IGNORECASE,
    ))
    tail = _last_sentence(stripped)
    if not looks_fake_bg and (TOOL_PREAMBLE_CLOSING_RE.search(tail) or TAIL_WAIT_OR_DONE_RE.search(tail)):
        return False, "tier1_tail_done"

    # Tier 1b: clear action preamble phrase -> fast RETRY
    if not TOOL_PREAMBLE_CLOSING_RE.search(stripped) and TOOL_PREAMBLE_PHRASE_RE.search(stripped):
        return True, "tier1_regex"

    if mode == "regex":
        return False, "tier1_regex_only"

    # Tier 2 (B): fast 1-token LLM judge on gray-zone short stops
    if mode == "llm":
        judge_model = os.environ.get("GENAI_PREAMBLE_JUDGE_MODEL", "qwen-instruct").strip() or "qwen-instruct"
        try:
            timeout = float(os.environ.get("GENAI_PREAMBLE_JUDGE_TIMEOUT", "1.5"))
        except ValueError:
            timeout = 1.5
        verdict = _call_llm_judge(stripped, config, judge_model, timeout)
        if verdict is not None:
            return verdict, f"tier2_llm({judge_model})"

    # Tier 2 Fallback (A2): pure-Python char(2-3)-ngram linear classifier
    prob = score_local_preamble(stripped)
    return (prob >= _A2_THRESHOLD), f"tier2_a2_fallback({prob:.2f})"
