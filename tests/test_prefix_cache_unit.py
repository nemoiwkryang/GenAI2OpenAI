"""Unit tests for simulated KV prefix-cache estimation (prefix token LCP + TTFT judgment)."""
import json

import pytest

from app import create_app
from config import Config as AppConfig
import provider.genai as genai
import provider.prefix_cache as pcache
from provider.anthropic import stream_genai_as_anthropic
from provider.responses import stream_genai_as_responses


@pytest.fixture(autouse=True)
def _clean_prefix_cache(monkeypatch):
    monkeypatch.delenv("GENAI_SIMULATED_CACHE", raising=False)
    monkeypatch.delenv("GENAI_SIMULATED_CACHE_BLOCK_SIZE", raising=False)
    monkeypatch.delenv("GENAI_SIMULATED_CACHE_TTL", raising=False)
    monkeypatch.delenv("GENAI_SIMULATED_CACHE_MAX_ENTRIES", raising=False)
    pcache.clear_prefix_cache()
    yield
    pcache.clear_prefix_cache()


class _DummyTokenManager:
    def get_token(self):
        return "tok"

    def force_refresh(self):
        return None


class _DummyConfig:
    token_manager = _DummyTokenManager()


def _fake_sse_resp(chunks):
    class FakeResp:
        status_code = 200
        text = ""
        headers = {}

        def iter_lines(self):
            for c in chunks:
                yield ("data: " + json.dumps(c, ensure_ascii=False)).encode("utf-8")
            yield b"data: [DONE]"

        def close(self):
            pass

    return FakeResp()


def test_prefix_lcp_matching_multi_turn_interleaved_and_tail_anchor():
    sys_msg = {"role": "system", "content": "You are an expert systems engineer. " * 120}
    big_user_1 = "Context dump line about architecture and testing.\n" * 160
    tail_anchor = "\n\n[Remember to emit Action: followed by ```action]"

    # Turn 1: system + big_user_1 + ephemeral tail anchor
    fp1 = pcache.build_prompt_fingerprint([sys_msg], big_user_1 + tail_anchor, "deepseek-pro", now=100.0)
    m1 = pcache.lookup_prefix_match("deepseek-pro", fp1, now=100.0)
    assert m1.candidate_tokens == 0
    pcache.record_prompt_fingerprint("deepseek-pro", fp1, now=100.0)

    # Interleaved unrelated short request to same model should NOT shadow Turn 1!
    fp_short = pcache.build_prompt_fingerprint([], "Summarize title: hello", "deepseek-pro", now=105.0)
    pcache.record_prompt_fingerprint("deepseek-pro", fp_short, now=105.0)

    # Turn 2: history has [sys_msg, big_user_1 (NO tail anchor!), assistant_1], chatInfo = user_2
    history_2 = [
        sys_msg,
        {"role": "user", "content": big_user_1},
        {"role": "assistant", "content": "Action: inspect\n```action\n@call Bash\n```"},
    ]
    fp2 = pcache.build_prompt_fingerprint(history_2, "Now run pytest." + tail_anchor, "deepseek-pro", now=110.0)
    m2 = pcache.lookup_prefix_match("deepseek-pro", fp2, now=110.0)
    # Must match sys_msg AND chunk prefix of big_user_1 (aligned to 64 tokens)!
    assert m2.candidate_tokens > 0
    assert m2.candidate_tokens % 64 == 0
    assert m2.candidate_tokens < fp2.total_tokens
    # Should recover >80% of Turn 1's tokens via whole-message + intra-message chunk LCP
    assert m2.candidate_tokens >= int(fp1.total_tokens * 0.80)
    assert m2.matched_age_s == pytest.approx(10.0)

    # Different model is completely isolated
    m_other = pcache.lookup_prefix_match("chatglm", fp2, now=110.0)
    assert m_other.candidate_tokens == 0

    # Mutating system prompt busts prefix cache immediately
    mutated_history = [{"role": "system", "content": "DIFFERENT SYSTEM " + sys_msg["content"]}] + history_2[1:]
    fp_busted = pcache.build_prompt_fingerprint(mutated_history, "Now run pytest.", "deepseek-pro", now=112.0)
    assert pcache.lookup_prefix_match("deepseek-pro", fp_busted, now=112.0).candidate_tokens == 0

    # Expired past TTL -> no match
    m_expired = pcache.lookup_prefix_match("deepseek-pro", fp2, now=1000.0)
    assert m_expired.candidate_tokens == 0


def test_ttft_judgment_hit_miss_partial_and_image_overhead():
    # Realistic chatglm 134k prompt with 133,056 candidate prefix tokens
    # Cold ~12.6s (11k tok/s), Warm ~1.4s -> hit_bound ~6.4s, miss_bound ~10.4s
    match = pcache.PrefixMatch(candidate_tokens=133_056, matched_age_s=12.0, matched_messages=80)

    est_hit = pcache.estimate_cached_tokens("chatglm", 134_555, match, upstream_ttft_s=1.25)
    assert est_hit.status == "hit"
    assert est_hit.cached_tokens == 133_056

    est_miss = pcache.estimate_cached_tokens("chatglm", 134_555, match, upstream_ttft_s=11.40)
    assert est_miss.status == "miss"
    assert est_miss.cached_tokens == 0

    est_partial = pcache.estimate_cached_tokens("chatglm", 134_555, match, upstream_ttft_s=8.40)
    assert est_partial.status == "partial"
    assert 0 < est_partial.cached_tokens < 133_056
    assert est_partial.cached_tokens % 64 == 0

    # Small prefix (span < 1.2s): recent fast -> hit_small, abnormally slow -> miss_small
    small_match = pcache.PrefixMatch(candidate_tokens=2048, matched_age_s=5.0, matched_messages=1)
    est_small_hit = pcache.estimate_cached_tokens("deepseek-pro", 2500, small_match, upstream_ttft_s=0.65)
    assert est_small_hit.status == "hit_small"
    assert est_small_hit.cached_tokens == 2048

    est_small_miss = pcache.estimate_cached_tokens("deepseek-pro", 2500, small_match, upstream_ttft_s=5.50)
    assert est_small_miss.status == "miss_small"
    assert est_small_miss.cached_tokens == 0

    # Multimodal image overhead prevents 44-image warm hit from being misclassified as miss
    match_ds = pcache.PrefixMatch(candidate_tokens=90_000, matched_age_s=8.0, matched_messages=50)
    est_img = pcache.estimate_cached_tokens("deepseek-pro", 92_000, match_ds, upstream_ttft_s=4.5, image_count=44)
    assert est_img.status == "hit"
    assert est_img.cached_tokens == (90_000 // 64) * 64


def test_real_upstream_cached_tokens_never_overwritten(monkeypatch):
    """上游已提供真实 prompt_tokens_details.cached_tokens（如 qwen-instruct）时不得被模拟值覆盖。"""
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    long_sys = [{"role": "system", "content": "Shared instructions block. " * 200}]

    # Even if upstream reports real cached_tokens=128 on turn 1 or 0 on turn 2, preserve exact upstream value!
    responses = [
        _fake_sse_resp([
            {"choices": [{"delta": {"content": "one"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 1200, "completion_tokens": 1, "total_tokens": 1201,
                       "prompt_tokens_details": {"cached_tokens": 0}}},
        ]),
        _fake_sse_resp([
            {"choices": [{"delta": {"content": "two"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 1220, "completion_tokens": 1, "total_tokens": 1221,
                       "prompt_tokens_details": {"cached_tokens": 1024}}},
        ]),
    ]
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: responses.pop(0))

    ev1 = list(genai.iter_genai_stream("q1", long_sys, "qwen-instruct", 100, _DummyConfig()))
    ev2 = list(genai.iter_genai_stream("q2", long_sys, "qwen-instruct", 100, _DummyConfig()))
    assert ev1[-1]["upstream_usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert "simulated_cache" not in ev1[-1]
    assert ev2[-1]["upstream_usage"]["prompt_tokens_details"]["cached_tokens"] == 1024
    assert "simulated_cache" not in ev2[-1]


def test_end_to_end_simulated_cache_across_chat_anthropic_and_responses(monkeypatch):
    """端到端验证 Chat（流式+非流式）、Anthropic（流式+非流式）与 Responses 均正确呈现模拟缓存，并随 TTFT 区分命中/未命中。"""
    monkeypatch.setattr(genai.model_registry, "get_root_ai_type", lambda m, t: "xinference")
    monkeypatch.setattr(genai.model_registry, "get_model_info", lambda *a, **kw: None)

    # Control monotonic clock so we can inject exact upstream TTFT (fast hit vs slow miss)!
    fake_now = {"t": 1000.0}
    step_ttft = {"dt": 0.4}

    def fake_monotonic():
        return fake_now["t"]

    class TimedResp:
        status_code = 200
        text = ""
        headers = {}

        def iter_lines(self):
            fake_now["t"] += step_ttft["dt"]
            yield ("data: " + json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})).encode()
            yield b"data: [DONE]"

        def close(self):
            pass

    monkeypatch.setattr(genai.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(pcache.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(genai.requests, "post", lambda *a, **kw: TimedResp())

    # Large shared prefix (~25,000 tokens -> chatglm cold miss ~2.7s, warm hit ~0.6s, span ~2.1s >= 1.2s)
    big_sys = " ".join(f"rule_{i}_specification_detail_alpha_beta" for i in range(6000))
    app = create_app(
        AppConfig(token_manager=_DummyTokenManager(), port=0, api_key=None, debug=False, api_format="both")
    )
    client = app.test_client()

    # 1) Chat non-stream Turn 1 (cold): cached_tokens == 0
    step_ttft["dt"] = 2.8
    r1 = client.post("/v1/chat/completions", json={
        "model": "chatglm",
        "stream": False,
        "messages": [{"role": "system", "content": big_sys}, {"role": "user", "content": "turn 1"}],
    })
    assert r1.status_code == 200
    u1 = r1.get_json()["usage"]
    assert u1["prompt_tokens"] > 15_000
    assert u1["prompt_tokens_details"]["cached_tokens"] == 0

    # 2) Chat stream Turn 2 (fast warm TTFT = 0.6s): HIT!
    fake_now["t"] += 5.0
    step_ttft["dt"] = 0.6
    r2 = client.post("/v1/chat/completions", json={
        "model": "chatglm",
        "stream": True,
        "messages": [
            {"role": "system", "content": big_sys},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 2"},
        ],
    })
    assert r2.status_code == 200
    sse_objs = [
        json.loads(line[6:])
        for line in r2.get_data(as_text=True).splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    u2 = sse_objs[-1]["usage"]
    assert u2["prompt_tokens_details"]["cached_tokens"] > 15_000
    assert u2["prompt_tokens_details"]["cached_tokens"] % 64 == 0
    assert u2["prompt_tokens_details"]["cached_tokens"] < u2["prompt_tokens"]

    # 3) Chat non-stream Turn 3 (slow TTFT = 5.5s, cold worker miss!): MISS -> cached_tokens == 0!
    fake_now["t"] += 5.0
    step_ttft["dt"] = 5.5
    r3 = client.post("/v1/chat/completions", json={
        "model": "chatglm",
        "stream": False,
        "messages": [
            {"role": "system", "content": big_sys},
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 2"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 3"},
        ],
    })
    assert r3.status_code == 200
    assert r3.get_json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

    # 4) Anthropic non-stream Turn 4 (fast TTFT = 0.6s): cache_read_input_tokens > 0 & input_tokens = uncached!
    fake_now["t"] += 5.0
    step_ttft["dt"] = 0.6
    r4 = client.post("/v1/messages", json={
        "model": "chatglm",
        "max_tokens": 100,
        "stream": False,
        "system": big_sys,
        "messages": [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 4"},
        ],
    })
    assert r4.status_code == 200
    u4 = r4.get_json()["usage"]
    assert u4["cache_read_input_tokens"] > 15_000
    assert u4["input_tokens"] < u4["cache_read_input_tokens"]

    # 5) Responses stream Turn 5 (fast TTFT = 0.6s): input_tokens_details.cached_tokens > 0!
    fake_now["t"] += 5.0
    step_ttft["dt"] = 0.6
    resp_events = list(stream_genai_as_responses(
        [{"role": "system", "content": big_sys}, {"role": "user", "content": "turn 5"}],
        "chatglm", 100, _DummyConfig(),
    ))
    completed = [
        json.loads(line[6:])
        for chunk in resp_events
        for line in chunk.splitlines()
        if line.startswith("data: ")
    ][-1]["response"]
    assert completed["usage"]["input_tokens_details"]["cached_tokens"] > 15_000

    # 6) GENAI_SIMULATED_CACHE=0 disables simulated prompt_tokens_details cleanly
    monkeypatch.setenv("GENAI_SIMULATED_CACHE", "0")
    fake_now["t"] += 5.0
    step_ttft["dt"] = 0.6
    r6 = client.post("/v1/chat/completions", json={
        "model": "chatglm",
        "stream": False,
        "messages": [{"role": "system", "content": big_sys}, {"role": "user", "content": "turn 6"}],
    })
    assert "prompt_tokens_details" not in r6.get_json()["usage"]
