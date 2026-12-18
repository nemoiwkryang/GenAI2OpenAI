# Needle-in-a-Haystack Context Length Test (No Tools Prompt)

- Generated: 2026-12-18 12:15:13 UTC
- Upstream: `https://genai.shanghaitech.edu.cn/htk/chat/start/chat` (direct, not through local 31100 proxy)
- Auth: TechPie CAS login via repo `TokenManager('techpie')`; JWT never logged or stored.
- Protocol: `chatInfo` = final question; `messages` = filler conversation history with one unique needle sentence; `type=3`, `stream=true`, `aiSecType=1`, `rootAiType` from model registry, `promptTokens=0`; **no `tools`, no tool prompt/template, no system message**.
- Per-request limits: timeout=300s, maxToken=1024 (upstream-reported usage is authoritative).
- Question asked: `Earlier in our conversation, a secret project codename was mentioned. What is the secret project codename? Reply with only the codename and nothing else.`

## Per-model summary

| Model | Advertised maxToken | Tested | PASS / FAIL / OVER_LIMIT / ERROR | Highest PASS target | Highest PASS actual prompt tokens | Explicit limit in error | Notes |
|---|---:|---:|---|---:|---:|---:|---|
| chatglm | 1,048,576 | 13 | 12 / 0 / 1 / 0 | 1,000,000 | 999,827 | 1,048,576 | slow: PASS latency 1.8-134.4s (consistently slow, upstream likely overloaded) |
| qwen-instruct | 524,288 | 12 | 11 / 0 / 1 / 0 | 524,288 | 523,757 | 524,288 | slow: PASS latency 1.0-31.9s |
| deepseek-pro | 1,048,576 | 13 | 12 / 0 / 1 / 0 | 1,000,000 | 999,825 | 1,048,576 | slow: PASS latency 0.9-76.9s |
| Kimi-k3 | 1,048,576 | 9 | 6 / 0 / 3 / 0 | 185,000 | 184,917 | 185,978 | error-reported max 185,978 tokens is far below registry maxToken 1,048,576; slow: PASS latency 13.8-136.8s (consistently slow, upstream likely overloaded) |

## Detailed results

| Model | Target tokens | Actual tokens (prompt / total) | Needle pos | Verdict | Elapsed (s) | Response snippet |
|---|---:|---:|---:|---|---:|---|
| chatglm | 16,384 | 17,821 / 17,915 | 10% | PASS | 2.18 | VIOLET-ORCHID-7852 |
| chatglm | 16,384 | 16,372 / 16,447 | 50% | PASS | 1.83 | CRIMSON-FALCON-4580 |
| chatglm | 16,384 | 16,400 / 16,477 | 90% | PASS | 2.02 | SCARLET-MERIDIAN-3189 |
| chatglm | 65,536 | 65,427 / 65,510 | 10% | PASS | 5.98 | VIOLET-WILLOW-8381 |
| chatglm | 65,536 | 65,477 / 65,617 | 50% | PASS | 6.6 | RED-FALCON-2469 |
| chatglm | 65,536 | 65,475 / 65,551 | 90% | PASS | 6.05 | TEAL-SPARROW-6246 |
| chatglm | 131,072 | 131,014 / 131,118 | 10% | PASS | 11.86 | TEAL-ORCHID-1541 |
| chatglm | 131,072 | 130,993 / 131,090 | 50% | PASS | 12.47 | BRONZE-EMBER-3846 |
| chatglm | 131,072 | 130,999 / 131,084 | 90% | PASS | 11.64 | IVORY-LANTERN-5786 |
| chatglm | 262,144 | 262,071 / 262,287 | 50% | PASS | 25.24 | SCARLET-CIPHER-7810 |
| chatglm | 524,288 | 524,121 / 524,205 | 50% | PASS | 60.15 | BRONZE-WILLOW-7165 |
| chatglm | 1,000,000 | 999,827 / 1,000,038 | 50% | PASS | 134.44 | IRON-OBSIDIAN-6684 |
| chatglm | 1,100,000 | - / - | 50% | OVER_LIMIT (litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceed) | 5.25 | ERR: litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: Hosted_vllmException - ... |
| qwen-instruct | 16,384 | 17,885 / 17,896 | 10% | PASS | 1.05 | GOLD-FALCON-9853 |
| qwen-instruct | 16,384 | 16,403 / 16,415 | 50% | PASS | 1.09 | CRIMSON-COMPASS-1385 |
| qwen-instruct | 16,384 | 16,385 / 16,398 | 90% | PASS | 0.97 | CRIMSON-OBSIDIAN-1042 |
| qwen-instruct | 65,536 | 65,250 / 65,262 | 10% | PASS | 3.44 | AMBER-THISTLE-2206 |
| qwen-instruct | 65,536 | 65,446 / 65,458 | 50% | PASS | 3.44 | ONYX-SPARROW-2825 |
| qwen-instruct | 65,536 | 65,465 / 65,477 | 90% | PASS | 3.46 | SILVER-COMPASS-2316 |
| qwen-instruct | 131,072 | 130,797 / 130,808 | 10% | PASS | 6.9 | SCARLET-EMBER-7323 |
| qwen-instruct | 131,072 | 130,881 / 130,894 | 50% | PASS | 6.88 | VIOLET-SPARROW-6386 |
| qwen-instruct | 131,072 | 130,916 / 130,926 | 90% | PASS | 6.92 | IRON-WILLOW-2495 |
| qwen-instruct | 262,144 | 261,718 / 261,729 | 50% | PASS | 14.55 | ONYX-FALCON-3388 |
| qwen-instruct | 524,288 | 523,757 / 523,770 | 50% | PASS | 31.89 | SCARLET-ORCHID-2251 |
| qwen-instruct | 600,000 | - / - | 50% | OVER_LIMIT (This model's maximum context length is 524288 tokens. However, your prompt conta) | 2.6 | ERR: This model's maximum context length is 524288 tokens. However, your prompt contains at least 524289 input tokens... |
| deepseek-pro | 16,384 | 17,814 / 17,822 | 10% | PASS | 0.94 | GOLD-HARBOR-3128 |
| deepseek-pro | 16,384 | 16,382 / 16,389 | 50% | PASS | 1.7 | ONYX-CIPHER-2198 |
| deepseek-pro | 16,384 | 16,387 / 16,396 | 90% | PASS | 0.88 | CORAL-OBSIDIAN-4686 |
| deepseek-pro | 65,536 | 65,421 / 65,427 | 10% | PASS | 3.88 | IRON-CASCADE-9013 |
| deepseek-pro | 65,536 | 65,515 / 65,524 | 50% | PASS | 3.3 | TEAL-QUARTZ-7430 |
| deepseek-pro | 65,536 | 65,509 / 65,517 | 90% | PASS | 2.81 | JADE-COMPASS-8120 |
| deepseek-pro | 131,072 | 131,026 / 131,035 | 10% | PASS | 5.72 | ONYX-QUARTZ-8466 |
| deepseek-pro | 131,072 | 131,047 / 131,055 | 50% | PASS | 5.99 | BLUE-MERIDIAN-8960 |
| deepseek-pro | 131,072 | 130,995 / 131,005 | 90% | PASS | 5.72 | CRIMSON-THISTLE-1299 |
| deepseek-pro | 262,144 | 262,058 / 262,068 | 50% | PASS | 12.48 | SILVER-BEACON-3811 |
| deepseek-pro | 524,288 | 524,130 / 524,137 | 50% | PASS | 30.75 | ONYX-CASCADE-7151 |
| deepseek-pro | 1,000,000 | 999,825 / 999,833 | 50% | PASS | 76.91 | AMBER-FALCON-3679 |
| deepseek-pro | 1,100,000 | - / - | 50% | OVER_LIMIT (litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceed) | 5.81 | ERR: litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: Hosted_vllmException - ... |
| Kimi-k3 | 16,384 | 17,815 / 17,823 | 50% | PASS | 13.76 | IRON-QUARTZ-4590 |
| Kimi-k3 | 65,536 | 65,457 / 65,466 | 10% | PASS | 48.67 | ONYX-MERIDIAN-7674 |
| Kimi-k3 | 65,536 | 65,504 / 65,511 | 50% | PASS | 48.92 | CORAL-CIPHER-3273 |
| Kimi-k3 | 65,536 | 65,549 / 65,558 | 90% | PASS | 49.11 | COBALT-WILLOW-1055 |
| Kimi-k3 | 131,072 | 131,018 / 131,027 | 50% | PASS | 96.9 | ONYX-OBSIDIAN-7923 |
| Kimi-k3 | 185,000 | 184,917 / 184,924 | 50% | PASS | 136.85 | RED-HARBOR-4369 |
| Kimi-k3 | 262,144 | - / - | 50% | OVER_LIMIT (litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","mess) | 2.02 | ERR: litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","message":"Input length (262346 token... |
| Kimi-k3 | 524,288 | - / - | 50% | OVER_LIMIT (litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","mess) | 2.82 | ERR: litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","message":"Input length (524393 token... |
| Kimi-k3 | 1,000,000 | - / - | 50% | OVER_LIMIT (litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","mess) | 4.41 | ERR: litellm.BadRequestError: Hosted_vllmException - {"error":{"object":"error","message":"Input length (999806 token... |

## Method notes

- Filler history is benign pseudo-random English prose freshly generated per request; the unique codename (`COLOR-NOUN-NNNN`, newly randomized each request) is embedded in one sentence at the requested word offset. No tools, tool definitions, tool prompt, or system message are sent.
- PASS requires the exact codename to appear in the final `content` (case-insensitive); codename only in `reasoning_content` is FAIL.
- Target tokens are desired reported prompt tokens. Word counts are scaled by an observed prompt-tokens-per-word ratio, so actual reported tokens may differ slightly; the 'Actual tokens' column uses upstream `other.promptTokens` / `other.totalTokens` when present.
- Requests run strictly sequentially per model. Rate-limit / worker-unavailable responses are retried at most once after a short sleep; a model with repeated consecutive transport/upstream errors has its remaining cases skipped and noted.
- Distinct fresh codenames are used across requests to avoid platform cache hits.
- No repo source was modified.

