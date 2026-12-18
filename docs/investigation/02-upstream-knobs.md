# Upstream GenAI chat-start knob investigation (2026-12-18)

Scope: direct empirical probing of `POST https://genai.shanghaitech.edu.cn/htk/chat/start/chat`
with TechPie-login JWT (never printed, logged, or stored), without changing repo code.
Raw recorded results (65 requests): `02-upstream-knobs-raw.json` (no credentials).
Five additional diagnostic vision requests (not in raw JSON) are described inline below.

Baseline request shape followed `tools/context_probe.py`:
`chatInfo`, `messages`, `type:"3"`, `stream:true`, `aiType`, `aiSecType:"1"`, `promptTokens:0`,
`rootAiType`, `maxToken:300` (default 300; image tests also 200/300). All free-model requests used
fresh nonce probes. Total requests: 65 recorded + 5 diagnostic = 70; GPT-6.2-Sol was NOT called in
this run (0 Sol requests), per coordinator instruction.

## Model metadata (fresh from `/htk/ai/aiModel/list`)

| aiType | rootAiType | maxToken | enableDeepThink | thinkingField / type / value | payType |
|---|---|---:|---:|---|---|
| chatglm | xinference | 1048576 | 1 | `chat_template_kwargs` / json / `{"thinking": true, "reasoning_effort": "high"}` | FREE |
| deepseek-pro | xinference | 1048576 | 1 | `chat_template_kwargs` / json / `{"thinking": true, "reasoning_effort": "high"}` | FREE |
| Kimi-k3 | xinference | 1048576 | 1 | `chat_template_kwargs` / json / `{"thinking": true, "reasoning_effort": "high"}` | FREE |
| qwen-instruct | xinference | 524288 | 0 | (none) | FREE |
| GPT-6.2-Sol | azure | (none) | 1 | `reasoning_effort` / String / `high` | PAID |

All models report `status:"3"`.

## Conclusions (supported by observations)

1. **Reasoning enable/disable is a single top-level boolean `thinking` for DeepSeek and Kimi, and it works.**
   - `deepseek-pro`: `thinking:true` produced `reasoning_content` in 8/8 runs (34–129 chars; one run also had a
     slow 8.0 s start). `thinking:false` produced 0 reasoning in 2/2; omitting `thinking` produced 0 in 16/16.
   - `Kimi-k3`: `thinking:true` produced reasoning in 4/4 runs (121–331 chars); `thinking:false` produced 0 in 1/1.
   - `qwen-instruct` (metadata `enableDeepThink=0`): no `reasoning_content` in any of the 6 recorded requests
     (omitted / true / false / chat_template_kwargs); its per-chunk `usage` also always had
     `completion_tokens_details.reasoning_tokens = 0`. No working thinking toggle was observed.
   - `chatglm`: **observed direction is inverted relative to intuition**. Top-level `thinking:true` produced
     *short* reasoning (0–30 chars; 5/6 non-empty) while `thinking:false` produced *long* reasoning
     (74–567 chars; 6/6), and omission produced 86 chars. The 6 true vs 6 false samples separate cleanly
     except for one `true` run with 0. So `thinking` changes GLM output, but `true` corresponds to the
     concise/fast path in these samples. Mechanism (inverted flag vs. different backend field semantics)
     was not determined.

2. **No evidence of graduated reasoning effort control.** None of the following worked as an effort level:
   - top-level `reasoning_effort` alone (`minimal`/`low`/`high`/`xhigh`/`none`/`banana`) on deepseek-pro:
     all 6 runs had `reasoning_content=0`; content lengths varied only with prompts (48–201 chars).
   - top-level `reasoning_effort` alone on Kimi (`high`): 0 reasoning; on GLM (`high`) it did yield reasoning
     (166 chars), i.e. treated like a generic enable or ignored alongside the default.
   - `reasoning: {"effort": "low"}` alone on deepseek-pro: 0 reasoning.
   - `chat_template_kwargs: {"thinking": true, "reasoning_effort": "high"}` alone: deepseek 0 reasoning
     (2 runs), Kimi 0 reasoning, qwen 0 reasoning; GLM 190/756 reasoning (but GLM also reasons without it).
   - With `thinking:true` explicitly set, varying `reasoning_effort` over `low/high/xhigh/none` plus a
     no-effort repeat on deepseek-pro gave reasoning lengths 34, 78, 83, 92, 97, 102, 114 chars. These are
     non-monotonic and lie in the same spread as ordinary prompt-to-prompt and run-to-run variation
     (Kimi: low=122, high=161, repeat=121). `none` did not disable reasoning when `thinking:true`;
     `thinking:false` + `reasoning_effort:"high"` gave 0 reasoning, so the top-level boolean wins.
     `thinking:true` + `chat_template_kwargs:{"thinking":false}` still reasoned (114 chars) — top-level wins.
   - `enableDeepThink:true` and `enable_thinking:true` had no effect (deepseek: 0 reasoning, short answer).
   - Therefore: effort fields are **accepted and silently ignored** on these endpoints; only the boolean
     on/off is honored. This is consistent with docs saying the platform exposes only a switch, though the
     GLM inversion and Kimi/DeepSeek ignoring `chat_template_kwargs` were not previously documented.

3. **Image modality inputs work via top-level fields; no modality-disable control exists.**
   - `imageUrls: ["data:image/png;base64,..."]` works on deepseek-pro, chatglm, and qwen-instruct: all
     answered "Red" for a 48x48 white PNG with a red square (promptTokens rose from ~20–24 to 275/275/358,
     confirming image ingestion). qwen also showed `multimodal_tokens:null` but increased total prompt tokens.
   - `imageUrl` alone also works on deepseek-pro (same correct answer, 275 prompt tokens); sending both
     `imageUrl` and `imageUrls` is accepted; `width`/`height` are optional and not needed.
   - Multiple images via `imageUrls` work (deepseek-pro correctly described "red square" + "green circle"
     from two data URLs; 529 prompt tokens).
   - Image references in message history also work: a `messages[].content` array containing
     `{"type":"image_url","image_url":{"url":<dataURL>,"detail":"high"}}` was correctly read (deepseek-pro
     answered "Green" / "Blue" for distinct images), with or without the corresponding top-level field.
   - Flags tested that were **silently ignored** (HTTP 200, image still processed, no schema rejection):
     `modalities:["text"]`, `input_modalities:["text"]`, `enableImage:false`, `vision:false`, plus an
     arbitrary unknown top-level field `bogus_unknown_field_xyz`. There is no evidence of any field that
     disables image input or restricts input modalities.
   - Schema/type validation exists at the outer layer, however: `imageUrls:"not-a-list"` (string instead of
     array) and `thinking:"yes"` both returned **HTTP 200** with a non-SSE JSON line
     `{"success":false,"message":"系统内部错误，请联系管理员","code":500,"result":null,...}` and no SSE
     data. Unknown field names and invalid enum-like values (`reasoning_effort:"banana"`) were accepted
     without error, so validation is shallow (type-coercion failures only).
   - Caution on negative controls: asking a visual question with no image at all (`imageUrl`/`imageUrls`
     absent or empty) returned guesses "Blue"/"Red" (20–21 prompt tokens), so a single color word is not
     proof of image reading; distinct images/shapes and prompt-token deltas are the reliable signals.
   - In a separate 5-request vision diagnostic (green circle vs. blue rectangle, distinct prompts), deepseek
     correctly returned "Large solid bright green circle.", "A solid green circle.", "Green", and
     "Solid blue square on white." for the respective images; the no-image control guessed
     "Red square with blue circle." under a new prompt. This confirms genuine per-image conditioning
     rather than prompt cache.

4. **SSE response shape**: HTTP 200, `data:` lines parsed as JSON with top-level keys
   `choices, created, id, model, object, other`. `other` carries
   `{"totalTokens","promptTokens","completionTokens","answerGroupId"}` for xinference models.
   qwen-instruct streams per-token `usage` events and extra top-level keys (`prompt_text`,
   `prompt_token_ids`, `kv_transfer_params`, `system_fingerprint`); other models do not emit `usage`
   in SSE. Reasoning appears as `delta.reasoning_content`; plain `delta.reasoning` was never seen
   (0 chars in all requests). No request-level `error` fields were seen for accepted requests.

5. **GPT-6.2-Sol**: not called here. Coordinator-provided prior upstream observation: `thinking`
   true/false and `reasoning_effort` minimal..xhigh all returned identical simple answers with
   `reasoning_tokens=0`; treat its `thinkingField=reasoning_effort`/`value=high` metadata as unverified
   from this run. Registry shows `rootAiType=azure`, PAID, no maxToken.

## Caveats and stochasticity

- Probe prompts differed deliberately (distinct equations/nonces) to avoid cache; this confounds
  small reasoning-length differences, so effort-level conclusions rely on the complete absence of
  reasoning for effort-only requests and on the non-monotonic spread when combined with `thinking:true`.
- Reasoning length is only a proxy for effort; no quality/accuracy benchmark was attempted.
- `chatglm` shows high run-to-run variance and an apparent inverted `thinking` direction; a more
  controlled repeated-prompt study would be needed to explain it definitively.
- One identical visual question with and without empty image fields yielded different color guesses,
  indicating no deterministic response cache for those requests, but the platform may cache elsewhere
  (prior investigation noted a repeated identical request returning instantly).

## Appendix: recorded probe requests
| # | name | model | extras (abridged) | HTTP | promptTok | compTok | content chars | reasoning chars | finish / error |
|---|---|---|---|---|---:|---:|---:|---:|---|
| 1 | glm_base_true | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 89 | 150 | 30 | stop |
| 2 | glm_base_false | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 201 | 142 | 350 | stop |
| 3 | ds_base_true | deepseek-pro | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 91 | 77 | 129 | stop |
| 4 | ds_base_false | deepseek-pro | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 64 | 158 | 0 | stop |
| 5 | kimi_base_true | Kimi-k3 | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 159 | 85 | 331 | stop |
| 6 | kimi_base_false | Kimi-k3 | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 18 | 34 | 0 | stop |
| 7 | qwen_no_thinking | qwen-instruct | `{"imageUrl": "", "imageUrls": []}` | 200 | 33 | 59 | 110 | 0 | stop |
| 8 | qwen_thinking_true | qwen-instruct | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 33 | 87 | 214 | 0 | stop |
| 9 | qwen_thinking_false | qwen-instruct | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 33 | 75 | 188 | 0 | stop |
| 10 | ds_re_effort_minimal | deepseek-pro | `{"reasoning_effort": "minimal", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 42 | 80 | 0 | stop |
| 11 | ds_re_effort_low | deepseek-pro | `{"reasoning_effort": "low", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 34 | 63 | 0 | stop |
| 12 | ds_re_effort_high | deepseek-pro | `{"reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 22 | 48 | 0 | stop |
| 13 | ds_re_effort_xhigh | deepseek-pro | `{"reasoning_effort": "xhigh", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 44 | 106 | 0 | stop |
| 14 | ds_re_effort_none | deepseek-pro | `{"reasoning_effort": "none", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 22 | 47 | 0 | stop |
| 15 | ds_reasoning_obj_low | deepseek-pro | `{"reasoning": {"effort": "low"}, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 58 | 146 | 0 | stop |
| 16 | ds_chat_template_high | deepseek-pro | `{"chat_template_kwargs": {"thinking": true, "reasoning_effort": "high"}, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 75 | 201 | 0 | stop |
| 17 | ds_enableDeepThink | deepseek-pro | `{"enableDeepThink": true, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 17 | 29 | 0 | stop |
| 18 | ds_unknown_field | deepseek-pro | `{"bogus_unknown_field_xyz": 123, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 24 | 51 | 0 | stop |
| 19 | glm_re_effort_high | chatglm | `{"reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 20 | 85 | 55 | 166 | stop |
| 20 | glm_chat_template_false | chatglm | `{"chat_template_kwargs": {"thinking": false}, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 272 | 101 | 756 | stop |
| 21 | qwen_chat_template_high | qwen-instruct | `{"chat_template_kwargs": {"thinking": true, "reasoning_effort": "high"}, "imageUrl": "", "imageUrls": []}` | 200 | 34 | 83 | 155 | 0 | stop |
| 22 | glm_think_false_repeat | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 233 | 109 | 513 | stop |
| 23 | glm_think_true_repeat | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 20 | 54 | 78 | 22 | stop |
| 24 | img_urls_deepseek-pro | deepseek-pro | `{"imageUrl": "", "imageUrls": ["<dataURL:210>"]}` | 200 | 275 | 1 | 3 | 0 | stop |
| 25 | img_urls_chatglm | chatglm | `{"imageUrl": "", "imageUrls": ["<dataURL:210>"]}` | 200 | 275 | 38 | 3 | 130 | stop |
| 26 | img_urls_qwen-instruct | qwen-instruct | `{"imageUrl": "", "imageUrls": ["<dataURL:210>"]}` | 200 | 358 | 2 | 4 | 0 | stop |
| 27 | img_url_only_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": []}` | 200 | 275 | 1 | 3 | 0 | stop |
| 28 | img_both_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>"]}` | 200 | 275 | 1 | 3 | 0 | stop |
| 29 | img_wh_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>"], "width": 48, "height": 48}` | 200 | 275 | 1 | 3 | 0 | stop |
| 30 | img_none_ds | deepseek-pro | `{}` | 200 | 20 | 1 | 4 | 0 | stop |
| 31 | img_modalities_text_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>"], "modalities": ["text"]}` | 200 | 275 | 1 | 3 | 0 | stop |
| 32 | img_input_modalities_text_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>"], "input_modalities": ["text"]}` | 200 | 275 | 1 | 3 | 0 | stop |
| 33 | img_disable_flag_ds | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>"], "enableImage": false, "vision": false}` | 200 | 275 | 1 | 3 | 0 | stop |
| 34 | img_bad_type_ds | deepseek-pro | `{"imageUrl": "", "imageUrls": "not-a-list", "prompt": "hi"}` | 200 | - | - | 0 | 0 | SSE success:false body: {"success":false,"message":"系统内部错误，请联系管理员","code":500,"result":null,"timestamp": |
| 35 | img_empty_ds | deepseek-pro | `{"imageUrl": "", "imageUrls": []}` | 200 | 20 | 1 | 3 | 0 | stop |
| 36 | ds_think_true_effort_low | deepseek-pro | `{"thinking": true, "reasoning_effort": "low", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 22 | 6 | 34 | stop |
| 37 | ds_think_true_effort_high | deepseek-pro | `{"thinking": true, "reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 33 | 2 | 78 | stop |
| 38 | ds_think_true_effort_xhigh | deepseek-pro | `{"thinking": true, "reasoning_effort": "xhigh", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 32 | 6 | 83 | stop |
| 39 | ds_think_true_effort_none | deepseek-pro | `{"thinking": true, "reasoning_effort": "none", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 44 | 5 | 92 | stop |
| 40 | ds_think_true_repeat | deepseek-pro | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 23 | 38 | 6 | 97 | stop |
| 41 | ds_think_string_true | deepseek-pro | `{"thinking": "true", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 32 | 5 | 84 | stop |
| 42 | ds_enable_thinking | deepseek-pro | `{"enable_thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 23 | 1 | 1 | 0 | stop |
| 43 | kimi_think_true_effort_low | Kimi-k3 | `{"thinking": true, "reasoning_effort": "low", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 51 | 6 | 122 | stop |
| 44 | kimi_think_true_effort_high | Kimi-k3 | `{"thinking": true, "reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 23 | 65 | 10 | 161 | stop |
| 45 | kimi_think_true_repeat | Kimi-k3 | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 23 | 53 | 5 | 121 | stop |
| 46 | glm_think_true_hard | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 33 | 114 | 270 | 22 | stop |
| 47 | glm_think_false_hard | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 33 | 243 | 141 | 567 | stop |
| 48 | glm_think_true_hard2 | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 48 | 52 | 16 | stop |
| 49 | glm_think_false_hard2 | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 64 | 5 | 185 | stop |
| 50 | glm_no_think_field_control | chatglm | `{"imageUrl": "", "imageUrls": []}` | 200 | 22 | 38 | 5 | 86 | stop |
| 51 | ds_two_images | deepseek-pro | `{"imageUrl": "<dataURL:210>", "imageUrls": ["<dataURL:210>", "<dataURL:346>"]}` | 200 | 529 | 24 | 92 | 0 | stop |
| 52 | ds_history_img | deepseek-pro | `{"imageUrl": "", "imageUrls": []}` | 200 | 279 | 1 | 5 | 0 | stop |
| 53 | ds_curr_in_messages | deepseek-pro | `{"imageUrl": "", "imageUrls": []}` | 200 | 279 | 1 | 4 | 0 | stop |
| 54 | ds_effort_banana | deepseek-pro | `{"thinking": true, "reasoning_effort": "banana", "imageUrl": "", "imageUrls": []}` | 200 | 22 | 46 | 6 | 102 | stop |
| 55 | ds_thinking_weird | deepseek-pro | `{"thinking": "yes", "imageUrl": "", "imageUrls": []}` | 200 | - | - | 0 | 0 | SSE success:false body: {"success":false,"message":"系统内部错误，请联系管理员","code":500,"result":null,"timestamp": |
| 56 | kimi_chat_template_false | Kimi-k3 | `{"chat_template_kwargs": {"thinking": false}, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 13 | 23 | 0 | stop |
| 57 | glm_t_true_1 | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 45 | 40 | 22 | stop |
| 58 | glm_t_true_2 | chatglm | `{"thinking": true, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 4 | 5 | 0 | stop |
| 59 | glm_t_false_1 | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 65 | 5 | 193 | stop |
| 60 | glm_t_false_2 | chatglm | `{"thinking": false, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 40 | 5 | 74 | stop |
| 61 | glm_ctk_true_only | chatglm | `{"chat_template_kwargs": {"thinking": true, "reasoning_effort": "high"}, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 65 | 5 | 190 | stop |
| 62 | kimi_ctk_true_only | Kimi-k3 | `{"chat_template_kwargs": {"thinking": true, "reasoning_effort": "high"}, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 25 | 59 | 0 | stop |
| 63 | kimi_effort_only | Kimi-k3 | `{"reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 22 | 1 | 1 | 0 | stop |
| 64 | ds_think_true_ctk_false | deepseek-pro | `{"thinking": true, "chat_template_kwargs": {"thinking": false}, "imageUrl": "", "imageUrls": []}` | 200 | 22 | 48 | 6 | 114 | stop |
| 65 | ds_think_false_re_high | deepseek-pro | `{"thinking": false, "reasoning_effort": "high", "imageUrl": "", "imageUrls": []}` | 200 | 22 | 10 | 17 | 0 | stop |
