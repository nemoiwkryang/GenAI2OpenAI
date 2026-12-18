# 04 — Tool Calling Stability Analysis & Fixes (GLM / Qwen / DeepSeek / GPT-6.2-Sol)

Repo: `/home/nemoiwkryang/.gemini/antigravity/scratch/shanghaitech-genai2api`
Date: 2026-12-18

## 1. 日志与基准观察

从 `genai2api.log`（2647 行）与 `cs101-opencode-bench/proxy.log`、`progress.log`、`results.json` 统计：

| 指标 | chatglm | deepseek-pro | qwen-instruct | 说明 |
|---|---:|---:|---:|---|
| 空回复/前言重试次数 (`produced no content / short preamble`) | 13 + 1 preamble | 126 | 0 | deepseek-pro 是主要不稳定源 |
| 6 次重试后仍空（`returned empty content`） | 0 | 8 | 0 | 旧逻辑把空结果静默当 stop 返回 |
| `Tool tag detected but parsing failed` | 6 | 0 | 0 | chatglm 在 03:33–03:35 连续出现 |
| `Skipping disallowed bare-json ... name=chatglm-local` | 1 | 0 | 0 | 模型在正文中伪造本地工具名 |
| `Rate limited` | 3 | 0 | 0 | 限流重试生效 |
| 上游 300s 读超时 | 6 次 | - | - | 含 GPT-6.2-Sol 03:46 一次 |
| benchmark 成功产出 summary.md | 最近一次成功 | 最近一次成功（前几次 0 工具失败） | 多数成功，但曾 3 次 0 工具 | OpenCode 调用会因一次空回复/格式失败直接结束 |

关键失败模式：
- `deepseek-pro` 在带大量工具历史（messages 5→15）时，常只返回 `reasoning_content`（如 `reasoning_chars=14584`）而不发正文；旧 `pending_content` 重试提醒反复追加相同提醒，平台缓存命中率高，6 次仍失败。
- `chatglm` 在 messages 61–67 的长上下文中出现 `Tool tag detected but parsing failed`：模型输出了一段 `{"name":"chatglm-local",...}` 或畸形工具标签，解析器未识别成合法调用，最终把原始标记当正文发给 OpenCode，后者立即结束。
- `qwen-instruct` 之前走 `<invoke>`，一度多次 0 tool 直接结束；最近一次切到 action 类似流程后 17.6s 成功（5 tools）。
- `GPT-6.2-Sol`：日志只有 3 条 Chat 请求（03:46），`model=GPT-6.2-Sol stream=False/True tools=True messages=2`，耗时 0.00s 建连后流式请求在 03:46:57 因上游 300s 读超时失败。仓库无 `GPT-6.2-Sol` 专门分支；`select_tool_protocol` 对未列出模型默认返回 `xml`（`tools/prompts.py:93`），即 GPT-6.2-Sol 当前走 `<fn_call>` XML + 完整工具 JSON schema，没有使用 `reasoning_effort` 特化的上游字段（目前只发送 `thinking: true`，见 `provider/features.py:47-55`，`GENAI_WEB_CAPABILITIES.md:123` 记录 GPT 系模型 `thinkingField=reasoning_effort`，`rootAiType` 由平台模型列表动态获取；`02-upstream-knobs-raw.json` 显示 xinference 模型的 `reasoning_effort` 额外字段被平台忽略，不是可靠通道）。GPT 系列额度有限且重，建议低请求验证：1 次非流式 action 协议短 prompt（1 个工具）确认是否返回 ```action，再 1 次流式确认无 XML 泄漏。

## 2. 本轮已实施的改动（均在 repo 内）

### 2.1 新 `action` 协议：```action Markdown 围栏 + JSON
文件：`tools/prompts.py`, `tools/parsing.py`, `provider/genai.py`, `api/chat.py`, `provider/anthropic.py`, `provider/responses.py`, `.env.example`, `README.md`

- 新增 `ACTION_TOOL_SYSTEM_PROMPT` 与 `format_action_tool_examples` / `build_action_few_shot`（`tools/prompts.py:285,302`）。
- `select_tool_protocol` 支持 `action|json|invoke|xml|auto`；默认 `GENAI_ACTION_TOOL_MODELS=chatglm,deepseek-pro,qwen-instruct`，`GENAI_JSON_TOOL_MODELS=`、`GENAI_INVOKE_TOOL_MODELS=` 默认空，因此三模型自动走 ```action；`Kimi-k3`、`GPT-*.SoL` 等未列出模型仍保持 `xml` 兼容（`tools/prompts.py:93-126`）。
- `inject_tool_prompt(..., protocol="action")` 输出紧凑工具签名 + action 协议说明 + 伪历史 few-shot（system 之后依次插入 1 条 user 请求、1 条 assistant ```action 块、1 条 user 结果、1 条 assistant 简短收尾）。后续 system 消息不再重复追加 tool_prompt；只有第一条 system 被注入（`tools/prompts.py:545-655`）。
- 旧 `json` / `invoke` / `xml` 协议仍可通过 env 使用；工具结果用中性措辞 `Step result for step_id=...`（action/json/invoke），xml 仍保留 `<fn_result>` 兼容旧测试。
- 解析器新增 ```action 围栏提取（`tools/parsing.py:967-1055`）：
  - 支持多个 fenced 块与混合正文，保留文本 clean-up（去除围栏、折叠由删除块产生的空行）；
  - 流式检测 `find_tool_call_open` 识别 ```action（大小写不敏感，`tools/parsing.py:119-145`），`tool_call_prefix_len` 回退 hold-back 识别部分围栏前缀（如 ```act）防止泄漏；
  - 向后兼容旧 bare `{"call":...}`、`<invoke>`、`<fn_call>`、Kimi/DSML、裸 JSON、函数式语法；
  - `tool_schemas` 可选参数按 JSON Schema 还原 `integer/number/boolean/object/array` 类型（`tools/parsing.py:1249-1365`），移除了 `<invoke>` 中原有的 9 个硬编码键猜测（现在仅保留字符串值，类型交给 schema）。
- API 层：`api/chat.py` 构造 `tool_schemas` 并透传；`provider/anthropic.py` 与 `provider/responses.py` 的流式提取调用保持兼容（`extract_tool_calls` 签名向后兼容）。

### 2.2 重试与空回复逻辑修复
文件：`provider/genai.py`

- 每次重试重新生成 nonce：`iter_genai_stream` 在 `empty_attempt > 0` 时若传入 `protocol` 会调用 `build_tool_retry_reminder(protocol, attempt=empty_attempt)`；API/provider 传入的 `tool_retry_reminder` 也按每次 attempt 生成（`provider/genai.py:212-230, 630`）。第 2 次重试起提醒明确要求 "```action block, no special tags and no prose prefix"（`tools/prompts.py:148-200`）。
- 重试耗尽不再静默返回空：显式记录 `still produced ... after N retries; emitting buffered response`，把 `pending_content` 及已完成内容冲刷给上层（`provider/genai.py:405-441`）。保留 `finish_reason == "length"` / `truncated` 不重试的既有保护。
- 真实 `finish_reason` 仍区分 `tool_calls`（由上层解析成功时设置）与 `stop`；`_looks_like_tool_preamble` 仍只对短前言生效，避免误伤正常短回答。

### 2.3 Prompt de-tool-ify 与多 system 修复
文件：`tools/prompts.py`

- action/json/invoke 的 system prompt 使用 neutral 文案（"operations"、"output format"）；retry 统一用 `Output format retry`，choice 用 `action_policy=required/single`，结果标记 `Step result for step_id=`；xml 保留旧 `<fn_call>` reminder 以兼容既有测试和 Kimi 原生路径。
- 修复 `inject_tool_prompt` 对多条 system 消息重复追加 tool_prompt/final_reminder 的问题：仅第一条 system 注入协议，其余 system 原样保留；few-shot 在第一条 system 之后、遇到首个非 system 消息前插入。

### 2.4 测试与文档
- 新增/更新 `tests/test_json_protocol_unit.py`：action 围栏多块/混合正文、流式 hold-back 与不泄漏、Anthropic 流式 action 解析、few-shot 与多 system、schema 类型还原、retry nonce 每次变化且第 2 次含特殊标签提示。
- 更新 `README.md` 与 `.env.example` 说明 action 默认协议与新 env。
- 测试结果：`.venv/bin/pytest -q` → **88 passed**（修改前基线 80 passed）。

## 3. 用户建议逐条评估

1. **```action Markdown 围栏替代裸 JSON/`<invoke>`**：采纳，已实现并设为默认。优点：首 token 落在普通 Markdown 分布，减少触发模型原生工具特殊 token 的概率；围栏边界明确，解析器可精确定位且正文中普通 JSON 不易误判（仅旧 bare JSON 兜底仍保留）。风险：部分模型可能在 fence 内写 `json` 而非 `action`，解析器仍兜底扫描 `{"call":...}` / `<invoke>`，但若模型输出 ```json 包裸 `{"call":...}` 也能由 `_extract_json_action_calls` 处理。
2. **伪历史 few-shot 替代反复 MUST/FINAL REMINDER**：采纳，已对 action 协议在 system 后插入 4 条伪消息；保留紧凑签名。风险：OpenCode 等客户端本身已有长历史，few-shot 会增加约 60–100 token；已在 `build_action_few_shot` 只选 1 个工具示例，成本可控。
3. **去工具化措辞 + 每次重试刷新 nonce + 第 2 次明确 ```action**：部分采纳。action/json/invoke 文案已 neutral 化，nonce 每次重试重新生成，第 2 次含明确 `special tags` 提示；`xml` 旧提醒保留 `<fn_call>` 以兼容 Kimi/旧测试（若未来全面去工具化可再改，但会破坏 Kimi 兼容）。风险：Kimi-k3 原生 DSML 仍依赖旧 reminder，保留它更稳妥。
4. **统一 Qwen 到 ```action + JSON；移除硬编码类型猜测**：采纳。`GENAI_INVOKE_TOOL_MODELS` 默认改为空，`qwen-instruct` 归入 action 默认列表；`extract_tool_calls` 新增 `tool_schemas` 按 schema 还原类型，`<invoke>` 不再按 9 个键名硬编码强转（但仍保留 `<invoke>` 语法解析作为旧模型/兼容路径）。风险：若外部环境仍设置 `GENAI_INVOKE_TOOL_MODELS=qwen-instruct` 会覆盖 auto 行为（env 优先级设计使然），需要文档提示。
5. **修复多条 system 消息重复注入**：采纳并实现（仅第一条 system 注入，后续原样保留），补充单测。风险：若客户端的工具协议依赖最后一条 system 优先级，当前实现以第一条为准；按常见 OpenAI 客户端顺序 system 在最前，已符合预期。

## 4. 剩余风险与后续建议（按优先级）

1. **P0 真正解析失败后的事件语义**：当前 `stream_genai_response_with_tools` 在 `tool_detected` 但 `extract_tool_calls` 失败时把 `remaining` 原文当 `content` 发出（`provider/genai.py:698-701`），OpenCode 会收到带 ````action` 原文的文本并结束，导致 benchmark 0 工具失败。建议：解析失败时返回结构化错误事件（或至少重试一次，把畸形片段摘要加入 retry reminder），不要伪装成普通正文成功。这需要 API 适配层确认错误事件不会打断 SSE 客户端。
2. **P1 deepseek-pro 空回复重试仍可能耗尽**：日志中 deepseek-pro 126 次空重试、8 次耗尽；当前每次重试仅追加提醒，但上游在 `thinking=true` 下可能持续只发 reasoning 不发 content。建议对 `received_reasoning and not received_content` 的首次重试显式在 `chatInfo` 追加 "仅输出 ```action 块，不要在正文输出思维链"；同时考虑对 deepseek-pro 关闭 `thinking` 的 fallback 策略（可通过 `GENAI_EMPTY_TOOL_RETRIES` 外部调参，但自动降级需单独实验）。
3. **P1 工具历史格式统一**：`provider/anthropic.py` / `provider/responses.py` 历史中的旧 `tool_use` / `function_call` 被硬编码为 `<fn_call>`（`provider/anthropic.py:209-212`, `provider/responses.py:156-173`），而当前 action 协议下模型应看到 ```action 历史示例以保持一致性；这可能导致长会话中模型从历史回退到 `<fn_call>`，解析器虽兼容但会增加 token/不稳定。建议在 `inject_tool_prompt` 中根据 `protocol` 重写历史消息（action 时把 assistant tool_calls 统一渲染成 ```action），当前 `inject_tool_prompt` 已支持按 protocol 渲染 tool_calls，但 Anthropic/Responses 入口此前已经转成文本，需在入口层避免预先硬编码格式。
4. **P2 工具定义和 maxToken**：`format_compact_tool_signatures` 截断 description 240 字符，可能丢失必需参数说明；对复杂工具（如 `apply_patch`）建议保留关键首句完整，后续可实验。
5. **P2 GPT-6.2-Sol 路径**：当前无专门协议/thinking 路径；建议保持 `xml` 默认或显式为 GPT 枚举设置 `action` 并通过 `GENAI_ACTION_TOOL_MODELS=GPT-6.2-Sol` 低请求验证；发送 `thinking=true` 时平台可能通过 `reasoning_effort` 配置生效（网页配置字段），但 `02-upstream-knobs-raw.json` 显示任意顶层 `reasoning_effort` 被忽略，因此不要伪造 effort 值。Sol 请求超时 300s 是当前流式读超时，建议对 Sol 使用非流式短测试并在上层确认 `rootAiType=azure`（从 `/v1/models` 动态取）是否与 xinference 请求 schema 有差异。

## 5. 小规模非 OpenCode 验证计划（不耗大量二维码/GPT 配额）

1. 本地单元测试：`.venv/bin/pytest -q`（已 88 passed）。
2. 本地 mock 流式验证：无需真实上游，已由 `tests/test_json_protocol_unit.py` 的 `_FakeResp` 覆盖（```action 多块、流式拆 token、hold-back、retry nonce 变化、schema 类型）。
3. 若允许 1–2 次真实上游请求（非 OpenCode）：用 `curl` 向本地 proxy `/v1/chat/completions` 发 `model=chatglm`/`qwen-instruct`，`tools` 仅保留 1 个 `read`/`shell`，`stream=false`，`max_tokens=128`，检查响应 `message.tool_calls[0].function.name` 且 content 无 ```action 泄漏；再发一次 `stream=true` 验证 SSE 增量。DeepSeek 同理先 1 次 `thinking=false` 短请求观察。
4. GPT-6.2-Sol 仅在配额允许时做 1 次短非流式单工具请求；推荐把 `GENAI_ACTION_TOOL_MODELS=GPT-6.2-Sol` 显式打开后用短 prompt 验证，不要批量跑。

## 6. 关键文件/行号索引

- `tools/prompts.py`: 协议选择 `select_tool_protocol` L93；工具签名/示例 `format_action_tool_examples` L285；伪历史 `build_action_few_shot` L302；retry `build_tool_retry_reminder` L148；主注入 `inject_tool_prompt` L545。
- `tools/parsing.py`: action 检测 `find_tool_call_open` L119、`tool_call_prefix_len` L197；action payload `_parse_action_payload` L967；fenced 提取 `_extract_action_fenced_calls` L1000；schema coercion `_coerce_by_schema` L1249；入口 `extract_tool_calls` L1365。
- `provider/genai.py`: `iter_genai_stream` L172（重试 nonce L212-230，耗尽处理 L405-441）；`stream_genai_response_with_tools` L583；`collect_genai_response` L485。
- `api/chat.py`: `tool_schemas` 构造与透传（约 L47-117）。
- `provider/anthropic.py`: action 流式入口与 tool 提取 L560-645；历史工具调用硬编码 L205-215。
- `provider/responses.py`: `stream_genai_as_responses` L266+；历史硬编码 L156-185。
- 日志：`/home/nemoiwkryang/.gemini/antigravity/scratch/shanghaitech-genai2api/genai2api.log`；benchmark 日志 `/home/nemoiwkryang/.gemini/antigravity/scratch/cs101-opencode-bench/proxy.log`、`progress.log`、`results.json`。

---

## 7. 增补：GPT-6.2-Sol / Azure 优化整合（基于 06-sol-optimization.md）

已将 Sol 调查建议与前一阶段 action/few-shot 改动合并到同一工作树，均未触碰 31100 端口，未运行 OpenCode benchmark。

### 7.1 代码改动

- `config.py`：
  - `ModelInfo` 新增 `thinking_field`、`thinking_field_type`、`thinking_field_value`、`pay_type`（均带默认值，兼容旧构造），以及 `is_paid` / `is_azure` 只读属性；
  - `ModelRegistry.fetch` 保存 `thinkingField`、`thinkingFieldType`、`thinkingFieldValue`、`payType`；
  - 新增 `get_model_info(model, token=None, refresh=False)`，默认只读缓存（不触发额外 `/aiModel/list` 请求）。
- `provider/features.py`：
  - `request_options(body, api_format, model=None, model_info=None)` 区分 Azure/reasoning_effort 模型与 xinference/free 模型；
  - Azure/GPT 模型（`root_ai_type == "azure"` 或 `thinking_field == "reasoning_effort"`）不再发布尔 `thinking`，改为顶层 `reasoning_effort`：chat 的 `reasoning_effort` 直接映射，`xhigh -> high`、`none -> minimal`；Anthropic `thinking.enabled/adaptive` → 模型 `thinking_field_value`（默认 `high`），`disabled` → `minimal`；Responses `reasoning.effort` 同样映射；显式布尔 `thinking: true/false` → `thinking_field_value` / `minimal`；日志改为 "reasoning_effort=... 直接透传（模型 thinkingField=...）"；
  - xinference/free 模型（chatglm/deepseek-pro/Kimi/qwen）完全保留原有布尔 `thinking` 行为；
  - `prepare_request` 传入 `model` 与缓存 `model_info`，并记录 `reasoning_effort` 字段。
- `tools/prompts.py`：
  - `select_tool_protocol(model, root_ai_type=None, model_info=None)` 在 auto 模式下对 azure/GPT-6 系模型返回 `action`；env `GENAI_TOOL_PROTOCOL` 仍最高优先级；元数据未加载时仅对 `gpt-6*` 兜底，旧 `GPT-5.5` 保持 `xml`；
  - 所有调用点（`api/chat.py`, `api/responses.py`, `provider/anthropic.py`, `provider/responses.py`）传入模型元数据/root。
- `provider/genai.py`：
  - PAID/Azure 识别：`ModelInfo.is_paid` 或 `is_azure`，或未知元数据时的 `gpt-6*` 名称兜底；
  - 新增 `GENAI_PAID_EMPTY_TOOL_RETRIES`（默认 1）与 `GENAI_PAID_RATE_LIMIT_RETRIES`（默认 1）；PAID 请求硬性总上游请求上限为 `1 + paid_empty + paid_rate`（加法预算，避免嵌套乘法放大额度）；`stream_genai_response_with_tools` 调用侧也先钳制重试次数；
  - 额度类错误（`额度上限了`、`额度不足`、`quota`、`insufficient_quota`）显式识别并直接返回 `Upstream quota exceeded`，不重试；
  - SSE 解析捕获 `usage`（兼容 `other` 中的 totalTokens），在日志输出 `upstream usage model=... reasoning_tokens=... cached_tokens=... paid=...`，不改动客户端 SSE 协议。
- 文档：`README.md` 与 `.env.example` 更新 action 协议说明、PAID 重试变量以及 Azure/Sol 推理字段行为（含“隐藏 reasoning 计入上游 completion tokens，不保证可关闭”的说明）。

### 7.2 测试结果

- 新增 `tests/test_sol_optimization_unit.py`（8 个测试）：元数据解析与缓存只读、Azure chat/Anthropic/Responses reasoning_effort 映射与 xhigh/none clamp、xinference 布尔 thinking 不回归、无元数据 GPT-6 兜底、azure 协议路由与 env 覆盖、PAID 空回复重试上限、额度错误不重试、usage reasoning_tokens 日志。
- 全量 `.venv/bin/pytest -q`：**96 passed**（前一阶段 88 + 新增 8）。
- Mock 冒烟：模拟请求验证 `GPT-6.2-Sol` + `protocol=action` 流式返回 `tool_calls` 且不泄漏 ```action 围栏，SSE usage 正常记录 reasoning_tokens=8。

### 7.3 遗留注意

- `ModelRegistry` 首次启动后需已有模型列表缓存（`/v1/models` 或启动 fetch）才能精确识别 Sol 的 `pay_type/root_ai_type`；即使缓存缺失，GPT-6 名称兜底仍走 `action`/`reasoning_effort` 映射与 PAID 重试预算，旧 GPT-5.5 不会受影响。
- 按 06 报告：Sol 的 `reasoning_effort` 档位是否单调生效尚无可信证据，单样本 low/high 不单调；`thinking:false` 不保证关闭隐藏推理；docs/logs 已按此表述。

---

## 8. 验证与应用结果（2026-12-18 04:24–04:27）

### 8.1 tool_schemas 跨 API 修复

- `provider/anthropic.py`：`stream_genai_as_anthropic` 新增 `tool_schemas` 参数并传给 `extract_tool_calls`；`api/messages.py` 从请求的 Anthropic `tools[*].input_schema` 构造 schema map 并传入（流式与非流式两条路径）。
- `provider/responses.py`：`stream_genai_as_responses` 新增 `tool_schemas` 参数并传给 `extract_tool_calls`；`api/responses.py` 的 `_build_request` 返回 `tool_schemas` 并透传到 `stream_genai_as_responses`。
- 新增 `tests/test_json_protocol_unit.py` 两个测试（provider 层流式 + `/v1/messages` 与 `/v1/responses` 路由层），验证 `limit="42"/"7"` 字符串按 JSON Schema 还原为 integer。
- `.venv/bin/pytest -q`：**98 passed**。

### 8.2 31100 重启确认

- `./start_techpie.sh --stop` 停止旧 PID 3834913；`./start_techpie.sh --daemon` 启动新 PID **3931119**。
- `ss -ltnp` 确认 `0.0.0.0:31100` 由 PID 3931119 监听；`GET /health` 返回 `200 {"status":"ok"}`；启动日志见 `genai2api.log` 04:24:23 起（新代码已加载，含 action 协议、Sol usage 等新日志格式）。
- 31199 在 benchmark 前无残留监听。

### 8.3 31100 冒烟（非流式/流式各模型 1 次）

- `chatglm`：`finish_reason=tool_calls`，返回 `shell({"command":"pwd"})`；无模板泄漏。
- `qwen-instruct`：`finish_reason=tool_calls`，返回 `shell({"command":"pwd"})`；上游 usage 已记录。
- `deepseek-pro`：非流式 `finish_reason=tool_calls`，返回 `shell({"command":"pwd"})`；额外 1 次流式也成功（SSE tool_calls 增量，finish_reason=tool_calls）。
- 日志检查：`request features ... reasoning_effort=-` 新格式正常；无 `Tool tag detected but parsing failed`、无 ```action/<fn_call> 正文泄漏；3 个免费模型均走 action 协议。

### 8.4 OpenCode benchmark（仅 chatglm / qwen-instruct / deepseek-pro）

命令：`run_bench.py chatglm qwen-instruct deepseek-pro`（独立 31199 代理，180s/模型超时）。

| 模型 | 结果 | 耗时 | tools | summary.md |
|---|---|---:|---:|---|
| chatglm | 成功 | 29.31s | 8（shell/read/write） | 12409B / 199 行 |
| qwen-instruct | 成功 | 19.63s | 6（shell/read/write） | 8310B / 111 行 |
| deepseek-pro | 失败（已重试 1 次仍失败） | 5.78s | 0 | 无 |

- `deepseek-pro` 失败现场：`proxy.log` 显示首轮 `messages=2, tools=True` 连续 6 次 `produced no content with tools enabled; retrying (n/6)`，随后 `still produced no content after 6 retries; emitting buffered response` 和 `returned empty content ... reasoning_chars=0`；重试一次结果相同（0 工具，5.78s）。这是上游 deepseek-pro 对该 OpenCode 巨型工具/系统提示返回全空（无 content、无 reasoning）导致，非代理解析异常；同模型经 31100 的简单单工具请求（非流式/流式）和长 system prompt mock 测试均能正常返回 `tool_calls`，说明是上游对 OpenCode 长提示的瞬时/配额类空响应，需后续再观察或单独重试。
- 注：benchmark 期间 qwen-instruct 曾触发上游限流，代理按 `GENAI_RATE_LIMIT_RETRIES=2` 自动重试后成功；未发现模板泄漏或解析失败 warning。

### 8.5 GPT-6.2-Sol 低请求验证（共 2 次 via 31100）

1. `stream=False, reasoning_effort=high`，单工具 `read`：HTTP 200，`finish_reason=tool_calls`，`read({"path":"/tmp/demo.txt"})`；耗时 1.57s。日志：`reasoning_effort=high 直接透传（模型 thinkingField=reasoning_effort）`、`request features model=GPT-6.2-Sol ... reasoning_effort=high`。
2. `stream=True, reasoning_effort=low`，单工具 `read`：HTTP 200，SSE tool_calls 增量正常（`read` + args），无模板泄漏；耗时约 1.7s。日志：`reasoning_effort=low 直接透传`。
- 说明：Sol SSE 响应在此两次请求中未带 `usage` block（或 `usage` 未在代理解析到的行内出现），因此未打印 `upstream usage ... reasoning_tokens`；此前 mock 单测已验证带 usage 时日志能输出 `reasoning_tokens=22`。Sol 额度未触发错误，但为避免消耗配额未继续发更多请求；总计 Sol 请求 2 次（低于 ≤3 上限）。

### 8.6 当前状态

- 31100 正在运行新代码（PID 3931119，health OK）。
- 未运行 GPT/Kimi 的 OpenCode benchmark；未做 context probe；未重启其他端口。

---

## 9. 增补：deepseek-pro OpenCode 空回复根因定位与修复（2026-12-18 06:50）

### 9.1 现象与复现

- 用捕获的真实 OpenCode 请求 `/tmp/tap_ds/req_2.json`（13.6k 字符 system：OpenCode persona + `# Harness` + `# Communication` + `# Working in codebases` + `# Your Model` + `# Code Mode` + `<available_skills>` 全文，12 个工具）直连上游 `deepseek-pro`：
  - 现行 action 协议（compact 后 ~8.5k system，含压缩技能表 + few-shot）0/10 成功（空 content、`finish_reason=stop`、usage `completion_tokens=0`）；
  - 旧 bare JSON `{"call":...}` 协议同样 0/4；`<fn_call>`、`<invoke>`、旧 `<tool_call>` 同样 0/3；
  - `thinking=true` 时只偶发 reasoning 片段后中断；`thinking=false` / 省略同样空；
  - 把 action 协议说明追加到 chatInfo（user 消息）而非 system 仍 0/4；
  - 加显式 "Do not use native function/tool calls" 指令也无改善（0/4 ~ 1/4）；
  - 但同 12 工具 + 极简中性 system（`You are a helpful AI assistant.`）稳定 7-10/10。

### 9.2 根因

上游 `deepseek-pro` 对 system prompt 中的 OpenCode 式内容高度敏感：`OpenCode ... coding agent harness` persona、"using the tools you have available" 措辞、`# Harness` 整节、以及（compact 后仍存在的）`Available skills ...` 技能清单，会诱导模型走原生 function-calling 通道；而该上游网关会吞掉原生工具 token，导致 SSE 只返回 `role=assistant content=""` + `finish_reason=stop` + `completion_tokens=0`（偶发带少量 `reasoning_content`）。这不是协议选择（action/json/invoke/xml）或 few-shot 问题，而是 system 内容导致的模型行为回退。

消融结果（各 3-10 trials 交错）：
- 原始完整 system：0/10；
- 原始 system 仅替换 persona 首行：5-7/8；
- compact + 中性 persona + 去 `# Harness` + 去技能清单：6/6、8/8、10/10（不同批次）；
- 若保留技能清单：0/6；若保留 `# Harness`：0/6；
- 同一净化 system 上加 few-shot 反而从 8/8 降到 4/8（对 deepseek 不利）；
- 仅改 chatInfo 重试（保留原 system）：0/4 ~ 1/4，无效；重试时把 system 改写为极简协议块：3/3 恢复。

### 9.3 修复内容

1. **模型级 system 净化**（`tools/prompts.py`, `GENAI_SYSTEM_SANITIZE_MODELS=deepseek-pro`）：
   - 新增 `sanitize_system_prompt_for_model(content, model)`：对配置的模型，先 compact，再强制移除 `# Code Mode` / `<available_skills>`（含关闭 compact 时）、`Available skills` 摘要、`# Harness` 整节，并把 OpenCode persona 首行替换为 `You are a helpful AI assistant.`；
   - `inject_tool_prompt(..., model=None)` 在所有适配层（`api/chat.py`, `api/responses.py`, `provider/anthropic.py`）传入 `model`；命中净化模型时不插入 action 伪历史 few-shot；
   - chatglm / qwen-instruct 不在默认名单，逻辑与之前完全一致（保留 compacted OpenCode system + 技能摘要 + few-shot）。
2. **重试 system 回退**（`provider/genai.py` `iter_genai_stream`）：
   - 新增 `build_minimal_retry_system` / `rewrite_history_system_for_retry`；
   - 对 action/json/invoke 协议，第 1 次空回复/短前言重试起把历史中第一条 system 收敛为 `You are a helpful AI assistant.` + 注入的协议块（保留工具列表与协议说明），并在日志打印 `retry 1: rewrote system prompt to minimal protocol prompt`；后续重试继续使用收敛后的 system，同时 chatInfo 仍按既有逻辑追加 nonce 提醒。
3. 文档：`.env.example` 与 `README.md` 增加 `GENAI_SYSTEM_SANITIZE_MODELS` 说明与 deepseek 例外说明。

### 9.4 测试

- 新增 3 个单测（`tests/test_json_protocol_unit.py`）：
  - `test_deepseek_system_sanitization_removes_triggers_and_preserves_other_models`
  - `test_inject_tool_prompt_deepseek_sanitizes_system_and_drops_fewshot`
  - `test_retry_rewrites_system_to_minimal_protocol_prompt`
- `.venv/bin/pytest -q` → **101 passed**（此前 98）。

### 9.5 31100 重启与 OpenCode benchmark

- `./start_techpie.sh --stop`（停旧 PID 3931119）→ `./start_techpie.sh --daemon`（新 PID **3999161**）；`GET /health` 返回 `{"status":"ok"}`；启动后 `ss -ltnp` 确认 31199 空闲。
- 冒烟：把 `/tmp/tap_ds/req_2.json` 经 31100 发送，首轮短前言触发重试并记录 `retry 1: rewrote system prompt to minimal protocol prompt`，随后成功返回 `tool_calls`（`shell`）。
- OpenCode benchmark（`run_bench.py chatglm qwen-instruct deepseek-pro`）：

| 模型 | 结果 | 耗时 | tools | summary.md |
|---|---|---:|---:|---|
| chatglm | 成功 | 32.62s | 6 | 9999B / 149L |
| qwen-instruct | 成功 | 20.49s | 6 | 9914B / 221L |
| deepseek-pro | 成功 | 28.95s | 6 | 10495B / 206L |

- deepseek-pro 追加验证（第二次独立 `run_bench.py deepseek-pro`）：**成功**，33.0s，7 个 tools，summary.md 15124B / 324L；日志显示首轮空回复后 `retry 1: rewrote system prompt` 生效。deepseek-pro 本次 **2/2** 通过。

### 9.6 关键文件/行号（本轮增量）

- `tools/prompts.py`：`DEFAULT_SYSTEM_SANITIZE_MODELS` / `model_needs_system_sanitize` / `sanitize_system_prompt_for_model` / `build_minimal_retry_system` / `rewrite_history_system_for_retry`（约 L88-L215）；`inject_tool_prompt` 增加 `model` 参数并应用净化与 few-shot gating（约 L673+）。
- `provider/genai.py`：`iter_genai_stream` 重试分支 system 改写（约 L250-L290）。
- 调用点：`api/chat.py` L74、`api/responses.py` L49、`provider/anthropic.py` L255 均传 `model=`。
- 测试：`tests/test_json_protocol_unit.py` 末尾 3 个新增测试。
- 报告临时探测脚本：`/tmp/ds_matrix.py`、`/tmp/ds_probe2.py`、`/tmp/ds_probe3.py`、`/tmp/ds_eval.py`。
