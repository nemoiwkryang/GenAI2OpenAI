# GPT-6.2-Sol 优化调查与建议（2026-12-18）

调查范围：`/home/nemoiwkryang/.gemini/antigravity/scratch/shanghaitech-genai2api` 及上游 `POST https://genai.shanghaitech.edu.cn/htk/chat/start/chat`。
约束遵守情况：本轮只做只读调查，**未修改仓库任何文件**，未重启/改动 31100 端口；未运行 OpenCode benchmark，未做 context probe；**本轮新增上游 Sol 请求恰好 6 次**（全部直连，非流式脚本一次一枚；未打印、未落盘 JWT；脚本与原始结果仅含无凭据摘要：`/tmp/sol_opt_probe.py`、`/tmp/genai_probe/sol_opt_results.json`）。

## 0. 结论摘要

1. **Sol 并非“不思考”**：在需要推理的计数题上，默认请求就已经产生隐藏 reasoning（`usage.completion_tokens_details.reasoning_tokens > 0`），但 **`reasoning_content` / `reasoning` 永远不返回**（与模型描述“reasoning process is not visible”一致）。此前“`reasoning_tokens=0`”是简单乘法题的伪象，不是模型真实行为。
2. **`thinking: false` 不能关闭 Sol 的推理**：`{"thinking": false, "reasoning_effort": "high"}` 仍产生 154 个 reasoning tokens；默认/显式 effort 均有 reasoning。对 azure/GPT 模型继续把 `reasoning_effort` 映射成布尔 `thinking` 是**错误抽象**。
3. **显式 top-level `reasoning_effort: low|high` 被上游接受（HTTP 200，无 shape 报错），但单次样本无法证明存在档位控制**：low=279、high=106、default=122、thinking false+high=154（各 1 次），无单调趋势，更像单次波动或上游忽略。`reasoning_effort` 依据模型元数据 `thinkingField` 应直接透传，而不是压成 bool。
4. **工具协议：` ```action ` 围栏 JSON 在 Sol 上可用且显著省 prompt tokens**：12 个工具时 XML prompt=835 tokens、action prompt=379 tokens（**-55%**），两者都输出合法调用语法（解析器都能解析）。但两者都把“列出 Python 文件”误选为 `run_shell` 而不是 `search_code`/专用工具，这属于工具描述/选择问题，不是协议问题。
5. **扣额度风险点**：当前 `GENAI_EMPTY_TOOL_RETRIES=6` + `GENAI_RATE_LIMIT_RETRIES=2` 对 PAID 模型会在空响应/限流时再放大请求数；Sol 的隐藏 reasoning 无法被本地 `max_tokens` 估算截断，却会计入上游 completion tokens。**必须为 PAID/azure 模型单独限制重试预算，并尽量在上游 usage 中读取 `reasoning_tokens` 做日志/计量。**

## 1. 日志与既有产物调查

- `genai2api.log` 中 GPT-6.2-Sol 共有 7 条本地代理请求记录（均为已有历史，发生于 03:46:21–03:47:23，不是本轮发出）：
  - 03:46:21 非流式/无工具/messages=1，`thinking=default`，完成 1.47s；
  - 03:46:35 非流式/带工具/messages=2，请求 `reasoning_effort=high` 被映射为 `thinking=True`，完成 1.74s；
  - 03:46:37 流式/带工具/messages=2，同样 `thinking=True`，ttft=1467ms，完成于 03:46:39；
  - 03:47:18 `thinking=False`、03:47:20 effort=low、03:47:21 effort=medium、03:47:23 effort=high（后三者都被映射为 `thinking=True`），均 1.35–1.76s 完成；
  - 这 7 条全部 HTTP 200，无 Sol 相关报错。
- 日志里的 300s `ReadTimeout` traceback（03:46:57 与 03:53:06）**不是 Sol 请求**：触发时距离 Sol 请求只有约 0/20 秒，而 300s 超时对应的是约 300s 前开始的长流（03:41:57 / 03:48:06 附近，当时有 deepseek-pro / Kimi-k3 长流）；Sol 的响应均在 1.3–1.8s 内完成。
- `validation/pi-2026-09-17/` 只有旧的 Pi 文档查询测试资产（`document_query.py`, `request.jsonl`, `expected.json` 等），没有 Sol 相关验证产物。
- 既有 `/tmp/genai_probe/results.json` 和 `raw_results.json` 中的 Sol 测试多为简单算术/乘法，未记录 `reasoning_tokens`，因此不能支撑“Sol 不推理”的结论。

## 2. 本轮 6 次直连上游 Sol 实测

请求方式：`aiType=GPT-6.2-Sol`, `rootAiType=azure`, `stream=true`, `type=3`, `aiSecType=1`, `maxToken=600`/`500`，全部使用全新 nonce 避免平台缓存；不保存/打印 JWT。
上游返回模型标识：`gpt-6.2-sol-2026-11-17`。

### 2.1 推理参数对比（同一道长度 12 三字母、相邻不同、C 出现偶数次的计数题，唯一 nonce 防缓存）

| # | 名称 | extras | HTTP | 耗时(s) | finish | prompt_tokens | completion_tokens | reasoning_tokens | 作答 |
|---|---|---|---|---:|---|---:|---:|---:|---|
| 1 | sol_default | `{}` | 200 | 3.81 | stop | 67 | 322 | **122** | 3060（正确） |
| 2 | sol_reasoning_low | `{"reasoning_effort":"low"}` | 200 | 5.41 | stop | 67 | 468 | **279** | 3060（正确） |
| 3 | sol_reasoning_high | `{"reasoning_effort":"high"}` | 200 | 3.87 | stop | 67 | 303 | **106** | 3060（正确） |
| 4 | sol_think_false_reasoning_high | `{"thinking":false,"reasoning_effort":"high"}` | 200 | 4.10 | stop | 67 | 369 | **154** | 3060（正确） |

观察：
- 4 次请求的 SSE `delta` 字段只出现 `content`、`role`、`refusal`，**没有** `reasoning_content` 或 `reasoning`；上游 `usage` 块中有完整的 `completion_tokens_details.reasoning_tokens`、`prompt_tokens_details.cached_tokens` 等，`other` 事件有 `{"totalTokens","promptTokens","completionTokens","answerGroupId"}`。
- 即使没有显式传任何 effort/thinking，Sol 默认也消耗 reasoning_tokens（122）；`thinking:false` + `reasoning_effort:high` 仍有 154，说明布尔 `thinking` 不是关闭开关。
- low/high 的 reasoning_tokens（279 vs 106）方向与直觉相反且只有单样本；**不能据此断言低/高档位生效或反向**。能确定的是：三个字段（`reasoning_effort`、`thinking`、或都不传）都不会触发 schema 报错，且显式 `reasoning_effort` 被上游接收。
- 之前简单题 `reasoning_tokens=0` 的原因是指令太简单，模型无需隐藏推理；**不能作为调参依据**。

### 2.2 工具协议对比（12 个工具；任务：“Find all Python files under /srv/project... Call exactly one operation now.”）

| # | 名称 | 协议/系统提示 | HTTP | 耗时(s) | prompt_tokens | completion_tokens | reasoning_tokens | 输出 |
|---|---|---|---|---:|---:|---:|---:|---|
| 5 | sol_tools_xml | 旧 `<fn_call>` + 完整 JSON schema 定义（12 工具） | 200 | 1.71 | **835** | 38 | 0 | `<fn_call>\n{"name":"run_shell","arguments":{"command":"find /srv/project -type f -name '*.py'","timeout":30}}\n</fn_call>` |
| 6 | sol_tools_action | ` ```action ` 围栏 JSON + 紧凑签名（12 工具，未加 few-shot） | 200 | 1.73 | **379** | 31 | 0 | ` ```action\n{"call":"run_shell","arguments":{"command":"find /srv/project -type f -name '*.py'"}}\n``` ` |

观察：
- action 围栏输入 token 只有 XML 的 45%（379 vs 835，节省 456 prompt tokens）；对 OpenCode 等真实大工具集，压缩收益会更大。
- 两者语法都合法；仓库当前 `tools/parsing.py`（另一 agent 正在修改后的工作树）已验证可直接解析这两种输出：`extract_tool_calls` 均返回正确的 `run_shell` tool_call；`find_tool_call_open` 对 action 返回 0，`tool_call_prefix_len("```act")` 返回 6。流式 hold-back 已覆盖 ` ```action ` 前缀。
- 两者都选了 `run_shell` 而不是 `search_code`，说明这是工具名/描述语义问题（或模型偏好 shell），不是 action 协议的缺陷；若要严格约束可用 `tool_choice` 或更清晰描述。
- 注意：本轮直连 action 测试**没有**包含仓库新增的 few-shot 伪历史（`build_action_few_shot`），以节省请求预算；few-shot 是否在 Sol 上进一步稳定工具选择需要后续小预算验证。

## 3. 具体代码修改建议（不修改文件，仅给方案）

### 3.1 读取模型元数据（`config.py`）

在 `ModelInfo`（当前 `config.py:26`）和 `ModelRegistry.fetch`（当前 `config.py:71`）中补充：
- `thinking_field: str | None` ← `rec.get("thinkingField")`（Sol=`"reasoning_effort"`；xinference 模型=`"chat_template_kwargs"`）
- `thinking_field_type: str | None` ← `rec.get("thinkingFieldType")`
- `thinking_field_value: Any` ← `rec.get("thinkingFieldValue")`（Sol=`"high"`）
- `pay_type: str | None` ← `rec.get("payType")`（Sol=`"PAID"`）
- 可选 `tool_protocol_hint` 或在 `select_tool_protocol` 中使用 `root_ai_type`。
- 增加便捷方法 `get_model_info(model, token) -> ModelInfo | None`，避免多处重复调用 `get_models`。

风险：`/htk/ai/aiModel/list` 缺少字段时用 `.get` 保持兼容；`ModelInfo` 新增字段需保持 dataclass 默认值，避免测试构造失败。

### 3.2 思考/推理参数按模型元数据透传（`provider/features.py`）

当前 `request_options(body, api_format)`（`provider/features.py:27`）把所有模型的 `reasoning_effort`/`thinking` 压成 `options["thinking"] = bool`，且日志无条件打印“平台不提供档位控制”。

建议：
- 函数签名改为 `request_options(body, api_format, model=None, model_info=None)`（或让 `prepare_request` 传入 `model_registry.get_model_info(model, token)`；`prepare_request` 已有 `config`，可从 `config.token_manager.get_token()` 取 token）。
- 当模型满足 `model_info.thinking_field == "reasoning_effort"`（或 `root_ai_type == "azure"`）时：
  - 不再写布尔 `thinking`；直接写 top-level `reasoning_effort`。
  - OpenAI chat：读取 `body["reasoning_effort"]`，合法值 `none|minimal|low|medium|high|xhigh`，映射规则建议：
    - `none` → 不传（或 `"minimal"`；不建议声称可关闭，因为 Sol 仍可能推理）；`minimal/low/medium/high` 原样透传；`xhigh` → `"high"`（Azure 官方通常只到 high，避免 400；若上游实测接受 xhigh 可保留）。
  - Anthropic：`body["thinking"]` 为对象时，`type=enabled/adaptive` → 用模型 `thinking_field_value`（Sol 为 `"high"`）或客户端 `budget_tokens` 映射为 `high`；`type=disabled` → `reasoning_effort="minimal"`（或省略），**不要**依赖 `thinking:false` 关闭推理，并在日志/文档注明“Sol 可能仍产生隐藏推理”。
  - 若客户端显式传扩展布尔 `thinking:true/false`：true → `thinking_field_value`（默认 `"high"`）；false → `"minimal"`（或省略）；不要同时发布尔 `thinking` 给 azure 模型，避免后端字段歧义。
  - OpenAI Responses 的 `reasoning.effort` 同样映射到 `reasoning_effort`。
  - 日志改为：`reasoning_effort=%s 直接透传（模型 thinkingField=reasoning_effort）`，删除对 Sol 不准确的“平台不提供档位控制”。
- 对 `thinking_field == "chat_template_kwargs"`（chatglm/deepseek-pro/Kimi）或 `root_ai_type != "azure"` 的模型，**保持现有行为不变**（`thinking: true/false`），避免破坏并行 agent 的 free-model 优化。
- 若无法取得模型元数据（缓存未加载）：默认沿用旧布尔 thinking 行为，保持可用性。

风险：`none`/`xhigh` 等非标准值可能被 Azure 拒绝或静默映射；需在单元测试与 1 次低/高实测中确认；Anthropic `budget_tokens` 无法精确控制，日志应说明仅映射为档位而非预算。

### 3.3 工具协议：Sol/azure 优先 `action` + 紧凑签名（`tools/prompts.py`）

当前 `select_tool_protocol(model)`（`tools/prompts.py:84`）只按 env/模型名列表选择，默认 `DEFAULT_ACTION_TOOL_MODELS="chatglm,deepseek-pro,qwen-instruct"`，Sol 不在其中 → 走 `xml`（完整 JSON schema 巨量提示）。

建议：
- 让协议选择识别 azure/GPT 家族：在 `select_tool_protocol(model, root_ai_type=None, model_info=None)` 中增加规则：若 `root_ai_type == "azure"` 或 `(model_info and model_info.root_ai_type == "azure")`，在 auto 模式下返回 `"action"`；`GENAI_TOOL_PROTOCOL` 显式覆盖优先级保持最高；`GENAI_ACTION_TOOL_MODELS` 可继续扩展/覆盖默认列表（可加入 `gpt-6.2-sol,gpt-6.3-astra,gpt-6.1-terra,gpt-6-luna` 作为无 registry 时兜底）。
- 同步更新调用点（均不传 token 的情况下可用 `model_registry` 已有缓存，或传 `root_ai_type`）：
  - `api/chat.py:66`（`select_tool_protocol(model)`），以及 107/109 行的 `build_tool_retry_reminder(tool_protocol)` 与 `protocol=tool_protocol`；
  - `provider/anthropic.py:254`（`anthropic_messages_to_genai_format` 中 `inject_tool_prompt(..., protocol=select_tool_protocol(model))`）与 `provider/anthropic.py:560`；
  - `provider/responses.py:512`。
  - 若保持 `select_tool_protocol(model)` 单参数，可在函数内部调用 `model_registry` 的只读缓存（不要额外触发无 token 的 fetch）；或者新增 `select_tool_protocol_for(model, token)` 并让 3 个入口传入。
- `action` 路径已包含：
  - `ACTION_TOOL_SYSTEM_PROMPT`（紧凑 `format_compact_tool_signatures`，每工具一行）；
  - `compact_system_prompt_for_json`（剥离 Code Mode 大目录，压缩 `<available_skills>`）；
  - `build_action_few_shot(tools)`（system 后插入 4 条伪历史示例）；
  - `build_tool_retry_reminder("action", attempt)`（重试提醒使用 ```action 示例而非 XML）。
  - 这些都与并行 agent 的 free-model action/few-shot 改造一致；对 Sol 只需将它纳入 action 选择即可，无需单独写第二套提示。
- 解析器侧：当前工作树 `tools/parsing.py` 已包含 `ACTION_FENCE_MARKER/ACTION_FENCE_*`（约 18–32 行）、`find_tool_call_open`（约 119–135 行识别 action fence）、`_extract_action_fenced_calls`（约 990 行，支持未闭合 fence 和多个块）、`_run_fallback_extractors`（约 1103 行优先 action），`extract_tool_calls`（约 1334 行）可正确解析 Sol 的 ```action 输出；只需确保这些改动最终保留并与 `provider/genai.py` 的流式 `find_tool_call_open`/`tool_call_prefix_len` 匹配。

风险：few-shot 伪历史在 Sol 上的行为本轮未测（预算限制）；few-shot 可能引导模型优先使用示例里的工具（例如 `read`/`run_shell`），建议后续 1 次小请求验证工具选择；若模型已经把 action 学得很好，可考虑按模型关闭 few-shot（env 开关）以节省 prompt token。当前 `select_tool_protocol` 若在模型元数据未加载时无法识别 azure，会落到 `xml`；需接受短暂回退或让 `ModelRegistry` 初始化后保证有缓存。

### 3.4 扣额度保护：限制 PAID/azure 的重试与 Token 预算（`provider/genai.py`）

当前风险点：
- `_get_empty_tool_retries()` 默认 `6`（`provider/genai.py:48`），`stream_genai_response_with_tools` 对工具空响应/短 preamble 会做最多 6 次额外上游请求；
- `_get_rate_limit_retries()` 默认 `2`（`provider/genai.py:40`），`iter_genai_stream` 内层对 429/限流类错误最多再试 2 次；
- 两者嵌套：最坏情况 `(tool_retries+1) * (rate_retries+1)` 次上游请求，**对 Sol 是巨大的额度风险**（日志中 deepseek 已出现连续 6 次重试的案例，Sol 绝不能如此）。
- `iter_genai_stream` 对 `额度上限了` 这类中文配额错误目前不会命中 `_is_rate_limit_message`（只检查“限流/rate limit/too many requests”）——因此不会重试，这是好的，但应显式识别“额度”并直接返回明确错误，防止未来有人把“额度”误归入限流重试。

建议：
- 增加按模型区分的重试预算（`ModelInfo.pay_type == "PAID"` 或 `root_ai_type == "azure"`）：
  - `GENAI_PAID_EMPTY_TOOL_RETRIES`（建议默认 **1**，最多 2；对 Sol 默认 1），替换当前无差别 `_get_empty_tool_retries()`；
  - `GENAI_PAID_RATE_LIMIT_RETRIES`（建议默认 **0 或 1**；429/限流后最多重试 1 次，避免消耗）；
  - 如果需要更严格：Sol 这类 PAID 模型工具空响应直接返回错误（0 次重试），只留 1 次给明确可恢复的限流；
  - 在 `iter_genai_stream` 入口根据 `model_registry.get_model_info(model, token)` 解析模型付费属性，计算 `max_empty_attempts` 与 `max_rate_retries`；注意内层 `for attempt in range(max_retries+1)` 与外层 `for empty_attempt in range(max(0, tool_retries)+1)` 叠加，最好加一个总请求计数器 `remaining_paid_budget`（例如 hard cap = 1 + paid_retries）传入，保证最坏请求数有上界。
- 保留 `401` 强制刷新 token 逻辑，但 401 属于认证失效，重试 1 次即可，不要与 429 叠加无限循环。
- 《额度上限了》处理：给 `_is_rate_limit_message` 增加明确的 quota 分支，例如返回 `(is_rate_limit, is_quota)`，`is_quota` 时不重试并记录 error “上游额度上限”，避免把配额错误耽误成多次请求。
- **Token/usage 可观测性**：
  - 上游 Sol 的 SSE 在最终 chunk 带 `usage`（包含 `completion_tokens_details.reasoning_tokens`、`prompt_tokens_details.cached_tokens`），也在 `other` 带 totalTokens。当前 `iter_genai_stream` 只解析 choices，不计 usage，而且遇到 `finish_reason` 就 `break`；若未来要在日志统计真实 token，建议在 `finish_reason` 分支先检查当前 chunk 的 `usage`（以及必要时再读一行/不提前 break），将 `prompt_tokens`、`completion_tokens`、`reasoning_tokens` 输出到 `stream metrics` / 非流式响应 usage；至少 **记录日志**，这对限制 Sol 额度极有帮助。
  - 当前本地 `max_tokens` 使用 `estimate_text_tokens` 估算正文和可见 reasoning；Sol 的隐藏 reasoning 不在 `content` 中，因此本地截断**无法感知真实 reasoning token**，可能出现：本地估算远未到上限，但上游已消耗大量 reasoning tokens。建议：对 PAID 模型不要依赖本地截断去省额度，而是让上游 usage 可观测 + 默认较小的 `max_tokens` 上界（例如 4096–8192，取决于客户端场景），并在文档说明隐藏 reasoning 会使小预算提前耗尽；`maxToken` 上游并不执行（README 已提及），最终仍靠代理本地正文截断，但对 Sol 需要接受 reasoning 不可见这一限制。
  - 如希望更保守：给 `prepare_request` / `iter_genai_stream` 加 `model_registry` 的 PAID 标记，禁止 Sol 做无意义的高重试、并限制并发（现有 `GENAI_MODEL_CONCURRENCY=1` 默认是好的，保持）。

### 3.5 调用点与文档

- `api/chat.py:66-69/82/107-109`：把模型信息（或 root）传给 `select_tool_protocol`，确保 `stream_genai_response_with_tools` 的 `protocol` 与 `inject_tool_prompt` 一致（当前已是）。
- `provider/anthropic.py:254,560`、`provider/responses.py:512`：同上；确保 Responses API 的 `reasoning.effort` 由 3.2 映射。
- `provider/features.py:220` 日志：打印 `reasoning_effort`/`thinkingField` 信息，避免 `thinking=True` 误导。
- `README.md`（约 111、146-150、235-237 行）：更新“平台不提供档位控制”的绝对化描述：xinference 系列仅布尔开关有效；GPT/azure 模型元数据 `thinkingField=reasoning_effort`，代理按 `reasoning_effort` 透传，但上游可能仍隐藏/忽略部分档位，且 `thinking:false` 不保证关闭推理；说明 Sol 隐藏 reasoning 会计入 completion tokens。

## 4. 风险与注意事项

1. **单样本不可靠**：Sol 4 次推理测试中 low=279 > high=106 < default=122 不是单调；不能宣布 `reasoning_effort` 档位有效或无效，只能确认字段被接受、默认会推理、`thinking:false` 不关闭。上线前若额度允许，最多做一组“同题不同 nonce 的 low/high 各 1 次”低预算验证。
2. **`xhigh`/`none` 兼容性**：Azure GPT 部署可能只接受 `minimal|low|medium|high`；建议 clamp `xhigh`→`high`，`none`→删除或 `minimal`，并在单测中锁定映射；避免把非法值直接透传引发 200 但内部 500。
3. **`thinking:false` 的语义承诺**：不能对外宣称关闭 Sol 推理；Anthropic `thinking:disabled` 只是尽力而为。文档/日志要明确。
4. **重试预算改变可能影响 free 模型行为**：建议只对 `pay_type == PAID` / `root_ai_type == "azure"` 生效，free 模型保持当前 `GENAI_EMPTY_TOOL_RETRIES=6` 行为，避免影响并行 agent 的 free-model 测试。
5. **few-shot 与多 system 注入**：并行 agent 正在改 action few-shot 与多 system 处理。Sol 首选 action 后必须确认 `inject_tool_prompt` 新逻辑不会把 few-shot 插到错误位置（当前 first system 后插入，多个 system 保留原样；历史多 system 时需测试）；few-shot 的固定示例工具可能影响工具选择偏好。
6. **usage 解析与流结束**：若接入 `usage` 统计，注意不要因提前 `break` 丢失末尾 usage chunk（上游可能把 usage 与 `finish_reason` 放同一 chunk，也可能单独发最后 chunk）；对既有客户端保持 OpenAI 兼容，不要把内部 usage 事件原样透传破坏 SSE 解析。
7. **工具选择偏差**：Sol 在两种协议下都选了 `run_shell` 处理文件查找任务，真实场景中可能更偏好 shell；这通常可接受，但若需精确工具选择，应改进描述/提供明确 tool_choice，而非仅靠协议切换。
8. **配额意识**：本轮直连 6 次已使用掉 6 次 Sol 调用额度；后续 live 验证必须提前与协调者确认额度并严格计数，禁止 OpenCode benchmark / context probe / 重试风暴。

## 5. 小规模验证计划（零/低额度优先）

**阶段 A：纯本地单测（0 上游额度）**
1. `config.py`：用假 `/aiModel/list` 响应测试 `ModelInfo` 保存 `root_ai_type=azure`, `thinking_field=reasoning_effort`, `thinking_field_type=String`, `thinking_field_value=high`, `pay_type=PAID`；xinference 模型的 `chat_template_kwargs`/FREE 不回归。
2. `request_options`/`prepare_request`：对 Sol 模型传 `reasoning_effort=low|high`、`thinking true|false`、Anthropic `thinking:{type:enabled/disabled}`、Responses `reasoning:{effort:low}`，断言上游 `genai_data` 是 top-level `reasoning_effort`（不是 bool `thinking`），xinference 模型仍输出 bool `thinking`；断言非法值仍 400。
3. `select_tool_protocol`：Sol/azure → `"action"`；`GENAI_TOOL_PROTOCOL=xml/json` 仍可覆盖；free 模型默认保持 `action`（chatglm/deepseek-pro/qwen）与 `xml`（Kimi 等）不回归。
4. `tools/prompts.py` + `tools/parsing.py`：action 注入包含 compact signatures、` ```action ` 示例与 few-shot；`extract_tool_calls` 解析 Sol 探针实际输出（XML 与 action 各一条）；流式分片测试 ```action 前缀 hold-back 与未闭合 fence。
5. `provider/genai.py`：mock `requests.post` 断言 PAID 模型空工具响应的最多上游请求数 ≤ `1 + GENAI_PAID_EMPTY_TOOL_RETRIES`；`额度上限了` 只请求 1 次并返回明确错误；free 模型仍按旧重试策略。
6. 运行现有 `pytest`（特别是 `tests/test_json_protocol_unit.py`, `tests/test_prompts_unit.py`, `tests/test_parsing_unit.py`, `tests/test_techpie_and_retry_unit.py`），确保并行 agent 的 free-model action/few-shot 改动无回归。

**阶段 B：有控 live 验证（建议总计 ≤ 3 次 Sol 请求，先经协调者确认）**
1. 本地代理（31100，不重启仅配置/热加载或按现有进程可测试路径）发 1 次带 1–2 个简单工具的 Sol 请求，强制 action 协议，确认返回 `tool_calls` 且日志无 “XML” 残留；同时观察是否使用 few-shot 后仍保持正确工具选择。
2. 直连或代理发 2 次同一道短推理题（不同 nonce）：`reasoning_effort=low` 与 `high`，检查日志/usage 中 `reasoning_tokens`，只作为趋势参考，不重复大样本；**不上 OpenCode benchmark、不做 context probe、不做重试压力测试**。
3. 若需要验证配额保护：不实际制造 429/额度耗尽，改用 mock/单测覆盖即可，避免浪费有限额度。

## 6. 附：本轮请求计数与临时文件

- 本轮新增 GPT-6.2-Sol 上游请求：**6**（`sol_default`, `sol_reasoning_low`, `sol_reasoning_high`, `sol_think_false_reasoning_high`, `sol_tools_xml`, `sol_tools_action`）。
- 本轮新增 GPT-6.2-Sol 本地代理请求：0；未重启 31100；未修改仓库源码。
- 临时脚本：`/tmp/sol_opt_probe.py`；无凭据原始摘要：`/tmp/genai_probe/sol_opt_results.json`（可删除）。
- JWT 未打印、未写入上述文件或本报告。
