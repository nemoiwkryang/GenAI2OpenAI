# Changelog

## Unreleased

### 验证记录

- 新增 Pi 0.85.1 屏蔽用户插件后的真实场景报告、样本和脱敏请求记录：思考与搜索通过，图片存在长延迟/超时，PDF 需显式调用上传命令；记录工具未执行和令牌过期时流中断的问题，不将这些场景判为通过
- 经 31100 做分段大海捞针与多轮二分：`chatglm`、`deepseek-pro` 上下文硬上限 1,048,576（实测完整召回 ≥1,040,600 输入 token），`qwen-instruct` 524,288（完整召回 516,689），`Kimi-k3` 185,978（完整召回 176,374）；同步在 README 记录并配置到 EasyCLIProxyAPI 的 `shanghaitech-genai` 模型条目

### New Features

- **基于本地前缀 Token 计数 + 上游 TTFT 判定的模拟 Prefix Cache 呈现（`provider/prefix_cache.py`、`provider/token_count.py`、`provider/genai.py`、`api/chat.py`、`provider/anthropic.py`、`api/messages.py`、`provider/responses.py`）**：
  - 针对上游不返回 `cached_tokens` 的模型（如 `deepseek-pro`、`chatglm`、`Kimi-k3`），在本地按模型维护近期请求的消息级 + 块级前缀指纹与 64-token 对齐的最长公共前缀（LCP），并结合成功重试轮的真实上游首字耗时（`upstream_ttft_ms`，不受并发排队、图片转码、历史失败重试与代理缓冲污染）与各模型冷热 prefill 速率模型（含在线冷启动 EMA 校准与多图开销修正），自动判定 `hit` / `partial` / `miss`
  - 当上游已返回真实 `cached_tokens`（如 `qwen-instruct`、Azure）时原样透传、绝不覆盖；否则将模拟值规范输出到 OpenAI Chat（`usage.prompt_tokens_details.cached_tokens`，流式与非流式）、Anthropic（`cache_read_input_tokens` 与扣减后的 `input_tokens`）和 Responses（`input_tokens_details.cached_tokens`），支持 `GENAI_SIMULATED_CACHE=0` 一键关闭
  - `provider/token_count.py` 新增 8,192 条按消息文本摘要缓存的 LRU，消除长会话每轮重复分词 1,000+ 条历史消息的 CPU 开销
- 三种 API 接入网页的图片、文档、联网搜索和深度思考开关；支持 URL/base64 图片与内联/URL 文档，当前轮文档通过同会话 `fileIds` 关联
- 图片直接交给上游读取：base64 图片以 data URL、网络图片以原始 URL 放入 `imageUrls`，不再经过网页的图片服务上传（也就不需要前端令牌与宽高参数）；历史图片按网页协议保留在原消息的内容数组中。实测图片延迟从上传方案的十几秒降到 0.3–1.8 秒，多轮历史图片追问也可正常回答
- 联网搜索返回正文链接，并追加独立标注的补充检索列表，避免混淆两次检索的引用编号
- `/v1/models` 增加 `capabilities`；附件日志记录数量、字节数、解析长度与准备耗时

- 新增 `tools/bench_speed.py`：经本地代理逐个测量模型的流式首字时间（TTFT）、正文首字时间与输出速度（tokens/s），提供 `pixi run bench-speed` 任务
- **DSML 工具标记兼容**：部分模型会绕过注入的 `<tool_call>`，直接输出 GenAI 原生的 DSML 标记。代理现在统一处理这些变体：
  - 归一化 `<｜DSML｜tool_call>` / `<｜DSML｜call>` / `<｜DSML｜_call>` / `<｜DSML｜l_call>`（含半角 `|`）为 `<tool_call>`
  - 支持工具名写在属性里的变体 `<｜DSML｜ name="Read">`
  - 兼容空标签名 `<｜DSML｜>` 与混用开闭标签（如 `<tool_call>` 配 `</｜DSML｜>`）
  - 三种接口（Chat / Anthropic / Responses）的流式检测都能识别 DSML 起始标记

### Changes

- 工具参数解析兼容 Python 字面量（单引号字符串、`True`/`False`/`None`），以及缺少 `arguments` 包裹、直接平铺参数键的形态
- 标签内“裸工具名 + 参数 JSON”（如 `read\n{"path": ...}`）也能解析

### Changes

- 上游请求超时由硬编码的 60 秒改为 300 秒（`UPSTREAM_TIMEOUT`），避免大 prompt 首 token 慢被误判为失败
- 流式 Chat 的上游错误改为标准 `{"error": {...}}` 事件，不再把错误文本塞进 `delta.content`
- `max_tokens` 由代理按估算 token 本地强制生效，命中上限时 Chat `finish_reason` 返回 `length`、Anthropic `stop_reason` 返回 `max_tokens`
- `usage.prompt_tokens` / Anthropic `input_tokens` 改为按请求消息估算，不再是写死的 0
- `tool_choice` 指定单个函数时收窄允许工具集合，输出层同时过滤其它工具调用
- `reasoning_effort` / Anthropic `thinking` / Responses `reasoning.effort` 现在映射为上游 `thinking` 布尔开关；不支持精确推理档位及预算，相关映射会记录日志

### Bug Fixes

- **实时思维链流式透传与分片图片 LRU 缓存升级（`provider/genai.py`、`provider/anthropic.py`、`provider/features.py`）**：
  - 工具模式下不再把整段 `reasoning_content` 全量缓冲到正文出现或流结束：仅对前 80 字符保留 `1B` 思考内工具打捞窗口，越过即实时流式透传（支持 `GENAI_STREAM_REASONING=0` 回退，非流式 `collect_genai_response` 保持重试隔离），大幅降低深思考模型（如 `deepseek-pro`、`Kimi-k3`）首字延迟并避免 300s 静默断连；同步修正 Anthropic 流式首字指标统计（计入首个 `thinking_delta`）
  - 拆分图片规范化缓存为轻量直通校验表（`_IMAGE_PASSTHROUGH_CACHE`，2,048 条，仅存摘要不存大图副本）与转码结果缓存（`_IMAGE_NORMALIZE_CACHE`，512 条 / 128 MiB）及 `url_digest -> raw_digest` 别名表，解决 300+ 张历史图片会话触发 64 条 LRU 抖动与每轮重复 base64 解码/Pillow 转码的问题
- 修复上游错误中的 Unicode 转义：HTTP JSON 直接输出 UTF-8，上游 JSON 摘要先解析再脱敏和截断，保留原有状态码及流式错误格式。
- **Ultimate Combo (A1) 工具调用桥接全面升级（`tools/prompts.py`、`tools/parsing.py`、`provider/format_rescue.py`、`provider/genai.py`、`provider/preamble_judge.py`、`provider/anthropic.py`、`provider/responses.py`、`api/chat.py`）**：
  - **Anti-Pink-Elephant 提示词 + L2 Landing Pad + L3 Heredoc + 1-Pos/1-Neg 平衡 Few-Shot**：
    - `Kimi-k3` 纳入默认 `action` 协议（`GENAI_ACTION_TOOL_MODELS=chatglm,deepseek-pro,qwen-instruct,kimi-k3`）
    - 新增按模型可控开关 `GENAI_ACTION_HEREDOC_MODELS`、`GENAI_ACTION_LANDING_PAD_MODELS`、`GENAI_ACTION_FEW_SHOT_MODELS`（默认对 `deepseek-pro`、`chatglm`、`kimi-k3` 启用 `Action: <intent>` 首行着陆垫 + `@call`/`@arg`/`<<<RAW ... RAW>>>` 免 JSON 转义 Heredoc + 1-Pos/1-Neg 平衡示例；`qwen-instruct` 保持 L1 纯肯定式 JSON-in-action，无 few-shot，保护 99.9% Prefix Cache）
    - 彻底移除 `action` 系统提示词、尾部锚点及重试提醒中的所有禁用标签字面拼写，改用 100% 肯定式指令，消除 Pink-Elephant 反向触发
  - **修复中途/末尾 `role="system"` 破坏 Prefix Cache 与消息重复 Bug**：
    - 新增幂等 `coerce_mid_conversation_system_messages()` 并在追加临时 `tool_choice` / tail anchor 以及拆分 `chatInfo` / `history_messages` 前统一应用于 Chat、Anthropic、Responses 三条路径；前置 system 仍合并进 `messages[0]`，末尾中途 `system` 正确转为最终 `user`（`<system-update>`）并仅在其 `chatInfo` 上附带临时尾锚点，彻底杜绝 `<system-update>` 静默丢失与前一条 `user`（含 tail anchor）被重复写入历史
  - **完整 Heredoc 解析与三项外科手术级解析器加固**：
    - ```` ```action ```` 扫描器支持 `<<<RAW ... RAW>>>` 状态感知，RAW 块内嵌的 ```` ```python ```` / ```` ``` ```` 不会提前截断外层围栏；支持单块多 `@call`、并行多块、按 Schema 类型还原以及 100% 向后兼容 JSON/XML/DSML/Kimi 原生格式
    - 容忍 JSON 对象与闭合围栏间 1–2 个多余 `}`，并在剩余文本与历史清洗中剥离 GLM 尾部幻觉 `<(system appeared to have ended early - continuing)>`
    - `_parse_malformed_named_tool_payload` 补全 `"code"` / `"script"` / `"expression"` / `"source"` 字段恢复
    - 新增严格受 `allowed_tool_names` 门控的 `<fn_<allowed_tool>>{...}</fn_<allowed_tool>>` 窄范围回退与流式检测
  - **L4 外科手术式 2-Hop 格式救援（`provider/format_rescue.py`）**：
    - 仅在本地解析失败且 `looks_like_attempted_tool_syntax()` 命中残缺工具语法时触发（绝不误触普通文本或计划散文），调用 `qwen-instruct`（`thinking=False`、`netGo=False`、`GENAI_FORMAT_RESCUE_TIMEOUT=4.0`）转换为严格 ```` ```action ```` JSON 并经 `extract_tool_calls(..., require_marker=True)` 二次校验，异常/超时/`NONE` 全程 fail-open，接入 Chat 流式/非流式、Anthropic、Responses 四条路径
  - **快速 `thinking=False` 降级与 `Action:` 短停守卫**：
    - `GENAI_RETRY_DISABLE_THINKING` 默认从 `2` 降至 `1`（保留 Prefix Cache 与付费/Azure 保护）；`provider/preamble_judge.py` 新增 `Action:` 着陆垫短停 Tier-1 即时重试
- **上游错误完整结构化透传与流式首帧前预拉（`errors.py`、`provider/genai.py`、`provider/anthropic.py`、`provider/responses.py`、`api/*`）**：
  - 上游非 200（`502`/`503`/`504`/`500`/`400`/`401`/`403`/`413`/`422`/`429`）、非 JSON SSE 错误（如 `No available workers`）、JSON 业务错误（如 `非法的base64图片数据`、`超出请求限流`、`额度上限了`）以及 `requests.RequestException` 不再丢弃正文或硬编码为 `Upstream API error: 502`；解析并脱敏 JSON/HTML/纯文本错误摘要（截断至 500 字符、防泄漏 Bearer/JWT/Cookie/密钥）及安全诊断头（`x-request-id`/`x-trace-id`/`cf-ray`/`x-amzn-requestid`/`retry-after`），映射准确 HTTP 状态码与 `error_type`，并附带 `X-Upstream-Status`、`X-Upstream-Error-Code`、`X-Upstream-Request-Id`、`Retry-After` 响应头
  - 不对 5xx / 网络异常 / 非 JSON worker 错误做静默重试，立即透传给下游代理（如 `cli-proxy-api`）处理重试与故障转移；保留现有 401 单次刷新、`GENAI_RATE_LIMIT_RETRIES` 与 `GENAI_EMPTY_TOOL_RETRIES` 行为
  - `provider/anthropic.py` 延迟发送 `message_start`、`provider/responses.py` 延迟发送 `response.created`/`response.in_progress` 至首个非错误事件；三条流式路由（`/v1/chat/completions`、`/v1/messages`、`/v1/responses`）在返回 HTTP 200 SSE 前预拉首帧，首帧即错时直接返回真实 HTTP 状态码与完整 JSON 错误对象，流开始后的中途错误继续输出富化 SSE error 事件
- **Thinking 后无正文（toolcall failure）根因修复**：
  - **Sub-cause 1B 零重试打捞**：`iter_genai_stream` 新增 `_salvage_trapped_action_from_reasoning()`，当模型省略 `</think>` 把完整 ```` ```action ```` 块写入 `reasoning_content` 导致可见正文为空时，在严格校验下直接打捞（`pos == 0` 或 `<= 80` 字符短前缀且以 ```` ``` ```` 结尾、解析成功且无多余文本），0 次重试即可恢复并避免误伤正常 CoT
  - **Sub-cause 1A 自适应 `thinking=False` 降级**：连续 reasoning-only 空回复（如 `deepseek-pro` 触发原生 DSML 被上游吞成空正文）时，第 1 次重试保留 `thinking` 并附加强化 anti-DSML 提醒，第 `GENAI_RETRY_DISABLE_THINKING`（默认 2，可设 `0`/`off` 关闭）次重试起在独立副本上降级 `thinking=False`（跳过付费/Azure `reasoning_effort` 模型），保持 `system` 不变以保护 KV Prefix Cache；同时将 `GENAI_RETRY_REWRITE_SYSTEM=late` 推迟至第 4 次重试起触发，并把纯空白 `pending_content` 视为无正文
  - **非流式 Chat 重试 nonce 修复**：`api/chat.py` 非流式路径改用按次 lambda 生成 `tool_retry_reminder`，每次重试携带新 nonce、递增 `attempt` 及 `after_reasoning_empty` 标记
- **Prefix Cache 友好提示词改造（`tools/prompts.py`）**：
  - 所有工具格式化函数与 `inject_tool_prompt` 统一按函数名确定性排序（`_sort_tools`，不修改调用方列表），消除客户端工具顺序抖动造成的缓存击穿
  - `tool_choice`（`required` / 指定函数）与 `ACTION_TAIL_ANCHOR`（仅 `action` 协议且非 `tool_choice="none"`）改为临时追加到最后一条真实 `user` 消息（`chatInfo`），绝不写入 `system` 或历史轮次，并保留多模态 `image_url`/`file` 附件块与空消息校验
  - 工具描述紧凑签名上限调整为 `360` 字符（保留 `Agent` 的 `subagent_type` 等关键说明）；`deepseek-pro` 默认在 `system` 后插入固定 2 轮 action few-shot（`GENAI_ACTION_FEW_SHOT_MODELS` 可控）
- **解析器加固、历史去污与流式守卫**：
  - `tools/parsing.py` 兼容 `<pre>\n</pre>\`\`\`action`、4/6 反引号围栏、缺 `{` 的双围栏/裸 ```` ```call":"... ````、嵌套 ```` ```bash ````、GLM `</arg_value><arg_key>` 泄漏、平铺参数对象、缺引号与并行/混合格式工具调用
  - `sanitize_assistant_history_text()` 对历史 assistant 正文做确定性单条去污（剥离 `<pre></pre>`、泄漏/畸形 action 围栏、GLM 参数标签、假 `<system-reminder>`/后台任务幻觉与退化点号占位），同时原样保留 user 中的真实 `<system-reminder>` 与多轮前缀一致性
  - 新增两级语义前言判定器（`provider/preamble_judge.py`：`GENAI_PREAMBLE_JUDGE_MODE=llm`，Tier 1 规则/尾句等待快判 + Tier 2 `qwen-instruct` 单 token 裁判 `B` + 纯 Python `A2` 降级），配合假 `<system-reminder>` 中止、重复死循环熔断与退化标点早停重试
- 图片和文档不再在工具提示词注入及协议转换时变成 `[image]` 或 base64 文本；工具结果里的附件也保留
- 上游流在结束、出错或客户端断开时关闭 HTTP 响应；附件无效返回 400，上传服务失败返回 502

- 修复上游在 SSE 通道里直接返回纯文本错误（如 worker 不可用时的 `No available workers (all circuits open or unhealthy)`）被当作 `JSONDecodeError` 跳过，导致三种接口都把“上游不可用”伪装成 HTTP 200 空回复；现在会转为标准 error 事件 / 502
- 解析器显式识别 `[DONE]` 结束标记与 SSE 注释/字段行，不再依赖 JSON 解析失败来跳过它们
- 修复 Chat 非流式路径解析流式错误块失败就 `pass`，导致上游错误被静默丢弃成 HTTP 200 空回复
- 移除 Anthropic 流式文本里对 DSML 标签的预先删除：它会在解析器看到工具调用之前把标签删掉，导致工具调用丢失、属性碎片（`name="...">`）泄漏为正文
- 解析失败时输出的是清理过 DSML 标签的文本，而不是原始标签内容

## v2.2.0

### New Features

- **OpenAI Responses API**：新增 `POST /v1/responses`，可直接接入 Codex CLI（`wire_api = "responses"`）与 OpenAI Agents SDK
  - 流式事件按官方格式输出：`response.created` / `response.in_progress` / `response.output_item.added|done` / `response.output_text.delta|done` / `response.reasoning_summary_text.delta|done` / `response.function_call_arguments.delta|done` / `response.custom_tool_call_input.delta|done` / `response.completed`
  - 支持 Responses 的 `input` items：`message`、`function_call`、`function_call_output`、`custom_tool_call`、`reasoning`
  - 支持 `type: "namespace"` 包裹的工具定义（Codex 的默认形态），展平其中的 function 与 custom 工具；`custom` 工具（如 apply_patch）输出为 `custom_tool_call`
  - 每个事件带递增 `sequence_number`，`response.completed` 携带完整 `output` 与 `usage`，并回显请求的 `tools` / `tool_choice` / `parallel_tool_calls` / `store` 等字段
  - 上游因长度截断（`finish_reason = length`）时发出 `response.incomplete`（`incomplete_details.reason = max_output_tokens`），不会误报为正常完成
- **思维链透传**：上游 `reasoning_content` 在三个接口分别以 Chat 的 `reasoning_content`、Anthropic 的 thinking 块、Responses 的 reasoning 事件输出

### Changes

- `provider/genai.py` 抽出统一的 `iter_genai_stream()` 上游流迭代器，Chat / Anthropic / Responses 三个适配层共用，统一处理 401 重试与错误上报
- Chat Completions 流式响应改为整个请求使用同一个 `chatcmpl-*` ID（此前每个 chunk 都会重新生成）
- 工具调用参数统一序列化为合法 JSON 对象（字符串参数会被解析，Bash 的裸字符串映射为 `command`）
- 模型名保持完全透传，不做映射

### Bug Fixes

- Chat Completions 工具流式路径不再丢弃 `reasoning_content`
- Anthropic 非流式响应现在包含 thinking 块，且流式 block index 在有 thinking 时按顺序顺延（不再硬编码 text 为 0、tool 为 1）
- Anthropic 历史里的 `thinking` / `redacted_thinking` 块不再作为普通 JSON 文本转发给上游

### Notes

- Anthropic thinking 的 `signature` 是明确的兼容占位值 `genai-compat-no-signature`，不是真实签名
- Responses API 不提供服务端会话存储，也不支持 `previous_response_id`

## v2.1.0

### Changes

- 依赖管理与运行由 `uv` 迁移到 `pixi`
- 移除 `uv.lock`、`.python-version` 与 `pyproject.toml`，由 `pixi.toml` 作为唯一清单
- 新增 `pixi` 任务：`pixi run serve` 启动代理（等价于 `python main.py`），`pixi run test` 运行单元测试
- 支持从项目根目录 `.env` 读取登录凭据、端口和 API 格式，默认端口为 `31100`
- README 与工具说明同步改用 `pixi` 命令
- 新增 `tools/context_probe.py`：实测 GenAI 模型真实上下文长度，提供 `pixi run context-probe` 任务

### Bug Fixes

- 修正请求构造：把最后一条 user 消息作为 `chatInfo`（当前提问），其余作为历史 `messages` 传入上游，避免提问重复
- 兼容上游以 `reasoning` 字段返回思考内容（原先只识别 `reasoning_content`）
- 处理上游返回 `choices` 缺失但带 `error`/`errMsg` 的响应，避免静默失败

## v2.0.0

### Breaking Changes

- `--token` 参数现在为必需项，移除了硬编码的默认 token
- `Config.token` 字段替换为 `Config.token_manager`，使用 `TokenManager` 对象管理 token 生命周期
- 新增 `pycryptodome` 依赖

### New Features

- **学号密码登录**: `--token` 支持 `学号@密码` 格式，自动通过 CAS 统一身份认证获取 JWT
- **Token 自动刷新**: 学号密码模式下，JWT 过期时自动重新登录，对客户端完全透明
- **401 自动重试**: 上游返回 401 时，自动刷新 token 并重试当前请求
- **JWT 离线校验**: 解码 JWT payload 中的 `exp` 字段，预留 60 秒安全余量提前刷新
- **启动时快速失败**: 学号密码模式启动时立即尝试登录，密码错误直接报错退出

### Internal

- 新增 `auth/cas_login.py`: CAS 登录流程（AES-128-CBC 密码加密、IDS 表单解析、重定向跟随）
- 新增 `auth/token_manager.py`: `TokenManager` 类（JWT/学号密码模式识别、线程安全刷新）
- `app.py`: `before_request` 改用 `token_manager.get_token()`，新增 `LoginError` 错误处理
- `provider/genai.py`: 401 响应时调用 `force_refresh()` 并重试

## v1.0.0

### Features

- OpenAI 兼容的 Chat Completion 代理（流式/非流式）
- 动态模型列表，自动从 GenAI 平台拉取
- Tool Calling 支持（通过 prompt 注入，兼容非原生模型）
- 流式 Tool Calling 解析
- Token 过期流式错误推送
- API Key 客户端认证
- 健康检查端点
