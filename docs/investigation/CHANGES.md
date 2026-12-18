# shanghaitech-genai2api 未提交改动说明

- 仓库：`shanghaitech-genai2api`（基线 HEAD `7e95aab`，工作树未 commit）
- 依据：`git status` 与 `git diff --stat`——**18 个修改文件（+2099 / -268 行）+ 5 个未跟踪文件**
- 说明：本文档只描述工作树改动，未对仓库做任何修改

```
 18 files changed, 2099 insertions(+), 268 deletions(-)
 .env.example                 |  16 +
 README.md                    |  24 +-
 api/chat.py                  |  36 ++-
 api/messages.py              |   9 +-
 api/responses.py             |  19 +-
 auth/token_manager.py        |  30 +-
 config.py                    |  22 ++
 main.py                      |   2 +-
 provider/anthropic.py        |  51 +++-
 provider/features.py         | 135 +++++++--
 provider/genai.py            | 651 +++++++++++++++++++++++++++++++---------
 provider/responses.py        |  49 +++-
 tests/test_anthropic_unit.py |   6 +-
 tests/test_parsing_unit.py   |  47 +++
 tests/test_prompts_unit.py   |  27 +-
 tests/test_responses_unit.py |   4 +-
 tools/parsing.py             | 566 +++++++++++++++++++++++++++++++++++-
 tools/prompts.py             | 673 +++++++++++++++++++++++++++++++++++++++----
```

未跟踪文件：`auth/techpie_login.py`、`start_techpie.sh`、`tests/test_json_protocol_unit.py`、`tests/test_sol_optimization_unit.py`、`tests/test_techpie_and_retry_unit.py`。

---

## 1. ```action 工具协议（prompts.py / parsing.py）

涉及文件：`tools/prompts.py`、`tools/parsing.py`、`provider/genai.py`、`api/chat.py`、`api/messages.py`、`api/responses.py`、`provider/anthropic.py`、`provider/responses.py`、`.env.example`、`README.md`。

- **协议定义与选择**（`tools/prompts.py`）：新增 `ACTION_TOOL_SYSTEM_PROMPT`、`ACTION_TOOL_CHOICE_REQUIRED_PROMPT`、`ACTION_TOOL_CHOICE_SPECIFIC_PROMPT`、`format_compact_tool_signatures`、`format_action_tool_examples`、`build_action_few_shot`、`build_tool_retry_reminder`；`select_tool_protocol(model, root_ai_type=None, model_info=None)` 支持 `GENAI_TOOL_PROTOCOL=auto|action|json|invoke|xml`，默认 `GENAI_ACTION_TOOL_MODELS=chatglm,deepseek-pro,qwen-instruct`、`GENAI_JSON_TOOL_MODELS=`、`GENAI_INVOKE_TOOL_MODELS=`，未列出模型（Kimi-k3、旧 GPT）保持 `xml` 兼容；azure/GPT-6 系在 auto 模式下自动走 `action`。
- **注入逻辑**：`inject_tool_prompt(messages, tools, tool_choice=None, protocol="xml", model=None)` 输出紧凑工具签名 + 协议说明 + 4 条伪历史 few-shot（system 之后插入 1 条 user 请求 / assistant ```action 块 / user 结果 / assistant 收尾）；仅对第一条 system 注入协议，后续 system 原样保留；工具结果统一为中性措辞 `Step result for step_id=...`。
- **解析器**（`tools/parsing.py`）：新增 ```action 围栏提取（多块、混合正文、未闭合围栏、`_parse_action_payload`、`_extract_action_fenced_calls`、`_extract_json_action_calls`、`_run_fallback_extractors`）；流式检测 `find_tool_call_open` 识别 ```action，`tool_call_prefix_len` 对部分前缀（如 ```act）hold-back 防止泄漏；`extract_tool_calls(..., tool_schemas=None)` 通过 `_coerce_by_schema` 按 JSON Schema 还原 `integer/number/boolean/object/array` 类型；保留 `<invoke>`、`<tool_call>`、Kimi DSML、裸 JSON 兼容。
- **API / provider 透传**：`api/chat.py`、`api/messages.py`、`api/responses.py` 构造 `tool_schemas` 并传入 `stream_genai_response_with_tools` / `stream_genai_as_anthropic` / `stream_genai_as_responses`；`provider/anthropic.py`、`provider/responses.py` 流式入口选协议并传 `protocol`、`tool_retries`、`tool_retry_reminder`；历史中的工具调用统一为 `<tool_call>` / `<fn_result>`；`api/chat.py` 支持 `max_completion_tokens`。
- **重试修复**（`provider/genai.py`）：每次 attempt 重新生成 reminder nonce；`received_reasoning and not received_content` 等空回复/短前言按 `GENAI_EMPTY_TOOL_RETRIES` 重试；耗尽后打印 `still produced ... after N retries` 并冲刷 buffered response，不再静默返回空；保留 `finish_reason=length` 不重试。
- **新增 env**（`.env.example`）：`GENAI_TOOL_PROTOCOL`、`GENAI_ACTION_TOOL_MODELS`、`GENAI_JSON_TOOL_MODELS`、`GENAI_INVOKE_TOOL_MODELS`、`GENAI_EMPTY_TOOL_RETRIES`、`GENAI_JSON_COMPACT_SYSTEM`。

## 2. deepseek 系统词净化（GENAI_SYSTEM_SANITIZE_MODELS）

涉及文件：`tools/prompts.py`、`provider/genai.py`、`api/chat.py`、`api/responses.py`、`provider/anthropic.py`、`.env.example`、`README.md`。

- 新增 `DEFAULT_SYSTEM_SANITIZE_MODELS = "deepseek-pro"`（env `GENAI_SYSTEM_SANITIZE_MODELS`）、`model_needs_system_sanitize`、`sanitize_system_prompt_for_model`：先 compact，再移除 `# Code Mode` / `<available_skills>` / `Available skills` 摘要 / `# Harness` 整节，并把 OpenCode persona 首行替换为 `You are a helpful AI assistant.`；`_strip_heading_section`、`_strip_available_skills_lines`、`_neutralize_persona_line`、`compact_system_prompt_for_json` 为辅助函数。
- 命中净化模型时 `inject_tool_prompt` 不插入 action 伪历史 few-shot；`inject_tool_prompt` 新增 `model` 参数，`api/chat.py`、`api/responses.py`、`provider/anthropic.py` 三个调用点均传入。
- `provider/genai.py` 新增 `build_minimal_retry_system` / `rewrite_history_system_for_retry`：空回复第 1 次重试起把首条 system 收敛为 `You are a helpful AI assistant.` + 极简协议块，日志打印 `retry N: rewrote system prompt to minimal protocol prompt`。
- 背景与效果：deepseek-pro 对 OpenCode persona / `# Harness` / 技能清单敏感，会触发原生 tool token 被上游吞掉（空 content、completion_tokens=0）；净化后 OpenCode benchmark 2/2 成功。chatglm / qwen-instruct 不在默认名单，行为不变。

## 3. PAID / Azure GPT-6.2-Sol 优化

涉及文件：`config.py`、`provider/features.py`、`provider/genai.py`、`tools/prompts.py`、`api/chat.py`、`api/responses.py`、`provider/anthropic.py`、`provider/responses.py`、`.env.example`、`README.md`。

- **模型元数据**（`config.py`）：`ModelInfo` 新增 `thinking_field`、`thinking_field_type`、`thinking_field_value`、`pay_type`（均带默认值）及 `is_paid` / `is_azure` 属性；`ModelRegistry.fetch` 读取 `thinkingField/thinkingFieldType/thinkingFieldValue/payType`；新增 `get_model_info(model, token=None, refresh=False)` 默认只读缓存。
- **reasoning_effort 透传**（`provider/features.py`）：`request_options(body, api_format, model=None, model_info=None)` 区分 Azure 模型（`root_ai_type==azure` 或 `thinking_field==reasoning_effort`）与 xinference 模型；Azure 模型不再发送布尔 `thinking`，改为顶层 `reasoning_effort`：chat 的 `reasoning_effort` 直接透传，`xhigh→high`、`none→minimal`；Anthropic `thinking.enabled/adaptive` → 模型 `thinking_field_value`（默认 `high`），`disabled` → `minimal`；Responses `reasoning.effort` 同理；显式布尔 `thinking` true/false → `thinking_field_value` / `minimal`；日志改为 `reasoning_effort=... 直接透传（模型 thinkingField=...）`。xinference 模型（chatglm/deepseek-pro/Kimi/qwen）保持布尔 `thinking` 不变。`prepare_request` 传入 `model` 与缓存 `model_info`，日志新增 `reasoning_effort=` 字段。
- **重试预算**（`provider/genai.py`）：新增 `GENAI_PAID_EMPTY_TOOL_RETRIES`（默认 1）、`GENAI_PAID_RATE_LIMIT_RETRIES`（默认 1）、`_model_is_paid`（`payType=PAID` / `is_azure` / `gpt-6*` 名称兜底）、`_get_paid_empty_tool_retries`、`_get_paid_rate_limit_retries`；PAID 模型设硬性总上游请求上限 `1 + paid_empty + paid_rate`（加法预算，避免嵌套乘法放大额度）；`_get_model_concurrency` 信号量（`GENAI_MODEL_CONCURRENCY`，默认 1）。
- **quota 检测**：`_looks_like_quota_message` 识别 `额度上限` / `额度不足` / `quota` / `insufficient_quota`，命中后直接返回 `Upstream quota exceeded` 且不重试（响应体与 SSE 行内均检测）。
- **usage 日志**：`iter_genai_stream` 解析 SSE `usage`（兼容 `other` 中的 totalTokens 汇总），打印 `upstream usage model=... prompt_tokens=... completion_tokens=... total_tokens=... reasoning_tokens=... cached_tokens=... paid=...`，不改动对客户端的 SSE 协议。
- **协议路由**：`select_tool_protocol` 对 azure/GPT-6 模型返回 `action`（env 覆盖优先）；`README.md` / `.env.example` 更新说明，明确 Sol 隐藏 reasoning 计入上游 completion tokens 且不保证可关闭。

## 4. TechPie 免密登录

涉及文件：`auth/techpie_login.py`（新，139 行）、`auth/token_manager.py`、`main.py`、`start_techpie.sh`（新，69 行）、`.env.example`。

- `auth/techpie_login.py`：`login_genai_via_techpie()` 动态加载 `~/.agents/skills/shanghaitech-updates/scripts/techpie_session.py` 获取 TechPie TGT，再以限定作用域（`domain=ids.shanghaitech.edu.cn, path=/authserver`）的 `CASTGC` cookie 访问 `/htk/user/login`，从重定向 URL 的 `token` 参数提取三段式 JWT；JWT 不打印、不落盘。
- `auth/token_manager.py`：`GENAI_TOKEN=techpie` 进入 `techpie` 模式；新增 `_fetch_new_token()` 统一 credential / techpie 刷新；`get_token` / `force_refresh` / `initial_login` 均覆盖 techpie 模式。
- `main.py`：`--token` 帮助文案更新为 `'techpie'`、JWT 或 `student_id@password`。
- `start_techpie.sh`：支持 `--status` / `--stop` / `--daemon` 及前台启动；默认 `GENAI_TOKEN=techpie`、`PORT=31100`，导出 `GENAI_MODEL_CONCURRENCY=1`、`GENAI_RATE_LIMIT_RETRIES=2`、`GENAI_EMPTY_TOOL_RETRIES=6`，日志写 `genai2api.log`。

## 5. 测试

涉及文件：新增 `tests/test_json_protocol_unit.py`（719 行，28 个测试）、`tests/test_sol_optimization_unit.py`（230 行，8 个测试）、`tests/test_techpie_and_retry_unit.py`（154 行，4 个测试）；修改 `tests/test_anthropic_unit.py`、`tests/test_parsing_unit.py`、`tests/test_prompts_unit.py`、`tests/test_responses_unit.py`。

- `test_json_protocol_unit.py`：action 围栏多块/混合正文/流式 hold-back 与不泄漏、few-shot 与多 system、retry nonce 每次变化及第 2 次提示、schema 类型还原（含 Anthropic / Responses 路由层）、deepseek 系统净化与重试极简 system。
- `test_sol_optimization_unit.py`：元数据解析与只读缓存、Azure chat/Anthropic/Responses 的 `reasoning_effort` 映射与 `xhigh/none` clamp、xinference 布尔 `thinking` 不回归、无元数据 GPT-6 兜底、azure→action 协议路由与 env 覆盖、PAID 空回复重试上限、quota 错误不重试、usage `reasoning_tokens` 日志。
- `test_techpie_and_retry_unit.py`：techpie token 缓存与刷新、上游字符串错误透出与限流重试、非限流错误直接返回、空回复重试一次。
- 全量 `.venv/bin/pytest -q` → **101 passed**（基线 80 → action 协议 88 → Sol 优化 96/98 → deepseek 净化 101）。

---

## 修改文件清单（git status）

已修改（18）：`.env.example`、`README.md`、`api/chat.py`、`api/messages.py`、`api/responses.py`、`auth/token_manager.py`、`config.py`、`main.py`、`provider/anthropic.py`、`provider/features.py`、`provider/genai.py`、`provider/responses.py`、`tests/test_anthropic_unit.py`、`tests/test_parsing_unit.py`、`tests/test_prompts_unit.py`、`tests/test_responses_unit.py`、`tools/parsing.py`、`tools/prompts.py`。

未跟踪（5）：`auth/techpie_login.py`、`start_techpie.sh`、`tests/test_json_protocol_unit.py`、`tests/test_sol_optimization_unit.py`、`tests/test_techpie_and_retry_unit.py`。
