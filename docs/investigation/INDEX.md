# shanghaitech-genai2api 调查报告索引

**项目背景**：shanghaitech-genai2api 是上海科技大学 GenAI 网页端（`genai.shanghaitech.edu.cn`，TechPie 登录）的本地代理，对外提供 OpenAI / Anthropic 兼容层（默认端口 31100）。

本目录收录 2026-12-18 对上游 `POST /htk/chat/start/chat` 的协议调查、上下文长度实测、工具调用稳定性分析以及 GPT-6.2-Sol 优化调查。所有探测均未打印或保存 JWT / Cookie，报告只包含公开域名与接口路径。

---

## 01 — 上游 Web 协议与选项调查

- **目的**：通过前端 JS bundle 与模型元数据接口，确认网页端实际发送哪些请求字段、存在哪些可调开关（只读，未发起聊天请求）。
- **核心结论**：
  1. 前端只有两个请求侧开关：布尔 `thinking` 与布尔 `netGo`；其余为固定字段（`chatGroupId`、`aiType`、`rootAiType`、`maxToken`、`type`、`stream`、`chatInfo`、`messages`、`promptTokens` 等）和当前轮附件字段 `fileIds` / `imageUrl` / `imageUrls` / `width` / `height`。
  2. 在全部 136 个 JS 资源（12,023,401 字节）中，`effort`、`reasoning_effort`、`thinkingField`、`chat_template_kwargs`、`budget_tokens`、`modalities`、`temperature` 等均为 0 命中；不存在隐藏的档位、思考预算或图片启用开关。
  3. `thinkingField` / `thinkingFieldType` / `thinkingFieldValue` 只出现在服务端元数据接口 `/htk/ai/aiModel/list`（及 `/list/V2`）：GPT 系（Sol/Astra/Terra/Luna）为 `reasoning_effort=high`，Kimi-k3 / chatglm / deepseek-pro 为 `chat_template_kwargs={"thinking":true,"reasoning_effort":"high"}`；前端从不读取这三个字段。
  4. 当前模型列表 10 条：8 个聊天模型（`status=3`，可传图）+ 2 个生图模型（`status=2`，走非 SSE 生图分支）；Qwen-3.8 为 `enableDeepThink=0`，永远不发 `thinking`。
  5. 当前 bundle 已不引用 `/htk/chat/net/search`，联网搜索结果改由 SSE `other.netResults` 下发；文档上传前端上限为 **20MB**（旧文档写 10MB），扩展名白名单 `pdf,docx,txt,csv,xls,xlsx,ppt,pptx,html,htm,md,markdown,json,log`。
  6. 新增发现 `/htk/base-config/detail`（`maxTokens:16384, messageRound:30`）与 `/htk/ai/aiModel/list/V2`。
- **文件**：[01-upstream-schema.md](01-upstream-schema.md)

---

## 02 — 上游 chat-start 开关实测

- **目的**：直连 `POST /htk/chat/start/chat`（TechPie JWT）实测 `thinking`、`reasoning_effort`、`chat_template_kwargs` 及图片输入字段；共 65 条记录请求（`02-upstream-knobs-raw.json`）+ 5 次视觉诊断，GPT-6.2-Sol 0 次。
- **核心结论**：
  1. 只有顶层布尔 `thinking` 生效且对 DeepSeek/Kimi 明确有效：deepseek-pro `thinking:true` 8/8 有 `reasoning_content`（34–129 字符），`false` 0/2，省略 0/16；Kimi-k3 `true` 4/4（121–331 字符），`false` 0/1；qwen-instruct（`enableDeepThink=0`）所有请求均无 reasoning。
  2. chatglm 方向与直觉相反：`thinking:true` 仅产生 0–30 字符短 reasoning（5/6 非空），`thinking:false` 产生 74–567 字符（6/6），省略为 86 字符；机制未定论。
  3. 所有档位字段都被接受但静默忽略：顶层 `reasoning_effort=minimal..banana` 在 deepseek 上 6/6 reasoning=0；单独的 `reasoning:{effort}`、`chat_template_kwargs`、`enableDeepThink`、`enable_thinking` 均无效；`thinking:true` 下 low/high/xhigh/none 长度 34/78/83/92 非单调；`thinking:false + effort high` 为 0，布尔开关优先级最高。
  4. 图片输入可用：`imageUrls`、`imageUrl` 或历史 `messages[].content` 的 `image_url` 均可，promptTokens 从 ~20 升至 275（deepseek/chatglm）或 358（qwen），双图 529；`modalities:["text"]`、`enableImage:false` 等均被忽略，没有任何禁用图片的字段。
  5. 校验很浅：仅类型错误（`imageUrls` 传字符串、`thinking:"yes"`）返回 HTTP 200 + 非 SSE 的 `{"success":false,"message":"系统内部错误，请联系管理员","code":500}`；未知字段和非法枚举值不会报错。
  6. SSE 响应体为 `choices, created, id, model, object, other`，xinference 模型 `other` 带 `totalTokens/promptTokens/completionTokens/answerGroupId`；qwen 逐 token 发 `usage`。
- **文件**：[02-upstream-knobs.md](02-upstream-knobs.md)、原始数据 [02-upstream-knobs-raw.json](02-upstream-knobs-raw.json)

---

## 03 — Needle-in-a-Haystack 上下文长度实测（无工具提示）

- **目的**：无 tools / 无 system 条件下，测量各模型真实可用上下文与超限报错阈值。
- **核心结论**：
  1. **chatglm**：标称 `maxToken=1,048,576`，最高 PASS 实际 prompt **999,827 tokens**（目标 1,000,000），1,100,000 报 `ContextWindowExceededError`（明确上限 1,048,576）；PASS 延迟 1.8–134.4s。
  2. **deepseek-pro**：标称 1,048,576，最高 PASS **999,825 tokens**，1,100,000 超限；延迟 0.9–76.9s。
  3. **qwen-instruct**：标称 524,288，最高 PASS **523,757 tokens**，600,000 报 “maximum context length is 524288 tokens”；延迟 1.0–31.9s。
  4. **Kimi-k3**：标称 1,048,576，但**实际上限仅 185,978 tokens**——最高 PASS 184,917，262,144 即报 `Input length (262346 tokens)` 超限；PASS 延迟 13.8–136.8s。
  5. 16,384 / 65,536 / 131,072 三档 needle 位于 10% / 50% / 90% 位置全部 PASS（共 41 PASS，6 OVER_LIMIT，0 FAIL，0 ERROR）；needle 仅在 `reasoning_content` 出现不算 PASS。
- **文件**：[03-needle-context.md](03-needle-context.md)、原始数据 [03-needle-context.json](03-needle-context.json)

---

## 04 — 工具调用稳定性分析与修复

- **目的**：从日志与 OpenCode benchmark 定位空回复/解析失败根因，并记录 action 协议、重试逻辑、deepseek 系统净化的实现与验证。
- **核心结论**：
  1. 日志统计：deepseek-pro 出现 **126 次**空回复/前言重试、**8 次** 6 重试耗尽；chatglm 6 次 `Tool tag detected but parsing failed`；qwen-instruct 曾 3 次 0 工具结束。
  2. **deepseek-pro 空响应根因**：system prompt 中的 OpenCode persona、`# Harness` 整节与 `<available_skills>` 技能清单诱导模型走原生 function-calling 通道，而上游网关吞掉原生 tool token，只返回空 content、`finish_reason=stop`、`completion_tokens=0`。消融：保留技能清单 0/6、保留 Harness 0/6、完整原始 system 0/10；中性 persona + 去 Harness + 去技能清单后 6/6–10/10。
  3. **```action 协议**：Markdown 围栏 + JSON + 紧凑工具签名 + 4 条伪历史 few-shot，设为 chatglm/deepseek-pro/qwen-instruct 默认；12 工具下 action prompt **379 tokens vs XML 835 tokens，省 ~55%（456 tokens）**；流式 hold-back 避免围栏泄漏；按 JSON Schema 还原参数类型（Anthropic / Responses 路由同步）。
  4. 重试与注入修复：每次重试重新生成 nonce；耗尽后显式日志并冲刷 buffered response；只对第一条 system 注入协议；deepseek 净化模型不插 few-shot，第 1 次重试起把 system 收敛为极简协议块。
  5. OpenCode benchmark（净化后）：chatglm 32.62s / 6 tools，qwen-instruct 20.49s / 6 tools，deepseek-pro 2/2 成功（28.95s / 6 tools、33.0s / 7 tools），无模板泄漏。
  6. 测试：80 → 88 → 96 → 98 → **101 passed**；Sol 低请求验证 2 次经 31100 均返回 `tool_calls`（`reasoning_effort=high/low` 直接透传）。
- **文件**：[04-tool-stability-analysis.md](04-tool-stability-analysis.md)

---

## 05 — GPT-6.2-Sol 初步观察

- **目的**：确认 GPT-6.2-Sol 经本地 31100 代理与直连上游的基本行为。
- **核心结论**：
  1. 经 31100 代理：简单 chat 与单工具 `get_weather`（非流式/流式）均正常返回 `tool_calls`，流式增量正常。
  2. 直连上游（`rootAiType=azure`）：默认、`thinking:true/false`、`reasoning_effort=minimal/low/medium/high/xhigh` 各 1 次回答相同，`reasoning_tokens=0`，无 `reasoning_content`。
  3. 模型描述写明 “Enabling reasoning increases consumption, but the reasoning process is not visible.”，元数据 `thinkingField=reasoning_effort`、`thinkingFieldValue=high`。
  4. 当时代理把所有 effort 压成布尔 `thinking` 对 azure 模型是错误抽象，日志“平台不提供档位控制”对 Sol 不准确；需验证 effort 透传与 action 协议稳定性。
  5. 注：此处 “reasoning_tokens=0” 后续（报告 06）证明是简单题目的假象，Sol 对需要推理的题目默认就有隐藏 reasoning。
- **文件**：[05-sol-investigation.md](05-sol-investigation.md)

---

## 06 — GPT-6.2-Sol 优化调查与建议

- **目的**：用 6 次直连 Sol 请求验证隐藏推理与工具协议 token 成本，给出代码级优化方案（只读调查，未改仓库）；方案随后在 04 报告 §7 落地。
- **核心结论**：
  1. **Sol 并非不思考**：计数题上默认请求即产生隐藏 reasoning（`reasoning_tokens=122`），`reasoning_effort=low` 为 279、`high` 为 106；`reasoning_content` / `reasoning` 永远不返回。
  2. **`thinking:false` 不能关闭推理**：`{"thinking":false,"reasoning_effort":"high"}` 仍有 154 个 reasoning tokens；low/high 单样本非单调，不能断言档位生效，但顶层 `reasoning_effort` 被上游接受（HTTP 200）。
  3. **工具协议**：12 个工具时 XML prompt=**835 tokens**、action prompt=**379 tokens（-55%）**，两者输出都能被解析；两者都误选 `run_shell` 而非 `search_code`，属工具描述问题。
  4. **扣额度风险**：`GENAI_EMPTY_TOOL_RETRIES=6` × `GENAI_RATE_LIMIT_RETRIES=2` 嵌套会放大 PAID 请求数；建议 PAID 空重试 1、限流重试 1 并设硬性加法预算（`1 + empty + rate`）；`额度上限了` 类 quota 错误显式识别且不重试。
  5. **落地建议**：`config.py` 读取 `thinkingField/payType`；Azure 模型透传顶层 `reasoning_effort`（`xhigh→high`、`none→minimal`）而非布尔 `thinking`；azure 模型自动走 action 协议；日志/文档记录 upstream `usage.reasoning_tokens`，且不宣称可关闭 Sol 推理。
  6. 验证计划：阶段 A 纯单测 0 额度；阶段 B ≤ 3 次 Sol 请求（1 次 action 工具、low/high 各 1 次趋势观察）。
- **文件**：[06-sol-optimization.md](06-sol-optimization.md)

---

## 07 — 工具调用桥接演进、TTFT 诊断优化与模拟 Prefix Cache 设计

- **目的**：系统总结 2026-12-19 至 2026-12-26 期间围绕工具调用桥接（445 + 200 次实测）、多模态图片规范化与分级缓存、上游错误零静默重试直通透传、实时流式思考 TTFT 优化（6,910 条真实流量诊断）以及基于本地前缀 Token 计数 + 上游 TTFT 的模拟 Prefix Cache 呈现。
- **核心结论**：
  1. **Ultimate Combo (A1)**：`deepseek-pro` / `chatglm` / `Kimi-k3` 采用 `Action:` 首行着陆垫（`L2`）+ 免 JSON 转义 Heredoc（`L3`）+ 静态 1-Pos/1-Neg 平衡 few-shot，`qwen-instruct` 保持 `L1` 无 few-shot（99%+ Prefix Cache）；`tool_retries=0` 下思考模型组合通过率达 **96.7%**，配合 `L4` 畸形块二跳救援与中途 `system` 缓存修复，4 款模型错误率全面压低至 `0.65%–5.13%`。
  2. **实时流式 `reasoning_content` 透传**：仅对前 80 字符保留 `1B` 思考内工具打捞窗口，越过即实时流式输出；实盘 `deepseek-pro` TTFT 中位数从 **`27.4s` 降至 `2.76s`**（p90 `132.8s → 8.68s`），300s `499` 超时归零。
  3. **多模态分级 LRU 缓存**：Pillow 确定性转码 `WebP/BMP/TIFF/ICO → PNG/JPEG`，拆分为 2,048 条轻量直通表 + 512 条/128 MiB 转码表，340 张图次轮预处理由 `1–2.2s` 降至 **`7.7 ms`**。
  4. **精确本地 Token 计数 & 模拟 Prefix Cache**：`provider/token_count.py` 接入各模型真实 tokenizer（带 8,192 条按消息摘要 LRU，1,500+ 条消息次轮仅 `16.5 ms`）；`provider/prefix_cache.py` 结合 64-token LCP 与真实上游 `upstream_ttft_ms` 判定 `hit / partial / miss`（上游已上报 `cached_tokens` 时原样透传），覆盖 Chat / Anthropic / Responses 三端。
- **文件**：[07-bridge-ttft-and-cache-optimization.md](07-bridge-ttft-and-cache-optimization.md)

---

## 08 — 非 GPT 模型最大输出长度实测、账号级限流机制与并发调优

- **目的**：通过本地多份课程 PDF 拼接复述压测四个免费模型的实际最大输出长度，并隔离验证 `429` 限流维度与各模型合理并发配置。
- **核心结论**：
  1. **上游无 16K/32K/64K 硬输出截断**：`deepseek-pro` 完整复述 22/22 份文档（**128,733** tok，`stop`）；`chatglm` 连续输出 **368,171** 上游 tok（循环后触发本地 `max_tokens=200,000` 正则保护，说明本地估算对高重复文本低估约 1.84×）；`qwen-instruct` 精确输出 **101,950** tok（`stop`）；`Kimi-k3` 输出 **46,491** tok（11/12 份文档，`stop`）。
  2. **429 为账号级固定自然分钟窗口**：跨模型交叉探测与定速 RPM 梯度（30/45/60 均 100%，90/120 触发 429）证实所有模型共享约 **40–50 req/min** 配额（`XX:XX:00` 重置）。
  3. **并发调优落地**：3 轮并发矩阵（**225/225** 通过）后新增 `GENAI_MODEL_CONCURRENCY_MAP=qwen-instruct=8,chatglm=8,deepseek-pro=6,kimi-k3=4`（回退 `GENAI_MODEL_CONCURRENCY=6`）。
- **文件**：[08-output-limits-and-concurrency.md](08-output-limits-and-concurrency.md)

---

## 相关文档

- 仓库改动说明：[CHANGES.md](CHANGES.md)
- 原始探测数据：`02-upstream-knobs-raw.json`（65 条请求摘要）、`03-needle-context.json`（NIAH 逐条结果）

> 安全说明：本目录所有文件不含 JWT、Cookie、密码或 API Key。报告中的 `genai.shanghaitech.edu.cn`、`/htk/` 路径均为公开域名与接口路径；个别报告提及 `/tmp/genai-probe/token` 等临时路径，仅为说明“未写入报告”，相关临时文件可随时删除。
