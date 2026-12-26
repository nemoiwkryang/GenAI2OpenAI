# 07 — 工具调用桥接演进、TTFT 诊断优化与模拟 Prefix Cache 设计

> 更新时间：2026-12-26｜覆盖模块：`tools/prompts.py`、`tools/parsing.py`、`provider/genai.py`、`provider/format_rescue.py`、`provider/preamble_judge.py`、`provider/features.py`、`provider/token_count.py`、`provider/prefix_cache.py`、`provider/anthropic.py`、`provider/responses.py`、`errors.py`、`api/*`｜单元测试：**214 / 214 通过**。

---

## 一、端到端系统架构

```mermaid
flowchart LR
    C["客户端 (Claude Code / Codex / ZCode / OpenCode)"] --> API["入口路由 (api/chat, messages, responses)"]
    API --> FEAT["多模态规范化 & 分级 LRU (provider/features.py)"]
    FEAT --> PROMPT["Ultimate Combo 工具协议桥接 (tools/prompts.py)"]
    PROMPT --> PCACHE["本地前缀指纹 & Token LRU (provider/prefix_cache.py, token_count.py)"]
    PCACHE --> STREAM["上游流迭代 + 实时思考透传 + 自愈回路 (provider/genai.py)"]
    STREAM --> UP["ShanghaiTech GenAI 上游 (xinference / Azure)"]
    UP --> STREAM
    STREAM --> JUDGE["两级短前言语义裁判 (provider/preamble_judge.py)"]
    STREAM --> PARSE["Heredoc / JSON / XML / DSML 解析器 (tools/parsing.py)"]
    PARSE --> RESCUE["L4 畸形块二跳格式救援 (provider/format_rescue.py)"]
    RESCUE --> API
```

核心设计目标：在**上游不提供原生 function calling、多数免费模型不返回 `usage`/`cached_tokens`、且存在多副本非粘性路由**的约束下，最大化首轮工具调用成功率、最小化感知首字延迟（TTFT）、保护 KV Prefix Cache、并如实透传上游错误与缓存状态。

---

## 二、Failure 场景全景与根治清单

| 类别 | 编号与现象 | 根因 | 解决方案与状态 |
| :--- | :--- | :--- | :--- |
| **A. 传输与多模态** | **A1. 偶发 `502/503/504` 错误体丢失 & 流式误返 HTTP 200** | 旧版丢弃 `response.text`、流式先发 HTTP 200 再塞错误块，且静默重试掩盖真实状态 | **已上线**：三路流式预拉首帧（`prime_sse_generator`），零静默 5xx 重试，UTF-8 脱敏摘要 + `X-Upstream-*` 诊断头直通 |
| **A. 传输与多模态** | **A2. `非法的base64图片数据` 卡死长会话** | 上游仅接受单行 `png/jpeg/gif`，拒收 `image/webp` 与含换行/URL-safe base64 | **已上线**：Pillow 校验 + `WebP/BMP/TIFF/ICO → PNG/JPEG` 确定性转码；历史坏图占位降级、当前轮坏图返回 HTTP `400` |
| **A. 传输与多模态** | **A3. 300+ 历史图片会话每轮触发 64 条 LRU 抖动（`prepare_ms` 1–2.2s）** | 旧缓存上限 64 条且缓存整张原图副本，超过 64 张即 0% 命中并每轮重复 `b64decode` 与 Pillow 转码 | **已上线**：拆分为 2,048 条轻量直通表（仅存摘要）+ 512 条 / 128 MiB 转码表 + `url_digest` 别名表；340 图二刷降至 **`7.7 ms`** |
| **B. 协议泄漏与解析** | **B1. 非标围栏 / GLM `<arg_key>` / 扁平 JSON / 混合并行漏抓** | 长上下文下模型混出 `<pre></pre>\`\`\`action`、4/6 反引号、嵌套 ```` ```bash ````、GLM 标签等变体 | **已上线**：多阶段容错解析 + 剩余文本继续扫描 + 历史单条确定性去污 |
| **B. 协议泄漏与解析** | **B2. `chatglm` 多余闭合 `}` + 围栏后 EOS 幻觉泄漏** | JSON 闭合后多出 1–2 个 `}` 及 `<(system appeared to have ended early - continuing)>` | **已上线**：容忍 1–2 个尾部多余 `}` 并剥离 GLM EOS 幻觉 |
| **B. 协议泄漏与解析** | **B3. `Kimi-k3` 自造 `<fn_<tool>>` 标签整块泄漏** | `Kimi-k3` 此前遗漏在 `action` 白名单外，落回旧 `xml`（`<fn_call>`）协议且无系统净化 | **已上线**：`Kimi-k3` 纳入 `DEFAULT_ACTION_TOOL_MODELS`；解析层新增受 `allowed_tool_names` 门控的 `<fn_<tool>>` 回退 |
| **B. 协议泄漏与解析** | **B4. 大段 JS/Python/Edit 代码参数破坏 JSON 转义** | 工具参数含双引号、反斜杠、内嵌代码块时 JSON 易畸形导致并行调用漏抓 | **已上线**：`L3` 免转义 Heredoc（`@call`/`@arg`/`<<<RAW ... RAW>>>`）+ `"code"/"script"/"expression"/"source"` 畸形恢复 + `L4` 二跳救援 |
| **C. Thinking 通道** | **C1. `deepseek-pro` `thinking=True` 后 0 正文（70/70 历史样本）** | 80% 为 1A（思考后吐原生 DSML 被上游吞空）；20% 为 1B（漏写 `</think>` 把完整 ```` ```action ```` 写进 `reasoning_content`） | **已上线**：`L2` `Action:` 着陆垫 + `1B` 零重试捞回 + `GENAI_RETRY_DISABLE_THINKING=1` 首次重试即降级 `thinking=False`（保 Prefix Cache，100% 一次恢复） |
| **C. Thinking 通道** | **C2. `reasoning_content` 全量缓冲导致高 TTFT 与 300s `499` 超时** | 工具模式下原逻辑把整段思考攒到正文出现或流结束才吐首帧，深思考（2K–30K token）静默 60–300s | **已上线**：仅对前 80 字符保留 `1B` 打捞窗口，越过即实时流式透传（`GENAI_STREAM_REASONING=1`）；`deepseek-pro` TTFT p50 **`27.4s → 2.76s`** |
| **C. Thinking 通道** | **C3. 低 reasoning / 思考静默后规划内容泄入正文并无工具早停** | 规划散文突破 220 字 hold-back 提前 flush，事后正则/裁判无法撤回 | **已上线**：正向续接契约（`Action:` 着陆垫 + 1-Pos/1-Neg 平衡 few-shot）从源头消除 `plan_prose_stop` |
| **D. 语义失稳** | **D1–D5. 历史脏格式传染、伪造 `<system-reminder>`、短前言早停、重复死循环、纯标点停** | 长上下文自回归模仿与退化 | **已上线**：单条历史去污 + 流内假通知/重复循环/纯标点熔断 + 两级 `B+A2` 前言裁判 + `Agent` 签名上限提至 360 字符 |
| **E. Prefix Cache** | **E1. 代理侧前缀抖动（工具乱序、中途 `role="system"`、重试改 `system`）** | 工具表未排序、末尾中途 `system` 导致 `<system-update>` 丢失或尾锚点泄漏进历史 | **已上线**：确定性 `_sort_tools()` + 幂等 `coerce_mid_conversation_system_messages()` + `GENAI_RETRY_REWRITE_SYSTEM=late`；`qwen-instruct` 热命中 **97.8%–99.9%** |
| **E. Prefix Cache** | **E2. 上游不返回 `cached_tokens`（`deepseek-pro` / `chatglm` / `Kimi-k3`）** | 仅 `qwen-instruct` 与 Azure 上报 `prompt_tokens_details.cached_tokens`，其余模型客户端始终显示 0 | **已上线**：`provider/prefix_cache.py` 通过本地 64-token LCP + 真实上游 `upstream_ttft_ms` 判定 `hit / partial / miss` 并规范输出到三端 `usage` |

---

## 三、桥接协议对照实验与文献依据（445 + 200 次 `tool_retries=0` 实测）

为根治规划早停（C3）、思考后空正文（C1）与大段代码 JSON 转义失误（B4），基于真实失败样本构造了 7 组固定 Fixture（含 7 条规划早停、`<fn_mcp__node_repl__js>`、多余 `}`+EOS 幻觉、3 路并行 JS、thinking-empty 与 2 组纯文本负例对照），在 `tool_retries=0` 下完成两轮共 **645 次** 串行实测。

### 3.1 第一轮：基础桥接模板对比（445 次，`tool_retries=0`）

| 桥接方案 | 总通过率 | 首轮工具命中 | 负例准确率 | `plan_prose_stop` | `empty_dsml` | `malformed` | `FP` | Prefix Cache (`qwen`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T0_prod_actual`（旧现网：`Kimi=xml`） | 79.1% (53/67) | 73.5% | 94.4% | 2 | 8 | 0 | 1 | 99.1% |
| `T1_plan_act`（`<plan>` → ```` ```action ````） | 77.9% (53/68) | 70.0% | **100.0%** | 5 | 7 | 0 | **0** | 75.4–99.6% |
| `T2_json_envelope`（单 JSON 信封） | 64.7% (44/68) | 54.0% | 94.4% | 4 | 10 | **7** | 1 | 83.3–100% |
| `T3_invoke_xml`（`<invoke><parameter>`） | 60.3% (35/58) | 48.8% | 93.3% | **11** | 8 | 2 | 1 | 99.3% |
| **`T4_adaptive_fs`（正向续接 + `qwen` 豁免 few-shot）** | **84.8% (56/66)** | **85.4%** | 83.3% | **0** | 7 | 1 | 2 | **93.6–99.8%** |

核心结论：
- `<invoke>` XML 反向激活模型原生 XML/DSML 权重，引发大量上游剥离；
- 单 JSON 信封在大段代码/Edit 上转义脆裂且破坏纯文本流式；
- `T4_no_fewshot` 消融证明：**三个思考模型需静态 few-shot 压零规划早停，而 `qwen-instruct` 必须豁免 few-shot**（`13/18 → 17/18`，保 99%+ Prefix Cache）。

### 3.2 第二轮：文献启发方案对比（200 次，`tool_retries=0`）

结合结构化输出与推理模型研究结论（Tam et al. EMNLP 2024 `2408.02442` 指出严苛 JSON 约束损害推理；Aider 2024 与 CodeAct `2402.01030` 提出免 JSON 转义分体载荷；负向禁令“粉红大象效应”提示应采用 100% 肯定式指令与平衡正负示例；DeepSeek-R1/V3.2 思考后锚定规律），测试 `L1`–`L4`：

| 方案 | 总通过率 | 首轮工具命中 | 负例准确率 | `plan_prose_stop` | `empty_dsml` | `malformed` | `FP` | Prefix Cache (`qwen`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T4_adaptive_fs`（基线） | 84.8% (56/66) | 85.4% | 83.3% | 0 | 7 | 1 | 2 | 99.8% |
| `L1_no_pink_balanced`（去粉红大象 + 1-Pos/1-Neg） | 81.6% (62/76) | 75.0% | 95.8% | 2 | 5 | 1 | 1 | 99.9% |
| **`L2_landing_pad` + `L1_qwen`（`Action:` 着陆垫）** | **89.4% (59/66)** | 83.3% | **100.0% (24/24)** | 1 | **3** | 2 | **0** | **99.9%** |
| **`L3_split_heredoc`（3 思考模型，严格）** | **90.0% (27/30)** | 87.5% | **100.0% (6/6)** | **0** | **1** | 2* | **0** | — |
| **`L3_split_heredoc`（叠加现有解析回退）** | **96.7% (29/30)** | **95.8%** | **100.0% (6/6)** | **0** | **1** | **0** | **0** | — |

*\*注：`L3` 严格口径的 2 例为 `Kimi-k3` 合法原生 `<|open|>call`，现有 `parsing.py` 原样无损解析。*

- **`L2` 着陆垫破冰 `deepseek-pro thk=1`**：`deepseek-pro` 在 `thinking=True` 下总通过率 `+23.1 pp`（`61.1% → 84.2%`），`empty_dsml` 腰斩，4 模型负例 **24/24（0 FP）**。
- **`L3` 免转义 Heredoc 根治大段代码破 JSON**：`@call` / `@arg` / `<<<RAW ... RAW>>>`（支持内嵌 ```` ```python ```` 围栏不截断外层 ```` ```action ````）在 `chatglm` 上达成 **10/10（100%）**、`deepseek-pro thk=1` **9/10（90%）**。
- **`L4` 畸形块二跳格式救援（`provider/format_rescue.py`）**：严格由 `looks_like_attempted_tool_syntax()` 门控（纯文本负例 `0/3` 误触、零网络开销），对真实畸形块 **5/5（100%）救回**（中位耗时 `500 ms`，`4s` 超时 fail-open）。

最终上线组合为 **Ultimate Combo (A1)**：`deepseek-pro` / `chatglm` / `Kimi-k3` 启用 `L2 + L3` + 1-Pos/1-Neg 平衡 few-shot，`qwen-instruct` 保持 `L1` 无 few-shot，全链路叠加 `L4`、中途 `system` 缓存修复与 `GENAI_RETRY_DISABLE_THINKING=1`。

---

## 四、线上生产流量诊断与 TTFT 10× 下降实测

基于下游代理 4 天持久化统计（`2026-12-22 03:19` – `2026-12-26 01:54`，共 **6,910** 条请求）：

1. **错误率大幅下降**：剔除停机拒连后，真实错误率降至 **`deepseek-pro` 1.14%**（修前 9.9%）、**`chatglm` 0.65%**（修前 9.6%）、**`qwen-instruct` 4.92%**（修前 29.6%）、**`Kimi-k3` 5.13%**（修前 17.4%）。
2. **`thinking=False` 自适应回退统计**（44 小时日志 `1,129` 次请求）：仅 `deepseek-pro` 触发 **86 / 664（12.95%）**，且 **86 / 86（100%）** 在第 1 次非思考重试即成功恢复（另有 4 次由 `1B` 思考内打捞 0 重试恢复）；`chatglm` / `Kimi-k3` / `qwen-instruct` 均为 **0%**。
3. **TTFT 根因定位与优化实测**：
   - **头号根因（占 `TTFT ≥ 30s` 的 64.8%，并导致全部 95/95 次 300s `499` 客户端超时）**：工具模式下整段 `reasoning_content` 被全量缓冲在 `pending_reasoning` 中，叠加上线 A1 后 `deepseek-pro` 深度思考（`≥2,000` tokens）占比从 7.5% 升至 40.4%，导致 `TTFT/Lat` 达 `0.925–0.953`。
   - **次要本地开销（1–2.2s）**：368/715 次含图请求超过旧 64 条图片 LRU 上限，每轮全量重解码与重复 WebP 转码。
   - **上线实时流式思考（80 字符 `1B` 窗口）+ 2,048/512 分级图片缓存后的实盘对比**：

| 指标 | 优化前（`12-22` – `12-26 02:15`） | 优化后（`12-26 02:15` – `04:38` 实盘） | 改善幅度 |
| :--- | ---: | ---: | ---: |
| `deepseek-pro` TTFT p50 | 27,360 ms | **2,761 ms** | **-89.9% (10×)** |
| `deepseek-pro` TTFT p90 | 132,753 ms | **8,676 ms** | **-93.5% (15×)** |
| `deepseek-pro` 300s `499` 超时 | 95 次（100% 0 首字） | **0 次** | **归零** |
| `chatglm` TTFT p50 / p90 | 3,519 ms / 9,507 ms | **1,060 ms / 2,779 ms** | **-70% (3.4×)** |
| 340 图（320 PNG + 20 WebP）次轮预处理 | 1,080–2,220 ms（LRU 抖动） | **7.7 ms**（0 Pillow / 0 b64decode） | **>140×** |

---

## 五、精确本地 Token 计数与 TTFT 驱动的模拟 Prefix Cache

### 5.1 本地精确 Token 计数（`provider/token_count.py`）

- 对应平台实际部署模型内置真实 tokenizer（`tokenizer_assets/`：`GLM-5.3-Flash`、`Qwen-3.8`、`DeepSeek-V4.1-Flash`、`Kimi-K3.1-Pro` tiktoken、Azure `o200k_base`），缺失时回退正则估算。
- 新增 8,192 条按 `(model, blake2b_16(text))` 缓存的线程安全 LRU，将 1,500+ 条长对话（477K tokens）的次轮计数 + 前缀指纹构建耗时从 `~320 ms` 压降至 **`16.5 ms`**。

### 5.2 模拟 Prefix Cache 原理（`provider/prefix_cache.py`）

上游仅对 `qwen-instruct` 和 Azure 返回真实 `prompt_tokens_details.cached_tokens`（且均严格按 64-token KV 块对齐）。对其余模型，代理采用两阶段估计：

1. **前缀上界计算（LCP）**：按模型维护近期已成功请求的轻量指纹 LRU（默认 64 条、TTL 600s），执行整条消息精确匹配 + 首条分歧消息 1,024 字符切块匹配（兼容跨轮剥离临时 `ACTION_TAIL_ANCHOR` 及穿插短子任务），向下取整至 64-token 块边界得到候选缓存量 `candidate`。
2. **上游真实 TTFT 判定**：在 `iter_genai_stream` 中精准测量成功当次 `requests.post` 到首个原始 SSE token 的纯上游耗时 `upstream_ttft_s`（不受信号量排队、`prepare_ms`、历史失败重试和输出缓冲影响），结合各模型实测校准的冷/热 prefill 参数（`chatglm` ~11k tok/s、`deepseek-pro` ~15k tok/s、`Kimi-k3` ~12k tok/s；含多图开销 `0.04s/图` 与纯冷请求在线 EMA 校准）：
   - $T_{\text{hit}} = B_{\text{eff}} + \frac{P - C}{R_{\text{cold}}} + \frac{C}{R_{\text{cache}}}$，$T_{\text{miss}} = B_{\text{eff}} + \frac{P}{R_{\text{cold}}}$
   - 若 $\text{span} = T_{\text{miss}} - T_{\text{hit}} \ge 1.2\text{s}$：
     - $T_{\text{obs}} \le T_{\text{hit}} + 0.45 \cdot \text{span}$ → `hit`（全额报告 `candidate`）
     - $T_{\text{obs}} \ge T_{\text{hit}} + 0.80 \cdot \text{span}$ → `miss`（报告 `0`，精准识别上游负载均衡打到冷副本）
     - 介于两者之间 → `partial`（按线性比例折算并 64-token 对齐）
   - 若上游已返回真实 `cached_tokens`，始终原样保留上游真值。

### 5.3 实盘验证（`chatglm`，唯一 `60.5K` token 前缀 3 轮连测）

| 轮次 | 路由与场景 | `prompt_tokens` | `candidate` | 真实 `upstream_ttft_ms` | 判定状态 | 输出缓存字段 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Turn 1 | `/v1/chat/completions`（冷启动） | 60,471 | 0 | 5,062 ms | `no_prefix` | `cached_tokens: 0` |
| Turn 2 | `/v1/chat/completions`（命中热副本） | 60,479 | 60,416 | **450 ms** *(预期命中 833ms / 未命中 5745ms)* | **`hit`** | **`cached_tokens: 60416` (99.9%)** |
| Turn 3 | `/v1/messages`（上游均衡到冷副本） | 60,479 | 60,416 | **5,118 ms** | **`miss`** | `input_tokens: 60479`（未虚报） |

---

## 六、回归测试与验证汇总

| 测试文件 | 覆盖范围 | 结果 |
| :--- | :--- | :--- |
| `tests/test_ultimate_bridge_unit.py` | Anti-Pink-Elephant、L2/L3 Heredoc 内嵌围栏、1-Pos/1-Neg、中途 `system` 缓存修复、L4 格式救援 | 全部通过 |
| `tests/test_chat_stream_unit.py` | 实时思考流式透传（三端）、80 字符 `1B` 分片打捞、`retry=1` `thinking=False` 回退、前缀去污 | 全部通过 |
| `tests/test_prefix_cache_unit.py` | 多轮/穿插/尾锚点 LCP、TTFT `hit/partial/miss`、多图修正、上游真值保护、三端 `usage` 输出 | 全部通过 |
| `tests/test_image_sanitize_unit.py` | WebP/BMP/TIFF/ICO 转码、坏图降级/400、400 图 0 Pillow/0 `b64decode` 分级 LRU 与淘汰 | 全部通过 |
| `tests/test_upstream_error_passthrough_unit.py` | 零静默 5xx 重试、三路 `prime_sse_generator`、UTF-8 摘要与脱敏防泄漏 | 全部通过 |
| 其余既有单测（parsing / prompts / anthropic / responses / json / sol / techpie） | 全协议兼容性与历史回归 | 全部通过 |
| **合计** | **`.venv/bin/pytest -q`** | **214 passed in 2.81s** |
