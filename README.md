> **现状说明**：精确本地 Token 计数（匹配各模型真实 tokenizer）与基于前缀匹配 + 上游 TTFT 的模拟 Prefix Cache 呈现现已支持（`qwen-instruct` / Azure 继续优先透传上游真实 `cached_tokens`）。非 Azure/xinference 模型受上游平台限制，仍仅支持布尔 `thinking` 开关，不支持精确推理档位（Azure/GPT-6.x 支持透传 `reasoning_effort`）。

# GenAI2OpenAI

将上海科技大学 GenAI 平台接入 Claude Code、Codex CLI 等客户端的代理服务，同时提供 Anthropic Messages、OpenAI Chat Completions 与 OpenAI Responses 三种接口。

A proxy that connects ShanghaiTech's GenAI platform to Claude Code, Codex CLI and other clients, exposing the Anthropic Messages, OpenAI Chat Completions and OpenAI Responses APIs.

## 快速开始

### 1. 安装

```bash
pixi install
```

### 2. 配置环境变量

在项目根目录创建 `.env`（可复制 `.env.example`），例如：

```dotenv
GENAI_TOKEN=学号@密码
PORT=31100
API_FORMAT=both
```

`GENAI_TOKEN` 也可以填写 JWT。`.env` 已被 Git 忽略，不会提交凭据；图片上传所需的令牌由代理从前端脚本自动获取，无需手工配置。

### TechPie 无密码登录（可选）

`GENAI_TOKEN` 支持三种模式：

| 模式 | 填写方式 | 说明 |
|------|----------|------|
| `techpie` | `GENAI_TOKEN=techpie` | 无密码登录，通过本机 TechPie 的 CAS TGT 换取 GenAI JWT，自动续期 |
| JWT | `GENAI_TOKEN=eyJ...` | 静态 JWT（三段式），过期后需手动更换 |
| 凭据 | `GENAI_TOKEN=学号@密码` | 使用 CAS 账号密码自动登录与续期 |

`techpie` 模式依赖外部项目 [techpie-bridge](https://github.com/nemoiwkryang/techpie-bridge)（独立于本仓库）动态加载 `techpie_session.py`，并要求：

- 本机已安装并登录 TechPie 桌面端（[HeZeBang/TechPie-flutter](https://github.com/HeZeBang/TechPie-flutter)，凭据由其自身存储，本项目不接触你的 TechPie 账号密码）；
- gnome-keyring 已解锁（TechPie 的 CAS TGT 存于 keyring）；
- 已克隆 techpie-bridge 仓库并通过 `TECHPIE_SCRIPTS_DIR` 指定其 `scripts` 目录。

安装与配置示例：

```bash
git clone https://github.com/nemoiwkryang/techpie-bridge ~/techpie-bridge
# 写入 .env 或 shell 配置：
#   export TECHPIE_SCRIPTS_DIR=~/techpie-bridge/scripts
```

未设置 `TECHPIE_SCRIPTS_DIR` 时，默认查找 `~/.agents/skills/shanghaitech-updates/scripts`；若该路径下也不存在 `techpie_session.py`，登录会报错并给出上述指引（`start_techpie.sh` 启动时同样会打印警告）。不需要此模式时，将 `GENAI_TOKEN` 改为 JWT 或 `学号@密码` 即可。

可选环境变量（工具调用桥接、流式思考、模拟缓存与重试控制，完整列表见 `.env.example`）：

```dotenv
# 工具调用协议：auto 下 chatglm / deepseek-pro / qwen-instruct / kimi-k3 走 ```action 协议
GENAI_TOOL_PROTOCOL=auto
GENAI_ACTION_TOOL_MODELS=chatglm,deepseek-pro,qwen-instruct,kimi-k3
GENAI_JSON_TOOL_MODELS=
GENAI_INVOKE_TOOL_MODELS=

# 按模型启用的 action 桥接子特性（qwen-instruct 保持 L1 纯 JSON-in-action 无 few-shot，保护 99.9% Prefix Cache）
GENAI_ACTION_HEREDOC_MODELS=deepseek-pro,chatglm,kimi-k3       # L3 @call/@arg/<<<RAW ... RAW>>> 免 JSON 转义载荷
GENAI_ACTION_LANDING_PAD_MODELS=deepseek-pro,chatglm,kimi-k3   # L2 Action: <intent> 首行着陆垫
GENAI_ACTION_FEW_SHOT_MODELS=deepseek-pro,chatglm,kimi-k3      # 静态 1-Pos/1-Neg 平衡 few-shot（Prefix Cache 友好）

# 思考流式与自愈重试
GENAI_STREAM_REASONING=1           # 越过 80 字符 1B 思考内打捞窗口后实时流式透传 reasoning_content（大幅降低 TTFT）
GENAI_EMPTY_TOOL_RETRIES=6         # 空正文 / 退化早停 / 短前言重试上限
GENAI_RETRY_DISABLE_THINKING=1     # reasoning-only 空正文第 1 次重试即降级 thinking=False（保 Prefix Cache）
GENAI_RETRY_REWRITE_SYSTEM=late    # 第 4 次重试起才改写 system（保护前 3 次重试的 KV Prefix Cache）
GENAI_MODEL_CONCURRENCY=3          # 单模型并发上游请求上限

# 短前言两级裁判 & L4 畸形块二跳格式救援
GENAI_PREAMBLE_JUDGE_MODE=llm      # llm (qwen-instruct 1-token + 纯 Python A2 降级) | local | regex | off
GENAI_FORMAT_RESCUE_MODE=llm       # 仅在检测到残缺工具语法且本地解析失败时调用 qwen-instruct 挽救

# 模拟 KV Prefix Cache（仅上游未返回 cached_tokens 时生效，实盘真值优先）
GENAI_SIMULATED_CACHE=1
GENAI_SIMULATED_CACHE_BLOCK_SIZE=64
GENAI_SIMULATED_CACHE_TTL=600

# PAID/Azure 模型（如 GPT-6.2-Sol）单独收紧重试与加法总请求预算
GENAI_PAID_EMPTY_TOOL_RETRIES=1
GENAI_PAID_RATE_LIMIT_RETRIES=1
```

**Ultimate Combo (A1) 工具调用桥接要点**（详见 [docs/investigation/07-bridge-ttft-and-cache-optimization.md](docs/investigation/07-bridge-ttft-and-cache-optimization.md)）：
- 四个免费主力模型（`deepseek-pro`、`chatglm`、`Kimi-k3`、`qwen-instruct`）全部纳入 `action` 协议，并采用 100% 肯定式 Anti-Pink-Elephant 提示词（不再拼写禁用标签字面值，消除反向诱导）。
- 对三个思考模型（`deepseek-pro`、`chatglm`、`Kimi-k3`）启用 **`L2` `Action: <intent>` 着陆垫 + `L3` `@call`/`@arg`/`<<<RAW ... RAW>>>` 免 JSON 转义 Heredoc + 静态 1-Pos/1-Neg 平衡 Few-Shot**；`qwen-instruct` 保持 **`L1` 纯肯定式 JSON-in-action（无 few-shot）**以维持 **99%+ Prefix Cache** 命中率。
- 解析层同时完整兼容 Heredoc、JSON-in-action、`<fn_call>`、`<invoke>`、Kimi 原生 `<|open|>call`、DSML 变体及受 `allowed_tool_names` 门控的 `<fn_<tool>>` 回退，并对大段代码/多闭合 `}`/GLM 尾部幻觉做容错；本地解析仍失败且命中残缺工具语法时由 **`L4` 2-Hop 格式救援**（`qwen-instruct`, 4s fail-open）挽救。
- 全链路保证 Prefix Cache 稳定：工具按名确定性排序、`tool_choice` 与临时尾锚点只挂在当轮 `chatInfo`、中途 `role="system"` 统一幂等转为 `<system-update>`、历史 assistant 单条确定性去污。

### 3. 启动代理

配置 `.env` 后可直接启动：

```bash
pixi run serve
```

命令行参数可以覆盖 `.env` 中的设置：

```bash
pixi run serve --port 31200 --api-format anthropic
```

也可以直接运行任意 `pixi run python main.py ...` 命令。

手动获取 JWT：前往 [GenAI 对话平台](https://genai.shanghaitech.edu.cn/)，F12 打开 Network，发送消息后从 `chat` 请求头中复制 `x-access-token`。

### 4. 配置 Claude Code

设置环境变量（写入 `~/.bashrc` 或 `~/.zshrc`）：

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:31100"
export ANTHROPIC_AUTH_TOKEN="local-proxy"   # 如果设了 --api-key，改成同一个值
export ANTHROPIC_MODEL="chatglm"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="MiniMax-M1"
export ANTHROPIC_DEFAULT_SONNET_MODEL="deepseek-pro"
export ANTHROPIC_DEFAULT_OPUS_MODEL="chatglm"
export ANTHROPIC_REASONING_MODEL="MiniMax-M1"
```

### 5. 配置项目设置（减少权限弹窗）

在项目根目录创建 `.claude/settings.json`：

```json
{
  "permissions": {
    "allow": [
      "Bash(pixi run *)",
      "Bash(python *)",
      "Bash(curl *localhost*)"
    ]
  }
}
```

### 6. 启动

```bash
claude
```

### 7. 配置 Codex CLI

Codex CLI 默认走 OpenAI Responses API（`wire_api = "responses"`），编辑 `~/.codex/config.toml`：

```toml
model = "chatglm"                 # 必须填 GenAI 平台真实的模型 id（aiType），代理不做映射
model_provider = "genai"
disable_response_storage = true   # 代理不提供服务端会话存储

[model_providers.genai]
name = "ShanghaiTech GenAI"
base_url = "http://127.0.0.1:31100/v1"   # 注意要带 /v1，Codex 会请求 {base_url}/responses
wire_api = "responses"
```

可选：`model_reasoning_effort` 对普通 xinference 模型映射成 GenAI 的布尔思考开关（`none` 关闭，其余受支持值开启）；对 `rootAiType=azure` 或模型元数据 `thinkingField=reasoning_effort` 的模型（如 GPT-6.2-Sol）则映射为顶层 `reasoning_effort` 透传（`xhigh`→`high`，`none`→`minimal`）。上游返回的思考内容会以 `response.reasoning_summary_text.delta` 事件透传；Sol 的隐藏 reasoning 不返回正文，但会计入上游 `usage.completion_tokens_details.reasoning_tokens` 并写入代理日志。

如果你想改用 Chat Completions 接口，把 `wire_api` 改成 `"chat"` 即可。

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--token` | `techpie`、JWT 令牌或 `学号@密码`（也可写入 `.env` 的 `GENAI_TOKEN`） | — |
| `--port` | 服务监听端口（也可写入 `.env` 的 `PORT`） | `31100` |
| `--api-key` | 客户端认证密钥（也可通过 `API_KEY` 环境变量设置） | 无 |
| `--api-format` | `openai`、`anthropic` 或 `both`（也可写入 `.env` 的 `API_FORMAT`） | `both` |
| `--debug` | 启用详细日志输出 | 关闭 |

## 特性

- **Claude Code 兼容** — 提供 Anthropic Messages API，支持 `tool_use/tool_result` 转换与扩展思考（thinking）块，可直接接入 Claude Code
- **Codex CLI 兼容** — 提供 OpenAI Responses API，支持 `function_call`、`custom_tool_call`（如 apply_patch）与 reasoning summary 事件
- **OpenAI 兼容** — 同时提供 OpenAI Chat Completion API，支持 Cursor、Continue 等客户端
- **Tool Calling（Ultimate Combo A1）** — 通过 Prefix-Cache 友好的 `Action:` 着陆垫 + 免转义 Heredoc / JSON 动作协议、两级短前言语义裁判（`B + A2`）与 `L4` 畸形块二跳救援实现高可靠 function calling
- **实时思维链透传与低 TTFT** — 上游 `reasoning_content` 在越过 80 字符 `1B` 打捞窗口后即实时流式透传（不再整段缓冲），同时提供 `1B` 思考内工具打捞与 `retry=1` 自适应 `thinking=False` 脱困
- **精确本地 Token 计数与模拟 Prefix Cache** — 内置匹配各模型的 tokenizer（带按消息摘要 LRU 缓存），并对上游未上报缓存的模型通过 64-token LCP 前缀匹配 + 真实上游 `upstream_ttft_ms` 判定 `hit / partial / miss`，规范输出到 Chat / Anthropic / Responses 三端 `usage`（上游已上报真实 `cached_tokens` 时优先原样透传）
- **多模态图片规范化与分级缓存** — 自动清理 base64 空白/URL-safe 编码、校验真实魔数与 MIME，将上游拒收的 `WebP/BMP/TIFF/ICO` 确定性转码为 `PNG/JPEG`；2,048 条轻量直通表 + 512 条转码 LRU 消除多图会话抖动，历史坏图自动占位降级、当前轮坏图返回 HTTP `400`
- **上游错误零静默重试直通透传** — 三条流式接口均在提交 HTTP `200` 前预拉首帧（`prime_sse_generator`），上游 `502/503/504/4xx` 或非 JSON worker 报错直接返回真实 HTTP 状态码、UTF-8 脱敏错误摘要与诊断响应头，交由下游代理决策重试
- **自动登录与刷新** — 支持 `techpie` 无密码 CAS TGT 换票、静态 JWT 与学号密码自动登录续期
- **动态模型列表** — 自动从 GenAI 平台拉取可用模型，`/v1/models` 额外返回图片、文档、搜索、思考开关的 `capabilities`
- **图片与文档输入** — 三种 API 都支持 URL/base64 图片、内联或 URL 文档；保留历史图片，解析历史文档以延续上下文
- **联网搜索** — 映射网页的 `netGo`，保留正文来源链接，并追加独立标注的补充检索结果
- **思考开关** — 支持 `thinking` 布尔值及各客户端的推理参数映射（Azure 模型透传 `reasoning_effort`），按上游实际返回透传思考内容

## 图片、文档、联网搜索与深度思考

三种 API 共用附件上传及功能参数处理，流式和非流式均可使用。模型是否返回思考、是否能读取图片仍取决于上游；代理不生成或伪造思考内容。

### 控制参数

| 功能 | Chat Completions | Anthropic Messages | OpenAI Responses |
|---|---|---|---|
| 开启思考 | `"thinking": true` 或 `"reasoning_effort": "high"` | `"thinking": {"type": "enabled", "budget_tokens": 1024}`，也支持 `adaptive` | `"reasoning": {"effort": "high"}` |
| 关闭思考 | `"thinking": false` 或 `"reasoning_effort": "none"` | `"thinking": {"type": "disabled"}` | `"reasoning": {"effort": "none"}` |
| 开启搜索 | `"web_search": true` 或 `"web_search_options": {}` | `"web_search": true` 或声明 `web_search_20250305` 等搜索工具 | `"web_search": true` 或 `"tools": [{"type": "web_search"}]` |

三个接口均支持扩展字段 `thinking: true/false` 和 `web_search: true/false`。显式布尔值优先于其他映射；未传思考参数时保留上游默认行为。`minimal/low/medium/high/xhigh` 均只映射为开启，不能控制真实思考档位；`budget_tokens` 也不限制平台思考预算，会记日志说明。

搜索工具声明在这里用于启用平台搜索，**不实现 OpenAI/Anthropic 原生托管搜索工具的事件生命周期、工具结果块、地域筛选或搜索次数预算**。`tool_choice: "none"`（Anthropic 的 `{"type":"none"}` 同理）会关闭由工具声明启用的搜索；显式 `web_search: true` 仍然生效。

例如，通过 Chat 同时开启搜索和思考：

```bash
curl http://127.0.0.1:31100/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-pro",
    "messages": [{"role": "user", "content": "查找上海科技大学图书馆官网并简要介绍"}],
    "thinking": true,
    "web_search": true,
    "stream": true
  }'
```

### 图片与文档格式

| 输入 | Chat Completions 内容块 | Anthropic 内容块 | Responses 内容块 |
|---|---|---|---|
| 图片 URL / data URL | `{"type":"image_url","image_url":{"url":"https://… 或 data:image/png;base64,…"}}` | `{"type":"image","source":{"type":"url","url":"https://…"}}`，或 `source.type=base64`、`media_type`、`data` | `{"type":"input_image","image_url":"https://… 或 data:image/png;base64,…"}` |
| 内联文档 | `{"type":"file","file":{"filename":"note.pdf","file_data":"base64 或 data URL"}}` | `{"type":"document","title":"note.pdf","source":{"type":"base64","media_type":"application/pdf","data":"base64"}}` | `{"type":"input_file","filename":"note.pdf","file_data":"data:application/pdf;base64,…"}` |
| 文档 URL | `{"type":"file","file":{"file_url":"https://…/note.pdf"}}` | `{"type":"document","source":{"type":"url","url":"https://…/note.pdf"}}` | `{"type":"input_file","file_url":"https://…/note.pdf"}` |

Anthropic 还支持文本型文档 `source: {"type":"text","data":"文档正文"}`。只发送附件、没有文字时，代理会补上“请分析所附内容。”作为当前问题。

下面的 Python 示例通过 Chat 同时发送本地图片和文档；将文件路径换成自己的文件即可：

```python
import base64
from pathlib import Path
import requests

image = base64.b64encode(Path("picture.png").read_bytes()).decode()
document = base64.b64encode(Path("note.pdf").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:31100/v1/chat/completions",
    json={
        "model": "chatglm",
        "thinking": True,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "结合图片与文档回答我的问题"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
                {"type": "file", "file": {"filename": "note.pdf", "file_data": document}},
            ],
        }],
    },
    timeout=360,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"])
```

如配置了代理 `--api-key`，请求还需添加 `Authorization: Bearer <你的代理密钥>`。

图片直接交给上游读取：base64 图片以 data URL、网络图片以原始 URL 放入 `imageUrls`，不需要经过图片服务上传，也不需要 `width` / `height`。历史图片按网页协议保留在各自消息的多模态内容块中，合并文本块放在图片块之前；实测多轮图片追问可在 0.3 秒内正确回答。当前轮文档先上传并通过同一会话的 `fileIds` 引用；历史文档使用平台解析结果恢复为该轮的文本内容。客户端应在每次请求中发送完整历史及附件，不依赖平台网页会话自动续接。

单张内联图片须小于 20 MiB（base64 会使请求体约为图片的 4/3）；文档须小于 10 MiB，TXT、文本型 PDF 和 DOCX 已完成实际上传解析验证。扫描 PDF、表格及其他格式由平台解析器决定效果。每次请求会重新处理所带附件，暂不提供附件缓存、`/v1/files` 存储或 `file_id` 引用接口。图片与文档由平台侧解析，个别请求可能较慢（实测图片 0.3–1.8 秒，Anthropic 路径有过一次 27.5 秒），代理不会把慢当成失败，仍按 300 秒上游超时处理。

平台搜索正文与额外来源接口的编号可能不同，因此补充列表会单独标为“补充检索结果（独立于正文引用编号）”，不会伪造 `url_citation` 对应关系。补充检索失败时保留已经返回的正文与链接，并记录 warning。

日志会记录思考开关、搜索开关、附件数量、上传字节数、解析文本长度和准备耗时；不记录附件 base64、文档正文或上传凭据。文本 token 用量仍为估算，不包含准确的视觉计费量。

### Pi Agent 实际使用

Pi 0.85.1 屏蔽用户插件后的真实验证见 [PI_REAL_WORLD_VALIDATION.md](PI_REAL_WORLD_VALIDATION.md)，附有独立模型配置和请求记录。思考开关、联网搜索、原生文本读取已通过；单图一次正确但耗时约 259 秒，另一次 300 秒超时。Pi 的 `@PDF` 会按文本读取，不会自动生成文档上传请求；通过 Pi 原生 `!命令` 显式调用上传脚本后可以完成 PDF 问答。模型自动执行上传命令的尝试未通过，不能把代理支持文档等同于客户端直接支持 PDF 附件。

## 已知限制

- **令牌过期的恢复仍有缺口**：模型元数据与文档上传阶段遇到失效令牌时，实际观察到 HTTP 500 或流中断，尚未统一恢复与正确传播错误。本轮重启服务恢复了登录状态，详见 Pi 验证报告。
- **模型名完全透传**：请求里的 `model` 会直接作为 GenAI 平台的 `aiType` 发送，不做任何映射。请填写平台真实存在的模型 id。
- **无服务端会话状态**：Responses API 不支持 `previous_response_id`，也不做 response storage。客户端需要每轮发送完整历史（Codex 的 `disable_response_storage = true` 正好符合）。
- **Responses API 是兼容子集**：实现了 Codex / OpenAI Agents SDK 实际使用的 message、function_call、custom_tool_call、reasoning 与文本 delta 事件；web_search 声明会启用 GenAI 网页搜索，但不伪造原生托管工具事件，mcp、image_generation 等托管工具事件未实现。`response.completed` 会回显请求的 `tools` / `tool_choice` / `store` 等字段，但超出上下文上限时发出的是 `response.incomplete`。
- **Anthropic thinking 签名是占位值**：上游 GenAI 没有 Anthropic 意义上的签名，代理返回 `genai-compat-no-signature`。历史里的 thinking 块会被忽略，不会转发给上游。
- **图片以内联方式发送与自动规范化**：base64 图片会以 data URL 随请求体一并发送，体积约为原图的 4/3；代理通过 Pillow 校验并按真实格式修正 MIME，`PNG/JPEG/GIF` 零重编码直通，`WebP/BMP/TIFF/ICO` 确定性转码为 `PNG/JPEG` 并以分级 LRU 缓存（2,048 条轻量直通 + 512 条/128 MiB 转码结果），历史损坏图片降级为确定性文本占位、当前轮损坏图片返回 HTTP `400`。
- **只有独立 reasoning 字段会被结构化透传**：`reasoning` / `reasoning_content` 会映射到客户端思考字段；Anthropic 输出路径会过滤正文 `<think>...</think>` 标签，不伪造思考内容。非 Azure/xinference 模型仅支持布尔 `thinking` 开关，不支持精确推理档位或 `budget_tokens`。
- **工具调用由文本协议桥接模拟**：function calling 依赖 prompt 注入 + 多阶段文本解析（`action` Heredoc/JSON、`<fn_call>`、`<invoke>`、DSML 等）+ `L4` 畸形块救援；`tool_choice` 指定单个函数时会同步收窄输出层允许集合；若仍解析失败，退化为普通文本返回。
- **输出长度由代理本地强制**：上游不执行 `maxToken`，代理按估算 token 在本地截断（含思维链 token），命中上限时 Chat / Anthropic 分别返回 `length` / `max_tokens`。
- **Token 计数与模拟缓存口径**：`prompt_tokens` / `completion_tokens` 优先使用 `tokenizer_assets/` 下对应模型的本地 tokenizer 精确计算（含按消息摘要 LRU）；`cached_tokens` / `cache_read_input_tokens` 优先透传上游真值（如 `qwen-instruct`、Azure），上游未提供时由本地 64-token LCP 前缀匹配 + 真实上游 `upstream_ttft_ms` 判定 `hit / partial / miss`（不包含视觉 token 的精确上游计费量，可用 `GENAI_SIMULATED_CACHE=0` 关闭）。
- **上游超时与错误传播**：上游单次请求超时为 300 秒。三条流式接口在返回 HTTP `200` 之前会预拉首帧：连接前或首帧即出现的 `4xx/5xx`/网络异常/非 JSON worker 报错（如 `No available workers`）会直接以真实 HTTP 状态码与结构化脱敏 JSON 返回，且代理不对 5xx 做静默重试；流开始后的中途错误通过标准 SSE `error` 事件透传。

## 技术文档与调查报告

- 调查报告总索引：[docs/investigation/INDEX.md](docs/investigation/INDEX.md)
- **`genai-deepseek-pro` 公开基准与 Output Tokens 评测（2026-12-27）**：详见 [BENCH_deepseek_pro_eval.md](BENCH_deepseek_pro_eval.md)（原始汇总 JSON 见 [`validation/deepseek_pro_eval/`](validation/deepseek_pro_eval/)）。

| 基准 | 无思考（默认） | 开思考（`reasoning_effort="max"`） | 均 Output Tokens（无思考 → `max`） | 公开 `V4.1-Flash-1017` | 公开 `V4.1-Flash-1214` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond** (198) | 75.76% | **92.42%** | 582 → **3,994** | ~90.9% | ~92.2% |
| **AA-LCR v1.1** (100) | 59.00% | **87.00%** | 206 → **1,876** | ~84.0% | — |
| **MMMU-Pro** (1,730, 10 选 1) | 72.60% | **81.39%**\* | 385 → **3,077** | ~56.5%–77.0% | ~82.3% |
| **BFCL v3 AST** (1,240) | **80.97%**（宏 80.23%） | 80.56%（宏 **80.25%**） | 82 → **151** | — | — |

> \* MMMU-Pro 开思考含 38 题达 `max_tokens=16384` 截断；全部 3,268 题两组配置最终 0 API 报错，BFCL `bad_json=0`。

| 基准 | 模式 | Total Output Tokens | Avg | P50 | P95 | Max | 含 RC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond** (198) | no-think | 115,263 | 582.1 | 453 | 1,466 | 2,611 | 0 / 198 |
| **GPQA Diamond** (198) | `max` | **790,878** | **3,994.3** | 1,767 | 19,478 | 31,343 | 198 / 198 |
| **AA-LCR v1.1** (100) | no-think | 20,554 | 205.5 | 152 | 499 | 879 | 0 / 100 |
| **AA-LCR v1.1** (100) | `max` | **187,579** | **1,875.8** | 993 | 6,085 | 11,056 | 100 / 100 |
| **MMMU-Pro** (1,730) | no-think | 665,692 | 384.8 | 212 | 1,319 | 4,499 | 0 / 1,730 |
| **MMMU-Pro** (1,730) | `max` | **5,323,749** | **3,077.3** | 982 | 14,312 | 18,116 | 1,730 / 1,730 |
| **BFCL v3 AST** (1,240) | no-think | 101,945 | 82.2 | 58 | 176 | 768 | — |
| **BFCL v3 AST** (1,240) | `max` | **187,475** | **151.2** | 108 | 410 | 2,006 | — |
- 工具调用桥接演进（445 + 200 次实测）、TTFT 优化与模拟 Prefix Cache 设计：[docs/investigation/07-bridge-ttft-and-cache-optimization.md](docs/investigation/07-bridge-ttft-and-cache-optimization.md)
- 完整变更日志：[CHANGELOG.md](CHANGELOG.md)
- **兼容 GenAI 原生 DSML 标记**：部分模型会自行输出 `<｜DSML｜tool_call>`、`<｜DSML｜call>`、`<｜DSML｜_call>`、`<｜DSML｜ name="Tool">` 等 DSML 变体，代理会统一归一化为 `<tool_call>` 再解析；标签内的参数同时兼容 JSON 与 Python 字面量（单引号、`True`/`None`）。模型输出严重残缺时仍可能解析失败。

## 上下文探测工具

GenAI 平台上不同模型的上下文窗口不一样（128k ~ 1M 都有）。`context-probe` 工具用于**实测**某个模型的真实上下文长度，供 Claude Code 等前端安全地控制 prompt 大小。

原理是在输入**最前端**放一个唯一标记（`ZEBRA`），再让模型复述它；能复述说明整个上下文都被保留，后端拒绝时其报错信息通常会给出精确上限（如 `maximum context length is 524288 tokens`）。

```bash
# 定量探测指定模型（在列出的尺寸上打点）
pixi run context-probe --model chatglm --tokens 8192,131072,524288

# 自动二分找出模型的上限（推荐）
pixi run context-probe --model GPT-5.6-SOL --find

# 快速扫描所有对话模型（较慢，谨慎使用）
pixi run context-probe --all
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model` | 要探测的模型 id（与 `--all` 二选一） | — |
| `--all` | 扫描所有对话模型 | — |
| `--tokens` | 逗号分隔的目标 token 尺寸列表 | 一组基准值 |
| `--find` | 二分找出精确上下文上限 | 关闭 |
| `--low` / `--high` | `--find` 的搜索区间 | `8192` / `2097152` |
| `--max-output` | 每次探测的最大输出 token | `300` |
| `--timeout` | 单次请求超时（秒） | `300` |
| `--token` | `techpie`、JWT 或 `学号@密码`（覆盖 `.env` 的 `GENAI_TOKEN`） | — |

> 注意：`--find` 和较大的 `--tokens` 会向平台发送很大的请求体并消耗真实 token 额度；az 系列模型可能触发平台配额限制（报 `额度上限了`）。

### 非 GPT 模型上下文实测（2026-12-19）

经本地 31100 代理做分段大海捞针（每次随机生成三个暗号，埋在长历史约 10%、50%、90% 位置，问题不包含暗号，完整取回三个暗号才算成功），并逐模型多轮二分。以下边界半宽均小于 10K token，且最高成功档均完整召回三个暗号：

| 模型 | 上游明确上下文上限 | 最高成功召回的实际输入 | 二分边界估算（输入 ≤ 输出预算） |
|---|---:|---:|---:|
| `chatglm` | 1,048,576 | 1,040,662 | ≈1,044,619 ±3,957 |
| `deepseek-pro` | 1,048,576 | 1,040,618 | ≈1,044,597 ±3,979 |
| `qwen-instruct` | 524,288 | 516,689 | ≈520,489 ±3,800 |
| `Kimi-k3` | 185,978 | 176,374 | ≈181,176 ±4,802 |

- `chatglm` 与 `deepseek-pro` 在约 1.04M input token 时仍完整召回全部暗号；`qwen-instruct` 在约 517K input token 时仍成功。
- `Kimi-k3` 的平台 `maxToken` 元数据虽标为 1M，但上游实际报 `maximum allowed length (185978 tokens)`；300K 请求会被直接拒绝。
- 这里的「上游明确上下文上限」是平台返回的硬限制，包含输出预算；上表「二分边界估算」是按实际输入 token 定位的可读区间。
- 实测限制来自单条长消息的载荷校验，不是模型上下文上限：`size must be between 0 and 900000` 会在单条 user message 内容超过约 900K 字符时触发；同样的内容拆成多条历史消息后可通过。不要把旧的「四个模型统一 224K」结论当作上下文窗口。

EasyCLIProxyAPI（8317 → 31100）的 `shanghaitech-genai` 模型条目已按上游明确上限配置 `max-context-length`：`genai-chatglm` / `genai-deepseek-pro` 为 1,048,576，`genai-qwen-instruct` 为 524,288，`genai-kimi-k3` 为 185,978。

## 速度基准工具

`bench-speed` 工具通过本地代理（默认 `http://127.0.0.1:31100`）逐一向每个对话模型发流式请求，测量两个指标：

- **首字时间（TTFT）**：从发出请求到收到第一个内容或思维链增量。
- **正文首字时间**：从发出请求到收到第一个正文（非思维链）增量。
- **输出速度**：输出 token 数 ÷（总耗时 − 首字时间），即首字后的解码速度。

模型顺序执行以避免并发干扰，每个模型先预热再取多次中位数；输出 token 优先取流末尾 `usage.completion_tokens`。

```bash
# 扫描 /v1/models 里的全部对话模型
pixi run bench-speed

# 只测指定模型，次数与输出上限可调
pixi run bench-speed --models deepseek-chat,deepseek-pro --runs 5 --max-tokens 2048

# 把 Markdown 报告写入文件
pixi run bench-speed --output BENCH_speed.md
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--base-url` | 代理地址 | `http://127.0.0.1:31100` |
| `--api-key` | 代理 API key（或设置 `API_KEY` 环境变量） | — |
| `--models` | 逗号分隔的模型 id，默认取 `/v1/models` 全部对话模型 | — |
| `--runs` | 每个模型正式测量次数 | `3` |
| `--warmup` | 每个模型预热次数（不计入结果） | `1` |
| `--max-tokens` | 单次请求输出上限 | `512` |
| `--timeout` | 单次请求超时（秒） | `300` |
| `--prompt` | 测试用的用户消息 | 计数到 200 |
| `--output` | 把 Markdown 报告写入该文件 | — |

> 注意：被平台标记为不可用的模型（额度上限、`No available workers`）会在报告里记为失败，这不代表速度，而是上游状态。

## 致谢

本项目基于 [HeZeBang/GenAI2OpenAI](https://github.com/HeZeBang/GenAI2OpenAI) 开发，感谢原作者的工作。

## 许可

MIT License — 详见 LICENSE 文件。
