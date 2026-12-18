# GenAI 上游 Web API 选项调查（2026-12-18）

调查对象：`https://genai.shanghaitech.edu.cn` 网页端（登录态下获取）。使用仓库的 `auth.techpie_login.login_genai_via_techpie()` 取得 JWT（未打印、未保存到本报告；临时文件在 `/tmp/genai-probe/token`，权限 600，调查后可删除）。未修改仓库源码。

## 结论摘要

1. **网页前端只有两个请求侧开关：`thinking`（布尔）与 `netGo`（布尔）**；另有 `imageUrl`/`imageUrls`/`width`/`height`（当前轮图片）、`fileIds`（当前轮文档）与固定字段（`chatGroupId`、`aiType`、`rootAiType`、`maxToken`、`aiSecType`、`type`、`stream`、`chatInfo`、`messages`、`promptTokens`）。
2. **没有任何 effort / reasoning_effort / low-high 档位控件或字段**出现在前端 bundle 中；`reasoning_effort`、`thinkingField`、`chat_template_kwargs`、`modalities`、`effort`、`budget_tokens` 等字符串在全部 136 个 JS 资源中 0 命中（仅 `reasoning_content` / `reasoning` 用于解析 SSE 响应）。
3. `thinkingField`、`thinkingFieldType`、`thinkingFieldValue`（如 `reasoning_effort=high` / `{"thinking":true,"reasoning_effort":"high"}`）**只存在于模型元数据接口** `/htk/ai/aiModel/list`（以及 `/list/V2`），是平台服务器端把客户端布尔 `thinking` 映射到后端模型参数的配置；前端从未读取这三个字段。
4. 图片能力目前**没有独立的"启用/禁用图片"开关**：前端只根据当前模型 `status == "3"` 决定是否显示上传入口（`3==e.status` 渲染图片上传 a-upload），其余是文件上传校验（JPG/JPEG/PNG/WEBP/GIF、<20MB、多选）。模型列表当前 10 条：8 个聊天模型（status=3，可传图）+ 2 个生图模型（status=2，不能传图，走生图分支）。
5. 推理开关由模型元数据 `enableDeepThink == 1` 决定是否渲染"深度思考"标签（`a-checkable-tag`），请求中 `1==this.enableDeepThink && (g.thinking=this.deepThink)`——关闭也显式发送 `thinking:false`；Qwen-3.8 为 `enableDeepThink:0`，永远不发送 `thinking`。`enableDeepThink` 是唯一与思考相关的模型字段；没有 `enableImage`/`enableFile`/`enableNetGo` 之类字段。
6. 联网搜索：UI 有"联网搜索"标签（`tag1`），无元数据开关，请求始终带 `netGo:this.tag1`（false/true），前端不发送 `/chat/net/search`（该接口是后端 SSE 流之外由其它调用方/旧版触发；新版结论 SSE 内 `other` 事件已带 `netResults`）。

## 证据：前端 Bundle

- 主聊天页面 chunk：`/js/chunk-56d3a5e0.159bfa5b.js`（445 KB，含 `/htk/chat/start/chat` 请求构造、SSE 解析、上传与开关）。
- 生图 chunk：`/js/chunk-7b987b96.0082b71a.js` 等（status==2 模型，走 `/chat/start/chat` 的非 SSE JSON 请求，参数为 `size/quality/count/style/outputFormat/outputCompression/imageBase64/imageBase64List`）。
- 页面 HTML：`/`、`/dialogue`、`/dashboard/analysis` 均返回同一 SPA 壳（20621 字节，`window._CONFIG = {}` 由运行时填充，脚本从 `/js/app.197cb74b.js` + 136 个 chunk 加载）。
- i18n 文案在 `/js/app.197cb74b.js`：`deepThinking:"深度思考"`、`onlineSearch:"联网搜索"`、`shuai...`（生图）等；没有"思考强度/档位/effort"类文案。

### 请求构造（chunk-56d3a5e0 约 83900–84900 处，去混淆节选）

```js
var g = {
  chatInfo: r, messages: f, type: "3", stream: !0,
  aiType: this.aiType, aiSecType: "1", chatGroupId: this.chatGroupId,
  promptTokens: this.promptTokens ? this.promptTokens : 0,
  imageUrl: e.length ? e[0] : "", imageUrls: e,
  width: e.length ? this.imgWidth : "", height: e.length ? this.imgHeight : "",
  rootAiType: this.rootAiType, maxToken: this.maxTokens, netGo: this.tag1
};
t.length && (g.fileIds = t),
1 == this.enableDeepThink && (g.thinking = this.deepThink),
r || 1 != f.length || "system" != f[0].role || (g.chatInfo = f[0].content)
```

- `messages` 历史项：有图片时 `{role, content:[{type:"text",text}, {type:"image_url",image_url:{url,detail:"high"}}, ...]}`，否则 `content` 为字符串（约 83800 处）。
- 请求接口：`POST https://genai.shanghaitech.edu.cn/htk/chat/start/chat`，用 `@microsoft/fetch-event-source`，`headers: {Accept:"*/*","Cache-Control":"no-cache","Content-Type":"application/json","X-Access-Token":...}`（约 85235 处）。

### 选项渲染与状态（chunk-56d3a5e0 约 27700–30500、76500–78500）

- 联网搜索标签：`a-checkable-tag` → `handleChangeTag1(e){this.tag1=e}`。
- 深度思考标签：条件 `1==e.enableDeepThink`，`handleChangeDeepThink(e){this.deepThink=e}`，初始 `deepThink:!1`，切换模型时 `this.deepThink=!1`。
- 模型切换 `handleChange`：从 `/htk/ai/aiModel/list?pageNo=1&pageSize=999&showStatusList=2,3` 的 records 中读取 `aiType, rootAiType, status, imgUrl, enableDeepThink, descInfo`。
- 图片入口：`3==e.status` 时显示 `a-upload`（`accept=".png,.jpeg,.jpg,.webp,.gif"`、`multiple`、`data:{biz:"chat/image",uploadType:"local"}`、`action:uploadAction3`）；`handleBeforeUpload` 校验 MIME 与 `<20MB`；`uploadImageFile` 先 `compressImageFile`（最长边 2048、jpeg 0.88，<=1MB 才压缩）再 POST 到图片服务，返回 URL 拼 `uploadAction2 + url` 存入 `fileurls`/`imageUrl`。**没有单独的"图片开关"字段**；是否允许取决于模型 `status`。
- 文档入口：`j-upload`，`accept` 扩展名列表 `pdf,docx,txt,csv,xls,xlsx,ppt,pptx,html,htm,md,markdown,json,log`，`beforeNormalFileUpload` 检查扩展名，以及 `e.size/1024<20480`（即 <20MB，和 GENAI_WEB_CAPABILITIES.md 写的 10MB 不同——前端当前是 20MB 上限）；`uploadNormalFile` POST `uploadAction1`（`/htk/chat/upload/chat/file?chatGroupId=...&aiType=...`），表单 `file` + `biz=temp`，头 `X-Access-Token`；`upChange` 从响应 `result.fileId` 收集 `fileLists`，提交时 `t = fileLists.map(fileId)` 作为 `fileIds`。
- 历史加载：`/htk/ai/history/getByChatGroupId`，`/htk/ai/history/listByContentGroup`；`/htk/chat/net/search` 在当前 bundle 中 **无引用**（旧版调查记录过的接口在新版已由 SSE 的 `other` 事件 `netResults`/`contentId` 取代）；注意 `getDetail` 调用 `/htk/base-config/detail` 取得 `messageRound` 与 `maxTokens`。
- SSE 解析：`t.choices[0].delta.reasoning_content || delta.reasoning`、`t.content`、`t.result`、`t.other`（含 `promptTokens`,`netResults`,`contentId`）、`t.stage`（searching/searched）、`t.code==500` 错误、`t.error`。
- 图片生成分支（status=2 模型）：请求体 `{chatInfo, type:"3", aiType, aiSecType:"1", chatGroupId, size, quality, count, style, outputFormat, outputCompression, imageBase64, imageBase64List, rootAiType}`。

### 模型元数据（`/htk/ai/aiModel/list` 与 `/list/V2`，当前实测 10 条）

字段：`aiType, aiName, status, showStatus, rootAiType, enableDeepThink, thinkingField, thinkingFieldType, thinkingFieldValue, maxToken, descInfo, payType, promptPrice...`。

| aiName | aiType | status | enableDeepThink | thinkingField | thinkingFieldValue |
|---|---|---|---|---|---|
| GPT-6.2-Sol | `GPT-6.2-Sol` | 3 | 1 | `reasoning_effort` (String) | `high` |
| GPT-6.3-Astra | `GPT-6.3-Astra` | 3 | 1 | `reasoning_effort` | `high` |
| GPT-6.1-Terra | `GPT-6.1-Terra` | 3 | 1 | `reasoning_effort` | `high` |
| Kimi K3.1 Pro | `Kimi-k3` | 3 | 1 | `chat_template_kwargs` (json) | `{"thinking": true, "reasoning_effort": "high"}` |
| GPT-6-Luna | `GPT-6-Luna` | 3 | 1 | `reasoning_effort` | `high` |
| GPT-Image-2.5-Sunburst | `GPT-Image-2` | 2 | 0 | — | — |
| GLM-5.3-Flash | `chatglm` | 3 | 1 | `chat_template_kwargs` | `{"thinking": true, "reasoning_effort": "high"}` |
| Qwen-3.8 | `qwen-instruct` | 3 | 0 | — | — |
| DeepSeek-V4.1-Flash | `deepseek-pro` | 3 | 1 | `chat_template_kwargs` | `{"thinking": true, "reasoning_effort": "high"}` |
| GPT-Image-2.6-Sunburst | `GPT-Image-2.6` | 2 | 0 | — | — |

`/htk/base-config/detail` 返回 `maxTokens:16384, messageRound:30, studentQuota:35, picLimit:999, modelId, defaultQuota:99999`。

## 隐藏选项排查

在全部 136 个 JS 资源（12 MB，内存/temp 目录扫描）中检索：

- `effort` / `Effort`：0 命中
- `reasoning_effort`：0 命中（只出现在模型元数据 API JSON，不在 JS 源码中）
- `thinkingField` / `thinkingFieldValue`：0 命中
- `chat_template_kwargs`：0 命中
- `modalities` / `modality`：0 命中
- `budget` / `budget_tokens` / `thinking_level` / `deepThinkLevel`：0 命中
- `temperature` / `top_p` / `max_tokens`：0 命中（`maxToken` 仅作为请求字段从 `/base-config/detail` 读取并回传）
- `enableDeepThink`：11 处，全部用于渲染/提交布尔 `thinking`
- `reasoning`/`reasoning_content`：4 处，仅用于解析 SSE 响应
- `imageUrl(s)`：9 处，当前轮图片数组与历史消息内容块
- `netGo`：1 处（请求体）
- `fileIds`：1 处（请求体）
- `enableImage` / `enableFile` / `enableNetGo`：0 命中

结论：前端不存在隐藏的 effort 档位、思考预算、图片启用开关、或额外 modality 参数；所有与"是否思考"相关的选择由模型元数据 `enableDeepThink` 决定，且只能传布尔 `thinking`。模型档位（`thinkingFieldValue` 固定值）与 `reasoning_effort` 目前是平台配置，客户端不可在网页协议中调节（除非直接向 `/htk/chat/start/chat` 注入非网页字段，但这不在前端/元数据显示的公开协议内，本次未做注入探测）。

## 与 `GENAI_WEB_CAPABILITIES.md` 相比的新增/差异

1. 模型集合与命名已更新（GPT-6.2-Sol / GPT-6.3-Astra / GPT-6.1-Terra / GPT-6-Luna，GPT 的 `thinkingFieldValue` 从 `medium` 变为 `high`；原有 GPT-5.6 系列不在当前列表；Qwen-3.8 仍 `enableDeepThink:0`）。
2. 文档上传前端大小上限当前为 **20MB**（`e.size/1024<20480`），旧文档写 10MB；扩展名白名单为 `pdf,docx,txt,csv,xls,xlsx,ppt,pptx,html,htm,md,markdown,json,log`。
3. 当前 bundle 已不引用 `/htk/chat/net/search`，联网搜索结果通过 SSE `other` 事件里的 `netResults` 下发（`stage` 事件提示 searching/searched）；旧文档的 `newMessagea` 控制台错误在当前 chunk 中不存在（对应代码已改）。
4. 请求体固定字段得到完整确认：`chatInfo, messages, type:"3", stream:true, aiType, aiSecType:"1", chatGroupId, promptTokens, imageUrl, imageUrls, width, height, rootAiType, maxToken, netGo`，条件字段 `fileIds`, `thinking`。
5. 新增发现 `/htk/base-config/detail`（`maxTokens`、`messageRound`），以及模型列表 V2 接口 `/htk/ai/aiModel/list/V2`（返回字段相同）。

## 相关 URL 清单（已登录请求，响应非敏感）

- `GET /`、`/dialogue`、`/dashboard/analysis`：SPA HTML（20621B）
- `GET /js/*.js`：136 个 bundle（共 12,023,401B）
- `GET /htk/ai/aiModel/list?pageNo=1&pageSize=999&showStatusList=2,3`
- `GET /htk/ai/aiModel/list/V2?...`
- `GET /htk/base-config/detail`
- `POST /htk/chat/start/chat`（未实际发起，仅代码确认）
- `POST /htk/chat/upload/chat/file`（代码确认）
- `GET /htk/ai/history/getByChatGroupId`、`/htk/ai/history/listByContentGroup`（代码确认）
- `POST /htk/chat/convert2wav`、`/htk/chat/recognize`（语音，代码确认）

## 备注

- 未发出任何聊天/上传请求，未消耗模型额度；只做了 5 个 GET（3 页面 + 模型列表 + base-config；模型列表仅 1 次 + V2 1 次）和 136 个静态 JS GET。
- 本地临时文件：`/tmp/genai-probe/`（含 token 与下载的 bundle），`/tmp/genai-bundles/`；建议调查结束后删除。
