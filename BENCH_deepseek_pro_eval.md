# `genai-deepseek-pro` 公开基准评测报告

- 测试端点：`http://127.0.0.1:8317/v1/chat/completions`（经 `cli-proxy-api` 转发至上游 `shanghaitech-genai` / `genai-deepseek-pro`）
- 测试日期：2026-12-26 ~ 2026-12-27
- 测试范围：**GPQA Diamond**（198 题）、**AA-LCR v1.1**（100 题，judge=`gpt-5.6-luna`）、**MMMU-Pro**（`standard 10 options`，1,730 题）、**BFCL v3 AST**（5 个核心子集，1,240 题），合计 **3,268 题 × 2 组配置（无思考 vs `reasoning_effort="max"`）**
- 备注：**DataAnalyticsBench**（Plotly × Mila）官方闭源未公开，未纳入本次评测。

---

## 一、核心成绩对比（无思考 vs `reasoning_effort="max"` vs 公开参考）

| 基准 | 规模 | 无思考（默认） | 开思考（`reasoning_effort="max"`） | 思考增益 | 公开 `V4.1-Flash-1017` | 公开 `V4.1-Flash-1214` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPQA Diamond** | 198 | 75.76% (150/198) | **92.42%** (183/198) | **+16.66 pt** | ~90.9% | ~92.2% |
| **AA-LCR v1.1** | 100 | 59.00% (59/100) | **87.00%** (87/100) | **+28.00 pt** | ~84.0%（公开多未区分版本） | 未单独区分 |
| **MMMU-Pro** (10 选 1) | 1,730 | 72.60% (1,256/1,730) | **81.39%** (1,408/1,730) | **+8.79 pt** | ~56.5%–77.0% | ~82.3% |
| **BFCL v3 AST** (5 子集) | 1,240 | **80.97%**（宏平均 80.23%） | 80.56%（宏平均 **80.25%**） | −0.41 pt / +0.02 pt | 模型卡未单列总分 | 模型卡未单列总分 |

> 两组评测均实现 **0 最终 API 报错**。`reasoning_effort="max"` 在 **GPQA Diamond (92.42%)** 与 **MMMU-Pro (81.39%，含 38 题达 `max_tokens=16384` 截断)** 上与公开的 **`DeepSeek-V4.1-Flash-1214`** 高度吻合。

---

## 二、分项准确率明细

### 1. BFCL v3 AST（5 子集）

| 子集 | 样本数 | 无思考（默认） | 开思考（`reasoning_effort="max"`） |
| :--- | :---: | :---: | :---: |
| `simple` | 400 | **86.25%** (345/400) | 82.75% (331/400) |
| `multiple` | 200 | **85.00%** (170/200) | 82.00% (164/200) |
| `parallel` | 200 | 80.00% (160/200) | **81.50%** (163/200) |
| `parallel_multiple` | 200 | 77.00% (154/200) | **77.50%** (155/200) |
| `irrelevance` | 240 | 72.92% (175/240) | **77.50%** (186/240) |

### 2. GPQA Diamond（`reasoning_effort="max"`, `temperature=1.0, top_p=0.95, max_tokens=32768`）
- Physics：**83 / 86 (96.51%)**（无思考 88.37%）
- Chemistry：**84 / 93 (90.32%)**（无思考 65.59%，**+24.73 pt**）
- Biology：**16 / 19 (84.21%)**（无思考 68.42%，**+15.79 pt**）
- 总耗时：2,114.0s（均延迟 59.87s），0 截断 / 0 未解析。

### 3. AA-LCR v1.1（`reasoning_effort="max"`, `temperature=1.0, top_p=0.95, max_tokens=16384`，judge=`gpt-5.6-luna`）
- Academia：5 / 5 (100.00%) | Marketing：6 / 6 (100.00%) | Survey_Reports：1 / 1 (100.00%)
- Industry_Reports：7 / 8 (87.50%) | Company_Documents：55 / 63 (87.30%)
- Government_Consultations：9 / 11 (81.82%) | Legal：4 / 6 (66.67%)
- 总耗时：942.2s（均延迟 32.49s），0 截断 / 0 重试。

### 4. MMMU-Pro `standard (10 options)`（`reasoning_effort="max"`, `temperature=1.0, top_p=0.95, max_tokens=16384`）
- 按难度：Easy **452 / 528 (85.61%)**、Medium **646 / 801 (80.65%)**、Hard **310 / 401 (77.31%)**（无思考 64.59%）
- 高分学科：Math **98.33%** (59/60)、Finance **96.67%** (58/60)、Electronics **95.00%** (57/60)、Economics **91.53%** (54/59)、Energy_and_Power **91.38%** (53/58)、Public_Health **91.38%** (53/58)、Chemistry **90.00%** (54/60)
- 偏弱学科：Diagnostics_and_Laboratory_Medicine **55.00%**、Music **55.00%**、Agriculture **61.67%**
- 总耗时：16,109.5s（4h28m）；**38 题仍达 `max_tokens=16384` 截断/未解析**。

---

## 三、Endpoint 稳定性与异常观测

1. **Tool call 协议质量**：BFCL 两组共 2,480 次请求全部 **`bad_json=0`、`truncated=0`**，无工具参数格式损坏或早停截断。
2. **瞬时断连 / 冷却**：探测期遇到一次 `cli-proxy-api` 短暂重启；BFCL 无思考 `parallel`（5 题）与开思考 `parallel_multiple`（3 题）各遇到一次上游 `genai.shanghaitech.edu.cn` `SSLError` 导致的短暂 `HTTP 503 auth_unavailable` 冷却，断点续跑后全部补齐。
3. **Thinking / 多模态异常重试**：MMMU-Pro 无思考模式重试恢复 **40 题**（主因为 `max_tokens=4096` 截断）；开思考模式重试恢复 **91 题**（主因为 `empty_content` 瞬时空响应，另含少量 `HTTP_500` / `ReadTimeout`）。

---

## 四、原始汇总 JSON

见 [`validation/deepseek_pro_eval/`](validation/deepseek_pro_eval/)：
- `summary_gpqa_nothink.json` / `summary_gpqa_thinking.json`
- `summary_aa_lcr_nothink.json` / `summary_aa_lcr_thinking.json`
- `summary_bfcl_nothink.json` / `summary_bfcl_thinking.json`
- `summary_mmmu_pro_nothink.json` / `summary_mmmu_pro_thinking.json`
