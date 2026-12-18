# GPT-6.2-Sol 初步观察

- 通过本地 31100 代理：简单 chat 和单工具 get_weather（非流式/流式）均正常返回 tool_calls；流式增量正常。
- 直连上游（techpie JWT，root=azure）：
  - 默认、thinking=true/false、reasoning_effort=minimal/low/medium/high/xhigh 各 1 次请求，回答相同；`reasoning_tokens=0`，无 `reasoning_content`。
  - 模型描述说明 “Enabling reasoning increases consumption, but the reasoning process is not visible.” 且 `thinkingField=reasoning_effort`, `thinkingFieldValue=high`。
  - 说明对 azure/GPT 模型，`thinking` 布尔开关很可能无效；真正配置字段应为 `reasoning_effort`，但当前平台侧是否透传/生效仍需结合更多请求或前端 bundle 确认。
- 当前代理 `request_options()` 把所有模型的 effort 映射为 `thinking` 布尔值，对 azure 模型可能没有效果且日志提示“平台不提供档位控制”，这对 GPT-6.2-Sol 不准确：其模型配置声明了 thinkingField=reasoning_effort。
- 待验证：直连发送 reasoning_effort=low vs high 时 usage 是否有差异；是否 GPT 返回 reasoning_effort 可被上游接受但不能见思考；以及 GPT-6.2-Sol 走 xml vs action 协议的工具调用稳定性（后续小规模测试，限制请求数）。
