import time
from typing import Dict, Any
import httpx
from .config import Settings
from .schemas import LLMResponse


SYSTEM_PROMPT = """你是一个严谨的 AI Coding Agent。
请优先给出可执行方案、涉及文件、代码/命令、测试计划、风险说明。
如果信息不足，请说明假设，不要伪造事实。"""


def estimate_tokens(text: str) -> int:
    # Rough estimation for logging before provider-specific usage is available.
    return max(1, len(text) // 4)


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings

    async def complete(self, user_prompt: str, model: str | None = None, max_tokens: int = 1800, temperature: float = 0.2) -> LLMResponse:
        provider = self.settings.llm_provider.lower().strip()
        if provider == "mock":
            return await self._mock_complete(user_prompt, model or "mock-coding-agent")
        if provider == "mimo":
            return await self._openai_compatible_complete(
                base_url=self.settings.mimo_base_url,
                api_key=self.settings.mimo_api_key,
                model=model or self.settings.mimo_model,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        if provider == "openai_compatible":
            return await self._openai_compatible_complete(
                base_url=self.settings.openai_compatible_base_url,
                api_key=self.settings.openai_compatible_api_key,
                model=model or self.settings.openai_compatible_model,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    async def _mock_complete(self, user_prompt: str, model: str) -> LLMResponse:
        started = time.perf_counter()
        content = """
## 任务分析

这是一次 Mock 模式输出，用于在没有真实 MiMo API Key 的情况下验证评测流程。

### 1. 问题理解

输入任务要求模型完成一个 AI Coding Agent 场景。需要先识别需求、约束、涉及文件和测试方式。

### 2. 实施计划

1. 阅读任务描述和相关代码上下文；
2. 列出可能受影响的模块；
3. 给出最小可行修改方案；
4. 生成代码或补丁；
5. 补充单元测试和回归测试；
6. 总结风险、验证步骤和后续优化建议。

### 3. 示例输出

```python
def example_agent_step(task: str) -> dict:
    return {
        "plan": ["analyze", "patch", "test", "summarize"],
        "status": "ready"
    }
```

### 4. 测试与验证

- 使用单元测试验证核心逻辑；
- 使用边界输入验证异常场景；
- 记录 Token 消耗、延迟和人工评分；
- 若测试失败，继续进入下一轮修复。

### 5. 风险说明

该结果为 Mock 输出，不代表真实 MiMo 模型能力。接入 API 后应记录真实输出和调用日志。
"""
        latency_ms = int((time.perf_counter() - started) * 1000)
        return LLMResponse(
            content=content.strip(),
            model=model,
            input_tokens=estimate_tokens(user_prompt),
            output_tokens=estimate_tokens(content),
            latency_ms=latency_ms,
            raw={"provider": "mock"},
        )

    async def _openai_compatible_complete(
        self,
        base_url: str,
        api_key: str,
        model: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        if not base_url or not api_key or not model:
            raise ValueError("Missing base_url, api_key, or model for provider.")

        url = base_url.rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=90) as client:
            res = await client.post(url, json=payload, headers=headers)
            res.raise_for_status()
            data = res.json()

        latency_ms = int((time.perf_counter() - started) * 1000)
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            model=model,
            input_tokens=usage.get("prompt_tokens", estimate_tokens(user_prompt)),
            output_tokens=usage.get("completion_tokens", estimate_tokens(content)),
            latency_ms=latency_ms,
            raw={"provider_response": data},
        )
