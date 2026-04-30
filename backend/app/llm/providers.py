import time
from typing import Any, Dict, List
import httpx
from app.config import Settings

class ChatResult(dict):
    @property
    def content(self) -> str:
        return self['content']

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)

class BaseLLMProvider:
    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> ChatResult:
        raise NotImplementedError

class MockLLMProvider(BaseLLMProvider):
    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> ChatResult:
        started = time.perf_counter()
        user = next((m['content'] for m in reversed(messages) if m['role'] == 'user'), '')
        content = f"""
## 结论
这是 MockLLM 的工程级回答，用于验证 Agent、RAG、评测和训练数据闭环。

## 用户问题
{user[:400]}

## 执行计划
1. 判断是否需要 RAG 检索；
2. 调用 retriever 获取知识库片段；
3. 调用工具层完成计算、代码审查或 SQL 查询；
4. 组合回答并保留引用；
5. 把轨迹写入 trace，用于后续 SFT / DPO 数据构造。

## RAG 策略
- 优先引用知识库证据；
- 证据不足时明确说明假设；
- 输出结构化结论、行动项和风险。

## 后训练闭环
本次轨迹可以转换为 SFT instruction 数据、偏好学习 pair 数据、续训语料中的领域文档片段和 RAG groundedness 评测样本。
""".strip()
        return ChatResult(content=content, model='mock-agent-model', input_tokens=sum(estimate_tokens(m['content']) for m in messages), output_tokens=estimate_tokens(content), latency_ms=int((time.perf_counter()-started)*1000), raw={'provider':'mock'})

class OpenAICompatibleProvider(BaseLLMProvider):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> ChatResult:
        if not self.base_url or not self.api_key or not self.model:
            raise ValueError('base_url, api_key and model are required')
        payload = {'model': self.model, 'messages': messages, 'temperature': kwargs.get('temperature', 0.2), 'max_tokens': kwargs.get('max_tokens', 2000)}
        headers = {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=120) as client:
            res = await client.post(f'{self.base_url}/chat/completions', json=payload, headers=headers)
            res.raise_for_status()
            data = res.json()
        content = data['choices'][0]['message']['content']
        usage = data.get('usage', {})
        return ChatResult(content=content, model=self.model, input_tokens=usage.get('prompt_tokens', sum(estimate_tokens(m['content']) for m in messages)), output_tokens=usage.get('completion_tokens', estimate_tokens(content)), latency_ms=int((time.perf_counter()-started)*1000), raw=data)

def build_llm_provider(settings: Settings) -> BaseLLMProvider:
    provider = settings.llm_provider.lower().strip()
    if provider == 'mock':
        return MockLLMProvider()
    if provider == 'mimo':
        return OpenAICompatibleProvider(settings.mimo_base_url, settings.mimo_api_key, settings.mimo_model)
    if provider == 'openai_compatible':
        return OpenAICompatibleProvider(settings.openai_compatible_base_url, settings.openai_compatible_api_key, settings.openai_compatible_model)
    raise ValueError(f'Unsupported LLM_PROVIDER: {provider}')
