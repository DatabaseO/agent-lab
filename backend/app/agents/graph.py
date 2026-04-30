import json
import time
import uuid
from typing import Any, Dict, List, TypedDict

try:
    from langgraph.graph import StateGraph, END
except Exception:
    StateGraph = None
    END = '__end__'

from app.agents.prompts import SYSTEM_PROMPT, PLANNER_PROMPT, ANSWER_PROMPT
from app.agents.memory import memory
from app.agents.tools import TOOLS
from app.config import Settings
from app.schemas_agent import AgentRequest, AgentResponse, Citation
from app.llm.providers import build_llm_provider
from app.rag.pipeline import Retriever
from app.observability.tracing import save_trace

class AgentState(TypedDict, total=False):
    request: AgentRequest
    plan: str
    citations: List[Citation]
    tool_results: List[Dict[str, Any]]
    answer: str
    steps: List[Dict[str, Any]]
    model: str
    input_tokens: int
    output_tokens: int

class AgentGraph:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = build_llm_provider(settings)
        self.retriever = Retriever(settings)

    async def run(self, request: AgentRequest) -> AgentResponse:
        started = time.perf_counter()
        state: AgentState = {'request': request, 'steps': [], 'tool_results': [], 'citations': []}
        state = await self.plan_node(state)
        if request.use_rag:
            state = await self.retrieve_node(state)
        if request.use_tools:
            state = await self.tool_node(state)
        if self.settings.enable_reflection:
            state = await self.reflect_node(state)
        state = await self.answer_node(state)
        trace_id = str(uuid.uuid4())
        resp = AgentResponse(
            answer=state.get('answer',''),
            citations=state.get('citations', []),
            trace_id=trace_id,
            steps=state.get('steps', []),
            model=state.get('model','mock'),
            input_tokens=state.get('input_tokens',0),
            output_tokens=state.get('output_tokens',0),
            latency_ms=int((time.perf_counter()-started)*1000),
        )
        memory.add(request.session_id, f"USER: {request.query}\nASSISTANT: {resp.answer[:1000]}")
        save_trace(self.settings.trace_dir, trace_id, request, resp)
        return resp

    async def plan_node(self, state: AgentState) -> AgentState:
        req = state['request']
        history = memory.summary(req.session_id)
        result = await self.llm.chat([
            {'role':'system','content':SYSTEM_PROMPT},
            {'role':'user','content':f"{PLANNER_PROMPT}\n\n历史：{history}\n\n用户问题：{req.query}"},
        ])
        state['plan'] = result.content
        state['steps'].append({'node':'plan','content':result.content})
        state['model'] = result['model']
        state['input_tokens'] = state.get('input_tokens',0) + result['input_tokens']
        state['output_tokens'] = state.get('output_tokens',0) + result['output_tokens']
        return state

    async def retrieve_node(self, state: AgentState) -> AgentState:
        req = state['request']
        citations = self.retriever.search(req.query, self.settings.top_k)
        state['citations'] = citations
        state['steps'].append({'node':'retrieve','citations':[c.model_dump() for c in citations]})
        return state

    async def tool_node(self, state: AgentState) -> AgentState:
        q = state['request'].query.lower()
        results = []
        if any(k in q for k in ['计算', 'calculate', 'token', '成本']):
            try: results.append({'tool':'calculator','result':TOOLS['calculator']('1000000 / 1000')})
            except Exception as e: results.append({'tool':'calculator','error':str(e)})
        if any(k in q for k in ['代码', '仓库', 'repo', '架构', 'agent']):
            results.append({'tool':'repo_analyzer','result':TOOLS['repo_analyzer'](state['request'].query)})
        if any(k in q for k in ['sql', '数据库', '报表']):
            results.append({'tool':'sql','result':TOOLS['sql'](state['request'].query)})
        state['tool_results'] = results
        state['steps'].append({'node':'tools','results':results})
        return state

    async def reflect_node(self, state: AgentState) -> AgentState:
        missing = []
        if state['request'].require_citations and not state.get('citations'):
            missing.append('没有检索到引用证据')
        if '训练' in state['request'].query and 'LoRA' not in state.get('plan',''):
            missing.append('训练方案需要补充 SFT/LoRA/续训路径')
        state['steps'].append({'node':'reflect','missing':missing})
        return state

    async def answer_node(self, state: AgentState) -> AgentState:
        req = state['request']
        evidence = '\n\n'.join(f"[{i+1}] {c.title} score={c.score:.3f}\n{c.snippet}" for i,c in enumerate(state.get('citations', [])))
        tools = json.dumps(state.get('tool_results', []), ensure_ascii=False, indent=2)
        result = await self.llm.chat([
            {'role':'system','content':SYSTEM_PROMPT},
            {'role':'user','content':f"{ANSWER_PROMPT}\n\n用户问题：{req.query}\n\n计划：{state.get('plan','')}\n\n证据：{evidence}\n\n工具结果：{tools}"},
        ])
        answer = result.content
        if state.get('citations'):
            answer += '\n\n## 引用证据\n' + '\n'.join(f"- [{i+1}] {c.title}: {c.snippet[:160]}..." for i,c in enumerate(state['citations']))
        state['answer'] = answer
        state['model'] = result['model']
        state['input_tokens'] = state.get('input_tokens',0) + result['input_tokens']
        state['output_tokens'] = state.get('output_tokens',0) + result['output_tokens']
        state['steps'].append({'node':'answer','content':answer[:1200]})
        return state

def build_langgraph_runtime(agent: AgentGraph):
    if StateGraph is None:
        return None
    graph = StateGraph(AgentState)
    graph.add_node('plan', agent.plan_node)
    graph.add_node('retrieve', agent.retrieve_node)
    graph.add_node('tools', agent.tool_node)
    graph.add_node('reflect', agent.reflect_node)
    graph.add_node('answer', agent.answer_node)
    graph.set_entry_point('plan')
    graph.add_edge('plan','retrieve')
    graph.add_edge('retrieve','tools')
    graph.add_edge('tools','reflect')
    graph.add_edge('reflect','answer')
    graph.add_edge('answer', END)
    return graph.compile()
