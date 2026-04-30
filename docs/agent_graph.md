# Agent Graph 设计

节点：

1. Planner：判断任务类型和执行路径；
2. Retriever：检索知识库证据；
3. Tool Node：调用计算器、SQL、代码仓库分析等工具；
4. Reflection：检查证据缺口、风险和未完成项；
5. Answer Composer：输出最终回答、引用和下一步行动。

`backend/app/agents/graph.py` 同时提供显式 async runtime 和 `build_langgraph_runtime()`，方便后续接入正式 LangGraph runtime。
