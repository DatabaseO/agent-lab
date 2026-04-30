# MiMo Agent OS 架构设计

MiMo Agent OS 由五个核心闭环组成：

1. **Agent Runtime**：Planner、Retriever、Tool Node、Reflection、Answer Composer。
2. **RAG Pipeline**：加载文档、切分、embedding、向量检索、重排、引用溯源。
3. **Tool & Memory Layer**：工具调用、会话记忆、任务记忆和人工审批。
4. **Evaluation Loop**：Agent 成功率、RAG groundedness、引用质量、延迟和成本。
5. **Training Loop**：从 traces 构建 SFT / preference / continued-pretraining 数据。

```text
用户问题 -> Guardrails -> Planner -> Retriever / Tools / Memory -> Reflection -> Answer Composer -> Trace Logger -> Dataset Builder -> SFT / LoRA / 续训 / DPO -> Evaluation
```

生产扩展：Vector store 可升级为 Milvus/pgvector；训练可升级为 DeepSpeed/FSDP；trace 可接入 OpenTelemetry + PostgreSQL。
