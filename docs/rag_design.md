# RAG 设计

RAG 模块包含文档摄取、chunk、embedding、向量检索、重排、引用溯源和评测。

## 策略

- Markdown / TXT / Python / JSON / YAML loader；
- chunk_size=900，overlap=120；
- 默认 Hash embedding 便于离线跑通，可替换 SentenceTransformers；
- LocalVectorStore 便于原型，可替换 Chroma / Milvus / pgvector；
- 输出 Citation，保留 source_id、title、path、score、snippet。

## 评测指标

- citation precision；
- groundedness；
- answer completeness；
- no-answer behavior；
- hallucination rate。
