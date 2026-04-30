# MiMo Agent OS Overview

MiMo Agent OS 是一个企业级 Agent 平台原型，核心模块包括 Agent Runtime、RAG Pipeline、Tool Layer、Memory、Evaluation Loop 和 Training Pipeline。

Agent Runtime 使用图式编排：planner 负责拆解任务，retriever 负责查询知识库，tools 负责执行计算、代码仓库分析和数据库查询，reflector 检查证据缺口，answer composer 输出最终回答。

RAG Pipeline 包括文档加载、文本切分、embedding、向量检索、重排和引用溯源。

Training Pipeline 包括 SFT 数据构造、LoRA/QLoRA 微调、领域续训、偏好数据生成和评测报告。Agent 运行轨迹可以沉淀为训练样本。
