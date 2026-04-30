# MiMo Agent OS

一个复杂完整的企业级 Agent 项目原型，覆盖 **LangChain / LangGraph、RAG、工具调用、评测、SFT 微调、LoRA/QLoRA、领域续训（Continued Pretraining）、偏好数据构造、前后端 Dashboard、Docker 与 K8s 部署**。

> 当前状态：可运行原型 + 完整工程骨架。默认使用 Mock LLM，不伪造真实 MiMo API 调用；申请到 MiMo 权益后可把 `.env` 切换到 `LLM_PROVIDER=mimo` 接入真实 API。

## 技术栈

- **Agent 编排**：LangGraph 风格的 Planner → Retriever → Tools → Reflection → Answer Composer
- **LangChain / RAG**：文档摄取、chunk、embedding、向量检索、引用溯源，可替换为 Chroma / Milvus / pgvector
- **工具调用**：计算器、SQL mock、代码仓库分析、RAG search、人审钩子
- **模型接入**：Mock、MiMo OpenAI-compatible、其他 OpenAI-compatible provider
- **训练闭环**：Agent traces → SFT JSONL → LoRA/QLoRA → Continued Pretraining → DPO preference dataset
- **评测**：RAG groundedness、引用质量、关键词覆盖、Agent 任务完成度
- **前后端**：FastAPI + React Dashboard
- **部署**：Docker Compose、GPU Trainer Compose、K8s Job、GitHub Actions

## 架构

```text
User Query
  -> Guardrails
  -> Agent Planner
  -> RAG Retriever + Tool Layer + Memory
  -> Reflection / Gap Check
  -> Answer Composer with Citations
  -> Trace Logger
  -> Dataset Builder
  -> SFT / LoRA / Continued Pretraining / DPO
  -> Evaluation Dashboard
```

## 快速开始

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
uvicorn app.main:app --reload --port 8000
```

摄取知识库：

```bash
python scripts/ingest_knowledge_base.py --source data/knowledge_base --persist data/vectorstores/default --reset
```

运行 Agent：

```bash
python scripts/run_agent_os.py --query "请解释这个项目的 RAG、Agent 和训练闭环"
```

构造训练数据：

```bash
python scripts/build_training_dataset.py --runs data/runs --out data/datasets/sft_from_traces.jsonl
```

SFT + LoRA dry-run：

```bash
python scripts/train_sft_lora.py --config configs/sft_lora.yaml --dry-run
```

领域续训 dry-run：

```bash
python scripts/continue_pretrain.py --config configs/continue_pretrain.yaml --dry-run
```

## 接入 MiMo API

```env
LLM_PROVIDER=mimo
MIMO_API_KEY=你的Key
MIMO_BASE_URL=以官方开放平台为准
MIMO_MODEL=MiMo-V2.5-Pro
```

## 项目特点

1. **不是简单 Demo**：包含 Agent Runtime、RAG、Training、Eval、Dashboard、Deployment。
2. **可申请高额度**：项目存在多轮 Agent、RAG、评测、训练数据生成和模型对比需求，Token 消耗合理。
3. **诚实申报**：当前是原型和管线，不声称已经完成真实大规模训练或真实 MiMo 调用。
