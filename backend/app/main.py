import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.config import get_settings
from app.schemas_agent import AgentRequest, AgentResponse, IngestRequest, IngestResponse, EvalTask, EvalResult, TrainingJobRequest, TrainingJobResponse
from app.agents.graph import AgentGraph
from app.rag.pipeline import ingest_directory, Retriever
from app.security.guardrails import check_user_query
from app.evals.judges import judge_response

app = FastAPI(title='MiMo Agent OS API', version='0.2.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

@app.get('/')
def root():
    return {'name':'MiMo Agent OS', 'modules':['LangGraph Agent','RAG','Tools','SFT/LoRA','Continued Pretraining','Evaluation'], 'docs':'/docs'}

@app.get('/health')
def health():
    s = get_settings()
    return {'status':'ok', 'llm_provider':s.llm_provider, 'vectorstore_dir':s.vectorstore_dir, 'model':s.mimo_model if s.llm_provider == 'mimo' else 'mock'}

@app.post('/agent/run', response_model=AgentResponse)
async def run_agent(req: AgentRequest):
    allowed, reason = check_user_query(req.query)
    if not allowed: raise HTTPException(status_code=400, detail=reason)
    return await AgentGraph(get_settings()).run(req)

@app.post('/rag/ingest', response_model=IngestResponse)
def ingest(req: IngestRequest):
    s = get_settings()
    count = ingest_directory(s, req.source_dir, req.persist_dir, req.reset)
    return IngestResponse(indexed_chunks=count, persist_dir=req.persist_dir)

@app.get('/rag/search')
def rag_search(q: str, top_k: int = 6):
    return Retriever(get_settings()).search(q, top_k)

@app.post('/evals/run', response_model=list[EvalResult])
async def run_evals(tasks: list[EvalTask]):
    agent = AgentGraph(get_settings())
    results = []
    for task in tasks:
        resp = await agent.run(AgentRequest(query=task.query, require_citations=task.require_citations))
        judged = judge_response(task, resp)
        results.append(EvalResult(task_id=task.task_id, response=resp, **judged))
    return results

@app.post('/training/jobs', response_model=TrainingJobResponse)
def create_training_job(req: TrainingJobRequest):
    job_id = str(uuid.uuid4())
    script_map = {'sft_lora':'scripts/train_sft_lora.py', 'qlora':'scripts/train_sft_lora.py', 'continue_pretrain':'scripts/continue_pretrain.py', 'dpo_dataset':'scripts/build_dpo_dataset.py'}
    script = script_map[req.job_type]
    command = f'python {script} --config {req.config_path}' if req.job_type != 'dpo_dataset' else 'python scripts/build_dpo_dataset.py --input data/datasets/sft_sample.jsonl --out data/datasets/dpo_pairs.jsonl'
    if req.dry_run: command += ' --dry-run'
    return TrainingJobResponse(job_id=job_id, status='planned' if req.dry_run else 'submitted', message='训练任务已生成。原型中不会自动占用 GPU，生产环境可接入 Celery/K8s Jobs。', command=command)
