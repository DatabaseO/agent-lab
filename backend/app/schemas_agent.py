from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

class Citation(BaseModel):
    source_id: str
    title: str
    path: str = ''
    score: float = 0.0
    snippet: str = ''

class AgentRequest(BaseModel):
    query: str
    session_id: str = 'default'
    use_rag: bool = True
    use_tools: bool = True
    require_citations: bool = True
    max_steps: Optional[int] = None

class AgentResponse(BaseModel):
    answer: str
    citations: List[Citation] = Field(default_factory=list)
    trace_id: str
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    model: str = 'mock'
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0

class DocumentChunk(BaseModel):
    chunk_id: str
    title: str
    path: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class IngestRequest(BaseModel):
    source_dir: str = 'data/knowledge_base'
    persist_dir: str = 'data/vectorstores/default'
    reset: bool = False

class IngestResponse(BaseModel):
    indexed_chunks: int
    persist_dir: str

class EvalTask(BaseModel):
    task_id: str
    query: str
    expected_keywords: List[str] = Field(default_factory=list)
    require_citations: bool = True

class EvalResult(BaseModel):
    task_id: str
    score: int
    groundedness: int
    citation_quality: int
    completeness: int
    comments: List[str]
    response: AgentResponse

class TrainingJobRequest(BaseModel):
    job_type: Literal['sft_lora', 'qlora', 'continue_pretrain', 'dpo_dataset']
    config_path: str
    dry_run: bool = True

class TrainingJobResponse(BaseModel):
    job_id: str
    status: str
    message: str
    command: str
