from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Task(BaseModel):
    task_id: str
    title: str
    scenario: str
    difficulty: str = "medium"
    prompt: str
    expected_output: str
    evaluation_notes: List[str] = Field(default_factory=list)


class RunRequest(BaseModel):
    task_id: str
    model: Optional[str] = None
    max_tokens: int = 1800
    temperature: float = 0.2


class LLMResponse(BaseModel):
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    raw: Dict[str, Any] = Field(default_factory=dict)


class EvaluationResult(BaseModel):
    correctness: int
    clarity: int
    completeness: int
    agent_readiness: int
    total_score: int
    comments: List[str]


class RunRecord(BaseModel):
    run_id: str
    task: Task
    response: LLMResponse
    evaluation: EvaluationResult
    created_at: str
