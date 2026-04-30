from functools import lru_cache
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    llm_provider: str = 'mock'
    mimo_api_key: str = ''
    mimo_base_url: str = ''
    mimo_model: str = 'MiMo-V2.5-Pro'
    openai_compatible_api_key: str = ''
    openai_compatible_base_url: str = ''
    openai_compatible_model: str = ''
    embedding_provider: str = 'hash'
    local_embedding_model: str = 'sentence-transformers/all-MiniLM-L6-v2'
    vectorstore_dir: str = 'data/vectorstores/default'
    knowledge_base_dir: str = 'data/knowledge_base'
    chunk_size: int = 900
    chunk_overlap: int = 120
    top_k: int = 6
    rerank_top_k: int = 4
    enable_reflection: bool = True
    max_agent_steps: int = 8
    trace_dir: str = 'data/runs'
    tasks_file: str = 'data/tasks/coding_agent_tasks.jsonl'
    runs_dir: str = 'data/runs'
    class Config:
        env_file = '.env'
        extra = 'ignore'

@lru_cache
def get_settings() -> Settings:
    return Settings()
