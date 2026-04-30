from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from app.schemas_agent import DocumentChunk

class LocalVectorStore:
    def __init__(self, persist_dir: Path):
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.docs_path = self.persist_dir / 'chunks.jsonl'
        self.emb_path = self.persist_dir / 'embeddings.npy'
        self.chunks: List[DocumentChunk] = []
        self.embeddings = None
        self.load()
    def load(self):
        if self.docs_path.exists():
            self.chunks = [DocumentChunk.model_validate_json(line) for line in self.docs_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if self.emb_path.exists():
            self.embeddings = np.load(self.emb_path)
    def reset(self):
        self.chunks = []
        self.embeddings = None
        if self.docs_path.exists(): self.docs_path.unlink()
        if self.emb_path.exists(): self.emb_path.unlink()
    def add(self, chunks: List[DocumentChunk], embeddings):
        if not chunks: return
        self.chunks.extend(chunks)
        self.embeddings = embeddings if self.embeddings is None else np.vstack([self.embeddings, embeddings])
        self.persist()
    def persist(self):
        self.docs_path.write_text('\n'.join(c.model_dump_json() for c in self.chunks), encoding='utf-8')
        if self.embeddings is not None: np.save(self.emb_path, self.embeddings)
    def search(self, query_embedding, top_k: int = 6) -> List[Dict[str, Any]]:
        if self.embeddings is None or len(self.chunks) == 0: return []
        q = query_embedding.reshape(-1)
        scores = self.embeddings @ q
        idxs = np.argsort(-scores)[:top_k]
        return [{'chunk': self.chunks[int(i)], 'score': float(scores[int(i)])} for i in idxs]
