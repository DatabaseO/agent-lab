import hashlib
from typing import List
from app.config import Settings
from app.paths import resolve_path
from app.schemas_agent import DocumentChunk, Citation
from app.rag.loaders import iter_documents
from app.rag.splitter import split_text
from app.rag.embeddings import build_embedding_model
from app.rag.vectorstore import LocalVectorStore

def stable_id(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]

def ingest_directory(settings: Settings, source_dir: str, persist_dir: str, reset: bool = False) -> int:
    source = resolve_path(source_dir)
    store = LocalVectorStore(resolve_path(persist_dir))
    if reset:
        store.reset()
    embedder = build_embedding_model(settings.embedding_provider, settings.local_embedding_model)
    chunks: List[DocumentChunk] = []
    for path, text in iter_documents(source):
        rel = str(path.relative_to(source)) if source in path.parents else str(path)
        for idx, chunk_text in enumerate(split_text(text, settings.chunk_size, settings.chunk_overlap)):
            chunks.append(DocumentChunk(chunk_id=stable_id(f'{rel}:{idx}:{chunk_text[:120]}'), title=path.name, path=str(path), text=chunk_text, metadata={'relative_path': rel, 'chunk_index': idx}))
    embeddings = embedder.embed([c.text for c in chunks])
    store.add(chunks, embeddings)
    return len(chunks)

class Retriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedder = build_embedding_model(settings.embedding_provider, settings.local_embedding_model)
        self.store = LocalVectorStore(resolve_path(settings.vectorstore_dir))
    def search(self, query: str, top_k: int | None = None) -> list[Citation]:
        emb = self.embedder.embed([query])[0]
        results = self.store.search(emb, top_k or self.settings.top_k)
        citations = []
        for item in results[:self.settings.rerank_top_k]:
            chunk = item['chunk']
            citations.append(Citation(source_id=chunk.chunk_id, title=chunk.title, path=chunk.path, score=item['score'], snippet=chunk.text[:700]))
        return citations
