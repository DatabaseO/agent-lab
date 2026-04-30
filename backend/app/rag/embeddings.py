from typing import List
import hashlib
import numpy as np

class HashEmbeddingModel:
    def __init__(self, dim: int = 384):
        self.dim = dim
    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in text.lower().split():
                h = int(hashlib.sha256(token.encode('utf-8')).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            vectors.append(vec)
        return np.vstack(vectors) if vectors else np.zeros((0, self.dim), dtype=np.float32)

def build_embedding_model(provider: str, model_name: str):
    if provider == 'local':
        try:
            from sentence_transformers import SentenceTransformer
            class STModel:
                def __init__(self): self.model = SentenceTransformer(model_name)
                def embed(self, texts): return self.model.encode(texts, normalize_embeddings=True)
            return STModel()
        except Exception:
            pass
    return HashEmbeddingModel()
