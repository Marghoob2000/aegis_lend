import os
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np

class PolicyVectorStore:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2", reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        print(f"Loading embedding model: {embedding_model_name}...")
        self.encoder = SentenceTransformer(embedding_model_name)
        
        print(f"Loading cross-encoder reranker: {reranker_model_name}...")
        self.reranker = CrossEncoder(reranker_model_name)
        
        self.dimension = self.encoder.get_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.dimension)
        self.documents: List[str] = []

    def build_index(self, policies: List[str]):
        self.documents = policies
        embeddings = self.encoder.encode(policies, convert_to_numpy=True)
        self.index.reset()
        self.index.add(np.array(embeddings, dtype=np.float32))
        print(f"Successfully indexed {len(policies)} policy chunks using sentence-transformers & FAISS.")

    def search(self, query: str, top_k: int = 3, rerank_top_k: int = 2) -> List[Dict[str, Any]]:
        if not self.documents:
            return []
        
        # Stage 1: Broad FAISS retrieval (fetch top_k * 2 candidates)
        query_vector = self.encoder.encode([query], convert_to_numpy=True)
        fetch_k = min(len(self.documents), top_k * 2)
        distances, indices = self.index.search(np.array(query_vector, dtype=np.float32), fetch_k)
        
        candidates = [self.documents[idx] for idx in indices[0] if idx < len(self.documents)]
        if not candidates:
            return []

        # Stage 2: Cross-Encoder Reranking for high-precision matching
        pairs = [[query, doc] for doc in candidates]
        scores = self.reranker.predict(pairs)
        
        scored_candidates = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc, score in scored_candidates[:rerank_top_k]:
            results.append({
                "source_chunk": doc,
                "relevance_score": float(score)
            })
        return results