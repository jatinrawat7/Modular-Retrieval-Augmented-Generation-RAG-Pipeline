from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingManager:
    # Handles document embedding using a sentence transformer model
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            print(f"[INFO] Loading embedding model: {self.model_name}...")
            self.model = SentenceTransformer(self.model_name)
            print(f"[INFO] Loaded embedding model: {self.model_name} with embedding dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"[ERROR] Failed to load {self.model_name} embedding model: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not self.model:
            raise ValueError("Embedding model is not loaded.")
        try:
            print(f"[INFO] Generating embeddings for {len(texts)} texts...")
            embeddings = self.model.encode(texts, show_progress_bar=True)
            print(f"[INFO] Generated embeddings with shape: {embeddings.shape}")
            return embeddings
        except Exception as e:
            print(f"[ERROR] Failed to generate embeddings: {e}")
            raise