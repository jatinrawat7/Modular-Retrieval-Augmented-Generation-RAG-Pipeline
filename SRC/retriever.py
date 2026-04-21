from typing import List, Dict, Any

class RAGRetriever:
    # Handles retrieval of relevant document chunks based on query embeddings
    def __init__(self, embedding_manager, vector_store):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        print(f"[INFO] Retrieving relevant documents for query: '{query}'")
        print(f"Top k: {top_k}, Score threshold: {score_threshold}")
        
        # Generate embedding for the query
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )
            
            num_retrieved = len(results['ids'][0]) if results.get('ids') else 0
            print(f"[INFO] Retrieved {num_retrieved} relevant documents.")
            
            return results
        except Exception as e:
            print(f"[ERROR] Failed to retrieve documents: {e}")
            raise