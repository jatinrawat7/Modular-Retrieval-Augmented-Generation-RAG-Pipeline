from typing import List, Dict, Any

class RAGRetriever:
    """Handles retrieval of relevant document chunks based on query embeddings."""

    def __init__(self, embedding_manager, vector_store):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieves the most relevant document chunks for a given query.

        Args:
            query: The user's search query string.
            top_k: Maximum number of results to retrieve.
            score_threshold: Minimum similarity score (0.0 to 1.0) for a result to be included.

        Returns:
            A list of dicts, each containing 'document', 'metadata', and 'similarity_score'.
        """
        print(f"[INFO] Retrieving relevant documents for query: '{query}'")
        print(f"[INFO] Top k: {top_k}, Score threshold: {score_threshold}")

        # Generate embedding for the query
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        # Delegate query to VectorStore (encapsulation — retriever doesn't touch ChromaDB directly)
        raw_results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k
        )

        # Apply score threshold filtering and structure the output
        filtered_results = []
        if raw_results.get("ids"):
            ids = raw_results["ids"][0]
            documents = raw_results["documents"][0]
            metadatas = raw_results["metadatas"][0]
            distances = raw_results["distances"][0]

            for doc_id, doc, metadata, distance in zip(ids, documents, metadatas, distances):
                # ChromaDB returns L2 distance — convert to cosine similarity score
                similarity = round(1 - distance, 4)
                if similarity >= score_threshold:
                    filtered_results.append({
                        "id": doc_id,
                        "document": doc,
                        "metadata": metadata,
                        "similarity_score": similarity
                    })

        print(f"[INFO] Retrieved {len(filtered_results)} documents above threshold {score_threshold}.")
        return filtered_results