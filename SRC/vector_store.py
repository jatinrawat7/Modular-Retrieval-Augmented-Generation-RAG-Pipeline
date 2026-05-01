from typing import List, Any, Dict
import numpy as np
import chromadb
from pathlib import Path
import uuid

class VectorStore:
    """Manages storage and retrieval of document embeddings using ChromaDB."""

    def __init__(self, collection_name: str, persist_directory: Path):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        try:
            print(f"[INFO] Initializing ChromaDB client...")
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Collection of document embeddings for retrieval"}
            )
            print(f"[INFO] Initialized ChromaDB collection: '{self.collection_name}' at {self.persist_directory}")
            print(f"[INFO] Current number of embeddings in collection: {self.collection.count()}")
        except Exception as e:
            print(f"[ERROR] Failed to initialize ChromaDB client or collection: {e}")
            raise

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents and embeddings must match.")

        # Clear existing collection before re-indexing to prevent duplicates
        existing_count = self.collection.count()
        if existing_count > 0:
            print(f"[INFO] Collection already has {existing_count} documents. Clearing before re-indexing...")
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Collection of document embeddings for retrieval"}
            )

        print(f"[INFO] Adding {len(documents)} documents to the collection...")
        ids, metadatas, documents_text, embeddings_list = [], [], [], []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f'doc_{uuid.uuid4().hex[:8]}_{i}'
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids=ids,
                documents=documents_text,
                metadatas=metadatas,
                embeddings=embeddings_list
            )
            print(f"[INFO] Successfully added {len(documents)} documents. Total in collection: {self.collection.count()}")
        except Exception as e:
            print(f"[ERROR] Failed to add documents to the collection: {e}")
            raise

    def query(self, query_embedding: np.ndarray, top_k: int = 5) -> Dict[str, Any]:
        """
        Queries the ChromaDB collection for the most similar documents.
        This method is the single point of access to ChromaDB for all retrieval operations.

        Args:
            query_embedding: The vector embedding of the user query.
            top_k: Number of results to return.

        Returns:
            Raw ChromaDB result dict containing ids, documents, metadatas, and distances.
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            return results
        except Exception as e:
            print(f"[ERROR] Failed to query ChromaDB collection: {e}")
            raise