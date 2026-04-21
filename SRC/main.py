from pathlib import Path
from data_loader import create_sample_files, load_documents, split_documents
from embeddings import EmbeddingManager
from vector_store import VectorStore
from retriever import RAGRetriever

def main():
    # 1. Setup paths
    base_dir = Path.cwd().parent / "data"
    filepath = base_dir / "Text_files"
    filepath_pdf = base_dir / "PDF_files"
    filepath_excel = base_dir / "Excel_files"
    vector_db_dir = base_dir / "chroma_db"
    
    filepath.mkdir(parents=True, exist_ok=True)
    filepath_pdf.mkdir(parents=True, exist_ok=True)
    filepath_excel.mkdir(parents=True, exist_ok=True)
    vector_db_dir.mkdir(parents=True, exist_ok=True)

    # 2. Data Ingestion & Chunking
    print("\n--- 1. Data Ingestion & Chunking ---")
    create_sample_files(filepath)
    all_docs = load_documents(filepath, filepath_pdf, filepath_excel)
    split_docs = split_documents(all_docs)
    
    # 3. Initialize Embeddings & Vector Store
    print("\n--- 2. Initializing Embeddings and Vector Store ---")
    embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    vector_store = VectorStore(collection_name="document_embeddings", persist_directory=vector_db_dir)
    
    # 4. Generate Embeddings & Store in ChromaDB
    print("\n--- 3. Generating Embeddings & Storing ---")
    chunk_texts = [doc.page_content for doc in split_docs]
    if chunk_texts:
        embeddings = embedding_manager.generate_embeddings(chunk_texts)
        vector_store.add_documents(split_docs, embeddings)
    else:
        print("[WARNING] No documents found to embed.")
    
    # 5. Retrieval Pipeline Test
    print("\n--- 4. Testing Retrieval Pipeline ---")
    retriever = RAGRetriever(embedding_manager=embedding_manager, vector_store=vector_store)
    results = retriever.retrieve(query="What does Maven Toy Emporium do?", top_k=3, score_threshold=0.5)
    
    print("\nResults:")
    print(results)

if __name__ == "__main__":
    main()
