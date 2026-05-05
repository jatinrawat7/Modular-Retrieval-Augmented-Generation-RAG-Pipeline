from pathlib import Path
from data_loader import create_sample_files, load_documents, split_documents
from embeddings import EmbeddingManager
from vector_store import VectorStore
from retriever import RAGRetriever

def run_ingestion_pipeline():
    """
    Runs the complete data ingestion and embedding pipeline.
    This includes loading documents, splitting them, generating embeddings,
    and storing them in the vector store.
    """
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
    print("\n--- Step 1: Data Ingestion & Chunking ---")
    create_sample_files(filepath)
    all_docs = load_documents(filepath, filepath_pdf, filepath_excel)
    split_docs = split_documents(all_docs)

    # 3. Initialize Embeddings & Vector Store
    print("\n--- Step 2: Initializing Embeddings and Vector Store ---")
    embedding_manager = EmbeddingManager(model_name="all-MiniLM-L6-v2")
    vector_store = VectorStore(collection_name="document_embeddings", persist_directory=vector_db_dir)

    # 4. Generate Embeddings & Store in ChromaDB
    print("\n--- Step 3: Generating Embeddings & Storing ---")
    chunk_texts = [doc.page_content for doc in split_docs]
    if chunk_texts:
        embeddings = embedding_manager.generate_embeddings(chunk_texts)
        vector_store.add_documents(split_docs, embeddings)
    else:
        print("[WARNING] No documents found to embed.")

    print("\n--- Ingestion Pipeline Finished ---")
    return embedding_manager, vector_store

def query_loop(embedding_manager, vector_store):
    """Handles the interactive query session with the user."""
    if not embedding_manager or not vector_store:
        print("\n[ERROR] The ingestion pipeline has not been run. Please run it first (Option 1).")
        return

    retriever = RAGRetriever(embedding_manager=embedding_manager, vector_store=vector_store)
    while True:
        query_input = input("\nEnter a query (or 'exit' to quit): ")
        if query_input.lower() == 'exit':
            print("Exiting query mode...")
            break
        
        results = retriever.retrieve(query=query_input, top_k=3, score_threshold=0.5)
        
        print("\n--- Retrieved Documents ---")
        if results:
            for i, result in enumerate(results, 1):
                print(f"{i}. Document: {result['document']}")
                print(f"   Similarity Score: {result['similarity_score']}")
                print(f"   Metadata: {result['metadata']}\n")
        else:
            print("No documents retrieved.")

if __name__ == "__main__":
    embedding_manager, vector_store = None, None
    while True:
        print("\n--- RAG Pipeline Menu ---")
        print("1. Run/Re-run the full data ingestion pipeline")
        print("2. Query the documents")
        print("3. Exit")
        choice = input("Enter your choice (1-3): ")

        if choice == '1':
            embedding_manager, vector_store = run_ingestion_pipeline()
        elif choice == '2':
            query_loop(embedding_manager, vector_store)
        elif choice == '3':
            print("Exiting application.")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 3.")
