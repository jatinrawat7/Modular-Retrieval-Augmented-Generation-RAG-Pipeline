# Modular Retrieval-Augmented Generation (RAG) Pipeline

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![License](https://img.shields.io/badge/License-MIT-green)

This project implements a modular, locally-run Retrieval-Augmented Generation (RAG) pipeline. It is designed to ingest multiple document formats, process and chunk the text, generate dense vector embeddings, and retrieve highly relevant context based on user queries.

By cleanly segregating the pipeline into functional components, this project serves as a highly scalable and maintainable foundation for building advanced AI and Large Language Model (LLM) applications.

---

## 🎯 Features

- **Multi-format Data Ingestion**: Seamlessly load data from text files (`.txt`), PDFs (`.pdf`), Excel spreadsheets (`.xlsx`), and Web Pages.
- **Intelligent Text Chunking**: Utilizes LangChain's `RecursiveCharacterTextSplitter` to optimize context windows and preserve semantic meaning across chunks.
- **Local Embeddings Generation**: Leverages `SentenceTransformers` (`all-MiniLM-L6-v2`) to generate fast, accurate, and offline text embeddings.
- **Persistent Vector Storage**: Integrates with `ChromaDB` for robust, persistent vector storage and querying.
- **Semantic Retrieval**: Fetches the top-k most relevant document chunks based on cosine similarity/distance to the user's query.

---

## 📂 Project Structure

The source code is modularized to ensure separation of concerns:

```text
RAGpipelines/
│
├── data/                       # Directory for raw files and vector DB persistence
│   ├── Text_files/             # Sample and user-provided .txt files
│   ├── PDF_files/              # PDF documents for ingestion
│   ├── Excel_files/            # Excel sheets for ingestion
│   └── chroma_db/              # Persistent ChromaDB storage directory
│
├── SRC/                        # Source code directory
│   ├── main.py                 # Orchestrator script to run the complete pipeline
│   ├── data_loader.py          # Handles document ingestion, parsing, and chunking
│   ├── embeddings.py           # Initializes the embedding model and encodes text
│   ├── vector_store.py         # Manages ChromaDB collections and document indexing
│   └── retriever.py            # Queries the vector database for relevant contexts
│
└── README.md                   # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed. You will need to install the following core dependencies:

```bash
pip install langchain langchain-community langchain-text-splitters
pip install sentence-transformers chromadb numpy pandas
pip install pypdf unstructured openpyxl beautifulsoup4
```

### Running the Pipeline

1. **Clone the repository** and navigate to the project root directory.
2. **Add your data** (optional): Place your `.txt`, `.pdf`, or `.xlsx` files into their respective folders inside the `data/` directory. The pipeline will also automatically generate some sample text files for testing.
3. **Execute the Orchestrator**: Run the `main.py` script to execute the pipeline from start to finish.

```bash
python SRC/main.py
```

### Pipeline Execution Steps:
1. **Setup Paths**: Automatically prepares directories.
2. **Data Ingestion & Chunking**: Loads the files and splits them into manageable chunks (e.g., 1000 characters with 200 overlap).
3. **Initialize Components**: Boots up the local embedding model and the ChromaDB persistent client.
4. **Generate & Store Embeddings**: Converts the document chunks into vectors and stores them in ChromaDB.
5. **Retrieval Test**: Executes a test query (e.g., *"What does Maven Toy Emporium do?"*) to verify the retrieval accuracy of the system.

---

## 🔮 Future Enhancements

- **LLM Integration**: Connect the retrieved context to an LLM (like Llama 3, Mistral, or OpenAI) to generate natural language answers based on the context.
- **API Layer**: Wrap the `retriever.py` in a FastAPI application to serve predictions over a REST endpoint.
- **Advanced Retrieval**: Implement Hybrid Search (Keyword + Semantic) and Re-ranking techniques.