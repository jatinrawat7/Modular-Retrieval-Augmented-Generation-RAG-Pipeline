from pathlib import Path
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    PyPDFLoader,
    UnstructuredExcelLoader,
    WebBaseLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_sample_files(filepath: Path):
    filepath.mkdir(parents=True, exist_ok=True)
    sample_texts={
        filepath / "python_intro.txt": """Python Programming Introduction

Python is a high-level, interpreted programming language known for its simplicity and readability.
Created by Guido van Rossum and first released in 1991, Python has become one of the most popular
programming languages in the world.

Key Features:
- Easy to learn and use
- Extensive standard library
- Cross-platform compatibility
- Strong community support

Python is widely used in web development, data science, artificial intelligence, and automation.""",
        
        filepath / "machine_learning.txt": """Machine Learning Basics

Machine learning is a subset of artificial intelligence that enables systems to learn and improve
from experience without being explicitly programmed. It focuses on developing computer programs
that can access data and use it to learn for themselves.

Types of Machine Learning:
1. Supervised Learning: Learning with labeled data
2. Unsupervised Learning: Finding patterns in unlabeled data
3. Reinforcement Learning: Learning through rewards and penalties

Applications include image recognition, speech processing, and recommendation systems
    
    
    """
    }

    for file_path, content in sample_texts.items():
        with open(file_path, 'w', encoding="utf-8") as f:
            f.write(content)
    print("✅ Sample text files created!")

def load_documents(filepath: Path, filepath_pdf: Path, filepath_excel: Path, web_urls: list = None) -> list:
    # Text documents
    text_loader = DirectoryLoader(filepath, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'}, show_progress=False)
    documents = text_loader.load()

    # PDF documents
    pdf_loader = DirectoryLoader(filepath_pdf, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=False)
    pdf_doc = pdf_loader.load()

    # Excel documents
    excel_loader = DirectoryLoader(filepath_excel, glob="**/*.xlsx", loader_cls=UnstructuredExcelLoader, show_progress=False)
    excel_doc = excel_loader.load()

    # Web documents
    web_doc = []
    if web_urls:
        web_loader = WebBaseLoader(web_urls)
        web_doc = web_loader.load()

    all_docs = documents + pdf_doc + excel_doc + web_doc
    print(f"Total documents loaded: {len(all_docs)}")
    return all_docs

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap, 
        length_function=len, 
        separators=["\n\n", "\n", " ", ""] 
    )
    split_docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    
    if split_docs:
        print(f"\nExample chunk:\nContent: {split_docs[0].page_content[:200]}...\nMetadata: {split_docs[0].metadata}")
    
    return split_docs