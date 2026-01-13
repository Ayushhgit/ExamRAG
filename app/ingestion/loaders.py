"""
Responsibility: Load PDFs and return LangChain Document objects.
Scope: Raw ingestion only - no chunking, no embeddings, no vector DB.
"""

from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document


def load_pdf(pdf_path: str) -> List[Document]:
    """
    Load a PDF file and return LangChain Document objects.
    
    Each page becomes a separate Document with basic metadata:
    - source: file path
    - page: page number
    """
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File must be a PDF: {pdf_path}")

    loader = PyPDFLoader(str(path))
    documents = loader.load()

    for doc in documents:
        doc.metadata.update({
            "file_name": path.name,
            "source_path": str(path),
            "page": doc.metadata.get("page", 0) + 1
        })

    return documents


def load_multiple_pdfs(pdf_paths: List[str]) -> List[Document]:
    """
    Load multiple PDF files and return all Documents.
    """
    all_documents = []

    for pdf_path in pdf_paths:
        all_documents.extend(load_pdf(pdf_path))
        
    return all_documents

def load_pdf_directory(directory_path: str) -> List[Document]:
    """
    Load all PDFs from a directory.
    """
    dir_path = Path(directory_path)

    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    if not dir_path.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    pdf_files = sorted(dir_path.glob("*.pdf"))

    if not pdf_files:
        print(f"[WARN] No PDF files found in {directory_path}")
        return []

    return load_multiple_pdfs([str(pdf) for pdf in pdf_files])