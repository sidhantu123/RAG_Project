"""
Utility Functions for RAG System
=================================
Reusable functions for loading PDFs, chunking, and vector store operations.
"""

import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


def load_pdfs(pdf_directory: str):
    """
    Load all PDF files from a directory.

    Args:
        pdf_directory: Path to directory containing PDF files

    Returns:
        List of Document objects (one per page)
    """
    # Get all PDF files in directory
    pdf_pattern = os.path.join(pdf_directory, "*.pdf")
    pdf_files = sorted(glob.glob(pdf_pattern))

    all_documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(pdf_file)
        documents = loader.load()
        all_documents.extend(documents)

    return all_documents


def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into smaller chunks for better retrieval.

    Args:
        documents: List of Document objects to split
        chunk_size: Target size of each chunk (in characters)
        chunk_overlap: Number of characters to overlap between chunks

    Returns:
        List of chunked Document objects
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Split on paragraphs, lines, spaces
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks, persist_directory=None):
    """
    Create a FAISS vector store from document chunks.

    Args:
        chunks: List of document chunks
        persist_directory: Optional directory to save the vector store

    Returns:
        FAISS vector store object
    """
    # Initialize OpenAI embeddings with best model
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large"  # 3072 dimensions
    )

    # Create vector store from chunks
    vector_store = FAISS.from_documents(chunks, embeddings)

    # Save to disk if directory provided
    if persist_directory:
        os.makedirs(persist_directory, exist_ok=True)
        vector_store.save_local(persist_directory)

    return vector_store


def load_vector_store(persist_directory: str):
    """
    Load an existing FAISS vector store from disk.

    Args:
        persist_directory: Directory where vector store is saved

    Returns:
        FAISS vector store object
    """
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large"
    )

    vector_store = FAISS.load_local(
        persist_directory,
        embeddings,
        allow_dangerous_deserialization=True  # Required for FAISS
    )

    return vector_store


def get_project_paths():
    """
    Get standard project directory paths.

    Returns:
        Dictionary with project paths
    """
    # Get the directory containing this file (src/)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to get project root
    project_root = os.path.dirname(current_dir)

    return {
        "root": project_root,
        "pdfs": os.path.join(project_root, "data", "pdfs"),
        "vector_db": os.path.join(project_root, "data", "vector_db"),
        "src": os.path.join(project_root, "src")
    }


def initialize_environment():
    """
    Load environment variables and verify OpenAI API key exists.

    Returns:
        True if API key is found, False otherwise
    """
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found in .env file")
        return False

    return True
