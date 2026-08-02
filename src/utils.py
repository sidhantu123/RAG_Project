import os
import glob
import re
import json
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, JSONLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


def load_pdfs(pdf_directory: str):
    """
    Load PDFs and add rich metadata for better retrieval.

    Metadata includes:
    - lecture_number: Extracted from numbered files (e.g., "05" from "05-pointers.pdf")
    - doc_type: "lecture" or "supplemental"
    - topic: Extracted from filename (e.g., "pointers" from "05-pointers.pdf")
    - filename: Original filename
    """
    pdf_pattern = os.path.join(pdf_directory, "*.pdf")
    pdf_files = sorted(glob.glob(pdf_pattern))

    all_documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(pdf_file)
        documents = loader.load()

        # Extract metadata from filename
        filename = os.path.basename(pdf_file)

        # Check if it's a numbered lecture (e.g., "01-cli-basics.pdf")
        lecture_match = re.match(r'^(\d+)-(.+)\.pdf$', filename)

        if lecture_match:
            lecture_number = lecture_match.group(1)
            topic = lecture_match.group(2).replace('-', ' ')
            doc_type = "lecture"
        else:
            # It's supplemental material (e.g., "git-tutorial.pdf")
            lecture_number = None
            topic = filename.replace('.pdf', '').replace('-', ' ')
            doc_type = "supplemental"

        # Add metadata to each document chunk
        for doc in documents:
            doc.metadata['filename'] = filename
            doc.metadata['doc_type'] = doc_type
            doc.metadata['topic'] = topic
            if lecture_number:
                doc.metadata['lecture_number'] = lecture_number

        all_documents.extend(documents)

    print(f"Loaded {len(all_documents)} pages from {len(pdf_files)} PDFs")
    return all_documents


def load_json(json_directory: str):
    """
    Load JSON files and create documents with metadata.
    """
    json_pattern = os.path.join(json_directory, "*.json")
    json_files = sorted(glob.glob(json_pattern))

    all_documents = []
    for json_file in json_files:
        with open(json_file, 'r') as f:
            data = json.load(f)

        filename = os.path.basename(json_file)
        for key, value in data.items():
            content = json.dumps(value, indent=2)
            doc = Document(
                page_content=content,
                metadata={
                    'filename': filename,
                    'key': key,
                }
            )
            all_documents.append(doc)

    print(f"Loaded {len(all_documents)} documents from {len(json_files)} JSON files")
    return all_documents


def chunk_documents(documents, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Split on paragraphs, lines, spaces
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def create_vector_store(chunks, persist_directory=None):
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
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_store = FAISS.load_local(
        persist_directory,
        embeddings,
        allow_dangerous_deserialization=True  # Required for FAISS
    )

    return vector_store


def get_project_paths():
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
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not found in .env file")
        return False
    return True
