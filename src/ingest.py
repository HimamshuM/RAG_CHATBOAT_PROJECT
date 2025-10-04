"""
Ingest documents into FAISS vector store.

- Loads docx and pdf from data/
- Chunks text
- Computes embeddings via sentence-transformers (HF)
- Builds FAISS index saved to INDEX_PATH
"""

import os
import pickle
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()

# Use relative imports
from .config import settings
from .utils import ensure_dir, make_text_splitter

def load_documents(data_dir: str = None):
    if data_dir is None:
        # Get the project root directory (parent of src)
        project_root = Path(__file__).parent.parent
        data_dir = project_root / "data"
    else:
        data_dir = Path(data_dir)
    
    # Check if directory exists
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    print(f"Loading documents from: {data_dir}")
    
    docs = []
    for p in data_dir.iterdir():
        if p.suffix.lower() in [".docx", ".doc"]:
            print(f"Loading Word document: {p.name}")
            loader = UnstructuredWordDocumentLoader(str(p))
            docs.extend(loader.load())
        elif p.suffix.lower() == ".pdf":
            print(f"Loading PDF document: {p.name}")
            loader = PyPDFLoader(str(p))
            docs.extend(loader.load())
        elif p.suffix.lower() in [".md", ".txt"]:
            print(f"Loading text document: {p.name}")
            # simple loader for plain text
            with open(p, "r", encoding="utf-8") as f:
                txt = f.read()
            docs.append(Document(page_content=txt, metadata={"source": str(p)}))
        else:
            print(f"Skipping unsupported file: {p.name}")
    
    return docs

def main():
    print("Loading documents...")
    try:
        docs = load_documents()  # This will use the default data directory
        print(f"Loaded {len(docs)} raw documents")
        
        if len(docs) == 0:
            print("No documents found! Please check:")
            print("1. The data directory exists and contains files")
            print("2. The files are in supported formats (.docx, .pdf, .txt, .md)")
            return

        text_splitter = make_text_splitter(settings.chunk_size, settings.chunk_overlap)
        print("Splitting into chunks...")
        docs_chunks = text_splitter.split_documents(docs)
        print(f"Total chunks: {len(docs_chunks)}")

        # Use sentence-transformers via LangChain HuggingFaceEmbeddings wrapper
        print("Computing embeddings...")
        hf = HuggingFaceEmbeddings(model_name=settings.embedding_model)

        # Build vectorstore
        print("Building FAISS index...")
        faiss_index = FAISS.from_documents(docs_chunks, hf)

        # ensure dir
        ensure_dir(settings.index_path)
        with open(settings.index_path, "wb") as f:
            pickle.dump(faiss_index, f)
        print(f"Saved FAISS index to {settings.index_path}")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please create a 'data' directory in the project root and add your documents there.")
        print("Project structure should be:")
        print("chatbot/")
        print("├── data/")
        print("│   ├── FAQ.docx")
        print("│   └── other_documents...")
        print("└── src/")
    except Exception as e:
        print(f"Error during ingestion: {e}")

if __name__ == "__main__":
    main()