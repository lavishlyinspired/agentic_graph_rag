import pypdf
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

logger = logging.getLogger(__name__)

def load_pdf(path: str):
    """Load PDF using appropriate method based on file type"""
    logger.info(f"Loading file: {path}")
    
    # Check file extension
    file_ext = os.path.splitext(path)[1].lower()
    logger.info(f"Detected file extension: {file_ext}")
    
    if file_ext == '.txt':
        # Handle text files directly
        logger.info("Loading as text file...")
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read()
        logger.info(f"Loaded {len(text)} characters from text file")
        return {"id": path, "text": text}
    
    elif file_ext == '.pdf':
        # Handle PDF files
        logger.info("Loading as PDF file...")
        try:
            # Try the original approach first
            logger.debug("Attempting PyPDFLoader...")
            from langchain_community.document_loaders import PyPDFLoader
            pages = PyPDFLoader(path).load()
            text = "".join(p.page_content for p in pages)
            logger.info(f"Loaded {len(text)} characters from PDF using PyPDFLoader")
            return {"id": path, "text": text}
        except ImportError:
            # Fallback to direct pypdf usage
            logger.debug("PyPDFLoader not available, using pypdf directly...")
            try:
                with open(path, 'rb') as file:
                    reader = pypdf.PdfReader(file)
                    text = ""
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                logger.info(f"Loaded {len(text.strip())} characters from PDF using pypdf")
                return {"id": path, "text": text.strip()}
            except Exception as e:
                # If PDF parsing fails, try reading as text fallback
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    return {"id": path, "text": text}
                except:
                    raise Exception(f"Could not load file {path}: {e}")
    else:
        # For other file types, try reading as text
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            return {"id": path, "text": text}
        except Exception as e:
            raise Exception(f"Unsupported file type {file_ext} for {path}: {e}")

def chunk_docs(docs, chunk_size=8000, chunk_overlap=400):
    logger.info(f"Chunking {len(docs)} documents with chunk_size={chunk_size}, overlap={chunk_overlap}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in docs:
        logger.debug(f"Chunking document {d['id']} with {len(d['text'])} characters")
        parts = splitter.split_text(d["text"])
        logger.debug(f"Document {d['id']} split into {len(parts)} chunks")
        cursor = 0
        for i, t in enumerate(parts):
            start = d["text"].find(t, cursor)
            end = start + len(t)
            chunks.append({"doc_id": d["id"], "index": i, "text": t, "span": (start, end)})
            cursor = end
    logger.info(f"Created {len(chunks)} total chunks")
    return chunks
