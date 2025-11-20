import pypdf
import logging
import os

logger = logging.getLogger(__name__)

# Try to import chonkie, fall back to langchain if not available
try:
    from chonkie import TokenChunker
    CHONKIE_AVAILABLE = True
    logger.info("Chonkie library detected - using advanced semantic chunking")
except ImportError:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    CHONKIE_AVAILABLE = False
    logger.info("Chonkie not available - using RecursiveCharacterTextSplitter")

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
    """
    Chunk documents using Chonkie (if available) or fallback to RecursiveCharacterTextSplitter.
    
    Chonkie provides:
    - Token-aware chunking (respects token boundaries)
    - Better semantic coherence
    - Multiple chunking strategies (Token, Semantic, SDPMChunker)
    """
    logger.info(f"Chunking {len(docs)} documents with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    chunks = []
    
    if CHONKIE_AVAILABLE:
        try:
            # Initialize Chonkie TokenChunker
            # This respects token boundaries and creates more semantically coherent chunks
            chunker = TokenChunker(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            logger.info("Using Chonkie TokenChunker for advanced semantic chunking")
            
            for d in docs:
                logger.debug(f"Chunking document {d['id']} with {len(d['text'])} characters")
                
                # Chonkie returns Chunk objects with text and metadata
                chonkie_chunks = chunker.chunk(d["text"])
                logger.debug(f"Document {d['id']} split into {len(chonkie_chunks)} chunks using Chonkie")
                
                for i, chunk_obj in enumerate(chonkie_chunks):
                    # Extract text from Chonkie chunk object
                    chunk_text = chunk_obj.text if hasattr(chunk_obj, 'text') else str(chunk_obj)
                    
                    # Get span if available
                    if hasattr(chunk_obj, 'start_index') and hasattr(chunk_obj, 'end_index'):
                        span = (chunk_obj.start_index, chunk_obj.end_index)
                    else:
                        # Calculate span manually
                        start = d["text"].find(chunk_text)
                        end = start + len(chunk_text) if start >= 0 else len(chunk_text)
                        span = (start, end)
                    
                    chunks.append({
                        "doc_id": d["id"],
                        "index": i,
                        "text": chunk_text,
                        "span": span,
                        "chunker": "chonkie"
                    })
            
            logger.info(f"Created {len(chunks)} total chunks using Chonkie")
            return chunks
            
        except Exception as e:
            logger.warning(f"Chonkie chunking failed: {e}. Falling back to RecursiveCharacterTextSplitter")
            # Fall through to backup method
    
    # Fallback to RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    logger.info("Using RecursiveCharacterTextSplitter for chunking")
    
    for d in docs:
        logger.debug(f"Chunking document {d['id']} with {len(d['text'])} characters")
        parts = splitter.split_text(d["text"])
        logger.debug(f"Document {d['id']} split into {len(parts)} chunks")
        cursor = 0
        for i, t in enumerate(parts):
            start = d["text"].find(t, cursor)
            end = start + len(t)
            chunks.append({
                "doc_id": d["id"],
                "index": i,
                "text": t,
                "span": (start, end),
                "chunker": "langchain"
            })
            cursor = end
    
    logger.info(f"Created {len(chunks)} total chunks")
    return chunks
