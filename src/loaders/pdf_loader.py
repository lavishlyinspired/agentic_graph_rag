from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_pdf(path: str):
    pages = PyPDFLoader(path).load()
    text = "
".join(p.page_content for p in pages)
    return {"id": path, "text": text}

def chunk_docs(docs, chunk_size=8000, chunk_overlap=400):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in docs:
        parts = splitter.split_text(d["text"])
        cursor = 0
        for i, t in enumerate(parts):
            start = d["text"].find(t, cursor)
            end = start + len(t)
            chunks.append({"doc_id": d["id"], "index": i, "text": t, "span": (start, end)})
            cursor = end
    return chunks
