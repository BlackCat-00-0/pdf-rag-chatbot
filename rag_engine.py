import os
import tempfile
from typing import List, Tuple
import chromadb
from pypdf import PdfReader
from google import genai


def extract_pages(uploaded_files) -> List[Tuple[str, int, str]]:
    """Return (filename, page_number, text) tuples from uploaded PDFs."""
    records = []
    for file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name
        try:
            reader = PdfReader(tmp_path)
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    records.append((file.name, idx, text))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    return records


def chunk_records(
    records: List[Tuple[str, int, str]],
    chunk_size: int = 700,
    overlap: int = 120,
):
    """Split page text into overlapping chunks with source metadata."""
    chunks, metadatas, ids = [], [], []
    step = max(1, chunk_size - overlap)

    for source, page, text in records:
        start = 0
        part = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if len(piece) >= 30:
                chunks.append(piece)
                metadatas.append({"source": source, "page": page})
                ids.append(f"{source}-p{page}-{part}")
                part += 1
            start += step
    return chunks, metadatas, ids


def index_pdfs(uploaded_files, persist_dir: str = "./chroma_db", collection_name: str = "pdf_rag") -> int:
    """Index uploaded PDFs into a persistent ChromaDB collection."""
    records = extract_pages(uploaded_files)
    chunks, metadatas, ids = chunk_records(records)
    if not chunks:
        return 0

    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    return len(chunks)


def answer_question(
    question: str,
    api_key: str,
    persist_dir: str = "./chroma_db",
    collection_name: str = "pdf_rag",
    top_k: int = 4,
):
    """Retrieve relevant chunks from ChromaDB and generate a grounded answer."""
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name=collection_name)

    results = collection.query(query_texts=[question], n_results=top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    context_blocks = []
    for meta, doc in zip(metas, docs):
        context_blocks.append(
            f"[{meta.get('source', 'doc')} - p.{meta.get('page', '?')}]\n{doc}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    genai_client = genai.Client(api_key=api_key)
    prompt = (
        "Answer the user's question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    response = genai_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text or "No response generated.", metas