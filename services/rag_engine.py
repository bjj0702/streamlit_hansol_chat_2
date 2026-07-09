from .openai_client import get_query_embedding, get_embedding, generate_answer
from .vector_store import query_similar, upsert_chunks
from .document_processor import process_file


def ingest_document(file_bytes: bytes, filename: str, tag: str = "", year: str = "") -> int:
    import io
    chunks = process_file(io.BytesIO(file_bytes), filename)
    if not chunks:
        return 0
    for chunk in chunks:
        chunk["tag"] = tag
        chunk["year"] = year

    embeddings = [get_embedding(c["text"]) for c in chunks]
    upsert_chunks(chunks, embeddings)
    return len(chunks)


def answer_question(question: str, history: list[dict], filter_sources: list[str] = None, top_k: int = 5):
    query_emb = get_query_embedding(question)
    chunks = query_similar(query_emb, n_results=top_k, filter_sources=filter_sources)

    if not chunks or all(c["score"] < 0.3 for c in chunks):
        return None, []

    response = generate_answer(question, chunks, history)
    return response, chunks
