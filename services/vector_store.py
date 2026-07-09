"""
벡터 스토어 — Supabase pgvector (우선) / FAISS+JSON (폴백)

환경변수 SUPABASE_URL, SUPABASE_KEY 가 설정되어 있으면 Supabase를 사용하고,
없으면 기존 FAISS 로컬 스토어로 동작합니다.
"""
import os

_USE_SUPABASE = bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"))

# ============================================================
#  Supabase 구현
# ============================================================
if _USE_SUPABASE:
    from supabase import create_client, Client

    _client: Client = None

    def _get_client() -> Client:
        global _client
        if _client is None:
            url = os.environ["SUPABASE_URL"]
            key = os.environ["SUPABASE_KEY"]
            _client = create_client(url, key)
        return _client

    def upsert_chunks(chunks: list[dict], embeddings: list[list[float]]):
        sb = _get_client()
        rows = []
        for chunk, emb in zip(chunks, embeddings):
            import hashlib
            cid = chunk.get("chunk_id") or hashlib.md5(
                f"{chunk.get('source','')}|{chunk.get('page','')}|{chunk.get('text','')[:80]}".encode()
            ).hexdigest()
            rows.append({
                "id":        cid,
                "text":      chunk.get("text", ""),
                "source":    chunk.get("source", ""),
                "page":      str(chunk.get("page", "")),
                "tag":       chunk.get("tag", ""),
                "year":      chunk.get("year", ""),
                "embedding": emb,
            })
        if rows:
            sb.table("document_chunks").upsert(rows).execute()

    def query_similar(query_embedding: list[float], n_results: int = 5,
                      filter_sources: list[str] = None) -> list[dict]:
        sb = _get_client()
        params = {
            "query_embedding": query_embedding,
            "match_count":     n_results,
        }
        if filter_sources:
            params["filter_sources"] = filter_sources
        resp = sb.rpc("match_document_chunks", params).execute()
        results = []
        for row in (resp.data or []):
            results.append({
                "text":   row["text"],
                "source": row["source"],
                "page":   row.get("page", ""),
                "tag":    row.get("tag", ""),
                "year":   row.get("year", ""),
                "score":  float(round(row.get("score", 0), 4)),
            })
        return results

    def delete_document(filename: str):
        sb = _get_client()
        sb.table("document_chunks").delete().eq("source", filename).execute()

    def list_documents() -> list[dict]:
        sb = _get_client()
        resp = sb.table("document_chunks").select("source, tag, year").execute()
        seen = {}
        for row in (resp.data or []):
            src = row.get("source", "")
            if src and src not in seen:
                seen[src] = {"filename": src, "tag": row.get("tag", ""), "year": row.get("year", "")}
        return list(seen.values())

    def get_chunk_count() -> int:
        sb = _get_client()
        resp = sb.table("document_chunks").select("id", count="exact").execute()
        return resp.count or 0

    def get_document_chunks(filename: str) -> list[dict]:
        sb = _get_client()
        resp = (
            sb.table("document_chunks")
            .select("id, text, source, page, tag, year")
            .eq("source", filename)
            .execute()
        )
        return [
            {"id": row["id"], "text": row["text"], "meta": row}
            for row in (resp.data or [])
        ]

    def update_chunk(chunk_id: str, new_text: str, new_embedding: list[float]):
        sb = _get_client()
        sb.table("document_chunks").update({
            "text":      new_text,
            "embedding": new_embedding,
        }).eq("id", chunk_id).execute()

    def update_document_meta(filename: str, tag: str = "", year: str = ""):
        sb = _get_client()
        sb.table("document_chunks").update({
            "tag":  tag,
            "year": year,
        }).eq("source", filename).execute()


# ============================================================
#  FAISS 폴백 구현 (기존 코드)
# ============================================================
else:
    import json
    import hashlib
    import numpy as np

    _DB_DIR = os.path.join(os.path.expanduser("~"), ".budget_chatbot", "vectordb")

    def _migrate_old_db():
        import shutil
        _old = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectordb")
        _old_meta = os.path.join(_old, "metadata.json")
        _old_idx  = os.path.join(_old, "index.faiss")
        if os.path.exists(_old_meta) and not os.path.exists(os.path.join(_DB_DIR, "metadata.json")):
            os.makedirs(_DB_DIR, exist_ok=True)
            import shutil as _sh
            _sh.copy2(_old_meta, os.path.join(_DB_DIR, "metadata.json"))
            if os.path.exists(_old_idx):
                _sh.copy2(_old_idx, os.path.join(_DB_DIR, "index.faiss"))

    _migrate_old_db()
    _INDEX_FILE = os.path.join(_DB_DIR, "index.faiss")
    _META_FILE  = os.path.join(_DB_DIR, "metadata.json")

    _index = None
    _metadata: list[dict] = []

    def _ensure_dir():
        os.makedirs(_DB_DIR, exist_ok=True)

    def _load():
        global _index, _metadata
        if _index is not None:
            return
        import faiss
        _ensure_dir()
        if os.path.exists(_INDEX_FILE) and os.path.exists(_META_FILE):
            _index = faiss.read_index(_INDEX_FILE)
            with open(_META_FILE, "r", encoding="utf-8") as f:
                _metadata = json.load(f)
        else:
            _index = None
            _metadata = []

    def _save():
        import faiss
        _ensure_dir()
        if _index is not None:
            faiss.write_index(_index, _INDEX_FILE)
        with open(_META_FILE, "w", encoding="utf-8") as f:
            json.dump(_metadata, f, ensure_ascii=False, indent=2)

    def _make_id(source: str, page: str, text: str) -> str:
        raw = f"{source}|{page}|{text[:80]}"
        return hashlib.md5(raw.encode()).hexdigest()

    def upsert_chunks(chunks: list[dict], embeddings: list[list[float]]):
        import faiss
        global _index, _metadata
        _load()

        dim = len(embeddings[0])
        existing_ids = {m["id"] for m in _metadata}

        new_vecs, new_metas = [], []
        for chunk, emb in zip(chunks, embeddings):
            cid = chunk.get("chunk_id") or _make_id(
                chunk.get("source", ""), str(chunk.get("page", "")), chunk.get("text", "")
            )
            if cid in existing_ids:
                continue
            vec = np.array(emb, dtype="float32")
            vec = vec / (np.linalg.norm(vec) + 1e-10)
            new_vecs.append(vec)
            new_metas.append({
                "id":     cid,
                "text":   chunk.get("text", ""),
                "source": chunk.get("source", ""),
                "page":   str(chunk.get("page", "")),
                "tag":    chunk.get("tag", ""),
                "year":   chunk.get("year", ""),
            })

        if not new_vecs:
            return

        matrix = np.stack(new_vecs)
        if _index is None:
            _index = faiss.IndexFlatIP(dim)
        _index.add(matrix)
        _metadata.extend(new_metas)
        _save()

    def query_similar(query_embedding: list[float], n_results: int = 5,
                      filter_sources: list[str] = None) -> list[dict]:
        import faiss
        _load()
        if _index is None or not _metadata:
            return []

        vec = np.array(query_embedding, dtype="float32")
        vec = vec / (np.linalg.norm(vec) + 1e-10)
        vec = vec.reshape(1, -1)

        k = min(n_results * 5, len(_metadata))
        scores, indices = _index.search(vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(_metadata):
                continue
            m = _metadata[idx]
            if filter_sources and m["source"] not in filter_sources:
                continue
            results.append({
                "text":   m["text"],
                "source": m["source"],
                "page":   m["page"],
                "tag":    m["tag"],
                "year":   m["year"],
                "score":  float(round(score, 4)),
            })
            if len(results) >= n_results:
                break

        return results

    def delete_document(filename: str):
        global _index, _metadata
        _load()
        if not _metadata:
            return

        import faiss
        keep = [i for i, m in enumerate(_metadata) if m["source"] != filename]
        if len(keep) == len(_metadata):
            return

        if not keep:
            _index = None
            _metadata = []
            _save()
            return

        dim = _index.d
        kept_vecs = []
        for i in keep:
            vec = np.zeros(dim, dtype="float32")
            _index.reconstruct(i, vec)
            kept_vecs.append(vec)

        new_index = faiss.IndexFlatIP(dim)
        new_index.add(np.stack(kept_vecs))
        _index = new_index
        _metadata = [_metadata[i] for i in keep]
        _save()

    def list_documents() -> list[dict]:
        _load()
        seen = {}
        for m in _metadata:
            src = m.get("source", "")
            if src and src not in seen:
                seen[src] = {"filename": src, "tag": m.get("tag", ""), "year": m.get("year", "")}
        return list(seen.values())

    def get_chunk_count() -> int:
        _load()
        return len(_metadata)

    def get_document_chunks(filename: str) -> list[dict]:
        _load()
        return [
            {"id": m["id"], "text": m["text"], "meta": m}
            for m in _metadata if m["source"] == filename
        ]

    def update_chunk(chunk_id: str, new_text: str, new_embedding: list[float]):
        global _index, _metadata
        _load()

        import faiss
        idx = next((i for i, m in enumerate(_metadata) if m["id"] == chunk_id), None)
        if idx is None:
            return

        _metadata[idx]["text"] = new_text

        dim = _index.d
        vecs = []
        for i in range(len(_metadata)):
            vec = np.zeros(dim, dtype="float32")
            _index.reconstruct(i, vec)
            vecs.append(vec)

        new_vec = np.array(new_embedding, dtype="float32")
        new_vec = new_vec / (np.linalg.norm(new_vec) + 1e-10)
        vecs[idx] = new_vec

        new_index = faiss.IndexFlatIP(dim)
        new_index.add(np.stack(vecs))
        _index = new_index
        _save()

    def update_document_meta(filename: str, tag: str = "", year: str = ""):
        _load()
        for m in _metadata:
            if m["source"] == filename:
                m["tag"] = tag
                m["year"] = year
        _save()
