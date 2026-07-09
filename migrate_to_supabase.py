"""
FAISS → Supabase 마이그레이션 스크립트

기존 로컬 FAISS 벡터 데이터를 Supabase로 이전합니다.
실행 전 .env에 SUPABASE_URL, SUPABASE_KEY를 설정하세요.

실행 방법:
    python migrate_to_supabase.py
"""
import os
import json
import numpy as np
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

if not SUPABASE_URL or not SUPABASE_KEY or "your-project" in SUPABASE_URL:
    print("❌ .env 파일에 SUPABASE_URL과 SUPABASE_KEY를 먼저 설정하세요.")
    exit(1)

_DB_DIR    = os.path.join(os.path.expanduser("~"), ".budget_chatbot", "vectordb")
_META_FILE = os.path.join(_DB_DIR, "metadata.json")
_IDX_FILE  = os.path.join(_DB_DIR, "index.faiss")

if not os.path.exists(_META_FILE):
    print("❌ 로컬 FAISS 데이터가 없습니다. 마이그레이션할 데이터가 없어요.")
    exit(0)

print("📂 로컬 FAISS 데이터 로딩 중...")
import faiss
index = faiss.read_index(_IDX_FILE)
with open(_META_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"   → {len(metadata)}개 청크 발견")

print("🔗 Supabase 연결 중...")
from supabase import create_client
sb = create_client(SUPABASE_URL, SUPABASE_KEY)

# 벡터 추출
dim = index.d
print(f"   → 벡터 차원: {dim}")

rows = []
for i, meta in enumerate(metadata):
    vec = np.zeros(dim, dtype="float32")
    index.reconstruct(i, vec)
    rows.append({
        "id":        meta["id"],
        "text":      meta["text"],
        "source":    meta["source"],
        "page":      meta.get("page", ""),
        "tag":       meta.get("tag", ""),
        "year":      meta.get("year", ""),
        "embedding": vec.tolist(),
    })

# 배치 업로드 (100개씩)
BATCH = 100
total = len(rows)
print(f"\n🚀 Supabase 업로드 시작 (총 {total}개, {BATCH}개 단위)...")
for start in range(0, total, BATCH):
    batch = rows[start:start + BATCH]
    sb.table("document_chunks").upsert(batch).execute()
    end = min(start + BATCH, total)
    print(f"   ✅ {end}/{total} 완료")

print(f"\n🎉 마이그레이션 완료! {total}개 청크가 Supabase에 저장되었습니다.")
print("   이제 .env의 SUPABASE_URL/KEY가 활성화된 상태로 앱을 실행하면 Supabase를 사용합니다.")
