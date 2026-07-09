"""
Supabase pgvector 테이블 & 함수 자동 생성 스크립트
"""
import os
from dotenv import load_dotenv
load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]

from supabase import create_client
sb = create_client(SUPABASE_URL, SUPABASE_KEY)

SQL_STATEMENTS = [
    # 1. pgvector 확장
    "create extension if not exists vector;",

    # 2. 테이블
    """
    create table if not exists document_chunks (
        id          text primary key,
        text        text not null,
        source      text not null,
        page        text default '',
        tag         text default '',
        year        text default '',
        embedding   vector(1536),
        created_at  timestamptz default now()
    );
    """,

    # 3. source 인덱스
    "create index if not exists idx_document_chunks_source on document_chunks (source);",

    # 4. 유사도 검색 함수
    """
    create or replace function match_document_chunks(
        query_embedding vector(1536),
        match_count     int     default 5,
        filter_sources  text[]  default null
    )
    returns table (
        id      text,
        text    text,
        source  text,
        page    text,
        tag     text,
        year    text,
        score   float
    )
    language plpgsql
    as $$
    begin
        return query
        select
            dc.id,
            dc.text,
            dc.source,
            dc.page,
            dc.tag,
            dc.year,
            1 - (dc.embedding <=> query_embedding) as score
        from document_chunks dc
        where
            filter_sources is null
            or dc.source = any(filter_sources)
        order by dc.embedding <=> query_embedding
        limit match_count;
    end;
    $$;
    """,
]

print(f"🔗 Supabase 연결: {SUPABASE_URL}")
print()

for i, sql in enumerate(SQL_STATEMENTS, 1):
    label = sql.strip().split("\n")[0][:60]
    try:
        sb.rpc("exec_sql", {"sql": sql}).execute()
        print(f"  ✅ [{i}] {label}")
    except Exception as e:
        err = str(e)
        # exec_sql RPC가 없는 경우 → 직접 HTTP로 시도
        if "exec_sql" in err or "Could not find" in err:
            # Supabase admin SQL API 시도
            import httpx
            project_ref = SUPABASE_URL.split("//")[1].split(".")[0]
            resp = httpx.post(
                f"https://{project_ref}.supabase.co/rest/v1/rpc/query",
                headers={
                    "apikey": SUPABASE_KEY,
                    "Authorization": f"Bearer {SUPABASE_KEY}",
                    "Content-Type": "application/json",
                },
                json={"query": sql},
                timeout=30,
            )
            if resp.status_code < 300:
                print(f"  ✅ [{i}] {label}")
            else:
                print(f"  ⚠️  [{i}] 권한 부족 — SQL Editor에서 직접 실행 필요")
                print(f"       오류: {resp.text[:120]}")
        else:
            # already exists 같은 무해한 오류는 OK 처리
            if "already exists" in err.lower():
                print(f"  ✅ [{i}] {label}  (이미 존재)")
            else:
                print(f"  ⚠️  [{i}] {label}")
                print(f"       오류: {err[:120]}")

print()
print("완료. 아래에서 연결 테스트를 진행합니다...")
print()

# 연결 테스트
try:
    resp = sb.table("document_chunks").select("id", count="exact").execute()
    print(f"✅ document_chunks 테이블 확인 완료 — 현재 청크 수: {resp.count}")
except Exception as e:
    print(f"❌ 테이블 접근 실패: {e}")
    print()
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  수동 설정이 필요합니다.")
    print("  Supabase Dashboard > SQL Editor에서 아래 파일을 실행하세요:")
    print("  supabase_setup.sql")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
