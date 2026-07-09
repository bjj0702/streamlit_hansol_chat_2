-- ============================================================
-- Supabase pgvector 설정 SQL
-- Supabase Dashboard > SQL Editor에서 실행하세요
-- ============================================================

-- 1. pgvector 확장 활성화
create extension if not exists vector;

-- 2. 문서 청크 테이블 생성
create table if not exists document_chunks (
    id          text primary key,
    text        text not null,
    source      text not null,
    page        text default '',
    tag         text default '',
    year        text default '',
    embedding   vector(1536),  -- OpenAI text-embedding-3-small 차원
    created_at  timestamptz default now()
);

-- 3. source 컬럼 인덱스 (문서별 조회 최적화)
create index if not exists idx_document_chunks_source
    on document_chunks (source);

-- 4. 벡터 유사도 검색 함수 (코사인 유사도)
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

-- 5. IVFFlat 인덱스 (청크 수가 많을 때 검색 속도 향상)
-- 주의: 1000개 이상의 청크가 있을 때 활성화 권장
-- create index if not exists idx_document_chunks_embedding
--     on document_chunks using ivfflat (embedding vector_cosine_ops)
--     with (lists = 100);
