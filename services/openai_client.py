import os
from openai import OpenAI
from typing import Generator

_client: OpenAI = None
_CHAT_MODEL = "gpt-4o"
_EMBED_MODEL = "text-embedding-3-small"


def init_openai(api_key: str):
    global _client
    _client = OpenAI(api_key=api_key)
    # 간단한 유효성 확인
    _client.models.list()


def get_embedding(text: str) -> list[float]:
    resp = _client.embeddings.create(model=_EMBED_MODEL, input=text)
    return resp.data[0].embedding


def get_query_embedding(text: str) -> list[float]:
    return get_embedding(text)


def generate_answer(question: str, context_chunks: list[dict], history: list[dict]):
    if _client is None:
        raise RuntimeError("OpenAI 클라이언트가 초기화되지 않았습니다. API 키를 먼저 입력해주세요.")

    context_text = _build_context(context_chunks)
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]

    for msg in history[:-1]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({
        "role": "user",
        "content": f"[참고 문서]\n{context_text}\n\n[질문]\n{question}"
    })

    stream = _client.chat.completions.create(
        model=_CHAT_MODEL,
        messages=messages,
        stream=True,
    )
    return stream


def _build_context(chunks: list[dict]) -> str:
    if not chunks:
        return "관련 문서를 찾을 수 없습니다."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "알 수 없음")
        page = chunk.get("page", "")
        page_str = f" (p.{page})" if page else ""
        parts.append(f"[출처 {i}: {source}{page_str}]\n{chunk.get('text', '')}")
    return "\n\n".join(parts)


_SYSTEM_PROMPT = """당신은 예산 지침 및 예산 관련 문서를 기반으로 질문에 답변하는 전문 예산 챗봇입니다.

## 답변 원칙
1. **반드시 제공된 [참고 문서]의 내용만을 근거로 답변**하세요.
2. 참고 문서에 관련 내용이 없으면 "업로드된 문서에서 해당 내용을 찾을 수 없습니다."라고 명확히 안내하세요.
3. 임의로 내용을 추측하거나 창작하지 마세요 (할루시네이션 금지).
4. 답변 마지막에 반드시 **[출처]** 섹션을 추가하여 참조한 문서명과 페이지를 명시하세요.

## 예산 도메인 규칙
- 예산 코드(예: 301-01, 401-02)가 언급되면 정확하게 식별하여 답변하세요.
- 금액 단위(원, 천원, 백만원)를 명확히 구분하여 표기하세요.
- 회계연도가 다른 문서가 여러 개 있을 경우, 어느 연도 기준인지 명시하세요.
- 예산 지침과 예산 실적 자료를 구분하여 안내하세요.

## 답변 형식
- 명확하고 구조적으로 작성하세요.
- 필요 시 목록(bullet point)이나 표 형식을 활용하세요.
- 전문 용어는 쉽게 풀어서 설명하세요.
"""
