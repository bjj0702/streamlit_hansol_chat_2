import os
import google.generativeai as genai
from typing import Generator

_model = None
_embed_model = "models/text-embedding-004"


def init_gemini(api_key: str):
    global _model
    genai.configure(api_key=api_key)
    _model = genai.GenerativeModel(
        model_name="gemini-1.5-pro",
        system_instruction=_SYSTEM_PROMPT,
    )


def get_embedding(text: str) -> list[float]:
    result = genai.embed_content(
        model=_embed_model,
        content=text,
        task_type="retrieval_document",
    )
    return result["embedding"]


def get_query_embedding(text: str) -> list[float]:
    result = genai.embed_content(
        model=_embed_model,
        content=text,
        task_type="retrieval_query",
    )
    return result["embedding"]


def generate_answer(question: str, context_chunks: list[dict], history: list[dict]) -> Generator:
    if _model is None:
        raise RuntimeError("Gemini 모델이 초기화되지 않았습니다. API 키를 먼저 입력해주세요.")

    context_text = _build_context(context_chunks)
    user_message = f"""[참고 문서]\n{context_text}\n\n[질문]\n{question}"""

    chat_history = []
    for msg in history[:-1]:
        role = "user" if msg["role"] == "user" else "model"
        chat_history.append({"role": role, "parts": [msg["content"]]})

    chat = _model.start_chat(history=chat_history)
    response = chat.send_message(user_message, stream=True)
    return response


def _build_context(chunks: list[dict]) -> str:
    if not chunks:
        return "관련 문서를 찾을 수 없습니다."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "알 수 없음")
        page = chunk.get("page", "")
        page_str = f" (p.{page})" if page else ""
        text = chunk.get("text", "")
        parts.append(f"[출처 {i}: {source}{page_str}]\n{text}")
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
