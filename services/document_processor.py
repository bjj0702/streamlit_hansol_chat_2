import io
import re
import hashlib
from pathlib import Path
from typing import BinaryIO

import fitz  # PyMuPDF
from docx import Document as DocxDocument
import openpyxl


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def process_file(file_obj: BinaryIO, filename: str) -> list[dict]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        pages = _parse_pdf(file_obj)
    elif ext == ".docx":
        pages = _parse_docx(file_obj)
    elif ext in (".xlsx", ".xls"):
        pages = _parse_xlsx(file_obj)
    else:
        raise ValueError(f"지원하지 않는 파일 형식입니다: {ext}")

    chunks = []
    for page_num, text in pages:
        for chunk in _chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            if chunk.strip():
                chunks.append({
                    "text": chunk.strip(),
                    "source": filename,
                    "page": page_num,
                    "chunk_id": _make_id(filename, page_num, chunk),
                })
    return chunks


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.md5(file_bytes).hexdigest()


def _parse_pdf(file_obj: BinaryIO) -> list[tuple[int, str]]:
    data = file_obj.read() if not isinstance(file_obj, bytes) else file_obj
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for i, page in enumerate(doc, 1):
        text = page.get_text("text")
        # Extract tables as text
        tabs = page.find_tables()
        if tabs.tables:
            for table in tabs.tables:
                rows = table.extract()
                table_text = "\n".join(
                    " | ".join(str(c) if c else "" for c in row) for row in rows if row
                )
                text += f"\n[표]\n{table_text}\n"
        pages.append((i, text))
    return pages


def _parse_docx(file_obj: BinaryIO) -> list[tuple[int, str]]:
    data = file_obj.read() if not isinstance(file_obj, bytes) else file_obj
    doc = DocxDocument(io.BytesIO(data))
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells)
            if row_text.strip():
                full_text.append(row_text)
    return [(1, "\n".join(full_text))]


def _parse_xlsx(file_obj: BinaryIO) -> list[tuple[int, str]]:
    data = file_obj.read() if not isinstance(file_obj, bytes) else file_obj
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    pages = []
    for sheet_idx, sheet_name in enumerate(wb.sheetnames, 1):
        ws = wb[sheet_name]
        rows_text = []
        for row in ws.iter_rows(values_only=True):
            if any(cell is not None for cell in row):
                row_str = " | ".join(str(c) if c is not None else "" for c in row)
                rows_text.append(row_str)
        if rows_text:
            pages.append((sheet_idx, f"[시트: {sheet_name}]\n" + "\n".join(rows_text)))
    return pages


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += size - overlap
    return chunks


def _make_id(filename: str, page: int, text: str) -> str:
    raw = f"{filename}_{page}_{text[:50]}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()
