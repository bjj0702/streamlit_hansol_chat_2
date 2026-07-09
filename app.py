import os
import json
import hashlib
import datetime
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from services.openai_client import init_openai, get_embedding
from services.rag_engine import ingest_document, answer_question
from services.vector_store import (
    list_documents, delete_document, get_chunk_count,
    get_document_chunks, update_chunk,
)
from services.document_processor import compute_file_hash

# ── 관리자 자격증명 (Streamlit secrets → 환경변수 → 기본값 순) ─────────────────
def _secret(key, default=""):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)

ADMIN_ID = _secret("ADMIN_ID", "admin")
ADMIN_PW = _secret("ADMIN_PW", "admin1234")

# ── 파일 경로 ──────────────────────────────────────────────────────────────────
_DATA_DIR    = os.path.join(os.path.expanduser("~"), ".budget_chatbot")
os.makedirs(_DATA_DIR, exist_ok=True)
API_KEY_FILE = os.path.join(_DATA_DIR, "api_key.txt")
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "chat_history.json")
BUDGET_FILE  = os.path.join(os.path.dirname(__file__), "budget_status.json")
QNA_FILE     = os.path.join(os.path.dirname(__file__), "qna_posts.json")

# ── 예산 현황 데이터 ───────────────────────────────────────────────────────────
_EMPTY_BUDGET = {"projects": [], "budget_plans": [], "transactions": []}

def load_budget():
    if os.path.exists(BUDGET_FILE):
        try:
            with open(BUDGET_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 구형 포맷(list) → 신형 포맷(dict) 마이그레이션
            if isinstance(data, list):
                return dict(_EMPTY_BUDGET)
            return data
        except Exception:
            pass
    return dict(_EMPTY_BUDGET)

def save_budget(data):
    with open(BUDGET_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# ── Q&A 게시판 데이터 ──────────────────────────────────────────────────────────
def load_qna():
    if os.path.exists(QNA_FILE):
        try:
            with open(QNA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_qna(posts):
    with open(QNA_FILE, "w", encoding="utf-8") as f:
        json.dump(posts, f, ensure_ascii=False, indent=2)

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_history(sessions):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(sessions, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

# ── 페이지 설정 ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="예산 챗봇",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.source-card {
    background: #f0f4ff;
    border-left: 3px solid #4a6fa5;
    padding: 8px 12px;
    border-radius: 4px;
    margin: 4px 0;
    font-size: 0.85rem;
    color: #333;
}
.score-badge {
    background: #4a6fa5;
    color: white;
    padding: 1px 6px;
    border-radius: 10px;
    font-size: 0.75rem;
}
.board-card {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 12px;
    background: #fafafa;
}
/* Q&A 네비게이션: 버튼을 서브헤더처럼 스타일링 */
div:has(> #qna-nav-anchor) + div button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    padding: 0.2rem 0 !important;
    text-align: left !important;
    color: inherit !important;
    cursor: pointer !important;
    letter-spacing: -0.01em !important;
}
div:has(> #qna-nav-anchor) + div button:hover {
    background: rgba(151, 166, 195, 0.15) !important;
    border-radius: 4px !important;
}
div:has(> #qna-nav-anchor) + div button:focus:not(:active) {
    box-shadow: none !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state 초기화 ───────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "api_key_valid": False,
    "uploaded_hashes": {},
    "selected_docs": [],
    "feedback": {},
    "is_admin": False,
    "show_admin_login": False,
    "chat_sessions": load_history(),
    "current_session_id": None,
    "page": "chat",           # "chat" | "board" | "budget"
    "board_selected_doc": None,
    "board_edits": {},
    "budget_data": load_budget(),   # {projects, budget_plans, transactions}
    "budget_tab": "overview",       # "overview" | "manage"
    "budget_selected_pid": None,    # 사이드바에서 선택된 과제 ID
    "qna_posts": load_qna(),        # Q&A 게시글 목록
    "qna_selected_id": None,        # 현재 열람 중인 게시글 ID
    "qna_writing": False,           # 글쓰기 폼 표시 여부
    "qna_editing": False,           # 게시글 수정 모드
    "qna_confirm_delete": False,    # 게시글 삭제 확인 대기
    "qna_edit_comment_idx": None,   # 수정 중인 댓글 인덱스
    "qna_pw_verified": None,        # 비밀번호 인증된 게시글 ID
    "qna_pending_action": None,     # 비밀번호 인증 후 실행할 동작 ('edit'|'delete')
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── API 키 자동 적용 (secrets → 환경변수 → 저장된 파일 순) ──────────────────
def _load_saved_api_key():
    try:
        if os.path.exists(API_KEY_FILE):
            with open(API_KEY_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
    except Exception:
        pass
    return ""

def _save_api_key(key: str):
    try:
        with open(API_KEY_FILE, "w", encoding="utf-8") as f:
            f.write(key)
    except Exception:
        pass

_auto_key = _secret("OPENAI_API_KEY", "") or _load_saved_api_key()
if _auto_key and not st.session_state.api_key_valid:
    try:
        init_openai(_auto_key)
        st.session_state.api_key_valid = True
    except Exception:
        pass

# ── 대화 세션 헬퍼 ─────────────────────────────────────────────────────────────
def get_session_title(messages):
    for m in messages:
        if m["role"] == "user":
            t = m["content"][:30]
            return t + ("..." if len(m["content"]) > 30 else "")
    return "새 대화"

def save_current_session():
    if not st.session_state.messages:
        return
    sessions = st.session_state.chat_sessions
    sid = st.session_state.current_session_id
    title = get_session_title(st.session_state.messages)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    if sid:
        for s in sessions:
            if s["id"] == sid:
                s["messages"] = st.session_state.messages
                s["title"] = title
                break
    else:
        sid = hashlib.md5(now.encode()).hexdigest()[:8]
        sessions.insert(0, {
            "id": sid, "title": title,
            "messages": st.session_state.messages, "created_at": now,
        })
        st.session_state.current_session_id = sid
        st.session_state.chat_sessions = sessions
    save_history(sessions)

def load_session(sid):
    for s in st.session_state.chat_sessions:
        if s["id"] == sid:
            st.session_state.messages = s["messages"]
            st.session_state.current_session_id = sid
            st.session_state.feedback = {}
            break

def delete_session(sid):
    st.session_state.chat_sessions = [
        s for s in st.session_state.chat_sessions if s["id"] != sid
    ]
    if st.session_state.current_session_id == sid:
        st.session_state.messages = []
        st.session_state.current_session_id = None
    save_history(st.session_state.chat_sessions)


# ════════════════════════════════════════════════════════════════════════════
#  사이드바
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("💰 예산 챗봇")
    st.caption("예산 지침 문서 기반 AI 질의응답")

    # ── 채팅 네비게이션 버튼 ─────────────────────────────────────────────────
    btn_type = "primary" if st.session_state.page == "chat" else "secondary"
    if st.button("💬 채팅", use_container_width=True, type=btn_type, key="nav_chat"):
        save_current_session()
        st.session_state.messages = []
        st.session_state.current_session_id = None
        st.session_state.feedback = {}
        st.session_state.page = "chat"
        st.rerun()

    if st.session_state.is_admin:
        btn_type = "primary" if st.session_state.page == "board" else "secondary"
        if st.button("📋 편집 게시판", use_container_width=True, type=btn_type, key="nav_board"):
            st.session_state.page = "board"
            st.session_state.board_selected_doc = None
            st.session_state.board_edits = {}
            st.rerun()

    st.divider()

    # ── 📊 예산 현황 (섹션 헤더 + 과제 목록) ─────────────────────────────────
    st.subheader("📊 예산 현황")
    _sidebar_projects = st.session_state.budget_data.get("projects", [])
    if not _sidebar_projects:
        st.caption("등록된 과제가 없습니다.")
    else:
        for _sp in _sidebar_projects:
            _is_sel = (st.session_state.page == "budget"
                       and st.session_state.get("budget_selected_pid") == _sp["id"])
            _label = ("▶ " if _is_sel else "") + _sp["name"]
            if st.button(_label, key=f"proj_nav_{_sp['id']}", use_container_width=True,
                         help=f"[{_sp['id']}] 담당: {_sp.get('manager','')}"):
                st.session_state.page = "budget"
                st.session_state["budget_selected_pid"] = _sp["id"]
                st.rerun()

    # ── 대화 기록 / 학습 문서 (채팅 탭 전용) ──────────────────────────────────
    if st.session_state.page == "chat":
        st.divider()   # border 중복 제거: 예산현황 뒤 구분선은 여기서만

        st.subheader("🗂️ 대화 기록")
        sessions = st.session_state.chat_sessions
        if not sessions:
            st.caption("저장된 대화 기록이 없습니다.")
        else:
            for s in sessions:
                is_current = s["id"] == st.session_state.current_session_id
                col_t, col_d = st.columns([5, 1])
                with col_t:
                    label = ("▶ " if is_current else "") + s["title"]
                    if st.button(label, key=f"sess_{s['id']}", use_container_width=True,
                                 help=s["created_at"]):
                        save_current_session()
                        load_session(s["id"])
                        st.rerun()
                with col_d:
                    if st.button("🗑", key=f"delsess_{s['id']}", help="삭제"):
                        delete_session(s["id"])
                        st.rerun()

        st.divider()

        st.subheader("📚 학습 문서")
        docs = list_documents()
        if not docs:
            st.caption("등록된 문서가 없습니다.")
        else:
            all_names = [d["filename"] for d in docs]
            valid_selected = [d for d in st.session_state.selected_docs if d in all_names]
            selected = st.multiselect(
                "검색 범위",
                options=all_names,
                default=valid_selected,
                label_visibility="collapsed",
            )
            st.session_state.selected_docs = selected
            chunk_count = get_chunk_count()
            st.caption(f"총 {len(docs)}개 문서 / {chunk_count:,}개 청크")

        if st.session_state.messages:
            st.divider()
            export_data = json.dumps(st.session_state.messages, ensure_ascii=False, indent=2)
            st.download_button(
                "💾 대화 내보내기",
                data=export_data,
                file_name=f"chat_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True,
            )

    # ── 📝 Q&A 게시판 — 구분선 1개 + 헤더 스타일 버튼 + 구분선 1개 ──────────
    st.divider()
    st.markdown('<span id="qna-nav-anchor"></span>', unsafe_allow_html=True)
    if st.button("📝 Q&A 게시판", key="nav_qna", use_container_width=True):
        st.session_state.page = "qna"
        st.session_state.qna_selected_id = None
        st.session_state.qna_writing = False
        st.rerun()
    st.divider()

    # ── 관리자 전용: 문서 업로드 & 관리 (채팅/게시판 탭에서만 표시) ───────────
    if st.session_state.is_admin and st.session_state.page in ("chat", "board"):
        st.subheader("📁 문서 업로드 (관리자)")
        if not st.session_state.api_key_valid:
            st.warning("API 키가 설정되지 않았습니다. .env 파일에 OPENAI_API_KEY를 입력하세요.")
        else:
            uploaded_files = st.file_uploader(
                "PDF, DOCX, XLSX",
                type=["pdf", "docx", "xlsx"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            c1, c2 = st.columns(2)
            with c1:
                doc_tag = st.selectbox("유형", ["지침", "실적", "기타"], label_visibility="collapsed")
            with c2:
                doc_year = st.text_input("연도", placeholder="2024", label_visibility="collapsed")

            if uploaded_files and st.button("📤 업로드 & 처리", use_container_width=True):
                for uf in uploaded_files:
                    file_bytes = uf.read()
                    file_hash = compute_file_hash(file_bytes)
                    if file_hash in st.session_state.uploaded_hashes:
                        st.warning(f"⚠️ '{uf.name}' 이미 처리됨")
                        continue
                    with st.spinner(f"'{uf.name}' 처리 중..."):
                        try:
                            count = ingest_document(
                                file_bytes, uf.name,
                                tag=doc_tag, year=doc_year.strip(),
                            )
                            st.session_state.uploaded_hashes[file_hash] = uf.name
                            st.success(f"✅ {count}개 청크 저장 완료")
                        except Exception as e:
                            st.error(f"❌ 처리 실패: {e}")

        # ── 업로드된 문서 관리 (삭제) ─────────────────────────────────────────
        docs = list_documents()
        if docs:
            st.divider()
            st.subheader("🗂️ 문서 관리 (관리자)")
            for doc in docs:
                c1, c2 = st.columns([5, 1])
                with c1:
                    label = doc["filename"]
                    if doc.get("tag"):
                        label += f" [{doc['tag']}]"
                    if doc.get("year"):
                        label += f" ({doc['year']})"
                    st.caption(label)
                with c2:
                    if st.button("🗑", key=f"admindel_{doc['filename']}", help="삭제"):
                        delete_document(doc["filename"])
                        st.rerun()

        st.divider()

    # ── 관리자 로그인 / 설정 영역 (항상 하단) ─────────────────────────────────
    if st.session_state.is_admin:
        # 로그아웃은 항상 표시
        if st.button("관리자 로그아웃", use_container_width=True):
            st.session_state.is_admin = False
            st.session_state.show_admin_login = False
            st.session_state.page = "chat"
            st.rerun()

    elif st.session_state.show_admin_login:
        st.subheader("🔐 관리자 로그인")
        with st.form("admin_login_form", clear_on_submit=False):
            admin_id_input = st.text_input("아이디", placeholder="아이디",
                                            label_visibility="collapsed")
            admin_pw_input = st.text_input("비밀번호", type="password", placeholder="비밀번호",
                                            label_visibility="collapsed")
            c1, c2 = st.columns(2)
            login_btn  = c1.form_submit_button("로그인",  use_container_width=True)
            cancel_btn = c2.form_submit_button("취소",    use_container_width=True)

            if login_btn:
                if admin_id_input != ADMIN_ID:
                    st.error("ID가 잘못 입력되었습니다.")
                elif admin_pw_input != ADMIN_PW:
                    st.error("PW가 잘못 입력되었습니다.")
                else:
                    st.session_state.is_admin = True
                    st.session_state.show_admin_login = False
                    st.rerun()
            if cancel_btn:
                st.session_state.show_admin_login = False
                st.rerun()
    else:
        if st.button("⚙️ 관리자", use_container_width=True):
            st.session_state.show_admin_login = True
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
#  메인 영역 — 예산 현황
# ════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "budget":
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd

    st.header("📊 예산 현황")

    bd = st.session_state.budget_data
    projects  = bd.get("projects", [])
    bplans    = bd.get("budget_plans", [])
    txns      = bd.get("transactions", [])

    # ── 과제 없으면 안내 ───────────────────────────────────────────────────
    if not projects:
        st.info("등록된 과제가 없습니다." + (" 아래 [관리] 탭에서 과제를 추가하세요." if st.session_state.is_admin else " 관리자에게 문의하세요."))
        if not st.session_state.is_admin:
            st.stop()

    # ── 탭: 현황 / 관리(관리자) ────────────────────────────────────────────
    if st.session_state.is_admin:
        tab_overview, tab_manage = st.tabs(["📈 집행 현황", "⚙️ 데이터 관리"])
    else:
        tab_overview = st.container()
        tab_manage = None

    # ════════════════════════════
    #  탭 1 — 집행 현황
    # ════════════════════════════
    with tab_overview:
        if not projects:
            st.info("과제를 먼저 등록해 주세요.")
        else:
            # 과제 선택 (사이드바 클릭 또는 selectbox)
            pid_map = {p["id"]: p["name"] for p in projects}
            default_pid = st.session_state.get("budget_selected_pid") or projects[0]["id"]
            if default_pid not in pid_map:
                default_pid = projects[0]["id"]
            sel_pid = st.selectbox(
                "과제 선택",
                options=list(pid_map.keys()),
                index=list(pid_map.keys()).index(default_pid),
                format_func=lambda x: f"[{x}] {pid_map[x]}",
            )
            st.session_state["budget_selected_pid"] = sel_pid

            proj_plans = [p for p in bplans if p["project_id"] == sel_pid]
            proj_txns  = [t for t in txns  if t["project_id"] == sel_pid]

            # ── 집계 ──────────────────────────────────────────────────────
            def agg(items_list, key, category=None):
                return sum(
                    r.get(key, 0) for r in items_list
                    if category is None or r.get("category") == category
                )

            total_plan  = agg(proj_plans, "planned")
            direct_plan = agg(proj_plans, "planned", "직접비")
            indir_plan  = agg(proj_plans, "planned", "간접비")

            total_exec  = agg(proj_txns, "amount_excl_vat")
            direct_exec = agg(proj_txns, "amount_excl_vat", "직접비")
            indir_exec  = agg(proj_txns, "amount_excl_vat", "간접비")

            ratio_total  = total_exec / total_plan  if total_plan  else 0
            ratio_direct = direct_exec / direct_plan if direct_plan else 0
            ratio_indir  = indir_exec  / indir_plan  if indir_plan  else 0

            # ── 요약 메트릭 ───────────────────────────────────────────────
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("총 예산",  f"₩{total_plan:,.0f}")
            m2.metric("총 집행액", f"₩{total_exec:,.0f}")
            m3.metric("집행률",    f"{ratio_total*100:.1f}%")
            m4.metric("잔액",      f"₩{total_plan - total_exec:,.0f}")

            st.divider()

            # ── 직접비 / 간접비 집행률 ────────────────────────────────────
            c_d, c_i = st.columns(2)

            def _color(r):
                if r > 1.0:   return "#FF4B4B"
                if r >= 0.85: return "#FFA500"
                return "#21C55D"

            for col, label, plan, exec_, ratio in [
                (c_d, "직접비", direct_plan, direct_exec, ratio_direct),
                (c_i, "간접비", indir_plan,  indir_exec,  ratio_indir),
            ]:
                with col:
                    color = _color(ratio)
                    st.markdown(
                        f"<h4 style='margin-bottom:4px'>{label}</h4>"
                        f"<div style='font-size:1.5rem;font-weight:700;color:{color}'>{ratio*100:.1f}%</div>"
                        f"<div style='color:#666;font-size:0.85rem'>집행 ₩{exec_:,.0f} / 예산 ₩{plan:,.0f}</div>",
                        unsafe_allow_html=True,
                    )
                    bar = min(ratio, 1.0)
                    st.markdown(
                        f"<div style='background:#eee;border-radius:6px;height:10px;margin:8px 0 16px;'>"
                        f"<div style='width:{bar*100:.1f}%;background:{color};height:10px;border-radius:6px;'></div></div>",
                        unsafe_allow_html=True,
                    )

            st.divider()

            # ── 비목별 집행률 차트 ────────────────────────────────────────
            st.subheader("비목별 집행 현황")

            # plan 기준으로 비목 목록 구성
            item_map = {}
            for p in proj_plans:
                key = (p["category"], p["item"])
                item_map[key] = {"category": p["category"], "item": p["item"],
                                  "planned": p["planned"], "executed": 0}
            for t in proj_txns:
                key = (t.get("category", ""), t["item"])
                if key in item_map:
                    item_map[key]["executed"] += t.get("amount_excl_vat", 0)

            if item_map:
                rows = list(item_map.values())
                df = pd.DataFrame(rows)
                df["집행률(%)"] = (df["executed"] / df["planned"] * 100).fillna(0).round(1)
                df["비목"] = df["category"] + " > " + df["item"]

                fig = go.Figure()
                fig.add_bar(
                    name="예산", x=df["비목"], y=df["planned"],
                    marker_color="rgba(74,111,165,0.25)",
                    text=df["planned"].apply(lambda v: f"₩{v/1e6:.0f}M"),
                    textposition="outside",
                )
                fig.add_bar(
                    name="집행액", x=df["비목"], y=df["executed"],
                    marker_color="rgba(74,111,165,0.85)",
                    text=df["executed"].apply(lambda v: f"₩{v/1e6:.0f}M"),
                    textposition="outside",
                )
                fig.update_layout(
                    barmode="overlay",
                    height=380,
                    margin=dict(t=20, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    yaxis_title="금액 (원)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)

                # 테이블
                st.divider()
                st.subheader("비목별 상세 테이블")
                hdr = st.columns([2, 2, 2, 2, 2])
                for h, t_label in zip(hdr, ["구분", "비목", "예산(원)", "집행액(원)", "집행률"]):
                    h.markdown(f"**{t_label}**")
                st.divider()
                for row in rows:
                    ratio_r = row["executed"] / row["planned"] if row["planned"] else 0
                    color_r = _color(ratio_r)
                    c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 2])
                    c1.write(row["category"])
                    c2.write(row["item"])
                    c3.write(f"₩{row['planned']:,.0f}")
                    c4.write(f"₩{row['executed']:,.0f}")
                    c5.markdown(
                        f"<span style='color:{color_r};font-weight:700'>{ratio_r*100:.1f}%</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div style='background:#eee;border-radius:4px;height:5px;margin:-6px 0 10px;'>"
                        f"<div style='width:{min(ratio_r,1)*100:.1f}%;background:{color_r};height:5px;border-radius:4px;'></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("예산 계획이 없습니다. 관리자가 예산 계획을 등록해야 합니다.")

            # ── 최근 집행 내역 ────────────────────────────────────────────
            if proj_txns:
                st.divider()
                st.subheader("최근 집행 내역")
                df_txn = pd.DataFrame(proj_txns)[["date", "category", "item", "amount_excl_vat", "vat", "vendor", "memo"]]
                df_txn.columns = ["날짜", "구분", "비목", "공급가액(원)", "부가세(원)", "거래처", "비고"]
                df_txn = df_txn.sort_values("날짜", ascending=False)
                st.dataframe(df_txn, use_container_width=True, hide_index=True)

    # ════════════════════════════
    #  탭 2 — 데이터 관리 (관리자)
    # ════════════════════════════
    if tab_manage is not None:
        with tab_manage:
            mgmt_tab1, mgmt_tab2, mgmt_tab3 = st.tabs(["🏗 과제 관리", "📋 예산 계획", "💸 집행 내역"])

            # ── 과제 관리 ─────────────────────────────────────────────────
            with mgmt_tab1:
                st.subheader("과제 목록")
                if projects:
                    for i, p in enumerate(projects):
                        c1, c2, c3, c4 = st.columns([2, 4, 2, 1])
                        c1.write(p["id"])
                        c2.write(p["name"])
                        c3.write(p.get("manager", ""))
                        if c4.button("🗑", key=f"del_proj_{i}"):
                            projects.pop(i)
                            bd["projects"] = projects
                            st.session_state.budget_data = bd
                            save_budget(bd)
                            st.rerun()
                else:
                    st.caption("등록된 과제가 없습니다.")

                st.divider()
                st.subheader("과제 추가")
                pf1, pf2, pf3 = st.columns(3)
                new_pid  = pf1.text_input("과제 ID",  placeholder="P001", key="new_pid")
                new_pnm  = pf2.text_input("과제명",   placeholder="스마트 팩토리 자동화", key="new_pnm")
                new_pmgr = pf3.text_input("담당자",   placeholder="홍길동", key="new_pmgr")
                if st.button("➕ 과제 추가", type="primary", key="add_proj"):
                    if not new_pid or not new_pnm:
                        st.warning("과제 ID와 과제명은 필수입니다.")
                    elif any(p["id"] == new_pid for p in projects):
                        st.error("이미 존재하는 과제 ID입니다.")
                    else:
                        projects.append({"id": new_pid, "name": new_pnm, "manager": new_pmgr})
                        bd["projects"] = projects
                        st.session_state.budget_data = bd
                        save_budget(bd)
                        st.success(f"과제 '{new_pnm}' 추가 완료")
                        st.rerun()

            # ── 예산 계획 ─────────────────────────────────────────────────
            with mgmt_tab2:
                if not projects:
                    st.warning("과제를 먼저 등록하세요.")
                else:
                    st.subheader("예산 계획 목록")
                    if bplans:
                        for i, bp in enumerate(bplans):
                            c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 1])
                            c1.write(bp["project_id"])
                            c2.write(bp["category"])
                            c3.write(bp["item"])
                            c4.write(f"₩{bp['planned']:,.0f}")
                            if c5.button("🗑", key=f"del_bp_{i}"):
                                bplans.pop(i)
                                bd["budget_plans"] = bplans
                                st.session_state.budget_data = bd
                                save_budget(bd)
                                st.rerun()
                    else:
                        st.caption("등록된 예산 계획이 없습니다.")

                    st.divider()
                    st.subheader("예산 계획 추가")
                    bf1, bf2, bf3, bf4 = st.columns(4)
                    bp_pid  = bf1.selectbox("과제", options=[p["id"] for p in projects],
                                             format_func=lambda x: f"{x} {pid_map.get(x,'')}", key="bp_pid")
                    bp_cat  = bf2.selectbox("구분", ["직접비", "간접비"], key="bp_cat")
                    bp_item = bf3.text_input("비목명", placeholder="인건비", key="bp_item")
                    bp_amt  = bf4.number_input("예산(원)", min_value=0.0, step=1000000.0, format="%.0f", key="bp_amt")
                    if st.button("➕ 예산 계획 추가", type="primary", key="add_bp"):
                        if not bp_item:
                            st.warning("비목명을 입력하세요.")
                        else:
                            bplans.append({"project_id": bp_pid, "category": bp_cat,
                                           "item": bp_item, "planned": bp_amt})
                            bd["budget_plans"] = bplans
                            st.session_state.budget_data = bd
                            save_budget(bd)
                            st.success("추가 완료")
                            st.rerun()

            # ── 집행 내역 ─────────────────────────────────────────────────
            with mgmt_tab3:
                if not projects:
                    st.warning("과제를 먼저 등록하세요.")
                else:
                    st.subheader("집행 내역 목록")
                    if txns:
                        df_all = pd.DataFrame(txns)
                        st.dataframe(df_all, use_container_width=True, hide_index=True, height=220)
                        if st.button("마지막 항목 삭제", key="del_last_txn"):
                            txns.pop()
                            bd["transactions"] = txns
                            st.session_state.budget_data = bd
                            save_budget(bd)
                            st.rerun()
                    else:
                        st.caption("집행 내역이 없습니다.")

                    st.divider()
                    st.subheader("집행 내역 추가")
                    tf1, tf2, tf3 = st.columns(3)
                    t_date = tf1.date_input("집행일", key="t_date")
                    t_pid  = tf2.selectbox("과제", options=[p["id"] for p in projects],
                                            format_func=lambda x: f"{x} {pid_map.get(x,'')}", key="t_pid")
                    t_cat  = tf3.selectbox("구분", ["직접비", "간접비"], key="t_cat")

                    tf4, tf5, tf6, tf7 = st.columns(4)
                    # 해당 과제+구분의 비목 목록
                    avail_items = list({bp["item"] for bp in bplans
                                        if bp["project_id"] == t_pid and bp["category"] == t_cat})
                    t_item   = tf4.selectbox("비목", options=avail_items if avail_items else ["직접입력"],
                                              key="t_item")
                    t_amount = tf5.number_input("공급가액(원)", min_value=0.0, step=100000.0, format="%.0f", key="t_amt")
                    t_vat    = tf6.number_input("부가세(원)", min_value=0.0, step=10000.0, format="%.0f", key="t_vat")
                    t_vendor = tf7.text_input("거래처", placeholder="거래처명", key="t_vendor")
                    t_memo   = st.text_input("비고", placeholder="선택입력", key="t_memo")

                    if st.button("➕ 집행 내역 추가", type="primary", key="add_txn"):
                        txns.append({
                            "date": str(t_date),
                            "project_id": t_pid,
                            "category": t_cat,
                            "item": t_item,
                            "amount_excl_vat": t_amount,
                            "vat": t_vat,
                            "vendor": t_vendor,
                            "memo": t_memo,
                        })
                        bd["transactions"] = txns
                        st.session_state.budget_data = bd
                        save_budget(bd)
                        st.success("집행 내역 추가 완료")
                        st.rerun()

    st.stop()


# ════════════════════════════════════════════════════════════════════════════
#  메인 영역 — Q&A 게시판
# ════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "qna":
    posts: list = st.session_state.qna_posts

    # ── 게시글 상세 보기 ────────────────────────────────────────────────────
    if st.session_state.qna_selected_id:
        post = next((p for p in posts if p["id"] == st.session_state.qna_selected_id), None)
        if post is None:
            st.session_state.qna_selected_id = None
            st.rerun()

        if st.button("← 목록으로", key="qna_back"):
            st.session_state.qna_selected_id = None
            st.session_state.qna_editing = False
            st.session_state.qna_confirm_delete = False
            st.session_state.qna_edit_comment_idx = None
            st.session_state.qna_pw_verified = None
            st.session_state.qna_pending_action = None
            st.rerun()

        # ── 수정 모드 ──────────────────────────────────────────────────────
        if st.session_state.qna_editing:
            st.subheader("✏️ 게시글 수정")
            with st.form("qna_edit_form", clear_on_submit=False):
                e_title   = st.text_input("제목",   value=post.get("title", ""))
                we1, we2  = st.columns(2)
                e_name    = we1.text_input("이름",  value=post.get("author", ""))
                e_email   = we2.text_input("이메일", value=post.get("email", ""), placeholder="ㅇㅇㅇ@hansol.com")
                e_content = st.text_area("내용",    value=post.get("content", ""), height=200)
                ec1, ec2  = st.columns(2)
                if ec1.form_submit_button("💾 저장", type="primary", use_container_width=True):
                    if not e_title.strip() or not e_name.strip() or not e_email.strip() or not e_content.strip():
                        st.warning("모든 항목을 입력해주세요.")
                    elif not e_email.strip().endswith("@hansol.com"):
                        st.warning("한솔 이메일(@hansol.com)만 사용 가능합니다.")
                    else:
                        post["title"]   = e_title.strip()
                        post["author"]  = e_name.strip()
                        post["email"]   = e_email.strip()
                        post["content"] = e_content.strip()
                        save_qna(posts)
                        st.session_state.qna_editing = False
                        st.rerun()
                if ec2.form_submit_button("취소", use_container_width=True):
                    st.session_state.qna_editing = False
                    st.rerun()
            st.stop()

        # ── 게시글 보기 ────────────────────────────────────────────────────
        comments = post.get("comments", [])
        status_color = "#4a6fa5" if comments else "#888"
        status_label = "답변완료" if comments else "문의"

        st.markdown(
            f"<div style='display:inline-block;background:{status_color};color:white;"
            f"border-radius:4px;padding:2px 10px;font-size:0.78rem;font-weight:700;"
            f"margin-bottom:8px;'>{status_label}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"## {post.get('title', '(제목 없음)')}")
        _email_str = f" &nbsp;·&nbsp; 📧 {post['email']}" if post.get("email") else ""
        st.markdown(
            f"<div style='color:#888;font-size:0.85rem;margin-bottom:16px;'>"
            f"✍️ {post['author']}{_email_str} &nbsp;·&nbsp; 📅 {post['date']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='background:#f8f9fa;border-radius:8px;padding:20px 24px;"
            f"min-height:100px;line-height:1.8;white-space:pre-wrap;font-size:0.97rem;'>"
            f"{post['content']}</div>",
            unsafe_allow_html=True,
        )

        # ── 수정 / 삭제 (비밀번호 인증 필요) ──────────────────────────────
        st.markdown("")
        # 관리자이거나, 비밀번호 없는 구 게시글이거나, 이미 인증된 경우 바로 진행
        _pw_ok = (
            st.session_state.is_admin
            or not post.get("pw_hash")
            or st.session_state.qna_pw_verified == post["id"]
        )

        if not st.session_state.qna_pending_action and not st.session_state.qna_confirm_delete:
            b1, b2, _ = st.columns([1, 1, 6])
            if b1.button("✏️ 수정", use_container_width=True, key="qna_edit_btn"):
                if _pw_ok:
                    st.session_state.qna_editing = True
                else:
                    st.session_state.qna_pending_action = "edit"
                st.rerun()
            if b2.button("🗑️ 삭제", use_container_width=True, key="qna_del_btn"):
                if _pw_ok:
                    st.session_state.qna_confirm_delete = True
                else:
                    st.session_state.qna_pending_action = "delete"
                st.rerun()

        # 비밀번호 확인 폼
        if st.session_state.qna_pending_action:
            action_label = "수정" if st.session_state.qna_pending_action == "edit" else "삭제"
            st.info(f"🔒 {action_label}하려면 작성 시 입력한 비밀번호가 필요합니다.")
            with st.form("pw_verify_form"):
                pw_input = st.text_input("비밀번호", type="password",
                                          label_visibility="collapsed",
                                          placeholder="작성 시 입력한 비밀번호")
                pv1, pv2 = st.columns(2)
                if pv1.form_submit_button("✅ 확인", type="primary", use_container_width=True):
                    if hashlib.md5(pw_input.encode()).hexdigest() == post.get("pw_hash", ""):
                        st.session_state.qna_pw_verified = post["id"]
                        action = st.session_state.qna_pending_action
                        st.session_state.qna_pending_action = None
                        if action == "edit":
                            st.session_state.qna_editing = True
                        else:
                            st.session_state.qna_confirm_delete = True
                        st.rerun()
                    else:
                        st.error("❌ 비밀번호가 일치하지 않습니다.")
                if pv2.form_submit_button("취소", use_container_width=True):
                    st.session_state.qna_pending_action = None
                    st.rerun()

        # 삭제 확인창
        if st.session_state.qna_confirm_delete:
            st.warning("⚠️ 이 게시글을 정말 삭제하시겠습니까? 삭제 후 복구할 수 없습니다.")
            c1, c2, _ = st.columns([1, 1, 6])
            if c1.button("✅ 확인 삭제", type="primary", use_container_width=True, key="qna_del_confirm"):
                st.session_state.qna_posts = [p for p in posts if p["id"] != post["id"]]
                save_qna(st.session_state.qna_posts)
                st.session_state.qna_selected_id = None
                st.session_state.qna_confirm_delete = False
                st.session_state.qna_pw_verified = None
                st.rerun()
            if c2.button("❌ 취소", use_container_width=True, key="qna_del_cancel"):
                st.session_state.qna_confirm_delete = False
                st.rerun()

        # ── 댓글 목록 ──────────────────────────────────────────────────────
        st.divider()
        st.subheader(f"💬 답변 {len(comments)}개")
        if not comments:
            st.caption("아직 등록된 답변이 없습니다.")
        else:
            for ci, cmt in enumerate(comments):
                if st.session_state.qna_edit_comment_idx == ci:
                    # 댓글 수정 폼
                    with st.form(f"edit_cmt_form_{ci}", clear_on_submit=False):
                        edited_cmt = st.text_area("댓글 수정", value=cmt["content"], height=100,
                                                   label_visibility="collapsed")
                        fc1, fc2 = st.columns(2)
                        if fc1.form_submit_button("💾 저장", type="primary", use_container_width=True):
                            if edited_cmt.strip():
                                post["comments"][ci]["content"] = edited_cmt.strip()
                                save_qna(posts)
                                st.session_state.qna_edit_comment_idx = None
                                st.rerun()
                        if fc2.form_submit_button("취소", use_container_width=True):
                            st.session_state.qna_edit_comment_idx = None
                            st.rerun()
                else:
                    st.markdown(
                        f"<div style='background:#eef3ff;border-left:4px solid #4a6fa5;"
                        f"border-radius:0 8px 8px 0;padding:14px 18px;margin-bottom:6px;'>"
                        f"<div style='color:#4a6fa5;font-weight:700;font-size:0.85rem;margin-bottom:6px;'>"
                        f"🛡️ {cmt['author']} &nbsp;·&nbsp; {cmt['date']}</div>"
                        f"<div style='white-space:pre-wrap;line-height:1.7;'>{cmt['content']}</div></div>",
                        unsafe_allow_html=True,
                    )
                    if st.session_state.is_admin:
                        ca1, ca2, _ = st.columns([1, 1, 8])
                        if ca1.button("✏️ 수정", key=f"edit_cmt_{ci}_{post['id']}", use_container_width=True):
                            st.session_state.qna_edit_comment_idx = ci
                            st.rerun()
                        if ca2.button("🗑️ 삭제", key=f"del_cmt_{ci}_{post['id']}", use_container_width=True):
                            post["comments"].pop(ci)
                            save_qna(posts)
                            st.rerun()

        # ── 관리자 답변 작성 ───────────────────────────────────────────────
        if st.session_state.is_admin:
            st.divider()
            st.subheader("✏️ 답변 달기 (관리자)")
            with st.form("reply_form", clear_on_submit=True):
                reply_text = st.text_area("답변 내용", placeholder="답변을 입력하세요...",
                                           height=120, label_visibility="collapsed")
                if st.form_submit_button("✅ 확인 (답변 등록)", type="primary", use_container_width=True):
                    if reply_text.strip():
                        post.setdefault("comments", []).append({
                            "author": "관리자",
                            "date": datetime.date.today().strftime("%Y-%m-%d"),
                            "content": reply_text.strip(),
                        })
                        save_qna(posts)
                        st.success("답변이 등록되었습니다.")
                        st.rerun()
                    else:
                        st.warning("답변 내용을 입력해주세요.")

        st.stop()

    # ════════════════════════════
    #  게시글 목록
    # ════════════════════════════
    hdr1, hdr2 = st.columns([5, 1])
    hdr1.header("📝 Q&A 게시판")
    with hdr2:
        if st.button("✏️ 글쓰기", type="primary", use_container_width=True, key="qna_write_btn"):
            st.session_state.qna_writing = not st.session_state.qna_writing
            st.rerun()

    # ── 글쓰기 폼 ──────────────────────────────────────────────────────────
    if st.session_state.qna_writing:
        with st.form("qna_write_form", clear_on_submit=True):
            w_title   = st.text_input("제목", placeholder="제목을 입력하세요")
            wf1, wf2  = st.columns(2)
            w_name    = wf1.text_input("이름", placeholder="홍길동")
            w_email   = wf2.text_input("이메일", placeholder="ㅇㅇㅇ@hansol.com")
            w_content = st.text_area("문의 내용", placeholder="문의할 내용을 입력하세요...", height=150)
            wp1, wp2  = st.columns(2)
            w_pw      = wp1.text_input("비밀번호", type="password",
                                        placeholder="수정·삭제 시 필요한 비밀번호",
                                        help="게시글 수정·삭제 시 이 비밀번호가 필요합니다.")
            w_pw2     = wp2.text_input("비밀번호 확인", type="password",
                                        placeholder="비밀번호를 다시 입력하세요")
            wc1, wc2  = st.columns([1, 1])
            if wc1.form_submit_button("등록", type="primary", use_container_width=True):
                if not w_title.strip():
                    st.warning("제목을 입력해주세요.")
                elif not w_name.strip():
                    st.warning("이름을 입력해주세요.")
                elif not w_email.strip():
                    st.warning("이메일을 입력해주세요.")
                elif not w_email.strip().endswith("@hansol.com"):
                    st.warning("한솔 이메일(@hansol.com)만 사용 가능합니다.")
                elif not w_content.strip():
                    st.warning("문의 내용을 입력해주세요.")
                elif not w_pw.strip():
                    st.warning("비밀번호를 입력해주세요.")
                elif w_pw != w_pw2:
                    st.warning("비밀번호가 일치하지 않습니다.")
                else:
                    new_id = hashlib.md5(datetime.datetime.now().isoformat().encode()).hexdigest()[:8]
                    posts.insert(0, {
                        "id": new_id,
                        "date": datetime.date.today().strftime("%Y-%m-%d"),
                        "author": w_name.strip(),
                        "email": w_email.strip(),
                        "pw_hash": hashlib.md5(w_pw.encode()).hexdigest(),
                        "title": w_title.strip(),
                        "content": w_content.strip(),
                        "comments": [],
                    })
                    st.session_state.qna_posts = posts
                    st.session_state.qna_writing = False
                    save_qna(posts)
                    st.rerun()
            if wc2.form_submit_button("취소", use_container_width=True):
                st.session_state.qna_writing = False
                st.rerun()

    # ── 게시글 목록 테이블 ──────────────────────────────────────────────────
    st.markdown("""
<style>
.qna-th {
    background: #f0f2f6; padding: 10px 8px;
    font-weight: 700; font-size: 0.85rem; color: #444;
    border-top: 2px solid #4a6fa5; border-bottom: 1px solid #ccc;
}
</style>
""", unsafe_allow_html=True)

    h0, h1, h2, h3 = st.columns([1.2, 5.8, 1.5, 1.5])
    h0.markdown("<div class='qna-th'>상태</div>", unsafe_allow_html=True)
    h1.markdown("<div class='qna-th'>제목</div>", unsafe_allow_html=True)
    h2.markdown("<div class='qna-th' style='text-align:center'>작성자</div>", unsafe_allow_html=True)
    h3.markdown("<div class='qna-th' style='text-align:center'>작성일</div>", unsafe_allow_html=True)

    if not posts:
        st.info("등록된 게시글이 없습니다. [✏️ 글쓰기] 버튼으로 첫 문의를 남겨보세요.")
    else:
        for post in posts:
            comment_cnt = len(post.get("comments", []))
            badge_bg    = "#4a6fa5" if comment_cnt > 0 else "#aaa"
            badge_label = "답변완료" if comment_cnt > 0 else "문의"
            cnt_str     = f" [{comment_cnt}]" if comment_cnt > 0 else ""

            r0, r1, r2, r3 = st.columns([1.2, 5.8, 1.5, 1.5])
            r0.markdown(
                f"<div style='padding:8px 4px;'>"
                f"<span style='background:{badge_bg};color:white;border-radius:4px;"
                f"padding:2px 8px;font-size:0.75rem;font-weight:700;'>{badge_label}</span></div>",
                unsafe_allow_html=True,
            )
            if r1.button(
                f"{post.get('title', '(제목 없음)')}{cnt_str}",
                key=f"qna_row_{post['id']}",
                use_container_width=True,
            ):
                st.session_state.qna_selected_id = post["id"]
                st.session_state.qna_editing = False
                st.session_state.qna_confirm_delete = False
                st.session_state.qna_edit_comment_idx = None
                st.session_state.qna_pw_verified = None
                st.session_state.qna_pending_action = None
                st.rerun()
            r2.markdown(
                f"<div style='text-align:center;padding:8px 4px;color:#555;font-size:0.9rem;'>"
                f"{post['author']}</div>",
                unsafe_allow_html=True,
            )
            r3.markdown(
                f"<div style='text-align:center;padding:8px 4px;color:#888;font-size:0.9rem;'>"
                f"{post['date']}</div>",
                unsafe_allow_html=True,
            )

    st.stop()


# ════════════════════════════════════════════════════════════════════════════
#  메인 영역 — 편집 게시판 (관리자 전용)
# ════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "board" and st.session_state.is_admin:
    st.header("📋 문서 편집 게시판")
    st.caption("업로드된 문서의 청크 내용을 수정하고 저장하면 챗봇 학습 데이터에 즉시 반영됩니다.")

    if not st.session_state.api_key_valid:
        st.warning("API 키가 설정되지 않았습니다. .env 파일에 OPENAI_API_KEY를 입력한 후 앱을 재시작하세요.")
        st.stop()

    docs = list_documents()
    if not docs:
        st.info("등록된 문서가 없습니다. 관리자 사이드바에서 문서를 업로드해주세요.")
        st.stop()

    # 문서 선택
    doc_names = [d["filename"] for d in docs]
    selected_doc = st.selectbox(
        "편집할 문서 선택",
        options=doc_names,
        index=doc_names.index(st.session_state.board_selected_doc)
              if st.session_state.board_selected_doc in doc_names else 0,
    )

    if selected_doc != st.session_state.board_selected_doc:
        st.session_state.board_selected_doc = selected_doc
        st.session_state.board_edits = {}
        st.rerun()

    # 청크 목록 표시
    chunks = get_document_chunks(selected_doc)
    if not chunks:
        st.info("이 문서에 저장된 청크가 없습니다.")
        st.stop()

    st.markdown(f"**총 {len(chunks)}개 청크** — 내용을 수정 후 [저장] 버튼을 누르세요.")
    st.divider()

    changed_chunks = {}

    for idx, chunk in enumerate(chunks):
        cid = chunk["id"]
        meta = chunk["meta"]
        page_str = f" · p.{meta['page']}" if meta.get("page") else ""
        tag_str = f" [{meta['tag']}]" if meta.get("tag") else ""

        with st.expander(f"청크 {idx + 1}{page_str}{tag_str}", expanded=False):
            edited = st.text_area(
                label=f"chunk_{cid}",
                value=st.session_state.board_edits.get(cid, chunk["text"]),
                height=200,
                label_visibility="collapsed",
                key=f"ta_{cid}",
            )
            if edited != chunk["text"]:
                st.session_state.board_edits[cid] = edited
                changed_chunks[cid] = edited

    # 저장 버튼
    edits = st.session_state.board_edits
    has_changes = any(
        edits.get(c["id"], c["text"]) != c["text"] for c in chunks
    )

    col_save, col_reset = st.columns([2, 1])
    with col_save:
        save_btn = st.button(
            f"💾 변경사항 저장 ({sum(1 for c in chunks if edits.get(c['id'], c['text']) != c['text'])}건)",
            use_container_width=True,
            disabled=not has_changes,
            type="primary",
        )
    with col_reset:
        if st.button("↩️ 초기화", use_container_width=True):
            st.session_state.board_edits = {}
            st.rerun()

    if save_btn:
        progress = st.progress(0)
        to_save = [c for c in chunks if edits.get(c["id"], c["text"]) != c["text"]]
        for i, chunk in enumerate(to_save):
            new_text = edits[chunk["id"]]
            with st.spinner(f"청크 {i + 1}/{len(to_save)} 재임베딩 중..."):
                new_emb = get_embedding(new_text)
                update_chunk(chunk["id"], new_text, new_emb)
            progress.progress((i + 1) / len(to_save))
        st.session_state.board_edits = {}
        st.success(f"✅ {len(to_save)}개 청크가 업데이트되었습니다.")
        st.rerun()

    st.stop()


# ════════════════════════════════════════════════════════════════════════════
#  메인 영역 — 채팅
# ════════════════════════════════════════════════════════════════════════════
st.header("예산 지침 AI 챗봇")

# 대화 히스토리 — API 키 유무와 무관하게 항상 표시
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📎 참조 문서 ({len(msg['sources'])}건)", expanded=False):
                for src in msg["sources"]:
                    page_str = f" · p.{src['page']}" if src.get("page") else ""
                    score_str = f"<span class='score-badge'>유사도 {src['score']:.0%}</span>"
                    st.markdown(
                        f"<div class='source-card'>📄 <b>{src['source']}</b>{page_str} {score_str}</div>",
                        unsafe_allow_html=True,
                    )

        if msg["role"] == "assistant":
            fb_key = f"fb_{i}"
            current_fb = st.session_state.feedback.get(fb_key)
            c1, c2, _ = st.columns([1, 1, 10])
            with c1:
                if st.button("👍", key=f"up_{i}", disabled=current_fb is not None):
                    st.session_state.feedback[fb_key] = "up"
                    st.rerun()
            with c2:
                if st.button("👎", key=f"dn_{i}", disabled=current_fb is not None):
                    st.session_state.feedback[fb_key] = "down"
                    st.rerun()
            if current_fb == "up":
                st.caption("✅ 피드백 감사합니다!")
            elif current_fb == "down":
                st.caption("📝 피드백이 기록되었습니다.")

# API 키 없으면 안내만 표시하고 입력 차단 (대화 기록은 위에서 이미 표시됨)
if not st.session_state.api_key_valid:
    if not st.session_state.messages:
        with st.chat_message("assistant"):
            st.markdown(
                "안녕하세요! **예산 지침 AI 챗봇**입니다. 😊\n\n"
                "예산 관련 문서를 기반으로 질문에 답변해 드립니다.\n\n"
                "**예시 질문:**\n"
                "- 2024년 예산 지침에서 출장비 한도는 얼마인가요?\n"
                "- 301-01 항목의 집행 기준을 알려주세요.\n"
                "- 예산 전용 절차는 어떻게 되나요?"
            )
    st.info("⚙️ API 키가 설정되지 않았습니다. .env 파일에 OPENAI_API_KEY를 입력한 후 앱을 재시작하세요.")
    st.stop()

# 대화 없을 때 환영 메시지
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "안녕하세요! **예산 지침 AI 챗봇**입니다. 😊\n\n"
            "예산 관련 문서를 기반으로 질문에 답변해 드립니다.\n\n"
            "**예시 질문:**\n"
            "- 2024년 예산 지침에서 출장비 한도는 얼마인가요?\n"
            "- 301-01 항목의 집행 기준을 알려주세요.\n"
            "- 예산 전용 절차는 어떻게 되나요?"
        )

# 질문 입력
if prompt := st.chat_input("예산 관련 질문을 입력하세요..."):
    if not list_documents():
        st.warning("⚠️ 아직 학습된 문서가 없습니다. 관리자에게 문의해주세요.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        source_placeholder = st.empty()
        filter_srcs = st.session_state.selected_docs if st.session_state.selected_docs else None

        try:
            response, sources = answer_question(
                question=prompt,
                history=st.session_state.messages,
                filter_sources=filter_srcs,
                top_k=5,
            )

            if response is None:
                answer_text = (
                    "학습된 문서에서 해당 질문과 관련된 내용을 찾을 수 없습니다.\n\n"
                    "다른 키워드로 질문하거나, 관리자에게 관련 문서 추가를 요청해주세요."
                )
                placeholder.markdown(answer_text)
            else:
                full_answer = ""
                for chunk in response:
                    delta = chunk.choices[0].delta.content or ""
                    full_answer += delta
                    placeholder.markdown(full_answer + "▌")
                placeholder.markdown(full_answer)
                answer_text = full_answer

                if sources:
                    with source_placeholder.expander(f"📎 참조 문서 ({len(sources)}건)", expanded=False):
                        for src in sources:
                            page_str = f" · p.{src['page']}" if src.get("page") else ""
                            score_str = f"<span class='score-badge'>유사도 {src['score']:.0%}</span>"
                            st.markdown(
                                f"<div class='source-card'>📄 <b>{src['source']}</b>{page_str} {score_str}</div>",
                                unsafe_allow_html=True,
                            )

        except RuntimeError as e:
            answer_text = f"❌ 오류: {e}"
            placeholder.error(answer_text)
            sources = []
        except Exception as e:
            answer_text = f"❌ 예상치 못한 오류: {e}"
            placeholder.error(answer_text)
            sources = []

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": sources if "sources" in locals() else [],
    })
    save_current_session()
    st.rerun()
