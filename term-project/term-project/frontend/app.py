"""Streamlit 프론트엔드: 모든 기능은 FastAPI REST API 를 requests 로 호출한다.
실행: streamlit run frontend/app.py   (API 주소: 환경변수 API_URL, 기본 http://localhost:8000)"""
import base64
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="AI·데이터 분석 통합 서비스", page_icon="🤖", layout="wide")


def _api_url() -> str:
    if os.getenv("API_URL"):
        return os.environ["API_URL"].rstrip("/")
    try:
        return st.secrets["API_URL"].rstrip("/")   # Streamlit Community Cloud secrets
    except Exception:  # noqa: BLE001
        return "http://localhost:8000"


API = _api_url()
STATUS_ICON = {"pending": "🟡 대기", "processing": "🔵 처리 중", "completed": "🟢 완료", "failed": "🔴 실패"}


def _normalize_payload(payload):
    """응답이 bytes 또는 JSON 문자열로 넘어와도 dict/list로 안전하게 변환."""
    if isinstance(payload, (bytes, bytearray)):
        text = payload.decode("utf-8", errors="replace").strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return payload


def call(method: str, path: str, timeout: int = 60, **kw):
    """(성공여부, 응답/오류메시지). 서버 미실행·타임아웃도 사용자가 이해할 수 있는 문장으로 반환."""
    try:
        r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
    except requests.ConnectionError:
        return False, f"백엔드({API})에 연결할 수 없습니다. FastAPI 서버가 실행 중인지 확인하세요."
    except requests.Timeout:
        return False, "요청 시간이 초과되었습니다. 잠시 후 다시 시도하세요. (첫 호출은 모델 다운로드로 오래 걸릴 수 있습니다)"
    except requests.RequestException as e:
        return False, f"요청 오류: {e}"
    if r.status_code >= 400:
        try:
            d = r.json().get("detail", r.text)
        except ValueError:
            d = r.text
        if isinstance(d, list):  # pydantic 검증 오류
            d = "; ".join(f"{'.'.join(map(str, x.get('loc', [])[1:]))}: {x.get('msg')}" for x in d)
        return False, f"[HTTP {r.status_code}] {d}"
    if r.headers.get("content-type", "").startswith("application/json"):
        return True, _normalize_payload(r.content)
    return True, r.content


# ------------------------------------------------------------------ 사이드바
with st.sidebar:
    st.subheader("⚙️ 시스템 상태")
    ok, health = call("GET", "/health", timeout=5)
    if ok:
        health = _normalize_payload(health)
        st.success("🟢 FastAPI 백엔드 연결됨")
        if isinstance(health, dict):
            gemini_set = bool(health.get("gemini_key_set", False))
            st.info("🔑 GEMINI_API_KEY 설정 완료") if gemini_set else st.warning("🔑 GEMINI_API_KEY 미설정 (댓글 답변/RAG 불가)")
            m = health.get("ml_models") or {}
            if isinstance(m, dict) and m:
                st.success("🤖 ML 모델 로드 가능") if all(m.values()) else st.warning("ML 모델 파일 없음 → `python -m backend.ml_train`")
        else:
            st.warning(f"⚠️ /health 응답 형식 확인 필요: {health}")
    else:
        st.error(health)
    st.caption(f"API: {API}")

st.title("🤖 AI · 데이터 분석 통합 서비스")
tabs = st.tabs([
    "💬 댓글 대시보드",
    "🤖 AI 자동답변",
    "🛠️ 시스템 설정",
    "📊 데이터 분석·ML",
    "🐶 CNN 분류",
    "🎯 YOLO 탐지",
    "📚 RAG 문서 Q&A",
])


# ------------------------------------------------------------------ 1. 댓글 대시보드
def render_dashboard():
    ok, stats = call("GET", "/api/comments/stats")
    ok2, rows = call("GET", "/api/comments?limit=200")
    if not (ok and ok2):
        st.error(stats if not ok else rows)
        return
    stats = _normalize_payload(stats)
    rows = _normalize_payload(rows)
    if not isinstance(stats, dict) or not isinstance(rows, list):
        st.error("댓글 데이터 형식이 올바르지 않습니다.")
        return
    c = st.columns(5)
    for col, (label, key) in zip(
        c,
        [("전체", "total"), ("대기", "pending"), ("처리 중", "processing"), ("완료", "completed"), ("실패", "failed")],
    ):
        col.metric(label, f"{stats.get(key, 0)}건")
    if not rows:
        st.info("아직 수신된 댓글이 없습니다. '🤖 AI 자동답변' 탭에서 테스트 댓글을 전송해 보세요.")
        return
    df = pd.DataFrame(rows)
    df["상태"] = df["status"].map(STATUS_ICON)
    df["AI 답장"] = [
        r["ai_reply"]
        if r.get("ai_reply")
        else (
            "답변 생성 중..."
            if r.get("status") == "processing"
            else ("답변 대기 중" if r.get("status") == "pending" else "생성 실패 - 상세 확인")
        )
        for r in rows
    ]
    st.dataframe(df[["comment_id", "author", "content", "상태", "AI 답장", "received_at"]], width="stretch", hide_index=True)

    st.subheader("🔍 댓글 상세 / 오류 확인")
    sel = st.selectbox("Comment ID", [r["comment_id"] for r in rows], key="sel_comment")
    r = next(x for x in rows if x["comment_id"] == sel)
    a, b = st.columns(2)
    a.markdown(
        f"**작성자** {r['author']}  \n"
        f"**게시글** {r['post_id']}  \n"
        f"**플랫폼** {r['platform']}  \n"
        f"**수신** {r['received_at']}  \n"
        f"**상태** {STATUS_ICON.get(r['status'], r['status'])} (시도 {r.get('attempts', 0)}회)"
    )
    b.markdown(f"**댓글 내용**  \n> {r['content']}")
    if r.get("tools_used"):
        st.caption("🧰 에이전트가 호출한 툴: " + ", ".join(r["tools_used"]))
    if r.get("ai_reply"):
        st.success(r["ai_reply"])
    if r.get("note"):
        st.info(r["note"])
    if r.get("status") == "failed":
        st.error(f"실패 유형: {r.get('error_type')}\n\n{r.get('error_message')}")
    if r.get("status") in ("failed", "pending"):
        if st.button("🔁 재처리(답변 생성)", key=f"retry_{sel}"):
            ok, res = call("POST", f"/api/comments/{sel}/retry")
            st.success("재처리가 접수되었습니다. 잠시 후 새로고침하세요.") if ok else st.error(res)
    st.caption("⚠️ 생성된 답장은 '초안'입니다. 실제 게시 전 사람의 검토가 필요합니다.")


with tabs[0]:
    h1, h2 = st.columns([1, 3])
    h1.button("🔄 새로고침")
    auto = h2.checkbox("⏱️ 5초 자동 새로고침")
    st.fragment(run_every=5 if auto else None)(render_dashboard)()


# ------------------------------------------------------------------ 2. AI 자동답변
with tabs[1]:
    st.subheader("🤖 AI 자동답변 생성기")
    st.caption("댓글을 입력하면 백엔드에서 AI 초안 답변을 생성합니다. 중복 방지를 위해 매번 고유한 Comment ID를 사용해 주세요.")

    with st.form("ai_auto_reply"):
        c1, c2 = st.columns(2)
        cid = c1.text_input("Comment ID *", f"cmt-{int(time.time()) % 100000}")
        post = c1.text_input("Post ID *", "post-213")
        author = c1.text_input("Author *", "user_01")
        platform = c2.text_input("Platform", "web")
        content = c2.text_area("댓글 내용 *", "좀 더 밝은 색상으로 되나요?", height=130)
        token = st.text_input("X-Webhook-Token (서버에 WEBHOOK_SECRET 설정 시)", type="password")
        go = st.form_submit_button("✨ AI 자동답변 생성")

    if go:
        if not content.strip():
            st.warning("댓글 내용을 입력해 주세요.")
        else:
            payload = {
                "comment_id": cid,
                "post_id": post,
                "author": author,
                "content": content,
                "platform": platform,
            }
            headers = {"X-Webhook-Token": token} if token else {}
            with st.spinner("AI 답변 생성 중..."):
                ok, res = call("POST", "/webhook/comment", json=payload, headers=headers)
                if ok:
                    res = _normalize_payload(res)
                    reply_text = res.get("ai_reply") if isinstance(res, dict) else None
                    if not reply_text:
                        for _ in range(10):
                            time.sleep(1)
                            ok_list, rows = call("GET", "/api/comments?limit=50")
                            if ok_list:
                                rows = _normalize_payload(rows)
                                if isinstance(rows, list):
                                    matched = next((x for x in rows if isinstance(x, dict) and x.get("comment_id") == cid), None)
                                    if matched and matched.get("status") in ("completed", "failed"):
                                        reply_text = matched.get("ai_reply")
                                        if matched.get("status") == "failed":
                                            st.error(f"답변 생성 실패: {matched.get('error_message') or '오류 확인 필요'}")
                                        break

                    st.success("댓글 접수 및 처리 완료")
                    if reply_text:
                        st.markdown("### 💡 생성된 AI 답변(초안)")
                        st.info(reply_text)
                    else:
                        st.warning("답변이 아직 생성되지 않았습니다. '💬 댓글 대시보드' 탭에서 상태를 확인하거나 재처리해 주세요.")

                    with st.expander("상세 응답 데이터 보기"):
                        st.json(res)
                else:
                    st.error(res)


# ------------------------------------------------------------------ 3. 설정
with tabs[2]:
    st.subheader("🛠️ 자동 답장 설정")
    ok, s = call("GET", "/api/settings")
    if not ok:
        st.error(s)
    else:
        s = _normalize_payload(s)
        with st.form("settings"):
            en = st.toggle(
                "자동 답장 활성화",
                value=bool(s.get("auto_reply_enabled", False)),
                help="OFF: 댓글은 저장하지만 답변은 생성하지 않고 '대기'로 둡니다. 대시보드의 재처리 버튼으로 수동 생성 가능.",
            )
            tone = st.text_input("기본 답변 어조", s.get("tone", ""))
            ml = st.slider("답변 최대 길이(자)", 50, 1000, int(s.get("max_length", 300)), 10)
            extra = st.text_area("추가 지침", s.get("extra_instructions") or "", placeholder="예: 답변 마지막에 '좋은 하루 되세요'를 붙여 주세요.")
            if st.form_submit_button("💾 저장 (PATCH /api/settings)"):
                ok, res = call(
                    "PATCH",
                    "/api/settings",
                    json={"auto_reply_enabled": en, "tone": tone, "max_length": ml, "extra_instructions": extra},
                )
                st.success("설정이 저장되었습니다. 다음 댓글부터 적용됩니다.") if ok else st.error(res)
        st.caption("정책: 모든 답장은 '초안 생성'까지만 수행하며 외부 플랫폼에 자동 게시하지 않습니다.")


# ------------------------------------------------------------------ 4. ML
def show_report(name: str, title: str):
    ok, rep = call("GET", f"/api/ml/report/{name}")
    if not ok:
        st.error(rep)
        return
    rep = _normalize_payload(rep)
    img_ok, img = call("GET", f"/api/ml/figure/{name}")
    if img_ok:
        st.image(img, caption=f"{title} EDA", width="stretch")
    if isinstance(rep, dict) and "eda" in rep:
        with st.expander("EDA 요약 통계"):
            st.json(rep["eda"])
    st.markdown("**후보 모델 교차검증 비교** (Recall · F1 · AUROC · PR-AUC, 평균 순위가 낮을수록 우수)")
    if isinstance(rep, dict) and rep.get("cv_comparison"):
        cv = pd.DataFrame(rep["cv_comparison"])
        st.dataframe(cv.style.highlight_min(subset=["Avg_Rank"], color="#c6f6d5"), width="stretch", hide_index=True)
    tm = rep.get("test_metrics") if isinstance(rep, dict) else None
    if tm:
        st.markdown(f"**최종 선정 모델: {tm['selected_model']}** (튜닝 후)")
        cols = st.columns(5)
        for col, k in zip(cols, ["recall", "f1", "auroc", "pr_auc", "accuracy"]):
            col.metric(k.upper(), f"{tm[k]:.4f}")
        if tm.get("note"):
            st.caption("※ " + tm["note"])
        if tm.get("task"):
            st.caption(tm["task"])


with tabs[3]:
    t1, t2 = st.tabs(["🚢 Titanic 생존 예측", "🎬 MovieLens 평점 예측"])
    with t1:
        show_report("titanic", "Titanic")
        st.subheader("생존 예측기")
        with st.form("titanic"):
            a, b = st.columns(2)
            pclass = a.selectbox("티켓 등급 (Pclass)", [1, 2, 3], index=2)
            sex = a.radio("성별", ["male", "female"], horizontal=True)
            age = a.slider("나이", 0, 80, 29)
            sibsp = a.slider("형제자매/배우자 수", 0, 8, 0)
            parch = b.slider("부모/자녀 수", 0, 6, 0)
            fare = b.number_input("요금", 0.0, 600.0, 15.0, 1.0)
            emb = b.radio("탑승 항구", ["S", "C", "Q"], horizontal=True)
            title = b.selectbox("호칭", ["Mr", "Mrs", "Miss", "Master", "Rare"])
            go = st.form_submit_button("🔮 생존 여부 예측")
        if go:
            ok, r = call(
                "POST",
                "/api/ml/titanic/predict",
                json=dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch, fare=fare, embarked=emb, title=title),
            )
            if ok:
                r = _normalize_payload(r)
                (st.success if r["survived"] else st.error)(f"예측: {'생존' if r['survived'] else '사망'}  |  생존 확률 {r['probability']*100:.2f}%")
            else:
                st.error(r)
    with t2:
        show_report("movielens", "MovieLens 1M")
        st.subheader("평점 4점 이상 예측기")
        ok, opt = call("GET", "/api/ml/options")
        if ok:
            opt = _normalize_payload(opt)
            with st.form("movie"):
                a, b = st.columns(2)
                g = a.radio("성별", ["M", "F"], horizontal=True)
                ag = a.selectbox("연령대", list(opt["age_groups"].keys()), format_func=lambda k: opt["age_groups"][k], index=2)
                occ = a.selectbox("직업", list(opt["occupations"].keys()), format_func=lambda k: opt["occupations"][k])
                yr = b.slider("영화 개봉연도", 1919, 2000, 1995)
                gen = b.multiselect("장르", opt["genres"], default=["Drama"])
                go = st.form_submit_button("🔮 예측")
            if go:
                ok, r = call(
                    "POST",
                    "/api/ml/movielens/predict",
                    json=dict(gender=g, age=int(ag), occupation=int(occ), year=yr, genres=gen),
                )
                if ok:
                    r = _normalize_payload(r)
                    st.info(f"예측: {'높은 평점(4점 이상) 가능성 높음' if r['liked'] else '4점 미만 가능성 높음'}  |  확률 {r['probability']*100:.1f}%")
                else:
                    st.error(r)


# ------------------------------------------------------------------ 5, 6. 비전
def image_input(key: str):
    up = st.file_uploader("이미지 업로드", type=["jpg", "jpeg", "png", "webp"], key=f"up_{key}")
    url = st.text_input("또는 이미지 URL", key=f"url_{key}", placeholder="https://...")
    files, data = None, {}
    if up is not None:
        files = {"file": (up.name, up.getvalue(), up.type)}
    elif url.strip():
        data["url"] = url.strip()
    return files, data, up, url


with tabs[4]:
    st.subheader("🐶🐱 사전학습 ResNet-18 개·고양이 분류 (학습 없이 추론만)")
    files, data, up, url = image_input("cnn")
    if st.button("분류하기", key="btn_cnn"):
        if not files and not data:
            st.warning("이미지를 업로드하거나 URL을 입력하세요.")
        else:
            with st.spinner("추론 중... (첫 호출은 모델 다운로드로 느릴 수 있음)"):
                ok, r = call("POST", "/api/vision/classify", files=files, data=data, timeout=180)
            if ok:
                r = _normalize_payload(r)
                if up is not None:
                    st.image(up, width=360)
                elif url:
                    st.image(url, width=360)
                msg = {"dog": "🐶 개(DOG)로 보입니다", "cat": "🐱 고양이(CAT)로 보입니다", "other": "개/고양이가 아닌 다른 클래스로 분류되었습니다"}[r["verdict"]]
                st.success(f"{msg}  (개 {r['p_dog']*100:.1f}% / 고양이 {r['p_cat']*100:.1f}%)")
                top = pd.DataFrame(r["top5"]).set_index("label")
                st.bar_chart(top["probability"])
                st.caption("Top-5 ImageNet 예측: " + ", ".join(f"{t['label']} {t['probability']*100:.1f}%" for t in r["top5"]))
            else:
                st.error(r)

with tabs[5]:
    st.subheader("🎯 YOLOv8n 객체 탐지 (COCO 80 클래스)")
    files, data, up, url = image_input("yolo")
    conf = st.slider("최소 신뢰도", 0.05, 0.95, 0.25, 0.05)
    if st.button("탐지하기", key="btn_yolo"):
        if not files and not data:
            st.warning("이미지를 업로드하거나 URL을 입력하세요.")
        else:
            with st.spinner("탐지 중... (첫 호출은 모델 다운로드로 느릴 수 있음)"):
                ok, r = call("POST", "/api/vision/detect", files=files, data={**data, "conf": conf}, timeout=180)
            if ok:
                r = _normalize_payload(r)
                st.image(base64.b64decode(r["image_base64"]), caption=f"탐지된 객체 {r['count']}개", width="stretch")
                if r["detections"]:
                    st.dataframe(pd.DataFrame(r["detections"]).assign(confidence=lambda d: (d.confidence * 100).round(1).astype(str) + "%"), hide_index=True, width="stretch")
                else:
                    st.info("탐지된 객체가 없습니다. 신뢰도를 낮춰 보세요.")
            else:
                st.error(r)

# ------------------------------------------------------------------ 7. RAG
with tabs[6]:
    st.subheader("📚 문서 업로드 → 벡터 검색 → Gemini 답변")
    st.caption("파이프라인: 문서 로드 → 청크 분할(800자/겹침 120) → Gemini 임베딩 → FAISS 벡터DB → 유사 청크 검색 → Gemini 답변(출처 표기)")
    up = st.file_uploader("문서 (PDF / TXT / MD)", type=["pdf", "txt", "md"], key="rag_up")
    c1, c2, c3 = st.columns(3)
    if c1.button("📥 업로드 & 인덱싱") and up:
        with st.spinner("임베딩 생성 중..."):
            ok, r = call("POST", "/api/rag/upload", files={"file": (up.name, up.getvalue(), up.type)}, timeout=180)
        if ok:
            r = _normalize_payload(r)
            st.success(f"{r['filename']} → {r['chunks']}개 청크 저장 (총 {r['total_chunks']}개)")
        else:
            st.error(r)
    sample = Path(__file__).resolve().parent.parent / "data" / "sample_docs" / "moody_store_guide.md"
    if sample.exists() and c2.button("📄 샘플 문서 불러오기"):
        with st.spinner("임베딩 생성 중..."):
            ok, r = call("POST", "/api/rag/upload", files={"file": (sample.name, sample.read_bytes(), "text/markdown")}, timeout=180)
        if ok:
            r = _normalize_payload(r)
            st.success(f"샘플 문서 {r['chunks']}개 청크 저장")
        else:
            st.error(r)
    if c3.button("🗑️ 문서 전체 삭제"):
        call("DELETE", "/api/rag/documents")
    ok, docs = call("GET", "/api/rag/documents")
    if ok:
        docs = _normalize_payload(docs)
        if isinstance(docs, dict):
            st.write("**인덱싱된 문서:** " + (", ".join(f"{d['filename']}({d['chunks']}청크)" for d in docs.get("documents", [])) or "없음"))
    q = st.text_input("질문", placeholder="예: 충전 중 표시등 색은 어떻게 바뀌나요?")
    k = st.slider("검색할 청크 수(top-k)", 1, 8, 4)
    if st.button("💬 질문하기") and q.strip():
        with st.spinner("답변 생성 중..."):
            ok, r = call("POST", "/api/rag/ask", json={"question": q, "top_k": k}, timeout=120)
        if ok:
            r = _normalize_payload(r)
            st.markdown("### 답변")
            st.write(r["answer"])
            with st.expander("🔎 검색된 근거 청크"):
                for s_ in r.get("sources", []):
                    st.markdown(f"**{s_['source']} p.{s_['page']}** (거리 {s_['distance']:.3f})")
                    st.caption(s_["text"])
        else:
            st.error(r)