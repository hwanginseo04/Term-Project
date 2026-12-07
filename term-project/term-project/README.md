---
title: AI Data Analysis Service
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---
<!-- 위 YAML 은 Hugging Face Spaces(Docker) 배포용 메타데이터입니다. -->

# 🤖 웹 서비스 기반 AI · 데이터 분석 통합 애플리케이션

FastAPI(백엔드) + Streamlit(프론트엔드) 로 5개 AI 모듈을 하나의 웹 서비스로 통합했습니다.

| # | 모듈 | 핵심 구현 | 위치 |
|---|---|---|---|
| 2.1 | Gemini 자동 댓글 답장 | 웹훅 → 검증/중복방지 → BackgroundTasks → LangChain Tool-calling Agent(Gemini) → SQLite | `backend/routers/comments.py`, `agent.py`, `tools.py`, `processor.py` |
| 2.2 | 데이터 분석·ML | Titanic + MovieLens 1M, EDA, 6개 모델 4지표 비교, 튜닝, 예측 API | `backend/ml_train.py`, `ml_service.py` |
| 2.3 | CNN 이미지 분류 | 사전학습 ResNet-18 (학습 없이 추론) 개·고양이 판별 | `backend/vision_service.py` |
| 2.4 | YOLO 객체 탐지 | 사전학습 YOLOv8n, 박스 시각화 | `backend/vision_service.py` |
| 2.5 | RAG 문서 Q&A | 문서 → 분할 → Gemini 임베딩 → FAISS → Gemini 답변(출처 표기) | `backend/rag_service.py` |

## 1. 구조

```
Streamlit (frontend/app.py) ──requests──▶ FastAPI (backend/main.py)
                                            ├─ routers/comments  ─▶ storage(SQLite) ─▶ processor ─▶ agent(Gemini+tools)
                                            ├─ routers/ml        ─▶ ml_service ─▶ models/*.joblib
                                            ├─ routers/vision    ─▶ vision_service (ResNet-18, YOLOv8n)
                                            └─ routers/rag       ─▶ rag_service (FAISS + Gemini)
```

```
term-project/
├── backend/
│   ├── main.py            # FastAPI 앱, 라우터 등록, /health
│   ├── schemas.py         # Pydantic 모델 (입력 검증)
│   ├── storage.py         # SQLite 저장소 (댓글·설정, 원자적 상태 전환)
│   ├── processor.py       # 백그라운드 작업 (pending→processing→completed/failed)
│   ├── agent.py           # LangChain 에이전트 + 시스템 프롬프트
│   ├── tools.py           # 커스텀 툴 3종
│   ├── llm.py             # Gemini 클라이언트, 오류 분류, 키 마스킹
│   ├── ml_train.py        # 학습/평가 스크립트 (재현용)
│   ├── ml_service.py      # 모델 로드·추론
│   ├── vision_service.py  # ResNet-18 / YOLOv8n
│   ├── rag_service.py     # RAG
│   └── routers/           # comments.py, ml.py, vision.py, rag.py
├── frontend/
│   ├── app.py             # Streamlit 7개 탭
│   └── requirements.txt   # (Streamlit Cloud 단독 배포용 경량 의존성)
├── data/                  # knowledge.json(FAQ·제품), titanic/, sample_docs/
├── models/                # titanic_model.joblib, movielens_model.joblib
├── reports/               # EDA 이미지, CV 비교표, 테스트 성능 (JSON/CSV/PNG)
├── tests/                 # test_webhook.py (21개), fake_llm.py
├── Dockerfile, start.sh, requirements.txt, .env.example, .gitignore
└── .github/workflows/ci.yml
```

## 2. 실행 방법

### 2-1. 로컬 실행
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # GOOGLE_API_KEY 입력 (https://aistudio.google.com/apikey)

uvicorn backend.main:app --reload --port 8000            # 터미널 1: 백엔드
streamlit run frontend/app.py                            # 터미널 2: 프론트 → http://localhost:8501
```
`models/` 에 학습된 모델이 포함되어 있습니다. 다시 학습하려면 `python -m backend.ml_train` (약 1~2분, 데이터는 자동 다운로드).

### 2-2. Docker (한 컨테이너에서 FastAPI+Streamlit)
```bash
docker build -t ai-service .
docker run -p 7860:7860 -e GOOGLE_API_KEY=xxxx ai-service      # → http://localhost:7860
docker save ai-service | gzip > ai-service.tar.gz               # 이미지 파일 제출용
```

### 2-3. 테스트 댓글 전송 (외부 플랫폼 없이)
```bash
curl -X POST http://localhost:8000/webhook/comment -H "Content-Type: application/json" \
  -d '{"comment_id":"cmt-1001","post_id":"post-213","author":"user_01","content":"좀 더 어두운 색상으로 되나요?","platform":"test"}'
# → 202 {"accepted":true,"comment_id":"cmt-1001","status":"pending","duplicate":false,...}
curl http://localhost:8000/api/comments/cmt-1001
```

## 3. 배포 (외부 접속 URL)

LLM 모델(torch, ultralytics)이 메모리를 많이 쓰므로 **Hugging Face Spaces(Docker, 무료 CPU 16GB)** 에 컨테이너 한 개로 올리는 방식을 권장합니다.

1. GitHub 저장소에 코드 push (`.env` 는 제외됨)
2. https://huggingface.co/new-space → SDK **Docker** 선택 → 저장소 연결(또는 `git push` 로 Space 저장소에 업로드)
3. Space → Settings → **Secrets** 에 `GOOGLE_API_KEY` 추가 (선택: `WEBHOOK_SECRET`)
4. 빌드가 끝나면 `https://<user>-<space>.hf.space` 접속 → 이 URL 을 구글시트에 입력

대안: ① FastAPI 를 Render(Docker)에 배포하고(메모리 512MB 이상 플랜 필요), ② Streamlit 은 https://share.streamlit.io 에서 `frontend/app.py` 를 지정하고 Secrets 에 `API_URL="https://<render-url>"` 를 넣습니다. (경량 `frontend/requirements.txt` 가 사용됩니다.)

> 무료 Space 는 재시작 시 파일시스템이 초기화됩니다 → SQLite 댓글 이력과 RAG 인덱스는 영속적이지 않습니다. (모델·리포트는 저장소에 포함되어 유지)

## 4. API

| 메서드·경로 | 설명 |
|---|---|
| `POST /webhook/comment` | 댓글 수신 → **202** `{accepted, comment_id, status:"pending", duplicate}`. 필수값 누락/공백/타입 오류 → **422**, `WEBHOOK_SECRET` 설정 시 토큰 불일치 → **401** |
| `GET /api/comments` · `/api/comments/{id}` · `/api/comments/stats` | 목록·상세(없으면 404)·건수 |
| `POST /api/comments/{id}/retry` | 실패/대기 건 재처리 (처리 중·완료는 409) |
| `GET/PATCH /api/settings` | 자동답장 on/off, 어조, 최대 길이, 추가 지침 |
| `GET /api/ml/report/{titanic\|movielens}` · `/api/ml/figure/{..}` | 평가표·EDA 이미지 |
| `POST /api/ml/titanic/predict` · `/api/ml/movielens/predict` | 예측 |
| `POST /api/vision/classify` · `/api/vision/detect` | multipart `file` 또는 `url` |
| `POST /api/rag/upload` · `GET /api/rag/documents` · `POST /api/rag/ask` · `DELETE /api/rag/documents` | RAG |
| `GET /health` | 상태 (키 설정 여부, 모델 파일 여부) |

Swagger 문서: `http://localhost:8000/docs`

## 5. 모듈별 설계 설명

### 5-1. 댓글 자동 답장 (2.1)
- **상태**: `pending → processing → completed | failed`. 전환은 `UPDATE ... WHERE status IN ('pending','failed')` 로 원자적으로 수행해 동시 요청에도 답장이 중복 생성되지 않습니다.
- **빠른 응답**: 웹훅은 저장 후 즉시 202 를 반환하고 `BackgroundTasks` 가 LLM 호출을 수행합니다.
- **중복 이벤트**: 동일 `comment_id` 재전송 시 `INSERT OR IGNORE` 로 무시하고 `duplicate:true` 와 현재 상태를 반환합니다.
- **오류 분류**: `config_error`(키 없음) / `timeout` / `llm_error` / `empty_response` / `storage_error` 를 구분해 DB 에 저장합니다. API 키 문자열은 오류 메시지에서 `***` 로 마스킹됩니다.
- **자동답장 OFF 정책**: 댓글은 저장하고 답변은 생성하지 않으며 `pending` + 안내 메모를 남깁니다. 대시보드의 재처리 버튼으로 수동 생성할 수 있습니다. 모든 답장은 **초안**이며 외부 플랫폼에 자동 게시하지 않습니다.
- **웹훅 인증**: `WEBHOOK_SECRET` 환경변수를 설정하면 `X-Webhook-Token` 헤더(공유 비밀)를 검증합니다(상수 시간 비교).

**커스텀 툴** (`backend/tools.py`, 로컬 `data/knowledge.json` 사용 → 재현 가능, 에이전트에 실제 등록)

| 툴 | 입력 | 출력 | 예외 처리 |
|---|---|---|---|
| `search_faq` | 질문/키워드 | 관련 FAQ 최대 2건(운영시간·배송·환불·A/S·결제·선물포장) 또는 "찾지 못함" | 내부 오류 시 `TOOL_ERROR:` 문자열 반환 → 에이전트는 계속 진행하고 근거 부족을 안내 |
| `lookup_product` | 제품명/코드/키워드 | 가격·색상·기능·재고 | 동일 |
| `analyze_sentiment` | 댓글 본문 | 긍정/중립/부정/스팸의심 + 근거 키워드 | 동일 |

호출된 툴 이름은 `intermediate_steps` 에서 추출해 `tools_used` 로 저장되며 대시보드에 표시됩니다.

**시스템 프롬프트**(`agent.py`): 고객지원 담당자 역할, 어조/길이는 설정값 주입, 툴 근거 없는 가격·정책·재고 창작 금지(고객센터 확인 안내), `<comment>` 태그 내부는 **신뢰할 수 없는 입력**으로 취급(프롬프트 인젝션·비밀정보 요구 거부), 개인정보 반복 금지, 스팸 의심 시 답변 보류.

### 5-2. 데이터 분석·ML (2.2)
- **데이터셋 2개**: ① Titanic ② MovieLens 1M (pydata-book 13장 사례). EDA 이미지는 `reports/*_eda.png`.
- **공통 방법**: 후보 6개(KNN, Logistic Regression, Naive Bayes, Decision Tree, Random Forest, XGBoost)를 Stratified CV 로 평가 → **Recall·F1·AUROC·PR-AUC 4지표의 순위 평균**이 가장 좋은 모델 선정 → RandomizedSearchCV 로 튜닝 → 최종 평가.
- **데이터 누수 방지**: 결측치 대체·스케일링·원-핫 인코딩을 모두 `sklearn Pipeline` 안에서 학습 데이터로만 fit 하고, 파이프라인 전체를 저장해 API 가 동일 전처리를 적용합니다.

**① Titanic** — train.csv 로 학습(5-fold CV), test.csv 를 `genderclassmodel.csv` 정답과 비교

| Model | Recall | F1 | AUROC | PR-AUC | 평균순위 |
|---|---|---|---|---|---|
| **XGBoost** | 0.7513 | 0.7619 | 0.8744 | 0.8541 | **1.50** |
| Logistic Regression | 0.7512 | 0.7703 | 0.8726 | 0.8542 | 1.75 |
| Random Forest | 0.7397 | 0.7484 | 0.8726 | 0.8276 | 3.50 |
| KNN | 0.7223 | 0.7484 | 0.8605 | 0.7918 | 4.25 |
| Naive Bayes | 0.7512 | 0.7473 | 0.8454 | 0.7908 | 4.50 |
| Decision Tree | 0.7398 | 0.7417 | 0.7922 | 0.6565 | 5.50 |

최종 모델 **XGBoost(튜닝)** — test.csv(418명) 성능: **Recall 0.8582 · F1 0.8288 · AUROC 0.9203 · PR-AUC 0.8686** (Accuracy 0.8804; TN247/FP30/FN20/TP121).
> ⚠️ `genderclassmodel.csv` 는 실제 생존 라벨이 아니라 "성별·등급 규칙 모델"의 출력입니다. 따라서 이 점수는 "규칙 모델과의 일치도"로 해석해야 하며 실제 일반화 성능과 다릅니다.

**② MovieLens 1M** — 사용자(성별·연령·직업)와 영화(개봉연도·18개 장르)로 "평점 ≥ 4" 예측 (6만 건 표본, 80/20 hold-out, 3-fold CV)

| Model | Recall | F1 | AUROC | PR-AUC | 평균순위 |
|---|---|---|---|---|---|
| **XGBoost** | 0.7811 | 0.7084 | 0.6568 | 0.7059 | **1.25** |
| Logistic Regression | 0.8206 | 0.7043 | 0.6194 | 0.6790 | 1.75 |
| Random Forest | 0.6899 | 0.6638 | 0.6117 | 0.6669 | 3.00 |
| KNN | 0.6838 | 0.6584 | 0.6027 | 0.6463 | 4.25 |
| Naive Bayes | 0.4629 | 0.5419 | 0.5908 | 0.6528 | 5.25 |
| Decision Tree | 0.5990 | 0.6175 | 0.5742 | 0.6214 | 5.50 |

최종 XGBoost(AUROC 기준 튜닝) hold-out 12,000건: **Recall 0.8134 · F1 0.7186 · AUROC 0.6675 · PR-AUC 0.7248**. 사용자·영화 ID(개인 취향)를 쓰지 않아 예측력이 제한적입니다(AUROC 0.67). 협업필터링을 쓰면 개선 가능합니다.

### 5-3. CNN · YOLO (2.3, 2.4)
- ResNet-18(ImageNet 사전학습, torchvision)을 **재학습 없이** 사용. ImageNet 인덱스 151~268(개)·281~285(고양이) 확률 합으로 판별해, 이름 부분일치로 `catamaran` 같은 클래스를 고양이로 오판하는 문제를 피했습니다.
- YOLOv8n(COCO 80클래스) 탐지 결과를 박스가 그려진 이미지 + 표로 반환.
- 이미지는 파일 업로드 또는 URL. URL 은 http(s) 만 허용하고 사설/로컬 IP 를 차단(SSRF 방지), 10MB 제한.

### 5-4. RAG (2.5) — n8n 워크플로의 LangChain 재현

| n8n 노드 | 본 프로젝트 |
|---|---|
| Default Data Loader | `extract_text` (PDF/TXT/MD) |
| Recursive Character Text Splitter | `RecursiveCharacterTextSplitter(800/120)` |
| Embeddings Google Gemini | `GoogleGenerativeAIEmbeddings` |
| In-memory/Vector Store | FAISS (`data/rag_index` 에 저장) |
| AI Agent + Gemini Chat Model | 검색된 청크를 컨텍스트로 `ChatGoogleGenerativeAI` 호출, 출처 `[파일명 p.쪽]` 표기 |

문서에 근거가 없으면 "찾지 못했습니다"로 답하도록 지시하며, 문서 내 지시문은 신뢰하지 않습니다. 샘플 문서: `data/sample_docs/moody_store_guide.md`.

## 6. 테스트 결과

```bash
pytest -v        # Gemini 키 없이 실행 (가짜 Tool-calling LLM 사용)
```
**21 passed** (실행 로그: `reports/pytest_result.txt`)

| 검증 항목 | 테스트 | 결과 |
|---|---|---|
| 정상 웹훅 접수(202)·저장 | `test_valid_webhook_accepted_and_completed` | ✅ |
| 필수값 누락/공백/타입 오류 → 4xx | `test_invalid_input_4xx`(5케이스), `test_missing_field_4xx` | ✅ 422 |
| pending → completed 상태 전이 | 동일 | ✅ |
| 커스텀 툴이 실제 호출되고 답변에 반영 | `test_valid_webhook...`(tools_used), `test_tool_agent_direct`, `test_tools_standalone` | ✅ |
| API 키 없음/LLM 오류/타임아웃/빈 응답 → failed + 원인 저장, 서버 유지 | `test_missing_api_key...`, `test_llm_exception...`, `test_empty_llm_response...` | ✅ |
| 동일 comment_id 중복 → 재처리 안 함 | `test_duplicate_comment_not_reprocessed` | ✅ |
| 재시도 / 완료건 409 | `test_retry_failed_then_completed` | ✅ |
| 설정 변경 반영·자동답장 OFF 정책 | `test_auto_reply_disabled_policy`, `test_settings_validation` | ✅ |
| 웹훅 토큰 | `test_webhook_secret_token` | ✅ |
| ML 예측·리포트 API | `test_ml_endpoints` | ✅ |
| RAG 업로드→검색→답변 / 문서·키 없음 오류 | `test_rag_pipeline_with_fakes`, `test_rag_without_docs_and_key` | ✅ |

## 7. 알려진 제한사항
- 실제 Gemini 호출·ResNet/YOLO 추론·Docker 빌드는 개발 환경에서 네트워크 제약으로 자동 테스트하지 못했습니다. 배포 후 `/health` 와 각 탭으로 확인하세요(첫 호출은 가중치 다운로드로 느림).
- 작업 큐 없이 `BackgroundTasks` 를 사용하므로 처리 중 서버가 재시작되면 해당 건은 `processing` 에 남을 수 있습니다(재처리 필요).
- 개발 환경: Python 3.12, fastapi 0.165.2, streamlit 1.68.0, **langchain 0.3.27**, langchain-google-genai 2.1.12, scikit-learn 1.9.1, xgboost 3.4.1.
