#!/usr/bin/env bash
# 컨테이너 하나에서 FastAPI(내부 8000) + Streamlit(외부 ${PORT:-7860}) 동시 실행
set -e
[ -f models/titanic_model.joblib ] || python -m backend.ml_train   # 모델 파일이 없으면 학습
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
for i in $(seq 1 30); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
exec streamlit run frontend/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
     --server.headless true --server.enableCORS false --server.enableXsrfProtection false
