#!/usr/bin/env bash
set -e
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONMALLOC=malloc

[ -f models/titanic_model.joblib ] || python -m backend.ml_train
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1 --limit-concurrency 4 &
for i in $(seq 1 45); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
exec streamlit run frontend/app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 \
     --server.headless true --server.enableCORS false --server.enableXsrfProtection false
