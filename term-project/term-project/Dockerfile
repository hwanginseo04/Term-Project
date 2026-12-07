FROM python:3.12-slim

# opencv(ultralytics) 실행에 필요한 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces 호환: UID 1000 일반 사용자
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 API_URL=http://127.0.0.1:8000
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
# CPU 전용 torch 를 먼저 설치(이미지 크기·메모리 절약) 후 나머지 설치
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
# YOLO/ResNet 가중치를 이미지 빌드 시 미리 받아 첫 요청 지연 방지 (실패해도 빌드는 계속)
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" || true \
    && python -c "from torchvision import models; models.resnet18(weights=models.ResNet18_Weights.DEFAULT)" || true

EXPOSE 7860
CMD ["bash", "start.sh"]
