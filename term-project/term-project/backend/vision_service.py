"""CNN(ResNet-18) 개/고양이 분류 + YOLOv8n 객체 탐지. torch/ultralytics 는 첫 호출 때 지연 로딩한다."""
import base64
import ipaddress
import socket
import threading
from io import BytesIO
from urllib.parse import urlparse

import requests
from PIL import Image

_lock = threading.Lock()
_state = {}
MAX_BYTES = 10 * 1024 * 1024
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/115 Safari/537.36"}
# ImageNet 인덱스: 개 151~268(품종 118종), 고양이 281~285
DOG_RANGE, CAT_RANGE = range(151, 269), range(281, 286)


def _safe_url(url: str) -> None:
    """SSRF 방지: http(s) 만 허용하고 사설/로컬 IP 는 차단"""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("http(s) 이미지 URL만 사용할 수 있습니다.")
    for info in socket.getaddrinfo(u.hostname, None):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("내부 네트워크 주소는 허용되지 않습니다.")


def image_from_url(url: str) -> Image.Image:
    _safe_url(url)
    r = requests.get(url, headers=UA, timeout=10, stream=True)
    r.raise_for_status()
    data = r.raw.read(MAX_BYTES + 1, decode_content=True)
    if len(data) > MAX_BYTES:
        raise ValueError("이미지가 너무 큽니다 (최대 10MB).")
    return Image.open(BytesIO(data)).convert("RGB")


def image_from_bytes(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ValueError("이미지가 너무 큽니다 (최대 10MB).")
    return Image.open(BytesIO(data)).convert("RGB")


def _resnet():
    with _lock:
        if "resnet" not in _state:
            import torch
            from torchvision import models
            w = models.ResNet18_Weights.DEFAULT
            m = models.resnet18(weights=w).eval()
            _state["resnet"] = (m, w.transforms(), w.meta["categories"])
        return _state["resnet"]


def classify(img: Image.Image) -> dict:
    import torch
    model, tf, cats = _resnet()
    with torch.no_grad():
        prob = torch.softmax(model(tf(img).unsqueeze(0))[0], dim=0)
    top = torch.topk(prob, 5)
    top5 = [{"label": cats[i], "probability": float(p)} for p, i in zip(top.values, top.indices)]
    p_dog = float(prob[list(DOG_RANGE)].sum())
    p_cat = float(prob[list(CAT_RANGE)].sum())
    if max(p_dog, p_cat) < 0.3:
        verdict = "other"   # 개/고양이로 보기 어려움
    else:
        verdict = "dog" if p_dog >= p_cat else "cat"
    return {"verdict": verdict, "p_dog": p_dog, "p_cat": p_cat, "top5": top5}


def _yolo():
    with _lock:
        if "yolo" not in _state:
            from ultralytics import YOLO
            _state["yolo"] = YOLO("yolov8n.pt")  # COCO 80 클래스, 최초 1회 자동 다운로드
        return _state["yolo"]


def detect(img: Image.Image, conf: float = 0.25) -> dict:
    model = _yolo()
    res = model.predict(img, conf=conf, verbose=False)[0]
    dets = [{"label": model.names[int(b.cls[0])], "confidence": float(b.conf[0]),
             "box": [round(float(v), 1) for v in b.xyxy[0].tolist()]} for b in res.boxes]
    annotated = Image.fromarray(res.plot()[..., ::-1])  # BGR -> RGB
    buf = BytesIO()
    annotated.save(buf, format="PNG")
    return {"detections": dets, "count": len(dets), "image_base64": base64.b64encode(buf.getvalue()).decode()}
