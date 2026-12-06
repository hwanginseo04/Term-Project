import traceback
from backend import ml_service

try:
    print(ml_service.predict_titanic(3, "male", 34, 0, 0, 15.0, "S", "Mr"))
except Exception:
    traceback.print_exc()