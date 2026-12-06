from dotenv import load_dotenv
import os

load_dotenv()
print("GEMINI_MODEL =", os.getenv("GEMINI_MODEL"))
key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
print("KEY 앞4글자 =", key[:4], "/ 길이 =", len(key))