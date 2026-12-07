import os, subprocess, sys, time

env = dict(os.environ, API_URL="http://localhost:8010")
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", "8010"], env=env)
time.sleep(5)
try:
    subprocess.run([sys.executable, "-m", "streamlit", "run", "frontend/app.py", "--server.port", "8502"], env=env)
finally:
    api.terminate()