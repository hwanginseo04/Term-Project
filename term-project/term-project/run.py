import subprocess, sys, time

api = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", "8000"])
time.sleep(5)
try:
    subprocess.run([sys.executable, "-m", "streamlit", "run", "frontend/app.py"])
finally:
    api.terminate()
#cd term-project
    #Set-ExecutionPolicy -Scope Process Bypass
#..\.venv\Scripts\activate
#python run.py