from dotenv import load_dotenv
load_dotenv()

from backend.llm import get_llm

llm = get_llm()
print("사용 모델:", llm.model)
print("응답:", llm.invoke("안녕이라고만 답해").content)