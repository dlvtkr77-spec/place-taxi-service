import os

from dotenv import load_dotenv
from google import genai


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key:
    raise ValueError(".env 파일에서 GEMINI_API_KEY를 찾을 수 없습니다.")

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model=model_name,
    contents=(
        "너는 택시 접수 챗봇이야. "
        "사용자에게 출발지를 묻는 문장을 한 문장으로 작성해줘."
    ),
)

print("사용 모델:", model_name)
print("Gemini 응답:", response.text)