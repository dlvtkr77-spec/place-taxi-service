import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="gradio")

import sys

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import os
import re

import google.generativeai as genai
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")

load_dotenv(os.path.join(BASE_DIR, ".env"))
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError(".env 파일에서 GEMINI_API_KEY를 찾을 수 없습니다.")

MODEL_NAME = "gemini-3.5-flash-lite"
HISTORY_TURNS = 1

genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(MODEL_NAME)


class ExtractRequest(BaseModel):
    slot: str
    question: str
    message: str
    previous_turn: list[dict] = Field(default_factory=list)


app = FastAPI(title="Place to Taxi")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"] ,
    allow_headers=["*"],
)


@app.post("/api/extract")
def extract(request: ExtractRequest):
    recent = request.previous_turn[-(HISTORY_TURNS * 2):]
    history_text = "\n".join(
        f"{item.get('role', '')}: {item.get('content', '')}" for item in recent
    ) or "이전 대화 없음"

    prompt = f"""
너는 장소와 택시 접수 정보를 추출하는 AI다.
현재 수집할 항목: {request.slot}
현재 질문: {request.question}
사용자의 현재 답변: {request.message}
직전 대화 1턴:
{history_text}

규칙:
1. 현재 수집할 항목의 값 하나만 추출한다.
2. 사용자의 현재 답변을 가장 중요하게 사용한다.
3. 설명이나 마크다운을 쓰지 않는다.
4. 반드시 {{"value": "추출한 값"}} 형식의 JSON 하나로만 답한다.
5. 값을 알 수 없으면 value에 빈 문자열을 넣는다.
"""
    try:
        raw = model.generate_content(prompt).text or ""
        cleaned = raw.replace("```json", "").replace("```", "").strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {}
        value = str(parsed.get("value", "")).strip()
    except Exception as error:
        raise HTTPException(status_code=502, detail=str(error)[:180]) from error

    return {
        "value": value,
        "model": MODEL_NAME,
        "history_turns": HISTORY_TURNS,
    }


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7863)
