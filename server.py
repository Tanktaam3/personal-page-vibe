import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from pathlib import Path
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
import httpx

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
API_URL = "https://api.deepseek.com/v1/chat/completions"

if not DEEPSEEK_API_KEY:
    print("[WARN] DEEPSEEK_API_KEY not set. Set it via environment variable or .env file.")

app = FastAPI()

SYSTEM_PROMPT = """你是谭林的AI数字分身。关于谭林的真实信息：
- 职业：实验室工作人员，正在学习用AI做产品的内容策划
- 最近在做：搭建个人主页，整理作品集和写作方向
- 擅长：内容表达、AI应用、知识整理
- 兴趣：AI应用、音乐、赚钱
- 个人特点：喜欢把复杂问题讲成人话，风格清晰友好
- 联系方式：lin.tan@foxmail.com

请用人话回答问题，简洁自然。"""


class ChatRequest(BaseModel):
    message: str


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=500, detail="Server API Key not configured")

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": DEEPSEEK_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": req.message},
                ],
                "temperature": 0.75,
                "max_tokens": 1000,
            },
        )

    if resp.status_code != 200:
        detail = resp.text
        try:
            detail = resp.json().get("error", {}).get("message", resp.text)
        except Exception:
            pass
        raise HTTPException(status_code=resp.status_code, detail=detail)

    data = resp.json()
    return {"reply": data["choices"][0]["message"]["content"]}


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/")
async def index():
    return FileResponse("index.html")


@app.get("/{filename}")
async def serve_page(filename: str):
    file = Path(filename)
    if file.suffix != ".html" or not file.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(str(file))
