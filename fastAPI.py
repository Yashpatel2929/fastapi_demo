import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv
import re

# Load environment variables from .env
load_dotenv()

# Get the Groq API key
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise RuntimeError("Please set GROQ_API_KEY in your .env file")

# Groq base URL
BASE_URL = "https://api.groq.com/openai/v1"

# Initialize FastAPI app
app = FastAPI(title="Groq LLM Proxy API")

# Request model
class MessageIn(BaseModel):
    message: str

# Response model
class MessageOut(BaseModel):
    response: str

# Root route for testing
@app.get("/")
async def root():
    return {"message": "Welcome to the Groq LLM Proxy API"}

# Main POST endpoint


@app.post("/generate", response_model=MessageOut)
async def generate(msg: MessageIn):
    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [
            {"role": "system", "content": "You are a concise assistant. Return responses in plain text, no markdown formatting."},
            {"role": "user", "content": msg.message}
        ],
        "temperature": 1,
        "max_completion_tokens": 512
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(f"{BASE_URL}/chat/completions", json=payload, headers=headers)

    print("Groq API Response:", resp.text)

    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"Groq API Error: {resp.text}")

    data = resp.json()
    try:
        resp_text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        resp_text = "No response from model."

    # 🧹 Remove markdown syntax
    resp_text = re.sub(r"[#>*`_]+", "", resp_text)
    resp_text = resp_text.strip()

    return MessageOut(response=resp_text)