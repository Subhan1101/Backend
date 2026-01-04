from fastapi import APIRouter
from pydantic import BaseModel
from . import service

router = APIRouter()

class ChatRequest(BaseModel):
    user_id: str
    message: str
    language: str | None = "english"    # UI language only

@router.post("/chat")
async def chat(req: ChatRequest):
    return await service.chat(req)

@router.delete("/chat/{user_id}/clear")
async def clear(user_id: str):
    return await service.clear_memory(user_id)

@router.get("/")
def health():
    return {"status": "ok", "message": "Career Advisor active"}
