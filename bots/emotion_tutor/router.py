from fastapi import APIRouter
from pydantic import BaseModel
from .service import generate_response

router = APIRouter()

class ChatRequest(BaseModel):
    user_id: str
    message: str
    language: str | None = "english"   # NEW

@router.post("/chat")
def chat_endpoint(request: ChatRequest):
    response = generate_response(
        user_input=request.message,     # FIXED
        user_id=request.user_id,
        language=request.language       # NEW
    )
    return {
        "user_input": request.message,
        "ai_response": response
    }
