from fastapi import APIRouter, HTTPException
from src.api.models.chat import ChatRequest, ChatResponse
from src.api.services.agent import get_agent_response

router = APIRouter(
    prefix="/api/chat",
    tags=["chat"],
)

@router.post("/", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    try:
        response_text = get_agent_response(req.message, req.session_id)
        return ChatResponse(response=response_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
