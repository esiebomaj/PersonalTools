from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from config import settings
from main import get_today_love_msg_greeting, generate_chat_followups, answer_image_question

app = FastAPI(
    title="Personal Tools API", 
    version="1.0.0",
    debug=True
)

# Allow CORS for local development UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


class ChatFollowupResponse(BaseModel):
    messages: List[str]


class ImageQuestionResponse(BaseModel):
    answer: str


@app.get("/")
async def root():
    return {"message": "Personal Tools API is running!"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "message": "Personal Tools API is operational"}


@app.get("/love-message")
async def love_message():
    """
    Generate a creative, loving SMS-style message for a girlfriend.
    Includes today's day and date when it naturally fits.
    """
    try:
        message = await get_today_love_msg_greeting()
        return {"message": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate love message: {str(e)}")


@app.post("/chat-followups", response_model=ChatFollowupResponse)
async def create_chat_followups(
    screenshots: Optional[List[UploadFile]] = File(default=None),
    tone: Optional[str] = Form(default=None),
):
    """
    Accept chat screenshot(s) and return three suggested follow-up messages.
    """
    if not screenshots:
        raise HTTPException(status_code=400, detail="At least one screenshot is required")

    try:
        followups = await generate_chat_followups(screenshots, tone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate follow-ups: {str(exc)}")

    return ChatFollowupResponse(messages=followups)


@app.post("/image-question", response_model=ImageQuestionResponse)
async def ask_image_question(
    images: Optional[List[UploadFile]] = File(default=None),
    question: Optional[str] = Form(default=None),
):
    """
    Accept image(s) and a question about them, return an AI-generated answer.
    """
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")
    
    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="A question is required")

    try:
        answer = await answer_image_question(images, question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {str(exc)}")

    return ImageQuestionResponse(answer=answer)


