from openai import AsyncOpenAI
from datetime import datetime
from pydantic import BaseModel, Field
from typing import List, Optional
import base64
import mimetypes
from fastapi import UploadFile
from config import settings

# Initialize OpenAI client
client = AsyncOpenAI(
    api_key=settings.openai_api_key,
)
model = settings.openai_model

async def _file_to_image_content(images: Optional[List[UploadFile]]) -> List[dict]:
    """
    Convert uploaded image bytes to OpenAI vision payloads.
    """
    if not images:
        return []

    uploaded_files = []
    for image in images:
        content = await image.read()
        if not content:
            continue
        mime = image.content_type or mimetypes.guess_type(image.filename or "")[0] or "image/png"
        encoded = base64.b64encode(content).decode("utf-8")
        uploaded_files.append({
            "image_url": f"data:{mime};base64,{encoded}",
        })

    return uploaded_files


class ChatFollowupSuggestions(BaseModel):
    messages: List[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly three ordered follow-up replies for the chat.",
    )


class LoveMessage(BaseModel):
    message: str = Field(
        ...,
        description="Single SMS-length message for the user's partner.",
    )


class ImageQuestionAnswer(BaseModel):
    answer: str = Field(
        ...,
        description="Answer to the user's question about the image(s).",
    )


async def generate_chat_followups(
    screenshots: Optional[List[UploadFile]] = None,
    tone: Optional[str] = None,
):
    """
    Generate three follow-up messages based on chat screenshots.
    """
    image_content = await _file_to_image_content(screenshots)
    if not image_content:
        raise ValueError("No usable chat screenshots were provided.")


    tone_prompt = f"Tone or custom instruction to honor: {tone.strip()}" if tone and tone.strip() else ""
    prompt = f"""
        You will see one or more screenshots of a social chat conversation.
        The user's messages are typically on the RIGHT side of the screen.
        
        Your task is to suggest EXACTLY three distinct, interesting follow-up messages the user can send 
        to keep the conversation engaging and flowing naturally.
        {tone_prompt}

        Guidelines:
        - Each message should be 1-2 sentences, natural, and conversational.
        - Make replies interesting, playful, or thought-provoking to keep momentum.
        - Don't repeat the same idea across the three suggestions.
        - Match the tone and emoji usage already present in the chat.
        - Avoid generic responses like "That's cool" or "Nice" - be creative and contextual.

        Respond ONLY with valid JSON in the following structure:
        {{"messages": ["first reply", "second reply", "third reply"]}}
        """

    messages = [
        {"role": "system", "content": "You are a sharp assistant that continues chat conversations based on screenshots."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + image_content},
    ]

    response = await client.beta.chat.completions.parse(
        model=model,
        messages=messages,
        max_tokens=300,
        temperature=0.6,
        response_format=ChatFollowupSuggestions,
    )

    choice = response.choices[0].message

    if not choice.parsed:
        refusal = getattr(choice, "refusal", None)
        raise ValueError(refusal or "Model response could not be parsed for follow-ups.")

    return choice.parsed.messages


async def get_today_love_msg_greeting():
    """
    Ask OpenAI to generate a short, affectionate text message for a girlfriend.
    The message should be creative and may naturally include today's day and date.
    """
    today_str = datetime.now().strftime("%A, %B %d, %Y")

    system_msg = (
        "You craft warm, genuine, and creative SMS-length love messages. "
        "Keep it personal, natural, and not cheesy. Use 1-2 sentences max. "
        "You may reference the provided day/date naturally. Use up to 2 emojis max."
    )

    user_msg = (
        f"Girlfriend's name: Ifem\n"
        f"Today: {today_str}\n"
        "Write a text reminding her I love her, in a heartfelt, modern tone."
        "You dont always have to say 'just wanted to remind you that I love you', be creative and natural"
    )

    response = await client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=120,
        temperature=0.85,
        response_format=LoveMessage,
    )

    choice = response.choices[0].message
    if not choice.parsed:
        refusal = getattr(choice, "refusal", None)
        raise ValueError(refusal or "Model response could not be parsed.")

    return choice.parsed.message


async def answer_image_question(
    images: Optional[List[UploadFile]] = None,
    question: Optional[str] = None,
):
    """
    Answer a question about one or more images using OpenAI vision.
    """
    image_content = await _file_to_image_content(images)
    if not image_content:
        raise ValueError("No usable images were provided.")
    
    if not question or not question.strip():
        raise ValueError("A question is required.")

    prompt = f"""
        You will see one or more images. The user has a question about these images.
        
        User's question: {question.strip()}
        
        Please provide a clear, helpful, and detailed answer based on what you see in the image(s).
        Be specific and reference details from the images when relevant.
        """

    messages = [
        {"role": "system", "content": "You are a helpful assistant that analyzes images and answers questions about them with accuracy and detail."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + image_content},
    ]

    response = await client.beta.chat.completions.parse(
        model=model,
        messages=messages,
        max_tokens=500,
        temperature=0.7,
        response_format=ImageQuestionAnswer,
    )

    choice = response.choices[0].message

    if not choice.parsed:
        refusal = getattr(choice, "refusal", None)
        raise ValueError(refusal or "Model response could not be parsed.")

    return choice.parsed.answer


