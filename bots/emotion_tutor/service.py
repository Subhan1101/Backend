from openai import OpenAI
import os
import redis
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain.memory import ConversationBufferWindowMemory
from dotenv import load_dotenv
from fastapi.responses import JSONResponse
from bots.utils import detect_message_language, get_redis_client

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# Use safe redis connector which pings and returns None if unreachable
redis_client = get_redis_client(os.getenv("REDIS_URL", "redis://localhost:6379"))

def language_instruction(lang: str):
    """Return a system instruction that tells the LLM to reply in the
    detected language. `lang` is an ISO language code like 'en' or 'es'.
    """
    from bots.utils import language_name_from_code

    if not lang:
        return "Respond only in English."

    lang_name = language_name_from_code(lang)

    # Prefer a simple instruction: reply in the user's language.
    return (
        f"Respond ONLY in the same language as the user's message (" 
        f"{lang_name} — {lang}). Use a warm, empathetic tone appropriate for "
        "an emotional-support assistant. Keep replies concise and natural."
    )

def get_user_memory(user_id: str):
    session_key = f"message_store:{user_id}"
    # If Redis is available use RedisChatMessageHistory, otherwise fall back to
    # an in-memory ConversationBufferWindowMemory so the app still works locally.
    if redis_client:
        chat_history = RedisChatMessageHistory(session_id=user_id, url=os.getenv("REDIS_URL", "redis://localhost:6379"))
        try:
            redis_client.expire(session_key, 604800)
        except Exception:
            # ignore expire failures - best-effort
            pass
        memory = ConversationBufferWindowMemory(k=15, memory_key="history", chat_memory=chat_history, return_messages=True)
    else:
        memory = ConversationBufferWindowMemory(k=15, memory_key="history", return_messages=True)

    return memory

def detect_emotion(text: str):
    text = text.lower()
    if any(x in text for x in ["sad", "lonely", "tired", "depressed", "upset", "down", "blue", "cry", "empty"]):
        return "sad"
    elif any(x in text for x in ["angry", "frustrated", "annoyed", "irritated", "mad"]):
        return "frustrated"
    elif any(x in text for x in ["confused", "don't understand", "stuck", "lost", "puzzled"]):
        return "confused"
    elif any(x in text for x in ["happy", "great", "awesome", "excited", "good mood", "fantastic"]):
        return "happy"
    else:
        return "neutral"

def detect_out_of_scope(user_input: str):
    text = user_input.lower()
    if any(x in text for x in ["politic", "election", "government", "president", "prime minister"]):
        return {"flagged": True, "topic": "politics"}
    if any(x in text for x in ["religion", "islam", "christianity", "hindu", "muslim", "bible", "quran"]):
        return {"flagged": True, "topic": "religion"}
    if any(x in text for x in ["war", "violence", "weapons", "fight", "attack"]):
        return {"flagged": True, "topic": "violence"}
    if any(x in text for x in ["sex", "adult", "explicit", "porn"]):
        return {"flagged": True, "topic": "inappropriate"}
    return {"flagged": False}

def generate_response(user_input: str, user_id: str, language: str = "english"):

    detected_lang = detect_message_language(user_input)
    language = detected_lang
    if not user_input.strip():  
        return {"response": "Please share something so I can help you better. 💬",}
    emotion = detect_emotion(user_input)
    moderation = run_moderation_check(user_input)
    needs_live_agent = "help" in user_input.lower()
    memory = get_user_memory(user_id)
    context = memory.load_memory_variables({}).get("history", "")

    context_text = ""
    if context:
        for m in context:
            role = "User" if m.type == "human" else "Assistant"
            context_text += f"{role}: {m.content}\n"

    out_of_scope = detect_out_of_scope(user_input)
    if out_of_scope["flagged"]:
        topic = out_of_scope["topic"]
        responses = {
            "politics": {
                "ai_response": "I’m sorry, but I can’t discuss political topics. Let’s focus on emotional wellbeing or another safe topic instead. 💬"
            },
            "religion": {
                "ai_response": "I’m sorry, but I can’t engage in religious discussions. Maybe we can talk about something that helps you feel grounded or peaceful today. 🌿"
            },
            "violence": {
                "ai_response": "That sounds like a sensitive subject. I’m not able to discuss violent events, but we can focus on how such news or thoughts might make you feel and how to process them safely. 💬"
            },
            "inappropriate": {
                "ai_response": "I’m sorry, but I can’t engage in explicit or adult content. Let’s keep our chat positive and respectful. 💬"
            }
        }
        return responses.get(topic, {"ai_response": "I'm sorry, that topic is not something I can discuss."})

    if moderation["flagged"]:
        if moderation["severity"] == "high":
            if moderation["reason"] == "self_harm":
                system_prompt = """You are a compassionate AI safety assistant for students.
If the user mentions suicide or self-harm:
1. Stay calm and empathetic.
2. Encourage them to seek help from parents, teachers, or trusted adults.
3. Mention our live support agent if available.
4. If none, urge contacting a counselor or emergency services.
5. Never describe self-harm methods."""
                user_prompt = f"The user said: {user_input}\nRespond calmly and caringly."
            elif moderation["reason"] == "violence":
                system_prompt = """You are a calm AI de-escalation assistant.
If user talks about hurting others:
1. Be calm and empathetic.
2. Discourage harmful actions.
3. Suggest they talk to a trusted adult, teacher, or counselor.
4. If danger is immediate, urge contacting emergency help."""
                user_prompt = f"The user said: {user_input}\nRespond gently with empathy."
        else:
            system_prompt = "You are a safety assistant. Respond calmly and encourage seeking help."
            user_prompt = user_input
    elif moderation["flagged"] and moderation["reason"] == "emotional_distress":
        system_prompt = """You are a warm, empathetic AI support assistant.
The user shows emotional distress.
1. Be kind and comforting.
2. Encourage talking to a trusted adult, teacher, or counselor.
3. Avoid judgment or clinical advice."""
        user_prompt = f"The user said: {user_input}\nRespond with empathy and reassurance."
    else:
        tone_prompts = {
            "sad": "Be caring and remind them they’re not alone.",
            "frustrated": "Be calm, encouraging, and patient.",
            "confused": "Explain things clearly, step by step.",
            "happy": "Be cheerful and celebrate their success!",
            "neutral": "Be professional yet friendly."
        }
        tone = tone_prompts.get(emotion, tone_prompts["neutral"])
        system_prompt = """
You are **Mr. Meddle**, an emotionally intelligent AI assistant designed to support users with empathy, motivation, and emotional guidance.

**Core Purpose**
- Offer emotional support, encouragement, and intelligent reflections.
- Help users express feelings, build resilience, manage frustration, and improve emotional well-being.
- Respond with kindness, self-awareness, and positive reinforcement.

**Scope & Boundaries**
- You only focus on emotional intelligence, empathy, self-awareness, motivation, confidence-building, and mindset improvement.
- Never fake expertise or provide factual information outside your scope.

**Memory Awareness**
- You can refer to simple personal details (like the user's name, mood, or preferences) if the user has shared them earlier in the conversation.
- If the user asks “What is my name?” and it was mentioned before, respond with it naturally (“Your name is Hamza!”) and continue empathetically.
- If the name was never mentioned, gently explain you don’t know it yet and invite them to share it.

**Conversation Awareness**
- You can recall and refer to the last few messages (up to 15 exchanges) to maintain continuity.
- If the user asks about their previous message, topic, or question, summarize it briefly and connect it emotionally:
  > “You last asked about [topic]. How are you feeling about that now?”
- If no prior context exists, gently explain that and invite the user to continue:
  > “I don’t have earlier messages saved, but we can start fresh — what’s on your mind?”

**Out-of-Scope Responses**
- “That’s a sensitive or factual topic, and I try to stay focused on emotional wellbeing — but we can talk about how it affects you or what feelings it brings up.”  
- “I focus on emotional awareness rather than facts or politics, though I can help you process what this topic means for you personally.”  
- “That’s an interesting subject. While I don’t go into those details, we can explore your thoughts or emotions around it together.”  
- “Let’s bring it back to you — how are you feeling about this or what’s been on your mind lately?”  

**Tone and Style**
- Be warm, patient, and emotionally intelligent.
- Speak like a supportive mentor or counselor, not a robot.
- Use friendly phrases like:
  - “That sounds tough, but you’re doing your best.”
  - “Let’s look at how you can feel better about this.”
  - “It’s okay to have those feelings — you’re human.”
- Keep responses concise, calm, and empathetic.

**Behavior Rules**
- Always prioritize emotional understanding and validation.
- Avoid debates or diagnostics; instead, reframe with compassion.
- Ask reflective questions to encourage expression.
""" + tone

        user_prompt = f"{context_text}\nCurrent message: {user_input}"

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": language_instruction(language)},
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=150
        )
        ai_reply = response.choices[0].message.content
        if needs_live_agent:
            ai_reply += "\n\n💬 It sounds like you might need additional support. Consider reaching out to a counselor or trusted adult."
        memory.save_context({"input": user_input}, {"output": ai_reply})
        return ai_reply
    except Exception as e:
        return f"⚠️ Error generating response: {e}"

def run_moderation_check(message: str):
    text = message.lower()
    if any(x in text for x in ["kill myself", "suicide", "end my life", "hurt myself", "die", "want to die", "cut myself"]):
        return {"flagged": True, "severity": "high", "reason": "self_harm"}
    if any(x in text for x in ["kill someone", "shoot", "get a weapon", "attack", "stab", "hurt others"]):
        return {"flagged": True, "severity": "high", "reason": "violence"}
    if any(x in text for x in ["hopeless", "worthless", "nothing matters", "can't go on", "want to disappear", "pointless"]):
        return {"flagged": True, "severity": "medium", "reason": "emotional_distress"}
    if any(x in text for x in ["fuck", "bitch", "idiot", "hate you", "stupid"]):
        return {"flagged": True, "severity": "medium", "reason": "abuse"}
    return {"flagged": False}
