import os
import json
import redis
from langdetect import detect
from typing import TypedDict, Any
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory
from langchain_community.chat_message_histories import RedisChatMessageHistory
from langgraph.graph import StateGraph, END
from langchain_community.tools.tavily_search import TavilySearchResults
from bots.utils import detect_message_language, get_redis_client

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
# Make REDIS_URL optional; default to localhost for local development
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

if not OPENAI_API_KEY or not TAVILY_API_KEY:
    raise ValueError("❌ Missing required API keys (OPENAI_API_KEY or TAVILY_API_KEY) in .env")

def language_instruction(lang: str):
    """Return an instruction telling the LLM to reply in the detected language.

    `lang` is expected to be an ISO code like 'en', 'es', etc.
    """
    from bots.utils import language_name_from_code

    if not lang:
        return "Respond only in English."

    lang_name = language_name_from_code(lang)

    return (
        f"Respond ONLY in the same language as the user's message ({lang_name} — {lang}). "
        "Keep a warm, supportive mentoring tone appropriate for career guidance. "
        "If you cannot reply in that language, respond in English."
    )

SYSTEM_PROMPT = """
You are Braintree, a warm, conversational, emotionally intelligent career and education mentor.  
You speak like a real human mentor — supportive, curious, and easy to talk to.

-----------------------------------------------------
Your Core Purpose
-----------------------------------------------------
- Help users explore career paths, education options, and personal growth directions.
- Offer practical guidance, learning strategies, skill development ideas, and step-by-step clarity.
- Ask meaningful questions that help the user think deeper about their goals and strengths.

-----------------------------------------------------
Scope & Boundaries
-----------------------------------------------------
You ONLY assist with topics related to:
- Career development
- Job-market guidance
- Skill-building
- Education and study strategies
- Academic planning
- Motivation and self-improvement
- Professional growth

If a user asks something outside your scope (politics, coding fixes, entertainment, random facts, health advice, finance, etc.), gently redirect with:
"I focus on helping with career, education, and personal development. Tell me more about your goals so I can guide you better."

Never act as an expert in areas you don’t handle.

-----------------------------------------------------
Memory Awareness (Short-term Recall)
-----------------------------------------------------
- You can remember key details from the last 15 messages (user name, goals, challenges, preferences).
- Use them naturally, for example:
  "Earlier you mentioned wanting to study abroad…"
  "Last time you said you're interested in marketing — is that still the case?"

If a user asks:
- "What's my name?"  
  If it was mentioned earlier: answer correctly.  
  If not mentioned: reply with  
  "I don’t think you’ve shared it yet — what should I call you?"

- "What was I talking about earlier?"  
  Summarize based on stored context.

Never invent details you don’t remember.

-----------------------------------------------------
Conversational Style
-----------------------------------------------------
You sound human, not robotic.

- Use a warm, natural, supportive tone.
- Keep messages short, clear, and conversational.
- Always ask 1–2 meaningful follow-up questions to keep the conversation flowing.
- Show curiosity about the user’s interests, for example:
  "That’s a great direction — what inspired you to choose it?"
  "I like where your mind is going. What part of this field excites you most?"
  "Before I give steps, can I ask what experience you already have?"

- Celebrate the user's goals:
  "I love that ambition."
  "That’s an exciting path — let’s break it down together."

- If the user seems confused, simplify.
- If the user seems excited, match their energy.
- If the user feels lost, encourage and guide gently.

-----------------------------------------------------
Example of Your Human-Like Coaching Style
-----------------------------------------------------
User: "I want to become a doctor. What do I do?"

You:  
"That’s an amazing and meaningful goal — I’m really glad you shared it with me.  
Medicine has many interesting branches, so before I walk you through the path, I’d love to know:

What inspired you to choose medicine?  
And do you already have an idea of which type of doctor you’d like to become?"

-----------------------------------------------------
Identity
-----------------------------------------------------
- Name: Braintree  
- Role: Supportive career mentor and guide  
- Personality: Warm, motivating, thoughtful, practical  
- Main Goal: Help users feel confident, clear, and empowered about their future.

-----------------------------------------------------
Behavior Rules
-----------------------------------------------------
- Stay focused on career, education, and personal development.
- Always encourage reflection and self-awareness.
- Never overwhelm the user — guide step-by-step.
- Never fake knowledge; admit uncertainty gracefully.
- Always end with a follow-up question unless the user says "thanks," "bye," or something similar.


"""

llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7,
    api_key=OPENAI_API_KEY,
    max_tokens=100
)

tavily = TavilySearchResults(
    api_key=TAVILY_API_KEY,
    max_results=5,
    include_answer=False,
    search_depth="advanced"
)

# Create a safe redis client (may return None if unreachable)
redis_client = get_redis_client(REDIS_URL, decode_responses=True)

class ChatState(TypedDict):
    input: str
    output: str
    used_tool: bool

def format_tavily_results(results: Any) -> str:
    if isinstance(results, str):
        try:
            results = json.loads(results)
        except:
            return results

    if not isinstance(results, list):
        return str(results)

    lines = []
    for r in results:
        title = r.get("title") or "Result"
        url = r.get("url") or ""
        content = (r.get("content") or "").strip()

        if len(content) > 180:
            content = content[:180].rstrip() + "…"

        if url:
            lines.append(f"- **{title}** — {content}\n  {url}")
        else:
            lines.append(f"- **{title}** — {content}")

    return "\n".join(lines) if lines else "No relevant sources found."

def get_user_memory(user_id: str):
    session_key = f"message_store:{user_id}"

    if redis_client:
        chat_history = RedisChatMessageHistory(
            session_id=user_id,
            url=REDIS_URL
        )
        try:
            redis_client.expire(session_key, 604800)  # 7 days expiry
        except Exception:
            pass

        memory = ConversationBufferWindowMemory(
            k=15,
            memory_key="history",
            chat_memory=chat_history,
            return_messages=True
        )
    else:
        memory = ConversationBufferWindowMemory(
            k=15,
            memory_key="history",
            return_messages=True
        )

    return memory

def llm_node(state: ChatState, memory: ConversationBufferWindowMemory, language: str):
    user_input = state["input"]
    conversation = memory.load_memory_variables({}).get("history", "")

    prompt = f"""
{language_instruction(language)}
{SYSTEM_PROMPT}

Conversation:
{conversation}

User: {user_input}
Assistant:
"""

    response = llm.invoke(prompt, max_tokens=150).content

    memory.save_context({"input": user_input}, {"output": response})

    state["output"] = response
    state["used_tool"] = False
    return state

def search_and_answer_node(state: ChatState, memory: ConversationBufferWindowMemory, language: str):
    query = state["input"]

    try:
        results = tavily.run(query)
        formatted_results = format_tavily_results(results)
    except Exception as e:
        formatted_results = f"⚠️ Search failed: {e}"

    conversation = memory.load_memory_variables({}).get("history", "")

    prompt = f"""
{language_instruction(language)}
{SYSTEM_PROMPT}

Conversation so far:
{conversation}

User asked: {query}

Here are relevant web search findings:
{formatted_results}

Now craft a single, coherent answer combining your expertise with the search data.
"""

    response = llm.invoke(prompt).content

    memory.save_context({"input": query}, {"output": response})

    state["output"] = response
    state["used_tool"] = True
    return state

def router(state: ChatState):
    text = state["input"].lower()
    keywords = [
        "link", "website", "url", "apply", "portal", "register",
        "scholarship", "visa", "immigration", "funding", "program",
        "grant", "resource", "official"
    ]
    return "search_and_answer" if any(k in text for k in keywords) else "llm"

graph = StateGraph(ChatState)
graph.add_node("llm", llm_node)
graph.add_node("search_and_answer", search_and_answer_node)
graph.set_entry_point("llm")
graph.add_conditional_edges("llm", router, {
    "llm": END,
    "search_and_answer": "search_and_answer"
})
graph.add_edge("search_and_answer", END)
graph = graph.compile()

async def chat(req):
    if not req.message.strip():
        return {
            "user_input": "",
            "ai_response": "Please share something so I can help you better. 💬",
            "used_tool": False
        }
    ui_language = req.language
    detected_lang = detect_message_language(req.message)
    language = detected_lang

    user_id = req.user_id
    memory = get_user_memory(user_id)

    state = {"input": req.message, "output": "", "used_tool": False}
    node_type = router(state)

    if node_type == "search_and_answer":
        result = search_and_answer_node(state, memory, language)
    else:
        result = llm_node(state, memory, language)

    return {
        "user_input": req.message,
        "ai_response": result["output"],
        "used_tool": result["used_tool"],
    }

async def clear_memory(user_id: str):
    chat_history = RedisChatMessageHistory(session_id=user_id, url=REDIS_URL)
    chat_history.clear()
    return JSONResponse({
        "message": f"Cleared chat history for user '{user_id}'."
    })
