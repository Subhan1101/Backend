from fastapi import FastAPI
from bots.emotion_tutor.router import router as emotion_router
from bots.career_advisor.router import router as career_router
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import os
import redis
from fastapi.responses import JSONResponse

load_dotenv()  # Load environment variables from .env file

# Initialize Redis client
redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_client = redis.from_url(redis_url, decode_responses=True)

app = FastAPI(title="iLearn Bots", version="1.0.0")

# CORS: allowed origins
origins = [
	"http://localhost:3000",
	"http://127.0.0.1:3000",
	"https://dev-i-learn-tutor-development.up.railway.app",
	"https://www.ilearn-tutor.com",
]

app.add_middleware(
	CORSMiddleware,
	allow_origins=origins,
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

app.include_router(emotion_router, prefix="/emotion-tutor", tags=["Emotion Tutor"])
app.include_router(career_router, prefix="/career-advisor", tags=["Career Advisor"])

@app.get("/health")
async def health_check():
    try:
        # Test Redis connection
        redis_client.ping()
        return JSONResponse(
            content={
                "status": "healthy",
                "redis": "connected",
                "redis_url": redis_url.replace(redis_url.split("@")[0], "redis://***:***") if "@" in redis_url else "redis://localhost:6379"
            },
            status_code=200
        )
    except redis.ConnectionError as e:
        return JSONResponse(
            content={
                "status": "unhealthy",
                "redis": "disconnected",
                "error": str(e)
            },
            status_code=500
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
