# iLearn Bots - FastAPI Backend

This is the backend API for the iLearn Tutors platform, providing emotion tutoring and career advisory services.

## Features

- Emotion Tutor Bot
- Career Advisor Bot
- CORS enabled for frontend integration
- Ready for Railway deployment

## Local Development

1. Clone the repository
2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with your configuration:
```env
# Add your environment variables here
OPENAI_API_KEY=your_key_here
```

5. Run the development server:
```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`

## API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Deployment on Railway

1. Create a Railway account at [railway.app](https://railway.app)
2. Install Railway CLI:
```bash
npm i -g @railway/cli
```

3. Login to Railway:
```bash
railway login
```

4. Link your repository (from Railway dashboard):
   - Create a new project
   - Choose "Deploy from GitHub repo"
   - Select this repository

5. Set up environment variables in Railway dashboard:
   - OPENAI_API_KEY
   - Add any other required API keys or configuration

6. Deploy:
   - Railway will automatically deploy when you push to your repository
   - Or manually deploy using:
```bash
railway up
```

The deployment includes:
- Python 3.9.0 runtime (specified in runtime.txt)
- Production server configuration in Procfile
- CORS configuration for your domains
- Automatic deployment on push to main branch

## Environment Variables

Required environment variables:
- OPENAI_API_KEY: Your OpenAI API key
- (Add other required environment variables here)

## Project Structure

```
ilearn-bots/
├── main.py              # FastAPI application entry point
├── requirements.txt     # Python dependencies
├── runtime.txt         # Python version for Railway
├── Procfile           # Railway deployment configuration
├── bots/
│   ├── emotion_tutor/
│   │   ├── router.py
│   │   └── service.py
│   └── career_advisor/
│       ├── router.py
│       └── service.py
```