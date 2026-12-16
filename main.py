from fastapi import FastAPI
from datetime import datetime

app = FastAPI(
    title="My First FastAPI App",
    version="1.0"
)


@app.get("/")
def home():
    return {
        "message": "Hello from FastAPI on Render!",
        "status": "success",
        "timestamp": str(datetime.now())
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.get("/square/{number}")
def square(number: int):
    return {
        "number": number,
        "square": number * number
    }


@app.get("/about")
def about():
    return {
        "app": "FastAPI Test App",
        "purpose": "Testing GitHub + Render deployment"
    }
