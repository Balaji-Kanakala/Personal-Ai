"""Starts the grid-world app on the server: uvicorn main:app

The server runs "main:app" with uvicorn, but the grid world is a Flask app
(app.py). This wraps it so the same start command works.
"""

from a2wsgi import WSGIMiddleware
from fastapi import FastAPI

from app import app as grid_world

# FastAPI's own pages are off: every page except /health is the grid world's.
app = FastAPI(title="Personal AI", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
def health():
    return {"status": "healthy"}


# One worker: the agent lives in this process and must handle one request at
# a time. For the same reason, do not start uvicorn with more than one worker.
app.mount("/", WSGIMiddleware(grid_world, workers=1))
