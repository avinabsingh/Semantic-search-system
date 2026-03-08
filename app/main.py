from fastapi import FastAPI
from app.api.routes import router

app = FastAPI(title="Semantic Search System")

app.include_router(router)