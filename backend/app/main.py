from fastapi import FastAPI
from .api import router as api_router

app = FastAPI(title="Predictive Inventory Management API")

app.include_router(api_router, prefix="/api")

@app.get("/")
def root():
    return {"service": "Predictive Inventory Management", "status": "ok"}