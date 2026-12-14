from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routers.chat import router as chat_router
from src.api.routers.ml import router as ml_router
from src.api.routers.document import router as document_router

app = FastAPI(title="Legal AI Assistant API", version="1.0.0")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(chat_router)
app.include_router(ml_router)
app.include_router(document_router)

@app.get("/")
def read_root():
    return {"status": "Legal AI Assistant API is running"}
