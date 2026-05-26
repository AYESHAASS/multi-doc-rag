import os
from fastapi import FastAPI, UploadFile, File, List, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from .document_store import DocumentManager
from .rag_engine import RAGEngine
#Create the Heart of the backend and a way to test if the server is alive.
load_dotenv()

app = FastAPI(title="Multi-Doc RAG Backend")
doc_manager = DocumentManager()
rag_engine = RAGEngine()

@app.get("/health")
def health_check():
    return {"status": "healthy", "engine": "FAISS", "model": "llama-3.3-70b"}