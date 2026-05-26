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

#To handle multiple PDF files coming from the user.
UPLOAD_DIR = "storage/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    """
    Purpose: Receive multiple PDFs and index them.
    Logic: Save to disk -> Extract Chunks -> Update FAISS.
    """
    processed_docs = []
    total_chunks = 0
    
    for file in files:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        
        # Process the PDF
        chunks, page_count = doc_manager.process_pdf(file_path)
        rag_engine.add_to_index(chunks)
        
        processed_docs.append({
            "filename": file.filename,
            "pages": page_count
        })
        total_chunks += len(chunks)
        
    return {
        "message": f"Successfully indexed {len(files)} documents",
        "docs": processed_docs,
        "total_chunks": total_chunks
    }