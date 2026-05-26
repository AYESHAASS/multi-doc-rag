import os
from fastapi import FastAPI, UploadFile, File, List, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from .document_store import DocumentManager
from .rag_engine import RAGEngine
#Create the Heart of the backend and a way to test if the server is alive.
# To allow the user to ask questions and filter by document.
load_dotenv()

class QueryRequest(BaseModel):
    question: str
    files: List[str]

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

@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Purpose: Retrieve answers from specific documents.
    Logic: Pass question and filter list to RAG Engine.
    """
    if not request.files:
        raise HTTPException(status_code=400, detail="No documents selected for query")
        
    answer, context = rag_engine.query(request.question, request.files)
    
    # Format sources for the frontend
    sources = [
        {"source": doc.metadata.get("source"), "page": doc.metadata.get("page") + 1, "content": doc.page_content}
        for doc in context
    ]
    
    return {"answer": answer, "sources": sources}