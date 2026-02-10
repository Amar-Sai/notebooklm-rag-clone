from fastapi import FastAPI, UploadFile, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import os
import shutil

from backend.ingest import load_pdf, embed_chunks
from backend.qa import embed_query, build_prompt
from backend.vectorstore import VectorStore
from backend.utils import ensure_dir
from backend.llm import generate_answer

app = FastAPI(title="NotebookLM Clone")

UPLOAD_DIR = "data/uploads"
INDEX_DIR = "data/faiss_index"

ensure_dir(UPLOAD_DIR)
ensure_dir(INDEX_DIR)

store = VectorStore(dim=384)
document_ready = False


def process_document(file_path: str):
    global document_ready
    document_ready = False

    chunks = load_pdf(file_path)
    embeddings = embed_chunks(chunks)

    store.add(embeddings, chunks)
    store.save(INDEX_DIR)

    document_ready = True


# Serve frontend
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open("frontend/index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
async def upload(file: UploadFile, background_tasks: BackgroundTasks):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    background_tasks.add_task(process_document, file_path)

    return {
        "status": "processing",
        "message": "Document is being indexed"
    }


@app.post("/ask")
async def ask(question: str):
    if not document_ready:
        raise HTTPException(status_code=400, detail="Document not ready yet")

    store.load(INDEX_DIR)

    q_embedding = embed_query(question)
    context = store.search(q_embedding, k=3)

    prompt = build_prompt(context, question)
    answer = generate_answer(prompt)

    return {
        "answer": answer,
        "sources": context
    }
