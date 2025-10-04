from fastapi import FastAPI, Query
from app.retriever import retrieve_answer

app = FastAPI(title="RAG Mini with FastAPI")

@app.get("/")
def home():
    return {"message": "RAG Mini API is running!"}


@app.get("/ask")
def ask(q: str = Query(..., description="Your question")):
    answer = retrieve_answer(q)
    return {"query": q, "answer": answer}
