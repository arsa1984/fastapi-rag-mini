# 🧠 FastAPI RAG Mini

A lightweight **Retrieval-Augmented Generation (RAG)** demo using **FastAPI**, **OpenAI embeddings**, and **FAISS**, fully containerized with **Docker**.

---

## 🚀 Features

- 🔹 Uses **OpenAI `text-embedding-3-small`** for creating vector embeddings  
- 🔹 Stores document vectors with **FAISS (CPU)**  
- 🔹 Exposes a simple endpoint `/ask?q=...` for question answering  
- 🔹 Fully runs inside **Docker** — no local setup required  
- 🔹 Minimal, clean, and perfect as a portfolio project

---

## 🧩 Architecture

graph TD
A[Text files in data/] --> B[OpenAI Embedding]
B --> C[FAISS Index]
D[User Query] --> E[OpenAI Embedding]
E --> F[Search FAISS for nearest vector]
F --> G[Retrieve Context]
G --> H[Generate Answer with OpenAI Chat]





fastapi-rag-mini/
│
├── app/
│   ├── main.py          # FastAPI entrypoint (/ and /ask)
│   ├── embeddings.py    # Builds FAISS index from data/
│   └── retriever.py     # Retrieves context & generates answer
│
├── data/                # Sample .txt files + FAISS index
├── requirements.txt
├── Dockerfile
├── README.md
└── .env


📂 Project Structure

fastapi-rag-mini/
│
├── app/
│   ├── main.py          # FastAPI entrypoint (/ and /ask)
│   ├── embeddings.py    # Builds FAISS index from data/
│   └── retriever.py     # Retrieves context & generates answer
│
├── data/                # Sample .txt files + FAISS index
├── requirements.txt
├── Dockerfile
├── README.md
└── .env


🐳 Run with Docker

Build image
docker build -t rag-mini .


Generate embeddings

docker run --rm --env-file .env -v $(pwd):/app rag-mini python app/embeddings.py


Start API

docker run -p 8060:8060 --env-file .env rag-mini


Then visit:

👉 http://localhost:8060/docs
