import os
import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
DOCS_PATH = os.path.join(DATA_DIR, "docs.npy")


def retrieve_answer(query: str):
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("FAISS index not found. Run embeddings.py first to generate it.")


    index = faiss.read_index(INDEX_PATH)
    filenames = np.load(DOCS_PATH)

    q_embed = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    q_vec = np.array([q_embed]).astype("float32")

    D, I = index.search(q_vec, 1)
    match_file = filenames[I[0][0]]

    with open(os.path.join(DATA_DIR, match_file), "r", encoding="utf-8") as f:
        context = f.read()

    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer briefly in English:"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=120,
    )

    answer = response.choices[0].message.content.strip()
    return f"📘 Source: {match_file}\n\n💬 {answer}"
