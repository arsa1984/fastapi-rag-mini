import os
import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

DATA_DIR = "data"
INDEX_PATH = os.path.join(DATA_DIR, "index.faiss")
DOCS_PATH = os.path.join(DATA_DIR, "docs.npy")


def create_embeddings():
    """
    Reads all text files from the data directory,
    generates OpenAI embeddings for each file,
    and stores them in a FAISS index for retrieval.
    """

    texts = []
    filenames = []

    # 1️⃣ Read all .txt files in the data directory
    for file in os.listdir(DATA_DIR):
        if file.endswith(".txt"):
            path = os.path.join(DATA_DIR, file)
            with open(path, "r", encoding="utf-8") as f:
                texts.append(f.read())
                filenames.append(file)

    if not texts:
        print("⚠️ No text files found in the 'data' directory.")
        return

    # 2️⃣ Create embeddings using OpenAI
    print(f"🔹 Creating embeddings for {len(texts)} files...")
    embeddings = []
    for txt in texts:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=txt[:8000]  # limit input length to avoid token overflow
        )
        vector = response.data[0].embedding
        embeddings.append(vector)

    vectors = np.array(embeddings).astype("float32")

    # 3️⃣ Build FAISS index
    print("🔹 Building FAISS index...")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, INDEX_PATH)
    np.save(DOCS_PATH, np.array(filenames))

    print(f"✅ Embeddings created and saved at '{INDEX_PATH}'.")
    print(f"📂 Processed files: {filenames}")


if __name__ == "__main__":
    create_embeddings()
