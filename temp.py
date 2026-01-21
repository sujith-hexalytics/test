from dotenv import load_dotenv
import os
import chromadb
import hashlib
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct

from openai import AzureOpenAI

# =============================
# LOAD ENV
# =============================

load_dotenv()

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

if not all([
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT
]):
    raise RuntimeError("Azure OpenAI env vars missing")

# =============================
# CONFIG
# =============================

# ---- ChromaDB ----
PERSIST_DIR = "/home/ubuntu/workspace/fulton_context_based/school_building_assist/Backend/chroma_fca_rag"
CHROMA_COLLECTION = "fca_reports"
SCHOOL_NAME = "Taylor Road Middle School"

# ---- Qdrant (LOCAL MODE) ----
QDRANT_PATH = "/home/ubuntu/workspace/qdrant_data_test"
QDRANT_COLLECTION = "fca_reports_tr_middle_school"

# ---- Embedding size ----
EMBED_DIM = 1536  # text-embedding-3-small

# =============================
# CLIENTS
# =============================

azure_client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=AZURE_OPENAI_API_VERSION,
)

chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
chroma_col = chroma_client.get_collection(name=CHROMA_COLLECTION)

# 🔑 Local filesystem Qdrant
qdrant = QdrantClient(path=QDRANT_PATH)

# =============================
# HELPERS
# =============================

def sha1_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Azure OpenAI embeddings
    """
    response = azure_client.embeddings.create(
        model=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,  # DEPLOYMENT NAME
        input=texts
    )
    return [item.embedding for item in response.data]

# =============================
# MAIN MIGRATION
# =============================

def migrate_chroma_to_qdrant():
    print("🔍 Fetching chunks from ChromaDB...")

    res = chroma_col.get(
        where={"school": {"$eq": SCHOOL_NAME}},
        include=["documents", "metadatas"]
    )

    docs = res.get("documents", [])
    metas = res.get("metadatas", [])

    if not docs:
        print("⚠️ No chunks found. Aborting.")
        return

    print(f"✅ Found {len(docs)} chunks")

    # =============================
    # Ensure Qdrant collection
    # =============================

    if not qdrant.collection_exists(QDRANT_COLLECTION):
        print("📦 Creating Qdrant collection...")
        qdrant.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(
                size=EMBED_DIM,
                distance=Distance.COSINE
            )
        )

    # =============================
    # Embed
    # =============================

    print("🧠 Generating Azure OpenAI embeddings...")
    embeddings = embed_texts(docs)

    # =============================
    # Prepare points
    # =============================

    points: List[PointStruct] = []

    for i, (doc, meta, vec) in enumerate(zip(docs, metas, embeddings)):
        point_id = sha1_id(f"{SCHOOL_NAME}-{meta.get('page','')}-{i}")

        payload = {
            **meta,
            "school": SCHOOL_NAME,
            "text": doc
        }

        points.append(
            PointStruct(
                id=point_id,
                vector=vec,
                payload=payload
            )
        )

    # =============================
    # Upsert
    # =============================

    print("📤 Uploading to Qdrant...")
    qdrant.upsert(
        collection_name=QDRANT_COLLECTION,
        points=points
    )

    print("\n✅ MIGRATION COMPLETE")
    print(f"   Chunks migrated : {len(points)}")
    print(f"   Qdrant path     : {QDRANT_PATH}")
    print(f"   Collection     : {QDRANT_COLLECTION}")

# =============================
# ENTRY POINT
# =============================

if __name__ == "__main__":
    migrate_chroma_to_qdrant()
