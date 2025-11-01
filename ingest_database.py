# ingest_database.py
# Compatible with:
# langchain==0.3.x, langchain-chroma==0.2.3, chromadb==0.6.3, langchain-openai==0.3.x

import os
import hashlib
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma

# Optional but recommended: token-aware chunking
import tiktoken

# ---------------------------
# Config
# ---------------------------
load_dotenv()  # expects OPENAI_API_KEY in environment
DATA_PATH = os.environ.get("DATA_PATH", "data")
CHROMA_PATH = os.environ.get("CHROMA_PATH", "chroma_db")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "example_collection")

# ---------------------------
# Embeddings
# ---------------------------
embeddings_model = OpenAIEmbeddings(
    model="text-embedding-3-large",
    chunk_size=256,  # batch size for embedding requests
)

# ---------------------------
# Vector store (auto-persist)
# ---------------------------
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,  # enables persistence automatically
)

# ---------------------------
# Load PDFs (one Document per PAGE is normal)
# ---------------------------
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()
print(f"Loaded {len(raw_documents)} docs (docs ~= pages).")

if not raw_documents:
    raise SystemExit(f"No PDFs found under: {DATA_PATH}")

# ---------------------------
# Token-aware splitter
# ---------------------------
enc = tiktoken.get_encoding("cl100k_base")

def token_len(s: str) -> int:
    return len(enc.encode(s))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,       # ~700–1200 tokens is a solid default for embeddings
    chunk_overlap=150,    # small overlap to preserve context across chunks
    length_function=token_len,
    is_separator_regex=False,
)

chunks = text_splitter.split_documents(raw_documents)
print(f"Created {len(chunks)} chunks.")

# ---------------------------
# Deterministic IDs (avoid duplicates on re-runs)
# ---------------------------
def make_id(doc) -> str:
    basis = (doc.page_content or "") + str(doc.metadata.get("source")) + str(doc.metadata.get("page"))
    return hashlib.md5(basis.encode("utf-8")).hexdigest()

ids = [make_id(d) for d in chunks]

# Normalize metadata (handy for debugging/retrieval UI)
for i, d in enumerate(chunks):
    d.metadata = {
        "source": d.metadata.get("source"),
        "page": d.metadata.get("page"),
        "chunk": i,
    }

# ---------------------------
# Upsert into Chroma
# ---------------------------
vector_store.add_documents(documents=chunks, ids=ids)

# No vector_store.persist() needed with your versions.
# If you want a cross-version guard, uncomment below:
# try:
#     vector_store.persist()
# except AttributeError:
#     pass

# ---------------------------
# Sanity check
# ---------------------------
# Count vectors; private attr but useful for quick confirmation.
try:
    count = vector_store._collection.count()
    print(f"Vector count in collection '{COLLECTION_NAME}': {count}")
except Exception:
    print("Ingest complete. (Count unavailable)")

print("Done.")
