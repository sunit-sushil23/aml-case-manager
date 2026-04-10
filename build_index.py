"""
One-time script to build and persist the FAISS policy index.
Run: python3 build_index.py
"""
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR      = os.path.abspath(os.path.dirname(__file__))
POLICIES_DIR = os.path.join(APP_DIR, "Policies")
SAR_DIR      = os.path.join(APP_DIR, "SAR")
FAISS_DIR    = os.path.join(APP_DIR, "Data", "faiss_index")

pdfs = []
for folder in [POLICIES_DIR, SAR_DIR]:
    if os.path.isdir(folder):
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(".pdf"):
                pdfs.append(os.path.join(folder, f))

print(f"Found {len(pdfs)} PDFs:")
docs = []
for p in pdfs:
    try:
        loaded = PyPDFLoader(p).load()
        docs.extend(loaded)
        print(f"  ✅  {os.path.basename(p)}  —  {len(loaded)} pages")
    except Exception as e:
        print(f"  ❌  {os.path.basename(p)}: {e}")

print(f"\nTotal pages : {len(docs)}")
splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
chunks = splitter.split_documents(docs)
print(f"Chunks      : {len(chunks)}")

print("\nEmbedding via nomic-embed-text …")
emb = OllamaEmbeddings(model="nomic-embed-text", base_url="http://localhost:11434")
vs  = FAISS.from_documents(chunks, emb)

os.makedirs(FAISS_DIR, exist_ok=True)
vs.save_local(FAISS_DIR)
print(f"\n✅  Saved → {FAISS_DIR}")
print(f"   Files  : {os.listdir(FAISS_DIR)}")
