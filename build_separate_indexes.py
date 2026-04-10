"""
Build 3 separate FAISS indexes:
  1. Internal Policy (Charles Schwab Internal Policies)
  2. External Policy (FFIEC/FinCEN/BSA manuals)
  3. SAR Guidelines (SAR narrative filing guides)
"""
import os
import re
import shutil
from typing import Any, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR      = os.path.dirname(os.path.abspath(__file__))
POLICIES_DIR = os.path.join(APP_DIR, "Policies")
SAR_DIR      = os.path.join(APP_DIR, "SAR")
INDEX_DIR    = os.path.join(APP_DIR, "Data", "faiss_indexes")

def _is_internal_policy(filename: str) -> bool:
    return "internal policies" in filename.lower()

def _load_doc(path: str) -> List[Document]:
    """Load PDF or RTF document."""
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    elif path.lower().endswith(".rtf"):
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            # Strip RTF formatting
            text = re.sub(r'\\[a-z]+\d*\s?', ' ', text)
            text = re.sub(r'[{}]', '', text)
            text = re.sub(r'\\\*?\\\w+', '', text)
            text = re.sub(r'\\\d+', '', text)
            text = ' '.join(text.split())
            return [Document(page_content=text, metadata={"source": path, "page": 1})]
        except Exception as e:
            print(f"  ⚠️ Failed to load {path}: {e}")
            return []
    return []

def build_index(name: str, files: List[str], embed_model: str = "nomic-embed-text",
                base_url: str = "http://localhost:11434") -> Any:
    """Build and save a FAISS index for given files."""
    print(f"\n📦 Building {name} index ({len(files)} files)...")
    emb = OllamaEmbeddings(model=embed_model, base_url=base_url)
    
    docs: List[Document] = []
    for p in files:
        try:
            loaded = _load_doc(p)
            docs.extend(loaded)
            print(f"  ✓ {os.path.basename(p)} ({len(loaded)} pages)")
        except Exception as e:
            print(f"  ⚠️ {os.path.basename(p)} failed: {e}")
    
    if not docs:
        print(f"  ⚠️ No documents loaded for {name}")
        return None
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    
    vs = FAISS.from_documents(chunks, emb)
    save_path = os.path.join(INDEX_DIR, name)
    os.makedirs(save_path, exist_ok=True)
    vs.save_local(save_path)
    print(f"  ✅ Saved to {save_path} ({len(chunks)} chunks)")
    return vs

def main():
    print("🔧 Building Separate FAISS Indexes")
    print("=" * 50)
    
    # Clean up old indexes
    if os.path.exists(INDEX_DIR):
        shutil.rmtree(INDEX_DIR)
    os.makedirs(INDEX_DIR, exist_ok=True)
    
    # Categorize files in Policies folder
    internal_files = []
    external_files = []
    
    if os.path.isdir(POLICIES_DIR):
        for f in os.listdir(POLICIES_DIR):
            path = os.path.join(POLICIES_DIR, f)
            if f.lower().endswith((".pdf", ".rtf")):
                if _is_internal_policy(f):
                    internal_files.append(path)
                else:
                    external_files.append(path)
    
    # SAR files
    sar_files = []
    if os.path.isdir(SAR_DIR):
        for f in os.listdir(SAR_DIR):
            path = os.path.join(SAR_DIR, f)
            if f.lower().endswith(".pdf"):
                sar_files.append(path)
    
    print(f"\n📁 Found:")
    print(f"   Internal:  {[os.path.basename(f) for f in internal_files]}")
    print(f"   External:  {[os.path.basename(f) for f in external_files]}")
    print(f"   SAR:       {[os.path.basename(f) for f in sar_files]}")
    
    # Build 3 indexes
    build_index("internal_policy", internal_files)
    build_index("external_policy", external_files)
    build_index("sar_guidelines", sar_files)
    
    print("\n" + "=" * 50)
    print("✅ All indexes built successfully!")
    print(f"📂 Location: {INDEX_DIR}")

if __name__ == "__main__":
    main()
