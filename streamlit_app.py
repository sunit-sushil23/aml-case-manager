"""
AI-Powered AML Case Manager — Single Pane of Glass MVP
"""
import io
import os
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Paths ──────────────────────────────────────────────────────
APP_DIR      = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(APP_DIR, "output")
POLICIES_DIR = os.path.join(APP_DIR, "Policies")
SAR_DIR      = os.path.join(APP_DIR, "SAR")
FAISS_DIR    = os.path.join(APP_DIR, "Data", "faiss_indexes")  # 3 separate indexes
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# INDEX CONTAINERS (3 separate FAISS indexes)
# ══════════════════════════════════════════════════════════════
INDEX_CONTAINERS = {
    "internal": os.path.join(FAISS_DIR, "internal_policy"),
    "external": os.path.join(FAISS_DIR, "external_policy"),
    "sar":      os.path.join(FAISS_DIR, "sar_guidelines"),
}

NAVY   = "#003366"
WHITE  = "#FFFFFF"
SLATE  = "#F4F4F4"
ACCENT = "#0066CC"
PAGE_SIZE = 25

# ── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title="AML Case Manager",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
  [data-testid="stAppViewContainer"] {{ background: {SLATE}; }}
  .main-header {{
    background: {NAVY};
    color: {WHITE};
    padding: 1rem 1.5rem;
    border-radius: 8px;
    margin-bottom: 1.2rem;
  }}
  .main-header h1 {{ margin: 0; font-size: 1.6rem; color: {WHITE}; }}
  .main-header p  {{ margin: 0.2rem 0 0; font-size: 0.85rem; color: #AAC4FF; }}
  .section-hdr {{
    background: {WHITE};
    border-left: 4px solid {NAVY};
    padding: 0.45rem 0.9rem;
    font-weight: 600;
    font-size: 0.95rem;
    margin: 1.2rem 0 0.5rem;
    border-radius: 0 6px 6px 0;
    color: {NAVY};
  }}
  .risk-card {{
    background: {WHITE};
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
    border: 2px solid #E0E0E0;
  }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_transactions(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip() for c in df.columns]
    df["Money Laundering Risk Score"] = pd.to_numeric(
        df.get("Money Laundering Risk Score", 0), errors="coerce"
    ).fillna(0).astype(int)
    df["Amount (USD)"] = pd.to_numeric(
        df.get("Amount (USD)", 0), errors="coerce"
    ).fillna(0)
    df["Shell Companies Involved"] = pd.to_numeric(
        df.get("Shell Companies Involved", 0), errors="coerce"
    ).fillna(0).astype(int)
    df["Reported by Authority"] = pd.to_numeric(
        df.get("Reported by Authority", 0), errors="coerce"
    ).fillna(0).astype(int)
    return df


@st.cache_data(show_spinner=False)
def load_profiles(raw: bytes) -> pd.DataFrame:
    cp = pd.read_csv(io.BytesIO(raw))
    cp.columns = [c.strip() for c in cp.columns]
    return cp


# ══════════════════════════════════════════════════════════════
# RAG / VECTORSTORE
# ══════════════════════════════════════════════════════════════
def _list_docs(*folders: str) -> List[str]:
    """List PDF and RTF files from folders."""
    paths = []
    for folder in folders:
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".pdf", ".rtf")):
                    paths.append(os.path.join(folder, f))
    return paths


def _is_internal_policy(filename: str) -> bool:
    """Check if file is the internal policy document."""
    return "internal policies" in filename.lower()


def _load_doc(path: str) -> List[Any]:
    """Load PDF or RTF document."""
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    elif path.lower().endswith(".rtf"):
        # Read RTF as text (strip RTF formatting crudely)
        import re
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            # Crude RTF stripping: remove RTF control words
            text = re.sub(r'\\[a-z]+\d*\s?', ' ', text)
            text = re.sub(r'[{}]', '', text)
            text = re.sub(r'\\\*?\\\w+', '', text)  # Remove \*\xxx commands
            text = re.sub(r'\\\d+', '', text)  # Remove octal escapes
            text = ' '.join(text.split())  # Normalize whitespace
            from langchain_core.documents import Document
            return [Document(page_content=text, metadata={"source": path, "page": 1})]
        except Exception:
            return []
    return []


@st.cache_resource(show_spinner=False)
def load_indexes(embed_model: str = "nomic-embed-text",
                 base_url: str = "http://localhost:11434") -> Dict[str, Any]:
    """Load 3 separate FAISS indexes: internal, external, sar."""
    emb = OllamaEmbeddings(model=embed_model, base_url=base_url)
    indexes = {}
    for name, path in INDEX_CONTAINERS.items():
        idx_file = os.path.join(path, "index.faiss")
        if os.path.exists(idx_file):
            indexes[name] = FAISS.load_local(
                path, emb, allow_dangerous_deserialization=True
            )
        else:
            indexes[name] = None
    return indexes


def rag_retrieve_from(indexes: Dict[str, Any], container: str,
                      query: str, k: int = 3) -> List[Dict]:
    """Retrieve from a specific container (internal/external/sar)."""
    vs = indexes.get(container)
    if vs is None:
        return []
    try:
        results = vs.similarity_search_with_score(query, k=k)
        out = []
        for doc, score in results:
            src = doc.metadata.get("source", "")
            folder_map = {
                "internal": "Internal Policy",
                "external": "External Policy",
                "sar": "SAR Guidelines",
            }
            out.append({
                "source": os.path.basename(src),
                "folder": folder_map.get(container, container),
                "page":   doc.metadata.get("page", "?"),
                "snippet": doc.page_content[:220],
                "score":  round(float(score), 3),
            })
        return out
    except Exception:
        return []


def _rag_ctx_container(indexes: Dict[str, Any], container: str,
                        query: str, k: int = 3) -> Tuple[str, List[Dict]]:
    """Get RAG context and hits from a specific container."""
    hits = rag_retrieve_from(indexes, container, query, k=k)
    ctx = "\n".join(
        f"[{h['source']} p.{h['page']}] {h['snippet']}" for h in hits
    ) or f"No {container} documents indexed."
    return ctx, hits


# ══════════════════════════════════════════════════════════════
# LLM HELPERS
# ══════════════════════════════════════════════════════════════
_LLM_COLS = [
    "Transaction ID", "Amount (USD)", "Transaction Type",
    "Money Laundering Risk Score", "Shell Companies Involved",
    "Tax Haven Country", "Destination Country",
]

def _ctx(tx_rows: pd.DataFrame, n: int = 3) -> str:
    cols = [c for c in _LLM_COLS if c in tx_rows.columns]
    top = tx_rows.nlargest(n, "Money Laundering Risk Score")[cols]
    return top.to_string(index=False)


def call_llm_fast(system: str, user: str,
                  model: str = "gemma3:4b",
                  base_url: str = "http://localhost:11434",
                  max_tokens: int = 200) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage
    try:
        llm = ChatOllama(
            model=model, base_url=base_url, temperature=0.2,
            model_kwargs={"num_predict": max_tokens}
        )
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return str(getattr(resp, "content", resp)).strip()
    except Exception as e:
        return f"⚠️ LLM error: {e}"


def _ctx_one(tx_rows: pd.DataFrame) -> str:
    """Return only the single highest-risk transaction (minimal for speed)."""
    cols = [c for c in _LLM_COLS if c in tx_rows.columns]
    top = tx_rows.nlargest(1, "Money Laundering Risk Score")[cols]
    return top.to_string(index=False)


def run_forensic_fast(tx_rows: pd.DataFrame, model: str, base_url: str) -> str:
    """Ultra-fast forensic analysis - single row, 100 token limit."""
    system = ("Forensic investigator. Identify 1 pattern: Structuring, Layering, "
              "or Integration. One sentence each for: Pattern, Evidence, Conclusion.")
    user = f"Tx:\n{_ctx_one(tx_rows)}"
    return call_llm_fast(system, user, model, base_url, max_tokens=120)


def _sys_reasoning() -> str:
    return ("You are a Forensic AML Investigator. Identify criminal patterns "
            "(Structuring, Layering, Integration) in the transactions. "
            "Be concise and technical. Max 200 words.")

def _sys_policy() -> str:
    return ("You are a Compliance Officer. Using the policy excerpts, identify "
            "the specific rule violation (e.g., JURIS-X, KYC-PROFILE-ANOMALY). "
            "Cite page numbers. Max 200 words.")

def _sys_story() -> str:
    return ("You are a Behavioral Profiler. In 3 short paragraphs explain the "
            "Identity-Behavior Gap: who the customer is, what they did, and why "
            "it is suspicious given their KYC profile.")

def _sys_sar() -> str:
    return ("You are a SAR Writing Expert. Draft a formal SAR Narrative using "
            "5W+1H (Who/What/Where/When/Why/How). Cite FinCEN references. "
            "Keep it under 400 words.")




# ══════════════════════════════════════════════════════════════
# ALERT GROUPING
# ══════════════════════════════════════════════════════════════
def compute_alerts(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("Person Involved").agg(
        Transactions=("Transaction ID", "count"),
        Avg_Risk=("Money Laundering Risk Score", "mean"),
        Max_Risk=("Money Laundering Risk Score", "max"),
        Total_USD=("Amount (USD)", "sum"),
        Shell_Cos=("Shell Companies Involved", "sum"),
        Tax_Havens=("Tax Haven Country",
                    lambda x: (x.notna() & (x != "None") & (x != "")).sum()),
        Reported=("Reported by Authority", "sum"),
    ).reset_index()
    grp["Avg_Risk"]  = grp["Avg_Risk"].round(1)
    grp["Total_USD"] = grp["Total_USD"].round(0).astype(int)

    def pattern(r: pd.Series) -> str:
        if r["Shell_Cos"] > 0 and r["Tax_Havens"] > 0:
            return "🔴 Layering + Tax Haven"
        if r["Shell_Cos"] > 0:
            return "🔴 Shell Entity"
        if r["Transactions"] >= 4:
            return "🟡 High Velocity"
        if r["Tax_Havens"] > 0:
            return "🟡 Tax Haven Exposure"
        return "🟢 Elevated Risk"

    grp["Pattern"] = grp.apply(pattern, axis=1)
    return grp.sort_values("Max_Risk", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# EXPORT
# ══════════════════════════════════════════════════════════════
def save_sar(entity_id: str, text: str) -> str:
    date_str = datetime.now().strftime("%Y%m%d")
    fname = f"SAR_Draft_{entity_id}_{date_str}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(f"SAR NARRATIVE\nEntity: {entity_id}\n")
        f.write(f"Generated: {datetime.utcnow().isoformat()} UTC\n")
        f.write("=" * 65 + "\n\n")
        f.write(text)
    return fpath


# ══════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════
def main() -> None:

    # Header
    st.markdown("""
    <div class="main-header">
      <h1>🏦 AML Case Manager</h1>
      <p>AI-Powered Suspicious Activity Detection &amp; SAR Drafting &nbsp;|&nbsp;
         Ollama qwen2.5:7b &nbsp;+&nbsp; FAISS RAG</p>
    </div>""", unsafe_allow_html=True)

    # Session state defaults
    for k, v in [("analyzed", False), ("risk_filter", "All"),
                 ("page", 0), ("selected_alert", None)]:
        st.session_state.setdefault(k, v)

    # ── Sidebar ────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏦 AML Case Manager")
        st.markdown("---")

        st.subheader("📂 Data Upload")
        tx_file = st.file_uploader("Transactions CSV", type="csv", key="tx_up",
                                   help="black_money_transactions.csv")
        cp_file = st.file_uploader("Customer Profiles CSV", type="csv", key="cp_up",
                                   help="customer_profiles.csv")

        st.markdown("---")
        _ready = tx_file is not None
        if st.button("🔍 Analyze", type="primary", disabled=not _ready,
                     use_container_width=True):
            st.session_state.update({
                "analyzed": True, "risk_filter": "All",
                "page": 0, "selected_alert": None,
            })
            for k in ("reason_result", "rag_result", "story_result",
                      "sar_draft", "sar_hits"):
                st.session_state.pop(k, None)
            st.rerun()
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.update({
                "analyzed": False, "risk_filter": "All",
                "page": 0, "selected_alert": None,
            })
            st.rerun()
        if not _ready:
            st.caption("Upload transactions CSV to enable.")

        st.markdown("---")
        st.subheader("⚙️ Settings")
        ollama_url  = st.text_input("Ollama Base URL", value="http://localhost:11434")
        llm_model   = st.text_input("LLM Model",       value="gemma3:4b")
        embed_model = st.text_input("Embed Model",      value="nomic-embed-text")
        top_k       = st.slider("RAG Top-K", 2, 8, 5)

        st.markdown("---")
        # Check 3 separate indexes
        idx_status = []
        for name in ["internal", "external", "sar"]:
            path = INDEX_CONTAINERS[name]
            ok = os.path.exists(os.path.join(path, "index.faiss"))
            idx_status.append(f"{'✅' if ok else '❌'} {name}")
        if all("✅" in s for s in idx_status):
            st.success("Indexes ready: " + ", ".join(idx_status))
        else:
            st.warning("Indexes: " + ", ".join(idx_status))
        if st.button("🔄 Rebuild Indexes", use_container_width=True):
            import subprocess
            subprocess.run(["python3", "build_separate_indexes.py"], cwd=APP_DIR)
            load_indexes.clear()
            st.rerun()

        st.markdown("---")
        st.caption("© AML Case Manager MVP · Confidential")

    # ── Guards ─────────────────────────────────────────────────
    if tx_file is None:
        st.info("👈 **Step 1:** Upload `black_money_transactions.csv` in the sidebar.")
        return
    if not st.session_state["analyzed"]:
        st.success(f"✅ File ready: `{tx_file.name}` — click **🔍 Analyze** to proceed.")
        return

    # ── Load data ──────────────────────────────────────────────
    df = load_transactions(tx_file.read())
    cp: Optional[pd.DataFrame] = (
        load_profiles(cp_file.read()) if cp_file is not None else None
    )

    # Load 3 separate indexes
    indexes: Dict[str, Any] = {}
    try:
        indexes = load_indexes(embed_model, ollama_url)
    except Exception:
        pass

    # ── Risk metric cards ──────────────────────────────────────
    n_high = int((df["Money Laundering Risk Score"] >= 7).sum())
    n_med  = int(((df["Money Laundering Risk Score"] >= 4) &
                  (df["Money Laundering Risk Score"] < 7)).sum())
    n_low  = int((df["Money Laundering Risk Score"] < 4).sum())
    rf     = st.session_state["risk_filter"]

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        if st.button(f"🔴 **High Risk**\n### {n_high:,}\nScore 7–10",
                     use_container_width=True,
                     type="primary" if rf == "High" else "secondary"):
            st.session_state.update({"risk_filter": "High", "page": 0, "selected_alert": None})
            st.rerun()
    with c2:
        if st.button(f"🟡 **Medium Risk**\n### {n_med:,}\nScore 4–6",
                     use_container_width=True,
                     type="primary" if rf == "Medium" else "secondary"):
            st.session_state.update({"risk_filter": "Medium", "page": 0, "selected_alert": None})
            st.rerun()
    with c3:
        if st.button(f"🟢 **Low Risk**\n### {n_low:,}\nScore ≤ 3",
                     use_container_width=True,
                     type="primary" if rf == "Low" else "secondary"):
            st.session_state.update({"risk_filter": "Low", "page": 0, "selected_alert": None})
            st.rerun()
    with c4:
        if st.button("📋 **All Transactions**\n### —\nShow All",
                     use_container_width=True,
                     type="primary" if rf == "All" else "secondary"):
            st.session_state.update({"risk_filter": "All", "page": 0, "selected_alert": None})
            st.rerun()

    # ── Filter & paginate transactions ─────────────────────────
    if rf == "High":
        df_view = df[df["Money Laundering Risk Score"] >= 7]
    elif rf == "Medium":
        df_view = df[(df["Money Laundering Risk Score"] >= 4) &
                     (df["Money Laundering Risk Score"] < 7)]
    elif rf == "Low":
        df_view = df[df["Money Laundering Risk Score"] < 4]
    else:
        df_view = df

    df_view = df_view.sort_values(
        "Money Laundering Risk Score", ascending=False
    ).reset_index(drop=True)

    total   = len(df_view)
    page    = min(st.session_state["page"], max(0, (total - 1) // PAGE_SIZE))
    st.session_state["page"] = page
    start   = page * PAGE_SIZE
    page_df = df_view.iloc[start: start + PAGE_SIZE]
    n_pages = max(1, (total - 1) // PAGE_SIZE + 1)

    st.markdown(
        f'<div class="section-hdr">📋 Transactions — '
        f'{rf} ({total:,} records) &nbsp;|&nbsp; Page {page + 1} / {n_pages}</div>',
        unsafe_allow_html=True,
    )

    nav_l, nav_r = st.columns([1, 9])
    with nav_l:
        pc, nc = st.columns(2)
        if pc.button("◀", disabled=page == 0, key="prev"):
            st.session_state["page"] -= 1
            st.rerun()
        if nc.button("▶", disabled=page >= n_pages - 1, key="nxt"):
            st.session_state["page"] += 1
            st.rerun()

    DISPLAY_COLS = [
        "Transaction ID", "Person Involved", "Amount (USD)", "Transaction Type",
        "Country", "Destination Country", "Money Laundering Risk Score",
        "Shell Companies Involved", "Tax Haven Country", "Reported by Authority",
    ]
    st.dataframe(
        page_df[[c for c in DISPLAY_COLS if c in page_df.columns]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Money Laundering Risk Score": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=10, format="%d"
            )
        },
    )

    # ── Alert Queue ────────────────────────────────────────────
    st.markdown(
        '<div class="section-hdr">🚨 Alert Queue — Grouped by Entity</div>',
        unsafe_allow_html=True,
    )

    alerts_df = compute_alerts(df_view)
    evt = st.dataframe(
        alerts_df.rename(columns={
            "Person Involved": "Entity",
            "Transactions":    "# Txns",
            "Avg_Risk":        "Avg Risk",
            "Max_Risk":        "Max Risk",
            "Total_USD":       "Total (USD)",
            "Shell_Cos":       "Shell Cos",
            "Tax_Havens":      "Tax Havens",
            "Reported":        "Reported",
            "Pattern":         "Pattern",
        }),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="alert_tbl",
        column_config={
            "Max Risk": st.column_config.ProgressColumn(
                "Max Risk", min_value=0, max_value=10, format="%d"
            )
        },
    )

    sel = evt.selection.rows if evt.selection.rows else []
    if sel:
        entity_id = alerts_df.iloc[sel[0]]["Person Involved"]
        if st.session_state.get("selected_alert") != entity_id:
            st.session_state["selected_alert"] = entity_id
            for k in ("reason_result", "rag_result", "story_result",
                      "sar_draft", "sar_hits"):
                st.session_state.pop(k, None)
            st.rerun()

    # ── Case Workspace ─────────────────────────────────────────
    entity_id = st.session_state.get("selected_alert")
    if not entity_id:
        st.caption("👆 Click any alert row above to open the case workspace.")
        return

    tx_rows = df[df["Person Involved"] == entity_id].copy()

    profile: Optional[pd.Series] = None
    if cp is not None and "Customer_ID" in cp.columns:
        m = cp[cp["Customer_ID"] == entity_id]
        if not m.empty:
            profile = m.iloc[0]

    st.markdown(
        f'<div class="section-hdr">🔍 Case Workspace — {entity_id}'
        f' &nbsp;|&nbsp; {len(tx_rows)} transaction(s)</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🧠 Smart Reasoning",
        "📚 Policy RAG",
        "👤 Behavioral Story",
        "📝 SAR Drafting",
    ])

    # ── TAB 1: Smart Reasoning ─────────────────────────────────
    with tab1:
        st.subheader("🧠 Forensic Pattern Analysis")
        st.dataframe(
            tx_rows[[c for c in _LLM_COLS if c in tx_rows.columns]],
            use_container_width=True, hide_index=True,
        )
        if st.button("▶ Run Forensic Analysis (FAST)", key="btn_reason"):
            with st.spinner("Analyzing (1 tx, ~5–10s)…"):
                result = run_forensic_fast(tx_rows, llm_model, ollama_url)
            st.markdown("**Forensic Finding:**")
            st.markdown(result)
            st.session_state["reason_result"] = result
        elif "reason_result" in st.session_state:
            st.markdown("**Forensic Finding:**")
            st.markdown(st.session_state["reason_result"])

    # ── TAB 2: Policy RAG ─────────────────────────────────────
    with tab2:
        st.subheader("📚 Policy Cross-Reference")
        if not indexes.get("internal") and not indexes.get("external"):
            st.error("No policy indexes found. Run `python3 build_separate_indexes.py` first.")
        else:
            if st.button("▶ Run Policy RAG", key="btn_rag"):
                query = f"AML violation {tx_rows['Transaction Type'].iloc[0]}"
                # Retrieve from both internal and external containers
                ctx_int, hits_int = _rag_ctx_container(indexes, "internal", query, 2)
                ctx_ext, hits_ext = _rag_ctx_container(indexes, "external", query, 2)
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**🏗️ Internal Policy**")
                    for h in hits_int:
                        with st.expander(f"📄 {h['source']} — p.{h['page']}"):
                            st.caption(h["snippet"])
                with col_b:
                    st.markdown("**📖 External Policy**")
                    for h in hits_ext:
                        with st.expander(f"📄 {h['source']} — p.{h['page']}"):
                            st.caption(h["snippet"])
                st.markdown("**AI Compliance Analysis:**")
                with st.spinner("Analyzing (~5–10s)…"):
                    combined_ctx = f"[INTERNAL]\n{ctx_int}\n\n[EXTERNAL]\n{ctx_ext}"
                    analysis = call_llm_fast(
                        "Compliance officer. Cite 1 internal rule + 1 external rule.",
                        f"Context:\n{combined_ctx}\n\nTx:\n{_ctx_one(tx_rows)}",
                        llm_model, ollama_url, max_tokens=120
                    )
                st.markdown(analysis)
                st.session_state["rag_result"] = (analysis, hits_int + hits_ext)
            elif "rag_result" in st.session_state:
                analysis, hits = st.session_state["rag_result"]
                int_hits = [h for h in hits if h["folder"] == "Internal Policy"]
                ext_hits = [h for h in hits if h["folder"] == "External Policy"]
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**🏗️ Internal Policy**")
                    for h in int_hits:
                        with st.expander(f"📄 {h['source']} — p.{h['page']}"):
                            st.caption(h["snippet"])
                with col_b:
                    st.markdown("**📖 External Policy**")
                    for h in ext_hits:
                        with st.expander(f"📄 {h['source']} — p.{h['page']}"):
                            st.caption(h["snippet"])
                st.markdown("**AI Compliance Analysis:**")
                st.markdown(analysis)

    # ── TAB 3: Behavioral Storytelling ────────────────────────
    with tab3:
        st.subheader("👤 Identity-Behavior Gap Analysis")
        if profile is not None:
            st.info(
                f"**{profile.get('Name', '?')}** &nbsp;|&nbsp; "
                f"{profile.get('Occupation', '?')} &nbsp;|&nbsp; "
                f"${int(profile.get('Expected_Monthly_Income', 0)):,}/mo &nbsp;|&nbsp; "
                f"Risk: {profile.get('Base_Risk_Rating', '?')} &nbsp;|&nbsp; "
                f"🌍 {profile.get('Home_Country', '?')}"
            )
        else:
            st.warning("⚠️ No customer profile matched for this entity.")

        if st.button("▶ Generate Behavioral Story (FAST)", key="btn_story"):
            prof_text = (
                f"Name:{profile.get('Name','?')} Occ:{profile.get('Occupation','?')} "
                f"Income:${int(profile.get('Expected_Monthly_Income',0)):,}/mo "
                f"Risk:{profile.get('Base_Risk_Rating','?')}"
            ) if profile is not None else "No KYC."
            with st.spinner("Analyzing (1 tx, ~5–10s)…"):
                story = call_llm_fast(
                    "Behavior profiler. Explain Identity-Behavior Gap in 2 sentences.",
                    f"KYC:{prof_text}\nTx:{_ctx_one(tx_rows)}",
                    llm_model, ollama_url, max_tokens=120
                )
            st.markdown(story)
            st.session_state["story_result"] = story
        elif "story_result" in st.session_state:
            st.markdown(st.session_state["story_result"])

    # ── TAB 4: SAR Drafting ───────────────────────────────────
    with tab4:
        st.subheader("📝 SAR Narrative Drafting")

        if not indexes.get("sar"):
            st.error("No SAR index found. Run `python3 build_separate_indexes.py` first.")
        else:
            if st.button("▶ Generate SAR Draft (ULTRA-FAST)", key="btn_sar"):
                # Use SAR container only
                ctx, sar_hits = _rag_ctx_container(indexes, "sar", f"SAR {entity_id}", 1)
                prof_text = (
                    f"{profile.get('Occupation','?')} "
                    f"${int(profile.get('Expected_Monthly_Income',0)):,}/mo"
                ) if profile is not None else "N/A"
                with st.spinner("Drafting (~3–8s)…"):
                    draft = call_llm_fast(
                        "SAR writer. 5W+1H format. Be concise.",
                        f"Guide:{ctx[:300]}\nEnt:{entity_id}\nKYC:{prof_text}\nTx:{_ctx_one(tx_rows)}",
                        llm_model, ollama_url, max_tokens=150
                    )
                st.session_state["sar_draft"] = draft
                st.session_state["sar_hits"]  = sar_hits
                st.rerun()

        draft_text = st.session_state.get("sar_draft", "")
        edited = st.text_area(
            "SAR Narrative (editable)",
            value=draft_text,
            height=420,
            key="sar_editor",
            placeholder="Click '▶ Generate SAR Draft' to populate this field…",
        )

        if edited:
            st.markdown("---")
            with st.expander("✅ Guidelines Followed", expanded=True):
                sar_hits = st.session_state.get("sar_hits", [])
                shown = 0
                for h in sar_hits:
                    if shown >= 3:
                        break
                    st.markdown(
                        f"**[{h['source']} — p.{h['page']}]** "
                        f"({h['folder']})  \n{h['snippet'][:200]}…"
                    )
                    shown += 1
                if not sar_hits:
                    st.caption("Run SAR Draft to populate guidelines.")

            date_str = datetime.now().strftime("%Y%m%d")
            fname    = f"SAR_Draft_{entity_id}_{date_str}.txt"
            col_s, col_d = st.columns(2)
            with col_s:
                if st.button("💾 Save to /output", use_container_width=True):
                    fpath = save_sar(entity_id, edited)
                    st.success(f"Saved: `{os.path.basename(fpath)}`")
            with col_d:
                st.download_button(
                    "⬇️ Download .txt",
                    data=edited,
                    file_name=fname,
                    mime="text/plain",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
