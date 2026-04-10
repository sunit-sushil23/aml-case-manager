"""
AI-Powered AML Case Manager — Single Pane of Glass MVP
"""

import csv
import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Paths ─────────────────────────────────────────────────────
APP_DIR      = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR   = os.path.join(APP_DIR, "output")
POLICIES_DIR = os.path.join(APP_DIR, "Policies")
SAR_DIR      = os.path.join(APP_DIR, "SAR")
AUDIT_LOG     = os.path.join(OUTPUT_DIR, "audit_log.csv")
FAISS_DIR     = os.path.join(APP_DIR, "Data", "faiss_index")
os.makedirs(OUTPUT_DIR, exist_ok=True)

NAVY  = "#003087"
BLUE  = "#00A3E0"
SLATE = "#4A5568"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="AML Case Manager",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown(f"""
<style>
  .main-header {{
    background: linear-gradient(135deg, {NAVY} 0%, #005BAA 100%);
    color: white; padding: 1.2rem 2rem; border-radius: 10px; margin-bottom: 1.5rem;
  }}
  .main-header h1 {{ color: white; margin: 0; font-size: 1.55rem; }}
  .main-header p  {{ color: #BDD7EE; margin: 0.2rem 0 0; font-size: 0.88rem; }}

  .section-hdr {{
    color: {NAVY}; font-weight: 700; font-size: 1rem;
    border-bottom: 2px solid {BLUE}; padding-bottom: 4px; margin: 1rem 0 0.6rem;
  }}

  .badge {{
    display: inline-block; border-radius: 12px; padding: 3px 11px;
    font-size: 0.78rem; font-weight: 700; margin: 2px 3px; white-space: nowrap;
  }}
  .b-crit {{ background:#FEE2E2; color:#991B1B; }}
  .b-elev {{ background:#FEF3C7; color:#92400E; }}
  .b-low  {{ background:#D1FAE5; color:#065F46; }}
  .b-info {{ background:#E0F2FE; color:#075985; }}

  .check-ok {{ color:#059669; font-weight:700; text-align:center; }}
  .check-no {{ color:#9CA3AF; text-align:center; }}

  .story-box {{
    background:#EFF6FF; border-left:4px solid {BLUE};
    padding:1rem 1.2rem; border-radius:6px; font-style:italic; line-height:1.6;
  }}
  .citation {{
    background:#F8FAFC; border:1px solid #CBD5E1;
    border-radius:6px; padding:0.75rem; margin:0.4rem 0; font-size:0.84rem;
  }}
  .conf-bar-wrap {{
    background:#E2E8F0; border-radius:10px; height:14px; margin-top:8px;
  }}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# SENSOR CODE ENGINE
# ═══════════════════════════════════════════════════════════════
def get_sensor_codes(row: pd.Series) -> List[Dict[str, str]]:
    codes: List[Dict[str, str]] = []
    risk   = int(row.get("Money Laundering Risk Score", 0) or 0)
    shells = int(row.get("Shell Companies Involved", 0) or 0)
    rep    = bool(row.get("Reported by Authority", False))
    src    = str(row.get("Country", ""))
    dst    = str(row.get("Destination Country", ""))
    amount = float(row.get("Amount (USD)", 0) or 0)
    txtype = str(row.get("Transaction Type", ""))

    if risk >= 8:
        codes.append({"cls": "b-crit", "icon": "🔴",
            "label": f"CRITICAL — High-Velocity Risk Transfer  (Score {risk}/10)"})
    elif risk >= 5:
        codes.append({"cls": "b-elev", "icon": "🟡",
            "label": f"ELEVATED — Anomalous Activity Pattern  (Score {risk}/10)"})
    else:
        codes.append({"cls": "b-low", "icon": "🟢",
            "label": f"LOW — Routine Review  (Score {risk}/10)"})

    if shells > 0:
        codes.append({"cls": "b-crit", "icon": "⚠️",
            "label": f"LAYER DETECTION — Shell Entity Detected  ({shells} shell co.)"})
    if rep:
        codes.append({"cls": "b-crit", "icon": "🚨",
            "label": "AUTHORITY FLAG — Flagged by Regulatory Authority"})
    if src != dst:
        codes.append({"cls": "b-info", "icon": "🌐",
            "label": f"GEO RISK — Cross-Border Movement: {src} → {dst}"})
    if amount > 1_000_000:
        codes.append({"cls": "b-elev", "icon": "💰",
            "label": f"LARGE VALUE — High-Value Transfer: ${amount:,.0f}"})
    if "Offshore" in txtype:
        codes.append({"cls": "b-crit", "icon": "🏝️",
            "label": "OFFSHORE DETECTION — Offshore Transfer Mechanism Identified"})
    if "Crypto" in txtype:
        codes.append({"cls": "b-elev", "icon": "₿",
            "label": "CRYPTO RISK — Cryptocurrency Obfuscation Risk"})
    return codes


# ═══════════════════════════════════════════════════════════════
# DATA HELPERS
# ═══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_transactions(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip() for c in df.columns]
    df["Money Laundering Risk Score"] = (
        pd.to_numeric(df.get("Money Laundering Risk Score", 0), errors="coerce")
        .fillna(0).astype(int)
    )
    df["Shell Companies Involved"] = (
        pd.to_numeric(df.get("Shell Companies Involved", 0), errors="coerce")
        .fillna(0).astype(int)
    )
    df["Amount (USD)"] = (
        pd.to_numeric(df.get("Amount (USD)", 0), errors="coerce").fillna(0.0)
    )
    if "Reported by Authority" in df.columns:
        df["Reported by Authority"] = df["Reported by Authority"].astype(bool)
    return df.sort_values("Money Laundering Risk Score", ascending=False).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_profiles(raw: bytes) -> pd.DataFrame:
    cp = pd.read_csv(io.BytesIO(raw))
    cp.columns = [c.strip() for c in cp.columns]
    return cp


def build_display_df(df: pd.DataFrame) -> pd.DataFrame:
    want = [
        "Money Laundering Risk Score", "Transaction ID", "Amount (USD)",
        "Transaction Type", "Country", "Destination Country",
        "Tax Haven Country", "Industry", "Shell Companies Involved",
        "Reported by Authority",
    ]
    cols = [c for c in want if c in df.columns]
    out = df[cols].copy()
    out["Amount (USD)"] = out["Amount (USD)"].apply(lambda x: f"${x:,.0f}")
    out = out.rename(columns={
        "Money Laundering Risk Score": "Risk",
        "Shell Companies Involved": "Shell Cos",
    })
    return out


# ═══════════════════════════════════════════════════════════════
# RAG
# ═══════════════════════════════════════════════════════════════
def _list_pdfs(*folders: str) -> List[str]:
    paths: List[str] = []
    for folder in folders:
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith(".pdf"):
                    paths.append(os.path.join(folder, f))
    return paths


@st.cache_resource(show_spinner=False)
def build_vectorstore(embed_model: str, base_url: str = "http://localhost:11434") -> Optional[Any]:
    emb = OllamaEmbeddings(model=embed_model, base_url=base_url)
    idx_file = os.path.join(FAISS_DIR, "index.faiss")
    # ── Fast path: load persisted index from disk ────────────
    if os.path.exists(idx_file):
        return FAISS.load_local(FAISS_DIR, emb, allow_dangerous_deserialization=True)
    # ── Slow path: build once and save to disk ───────────────
    pdfs = _list_pdfs(POLICIES_DIR, SAR_DIR)
    if not pdfs:
        return None
    docs: List[Any] = []
    for p in pdfs:
        try:
            docs.extend(PyPDFLoader(p).load())
        except Exception:
            pass
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vs = FAISS.from_documents(chunks, emb)
    os.makedirs(FAISS_DIR, exist_ok=True)
    vs.save_local(FAISS_DIR)
    return vs


def retrieve_with_confidence(
    vs: Any, query: str, k: int = 5
) -> Tuple[List[Dict[str, Any]], float]:
    try:
        results = vs.similarity_search_with_score(query, k=k)
    except Exception:
        return [], 0.0
    snippets, scores = [], []
    for doc, score in results:
        meta = doc.metadata or {}
        src  = os.path.basename(str(meta.get("source", "Policy Document")))
        page = meta.get("page", "?")
        snippets.append({
            "source":   src,
            "page":     page,
            "citation": f"[Source: {src} Pg. {page}]",
            "snippet":  doc.page_content,
        })
        scores.append(float(score))
    avg = float(np.mean(scores)) if scores else 2.0
    confidence = round(max(0.0, min(100.0, (1.0 - avg / 4.0) * 100)), 1)
    return snippets, confidence


# ═══════════════════════════════════════════════════════════════
# AI GENERATION
# ═══════════════════════════════════════════════════════════════
def _llm(model: str, base_url: str = "http://localhost:11434") -> ChatOllama:
    return ChatOllama(model=model, base_url=base_url, temperature=0.2)


def _call(model: str, prompt: str, base_url: str = "http://localhost:11434") -> str:
    try:
        resp = _llm(model, base_url).invoke(prompt)
        return str(getattr(resp, "content", resp)).strip()
    except Exception as e:
        return f"⚠️ Ollama unavailable at {base_url} — ensure `ollama serve` is running and `{model}` is pulled.\n\nError: {e}"


def generate_story(row: pd.Series, profile: Optional[pd.Series], model: str, base_url: str = "http://localhost:11434") -> str:
    occ    = profile["Occupation"] if profile is not None else "Unknown"
    income = int(profile["Expected_Monthly_Income"]) if profile is not None else 0
    risk_r = profile["Base_Risk_Rating"] if profile is not None else "Unknown"
    home   = profile["Home_Country"] if profile is not None else "Unknown"
    amount = float(row.get("Amount (USD)", 0) or 0)
    txtype = str(row.get("Transaction Type", ""))
    dst    = str(row.get("Destination Country", ""))
    haven  = str(row.get("Tax Haven Country", ""))
    risk   = int(row.get("Money Laundering Risk Score", 0) or 0)
    shells = int(row.get("Shell Companies Involved", 0) or 0)
    mult   = round(amount / income, 1) if income > 0 else "∞"

    prompt = f"""You are a financial crime analyst at a Tier-1 financial institution.
Write EXACTLY 3 sentences as a concise behavioral anomaly brief:
- Sentence 1: Who is this customer? (occupation, monthly income, risk rating, home country)
- Sentence 2: What suspicious transaction occurred? (amount, type, destination, multiple of income — use exact numbers)
- Sentence 3: Why is this an AML concern? (risk score, shell companies, tax haven, regulatory implications)

DATA:
Occupation: {occ} | Monthly Income: ${income:,} | Risk Rating: {risk_r} | Home: {home}
Transaction: ${amount:,.0f} via {txtype} → {dst} (Tax Haven: {haven})
Risk Score: {risk}/10 | Shell Companies: {shells} | Multiple of Income: {mult}x

Write the 3-sentence behavioral brief:"""
    return _call(model, prompt, base_url)


def generate_sar(
    row: pd.Series,
    profile: Optional[pd.Series],
    five_w: Dict[str, str],
    citations: List[Dict[str, Any]],
    model: str,
    base_url: str = "http://localhost:11434",
) -> str:
    cit_block = "\n".join(
        f"- {c['citation']}: {c['snippet'][:380]}" for c in citations
    ) or "No policy citations retrieved — build RAG index first."

    prompt = f"""You are a BSA/AML Compliance Officer at a Tier-1 financial institution.
Draft a formal Suspicious Activity Report (SAR) narrative following FinCEN guidelines.
Structure it with clear section headers using the 5 W's + 1 H format.

5 W's + 1 H DATA:
WHO:   {five_w.get('Who', 'N/A')}
WHAT:  {five_w.get('What', 'N/A')}
WHEN:  {five_w.get('When', 'N/A')}
WHERE: {five_w.get('Where', 'N/A')}
WHY:   {five_w.get('Why', 'N/A')}
HOW:   {five_w.get('How', 'N/A')}

POLICY CITATIONS (incorporate these using [Source: ...] notation):
{cit_block}

Requirements:
- 350–500 words, professional formal BSA/AML tone
- Cite specific policy sections using [Source: ...] notation
- State the basis for suspicion under 31 CFR 1020.320
- Do not speculate beyond the data provided

Write the SAR narrative:"""
    return _call(model, prompt, base_url)


def refine_sar(draft: str, feedback: str, model: str, base_url: str = "http://localhost:11434") -> str:
    prompt = f"""You are a BSA/AML Compliance Officer at a Tier-1 financial institution.
Revise the SAR draft below based on the reviewer's specific feedback.
Maintain formal BSA/AML tone and all [Source: ...] citations.

ORIGINAL DRAFT:
{draft}

REVIEWER FEEDBACK:
{feedback}

Write the revised SAR narrative:"""
    return _call(model, prompt, base_url)


# ═══════════════════════════════════════════════════════════════
# EXPORT & AUDIT
# ═══════════════════════════════════════════════════════════════
def export_sar_txt(tx_id: str, text: str) -> str:
    fname = f"SAR_Draft_{tx_id}.txt"
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(f"SAR NARRATIVE — Transaction: {tx_id}\n")
        f.write(f"Exported:  {datetime.utcnow().isoformat()} UTC\n")
        f.write(f"Institution: AML Case Manager MVP\n")
        f.write("=" * 65 + "\n\n")
        f.write(text)
    return fpath


def log_audit(tx_id: str, draft: str, final: str, feedback: str = "") -> None:
    write_hdr = not os.path.exists(AUDIT_LOG)
    with open(AUDIT_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_hdr:
            w.writerow(["timestamp", "transaction_id", "draft_preview",
                         "final_preview", "reviewer_feedback"])
        w.writerow([
            datetime.utcnow().isoformat(), tx_id,
            draft[:300].replace("\n", " "),
            final[:300].replace("\n", " "),
            feedback[:200],
        ])


# ═══════════════════════════════════════════════════════════════
# MAIN UI
# ═══════════════════════════════════════════════════════════════
def main() -> None:

    # ── Header ─────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
      <div>
        <h1>🏦 AML Case Manager</h1>
        <p>AI-Powered Suspicious Activity Detection &amp; SAR Drafting &nbsp;|&nbsp;
           Powered by Ollama qwen2.5:7b &nbsp;+&nbsp; FAISS RAG</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ─────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🏦 AML Case Manager")
        st.markdown("---")

        st.subheader("📂 Data Upload")
        tx_file = st.file_uploader(
            "Transactions CSV", type="csv", key="tx_up",
            help="Upload Big_Black_Money_Dataset.csv",
        )
        cp_file = st.file_uploader(
            "Customer Profiles CSV", type="csv", key="cp_up",
            help="Upload customer_profiles.csv",
        )

        st.markdown("---")
        _analyze_ready = tx_file is not None
        if st.button("🔍 Start Analysis", type="primary",
                     disabled=not _analyze_ready,
                     use_container_width=True):
            st.session_state["analyzed"] = True
            st.rerun()
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.pop("analyzed", None)
            st.rerun()
        if not _analyze_ready:
            st.caption("Upload a transactions CSV to enable analysis.")

        st.markdown("---")
        st.subheader("🔍 Alert Filters")
        risk_min = st.slider("Min Risk Score to Display", 0, 10, 0)

        st.markdown("---")
        st.subheader("🤖 AI Engine")
        ollama_url  = st.text_input("Ollama Base URL", value="http://localhost:11434",
                                    help="Local Ollama server — default port 11434")
        llm_model   = st.text_input("LLM Model", value="qwen2.5:7b")
        embed_model = st.text_input("Embedding Model", value="nomic-embed-text")
        top_k       = st.slider("RAG Top-K Snippets", 2, 8, 5)

        st.markdown("---")
        st.subheader("📚 Policy Index")
        _pdfs   = _list_pdfs(POLICIES_DIR, SAR_DIR)
        _cached = os.path.exists(os.path.join(FAISS_DIR, "index.faiss"))
        if _cached:
            st.success(f"✅ Pre-built index ready ({len(_pdfs)} PDFs)")
        elif _pdfs:
            st.warning("⚠️ No index on disk — will build on first RAG query")
        else:
            st.info("ℹ️ No PDFs in /Policies or /SAR")
        if st.button("🔄 Rebuild Index", use_container_width=True,
                     help="Delete disk cache and re-embed from scratch"):
            import shutil
            if os.path.exists(FAISS_DIR):
                shutil.rmtree(FAISS_DIR)
            build_vectorstore.clear()
            st.rerun()

        st.markdown("---")
        st.caption("© AML Case Manager MVP · Confidential")

    # ── Guard: must upload transactions ────────────────────────
    if tx_file is None:
        st.info("👈 **Step 1:** Upload `Big_Black_Money_Dataset.csv` in the sidebar.")
        with st.expander("📁 What files do you need?"):
            st.markdown("""
| File | Where | Description |
|---|---|---|
| `Big_Black_Money_Dataset.csv` | `Data/` | Transaction dataset |
| `customer_profiles.csv` | `Data/` | Synthetic KYC profiles |
| PDF policy docs | `Policies/` & `SAR/` | Auto-indexed for RAG |
            """)
        return

    # ── Guard: must click Analyze ───────────────────────────────
    if not st.session_state.get("analyzed"):
        st.success(f"✅ **File loaded:** `{tx_file.name}` — click **🔍 Start Analysis** in the sidebar to run the triage engine.")
        return

    # ── Load data ───────────────────────────────────────────────
    with st.spinner("Loading transactions…"):
        tx_bytes = tx_file.read()
        df = load_transactions(tx_bytes)

    cp: Optional[pd.DataFrame] = None
    if cp_file is not None:
        with st.spinner("Loading customer profiles…"):
            cp = load_profiles(cp_file.read())

    df_view = df[df["Money Laundering Risk Score"] >= risk_min].copy()

    # ── Summary metrics ─────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Alerts",      f"{len(df_view):,}")
    m2.metric("🔴 Critical (8–10)", f"{(df_view['Money Laundering Risk Score'] >= 8).sum():,}")
    m3.metric("🟡 Elevated (5–7)",  f"{((df_view['Money Laundering Risk Score'] >= 5) & (df_view['Money Laundering Risk Score'] < 8)).sum():,}")
    m4.metric("⚠️ Shell Cos Flagged", f"{(df_view['Shell Companies Involved'] > 0).sum():,}")
    m5.metric("🚨 Authority Reports", f"{df_view['Reported by Authority'].sum():,}")

    st.markdown("---")

    # ── RAG (already cached by sidebar pre-index) ─────────────
    try:
        vs: Optional[Any] = build_vectorstore(embed_model, ollama_url)
    except Exception:
        vs = None

    # ── Alert Queue ─────────────────────────────────────────────
    st.markdown('<div class="section-hdr">📋 Alert Queue — Sorted by Risk Score (Descending)</div>',
                unsafe_allow_html=True)

    disp_df = build_display_df(df_view)

    event = st.dataframe(
        disp_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="alert_tbl",
        column_config={
            "Risk": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=10, format="%d",
            ),
        },
    )

    selected = event.selection.rows
    if not selected:
        st.caption("👆 Click any row to open the full case investigation panel.")
        return

    # ── Resolve selected row ─────────────────────────────────────
    sel_idx   = selected[0]
    tx_id_sel = disp_df.iloc[sel_idx]["Transaction ID"]
    row       = df[df["Transaction ID"] == tx_id_sel].iloc[0]

    profile: Optional[pd.Series] = None
    if cp is not None and "Customer_ID" in cp.columns:
        person_id = str(row.get("Person Involved", ""))
        match = cp[cp["Customer_ID"] == person_id]
        if not match.empty:
            profile = match.iloc[0]

    # ── 5W + 1H ──────────────────────────────────────────────────
    p_name   = profile["Name"] if profile is not None else "Unknown"
    p_occ    = profile["Occupation"] if profile is not None else "N/A"
    p_risk   = profile["Base_Risk_Rating"] if profile is not None else "N/A"
    p_home   = profile["Home_Country"] if profile is not None else "N/A"
    p_income = int(profile["Expected_Monthly_Income"]) if profile is not None else 0

    five_w = {
        "Who":   f"{p_name} | Occupation: {p_occ} | Risk: {p_risk} | Home: {p_home}",
        "What":  f"{row.get('Transaction Type','N/A')} of ${float(row.get('Amount (USD)',0)):,.0f} | "
                 f"Source: {row.get('Source of Money','N/A')} | Industry: {row.get('Industry','N/A')}",
        "When":  str(row.get("Date of Transaction", "N/A")),
        "Where": f"Origin: {row.get('Country','N/A')} → Dest: {row.get('Destination Country','N/A')} | "
                 f"Tax Haven: {row.get('Tax Haven Country','N/A')} | "
                 f"Institution: {row.get('Financial Institution','N/A')}",
        "Why":   f"Risk Score: {row.get('Money Laundering Risk Score','N/A')}/10 | "
                 f"Shell Cos: {row.get('Shell Companies Involved',0)} | "
                 f"Reported: {row.get('Reported by Authority',False)}",
        "How":   f"{row.get('Transaction Type','N/A')} via {row.get('Financial Institution','N/A')} "
                 f"using {row.get('Source of Money','N/A')} | "
                 f"Shell Cos: {row.get('Shell Companies Involved',0)}",
    }

    st.markdown(
        f'<div class="section-hdr">🔎 Case Investigation — {tx_id_sel}</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Sensors & Signals",
        "📚 Policy RAG",
        "🧬 Behavioral Story",
        "📝 SAR Engine",
    ])

    # ────────────────────────────────────────────────────────────
    # TAB 1 — SENSORS & SIGNALS
    # ────────────────────────────────────────────────────────────
    with tab1:
        left, right = st.columns([0.5, 0.5], gap="large")

        with left:
            st.markdown("**🚦 Smart Sensor Codes**")
            codes = get_sensor_codes(row)
            for c in codes:
                st.markdown(
                    f'<span class="badge {c["cls"]}">{c["icon"]} {c["label"]}</span>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>**📋 Transaction Record**", unsafe_allow_html=True)
            detail_keys = [
                "Transaction ID", "Date of Transaction", "Amount (USD)",
                "Transaction Type", "Country", "Destination Country",
                "Tax Haven Country", "Industry", "Source of Money",
                "Money Laundering Risk Score", "Shell Companies Involved",
                "Reported by Authority", "Financial Institution", "Person Involved",
            ]
            details = {k: row.get(k, "N/A") for k in detail_keys if k in row.index}
            st.dataframe(
                pd.DataFrame.from_dict(details, orient="index", columns=["Value"]),
                use_container_width=True,
            )

        with right:
            st.markdown("**🗺️ AI Logic Map — Why This Was Flagged**")
            risk_val = int(row.get("Money Laundering Risk Score", 0) or 0)
            shells   = int(row.get("Shell Companies Involved", 0) or 0)
            industry = str(row.get("Industry", ""))
            amount   = float(row.get("Amount (USD)", 0) or 0)
            mult_str = f"{amount/p_income:.1f}×" if p_income > 0 else "∞"

            st.markdown(f"""
- **Risk Threshold:** Score `{risk_val}/10` — {'exceeds **Critical** threshold (≥8)' if risk_val >= 8 else 'above **Elevated** baseline (≥5)' if risk_val >= 5 else '**Low** — monitor'}
- **Transaction Channel:** `{row.get('Transaction Type','N/A')}` — flagged per FFIEC BSA/AML Manual §4.2 typologies
- **Jurisdictional Risk:** `{row.get('Country','N/A')} → {row.get('Destination Country','N/A')}` via Tax Haven `{row.get('Tax Haven Country','N/A')}` — FATF High-Risk Jurisdiction concern
- **Layering Signal:** {'`' + str(shells) + '` shell compan' + ('ies' if shells > 1 else 'y') + ' — classic layering per FinCEN Advisory FIN-2006-G014' if shells > 0 else 'No shell company involvement detected'}
- **Source of Funds:** `{row.get('Source of Money','N/A')}` — subject to 31 CFR 1020.220 enhanced due diligence
- **Industry:** `{industry}` — {'⚠️ **High-risk cash-intensive sector** per FFIEC Examination Manual' if industry in ['Casinos','Luxury Goods','Arms Trade','Real Estate'] else 'Standard risk profile'}
- **Authority:** {'🚨 **Already reported** by regulatory authority' if row.get('Reported by Authority', False) else 'No prior authority flag on record'}
            """)

            if profile is not None:
                st.markdown("---")
                st.markdown("**👤 Customer Context**")
                st.markdown(f"""
| Field | Value |
|---|---|
| Name | `{p_name}` |
| Occupation | `{p_occ}` |
| Base Risk | `{p_risk}` |
| Monthly Income | `${p_income:,}` |
| Transaction/Income | **{mult_str} monthly income** |
                """)

    # ────────────────────────────────────────────────────────────
    # TAB 2 — POLICY RAG
    # ────────────────────────────────────────────────────────────
    with tab2:
        if vs is None:
            st.warning("RAG index not built. Click **🔗 Build Policy RAG Index** in the sidebar first.")
        else:
            risk_val = int(row.get("Money Laundering Risk Score", 0) or 0)
            txtype   = str(row.get("Transaction Type", ""))
            src      = str(row.get("Country", ""))
            dst      = str(row.get("Destination Country", ""))
            haven    = str(row.get("Tax Haven Country", ""))
            shells   = int(row.get("Shell Companies Involved", 0) or 0)

            query = (f"{txtype} money laundering risk score {risk_val} "
                     f"shell companies {shells} offshore {src} {dst} {haven} "
                     f"suspicious activity structuring layering")

            with st.spinner("Retrieving relevant policy excerpts…"):
                snippets, confidence = retrieve_with_confidence(vs, query, k=top_k)

            c_color = (
                "#059669" if confidence >= 70
                else "#D97706" if confidence >= 40
                else "#DC2626"
            )
            conf_label = (
                "High Confidence" if confidence >= 70
                else "Moderate Confidence" if confidence >= 40
                else "Low Confidence"
            )

            st.markdown(f"""
<div style="background:white;border:1px solid #E2E8F0;border-radius:8px;padding:1rem;margin-bottom:1rem;">
  <b>RAG Match Confidence — {conf_label}</b>
  <div class="conf-bar-wrap">
    <div style="background:{c_color};width:{confidence}%;height:14px;border-radius:10px;"></div>
  </div>
  <small style="color:{c_color}"><b>{confidence}%</b> similarity match across indexed policy corpus</small>
</div>
            """, unsafe_allow_html=True)

            if snippets:
                st.markdown(f"**{len(snippets)} Policy Excerpts Retrieved:**")
                for i, s in enumerate(snippets, 1):
                    with st.expander(f"📄 {s['citation']}", expanded=(i <= 2)):
                        st.markdown(
                            f'<div class="citation"><b>Source:</b> {s["source"]} &nbsp;|&nbsp; '
                            f'<b>Page:</b> {s["page"]}<br><br>{s["snippet"]}</div>',
                            unsafe_allow_html=True,
                        )
                st.session_state["rag_snippets"] = snippets
            else:
                st.info("No relevant policy snippets returned for this query.")

    # ────────────────────────────────────────────────────────────
    # TAB 3 — BEHAVIORAL STORY
    # ────────────────────────────────────────────────────────────
    with tab3:
        if cp is None:
            st.warning("Upload `customer_profiles.csv` in the sidebar to enable behavioral storytelling.")
        elif profile is None:
            st.warning(f"No profile found for Transaction ID `{tx_id_sel}`.")
        else:
            col_kp, col_km = st.columns(2)
            with col_kp:
                st.markdown("**Customer Profile (KYC)**")
                kp_df = pd.DataFrame({
                    "Field": ["Name", "Occupation", "Base Risk Rating",
                              "Home Country", "Expected Monthly Income"],
                    "Value": [
                        p_name, p_occ, p_risk, p_home, f"${p_income:,}",
                    ],
                })
                st.dataframe(kp_df, use_container_width=True, hide_index=True)

            with col_km:
                amount = float(row.get("Amount (USD)", 0) or 0)
                mult   = round(amount / p_income, 1) if p_income > 0 else "∞"
                st.metric("Transaction Amount",      f"${amount:,.0f}")
                st.metric("Expected Monthly Income", f"${p_income:,}")
                st.metric("Transaction / Income",    f"{mult}×")
                flag_color = "🔴" if isinstance(mult, float) and mult > 3 else "🟢"
                st.markdown(f"{flag_color} **{'EXCEEDS 300% threshold — auto-flag' if isinstance(mult,float) and mult>3 else 'Within expected range'}**")

        st.markdown("---")
        if st.button("🧬 Generate Behavioral Story", type="primary"):
            with st.spinner("Generating behavioral narrative via Ollama…"):
                story = generate_story(row, profile, llm_model, ollama_url)
            st.session_state["story"] = story

        if "story" in st.session_state:
            st.markdown("**AI Behavioral Analysis:**")
            st.markdown(
                f'<div class="story-box">{st.session_state["story"]}</div>',
                unsafe_allow_html=True,
            )

    # ────────────────────────────────────────────────────────────
    # TAB 4 — SAR ENGINE
    # ────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("**SAR Validation Checklist — 5 W's + 1 H**")
        checks = [
            ("Who",   "Subject identity",    five_w["Who"]),
            ("What",  "Activity description",five_w["What"]),
            ("When",  "Date/time",           five_w["When"]),
            ("Where", "Jurisdiction",        five_w["Where"]),
            ("Why",   "Basis for suspicion", five_w["Why"]),
            ("How",   "Method/mechanism",    five_w["How"]),
        ]
        chk_cols = st.columns(6)
        for i, (lbl, _, val) in enumerate(checks):
            ok  = val and "N/A" not in val and "Unknown" not in val
            ico = "✅" if ok else "⬜"
            cls = "check-ok" if ok else "check-no"
            chk_cols[i].markdown(
                f'<div class="{cls}">{ico}<br><b>{lbl}</b></div>',
                unsafe_allow_html=True,
            )

        with st.expander("📋 View Populated 5W+1H Data", expanded=False):
            for lbl, question, val in checks:
                st.markdown(f"**{lbl} — {question}**")
                st.write(val)

        st.markdown("---")

        snippets_for_sar = st.session_state.get("rag_snippets", [])
        if not snippets_for_sar:
            st.info("💡 Tip: Build the RAG index and open **📚 Policy RAG** tab first to include source citations in the SAR.")

        draft_key    = f"sar_draft_{tx_id_sel}"
        original_key = f"sar_orig_{tx_id_sel}"
        feedback_key = f"sar_feedback_{tx_id_sel}"

        gen_col, _ = st.columns([0.3, 0.7])
        if gen_col.button("📝 Generate SAR Narrative", type="primary"):
            with st.spinner("Drafting SAR via Ollama qwen2.5:7b…"):
                draft = generate_sar(row, profile, five_w, snippets_for_sar, llm_model, ollama_url)
            st.session_state[draft_key]    = draft
            st.session_state[original_key] = draft

        if draft_key in st.session_state:
            st.session_state[draft_key] = st.text_area(
                "✏️ SAR Draft — Edit before signing off",
                value=st.session_state[draft_key],
                height=380,
                key=f"editor_{tx_id_sel}",
            )

            st.markdown("**🔄 Request AI Re-draft**")
            feedback = st.text_input(
                "Describe your revision request",
                placeholder="e.g. 'Add more detail on the shell company structure and cite FFIEC §4.3'",
                key=f"fb_input_{tx_id_sel}",
            )
            if st.button("🔄 Re-draft with Feedback") and feedback.strip():
                with st.spinner("Revising SAR draft…"):
                    revised = refine_sar(st.session_state[draft_key], feedback, llm_model, ollama_url)
                st.session_state[draft_key]    = revised
                st.session_state[feedback_key] = feedback
                st.rerun()

            st.markdown("---")
            exp_col, audit_col = st.columns(2)
            with exp_col:
                if st.button("✅ Sign Off & Export SAR", type="primary"):
                    final    = st.session_state[draft_key]
                    original = st.session_state.get(original_key, "")
                    fb       = st.session_state.get(feedback_key, "")
                    fpath    = export_sar_txt(tx_id_sel, final)
                    log_audit(tx_id_sel, original, final, fb)
                    st.success(f"SAR exported → `{fpath}`")
                    st.balloons()

            with audit_col:
                if st.button("📋 View Audit Log"):
                    if os.path.exists(AUDIT_LOG):
                        st.dataframe(
                            pd.read_csv(AUDIT_LOG).tail(15),
                            use_container_width=True, hide_index=True,
                        )
                    else:
                        st.info("No audit entries yet.")

            if snippets_for_sar:
                st.markdown("---")
                st.markdown("**📎 Source Citations Used in This SAR**")
                for s in snippets_for_sar:
                    st.markdown(
                        f'<div class="citation"><b>{s["citation"]}</b><br>{s["snippet"][:220]}…</div>',
                        unsafe_allow_html=True,
                    )


if __name__ == "__main__":
    main()
