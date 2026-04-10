# AML Case Manager

AI-Powered Anti-Money Laundering Case Management System built with Streamlit.

## Features

- **Risk Dashboard**: Interactive metrics for High, Medium, and Low risk transactions
- **Alert Queue**: AI-grouped alerts by entity with pattern detection
- **Case Workspace**:
  - **Smart Reasoning**: Forensic pattern analysis (Structuring, Layering, Integration)
  - **Policy RAG**: Cross-reference Internal vs External policies
  - **Behavioral Storytelling**: Identity-Behavior Gap analysis
  - **SAR Drafting**: Automated SAR narrative generation with 5W+1H format

## Architecture

### 3 Separate RAG Containers
- **Internal Policy**: Charles Schwab Internal Policies (RTF)
- **External Policy**: FFIEC/FinCEN/BSA manuals (PDFs)
- **SAR Guidelines**: SAR narrative filing guides (PDF)

### LLM Engine
- Ollama with `gemma3:4b` (or configurable model)
- Streaming and fast blocking modes
- Token-limited outputs for speed

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Build separate FAISS indexes
python3 build_separate_indexes.py

# Run the app
streamlit run streamlit_app.py
```

## Usage

1. Upload `black_money_transactions.csv` (and optionally `customer_profiles.csv`)
2. Click **Analyze** to process data
3. Select an entity from the Alert Queue
4. Use the 4 scenario tabs to analyze and generate reports

## Project Structure

```
.
├── streamlit_app.py              # Main Streamlit application
├── build_separate_indexes.py     # Index builder for 3 RAG containers
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Streamlit configuration
├── Policies/                     # Policy documents
│   ├── Charels Schwab Internal Policies.rtf
│   ├── BsaAmlManualSectionsPackage.pdf
│   └── FinCEN Advisory Elder Financial Exploitation FINAL 508.pdf
├── SAR/                          # SAR guidelines
│   └── sarnarrcompletguidfinal_112003.pdf
├── Data/                         # FAISS indexes (generated)
└── output/                       # SAR draft outputs
```

## License

Internal Use Only - AML Prototype for Interview Demo
