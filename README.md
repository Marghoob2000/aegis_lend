# 🛡️ AegisLend: Enterprise AI Underwriting & Agentic RAG System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%25+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red.svg)](https://streamlit.io/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange.svg)](https://github.com/langchain-ai/langgraph)
[![MLflow](https://img.shields.io/badge/MLflow-Tracing-blueviolet.svg)](https://mlflow.org/)

**AegisLend** is an agentic AI underwriting assistant designed to ingest unstructured loan applications, extract structured Pydantic schemas, evaluate borrower profiles against a comprehensive institutional compliance policy library using multi-hop reasoning, and issue fully auditable decisions with precise citations.

---

## 🏗️ System Architecture

AegisLend utilizes a modular **Rules Where Rules Work, AI Where They Can't** design philosophy:
1. **Structured Extraction (`src/extraction/`):** Converts free-form prose and bank records into clean, validated Pydantic JSON schemas.
2. **Vector Store & Retrieval (`src/rag/`):** Indexes a scaled **100-rule institutional compliance corpus** using `sentence-transformers` and FAISS, backed by **Cross-Encoder reranking** for high-precision semantic matching.
3. **Agentic Policy Reasoning (`src/agentic/`):** Powered by LangGraph to weigh applicant metrics against institutional rules, handling hierarchical priority (e.g., hard disqualifications overriding conditional reviews).
4. **Observability & Fine-Tuning (`src/finetuning/`):** Integrates full MLflow autologging for execution tracing and includes a modular BERT default-risk classifier fine-tuning pipeline.

---

## 📂 Repository Structure

```text
aegis_lend/
├── app/
│   ├── main.py                # FastAPI backend with lifespan handlers & endpoints
│   └── ui_streamlit.py        # Streamlit multi-page interactive dashboard
├── data/
│   ├── german_credit_data.csv # UCI German Credit benchmark dataset
│   └── fetch_sample_applicant.py # Script for random applicant sampling
├── src/
│   ├── extraction/            # Pydantic models & extraction chains
│   ├── rag/                   # FAISS vector store & cross-encoder reranker
│   ├── agentic/               # LangGraph multi-hop underwriting agent
│   └── finetuning/            # BERT default-risk classifier pipeline
├── .env                       # Environment variables & gateway keys
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

## 🚀 Getting Started
### 1. Clone the Repository
```text
git clone [https://github.com/Marghoob2000/aegis_lend.git](https://github.com/Marghoob2000/aegis_lend.git)
cd aegis_lend
```

### 2. Install Dependencies
```text
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:
```text
OPENAI_API_KEY="your-gateway-or-api-key"
MLFLOW_TRACKING_URI="http://localhost:5000"
MLFLOW_EXPERIMENT="aegis_lend_production"
```

## 🖥️ Running the Application
You can run the full system across two terminal processes:

### Terminal 1: Start the FastAPI Backend
```text
uvicorn app.main:app --host 192.168.50.125 --port 8000 --reload
```

### Terminal 2: Launch the Streamlit Frontend Dashboard
```text
streamlit run app/ui_streamlit.py
```

Streamlit will launch locally at `http://localhost:8501`, allowing you to:

* **Module 1 (Structured Extraction)**: Randomly sample live rows from the UCI German Credit dataset, extract Pydantic fields, and view risk flags.
* **Module 2 (Agentic RAG Evaluator)**: Chat with the agentic underwriter and expand cited policy sources live.

### 🛠️ Engineering Rigor & Future Features Implemented
* **Cross-Encoder Reranking**: Upgraded FAISS retrieval with cross-encoder/ms-marco-MiniLM-L-6-v2 for precise semantic rule-matching.
* **Scaled Institutional Policy Library**: Expanded from 4 basic rules to a comprehensive 100-rule institutional compliance corpus.
* **Full Observability**: MLflow autologs every prompt, latency metric, token count, and LangGraph trace.
* **BERT Fine-Tuning Pipeline**: Modular dataset preparation structure designed for fine-tuning sequence classification models on default-risk text.

## 👤 Author
**Syed Marghoob Ahmad**

_AI Engineering Intern, Melior ITS · Master's Candidate in Computational Science and Engineering (NUST)_
